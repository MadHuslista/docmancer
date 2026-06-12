"""Config-gated managed Docker runtime for local Qdrant.

This module is intentionally conservative:

* It is never used unless ``vector_store.options.managed_docker.enabled`` is true.
* It refuses to take over an existing same-name container unless the container
  carries Docmancer ownership labels.
* It never deletes containers, volumes, or storage paths.
* It fails loudly on Docker/GPU/port problems instead of silently changing ports.
"""
from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_LABEL_MANAGED = "docmancer.managed"
_LABEL_RUNTIME = "docmancer.runtime"
_LABEL_RUNTIME_VALUE = "qdrant-docker"


@dataclass
class DockerQdrantRuntime:
    url: str
    container_name: str
    image: str
    started: bool
    reason: str


class ManagedDockerError(RuntimeError):
    """Raised when config asked Docmancer to manage Docker but it cannot do so."""


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _docmancer_home() -> Path:
    override = os.environ.get("DOCMANCER_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".docmancer"


def _run(args: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            args,
            check=check,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise ManagedDockerError(
            "Docker is not installed or not on PATH, but managed Qdrant Docker is enabled. "
            "Install Docker or disable vector_store.options.managed_docker.enabled."
        ) from exc
    return proc


def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        try:
            sock.connect((host, int(port)))
            return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            return False


def _wait_for_health(url: str, timeout_s: float) -> bool:
    deadline = time.monotonic() + float(timeout_s)
    paths = ("/healthz", "/readyz", "/")
    while time.monotonic() < deadline:
        for path in paths:
            try:
                with urllib.request.urlopen(f"{url}{path}", timeout=2) as resp:
                    if 200 <= int(resp.status) < 300:
                        return True
            except Exception:
                pass
        time.sleep(0.5)
    return False


def _managed_docker_options(config: Any) -> dict[str, Any]:
    vector_store = getattr(config, "vector_store", None)
    options = getattr(vector_store, "options", {}) or {}
    if not isinstance(options, dict):
        return {}
    managed = options.get("managed_docker") or {}
    return dict(managed) if isinstance(managed, dict) else {}


def managed_docker_enabled(config: Any) -> bool:
    managed = _managed_docker_options(config)
    if not _truthy(managed.get("enabled")):
        return False
    runtime = getattr(config, "runtime", None)
    gpu_runtime = getattr(getattr(runtime, "gpu", None), "enabled", False)
    # If this managed container is explicitly GPU-backed, the high-level GPU
    # gate must also be enabled. CPU Docker runtimes can still be enabled by
    # setting managed_docker.gpu=false.
    if _truthy(managed.get("gpu", True)) and not _truthy(gpu_runtime):
        return False
    return True


def _inspect_container(name: str) -> dict[str, Any] | None:
    proc = _run(["docker", "inspect", name], check=False)
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ManagedDockerError(f"docker inspect returned invalid JSON for {name!r}: {exc}") from exc
    if not data:
        return None
    return data[0]


def _container_owned(container: dict[str, Any]) -> bool:
    labels = (((container.get("Config") or {}).get("Labels")) or {})
    return labels.get(_LABEL_MANAGED) == "true" and labels.get(_LABEL_RUNTIME) == _LABEL_RUNTIME_VALUE


def _container_running(container: dict[str, Any]) -> bool:
    return bool(((container.get("State") or {}).get("Running")))


def _container_id(container: dict[str, Any]) -> str:
    return str(container.get("Id") or "")[:12]


def _docker_available() -> None:
    proc = _run(["docker", "info"], check=False)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise ManagedDockerError(
            "Docker is not available to the current user, but managed Qdrant Docker is enabled. "
            f"docker info failed: {msg}"
        )


def ensure_managed_qdrant_docker(config: Any) -> DockerQdrantRuntime | None:
    """Start/reuse a config-owned Qdrant Docker container and return its URL.

    Returns ``None`` when managed Docker is not enabled. Raises
    ``ManagedDockerError`` when it is enabled but cannot be safely started.
    """
    managed = _managed_docker_options(config)
    if not managed_docker_enabled(config):
        return None

    vector_store = getattr(config, "vector_store", None)
    if getattr(vector_store, "url", None):
        logger.info("vector_store.url is set; treating Qdrant as externally managed")
        return None
    if os.environ.get("DOCMANCER_QDRANT_URL"):
        logger.info("DOCMANCER_QDRANT_URL is set; treating Qdrant as externally managed")
        return None

    _docker_available()

    name = str(managed.get("name") or "qdrant-gpu")
    gpu = _truthy(managed.get("gpu", True))
    image = str(
        managed.get("image")
        or ("qdrant/qdrant:gpu-nvidia-latest" if gpu else "qdrant/qdrant:latest")
    )
    http_port = int(managed.get("http_port") or 6333)
    grpc_port = int(managed.get("grpc_port") or 6334)
    url = f"http://localhost:{http_port}"
    startup_timeout = float(managed.get("startup_timeout_sec") or 45.0)

    existing = _inspect_container(name)
    if existing is not None:
        if not _container_owned(existing):
            if _truthy(managed.get("allow_existing_unmanaged", False)) and _container_running(existing):
                if not _wait_for_health(url, timeout_s=3):
                    raise ManagedDockerError(
                        f"Unmanaged Docker container {name!r} exists and is running, but {url} is not healthy. "
                        f"Check `docker logs {name}`."
                    )
                logger.warning(
                    "Reusing unmanaged Docker container %r because "
                    "managed_docker.allow_existing_unmanaged=true; Docmancer will not stop or modify it.",
                    name,
                )
                return DockerQdrantRuntime(
                    url=url,
                    container_name=name,
                    image=str(((existing.get("Config") or {}).get("Image")) or image),
                    started=False,
                    reason="reuse-unmanaged",
                )
            raise ManagedDockerError(
                f"Docker container {name!r} already exists but is not Docmancer-managed. "
                "Choose another vector_store.options.managed_docker.name, remove/recreate the container, "
                "set managed_docker.allow_existing_unmanaged=true to reuse it without ownership, "
                "or manage Qdrant externally by setting vector_store.url."
            )
        if _container_running(existing):
            if not _wait_for_health(url, timeout_s=3):
                raise ManagedDockerError(
                    f"Docmancer-managed container {name!r} is running but {url} is not healthy. "
                    f"Check `docker logs {name}`."
                )
            return DockerQdrantRuntime(url=url, container_name=name, image=image, started=False, reason="already-running")

        proc = _run(["docker", "start", name], check=False)
        if proc.returncode != 0:
            raise ManagedDockerError(
                f"Failed to start existing Docmancer-managed container {name!r}: "
                f"{(proc.stderr or proc.stdout).strip()}"
            )
        if not _wait_for_health(url, timeout_s=startup_timeout):
            raise ManagedDockerError(
                f"Started Docmancer-managed container {name!r}, but {url} did not become healthy. "
                f"Check `docker logs {name}`."
            )
        return DockerQdrantRuntime(url=url, container_name=name, image=image, started=True, reason="started-existing")

    if _port_in_use(http_port):
        raise ManagedDockerError(
            f"Port {http_port} is already in use and container {name!r} does not exist. "
            "Docmancer will not silently choose another port. Stop the existing service, "
            "set vector_store.url to it, or change managed_docker.http_port."
        )
    if _port_in_use(grpc_port):
        raise ManagedDockerError(
            f"Port {grpc_port} is already in use and container {name!r} does not exist. "
            "Stop the existing service or change managed_docker.grpc_port."
        )

    storage = managed.get("storage_path")
    storage_path = Path(str(storage)).expanduser() if storage else (_docmancer_home() / "qdrant-gpu" / "storage")
    storage_path.mkdir(parents=True, exist_ok=True)

    env_map = {
        "QDRANT__TELEMETRY_DISABLED": "true",
    }
    if gpu:
        env_map["QDRANT__GPU__INDEXING"] = "1"
    user_env = managed.get("env") or {}
    if isinstance(user_env, dict):
        env_map.update({str(k): str(v) for k, v in user_env.items()})

    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--label",
        f"{_LABEL_MANAGED}=true",
        "--label",
        f"{_LABEL_RUNTIME}={_LABEL_RUNTIME_VALUE}",
        "-p",
        f"{http_port}:6333",
        "-p",
        f"{grpc_port}:6334",
        "-v",
        f"{storage_path}:/qdrant/storage",
    ]
    if gpu:
        cmd.extend(["--runtime", str(managed.get("runtime") or "nvidia"), "--gpus", str(managed.get("gpus") or "all")])
    for key, value in env_map.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.append(image)

    proc = _run(cmd, check=False)
    if proc.returncode != 0:
        raise ManagedDockerError(
            "Failed to create managed Qdrant Docker container. "
            f"Command: {' '.join(cmd)}\n{(proc.stderr or proc.stdout).strip()}"
        )

    if not _wait_for_health(url, timeout_s=startup_timeout):
        container = _inspect_container(name)
        cid = f" ({_container_id(container)})" if container else ""
        raise ManagedDockerError(
            f"Created container {name!r}{cid}, but {url} did not become healthy within "
            f"{startup_timeout:.1f}s. Check `docker logs {name}`."
        )

    return DockerQdrantRuntime(url=url, container_name=name, image=image, started=True, reason="created")


def docker_runtime_status(config: Any) -> dict[str, Any]:
    managed = _managed_docker_options(config)
    name = str(managed.get("name") or "qdrant-gpu")
    http_port = int(managed.get("http_port") or 6333)
    url = f"http://localhost:{http_port}"
    enabled = managed_docker_enabled(config)
    try:
        container = _inspect_container(name)
    except ManagedDockerError as exc:
        return {
            "enabled": enabled,
            "container": name,
            "exists": False,
            "running": False,
            "owned": False,
            "url": url,
            "healthy": False,
            "error": str(exc),
        }
    if container is None:
        return {
            "enabled": enabled,
            "container": name,
            "exists": False,
            "running": False,
            "owned": False,
            "url": url,
            "healthy": False,
        }
    running = _container_running(container)
    return {
        "enabled": enabled,
        "container": name,
        "id": _container_id(container),
        "exists": True,
        "running": running,
        "owned": _container_owned(container),
        "url": url,
        "healthy": bool(running and _wait_for_health(url, timeout_s=2)),
        "image": ((container.get("Config") or {}).get("Image")),
    }


def stop_managed_qdrant_docker(config: Any) -> bool:
    """Stop only a Docmancer-labeled managed Docker container.

    The container and volume are intentionally preserved. Returns True only
    when a running owned container was stopped.
    """
    managed = _managed_docker_options(config)
    name = str(managed.get("name") or "qdrant-gpu")
    container = _inspect_container(name)
    if container is None or not _container_owned(container) or not _container_running(container):
        return False
    proc = _run(["docker", "stop", name], check=False)
    if proc.returncode != 0:
        raise ManagedDockerError(f"Failed to stop managed Qdrant Docker container {name!r}: {proc.stderr.strip()}")
    return True


__all__ = [
    "DockerQdrantRuntime",
    "ManagedDockerError",
    "docker_runtime_status",
    "ensure_managed_qdrant_docker",
    "managed_docker_enabled",
    "stop_managed_qdrant_docker",
]
