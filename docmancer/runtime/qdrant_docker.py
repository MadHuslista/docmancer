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
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docmancer.core.config import ManagedDockerConfig, managed_docker_config
from docmancer.runtime._util import docmancer_home, port_in_use, wait_for_health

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


def _image_for(md: ManagedDockerConfig) -> str:
    return md.image or ("qdrant/qdrant:gpu-nvidia-latest" if md.gpu else "qdrant/qdrant:latest")


def managed_docker_status(config: Any) -> tuple[bool, str]:
    """Return ``(active, reason)`` for the managed Docker runtime.

    Makes the G5 coupling explicit and inspectable: a GPU-backed managed
    container is only active when the high-level ``runtime.gpu.enabled`` switch
    is also on. The ``reason`` is surfaced by ``doctor`` / ``runtime status``.
    """
    md = managed_docker_config(config)
    if not md.enabled:
        return False, "managed_docker.enabled is false"
    runtime_gpu = bool(getattr(getattr(config, "runtime", None), "gpu", None) and config.runtime.gpu.enabled)
    if md.gpu and not runtime_gpu:
        return (
            False,
            "managed_docker.gpu=true requires runtime.gpu.enabled=true "
            "(enable runtime.gpu.enabled or set managed_docker.gpu=false for a CPU container)",
        )
    return True, "enabled"


def managed_docker_enabled(config: Any) -> bool:
    return managed_docker_status(config)[0]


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
    if not managed_docker_enabled(config):
        return None
    md = managed_docker_config(config)

    vector_store = getattr(config, "vector_store", None)
    if getattr(vector_store, "url", None):
        logger.info("vector_store.url is set; treating Qdrant as externally managed")
        return None
    if os.environ.get("DOCMANCER_QDRANT_URL"):
        logger.info("DOCMANCER_QDRANT_URL is set; treating Qdrant as externally managed")
        return None

    _docker_available()

    name = md.name
    image = _image_for(md)
    http_port = md.http_port
    grpc_port = md.grpc_port
    url = f"http://localhost:{http_port}"
    startup_timeout = float(md.startup_timeout_sec)

    existing = _inspect_container(name)
    if existing is not None:
        if not _container_owned(existing):
            if md.allow_existing_unmanaged and _container_running(existing):
                if not wait_for_health(url, timeout_s=3):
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
            if not wait_for_health(url, timeout_s=3):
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
        if not wait_for_health(url, timeout_s=startup_timeout):
            raise ManagedDockerError(
                f"Started Docmancer-managed container {name!r}, but {url} did not become healthy. "
                f"Check `docker logs {name}`."
            )
        return DockerQdrantRuntime(url=url, container_name=name, image=image, started=True, reason="started-existing")

    if port_in_use(http_port):
        raise ManagedDockerError(
            f"Port {http_port} is already in use and container {name!r} does not exist. "
            "Docmancer will not silently choose another port. Stop the existing service, "
            "set vector_store.url to it, or change managed_docker.http_port."
        )
    if port_in_use(grpc_port):
        raise ManagedDockerError(
            f"Port {grpc_port} is already in use and container {name!r} does not exist. "
            "Stop the existing service or change managed_docker.grpc_port."
        )

    storage_path = (
        Path(md.storage_path).expanduser() if md.storage_path else (docmancer_home() / "qdrant-gpu" / "storage")
    )
    storage_path.mkdir(parents=True, exist_ok=True)

    env_map = {"QDRANT__TELEMETRY_DISABLED": "true"}
    if md.gpu:
        env_map["QDRANT__GPU__INDEXING"] = "1"
    env_map.update({str(k): str(v) for k, v in (md.env or {}).items()})

    # G9 trust boundary: the argv below is assembled from config-derived values
    # (image, runtime, gpus, name, env). It is passed as a list (no shell), so
    # there is no shell-injection surface, and the source is a user-owned local
    # config file (trusted). These values do flow unchecked into a privileged
    # `--gpus`/`--runtime` invocation, which is acceptable under that trust model.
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
    if md.gpu:
        cmd.extend(["--runtime", md.runtime, "--gpus", md.gpus])
    for key, value in env_map.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.append(image)

    proc = _run(cmd, check=False)
    if proc.returncode != 0:
        raise ManagedDockerError(
            "Failed to create managed Qdrant Docker container. "
            f"Command: {' '.join(cmd)}\n{(proc.stderr or proc.stdout).strip()}"
        )

    if not wait_for_health(url, timeout_s=startup_timeout):
        container = _inspect_container(name)
        cid = f" ({_container_id(container)})" if container else ""
        raise ManagedDockerError(
            f"Created container {name!r}{cid}, but {url} did not become healthy within "
            f"{startup_timeout:.1f}s. Check `docker logs {name}`."
        )

    return DockerQdrantRuntime(url=url, container_name=name, image=image, started=True, reason="created")


def docker_runtime_status(config: Any) -> dict[str, Any]:
    md = managed_docker_config(config)
    name = md.name
    http_port = md.http_port
    url = f"http://localhost:{http_port}"
    enabled, reason = managed_docker_status(config)
    try:
        container = _inspect_container(name)
    except ManagedDockerError as exc:
        return {
            "enabled": enabled,
            "reason": reason,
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
            "reason": reason,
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
        "reason": reason,
        "container": name,
        "id": _container_id(container),
        "exists": True,
        "running": running,
        "owned": _container_owned(container),
        "url": url,
        "healthy": bool(running and wait_for_health(url, timeout_s=2)),
        "image": ((container.get("Config") or {}).get("Image")),
    }


def stop_managed_qdrant_docker(config: Any) -> bool:
    """Stop only a Docmancer-labeled managed Docker container.

    The container and volume are intentionally preserved. Returns True only
    when a running owned container was stopped.
    """
    md = managed_docker_config(config)
    name = md.name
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
    "managed_docker_status",
    "stop_managed_qdrant_docker",
]
