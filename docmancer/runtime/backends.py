"""Unified Qdrant runtime resolution (B4).

This is the *single* place that decides how a caller should reach a vector
store. The resolution ladder — **external URL → managed Docker → managed
binary → sqlite-vec fallback** — used to be re-implemented in the agent, the
query path, ``doctor``, and the ``qdrant``/``runtime`` CLI groups. They all go
through :func:`resolve_vector_runtime` (and the thin backends) now.

The Docker mechanism stays subprocess-over-CLI (see :mod:`.qdrant_docker`); the
legacy binary lifecycle stays in :mod:`.qdrant_manager`. This module only adds
the strategy seam over them.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from docmancer.runtime import qdrant_docker as _docker
from docmancer.runtime import qdrant_manager as _binary

EXTERNAL_URL_ENV = "DOCMANCER_QDRANT_URL"


@dataclass
class VectorRuntime:
    """Outcome of :func:`resolve_vector_runtime`.

    ``mode`` is one of ``external``, ``managed-docker``, ``managed-binary``,
    ``sqlite-vec``, or ``configured`` (non-qdrant provider). ``provider_override``
    is set only when the caller should switch the vector store provider (the
    sqlite-vec fallback).
    """

    mode: str
    url: str | None = None
    provider_override: str | None = None
    reason: str = ""
    lifecycle_managed: bool = False


def external_qdrant_url(config: Any) -> str | None:
    """Return an externally-managed Qdrant URL from env or config, if any."""
    return os.environ.get(EXTERNAL_URL_ENV) or getattr(getattr(config, "vector_store", None), "url", None)


@runtime_checkable
class RuntimeBackend(Protocol):
    """A managed local Qdrant lifecycle backend."""

    def status(self) -> dict[str, Any]: ...
    def ensure_running(self) -> Any: ...
    def stop(self) -> bool: ...
    def logs(self, lines: int = 200) -> str: ...


class DockerBackend:
    """Managed Qdrant Docker container backend (wraps :mod:`.qdrant_docker`)."""

    mode = "managed-docker"

    def __init__(self, config: Any) -> None:
        self._config = config

    def status(self) -> dict[str, Any]:
        return _docker.docker_runtime_status(self._config)

    def ensure_running(self) -> _docker.DockerQdrantRuntime | None:
        return _docker.ensure_managed_qdrant_docker(self._config)

    def stop(self) -> bool:
        return _docker.stop_managed_qdrant_docker(self._config)

    def logs(self, lines: int = 200) -> str:
        name = _docker.managed_docker_config(self._config).name
        proc = subprocess.run(
            ["docker", "logs", f"--tail={int(lines)}", name],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            raise _docker.ManagedDockerError((proc.stderr or proc.stdout).strip())
        return proc.stdout.rstrip()


class BinaryBackend:
    """Legacy managed Qdrant binary backend (wraps :mod:`.qdrant_manager`)."""

    mode = "managed-binary"

    def __init__(self, config: Any | None = None) -> None:
        self._config = config
        self._mgr = _binary.QdrantManager()

    def status(self) -> dict[str, Any]:
        return self._mgr.status()

    def ensure_running(self) -> _binary.QdrantResolution:
        return _binary.ensure_running()

    def stop(self) -> bool:
        return self._mgr.stop()

    def logs(self, lines: int = 200, *, stderr: bool = False) -> str:
        log_file = self._mgr.paths.logs_dir / ("qdrant.stderr.log" if stderr else "qdrant.stdout.log")
        if not log_file.exists():
            return ""
        text = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(text[-int(lines):])


def select_backend(config: Any) -> RuntimeBackend | None:
    """Return the lifecycle backend for the configured runtime, or None.

    ``None`` means there is nothing for Docmancer to start/stop locally: either
    Qdrant is external (URL/env), or the provider is not qdrant.
    """
    if external_qdrant_url(config):
        return None
    if (getattr(getattr(config, "vector_store", None), "provider", None) or "").lower() != "qdrant":
        return None
    if _docker.managed_docker_enabled(config):
        return DockerBackend(config)
    return BinaryBackend(config)


def resolve_vector_runtime(config: Any, *, ensure: bool = True) -> VectorRuntime:
    """Resolve how the caller should reach the vector store.

    With ``ensure=True`` (ingest/query/up) managed runtimes are started as
    needed. With ``ensure=False`` (doctor/status) the runtime is only inspected.
    Raises :class:`qdrant_docker.ManagedDockerError` when managed Docker is
    enabled but cannot be started.
    """
    vs = getattr(config, "vector_store", None)
    provider = (getattr(vs, "provider", None) or "").lower()
    if provider != "qdrant":
        return VectorRuntime(
            mode="configured",
            url=getattr(vs, "url", None),
            reason=f"vector_store.provider={provider or 'unset'}",
        )

    ext = external_qdrant_url(config)
    if ext:
        return VectorRuntime(mode="external", url=ext, reason="external url configured")

    if _docker.managed_docker_enabled(config):
        backend = DockerBackend(config)
        if not ensure:
            st = backend.status()
            return VectorRuntime(
                mode="managed-docker",
                url=st.get("url"),
                reason=str(st.get("reason") or "enabled"),
                lifecycle_managed=True,
            )
        runtime = backend.ensure_running()
        if runtime is not None:
            return VectorRuntime(
                mode="managed-docker",
                url=runtime.url,
                reason=runtime.reason,
                lifecycle_managed=True,
            )

    # Managed binary (or sqlite-vec fallback).
    binary = BinaryBackend(config)
    if not ensure:
        st = binary.status()
        return VectorRuntime(
            mode="managed-binary",
            url=st.get("url"),
            reason="managed binary",
            lifecycle_managed=True,
        )
    resolution = binary.ensure_running()
    if resolution.fallback or not resolution.url:
        return VectorRuntime(
            mode="sqlite-vec",
            provider_override="sqlite-vec",
            reason=resolution.reason or "managed qdrant unavailable",
        )
    return VectorRuntime(
        mode="managed-binary",
        url=resolution.url,
        reason=resolution.reason or "started",
        lifecycle_managed=True,
    )


__all__ = [
    "BinaryBackend",
    "DockerBackend",
    "RuntimeBackend",
    "VectorRuntime",
    "external_qdrant_url",
    "resolve_vector_runtime",
    "select_backend",
]
