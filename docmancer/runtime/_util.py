"""Shared primitives for the runtime backends.

These helpers were previously duplicated across ``qdrant_docker.py`` and
``qdrant_manager.py`` (and re-implemented again in the CLI and ``doctor``).
Keeping a single copy here is the de-duplication called for in the
architecture review (G3): one home resolver, one bool coercion, one set of
network probes.
"""
from __future__ import annotations

import os
import socket
import time
import urllib.request
from pathlib import Path
from typing import Any

_DEFAULT_HEALTH_PATHS = ("/healthz", "/readyz", "/")


def docmancer_home() -> Path:
    """Return the docmancer home directory (``$DOCMANCER_HOME`` or ``~/.docmancer``).

    Callers that need a subdirectory (e.g. the binary manager's ``qdrant``
    folder) append it themselves.
    """
    override = os.environ.get("DOCMANCER_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".docmancer"


def coerce_bool(value: Any) -> bool:
    """Coerce config/env values to bool.

    ``True`` for real booleans that are true and for the strings
    ``1/true/yes/on`` (case-insensitive); ``False`` otherwise.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if a TCP connection to ``host:port`` succeeds."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        try:
            sock.connect((host, int(port)))
            return True
        except (ConnectionRefusedError, socket.timeout, OSError):
            return False


def url_healthy(url: str, timeout_s: float = 2.0, paths: tuple[str, ...] = _DEFAULT_HEALTH_PATHS) -> bool:
    """Single-shot health probe: True if any ``url+path`` returns 2xx."""
    for path in paths:
        try:
            with urllib.request.urlopen(f"{url}{path}", timeout=timeout_s) as resp:
                if 200 <= int(resp.status) < 300:
                    return True
        except Exception:
            pass
    return False


def wait_for_health(
    url: str,
    timeout_s: float,
    paths: tuple[str, ...] = _DEFAULT_HEALTH_PATHS,
    *,
    interval_s: float = 0.5,
) -> bool:
    """Poll ``url`` until a health path returns 2xx or ``timeout_s`` elapses."""
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if url_healthy(url, timeout_s=2.0, paths=paths):
            return True
        time.sleep(interval_s)
    return False


__all__ = [
    "coerce_bool",
    "docmancer_home",
    "port_in_use",
    "url_healthy",
    "wait_for_health",
]
