"""``docmancer qdrant`` CLI group for Qdrant runtime control.

The command is config-aware and delegates to the unified runtime seam
(:mod:`docmancer.runtime.backends`):

* when ``vector_store.url`` / ``DOCMANCER_QDRANT_URL`` is set, it reports the
  external runtime and refuses lifecycle mutations;
* when managed Docker is effective, it delegates to the Docker backend;
* otherwise it preserves the legacy docmancer-owned local binary manager.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import click


def _manager():
    from docmancer.runtime.qdrant_manager import QdrantManager

    return QdrantManager()


def _load_runtime_config(config_path: str | None):
    from docmancer.cli.commands import _effective_config, _load_config

    return _load_config(_effective_config(config_path))


def _print_docker_compose_snippet(config: Any | None = None) -> None:
    from docmancer.core.config import managed_docker_config

    md = managed_docker_config(config) if config is not None else managed_docker_config(None)
    gpu = md.gpu
    image = md.image or ("qdrant/qdrant:gpu-nvidia-latest" if gpu else "qdrant/qdrant:latest")
    http_port = md.http_port
    grpc_port = md.grpc_port
    storage = md.storage_path or "./qdrant_storage"
    gpu_block = "\n    deploy:\n      resources:\n        reservations:\n          devices:\n            - driver: nvidia\n              count: all\n              capabilities: [gpu]" if gpu else ""
    gpu_env = "\n      QDRANT__GPU__INDEXING: \"1\"" if gpu else ""
    click.echo(
        textwrap.dedent(
            f"""\
            # Save this to docker-compose.yml and run `docker compose up -d`.
            services:
              qdrant:
                image: {image}
                ports:
                  - "{http_port}:6333"
                  - "{grpc_port}:6334"
                volumes:
                  - {storage}:/qdrant/storage
                environment:
                  QDRANT__TELEMETRY_DISABLED: "true"{gpu_env}{gpu_block}
            """
        )
    )


@click.group(name="qdrant", help="Inspect and control the configured Qdrant runtime.")
def qdrant_group() -> None:
    pass


@qdrant_group.command("up")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
@click.option("--port", default=None, type=int, help="Legacy binary mode: start on a specific port.")
@click.option("--docker", is_flag=True, help="Print a docker-compose snippet instead of starting a runtime.")
def qdrant_up_cmd(config_path: str | None, port: int | None, docker: bool) -> None:
    """Start the configured Qdrant runtime."""
    from docmancer.runtime.backends import DockerBackend, external_qdrant_url, select_backend
    from docmancer.runtime._util import url_healthy

    config = _load_runtime_config(config_path)
    if docker:
        _print_docker_compose_snippet(config)
        return

    external_url = external_qdrant_url(config)
    if external_url:
        state = "healthy" if url_healthy(external_url) else "not healthy"
        click.echo(
            f"Qdrant is configured as external at {external_url}; lifecycle is not managed here ({state})."
        )
        return

    backend = select_backend(config)
    if isinstance(backend, DockerBackend):
        runtime = backend.ensure_running()
        if runtime is None:
            click.echo("No managed Docker runtime is enabled by config.")
            return
        click.echo(
            f"qdrant Docker running at {runtime.url} "
            f"(container={runtime.container_name}, reason={runtime.reason})"
        )
        return

    # Legacy binary: start directly so --port is honored.
    mgr = _manager()
    res = mgr.start(port=port)
    if res.fallback or not res.url:
        click.secho(f"failed to start managed qdrant: {res.reason}", fg="red", err=True)
        sys.exit(1)
    click.echo(f"qdrant running at {res.url} (pid {res.pid})")


@qdrant_group.command("down")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
def qdrant_down_cmd(config_path: str | None) -> None:
    """Stop the configured Docmancer-managed Qdrant runtime.

    External Qdrant URLs are never stopped. Docker mode only stops containers
    carrying Docmancer ownership labels and preserves the container and volume.
    """
    from docmancer.runtime.backends import DockerBackend, external_qdrant_url, select_backend

    config = _load_runtime_config(config_path)
    external_url = external_qdrant_url(config)
    if external_url:
        click.echo(f"Qdrant is configured as external at {external_url}; not stopping it.")
        return

    backend = select_backend(config)
    stopped = bool(backend and backend.stop())
    if isinstance(backend, DockerBackend):
        if stopped:
            click.echo("stopped Docmancer-managed Qdrant Docker container")
        else:
            click.echo("no running Docmancer-managed Qdrant Docker container was found")
        return
    if stopped:
        click.echo("stopped managed qdrant")
    else:
        click.echo("no docmancer-managed qdrant was running")


@qdrant_group.command("status")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON status.")
def qdrant_status_cmd(config_path: str | None, as_json: bool) -> None:
    """Report the effective Qdrant runtime status."""
    from docmancer.runtime.backends import DockerBackend, external_qdrant_url, select_backend
    from docmancer.runtime._util import url_healthy

    config = _load_runtime_config(config_path)
    external_url = external_qdrant_url(config)

    if external_url:
        st = {
            "mode": "external",
            "url": external_url,
            "healthy": url_healthy(external_url),
            "lifecycle_managed": False,
        }
    else:
        backend = select_backend(config)
        mode = "managed-docker" if isinstance(backend, DockerBackend) else "managed-binary"
        base = backend.status() if backend else {}
        st = {"mode": mode, "lifecycle_managed": True, **base}

    if as_json:
        click.echo(json.dumps(st, indent=2, sort_keys=True))
        return

    for key, value in st.items():
        click.echo(f"{key + ':':<20} {value}")


@qdrant_group.command("upgrade")
@click.option("--binary", "binary_path", type=click.Path(exists=True), help="Path to a pre-staged qdrant binary.")
@click.option("--force", is_flag=True, help="Skip the running-process safety check.")
def qdrant_upgrade_cmd(binary_path: str | None, force: bool) -> None:
    """Replace the legacy managed binary in-place.

    Docker-managed Qdrant is upgraded by changing the configured image and
    recreating the container manually; this command intentionally only handles
    the legacy local binary manager.
    """
    mgr = _manager()
    st = mgr.status()
    if st["alive"] and st["owned"] and not force:
        click.secho(
            "qdrant is running; stop it first with `docmancer qdrant down` or pass --force.",
            fg="red",
            err=True,
        )
        sys.exit(1)
    if binary_path:
        target = mgr.paths.binary
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(binary_path).read_bytes())
        target.chmod(0o755)
        click.echo(f"installed {binary_path} -> {target}")
    else:
        if mgr.paths.binary.exists():
            mgr.paths.binary.unlink()
        binary = mgr.resolve_binary()
        if binary is None:
            click.secho("could not acquire a qdrant binary for this platform.", fg="red", err=True)
            sys.exit(1)
        click.echo(f"installed pinned qdrant at {binary}")


@qdrant_group.command("logs")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
@click.option("-n", "--lines", default=200, type=int, help="Lines to show.")
@click.option("--stderr", is_flag=True, help="Legacy binary mode: show stderr instead of stdout.")
def qdrant_logs_cmd(config_path: str | None, lines: int, stderr: bool) -> None:
    """Show recent log output from the configured Qdrant runtime."""
    from docmancer.runtime.backends import (
        BinaryBackend,
        DockerBackend,
        external_qdrant_url,
        select_backend,
    )
    from docmancer.runtime.qdrant_docker import ManagedDockerError

    config = _load_runtime_config(config_path)
    external_url = external_qdrant_url(config)
    if external_url:
        click.echo(f"Qdrant is configured as external at {external_url}; logs are not available through Docmancer.")
        return

    backend = select_backend(config)
    if isinstance(backend, DockerBackend):
        try:
            click.echo(backend.logs(lines))
        except ManagedDockerError as exc:
            click.echo(str(exc), err=True)
            sys.exit(1)
        return

    if isinstance(backend, BinaryBackend):
        out = backend.logs(lines, stderr=stderr)
        if not out:
            click.echo("no log output available")
            return
        click.echo(out)
