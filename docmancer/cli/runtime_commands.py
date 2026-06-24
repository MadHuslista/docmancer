"""``docmancer runtime`` diagnostics for config-gated local runtimes."""
from __future__ import annotations

import json

import click

from docmancer.cli.commands import _effective_config, _load_config


@click.group(name="runtime", help="Inspect and control config-gated managed runtimes.")
def runtime_group() -> None:
    pass


@runtime_group.command("status")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON status.")
def runtime_status_cmd(config_path: str | None, as_json: bool) -> None:
    """Show runtime GPU, FastEmbed CUDA, and managed Qdrant Docker status."""
    config = _load_config(_effective_config(config_path))
    from docmancer.core.config import embeddings_options
    from docmancer.runtime.qdrant_docker import docker_runtime_status, managed_docker_status

    emb = embeddings_options(config)
    runtime_gpu = bool(getattr(getattr(config.runtime, "gpu", None), "enabled", False))
    md_active, md_reason = managed_docker_status(config)
    status = {
        "runtime_gpu_enabled": runtime_gpu,
        "embeddings_cuda_effective": bool(emb.cuda if emb.cuda is not None else runtime_gpu),
        "embeddings_options": emb.model_dump(),
        "vector_store_provider": config.vector_store.provider,
        "vector_store_url": config.vector_store.url,
        "managed_docker_effective": md_active,
        "managed_docker_reason": md_reason,
        "qdrant_docker": docker_runtime_status(config),
    }
    if as_json:
        click.echo(json.dumps(status, indent=2, sort_keys=True))
        return
    click.echo(f"runtime.gpu.enabled:       {status['runtime_gpu_enabled']}")
    click.echo(f"FastEmbed CUDA effective:  {status['embeddings_cuda_effective']}")
    click.echo(f"vector_store.provider:     {status['vector_store_provider']}")
    click.echo(f"vector_store.url:          {status['vector_store_url']}")
    click.echo(f"managed Docker effective:  {status['managed_docker_effective']} ({md_reason})")
    q = status["qdrant_docker"]
    click.echo("\nQdrant Docker:")
    for key in ["container", "exists", "running", "owned", "healthy", "url", "image", "id"]:
        if key in q:
            click.echo(f"  {key + ':':<12} {q[key]}")


@runtime_group.command("start")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
def runtime_start_cmd(config_path: str | None) -> None:
    """Start configured managed runtimes."""
    config = _load_config(_effective_config(config_path))
    from docmancer.runtime.backends import resolve_vector_runtime
    from docmancer.runtime.qdrant_docker import ManagedDockerError

    try:
        runtime = resolve_vector_runtime(config, ensure=True)
    except ManagedDockerError as exc:
        click.secho(str(exc), fg="red", err=True)
        raise SystemExit(1) from exc

    if not runtime.lifecycle_managed:
        click.echo(f"No managed runtime to start (mode={runtime.mode}, reason={runtime.reason}).")
        return
    click.echo(f"Qdrant ready at {runtime.url} (mode={runtime.mode}, reason={runtime.reason})")


@runtime_group.command("stop")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
def runtime_stop_cmd(config_path: str | None) -> None:
    """Stop Docmancer-managed runtimes without deleting containers or volumes."""
    config = _load_config(_effective_config(config_path))
    from docmancer.runtime.backends import select_backend

    backend = select_backend(config)
    if backend and backend.stop():
        click.echo("Stopped Docmancer-managed Qdrant runtime.")
    else:
        click.echo("No running Docmancer-managed Qdrant runtime was found.")


@runtime_group.command("logs")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
@click.option("-n", "--lines", default=200, type=int, help="Lines to show.")
def runtime_logs_cmd(config_path: str | None, lines: int) -> None:
    """Show logs for the configured managed Docker Qdrant container."""
    config = _load_config(_effective_config(config_path))
    from docmancer.runtime.backends import DockerBackend, select_backend
    from docmancer.runtime.qdrant_docker import ManagedDockerError

    backend = select_backend(config)
    if not isinstance(backend, DockerBackend):
        click.echo("No managed Docker runtime is configured.")
        return
    try:
        click.echo(backend.logs(lines))
    except ManagedDockerError as exc:
        click.echo(str(exc), err=True)
        raise SystemExit(1) from exc
