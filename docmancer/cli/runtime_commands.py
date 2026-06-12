"""``docmancer runtime`` diagnostics for config-gated local runtimes."""
from __future__ import annotations

import json
import subprocess
import sys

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
    from docmancer.runtime.qdrant_docker import docker_runtime_status, managed_docker_enabled

    emb_options = dict(getattr(config.embeddings, "options", {}) or {})
    runtime_gpu = bool(getattr(getattr(config.runtime, "gpu", None), "enabled", False))
    status = {
        "runtime_gpu_enabled": runtime_gpu,
        "embeddings_cuda_effective": bool(emb_options.get("cuda", runtime_gpu)),
        "embeddings_options": emb_options,
        "vector_store_provider": config.vector_store.provider,
        "vector_store_url": config.vector_store.url,
        "managed_docker_effective": managed_docker_enabled(config),
        "qdrant_docker": docker_runtime_status(config),
    }
    if as_json:
        click.echo(json.dumps(status, indent=2, sort_keys=True))
        return
    click.echo(f"runtime.gpu.enabled:       {status['runtime_gpu_enabled']}")
    click.echo(f"FastEmbed CUDA effective:  {status['embeddings_cuda_effective']}")
    click.echo(f"vector_store.provider:     {status['vector_store_provider']}")
    click.echo(f"vector_store.url:          {status['vector_store_url']}")
    click.echo(f"managed Docker effective:  {status['managed_docker_effective']}")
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
    from docmancer.runtime.qdrant_docker import ensure_managed_qdrant_docker

    runtime = ensure_managed_qdrant_docker(config)
    if runtime is None:
        click.echo("No managed Docker runtime is enabled by config.")
        return
    click.echo(
        f"Qdrant Docker ready at {runtime.url} "
        f"(container={runtime.container_name}, reason={runtime.reason})"
    )


@runtime_group.command("stop")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
def runtime_stop_cmd(config_path: str | None) -> None:
    """Stop Docmancer-managed runtimes without deleting containers or volumes."""
    config = _load_config(_effective_config(config_path))
    from docmancer.runtime.qdrant_docker import stop_managed_qdrant_docker

    stopped = stop_managed_qdrant_docker(config)
    if stopped:
        click.echo("Stopped Docmancer-managed Qdrant Docker container.")
    else:
        click.echo("No running Docmancer-managed Qdrant Docker container was found.")


@runtime_group.command("logs")
@click.option("--config", "config_path", default=None, help="Path to docmancer.yaml.")
@click.option("-n", "--lines", default=200, type=int, help="Lines to show.")
def runtime_logs_cmd(config_path: str | None, lines: int) -> None:
    """Show logs for the configured managed Docker Qdrant container."""
    config = _load_config(_effective_config(config_path))
    options = getattr(config.vector_store, "options", {}) or {}
    managed = options.get("managed_docker") or {} if isinstance(options, dict) else {}
    name = str(managed.get("name") or "qdrant-gpu") if isinstance(managed, dict) else "qdrant-gpu"
    proc = subprocess.run(
        ["docker", "logs", f"--tail={int(lines)}", name],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        click.echo((proc.stderr or proc.stdout).strip(), err=True)
        sys.exit(proc.returncode)
    click.echo(proc.stdout.rstrip())
