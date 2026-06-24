"""Tests for `docmancer runtime` / `docmancer qdrant` CLI dispatch (mocked)."""
from __future__ import annotations

import json

from click.testing import CliRunner

from docmancer.cli.qdrant_commands import qdrant_group
from docmancer.cli.runtime_commands import runtime_group


def _write_cfg(tmp_path, body: str):
    cfg = tmp_path / "docmancer.yaml"
    cfg.write_text(body)
    return str(cfg)


def test_runtime_status_reports_g5_reason(monkeypatch, tmp_path):
    # GPU-managed docker but runtime.gpu disabled -> inactive with a reason.
    cfg = _write_cfg(
        tmp_path,
        "vector_store:\n  provider: qdrant\n  options:\n    managed_docker:\n      enabled: true\n      gpu: true\n",
    )
    import docmancer.runtime.qdrant_docker as qd

    monkeypatch.setattr(qd, "_inspect_container", lambda name: None)
    result = CliRunner().invoke(runtime_group, ["status", "--config", cfg, "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["managed_docker_effective"] is False
    assert "runtime.gpu.enabled" in data["managed_docker_reason"]


def test_runtime_start_reports_runtime(monkeypatch, tmp_path):
    cfg = _write_cfg(tmp_path, "vector_store:\n  provider: qdrant\n")
    from docmancer.runtime import backends

    monkeypatch.setattr(
        backends,
        "resolve_vector_runtime",
        lambda c, ensure=True: backends.VectorRuntime(
            mode="managed-binary", url="http://localhost:6333", reason="started", lifecycle_managed=True
        ),
    )
    result = CliRunner().invoke(runtime_group, ["start", "--config", cfg])
    assert result.exit_code == 0, result.output
    assert "ready at http://localhost:6333" in result.output


def test_qdrant_status_external(monkeypatch, tmp_path):
    cfg = _write_cfg(tmp_path, "vector_store:\n  provider: qdrant\n  url: http://ext:6333\n")
    monkeypatch.setattr("docmancer.runtime._util.url_healthy", lambda *a, **k: True)
    result = CliRunner().invoke(qdrant_group, ["status", "--config", cfg, "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["mode"] == "external"
    assert data["healthy"] is True


def test_qdrant_down_external_refuses(monkeypatch, tmp_path):
    cfg = _write_cfg(tmp_path, "vector_store:\n  provider: qdrant\n  url: http://ext:6333\n")
    result = CliRunner().invoke(qdrant_group, ["down", "--config", cfg])
    assert result.exit_code == 0
    assert "not stopping" in result.output


def test_qdrant_up_docker_snippet(tmp_path):
    cfg = _write_cfg(
        tmp_path,
        "vector_store:\n  provider: qdrant\n  options:\n    managed_docker:\n      gpu: false\n",
    )
    result = CliRunner().invoke(qdrant_group, ["up", "--docker", "--config", cfg])
    assert result.exit_code == 0
    assert "docker-compose.yml" in result.output
    assert "qdrant/qdrant:latest" in result.output
