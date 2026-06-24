"""Tests for the managed Qdrant Docker runtime (docker/subprocess mocked)."""
from __future__ import annotations

import pytest

from docmancer.core.config import DocmancerConfig
from docmancer.runtime import qdrant_docker as qd


def _cfg(managed=None, gpu_runtime=True, url=None):
    vs = {"provider": "qdrant"}
    if url:
        vs["url"] = url
    if managed is not None:
        vs["options"] = {"managed_docker": managed}
    return DocmancerConfig(vector_store=vs, runtime={"gpu": {"enabled": gpu_runtime}})


class _Proc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_status_disabled():
    active, reason = qd.managed_docker_status(_cfg({"enabled": False}))
    assert active is False
    assert "enabled" in reason


def test_status_gpu_coupling_blocks():
    active, reason = qd.managed_docker_status(_cfg({"enabled": True, "gpu": True}, gpu_runtime=False))
    assert active is False
    assert "runtime.gpu.enabled" in reason


def test_status_cpu_container_ignores_gpu_gate():
    active, _ = qd.managed_docker_status(_cfg({"enabled": True, "gpu": False}, gpu_runtime=False))
    assert active is True


def test_disabled_returns_none():
    assert qd.ensure_managed_qdrant_docker(_cfg({"enabled": False})) is None


def test_external_url_deference(monkeypatch):
    monkeypatch.delenv("DOCMANCER_QDRANT_URL", raising=False)
    cfg = _cfg({"enabled": True, "gpu": False}, url="http://ext:6333")
    assert qd.ensure_managed_qdrant_docker(cfg) is None


def test_external_env_deference(monkeypatch):
    monkeypatch.setenv("DOCMANCER_QDRANT_URL", "http://ext:6333")
    cfg = _cfg({"enabled": True, "gpu": False})
    monkeypatch.setattr(qd, "_docker_available", lambda: None)
    assert qd.ensure_managed_qdrant_docker(cfg) is None


def test_refuse_unmanaged_container(monkeypatch):
    monkeypatch.delenv("DOCMANCER_QDRANT_URL", raising=False)
    monkeypatch.setattr(qd, "_docker_available", lambda: None)
    monkeypatch.setattr(
        qd, "_inspect_container", lambda name: {"Config": {"Labels": {}}, "State": {"Running": True}}
    )
    with pytest.raises(qd.ManagedDockerError, match="not Docmancer-managed"):
        qd.ensure_managed_qdrant_docker(_cfg({"enabled": True, "gpu": False}))


def test_port_in_use_errors(monkeypatch):
    monkeypatch.delenv("DOCMANCER_QDRANT_URL", raising=False)
    monkeypatch.setattr(qd, "_docker_available", lambda: None)
    monkeypatch.setattr(qd, "_inspect_container", lambda name: None)
    monkeypatch.setattr(qd, "port_in_use", lambda p, host="127.0.0.1": True)
    with pytest.raises(qd.ManagedDockerError, match="already in use"):
        qd.ensure_managed_qdrant_docker(_cfg({"enabled": True, "gpu": False}))


def test_gpu_argv_and_labels(monkeypatch, tmp_path):
    monkeypatch.delenv("DOCMANCER_QDRANT_URL", raising=False)
    cfg = _cfg({"enabled": True, "gpu": True, "storage_path": str(tmp_path)}, gpu_runtime=True)
    monkeypatch.setattr(qd, "_docker_available", lambda: None)
    monkeypatch.setattr(qd, "_inspect_container", lambda name: None)
    monkeypatch.setattr(qd, "port_in_use", lambda p, host="127.0.0.1": False)
    monkeypatch.setattr(qd, "wait_for_health", lambda url, timeout_s=0, **k: True)
    captured: dict = {}

    def fake_run(args, *, check=False):
        captured["args"] = args
        return _Proc(returncode=0)

    monkeypatch.setattr(qd, "_run", fake_run)
    rt = qd.ensure_managed_qdrant_docker(cfg)
    assert rt is not None and rt.reason == "created"
    args = captured["args"]
    assert "--gpus" in args and "all" in args
    assert "--runtime" in args and "nvidia" in args
    assert "qdrant/qdrant:gpu-nvidia-latest" in args
    assert f"{qd._LABEL_MANAGED}=true" in args
    assert "QDRANT__GPU__INDEXING=1" in args


def test_cpu_argv_has_no_gpu_flags(monkeypatch, tmp_path):
    monkeypatch.delenv("DOCMANCER_QDRANT_URL", raising=False)
    cfg = _cfg({"enabled": True, "gpu": False, "storage_path": str(tmp_path)}, gpu_runtime=False)
    monkeypatch.setattr(qd, "_docker_available", lambda: None)
    monkeypatch.setattr(qd, "_inspect_container", lambda name: None)
    monkeypatch.setattr(qd, "port_in_use", lambda p, host="127.0.0.1": False)
    monkeypatch.setattr(qd, "wait_for_health", lambda url, timeout_s=0, **k: True)
    captured: dict = {}
    monkeypatch.setattr(qd, "_run", lambda args, *, check=False: captured.update(args=args) or _Proc(0))
    qd.ensure_managed_qdrant_docker(cfg)
    assert "--gpus" not in captured["args"]
    assert "qdrant/qdrant:latest" in captured["args"]


def test_health_timeout_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("DOCMANCER_QDRANT_URL", raising=False)
    cfg = _cfg({"enabled": True, "gpu": False, "storage_path": str(tmp_path)}, gpu_runtime=False)
    monkeypatch.setattr(qd, "_docker_available", lambda: None)
    monkeypatch.setattr(qd, "_inspect_container", lambda name: None)
    monkeypatch.setattr(qd, "port_in_use", lambda p, host="127.0.0.1": False)
    monkeypatch.setattr(qd, "wait_for_health", lambda url, timeout_s=0, **k: False)
    monkeypatch.setattr(qd, "_run", lambda args, *, check=False: _Proc(0))
    with pytest.raises(qd.ManagedDockerError, match="did not become healthy"):
        qd.ensure_managed_qdrant_docker(cfg)


def test_stop_only_owned_running(monkeypatch):
    cfg = _cfg({"enabled": True, "gpu": False})
    # Not owned -> no stop.
    monkeypatch.setattr(qd, "_inspect_container", lambda name: {"Config": {"Labels": {}}, "State": {"Running": True}})
    assert qd.stop_managed_qdrant_docker(cfg) is False
    # Owned + running -> stop invoked.
    owned = {
        "Config": {"Labels": {qd._LABEL_MANAGED: "true", qd._LABEL_RUNTIME: qd._LABEL_RUNTIME_VALUE}},
        "State": {"Running": True},
    }
    monkeypatch.setattr(qd, "_inspect_container", lambda name: owned)
    monkeypatch.setattr(qd, "_run", lambda args, *, check=False: _Proc(0))
    assert qd.stop_managed_qdrant_docker(cfg) is True
