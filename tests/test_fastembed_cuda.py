"""Tests for FastEmbed CUDA selection and graceful CPU fallback (G1)."""
from __future__ import annotations

from docmancer.core.config import EmbeddingsConfig
from docmancer.embeddings import fastembed_provider as fp


def _cfg(tmp_path, **options):
    return EmbeddingsConfig(cache=str(tmp_path), options=options)


def test_cuda_requested_config_overrides_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCMANCER_FASTEMBED_CUDA", "1")
    assert fp._fastembed_cuda_requested(_cfg(tmp_path, cuda=False)) is False


def test_cuda_requested_env_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCMANCER_FASTEMBED_CUDA", "yes")
    assert fp._fastembed_cuda_requested(_cfg(tmp_path)) is True


def test_cuda_requested_default_off(monkeypatch, tmp_path):
    monkeypatch.delenv("DOCMANCER_FASTEMBED_CUDA", raising=False)
    assert fp._fastembed_cuda_requested(_cfg(tmp_path)) is False


def test_providers_parsing(tmp_path):
    assert fp._fastembed_cuda_providers(_cfg(tmp_path, cuda_providers="A,B")) == ["A", "B"]
    assert fp._fastembed_cuda_providers(_cfg(tmp_path, cuda_providers=["X"])) == ["X"]
    assert fp._fastembed_cuda_providers(_cfg(tmp_path)) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_preload_toggle(tmp_path):
    assert fp._should_preload_onnxruntime_cuda(_cfg(tmp_path)) is True
    assert fp._should_preload_onnxruntime_cuda(_cfg(tmp_path, preload_onnxruntime_cuda=False)) is False


def test_cpu_when_cuda_not_requested(tmp_path):
    prov = fp.FastEmbedProvider(_cfg(tmp_path))
    calls = []
    prov._build_with_cuda_fallback(lambda **kw: calls.append(kw) or "M", {"model_name": "m"}, label="dense")
    assert "providers" not in calls[0]


def test_cpu_fallback_when_cuda_unavailable(monkeypatch, tmp_path):
    prov = fp.FastEmbedProvider(_cfg(tmp_path, cuda=True))
    monkeypatch.setattr(fp, "_cuda_execution_available", lambda: False)
    calls = []
    model = prov._build_with_cuda_fallback(
        lambda **kw: calls.append(kw) or "M", {"model_name": "m"}, label="dense"
    )
    assert model == "M"
    assert "providers" not in calls[0]


def test_cuda_used_when_available(monkeypatch, tmp_path):
    prov = fp.FastEmbedProvider(_cfg(tmp_path, cuda=True, preload_onnxruntime_cuda=False))
    monkeypatch.setattr(fp, "_cuda_execution_available", lambda: True)
    calls = []
    prov._build_with_cuda_fallback(lambda **kw: calls.append(kw) or "M", {"model_name": "m"}, label="dense")
    assert calls[0]["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_cuda_init_failure_retries_cpu(monkeypatch, tmp_path):
    prov = fp.FastEmbedProvider(_cfg(tmp_path, cuda=True, preload_onnxruntime_cuda=False))
    monkeypatch.setattr(fp, "_cuda_execution_available", lambda: True)
    calls = []

    def factory(**kw):
        calls.append(kw)
        if "providers" in kw:
            raise RuntimeError("cuda boom")
        return "CPU"

    out = prov._build_with_cuda_fallback(factory, {"model_name": "m"}, label="dense")
    assert out == "CPU"
    assert len(calls) == 2  # CUDA attempt, then CPU retry
