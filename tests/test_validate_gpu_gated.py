"""GPU-gated integration check. Skipped unless a CUDA stack is actually present.

Runs only when onnxruntime exposes CUDAExecutionProvider (i.e. the ``[gpu]``
extra is installed and a working GPU is visible). On CPU-only / CI hosts it
skips cleanly, mirroring scripts/manual/validate_gpu.sh.
"""
from __future__ import annotations

import shutil
import subprocess

import pytest

from docmancer.embeddings import fastembed_provider as fp


def _gpu_available() -> bool:
    if not fp._cuda_execution_available():
        return False
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _gpu_available(), reason="no usable CUDA stack present")


def test_cuda_execution_provider_present():
    import onnxruntime as ort

    assert "CUDAExecutionProvider" in ort.get_available_providers()


def test_fastembed_requests_cuda_when_available(tmp_path):
    from docmancer.core.config import EmbeddingsConfig

    prov = fp.FastEmbedProvider(EmbeddingsConfig(cache=str(tmp_path), options={"cuda": True}))
    calls = []
    prov._build_with_cuda_fallback(lambda **kw: calls.append(kw) or "M", {"model_name": "m"}, label="dense")
    assert calls[0].get("providers")
