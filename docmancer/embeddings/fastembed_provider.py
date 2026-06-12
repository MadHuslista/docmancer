"""FastEmbed-backed local embeddings provider (dense + optional sparse)."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .base import EmbeddingsCache, EmbeddingsProvider, SparseEmbeddings

if TYPE_CHECKING:
    from docmancer.core.config import EmbeddingsConfig

logger = logging.getLogger(__name__)


def _fastembed_cache_dir() -> str | None:
    override = os.environ.get("DOCMANCER_FASTEMBED_CACHE_DIR")
    if override:
        return str(Path(override).expanduser())
    return str(Path.home() / ".docmancer" / "models")


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _config_options(config: "EmbeddingsConfig") -> dict[str, Any]:
    options = getattr(config, "options", {}) or {}
    return dict(options) if isinstance(options, dict) else {}


def _fastembed_cuda_requested(config: "EmbeddingsConfig") -> bool:
    """Return True when FastEmbed should request ONNX Runtime CUDA execution.

    Config is authoritative when ``embeddings.options.cuda`` is present. The
    legacy ``DOCMANCER_FASTEMBED_CUDA`` environment variable remains supported
    for backward-compatible shell workflows.
    """
    options = _config_options(config)
    if "cuda" in options:
        return _truthy(options.get("cuda"))
    return _truthy(os.environ.get("DOCMANCER_FASTEMBED_CUDA"))


def _fastembed_cuda_providers(config: "EmbeddingsConfig") -> list[str]:
    options = _config_options(config)
    providers = options.get("cuda_providers") or [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    if isinstance(providers, str):
        return [item.strip() for item in providers.split(",") if item.strip()]
    if isinstance(providers, (list, tuple)):
        return [str(item) for item in providers if str(item).strip()]
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _should_preload_onnxruntime_cuda(config: "EmbeddingsConfig") -> bool:
    options = _config_options(config)
    if "preload_onnxruntime_cuda" in options:
        return _truthy(options.get("preload_onnxruntime_cuda"))
    return True


def _preload_onnxruntime_cuda_libraries() -> None:
    """Preload CUDA/cuDNN libraries installed through onnxruntime-gpu extras.

    This is needed when CUDA/cuDNN are installed as Python packages, e.g.:

        pip install "onnxruntime-gpu[cuda,cudnn]"

    Without this preload, ONNX Runtime may fail with errors like:
        libcudnn.so.9: cannot open shared object file
    """
    try:
        import onnxruntime as ort  # type: ignore

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
    except Exception as exc:
        logger.warning("Failed to preload ONNX Runtime CUDA/cuDNN libraries: %s", exc)


class FastEmbedProvider(EmbeddingsProvider):
    """Local dense embeddings via FastEmbed.

    Sparse SPLADE is loaded lazily on first ``embed_sparse`` call so the
    dense-only path stays cheap.
    """

    name = "fastembed"

    def __init__(self, config: "EmbeddingsConfig") -> None:
        self._config = config
        self.model_name = config.model
        # Treat the config dimension as a *hint* only. The real dimension
        # comes from probing the loaded ONNX model on first use, because
        # FastEmbed's model registry can resolve a configured name to a
        # different ONNX artifact (different size/quantisation), and we
        # must not trust a stale or speculative value when sizing the
        # Qdrant collection.
        self.dimensions = int(config.dimensions or 768)
        self._dimensions_resolved = False
        self.max_batch_size = int(getattr(config, "batch_size", 64) or 64)
        self._dense: Any | None = None
        self._sparse: Any | None = None
        self.cache = EmbeddingsCache(config.cache)

    @property
    def sparse_model_name(self) -> str:
        return self._config.sparse_model or "prithivida/Splade_PP_en_v1"

    def _ensure_dense(self) -> Any:
        if self._dense is None:
            try:
                from fastembed import TextEmbedding  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "fastembed is required for the FastEmbed provider; "
                    "reinstall docmancer; this dependency ships in core."
                ) from exc

            cache_dir = _fastembed_cache_dir()
            if cache_dir and not Path(cache_dir).exists() and not os.environ.get("HF_TOKEN"):
                logger.warning(
                    "FastEmbed first run may download dense and sparse models from Hugging Face. "
                    "HF_TOKEN is not set; set a read token if downloads are slow or throttled."
                )

            dense_kwargs: dict[str, Any] = {
                "model_name": self.model_name,
                "cache_dir": cache_dir,
            }

            if _fastembed_cuda_requested(self._config):
                if _should_preload_onnxruntime_cuda(self._config):
                    _preload_onnxruntime_cuda_libraries()
                dense_kwargs["providers"] = _fastembed_cuda_providers(self._config)
                logger.warning(
                    "FastEmbed CUDA execution requested via config/env; using providers=%s",
                    dense_kwargs["providers"],
                )

            self._dense = TextEmbedding(**dense_kwargs)
            self._resolve_dimension(self._dense)

        return self._dense

    def _resolve_dimension(self, dense: Any) -> None:
        """Probe the loaded model so ``self.dimensions`` reflects reality.

        Called once after ``TextEmbedding`` is constructed. We try metadata
        first (cheap), then fall back to a single throwaway embedding. If
        both fail we keep the config hint; ingest will still catch any
        mismatch when it asserts upserts landed.
        """
        if self._dimensions_resolved:
            return
        try:
            for vec in dense.embed(["dim-probe"]):
                resolved = int(len(list(vec)))
                if resolved > 0:
                    self.dimensions = resolved
                break
        except Exception:
            pass
        self._dimensions_resolved = True

    def _ensure_sparse(self) -> Any:
        if self._sparse is None:
            try:
                from fastembed import SparseTextEmbedding  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "fastembed[sparse] / SparseTextEmbedding is required for sparse embeddings"
                ) from exc

            model = self._config.sparse_model or "prithivida/Splade_PP_en_v1"
            sparse_kwargs: dict[str, Any] = {
                "model_name": model,
                "cache_dir": _fastembed_cache_dir(),
            }

            if _fastembed_cuda_requested(self._config):
                if _should_preload_onnxruntime_cuda(self._config):
                    _preload_onnxruntime_cuda_libraries()
                sparse_kwargs["providers"] = _fastembed_cuda_providers(self._config)
                logger.warning(
                    "FastEmbed sparse CUDA execution requested via config/env; using providers=%s",
                    sparse_kwargs["providers"],
                )

            self._sparse = SparseTextEmbedding(**sparse_kwargs)

        return self._sparse

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_dense()
        # FastEmbed's TextEmbedding.embed returns a generator of numpy arrays.
        return [list(map(float, v)) for v in model.embed(texts, batch_size=self.max_batch_size)]

    def embed_query(self, query: str) -> list[float]:
        model = self._ensure_dense()
        # Some FastEmbed models have a dedicated query_embed for prefix tokens.
        if hasattr(model, "query_embed"):
            for vec in model.query_embed([query]):
                return [float(x) for x in vec]
        return self.embed([query])[0]

    def embed_sparse(self, texts: list[str]) -> list[SparseEmbeddings]:
        if not texts:
            return []
        model = self._ensure_sparse()
        out: list[SparseEmbeddings] = []
        for raw in model.embed(texts, batch_size=self.max_batch_size):
            indices = [int(i) for i in getattr(raw, "indices", [])]
            values = [float(v) for v in getattr(raw, "values", [])]
            out.append(SparseEmbeddings(indices=indices, values=values))
        return out

    def embed_sparse_query(self, query: str) -> SparseEmbeddings:
        model = self._ensure_sparse()
        emb_iter = (
            model.query_embed([query]) if hasattr(model, "query_embed") else model.embed([query])
        )
        for raw in emb_iter:
            return SparseEmbeddings(
                indices=[int(i) for i in getattr(raw, "indices", [])],
                values=[float(v) for v in getattr(raw, "values", [])],
            )
        return SparseEmbeddings(indices=[], values=[])

    def health_check(self) -> bool:
        try:
            self._ensure_dense()
            return True
        except Exception:
            return False
