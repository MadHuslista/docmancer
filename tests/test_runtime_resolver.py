"""Tests for the single vector-runtime resolver (docmancer/runtime/backends.py)."""
from __future__ import annotations

import pytest

from docmancer.core.config import DocmancerConfig
from docmancer.runtime import backends
from docmancer.runtime.qdrant_docker import DockerQdrantRuntime
from docmancer.runtime.qdrant_manager import QdrantResolution


@pytest.fixture(autouse=True)
def _no_external_env(monkeypatch):
    monkeypatch.delenv("DOCMANCER_QDRANT_URL", raising=False)


def test_non_qdrant_provider():
    c = DocmancerConfig(vector_store={"provider": "sqlite-vec"})
    r = backends.resolve_vector_runtime(c, ensure=False)
    assert r.mode == "configured"


def test_external_env(monkeypatch):
    monkeypatch.setenv("DOCMANCER_QDRANT_URL", "http://ext:6333")
    r = backends.resolve_vector_runtime(DocmancerConfig(vector_store={"provider": "qdrant"}), ensure=False)
    assert r.mode == "external"
    assert r.url == "http://ext:6333"


def test_external_config_url():
    c = DocmancerConfig(vector_store={"provider": "qdrant", "url": "http://cfg:6333"})
    assert backends.resolve_vector_runtime(c, ensure=False).mode == "external"


def test_managed_docker_ensure(monkeypatch):
    c = DocmancerConfig(
        vector_store={"provider": "qdrant", "options": {"managed_docker": {"enabled": True, "gpu": False}}}
    )
    monkeypatch.setattr(
        backends.DockerBackend,
        "ensure_running",
        lambda self: DockerQdrantRuntime(
            url="http://localhost:6333", container_name="x", image="i", started=True, reason="created"
        ),
    )
    r = backends.resolve_vector_runtime(c, ensure=True)
    assert r.mode == "managed-docker"
    assert r.url == "http://localhost:6333"
    assert r.lifecycle_managed is True


def test_binary_started(monkeypatch):
    c = DocmancerConfig(vector_store={"provider": "qdrant"})
    monkeypatch.setattr(
        backends.BinaryBackend,
        "ensure_running",
        lambda self: QdrantResolution(url="http://localhost:6333", managed=True, reason="started"),
    )
    r = backends.resolve_vector_runtime(c, ensure=True)
    assert r.mode == "managed-binary"
    assert r.url == "http://localhost:6333"


def test_binary_fallback_to_sqlite(monkeypatch):
    c = DocmancerConfig(vector_store={"provider": "qdrant"})
    monkeypatch.setattr(
        backends.BinaryBackend,
        "ensure_running",
        lambda self: QdrantResolution(url=None, managed=False, fallback=True, reason="no-binary"),
    )
    r = backends.resolve_vector_runtime(c, ensure=True)
    assert r.mode == "sqlite-vec"
    assert r.provider_override == "sqlite-vec"


def test_select_backend_docker():
    c = DocmancerConfig(
        vector_store={"provider": "qdrant", "options": {"managed_docker": {"enabled": True, "gpu": False}}}
    )
    assert isinstance(backends.select_backend(c), backends.DockerBackend)


def test_select_backend_binary():
    c = DocmancerConfig(vector_store={"provider": "qdrant"})
    assert isinstance(backends.select_backend(c), backends.BinaryBackend)


def test_select_backend_external_is_none(monkeypatch):
    monkeypatch.setenv("DOCMANCER_QDRANT_URL", "http://ext:6333")
    assert backends.select_backend(DocmancerConfig(vector_store={"provider": "qdrant"})) is None
