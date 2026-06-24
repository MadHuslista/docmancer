"""Tests for typed config models and parse helpers (G4/C1)."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from docmancer.core.config import (
    DocmancerConfig,
    EmbeddingsOptions,
    ManagedDockerConfig,
    count_wait_seconds,
    embeddings_options,
    managed_docker_config,
)


def test_managed_docker_defaults():
    m = ManagedDockerConfig()
    assert m.enabled is False
    assert m.gpu is True
    assert m.name == "qdrant-gpu"
    assert m.http_port == 6333
    assert m.grpc_port == 6334
    assert m.runtime == "nvidia"
    assert m.gpus == "all"


def test_managed_docker_typo_forbidden():
    with pytest.raises(ValidationError):
        ManagedDockerConfig(htttp_port=1)


def test_embeddings_options_defaults_are_none():
    eo = EmbeddingsOptions()
    assert eo.cuda is None
    assert eo.preload_onnxruntime_cuda is None
    assert eo.cuda_providers is None


def test_embeddings_options_provider_string_split():
    assert EmbeddingsOptions(cuda_providers="A, B ,C").cuda_providers == ["A", "B", "C"]
    assert EmbeddingsOptions(cuda_providers=["X"]).cuda_providers == ["X"]


def test_embeddings_options_typo_forbidden():
    with pytest.raises(ValidationError):
        EmbeddingsOptions(cudaa=True)


def test_managed_docker_config_helper():
    c = DocmancerConfig(
        vector_store={"provider": "qdrant", "options": {"managed_docker": {"enabled": True, "gpu": False}}}
    )
    md = managed_docker_config(c)
    assert md.enabled is True
    assert md.gpu is False


def test_managed_docker_config_helper_missing_defaults():
    c = DocmancerConfig(vector_store={"provider": "qdrant"})
    assert managed_docker_config(c).enabled is False


def test_embeddings_options_helper():
    c = DocmancerConfig(embeddings={"options": {"cuda": True}})
    assert embeddings_options(c).cuda is True


def test_count_wait_seconds_priority(monkeypatch):
    monkeypatch.delenv("DOCMANCER_VECTOR_COUNT_WAIT_SEC", raising=False)
    c = DocmancerConfig(vector_store={"provider": "qdrant", "options": {"count_wait_sec": 7}})
    assert count_wait_seconds(c) == 7.0


def test_count_wait_seconds_env(monkeypatch):
    monkeypatch.setenv("DOCMANCER_VECTOR_COUNT_WAIT_SEC", "3")
    assert count_wait_seconds(DocmancerConfig()) == 3.0


def test_count_wait_seconds_default(monkeypatch):
    monkeypatch.delenv("DOCMANCER_VECTOR_COUNT_WAIT_SEC", raising=False)
    assert count_wait_seconds(DocmancerConfig()) == 10.0


def test_count_wait_seconds_invalid_uses_default(monkeypatch):
    monkeypatch.setenv("DOCMANCER_VECTOR_COUNT_WAIT_SEC", "not-a-number")
    assert count_wait_seconds(DocmancerConfig()) == 10.0
