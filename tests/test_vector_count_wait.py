"""Tests for vector-count visibility wait + wait=true upsert passthrough (G6/D2)."""
from __future__ import annotations

from docmancer.embeddings import pipeline


class _FakeStore:
    """Returns the count sequence, repeating the last value once exhausted."""

    def __init__(self, counts):
        self._counts = list(counts)
        self.calls = 0

    def count(self, collection):
        value = self._counts[min(self.calls, len(self._counts) - 1)]
        self.calls += 1
        return value


def test_reaches_target_immediately():
    assert pipeline._wait_for_vector_count(_FakeStore([5]), "c", 5) == 5


def test_zero_expected_short_circuits():
    store = _FakeStore([0])
    assert pipeline._wait_for_vector_count(store, "c", 0) == 0
    assert store.calls == 0  # never queried


def test_wait_zero_disables_poll(monkeypatch):
    monkeypatch.setenv("DOCMANCER_VECTOR_COUNT_WAIT_SEC", "0")
    # Below target, but wait=0 returns the current count without polling.
    assert pipeline._wait_for_vector_count(_FakeStore([1]), "c", 5, initial_count=1) == 1


def test_polls_until_target(monkeypatch):
    monkeypatch.setenv("DOCMANCER_VECTOR_COUNT_WAIT_SEC", "5")
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    store = _FakeStore([2, 5])
    assert pipeline._wait_for_vector_count(store, "c", 5, initial_count=0) == 5


def test_times_out_returns_last(monkeypatch):
    monkeypatch.setenv("DOCMANCER_VECTOR_COUNT_WAIT_SEC", "0.05")
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    store = _FakeStore([1])  # never reaches 5
    result = pipeline._wait_for_vector_count(store, "c", 5, initial_count=0)
    assert result == 1


def test_qdrant_upsert_wait_passthrough(monkeypatch):
    import docmancer.stores.qdrant_store as qs
    from docmancer.stores.base import VectorPoint

    captured = {}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def upsert(self, *, collection_name, points, wait):
            captured["wait"] = wait

    class FakeModels:
        class PointStruct:
            def __init__(self, **k):
                pass

        class SparseVector:
            def __init__(self, **k):
                pass

    monkeypatch.setattr(qs, "_import_qdrant", lambda: (FakeClient, FakeModels))
    store = qs.QdrantStore(url="http://x:6333", embeddings_dim=3)

    store.upsert("c", [VectorPoint(id=1, vector=[0.0, 0.0, 0.0], payload={})], bulk=True, wait=True)
    assert captured["wait"] is True

    store.upsert("c", [VectorPoint(id=2, vector=[0.0, 0.0, 0.0], payload={})], bulk=True)
    assert captured["wait"] is False  # bulk default stays fire-and-forget
