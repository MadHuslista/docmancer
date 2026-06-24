"""Tests for shared runtime primitives (docmancer/runtime/_util.py)."""
from __future__ import annotations

import socket

from docmancer.runtime import _util


class _Resp:
    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_coerce_bool_true_values():
    assert _util.coerce_bool(True)
    for v in ("1", "true", "TRUE", "yes", "on", " On "):
        assert _util.coerce_bool(v), v


def test_coerce_bool_false_values():
    assert not _util.coerce_bool(False)
    for v in (None, "", "0", "false", "no", "off", "maybe"):
        assert not _util.coerce_bool(v), v


def test_docmancer_home_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCMANCER_HOME", str(tmp_path))
    assert _util.docmancer_home() == tmp_path


def test_docmancer_home_default(monkeypatch, tmp_path):
    monkeypatch.delenv("DOCMANCER_HOME", raising=False)
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    assert _util.docmancer_home() == tmp_path / ".docmancer"


def test_port_in_use_true_then_false():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        assert _util.port_in_use(port)
    finally:
        srv.close()
    assert not _util.port_in_use(port)


def test_url_healthy_true(monkeypatch):
    monkeypatch.setattr(_util.urllib.request, "urlopen", lambda *a, **k: _Resp(200))
    assert _util.url_healthy("http://x")


def test_url_healthy_false(monkeypatch):
    def boom(*a, **k):
        raise OSError("down")

    monkeypatch.setattr(_util.urllib.request, "urlopen", boom)
    assert not _util.url_healthy("http://x")


def test_wait_for_health_returns_quickly(monkeypatch):
    monkeypatch.setattr(_util, "url_healthy", lambda *a, **k: True)
    assert _util.wait_for_health("http://x", timeout_s=5)


def test_wait_for_health_times_out(monkeypatch):
    monkeypatch.setattr(_util, "url_healthy", lambda *a, **k: False)
    monkeypatch.setattr(_util.time, "sleep", lambda s: None)
    # timeout_s=0 -> the while loop body never runs; returns False immediately.
    assert not _util.wait_for_health("http://x", timeout_s=0)
