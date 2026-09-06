"""Test wiring: an isolated lakehouse directory and a fake model.

Settings are read at import, so the environment is set before anything under
`wegrow` is imported. The fake model is installed per test through the
`fake` fixture; tests that want the model down use `model_down`.
"""
from __future__ import annotations

import os
import tempfile

_LAKE = tempfile.mkdtemp(prefix="wg-lake-")
os.environ.setdefault("WG_LAKEHOUSE_URI", _LAKE)
os.environ.setdefault("WG_PERSIST", "1")
os.environ.setdefault("WG_IP_SALT", "test-salt")

import pytest  # noqa: E402

from tests import fake_model  # noqa: E402


@pytest.fixture
def fake(monkeypatch):
    fm = fake_model.FakeModel()
    monkeypatch.setattr("wegrow.chat.llm_calls.chat", fm)
    monkeypatch.setattr("wegrow.api.llm_calls.chat", fm, raising=False)
    return fm


@pytest.fixture
def model_down(monkeypatch):
    from wegrow.llm import LLMUnavailable

    async def down(*a, **k):
        raise LLMUnavailable("down for the test")

    monkeypatch.setattr("wegrow.chat.llm_calls.chat", down)
    return down


@pytest.fixture
def fresh_sessions():
    from wegrow import api
    from wegrow.sessions import store_sessions
    store_sessions._s.clear()
    api._hits.clear()          # rate limit buckets are per process; each test starts clean [NFR-02]
    yield store_sessions
    store_sessions._s.clear()
    api._hits.clear()
