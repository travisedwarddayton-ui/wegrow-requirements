"""The visitor is told when the reader is down; the turn still completes. [FR-25] [FR-13]"""
from __future__ import annotations

import json

import httpx
import pytest

from wegrow.main import app


@pytest.fixture
async def client(fresh_sessions):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _events(text: str):
    return [json.loads(l[6:]) for b in text.split("\n\n") for l in b.splitlines() if l.startswith("data: ")]


async def test_session_and_turn_say_the_model_is_down(client, model_down, monkeypatch):
    async def down():
        return False
    monkeypatch.setattr("wegrow.api.healthy", down)
    r = await client.post("/session", json={"topic": "supplier onboarding"})
    assert r.status_code == 200 and r.json()["model_ready"] is False
    sid = r.json()["session_id"]
    r = await client.post("/turn", json={"session_id": sid, "message": "Records already in our systems", "turn_seq": 1})
    ev = _events(r.text)
    assert ev[0] == {"type": "warning", "message": "model_down"}
    assert ev[-1]["type"] == "done"          # coherent with the model down [FR-13]
    page = (await client.get("/")).text
    assert "model_down" in page and "not available right now" in page


async def test_session_says_ready_when_the_model_answers(client, fake, monkeypatch):
    async def up():
        return True
    monkeypatch.setattr("wegrow.api.healthy", up)
    r = await client.post("/session", json={"topic": ""})
    assert r.json()["model_ready"] is True
