"""A turn streams what it is doing, with the seconds. [FR-23] [NFR-10]"""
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


async def test_turn_streams_progress_stages_in_order_and_done_carries_seconds(client, fake):
    r = await client.post("/session", json={"topic": "supplier onboarding"})
    sid = r.json()["session_id"]
    r = await client.post("/turn", json={"session_id": sid, "message": "Every time we sign a new supplier an assistant collects the documents by email and it takes two days.", "turn_seq": 1})
    ev = _events(r.text)
    stages = [e["stage"] for e in ev if e["type"] == "progress"]
    assert stages[:2] == ["reading", "checking"] and "writing" in stages
    assert all(isinstance(e["elapsed_s"], (int, float)) for e in ev if e["type"] == "progress")
    types = [e["type"] for e in ev]
    assert types.index("progress") < types.index("reply") and types[-1] == "done"
    assert ev[-1]["seconds"] >= 0
    page = (await client.get("/")).text
    assert 'e.type==="progress"' in page and "Reading what you wrote" in page
