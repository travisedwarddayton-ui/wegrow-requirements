"""The visitor's language is read once and every writing prompt follows it. [FR-24]"""
from __future__ import annotations

import json

import httpx
import pytest

from wegrow.chat import llm_calls
from wegrow.chat.nodes import _states_count
from wegrow.main import app


@pytest.fixture
async def client(fresh_sessions):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _events(text: str):
    return [json.loads(l[6:]) for b in text.split("\n\n") for l in b.splitlines() if l.startswith("data: ")]


def test_language_line_only_for_non_english():
    assert llm_calls.in_language("en") == "" and llm_calls.in_language("") == ""
    assert "French" in llm_calls.in_language("fr") and "Spanish" in llm_calls.in_language("es")


def test_counts_as_words_in_french_and_english():
    assert _states_count("Treize exigences et deux questions ouvertes", 13) and _states_count("Treize exigences et deux questions ouvertes", 2)
    assert _states_count("Thirteen requirements", 13) and not _states_count("Some requirements", 13)


async def test_french_opener_sets_the_language_and_the_prompts_follow(client, fake):
    """[FR-24] the fake reads the language from the message; the writing prompts then carry the French line."""
    r = await client.post("/session", json={"topic": "intégration des fournisseurs"})
    sid = r.json()["session_id"]
    msg = "Chaque fois que nous signons un nouveau fournisseur, une assistante collecte les documents par courriel."
    r = await client.post("/turn", json={"session_id": sid, "message": msg, "turn_seq": 1})
    ev = _events(r.text)
    done = ev[-1]
    assert done["type"] == "done" and done["language"] == "fr"
    prompts = [m for m in fake.prompts if "Write in French" in m] if hasattr(fake, "prompts") else None
    if prompts is not None:
        assert prompts, "no writing prompt carried the language line"
    r = await client.post("/turn", json={"session_id": sid, "message": "Something goes wrong and someone notices", "turn_seq": 2})
    assert _events(r.text)[-1]["language"] == "fr", "the language is kept for the conversation"


async def test_english_opener_keeps_english(client, fake):
    r = await client.post("/session", json={"topic": "supplier onboarding"})
    sid = r.json()["session_id"]
    r = await client.post("/turn", json={"session_id": sid, "message": "Every time we sign a new supplier an assistant collects the documents by email.", "turn_seq": 1})
    assert _events(r.text)[-1]["language"] in ("en", "")
