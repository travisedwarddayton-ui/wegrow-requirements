"""The HTTP and SSE contract. [FR-10] [FR-15] [FR-17] [NFR-15] [NFR-06] [FR-09] [NFR-02] [NFR-08] [FR-11] [FR-16]"""
from __future__ import annotations

import json

import httpx
import pytest

from tests.scenarios import SCENARIOS, install, most_consistent
from wegrow.catalogue import catalogue
from wegrow.main import app


def _events(text: str):
    out = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


@pytest.fixture
async def client(fresh_sessions):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_health_reports_model_catalogue_lakehouse(client, fake):
    """[FR-15]"""
    r = await client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert set(["ok", "model", "model_ready", "catalogue", "hypotheses", "items", "slots", "lakehouse", "sessions_open"]) <= set(j)
    assert j["catalogue"].startswith("solution_shapes@")


async def test_catalogue_serves_no_likelihoods(client):
    """[NFR-06] the matrix is never served."""
    r = await client.get("/catalogue")
    body = r.text.lower()
    assert '"lr"' not in body and "likelihood" not in body
    assert len(r.json()["hypotheses"]) == len(catalogue().hypotheses)
    assert "open_question" in r.json()["taxonomy"]


async def test_opener_states_what_it_is_the_budget_and_the_record(client, fake):
    """[FR-17] [NFR-15]"""
    r = await client.post("/session", json={"topic": "supplier onboarding"})
    assert r.status_code == 200
    j = r.json()
    assert "requirements conversation" in j["opener"].lower()
    assert f"at most {catalogue().max_questions} questions" in j["opener"]
    assert "kept as the record" in j["opener"] and "no name or email" in j["opener"]
    assert j["question"]["options"] and j["budget"] == catalogue().max_questions


async def test_streamed_turn_replay_and_closed_door(client, fake):
    """[FR-10] [NFR-01] [FR-09] [FR-11] [NFR-08]"""
    scenario = SCENARIOS[7]
    install(fake, scenario)
    s = (await client.post("/session", json={})).json()
    sid = s["session_id"]
    r = await client.post("/turn", json={"session_id": sid, "message": scenario["opener"], "turn_seq": 1})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = _events(r.text)
    assert ev[-1]["type"] == "done" and ev[-1]["stored"] is True
    assert any(e["type"] == "requirement" for e in ev)
    # replay of the same turn is byte identical and runs no graph
    calls = len(fake.calls)
    r2 = await client.post("/turn", json={"session_id": sid, "message": "anything", "turn_seq": 1})
    assert r2.text == r.text and len(fake.calls) == calls
    # a skipped turn number is refused
    r3 = await client.post("/turn", json={"session_id": sid, "message": "x", "turn_seq": 3})
    assert r3.status_code == 409
    # the pack is not available before the end
    assert (await client.get(f"/pack/{sid}.json")).status_code == 404
    # run to the end
    seq = 1
    finished = False
    while not finished:
        pending = [e for e in ev if e["type"] == "question"][-1]
        item = catalogue().item(pending["evidence_id"])
        answer = item.state(most_consistent(item.id, scenario["shape"])).label
        seq += 1
        r = await client.post("/turn", json={"session_id": sid, "message": answer, "turn_seq": seq})
        ev = _events(r.text)
        finished = ev[-1]["finished"]
    assert seq - 1 <= catalogue().max_questions
    # closed door
    r = await client.post("/turn", json={"session_id": sid, "message": "more", "turn_seq": seq + 1})
    assert r.status_code == 409
    # the pack, as data and as a page
    pj = (await client.get(f"/pack/{sid}.json")).json()
    assert pj["leader"]["id"] == scenario["shape"] and pj["n_requirements"] >= len(scenario["requirements"])
    page = await client.get(f"/pack/{sid}")
    assert page.status_code == 200 and "Requirements pack" in page.text and "/static/theme.css" in page.text
    for req in scenario["requirements"]:
        assert req["statement"] in page.text


async def test_session_resumes_after_cache_loss(client, fake, fresh_sessions):
    """[FR-10] the next turn continues from the persisted row after the cache is cleared."""
    scenario = SCENARIOS[1]
    install(fake, scenario)
    sid = (await client.post("/session", json={})).json()["session_id"]
    r = await client.post("/turn", json={"session_id": sid, "message": scenario["opener"], "turn_seq": 1})
    assert _events(r.text)[-1]["stored"] is True
    fresh_sessions._s.clear()
    r = await client.post("/turn", json={"session_id": sid, "message": "I am not sure", "turn_seq": 2})
    assert r.status_code == 200
    ev = _events(r.text)
    assert ev[-1]["type"] == "done"
    # the requirements captured before the restart are still in the session
    s = fresh_sessions.get(sid)
    assert len(s.requirements) >= len(scenario["requirements"])


async def test_input_cap_and_unknown_session(client, fake):
    """[NFR-06] [NFR-02]"""
    r = await client.post("/turn", json={"session_id": "nope-nope-nope", "message": "hi", "turn_seq": 1})
    assert r.status_code == 404
    r = await client.post("/turn", json={"session_id": "x" * 65, "message": "hi", "turn_seq": 1})
    assert r.status_code == 422
    r = await client.post("/turn", json={"session_id": "abcdefgh", "message": "x" * 4001, "turn_seq": 1})
    assert r.status_code == 422


async def test_page_is_served_at_root(client):
    """[FR-16] the service serves its own page."""
    r = await client.get("/")
    assert r.status_code == 200 and "Requirements" in r.text and "/static/theme.css" in r.text
    assert (await client.get("/static/theme.css")).status_code == 200
