"""Planted shapes through the whole conversation. [FR-04] [FR-05] [FR-06] [FR-07] [FR-09] [FR-02]"""
from __future__ import annotations

import pytest

from tests.driver import Drive
from tests.scenarios import SCENARIOS, install, most_consistent
from wegrow.catalogue import catalogue


def _answer(shape: str):
    def choose(d: Drive) -> str:
        if d.turn_seq == 0:
            return None  # replaced by the opener
        return d.cat.item(d.pending).state(most_consistent(d.pending, shape)).label
    return choose


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["shape"] for s in SCENARIOS])
async def test_planted_shape_is_recovered(fake, scenario):
    """[FR-04] eight unrelated businesses, one code path, the planted shape leads. [FR-06]"""
    install(fake, scenario)
    d = Drive(session_id=f"scn-{scenario['shape']}")
    await d.turn(scenario["opener"])
    def choose(dd: Drive) -> str:
        item = dd.cat.item(dd.pending)
        if item.kind == "valuation":
            return f"For {dd.pending.replace('_', ' ')}, {scenario['business']} says: this is settled."
        return item.state(most_consistent(dd.pending, scenario["shape"])).label
    pack = await d.run(choose)
    assert pack["leader"]["id"] == scenario["shape"], pack["shapes"][:2]
    # [FR-05] the budget holds: questions put is turns minus the last, never over 14
    assert pack["questions_put"] <= catalogue().max_questions
    assert d.turn_seq - 1 <= catalogue().max_questions
    # [FR-09] every scripted requirement is in the pack with its quote
    statements = {r["statement"] for g in pack["requirements"] for r in g["requirements"]}
    for r in scenario["requirements"]:
        assert r["statement"] in statements
    quotes = {r["quote"] for g in pack["requirements"] for r in g["requirements"]}
    for r in scenario["requirements"]:
        assert r["quote"] in quotes
    # [FR-02] items read from the opener were never put as questions
    for eid in scenario["readings"]:
        assert eid not in d.questions[1:], f"{eid} was asked after being answered in passing"
    # capture slots answered "given" became requirements carrying the slot [FR-02]
    slots = {r["slot"] for g in pack["requirements"] for r in g["requirements"] if r.get("slot")}
    answered_slots = {a["evidence_id"] for a in pack["answers"] if a["kind"] == "valuation" and not a["unknown"]}
    assert answered_slots <= slots


async def test_board_hidden_until_minimum_readings(fake):
    """[FR-07] nothing is ranked before min_questions known readings exist."""
    scenario = SCENARIOS[0]
    install(fake, scenario)
    d = Drive(session_id="board-test")
    await d.turn(scenario["opener"])
    boards = [e for e in d.events if e["type"] == "hypotheses"]
    assert boards and boards[-1]["ready"] is False and boards[-1]["ranked"] == []
    await d.run(lambda dd: dd.cat.item(dd.pending).state(most_consistent(dd.pending, scenario["shape"])).label)
    boards = [e for e in d.events if e["type"] == "hypotheses"]
    first_ready = next(i for i, b in enumerate(boards) if b["ready"])
    assert boards[first_ready]["readings"] >= catalogue().min_questions
    assert all(not b["ready"] for b in boards[:first_ready])
    assert boards[-1]["ranked"][0]["id"] == scenario["shape"]


async def test_open_questions_are_the_leaders_unfilled_needs(fake):
    """[FR-09] an unfilled need of the leading shape is an open question."""
    scenario = SCENARIOS[4]  # prediction
    install(fake, scenario)
    d = Drive(session_id="open-q")
    await d.turn(scenario["opener"])
    # answer every diagnostic question consistently, but every capture slot with "I am not sure yet"
    def choose(dd: Drive) -> str:
        item = dd.cat.item(dd.pending)
        if item.kind == "valuation":
            return "I am not sure yet"
        return item.state(most_consistent(dd.pending, scenario["shape"])).label
    pack = await d.run(choose)
    kinds = {o["kind"] for o in pack["open_questions"]}
    assert "unfilled_need" in kinds
    ids = {o.get("evidence_id") for o in pack["open_questions"]}
    assert "objective" in ids and "owner" in ids
