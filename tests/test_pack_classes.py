"""The classes a developer needs are filled by slots or named open, never manufactured. [FR-21] [FR-20]"""
from __future__ import annotations

from wegrow.catalogue import catalogue, extension
from wegrow.chat.pack import CLASSES, build_pack
from wegrow.render import render_pack


def test_three_slots_fill_the_classes_and_every_shape_needs_them():
    """[FR-21]"""
    cat, ext = catalogue(), extension()
    slots = {e.id: ext.slot_requirement[e.id] for e in cat.valuation}
    assert slots["functional_steps"] == ("functional", "functional")
    assert slots["data_sources"] == ("data", "source")
    assert slots["use_case"] == ("use_case", "use_case")
    for h in cat.hypotheses:
        assert {"functional_steps", "data_sources", "use_case"} <= set(ext.needs[h.id]), h.id
    assert {ext.slot_requirement[e.id][0] for e in cat.valuation} >= set(CLASSES) - {"stakeholder"} | {"stakeholder"}


def test_missing_class_becomes_an_open_question_with_its_question_and_role():
    """[FR-21] [FR-20]"""
    cat, ext = catalogue(), extension()
    reqs = [{"req_id": "a", "seq": 1, "group": "data", "category": "type", "statement": "x", "quote": "x", "turn": 1, "slot": ""}]
    pack = build_pack(cat, ext, [], reqs, questions_put=3, stop_reason="test", session_id="s")
    unstated = {o["group"]: o for o in pack["open_questions"] if o["kind"] == "class_unstated"}
    assert set(unstated) == set(CLASSES) - {"data"}
    assert unstated["functional"]["evidence_id"] == "functional_steps" and "step by step" in unstated["functional"]["prompt"]
    assert unstated["functional"]["answered_by"] == "the process owner"
    assert pack["classes_unstated"] == [g for g in CLASSES if g != "data"]
    # nothing was manufactured: the requirements are exactly the one stated
    assert pack["n_requirements"] == 1
    html = render_pack(pack)
    assert "What is needed, and from whom" in html and "no requirement of this class was stated" in html


def test_full_classes_leave_no_class_open():
    """[FR-21]"""
    cat, ext = catalogue(), extension()
    reqs = [{"req_id": f"r{i}", "seq": i, "group": g, "category": ext.taxonomy[g][0], "statement": g, "quote": g, "turn": 1, "slot": ""}
            for i, g in enumerate(CLASSES, 1)]
    pack = build_pack(cat, ext, [], reqs, questions_put=3, stop_reason="test", session_id="s")
    assert pack["classes_unstated"] == []
