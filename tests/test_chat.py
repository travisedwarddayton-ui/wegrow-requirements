"""Behaviour of the turn graph: capture, grounding, corrections, model down. [FR-02] [FR-08] [FR-13] [FR-01] [FR-12]"""
from __future__ import annotations

from tests.driver import Drive
from tests.scenarios import SCENARIOS, install, most_consistent
from wegrow.catalogue import catalogue

OPENER = SCENARIOS[0]["opener"]


async def test_one_question_per_turn_and_reply_contains_it(fake):
    """[FR-01] exactly one question event per unfinished turn; the reply carries it verbatim."""
    install(fake, SCENARIOS[0])
    d = Drive(session_id="one-q")
    final = await d.turn(OPENER)
    qs = [e for e in final["events"] if e["type"] == "question"]
    assert len(qs) == 1
    assert qs[0]["text"] in final["reply"]


async def test_option_click_is_recorded_without_a_model_reading(fake):
    """[FR-12] a message equal to an option label is classified deterministically,
    and states no requirement, so nothing is extracted from it."""
    d = Drive(session_id="click")
    item = catalogue().item(d.pending)
    label = item.states[0].label
    final = await d.turn(label)
    ev = [e for e in final["events"] if e["type"] == "evidence" and e["evidence_id"] == item.id]
    assert ev and ev[0]["state_id"] == item.states[0].id and ev[0]["quote"] == label
    assert "grounded_classification" not in fake.calls
    assert "requirements" not in fake.calls


async def test_invented_quote_is_dropped(fake):
    """[FR-08] a reading whose quote is not in the message never becomes evidence."""
    msg = "We handle returns by hand."
    fake.readings[msg] = {"trigger": ("customer", "a customer sends a return")}   # not in the message
    d = Drive(session_id="invented")
    d.pending = "trigger"
    final = await d.turn(msg)
    assert all(o["evidence_id"] != "trigger" or o["state_id"] == "unknown" for o in final["observations"])
    assert any(x["why"] == "quote not in message" for x in final["dropped"])


async def test_second_reading_rejects_a_wrong_sentence(fake):
    """[FR-08] the independent reading can veto a confident classification."""
    msg = "We handle returns by hand and it costs us sales."
    fake.readings[msg] = {"trigger": ("customer", "it costs us sales")}
    fake.verify_false.add("it costs us sales")
    d = Drive(session_id="veto")
    d.pending = "trigger"
    final = await d.turn(msg)
    assert any("second reading disagrees" in x.get("why", "") for x in final["dropped"])
    assert [o for o in final["observations"] if o["evidence_id"] == "trigger"][0]["state_id"] == "unknown"


async def test_requirement_with_number_not_in_quote_is_refined_then_dropped(fake):
    """[FR-08] the extraction loop is budgeted: one refine, then the candidate is out."""
    msg = "We process invoices every day."
    fake.requirements[msg] = [{"group": "driver", "category": "business_driver",
                               "statement": "The team processes 500 invoices every day.", "quote": "We process invoices every day"}]
    d = Drive(session_id="refine-req")
    final = await d.turn(msg)
    assert final["requirements"] == []
    assert fake.calls.count("requirements") == 2       # extract, then one refine
    assert any("numbers" in x["why"] for x in final["reqs_dropped"])


async def test_duplicate_requirement_is_not_added_twice(fake):
    """[FR-08] [NFR-01]"""
    msg1 = "Invoices arrive by email as PDF."
    msg2 = "As I said, invoices arrive by email as PDF files."
    req = {"group": "data", "category": "source", "statement": "Invoices arrive by email as PDF.", "quote": "Invoices arrive by email as PDF"}
    fake.requirements[msg1] = [req]
    fake.requirements[msg2] = [{**req, "quote": "invoices arrive by email as PDF"}]
    d = Drive(session_id="dup")
    await d.turn(msg1)
    final = await d.turn(msg2)
    assert len(final["requirements"]) == 1


async def test_unknown_never_overwrites_known_and_a_correction_does(fake):
    """[FR-08] [FR-02]"""
    d = Drive(session_id="overwrite")
    d.pending = "trigger"
    item = catalogue().item("trigger")
    await d.turn(item.state("scheduled").label)
    assert [o for o in d.observations if o["evidence_id"] == "trigger"][0]["state_id"] == "scheduled"
    # a later message that the model reads as unknown for trigger changes nothing
    msg = "Not sure what you mean."
    fake.readings[msg] = {"trigger": ("unknown", "")}
    await d.turn(msg)
    assert [o for o in d.observations if o["evidence_id"] == "trigger"][0]["state_id"] == "scheduled"
    # a correction in the visitor's words replaces it
    msg2 = "Actually it starts when a customer complains."
    fake.readings[msg2] = {"trigger": ("customer", "when a customer complains")}
    await d.turn(msg2)
    assert [o for o in d.observations if o["evidence_id"] == "trigger"][0]["state_id"] == "customer"


async def test_model_down_completes_a_whole_conversation(model_down):
    """[FR-13] with every model call failing, the conversation still ends with a pack."""
    d = Drive(session_id="down")
    pack = await d.run(lambda dd: "I am not sure" if dd.cat.item(dd.pending).kind == "diagnostic" else "I am not sure yet")
    assert pack is not None and pack["leader"] is not None
    assert d.turn_seq - 1 <= catalogue().max_questions
    finals = [e for e in d.events if e["type"] == "reply" and e.get("final")]
    assert finals and "The solution most likely takes this shape" in finals[0]["text"]


async def test_budget_never_exceeded_with_uninformative_answers(fake):
    """[FR-05] fourteen questions at most, whatever is answered."""
    d = Drive(session_id="budget")
    await d.run(lambda dd: dd.cat.item(dd.pending).states[0].label)
    assert d.turn_seq - 1 <= catalogue().max_questions


async def test_unanswered_question_is_put_again_once_then_recorded_unknown(fake):
    """[FR-02] [FR-05] a substantive message that skips the question leaves it open once;
    a second miss, or an explicit "I am not sure", records unknown."""
    d = Drive(session_id="miss")
    first = d.pending
    msg = "We have three warehouses and a night shift."
    fake.requirements[msg] = [{"group": "stakeholder", "category": "actor", "statement": "There is a night shift.", "quote": "a night shift"}]
    await d.turn(msg)
    assert not any(o["evidence_id"] == first for o in d.observations)      # left open
    assert d.misses.get(first) == 1
    assert d.pending == first                                             # put again
    msg2 = "Also we ship on Fridays."
    fake.requirements[msg2] = [{"group": "use_case", "category": "use_case", "statement": "Shipping happens on Fridays.", "quote": "we ship on Fridays"}]
    await d.turn(msg2)
    assert [o for o in d.observations if o["evidence_id"] == first][0]["state_id"] == "unknown"
    # explicit not knowing is recorded at once
    d2 = Drive(session_id="miss-explicit")
    await d2.turn("I am not sure")
    assert [o for o in d2.observations if o["evidence_id"] == first][0]["state_id"] == "unknown"


async def test_capture_slot_answered_in_words_is_given_and_a_requirement(fake):
    """[FR-02] [FR-12] a slot put as the question takes the visitor's words as its value with no model
    reading; its options offer only "not sure"; a click on that records unknown and no requirement."""
    d = Drive(session_id="slot-words")
    d.pending = "constraints"
    d.question_asked = "What must it respect?"
    msg = "It must keep working with SAP and it must not store bank details outside the EU."
    fake.requirements[msg] = [{"group": "non_functional", "category": "integration", "statement": "The system must keep working with SAP.", "quote": "It must keep working with SAP"}]
    final = await d.turn(msg)
    obs = [o for o in final["observations"] if o["evidence_id"] == "constraints"][0]
    assert obs["state_id"] == "given" and obs["raw"] == msg
    assert "grounded_classification" not in fake.calls
    slots = [r for r in final["requirements"] if r.get("slot") == "constraints"]
    assert len(slots) == 1 and slots[0]["statement"] == "The system must keep working with SAP."
    q = [e for e in final["events"] if e["type"] == "question"]
    if q and q[-1]["kind"] == "valuation":
        assert all(o["id"] == "unknown" for o in q[-1]["options"])
    d2 = Drive(session_id="slot-click")
    d2.pending = "owner"
    d2.question_asked = "Who owns it?"
    final2 = await d2.turn("I am not sure yet")
    assert [o for o in final2["observations"] if o["evidence_id"] == "owner"][0]["state_id"] == "unknown"
    assert final2["requirements"] == []
