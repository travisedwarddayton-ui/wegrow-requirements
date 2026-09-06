"""Every model output is gated and falls back to authored text. [NFR-09] [FR-13] [FR-06]"""
from __future__ import annotations

from tests.driver import Drive
from wegrow.catalogue import catalogue
from wegrow.chat.nodes import narration_findings, reply_findings, wording_findings


def test_wording_gate_rules():
    """[NFR-09] [FR-06] a rewrite may not name a shape, leak the method, or drift."""
    cat = catalogue()
    canonical = " ".join(cat.item("trigger").prompt.split())
    assert wording_findings(cat, "What has to happen before someone picks this work up?", canonical) == []
    assert any("names a shape" in f for f in wording_findings(cat, "Is this a recurring workflow done by hand, what starts it?", canonical))
    assert any("method" in f for f in wording_findings(cat, "Which hypothesis starts the work today?", canonical))
    assert any("question mark" in f for f in wording_findings(cat, "Tell me what starts the work.", canonical))
    assert any("currency" in f for f in wording_findings(cat, "How many dollars does it cost you a month?", canonical))
    assert wording_findings(cat, "", canonical) == ["empty"]


def test_reply_gate_rules():
    """[NFR-09]"""
    cat = catalogue()
    q = "Who acts on the result?"
    facts = ["What starts this work today -> A recurring date or schedule"]
    assert reply_findings(cat, "Noted, a recurring schedule. Who acts on the result?", q, facts) == []
    assert any("word for word" in f for f in reply_findings(cat, "Thanks. Who acts?", q, facts))
    assert any("numbers" in f for f in reply_findings(cat, "So 40 hours a week. Who acts on the result?", q, facts))
    assert any("promises" in f for f in reply_findings(cat, "We will fix it. Who acts on the result?", q, facts))
    assert any("names a shape" in f for f in reply_findings(cat, "Sounds like a recurring workflow done by hand. Who acts on the result?", q, facts))


def test_narration_gate_rules():
    """[NFR-09]"""
    cat = catalogue()
    lead = cat.hypothesis("prediction")
    facts = {"most_likely_shape": {"name": lead.name, "summary": "", "probability_percent": 71, "first_move": " ".join(lead.first_move.split())},
             "travels_with": {"name": cat.hypothesis("decision_support").name, "probability_percent": 12},
             "argued_against": [], "requirements_captured": 3, "open_questions_count": 2, "open_questions": [],
             "questions_put": 8, "stopped_because": "one cause reached the confidence threshold"}
    good = (f"The solution most likely takes this shape: {lead.name}, at 71 percent. Requirements captured: 3. Open questions: 2. "
            f"The first move: {' '.join(lead.first_move.split())}")
    assert narration_findings(cat, good, facts) == []
    bad_name = good + f" It could also be: {cat.hypothesis('monitoring').name}."
    assert any("not in the result" in f for f in narration_findings(cat, bad_name, facts))
    bad_num = good + " That is 99 percent certain."
    assert any("numbers" in f for f in narration_findings(cat, bad_num, facts))


async def test_wording_fallback_to_canonical(fake):
    """[NFR-09] [FR-13] two weak rewrites, then the canonical question."""
    fake.wording_override = "Is this a recurring workflow done by hand?"
    d = Drive(session_id="wording-fb")
    final = await d.turn(d.cat.item(d.pending).states[0].label)
    q = [e for e in final["events"] if e["type"] == "question"][0]
    assert q["text"] == " ".join(d.cat.item(q["evidence_id"]).prompt.split())
    assert final["wording_attempt"] == 2


async def test_reply_fallback_contains_question(fake):
    """[NFR-09] [FR-01]"""
    fake.reply_override = "Great, thanks for that!"
    d = Drive(session_id="reply-fb")
    final = await d.turn(d.cat.item(d.pending).states[0].label)
    assert final["reply"].startswith("Noted. ") and final["question"]["text"] in final["reply"]
    assert final["reply_attempt"] == 2


async def test_narration_fallback_to_template(fake):
    """[NFR-09] [FR-13]"""
    fake.narration_override = "You are 99 percent a prediction problem."
    d = Drive(session_id="narr-fb")
    await d.run(lambda dd: dd.cat.item(dd.pending).states[0].label if dd.cat.item(dd.pending).kind == "diagnostic" else "I am not sure yet")
    final = [e for e in d.events if e["type"] == "reply" and e.get("final")][0]["text"]
    assert final.startswith("The solution most likely takes this shape:")
    assert "Requirements captured:" in final


def test_currency_rule_matches_whole_words_only():
    """[NFR-09] [FR-24] a French question about a fournisseur is not a question about euros."""
    from wegrow.catalogue import catalogue
    from wegrow.chat.nodes import names_currency, wording_findings
    cat = catalogue()
    canonical = "What changes for the business when this works: what is the result you are after?"
    assert not names_currency("Quel résultat attendez-vous pour l'entreprise avec vos fournisseurs?")
    assert names_currency("How many euros does it cost?") and names_currency("Is it under 500 €?")
    assert "names a currency the question does not" not in wording_findings(cat, "Quelle valeur attendez-vous de vos fournisseurs?", canonical)
    assert "names a currency the question does not" in wording_findings(cat, "How many euros would that save?", canonical)
