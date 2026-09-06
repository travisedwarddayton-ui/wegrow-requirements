"""The grounding rules, the single owner. [FR-08] [NFR-01] [NFR-03]"""
from __future__ import annotations

from wegrow.chat import grounding as g


def test_quote_must_be_verbatim_after_normalisation():
    """[FR-08]"""
    msg = "Every Monday our receptionist copies the week’s appointments, one by one."
    assert g.quote_in(msg, "every monday our receptionist")
    assert g.quote_in(msg, "the week's appointments")          # curly apostrophe folded
    assert not g.quote_in(msg, "every tuesday")
    assert not g.quote_in(msg, "")


def test_numbers_in_statement_must_be_in_quote():
    """[FR-08]"""
    f = g.statement_findings("It takes 4 hours a week.", "It takes her about 4 hours", "It takes her about 4 hours",
                             ["business_driver"], "business_driver", [])
    assert f == []
    f = g.statement_findings("It takes 40 hours a week.", "It takes her about 4 hours", "It takes her about 4 hours",
                             ["business_driver"], "business_driver", [])
    assert any("numbers" in x for x in f)


def test_duplicates_and_length_and_category():
    """[FR-08]"""
    existing = ["The receptionist copies the week's appointments between systems."]
    f = g.statement_findings("Between systems, the receptionist copies the week's appointments.", "copies", "she copies", ["actor"], "actor", existing)
    assert any("duplicate" in x for x in f)
    long = " ".join(["word"] * 31)
    f = g.statement_findings(long, "word", "word word", ["actor"], "actor", [])
    assert any("over 30 words" in x for x in f)
    f = g.statement_findings("A fact.", "A fact", "A fact.", ["actor"], "wish", [])
    assert any("category" in x for x in f)


def test_requirement_id_is_content_keyed():
    """[NFR-01] same words, same id; different session, different id."""
    a = g.requirement_id("s1", "data", "source", "Invoices arrive by email.")
    b = g.requirement_id("s1", "data", "source", "invoices   arrive by EMAIL")
    c = g.requirement_id("s2", "data", "source", "Invoices arrive by email.")
    assert a == b and a != c
