"""Domain packs merged at load, topics with owners, asks by role. [FR-22] [FR-20] [FR-14]"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from engine.catalogue import CatalogueError
from wegrow import catalogue as cmod
from wegrow.chat.pack import asks, build_pack, open_questions
from wegrow.config import settings

ROOT = Path(__file__).resolve().parent.parent

PACK = textwrap.dedent("""
id: fixture_pack
version: "0.0.1"
topics:
  - id: returns
    name: Customer returns
    owner: Dana
    keywords: [return, returns, refund]
    evidence:
      - id: returns_policy
        answered_by: the process owner
        kind: valuation
        valuation_slot: returns_policy
        requirement_group: functional
        requirement_category: functional
        prompt: What rule decides whether a return is accepted?
        states:
          - {id: given, label: Here is the rule}
          - {id: unknown, label: I am not sure yet, unknown: true}
""")


@pytest.fixture
def fixture_pack(tmp_path, monkeypatch):
    p = tmp_path / "pack.yaml"
    p.write_text(PACK)
    monkeypatch.setattr(cmod, "settings", type(settings)(domain_packs=str(p)))
    cmod._cached.cache_clear(); cmod._packs.cache_clear()
    yield p
    cmod._cached.cache_clear(); cmod._packs.cache_clear()


def test_topic_slots_join_the_catalogue_only_for_their_topic(fixture_pack):
    """[FR-22] the base has no returns slot; the matched view has it, and every shape needs it."""
    base = cmod.catalogue()
    assert "returns_policy" not in [e.id for e in base.valuation]
    view = cmod.catalogue(["returns"])
    assert "returns_policy" in [e.id for e in view.valuation]
    ext = cmod.extension(["returns"])
    assert all("returns_policy" in ext.needs[h.id] for h in view.hypotheses)
    assert ext.topics["returns"].owner == "Dana" and ext.active_topics == ("returns",)
    assert ext.role_of("returns_policy") == "the process owner"


def test_keywords_match_whole_words_deterministically(fixture_pack):
    """[FR-22]"""
    assert cmod.match_topics("We handle about 40 returns a week") == ["returns"]
    assert cmod.match_topics("The returning officer") == []
    assert cmod.match_topics("") == []


def test_colliding_or_wrong_kind_slot_is_rejected(tmp_path, monkeypatch):
    """[FR-14] [FR-22] an invalid pack fails at load, never at interview time."""
    bad = tmp_path / "bad.yaml"
    bad.write_text(PACK.replace("id: returns_policy", "id: objective"))
    monkeypatch.setattr(cmod, "settings", type(settings)(domain_packs=str(bad)))
    cmod._cached.cache_clear(); cmod._packs.cache_clear()
    with pytest.raises(CatalogueError, match="collides"):
        cmod.catalogue(["returns"])
    bad.write_text(PACK.replace("kind: valuation", "kind: diagnostic"))
    cmod._cached.cache_clear(); cmod._packs.cache_clear()
    with pytest.raises(CatalogueError, match="capture slots"):
        cmod.catalogue(["returns"])
    cmod._cached.cache_clear(); cmod._packs.cache_clear()


def test_bartholdi_pack_names_the_owners_from_the_call():
    """[FR-22] Yves the sales model, Arno the pricing model, Raphael master data (S1 12:49:02, 12:41:00)."""
    cmod._cached.cache_clear(); cmod._packs.cache_clear()
    ext = cmod.extension()
    owners = {t.id: t.owner for t in ext.topics.values()}
    assert owners == {"sales_model": "Yves", "pricing_model": "Arno", "master_data": "Raphael"}
    assert cmod.match_topics("monthly price list review") == ["pricing_model"]
    assert cmod.match_topics("which accounts the sales reps call first") == ["sales_model"]
    assert cmod.match_topics("crée la fiche fournisseur à la main") == ["master_data"]


def test_asks_group_open_questions_by_role_and_add_the_topic_owner(fixture_pack):
    """[FR-20] every open question sits under a role; a matched topic adds its owner and what is lacking."""
    cat, ext = cmod.catalogue(["returns"]), cmod.extension(["returns"])
    pack = build_pack(cat, ext, [], [], questions_put=0, stop_reason="test", session_id="s")
    opens = pack["open_questions"]
    assert opens and all(o.get("answered_by") for o in opens)
    assert any(o["kind"] == "topic_slot" and o["evidence_id"] == "returns_policy" for o in opens)
    roles = [a for a in pack["asks"] if a["kind"] == "role"]
    assert sum(len(a["questions"]) for a in roles) == len(opens)
    assert roles[0]["who"] == "the sponsor"
    topic = [a for a in pack["asks"] if a["kind"] == "topic"]
    assert topic and topic[0]["who"] == "Dana" and topic[0]["topic"] == "Customer returns" and topic[0]["deeper_questions_held"] == 1
    assert pack["topics"] == [{"id": "returns", "name": "Customer returns", "owner": "Dana"}]
