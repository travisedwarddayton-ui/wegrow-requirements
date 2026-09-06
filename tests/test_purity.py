"""No topic vocabulary in code, no import of the readiness app, one owner per rule. [NFR-05] [NFR-03] [FR-04]"""
from __future__ import annotations

import re
from pathlib import Path

from wegrow.catalogue import catalogue

ROOT = Path(__file__).resolve().parent.parent
CODE = [p for p in (ROOT / "wegrow").rglob("*.py")]


def test_no_shape_names_or_ids_in_code():
    """[NFR-05] [FR-04] shapes live in the catalogue only."""
    cat = catalogue()
    names = [h.name.lower() for h in cat.hypotheses] + [h.id for h in cat.hypotheses]
    for p in CODE:
        low = p.read_text().lower()
        for n in names:
            assert n not in low, f"{p.name} mentions {n!r}"


def test_no_topic_vocabulary_in_prompts():
    """[FR-04] prompts are generic; the subject is whatever the visitor talks about."""
    from wegrow.chat import llm_calls
    prompts = " ".join(v for k, v in vars(llm_calls).items() if k.endswith("_SYSTEM")).lower()
    for word in ("sales", "pricing", "master data", "e-commerce", "real estate", "champagne", "invoice", "clinic"):
        assert word not in prompts, word


def test_no_import_from_the_readiness_app():
    """[NFR-03] only the packaged engine is a dependency."""
    for p in CODE:
        src = p.read_text()
        assert not re.search(r"^\s*(from|import)\s+app\b", src, flags=re.M), p.name
        assert "ai-readiness-diagnostic" not in src or p.name in ("config.py",)


def test_grounding_rules_have_one_owner():
    """[NFR-03] the substring rule for quotes exists in grounding.py only."""
    for p in CODE:
        if p.name == "grounding.py":
            continue
        src = p.read_text()
        assert "re.sub(r\"\\s+\"" not in src, f"{p.name} re-implements normalisation"
        assert "in norm(" not in src.replace("grounding.norm(", ""), p.name
