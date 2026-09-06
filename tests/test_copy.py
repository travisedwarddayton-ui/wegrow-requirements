"""Visitor facing copy carries no em dash, en dash or vertical bar. [NFR-12]"""
from __future__ import annotations

import re
from pathlib import Path

from wegrow import api
from wegrow.catalogue import catalogue
from wegrow.chat import llm_calls, pack

ROOT = Path(__file__).resolve().parent.parent
BANNED = ("\u2014", "\u2013", "|")


def _visible_text(html: str) -> str:
    html = re.sub(r"<script.*?</script>", "", html, flags=re.S)
    html = re.sub(r"<style.*?</style>", "", html, flags=re.S)
    return re.sub(r"<[^>]+>", " ", html)


def test_page_copy():
    text = _visible_text((ROOT / "static" / "index.html").read_text())
    for b in BANNED:
        assert b not in text, repr(b)
    # strings the page builds in script for the visitor
    script = (ROOT / "static" / "index.html").read_text()
    for s in re.findall(r'"([^"\n]{12,})"', script):
        if "http" in s or "/" in s:
            continue
        for b in ("\u2014", "\u2013"):
            assert b not in s


def test_authored_strings_and_catalogue_copy():
    for s in (api.OPENER, llm_calls.REPLY_SYSTEM, llm_calls.NARRATE_SYSTEM):
        for b in ("\u2014", "\u2013", "|"):
            assert b not in s
    facts = {"most_likely_shape": {"name": "x", "summary": "y", "first_move": "z"}, "travels_with": None,
             "argued_against": ["a -> b"], "requirements_captured": 1, "open_questions_count": 0, "open_questions": []}
    for b in BANNED:
        assert b not in pack.template_narration(facts)
    cat = catalogue()
    for h in cat.hypotheses:
        for s in (h.name, h.summary, h.consequence, h.first_move):
            for b in BANNED:
                assert b not in s, h.id
    for e in cat.evidence:
        for b in BANNED:
            assert b not in e.prompt, e.id
            for st in e.states:
                assert b not in st.label, (e.id, st.id)


def test_render_copy():
    src = (ROOT / "wegrow" / "render.py").read_text()
    for s in re.findall(r"'([^'\n]{10,})'", src) + re.findall(r'"([^"\n]{10,})"', src):
        if "{" in s or "<" in s or "/" in s:
            continue
        for b in ("\u2014", "\u2013"):
            assert b not in s
