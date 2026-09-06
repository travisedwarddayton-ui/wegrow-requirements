"""A deterministic stand in for the local model, keyed on the call's shape.

It answers scope from the catalogue's own labels, classifies only scripted
readings, extracts only scripted requirements, verifies everything unless
told otherwise, words the canonical question back, replies "Noted." plus the
question, and narrates from the facts it is given. Knobs let a test make it
misbehave in one specific way to prove a gate catches it. [NFR-09] [FR-08]
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from wegrow.catalogue import catalogue
from wegrow.chat import llm_calls


class FakeModel:
    def __init__(self) -> None:
        self.readings: Dict[str, Dict[str, Tuple[str, str]]] = {}   # message -> {evidence_id: (state_id, quote)}
        self.requirements: Dict[str, List[Dict]] = {}                # message -> [{group, category, statement, quote}]
        self.verify_false: set = set()                               # quotes the second reading rejects
        self.state_for_quote: Dict[str, str] = {}                    # first reading, so the second can agree
        self.wording_override: Optional[str] = None
        self.reply_override: Optional[str] = None
        self.narration_override: Optional[str] = None
        self.calls: List[str] = []

    async def __call__(self, messages, *, temperature=None, max_tokens=None, json_schema=None, schema_name="result"):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        self.calls.append(schema_name if json_schema else system[:24])
        cat = catalogue()
        if schema_name == "scope":
            body = user.split("Message:\n", 1)[1]
            msg = body.split("\n\nThe person was just asked:")[0].split("\n\nAlso return")[0].strip()
            ids = re.findall(r"^- ([a-z_]+):", user.split("Message:\n", 1)[0], flags=re.M)
            found = []
            for eid in ids:
                item = cat.item(eid)
                if any(st.label.lower() == msg.lower() for st in item.states) or eid in self.readings.get(msg, {}):
                    found.append(eid)
            out = {"items": found}
            if "language" in (json_schema or {}).get("properties", {}):
                low = f" {msg.lower()} "
                out["language"] = "fr" if any(w in low for w in (" nous ", " chaque ", " fournisseur", " les ", " une ")) else "en"
            return json.dumps(out)
        if schema_name == "grounded_classification":
            msg = user.split("Their message:\n", 1)[1].split("\n\nOptions:")[0].strip()
            options = re.findall(r"^- ([a-z_0-9]+):", user.split("Options:\n", 1)[1], flags=re.M)
            for eid, (sid, quote) in self.readings.get(msg, {}).items():
                if sid in options and cat.item(eid).id == eid and set(options) == {s.id for s in cat.item(eid).states}:
                    self.state_for_quote[quote] = sid
                    return json.dumps({"state_id": sid, "quote": quote, "confident": True})
            unk = [o for o in options if o == "unknown"] or options[-1:]
            return json.dumps({"state_id": unk[0], "quote": "", "confident": False})
        if schema_name == "requirements":
            msg = user.split("Message:\n", 1)[1].split("\n\nAlready captured")[0].split("\n\nThe previous attempt")[0].strip()
            return json.dumps({"requirements": self.requirements.get(msg, [])})
        if schema_name == "verify":
            quote = user.split("Quote from the message:\n", 1)[1].strip()
            options = re.findall(r"^- ([a-z_0-9]+):", user.split("Options:\n", 1)[1].split("Quote from the message:")[0], flags=re.M)
            if quote in self.verify_false:
                return json.dumps({"state_id": "unknown" if "unknown" in options else options[-1]})
            return json.dumps({"state_id": self.state_for_quote.get(quote, options[0])})
        if schema_name == "verify_requirement":
            quote = user.split("Quote from the message:\n", 1)[1].strip()
            return json.dumps({"supported": quote not in self.verify_false})
        if system.startswith(llm_calls.WORDING_SYSTEM[:30]):
            if self.wording_override is not None:
                return self.wording_override
            return user.split("Rewrite this question:\n\n", 1)[1].split("\nThe previous attempt")[0].strip()
        if system.startswith(llm_calls.REPLY_SYSTEM[:30]):
            if self.reply_override is not None:
                return self.reply_override
            q = user.split("Next question (verbatim):\n", 1)[1].split("\nThe previous attempt")[0].strip()
            return "Noted. " + q
        if system.startswith(llm_calls.NARRATE_SYSTEM[:30]):
            if self.narration_override is not None:
                return self.narration_override
            facts = json.loads(user.split("Facts:\n", 1)[1].split("\nThe previous attempt")[0])
            lead = facts["most_likely_shape"]
            text = (f"The solution most likely takes this shape: {lead['name']}. "
                    f"Requirements captured: {facts['requirements_captured']}. Open questions: {facts['open_questions_count']}. "
                    f"The first move: {lead['first_move']}")
            return text
        raise AssertionError(f"fake model got an unexpected call: {schema_name} / {system[:40]}")
