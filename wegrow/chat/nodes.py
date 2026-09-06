"""Nodes of the conversation graph. Deterministic nodes decide; model nodes
propose; gate nodes judge and send weak work back within a budget. [NFR-04]

Every gate fails closed to authored text, so the conversation is coherent with
the model down [FR-13], and a model that leaks the running ranking into a
question or invents a number in the summary is caught before the visitor sees
it. [NFR-09]
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Dict, List, Optional, Sequence

from langgraph.config import get_stream_writer
from langgraph.types import Send

from engine.controller import advance
from engine.types import Catalogue

from .. import store
from ..catalogue import Extension, catalogue as load_catalogue, extension as load_extension, match_topics, readable_items, unknown_state
from ..config import settings
from . import grounding, llm_calls
from .ach import enough_to_show, known_readings, observations_from, view
from .pack import build_pack, facts_for_narration, template_narration
from .state import Claim, ReqCandidate, Requirement, TurnState

log = logging.getLogger("wg.chat")

MAX_ATTEMPTS = 2
REPLY_MAX_WORDS = 60
NARRATION_MAX_WORDS = 190
WORDING_MAX_WORDS = 40
WORDING_MAX_CHARS = 240
LEAK_WORDS = ("hypoth", "probab", "score", "root cause", "cause racine", "shape of the solution", "solution shape", "forme de la solution")
CURRENCY_WORDS = ("dollar", "dollars", "euro", "euros", "pound", "pounds", "usd", "eur", "gbp")
CURRENCY_SYMBOLS = ("$", "€", "£")
_CURRENCY_RE = re.compile(r"\b(?:" + "|".join(CURRENCY_WORDS) + r")\b")


def names_currency(text: str) -> bool:
    """Whole words only: "eur" is inside fournisseur, valeur and entrepreneur. [FR-24] [NFR-09]"""
    low = (text or "").lower()
    return bool(_CURRENCY_RE.search(low)) or any(sym in low for sym in CURRENCY_SYMBOLS)
PROMISE_WORDS = ("guarantee", "we will fix", "i will fix", "we will build")


def _emit(state: TurnState, event: Dict) -> Dict:
    """Stream the event now and record it for idempotent replay. [FR-10]"""
    try:
        get_stream_writer()(event)
    except Exception:  # not inside a streaming run (tests, ainvoke)
        pass
    return {"events": [event]}


def _merge_events(acc: Dict, new: Dict) -> Dict:
    return {"events": (acc.get("events") or []) + (new.get("events") or [])}


def _cat(state: Optional[TurnState] = None) -> Catalogue:
    """The catalogue for this conversation: base plus its matched topics' slots. [FR-22]"""
    return load_catalogue(tuple((state or {}).get("domain_topics") or ()))


def _ext(state: Optional[TurnState] = None) -> Extension:
    return load_extension(tuple((state or {}).get("domain_topics") or ()))


def _progress(state: TurnState, stage: str, detail: str = "") -> Dict:
    """[FR-23] the visitor sees what is happening while the turn runs; the
    event carries the seconds since the turn began, so latency is measured
    per stage, not promised."""
    return _emit(state, {"type": "progress", "stage": stage, "detail": detail,
                         "elapsed_s": round(time.time() - float(state.get("t0") or time.time()), 1)})


# ----------------------------------------------------------------------- ingest
def ingest(state: TurnState) -> Dict:
    msg = (state.get("message") or "").strip()[: settings.max_input_chars]
    history = list(state.get("history") or [])
    history.append({"role": "visitor", "text": msg, "seq": state.get("turn_seq", 0)})
    topics = list(state.get("domain_topics") or [])
    if int(state.get("turn_seq", 0)) <= 1:
        # [FR-22] the topic in the visitor's few words and the opener decide which pack topics apply
        topics = sorted(set(topics) | set(match_topics(f"{state.get('topic', '')} {msg}")))
    return {
        "message": msg, "history": history, "t0": time.time(), "domain_topics": topics,
        "candidates": [], "claims": [], "req_candidates": [], "claims_verified": [], "reqs_verified": [],
        "grounded": [], "dropped": [], "reqs_grounded": [], "reqs_dropped": [],
        "extract_attempt": 0, "req_attempt": 0, "req_findings": [],
        "committed_now": [], "reqs_committed_now": [],
        "question": None, "wording_candidate": "", "wording_attempt": 0, "wording_findings": [],
        "reply": "", "reply_candidate": "", "reply_attempt": 0, "reply_findings": [],
        "pack": None, "narration_candidate": "", "narration_attempt": 0, "narration_findings": [],
        "events": [], "finished": False, "stored": False,
    }


# ------------------------------------------------------------------------ scope
async def scope(state: TurnState) -> Dict:
    """[FR-02] which open items does the message speak to."""
    cat = _cat(state)
    pending = state.get("pending")
    items = readable_items(cat, state.get("observations") or [], pending)
    if not state.get("message"):
        return {"candidates": [pending] if pending else []}
    found, language = await llm_calls.scope(state["message"], items, pending, detect_language=not state.get("language"))
    if found is None:
        found = []
    if pending and pending not in found:
        found = [pending] + found
    out = {"candidates": found[: llm_calls.MAX_CANDIDATES]}
    if language and not state.get("language"):
        out["language"] = language          # [FR-24] the visitor's language, read once, kept for the conversation
    out = {**out, **_progress(state, "reading", f"{len(out['candidates'])} points to read")}
    return out


def is_option_click(cat: Catalogue, message: str) -> bool:
    """A message that is exactly one of the catalogue's option labels. [FR-12]"""
    m = grounding.norm(message)
    return any(m == grounding.norm(s.label) or m == s.id for e in cat.evidence for s in e.states)


def fan_out(state: TurnState):
    """One classification per candidate item and, unless the message is an
    option click, one extraction, in parallel. A click states no requirement."""
    if not state.get("message"):
        return "verify"
    sends = []
    if not is_option_click(_cat(state), state["message"]):
        sends.append(Send("extract", {"message": state["message"], "requirements": state.get("requirements") or [],
                                      "req_findings": [], "req_attempt": state.get("req_attempt", 0),
                                      "language": state.get("language", ""), "domain_topics": state.get("domain_topics") or []}))
    for c in state.get("candidates") or []:
        sends.append(Send("classify", {"message": state["message"], "evidence_id": c, "domain_topics": state.get("domain_topics") or [],
                                       "question_asked": state.get("question_asked", "") if c == state.get("pending") else ""}))
    return sends or "verify"


def slot_claim(item, message: str, is_pending: bool) -> Optional[Claim]:
    """A capture slot put as the question and answered in words takes the
    visitor's words as its value, no model needed: any substantive answer to
    "what must it respect" IS the answer. A click on its "not sure" option and
    an empty message are not. [FR-02] [FR-12]"""
    if item.kind != "valuation" or not is_pending:
        return None
    text = (message or "").strip()
    if not text or any(grounding.norm(text) == grounding.norm(st.label) or text == st.id for st in item.states):
        return None
    given = next((st for st in item.states if not st.unknown), None)
    if given is None:
        return None
    return {"evidence_id": item.id, "state_id": given.id, "quote": text[:400], "confident": True, "source": "slot"}


async def classify(payload: Dict) -> Dict:
    cat = _cat(payload)
    item = cat.item(payload["evidence_id"])
    direct = slot_claim(item, payload["message"], bool(payload.get("question_asked")))
    if direct is not None:
        return {"claims": [direct]}
    claim = await llm_calls.classify_grounded(item, payload["message"], payload.get("question_asked", ""))
    return {"claims": [claim]}


async def extract(payload: Dict) -> Dict:
    """[FR-02] [FR-03] requirement statements stated in the message."""
    existing = [r["statement"] for r in payload.get("requirements") or []]
    found = await llm_calls.extract_requirements(payload["message"], _ext(payload), payload.get("req_findings") or [], existing,
                                                 language=payload.get("language", ""))
    return {"req_candidates": found or [], "req_attempt": int(payload.get("req_attempt", 0)) + 1}


# ----------------------------------------------------------------------- verify
async def verify(state: TurnState) -> Dict:
    """Second, independent reading of every quoted claim and every requirement:
    does the quote support it at all. Heuer's discipline applied to the reader
    itself: a confident reading of the wrong sentence is manufactured
    evidence. [FR-08]"""
    cat = _cat(state)
    msg = state.get("message", "")
    done = {(c["evidence_id"], c.get("source")) for c in state.get("claims_verified") or []}
    out: List[Claim] = list(state.get("claims_verified") or [])
    prog = _progress(state, "checking", "checking every reading against your words")
    to_read: List[Claim] = []
    for c in state.get("claims") or []:
        if (c["evidence_id"], c.get("source")) in done:
            continue
        done.add((c["evidence_id"], c.get("source")))
        if not c.get("quote") or not c.get("confident") or c.get("source") == "slot":
            out.append(c)
            continue
        item = cat.item(c["evidence_id"])
        if c["state_id"] == unknown_state(item) or grounding.norm(c["quote"]) == grounding.norm(item.state(c["state_id"]).label):
            out.append(c)          # option clicks verify themselves
            continue
        to_read.append(c)
    # every second reading in parallel: the turn costs the slowest reading, not the sum [FR-23] [NFR-10]
    seconds = await asyncio.gather(*(llm_calls.verify_claim(cat.item(c["evidence_id"]), c["quote"], msg) for c in to_read))
    for c, second in zip(to_read, seconds):
        if second is not None and second != c["state_id"]:
            out.append({**c, "confident": False, "why": f"second reading disagrees ({second})"})
        else:
            out.append(c)

    rdone = {(r.get("statement"), r.get("source")) for r in state.get("reqs_verified") or []}
    rout: List[ReqCandidate] = list(state.get("reqs_verified") or [])
    to_check: List[ReqCandidate] = []
    for r in state.get("req_candidates") or []:
        key = (r.get("statement"), r.get("source"))
        if key in rdone:
            continue
        rdone.add(key)
        if not r.get("quote") or not r.get("statement") or not grounding.quote_in(msg, r.get("quote", "")):
            rout.append(r)          # the deterministic gate will drop it; no model call spent
            continue
        to_check.append(r)
    oks = await asyncio.gather(*(llm_calls.verify_requirement(r["statement"], r["quote"], msg) for r in to_check))
    for r, ok in zip(to_check, oks):
        rout.append({**r, "confident": False, "why": "quote does not state the statement"} if ok is False else r)
    return {"claims_verified": out, "reqs_verified": rout, **prog}


# ------------------------------------------------------------------ ground gate
def ground_gate(state: TurnState) -> Dict:
    """[FR-08] the deterministic rules, from grounding.py, applied to this turn."""
    cat = _cat(state)
    ext = _ext(state)
    msg = state.get("message") or ""
    known = {o["evidence_id"]: o["state_id"] for o in state.get("observations") or []}
    grounded: List[Claim] = []
    dropped: List[Dict] = []
    seen = set()
    for c in state.get("claims_verified") or []:
        item = cat.item(c["evidence_id"])
        if c["evidence_id"] in seen:
            continue
        if c["state_id"] == unknown_state(item):
            dropped.append({**c, "why": "unknown"})
            continue
        if not c.get("confident"):
            dropped.append({**c, "why": c.get("why") or "not confident"})
            continue
        if not grounding.quote_in(msg, c.get("quote", "")):
            dropped.append({**c, "why": "quote not in message"})
            continue
        if known.get(c["evidence_id"]) == c["state_id"]:
            dropped.append({**c, "why": "already recorded"})
            continue
        seen.add(c["evidence_id"])
        grounded.append(c)

    existing = [r["statement"] for r in state.get("requirements") or []]
    reqs_grounded: List[ReqCandidate] = []
    reqs_dropped: List[Dict] = []
    findings: List[str] = []
    for r in state.get("reqs_verified") or []:
        if not r.get("confident", True):
            reqs_dropped.append({**r, "why": r.get("why") or "not confident"})
            findings.append(f"the statement '{r.get('statement', '')}' says more than its quote; restate only what the quote says, or leave it out")
            continue
        why = grounding.statement_findings(r.get("statement", ""), r.get("quote", ""), msg, ext.categories,
                                           r.get("category", ""), existing + [g["statement"] for g in reqs_grounded])
        if r.get("group") and r.get("category") and ext.group_of(r["category"]) != r["group"]:
            why.append("group does not match category")
        if why:
            reqs_dropped.append({**r, "why": "; ".join(why)})
            findings.extend(w for w in why if "duplicate" not in w)
            continue
        reqs_grounded.append(r)
    return {"grounded": grounded, "dropped": dropped, "reqs_grounded": reqs_grounded,
            "reqs_dropped": reqs_dropped, "req_findings": sorted(set(findings))}


def after_ground(state: TurnState) -> str:
    pending = state.get("pending")
    covered = {c["evidence_id"] for c in state.get("grounded") or []}
    already = {o["evidence_id"] for o in state.get("observations") or []}
    if pending and pending not in covered and pending not in already and state.get("extract_attempt", 0) < MAX_ATTEMPTS:
        return "refine_extract"
    if state.get("req_findings") and state.get("req_attempt", 0) < MAX_ATTEMPTS and state.get("message"):
        return "refine_requirements"
    return "commit"


async def refine_extract(state: TurnState) -> Dict:
    """One more reading of the message against the question just asked. It
    goes through the same quote rule and second reading as any other claim."""
    cat = _cat(state)
    item = cat.item(state["pending"])
    direct = slot_claim(item, state.get("message", ""), True)
    if direct is not None:
        return {"claims": [{**direct, "source": "refine"}], "extract_attempt": state.get("extract_attempt", 0) + 1}
    claim = await llm_calls.classify_grounded(item, state.get("message", ""), state.get("question_asked", ""))
    return {"claims": [{**claim, "source": "refine"}], "extract_attempt": state.get("extract_attempt", 0) + 1}


async def refine_requirements(state: TurnState) -> Dict:
    """Extraction again with the gate's findings as instructions. Budgeted."""
    existing = [r["statement"] for r in state.get("requirements") or []] + [r["statement"] for r in state.get("reqs_grounded") or []]
    found = await llm_calls.extract_requirements(state.get("message", ""), _ext(state), state.get("req_findings") or [], existing)
    cands = [{**r, "source": "refine"} for r in (found or [])]
    return {"req_candidates": cands, "req_attempt": state.get("req_attempt", 0) + 1, "req_findings": []}


# ----------------------------------------------------------------------- commit
def commit(state: TurnState) -> Dict:
    """Observations one per item, last known wins; requirements keyed by
    content hash; a capture slot answered becomes a requirement. [FR-02] [NFR-01]"""
    cat = _cat(state)
    ext = _ext(state)
    turn = state.get("turn_seq", 0)
    sid = state.get("session_id", "")
    for d in state.get("dropped") or []:
        log.info("turn %s dropped reading %s=%s: %s (%r)", turn, d.get("evidence_id"), d.get("state_id"), d.get("why"), (d.get("quote") or "")[:60])
    for d in state.get("reqs_dropped") or []:
        log.info("turn %s dropped requirement %r: %s", turn, (d.get("statement") or "")[:80], d.get("why"))
    rows = {o["evidence_id"]: dict(o) for o in state.get("observations") or []}
    committed: List[Dict] = []
    for c in state.get("grounded") or []:
        rows[c["evidence_id"]] = {"evidence_id": c["evidence_id"], "state_id": c["state_id"],
                                  "raw": c.get("quote", ""), "turn": turn}
        committed.append(rows[c["evidence_id"]] | {"quote": c.get("quote", "")})
    pending = state.get("pending")
    misses = dict(state.get("misses") or {})
    if pending and pending not in rows:
        item = cat.item(pending)
        # The question was put and the message did not answer it. An explicit
        # "I am not sure" is a finding and is recorded. A message that simply
        # spoke of something else leaves the item open once, so the controller
        # may put it again; a second miss records unknown. [FR-02] [FR-05]
        explicit = any(c.get("evidence_id") == pending and c.get("confident") and cat.item(pending).state(c["state_id"]).unknown
                       for c in state.get("claims_verified") or [])
        misses[pending] = misses.get(pending, 0) + 1
        if explicit or misses[pending] >= 2 or not (state.get("grounded") or state.get("reqs_grounded")):
            rows[pending] = {"evidence_id": pending, "state_id": unknown_state(item), "raw": "", "turn": turn}
            committed.append(rows[pending] | {"quote": ""})
    order = {e.id: i for i, e in enumerate(cat.evidence)}
    observations = sorted(rows.values(), key=lambda r: order.get(r["evidence_id"], 999))

    requirements: List[Requirement] = [dict(r) for r in state.get("requirements") or []]
    ids = {r["req_id"] for r in requirements}
    new: List[Requirement] = []

    def _add(group: str, category: str, statement: str, quote: str, slot: str) -> Optional[Requirement]:
        rid = grounding.requirement_id(sid, group, category, statement)
        if rid in ids:
            return None
        ids.add(rid)
        req: Requirement = {"req_id": rid, "seq": len(requirements) + len(new) + 1, "group": group, "category": category,
                            "statement": statement, "quote": quote, "turn": turn, "slot": slot}
        new.append(req)
        return req

    grounded_reqs = list(state.get("reqs_grounded") or [])
    used = set()
    # A capture slot answered "given" is a requirement of its own category; if
    # the extractor already worded the same words, that wording carries the slot.
    for c in committed:
        item = cat.item(c["evidence_id"])
        if item.kind != "valuation" or item.state(c["state_id"]).unknown or not c.get("quote"):
            continue
        if grounding.norm(c["quote"]) == grounding.norm(item.state(c["state_id"]).label):
            continue        # a label is not a statement
        group, category = ext.slot_requirement[item.id]
        match = None
        for i, r in enumerate(grounded_reqs):
            if i in used:
                continue
            # the extractor's wording carries the slot when its quote lies inside the slot's words
            if grounding.quote_in(c["quote"], r.get("quote", "")) or grounding.jaccard(r.get("quote", ""), c["quote"]) >= 0.5:
                match = i
                break
        if match is not None:
            used.add(match)
            r = grounded_reqs[match]
            _add(group, category, r["statement"], r["quote"], item.id)
        else:
            _add(group, category, c["quote"], c["quote"], item.id)
    for i, r in enumerate(grounded_reqs):
        if i in used:
            continue
        _add(r["group"], r["category"], r["statement"], r["quote"], "")

    out: Dict = {"observations": observations, "committed_now": committed, "pending": None,
                 "requirements": requirements + new, "reqs_committed_now": new, "misses": misses}
    for c in committed:
        item = cat.item(c["evidence_id"])
        st = item.state(c["state_id"])
        out = {**out, **_merge_events(out, _emit(state, {
            "type": "evidence", "evidence_id": item.id, "kind": item.kind, "prompt": " ".join(item.prompt.split()),
            "state_id": st.id, "label": st.label, "quote": c.get("quote", ""), "unknown": st.unknown}))}
    for r in new:
        out = {**out, **_merge_events(out, _emit(state, {"type": "requirement", **r}))}
    return out


# ------------------------------------------------------------- ach and decide
def ach_update(state: TurnState) -> Dict:
    """[FR-07] the board, hidden until the minimum readings exist."""
    cat = _cat(state)
    rows = state.get("observations") or []
    v = view(cat, _ext(state), rows, state.get("prev_posterior") or {})
    ready = enough_to_show(cat, rows)
    ev = _emit(state, {"type": "hypotheses", "ready": ready,
                       "ranked": v["ranked"] if ready else [], "leader": v["leader"] if ready else None,
                       "against_leader": v["against_leader"] if ready else [],
                       "would_change": v["would_change"] if ready else [],
                       "readings": known_readings(cat, rows), "needed": cat.min_questions})
    return {"posterior": v["posterior"], "ranked": v["ranked"],
            "ach": {"matrix": v["matrix"], "against_leader": v["against_leader"], "would_change": v["would_change"],
                    "leader": v["leader"]}, **ev}


def decide(state: TurnState) -> Dict:
    """[FR-05] [FR-06] the controller; the budget counts questions put, not evidence held."""
    cat = _cat(state)
    step = advance(cat, observations_from(state.get("observations") or []),
                   questions_asked=max(0, int(state.get("turn_seq", 0)) - 1))
    return {"step": {"done": step.done, "evidence_id": step.evidence.id if step.evidence else None,
                     "expected_gain": round(step.expected_gain, 4), "asked": step.asked, "stop_reason": step.stop_reason}}


def after_decide(state: TurnState) -> str:
    return "conclude" if state["step"]["done"] else "word_question"




# ------------------------------------------------------------- question wording
async def word_question(state: TurnState) -> Dict:
    cat = _cat(state)
    item = cat.item(state["step"]["evidence_id"])
    prog = _progress(state, "writing", "wording the next question") if not state.get("wording_attempt") else {}
    cand = await llm_calls.word_question(item, state.get("topic", ""), state.get("wording_findings") or [],
                                         language=state.get("language", ""))
    return {"wording_candidate": cand or "", "wording_attempt": state.get("wording_attempt", 0) + 1, **prog}


def wording_findings(cat: Catalogue, cand: str, canonical: str) -> List[str]:
    """The wording rules, defined once. [NFR-09]"""
    out: List[str] = []
    if not cand:
        return ["empty"]
    if len(cand) > WORDING_MAX_CHARS or grounding.word_count(cand) > WORDING_MAX_WORDS:
        out.append(f"over {WORDING_MAX_WORDS} words")
    if not cand.rstrip().endswith("?") or cand.count("?") > 1 or "\n" in cand.strip():
        out.append("not one plain question ending in a question mark")
    low = cand.lower()
    if any(w in low for w in LEAK_WORDS):
        out.append("mentions the method")
    if names_currency(cand) and not names_currency(canonical):
        out.append("names a currency the question does not")
    for h in cat.hypotheses:
        if h.name.lower() in low:
            out.append(f"names a shape ({h.name})")
    return out


def wording_gate(state: TurnState) -> Dict:
    cat = _cat(state)
    item = cat.item(state["step"]["evidence_id"])
    canonical = " ".join(item.prompt.split())
    cand = state.get("wording_candidate") or ""
    findings = wording_findings(cat, cand, canonical)
    strong = not findings
    if findings:
        log.info("turn %s wording attempt %s rejected: %s", state.get("turn_seq"), state.get("wording_attempt"), findings)
    if not strong and state.get("wording_attempt", 0) < MAX_ATTEMPTS and cand:
        return {"wording_findings": findings, "question": None}
    text = cand if strong else canonical
    # A capture slot is answered in words; only its "not sure" is clickable. [FR-12]
    offered = [s for s in item.states if item.kind != "valuation" or s.unknown]
    q = {"evidence_id": item.id, "kind": item.kind, "text": text, "canonical": canonical,
         "options": [{"id": s.id, "label": s.label} for s in offered]}
    ev = _emit(state, {"type": "question", "evidence_id": item.id, "kind": item.kind, "text": text, "options": q["options"],
                       "expected_gain": state["step"]["expected_gain"], "asked": state["step"]["asked"],
                       "budget": cat.max_questions})
    return {"question": q, "wording_findings": findings, "pending": item.id, "question_asked": text, **ev}


def after_wording(state: TurnState) -> str:
    return "compose_reply" if state.get("question") else "word_question"


# ----------------------------------------------------------------------- reply
def _facts(state: TurnState) -> List[str]:
    cat = _cat(state)
    out = []
    for c in state.get("committed_now") or []:
        item = cat.item(c["evidence_id"])
        st = item.state(c["state_id"])
        if st.unknown and not c.get("quote"):
            out.append(f"{' '.join(item.prompt.split())} -> not answered yet (the message did not address it)")
        else:
            out.append(f"{' '.join(item.prompt.split())} -> {st.label}")
    for r in state.get("reqs_committed_now") or []:
        out.append(f"requirement ({r['group']}, {r['category']}): {r['statement']}")
    return out


async def compose_reply(state: TurnState) -> Dict:
    cand = await llm_calls.compose_reply(_facts(state), state["question"]["text"], state.get("reply_findings") or [],
                                         language=state.get("language", ""))
    return {"reply_candidate": cand or "", "reply_attempt": state.get("reply_attempt", 0) + 1}


def reply_findings(cat: Catalogue, cand: str, question: str, facts: Sequence[str]) -> List[str]:
    """The reply rules, defined once. [NFR-09]"""
    out: List[str] = []
    if not cand:
        return ["empty"]
    if question not in cand:
        out.append("the question is not included word for word")
    if grounding.word_count(cand) > REPLY_MAX_WORDS:
        out.append("too long")
    low = cand.lower()
    for h in cat.hypotheses:
        if h.name.lower() in low:
            out.append(f"names a shape ({h.name})")
    if any(w in low for w in LEAK_WORDS):
        out.append("mentions the method")
    extra = grounding.numbers(cand) - grounding.numbers(" ".join(facts) + " " + question)
    if extra:
        out.append("uses numbers that were not in the facts: " + ", ".join(sorted(extra)))
    if any(w in low for w in PROMISE_WORDS):
        out.append("promises")
    return out


def reply_gate(state: TurnState) -> Dict:
    cat = _cat(state)
    cand = (state.get("reply_candidate") or "").strip()
    q = state["question"]["text"]
    findings = reply_findings(cat, cand, q, _facts(state))
    strong = not findings
    if findings:
        log.info("turn %s reply attempt %s rejected: %s", state.get("turn_seq"), state.get("reply_attempt"), findings)
    if not strong and state.get("reply_attempt", 0) < MAX_ATTEMPTS and cand:
        return {"reply_findings": findings, "reply": ""}
    text = cand if strong else ("Noted. " + q if (state.get("committed_now") or state.get("reqs_committed_now")) else q)
    return {"reply": text, "reply_findings": findings, **_emit(state, {"type": "reply", "text": text})}


def after_reply(state: TurnState) -> str:
    return "persist" if state.get("reply") else "compose_reply"


# -------------------------------------------------------------------- conclude
def conclude(state: TurnState) -> Dict:
    """[FR-09] the pack, deterministic."""
    pack = build_pack(_cat(state), _ext(state), state.get("observations") or [], state.get("requirements") or [],
                      questions_put=max(0, int(state.get("turn_seq", 0)) - 1),
                      stop_reason=state["step"]["stop_reason"], session_id=state.get("session_id", ""),
                      language=state.get("language", ""))
    return {"pack": pack, **_emit(state, {"type": "pack", **pack})}


async def narrate(state: TurnState) -> Dict:
    cand = await llm_calls.narrate(facts_for_narration(state["pack"]), state.get("narration_findings") or [],
                                   language=state.get("language", ""))
    return {"narration_candidate": cand or "", "narration_attempt": state.get("narration_attempt", 0) + 1}


_NUMBER_WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
                 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
                 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty"}


_NUMBER_WORDS_FR = {0: "aucun|aucune|zéro", 1: "un|une", 2: "deux", 3: "trois", 4: "quatre", 5: "cinq", 6: "six", 7: "sept",
                    8: "huit", 9: "neuf", 10: "dix", 11: "onze", 12: "douze", 13: "treize", 14: "quatorze", 15: "quinze",
                    16: "seize", 17: "dix-sept", 18: "dix-huit", 19: "dix-neuf", 20: "vingt"}


def _states_count(text: str, n: int) -> bool:
    """A count as a figure or as a word, in English or French. [FR-24]"""
    low = text.lower()
    if re.search(rf"(?<!\d){int(n)}(?!\d)", low):
        return True
    words = "|".join(w for w in (_NUMBER_WORDS.get(int(n), ""), _NUMBER_WORDS_FR.get(int(n), "")) if w)
    return bool(words) and re.search(rf"\b(?:{words})\b", low) is not None


def narration_findings(cat: Catalogue, cand: str, facts: Dict) -> List[str]:
    """The narration rules, defined once. [NFR-09]"""
    out: List[str] = []
    if not cand:
        return ["empty"]
    low = cand.lower()
    allowed_names = {(facts["most_likely_shape"].get("name") or "").lower()}
    if facts.get("travels_with"):
        allowed_names.add((facts["travels_with"].get("name") or "").lower())
    for h in cat.hypotheses:
        if h.name.lower() in low and h.name.lower() not in allowed_names:
            out.append(f"names a shape that is not in the result ({h.name})")
    extra = grounding.numbers(cand) - grounding.numbers(str(facts))
    if extra:
        out.append("uses numbers that are not in the facts: " + ", ".join(sorted(extra)))
    if grounding.word_count(cand) > NARRATION_MAX_WORDS:
        out.append("too long")
    fm = (facts["most_likely_shape"].get("first_move") or "").lower()
    if fm and not any(w in low for w in fm.split()[:3] if len(w) > 3):
        out.append("does not mention the first move")
    if not (_states_count(cand, facts["requirements_captured"]) and _states_count(cand, facts["open_questions_count"])):
        out.append("does not state the count of requirements and of open questions, as a figure or a word")
    if "http" in low:
        out.append("links")
    return out


def narration_gate(state: TurnState) -> Dict:
    cat = _cat(state)
    facts = facts_for_narration(state["pack"])
    cand = (state.get("narration_candidate") or "").strip()
    findings = narration_findings(cat, cand, facts)
    strong = not findings
    if findings:
        log.info("turn %s narration attempt %s rejected: %s :: %r", state.get("turn_seq"), state.get("narration_attempt"), findings, cand[:240])
    if not strong and state.get("narration_attempt", 0) < MAX_ATTEMPTS and cand:
        return {"narration_findings": findings, "reply": ""}
    text = cand if strong else template_narration(facts)
    return {"reply": text, "narration_findings": findings, "finished": True,
            **_emit(state, {"type": "reply", "text": text, "final": True})}


def after_narration(state: TurnState) -> str:
    return "persist" if state.get("reply") else "narrate"


# ---------------------------------------------------------------------- persist
async def persist(state: TurnState) -> Dict:
    """[FR-11] every turn, merged on keys; a failed write warns and the turn
    completes. The graph is the product, so the write is a node. [FR-10]"""
    history = list(state.get("history") or [])
    history.append({"role": "assistant", "text": state.get("reply", ""), "seq": state.get("turn_seq", 0),
                    "evidence_ids": [c["evidence_id"] for c in state.get("committed_now") or []],
                    "req_ids": [r["req_id"] for r in state.get("reqs_committed_now") or []]})
    out: Dict = {"history": history, "prev_posterior": state.get("posterior") or {}, "stored": False}
    if not settings.persist_enabled:
        return out
    snapshot = {**state, "history": history, "prev_posterior": out["prev_posterior"]}
    try:
        await asyncio.to_thread(store.persist_turn, snapshot)
        out["stored"] = True
    except store.StoreUnavailable as e:
        log.error("turn not stored for %s: %s", state.get("session_id"), e)
        out = {**out, **_emit(state, {"type": "warning", "message": "not_stored"})}
    return out
