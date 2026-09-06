"""The requirements pack: the deliverable, assembled deterministically from
the observation log and the captured requirements. [FR-09]

What a developer needs to start: the shape the solution most likely takes and
the one that travels with it, what argued against that reading, the
requirements by class with the words they rest on, and the open questions,
which are the leading shape's needs that were never answered plus what the
visitor said they do not know.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from engine.inference import entropy, ranked, update
from engine.sensitivity import leave_one_out
from engine.types import Catalogue

from ..catalogue import DEFAULT_ROLE, Extension, unknown_state
from .ach import matrix, observations_from

NEUTRAL = 1.0


def _shape(cat: Catalogue, ext: Extension, hid: str, p: float) -> Dict:
    h = cat.hypothesis(hid)
    return {"id": h.id, "name": h.name, "group": ext.hypothesis_group.get(hid, ""),
            "probability": round(p, 4), "summary": " ".join(h.summary.split()),
            "consequence": " ".join(h.consequence.split()), "first_move": " ".join(h.first_move.split())}


CLASSES = ("stakeholder", "driver", "use_case", "functional", "data", "non_functional")
CLASS_NAMES = {"stakeholder": "stakeholder", "driver": "business driver", "use_case": "use case",
               "functional": "functional requirement", "data": "data requirement", "non_functional": "non functional requirement"}


def open_questions(cat: Catalogue, ext: Extension, leader: str | None, rows: Sequence[Dict],
                   requirements: Sequence[Dict]) -> List[Dict]:
    """What a developer still lacks, in the order that matters: the classes
    with no requirement stated (each with the question that fills it), the
    matched topics' deeper slots not filled, the leading shape's needs not
    known, then what the visitor said they do not know. Every entry names who
    can answer it. [FR-20] [FR-21] [FR-22]"""
    known = {r["evidence_id"] for r in rows if not cat.item(r["evidence_id"]).state(r["state_id"]).unknown}
    out: List[Dict] = []
    listed = set()
    topic_slots = {eid for tid in ext.active_topics for eid in ((ext.topics or {}).get(tid).slots if (ext.topics or {}).get(tid) else ())}

    def _entry(eid: str, kind: str, **extra) -> None:
        if eid in known or eid in listed:
            return
        listed.add(eid)
        item = cat.item(eid)
        out.append({"kind": kind, "evidence_id": eid, "prompt": " ".join(item.prompt.split()),
                    "answered_by": ext.role_of(eid), **extra})

    present = {r.get("group") for r in requirements}
    slot_for_class: Dict[str, str] = {}
    for eid, (g, _c) in ext.slot_requirement.items():
        if eid not in topic_slots:
            slot_for_class.setdefault(g, eid)      # the base slot fills a class; a topic slot is listed as its own kind
    for g in CLASSES:
        if g in present:
            continue
        eid = slot_for_class.get(g)
        if eid:
            _entry(eid, "class_unstated", group=g)
        else:
            out.append({"kind": "class_unstated", "evidence_id": "", "group": g,
                        "prompt": f"No {CLASS_NAMES[g]} was stated; ask for one.", "answered_by": DEFAULT_ROLE})
    for eid in sorted(topic_slots, key=lambda e: [x.id for x in cat.evidence].index(e)):
        _entry(eid, "topic_slot")
    if leader:
        for eid in ext.needs.get(leader, ()):
            _entry(eid, "topic_slot" if eid in topic_slots else "unfilled_need")
    for r in requirements:
        if r.get("group") == "open_question":
            out.append({"kind": "stated", "req_id": r.get("req_id", ""), "statement": r.get("statement", ""),
                        "quote": r.get("quote", ""), "answered_by": DEFAULT_ROLE})
    return out


def asks(ext: Extension, opens: Sequence[Dict]) -> List[Dict]:
    """Open questions grouped by who can answer them, the sponsor first; then,
    for each topic the conversation matched, the person who holds that context
    and what the conversation still lacks for it. This is the "Yves, I need ...;
    Arno, I need ..." list, produced, not remembered. [FR-20] [FR-22]"""
    order = ["the sponsor", "the process owner", "the person who does the work today", "the system owner", "finance"]
    by_role: Dict[str, List[Dict]] = {}
    for o in opens:
        by_role.setdefault(o.get("answered_by") or DEFAULT_ROLE, []).append(o)
    roles = sorted(by_role, key=lambda r: (order.index(r) if r in order else 99, r))
    out = [{"who": r, "kind": "role", "questions": [o.get("prompt") or o.get("statement") for o in by_role[r]]} for r in roles]
    for tid in ext.active_topics:
        t = (ext.topics or {}).get(tid)
        if not t:
            continue
        lacking = [o.get("prompt") for o in opens if o.get("kind") in ("class_unstated", "topic_slot", "unfilled_need")]
        out.append({"who": t.owner, "kind": "topic", "topic": t.name, "topic_id": t.id,
                    "deeper_questions_held": len(t.slots),
                    "questions": lacking,
                    "note": ("This topic has no deeper questions yet; they come from " + t.owner + ".") if not t.slots else ""})
    return out


def grouped(ext: Extension, requirements: Sequence[Dict]) -> List[Dict]:
    """Requirements by group then category, in taxonomy order, then by seq."""
    out: List[Dict] = []
    for g, cats in ext.taxonomy.items():
        rows = sorted([r for r in requirements if r.get("group") == g], key=lambda r: (cats.index(r["category"]) if r.get("category") in cats else 99, r.get("seq", 0)))
        if rows:
            out.append({"group": g, "categories": list(cats), "requirements": [dict(r) for r in rows]})
    return out


def build_pack(cat: Catalogue, ext: Extension, rows: Sequence[Dict], requirements: Sequence[Dict],
               *, questions_put: int, stop_reason: str, session_id: str, language: str = "") -> Dict:
    obs = observations_from(rows)
    posterior = update(cat, obs)
    order = ranked(posterior)
    leader = order[0][0] if order else None
    shapes = [_shape(cat, ext, hid, p) for hid, p in order]

    against: List[Dict] = []
    if leader:
        for r in rows:
            item = cat.item(r["evidence_id"])
            if item.kind != "diagnostic":
                continue
            state = item.state(r["state_id"])
            if state.unknown:
                continue
            lr = float(state.lr.get(leader, NEUTRAL))
            if lr < NEUTRAL:
                against.append({"evidence_id": item.id, "prompt": " ".join(item.prompt.split()),
                                "label": state.label, "ratio": round(lr, 2)})
        against.sort(key=lambda a: a["ratio"])

    sens = leave_one_out(cat, obs)
    answers = []
    for r in rows:
        item = cat.item(r["evidence_id"])
        st = item.state(r["state_id"])
        answers.append({"evidence_id": item.id, "kind": item.kind, "prompt": " ".join(item.prompt.split()),
                        "state_id": st.id, "label": st.label, "unknown": st.unknown,
                        "quote": r.get("raw", ""), "turn": r.get("turn", 0)})

    opens = open_questions(cat, ext, leader, rows, requirements)
    return {
        "session_id": session_id,
        "catalogue": {"id": cat.id, "version": cat.version, "title": cat.title},
        "questions_put": questions_put,
        "budget": cat.max_questions,
        "stop_reason": stop_reason,
        "entropy_bits": round(entropy(posterior), 3),
        "leader": shapes[0] if shapes else None,
        "co_travelling": shapes[1] if len(shapes) > 1 else None,
        "shapes": shapes,
        "against_leader": against,
        "load_bearing": [d for d in sens if d["shifted_conclusion"]],
        "matrix": matrix(cat, rows),
        "answers": answers,
        "requirements": grouped(ext, requirements),
        "n_requirements": len(requirements),
        "open_questions": opens,
        "asks": asks(ext, opens),
        "topics": [{"id": t, "name": (ext.topics or {}).get(t).name, "owner": (ext.topics or {}).get(t).owner}
                   for t in ext.active_topics if (ext.topics or {}).get(t)],
        "classes_unstated": [o["group"] for o in opens if o.get("kind") == "class_unstated"],
        "language": language or "en",
    }


def facts_for_narration(pack: Dict) -> Dict:
    """The only facts the narration may use. [NFR-09]"""
    lead = pack.get("leader") or {}
    co = pack.get("co_travelling") or {}
    opens = pack.get("open_questions") or []
    return {
        "most_likely_shape": {"name": lead.get("name"), "summary": lead.get("summary"),
                              "probability_percent": int(round(100 * lead.get("probability", 0))),
                              "first_move": lead.get("first_move")},
        "travels_with": {"name": co.get("name"), "probability_percent": int(round(100 * co.get("probability", 0)))} if co else None,
        "argued_against": [f"{a['prompt']} -> {a['label']}" for a in pack.get("against_leader", [])][:4],
        "requirements_captured": int(pack.get("n_requirements", 0)),
        "open_questions_count": len(opens),
        "open_questions": [o.get("prompt") or o.get("statement") for o in opens][:6],
        "questions_put": int(pack.get("questions_put", 0)),
        "stopped_because": pack.get("stop_reason"),
    }


def template_narration(facts: Dict) -> str:
    """Authored fallback when the model's narration fails its gate. [FR-13]"""
    lead = facts["most_likely_shape"]
    parts = [f"The solution most likely takes this shape: {lead['name']}. {lead['summary']}"]
    if facts.get("travels_with") and facts["travels_with"].get("name"):
        parts[0] += f" It tends to travel with: {facts['travels_with']['name']}."
    if facts.get("argued_against"):
        parts.append("What argued against it: " + "; ".join(facts["argued_against"]) + ".")
    n, k = facts["requirements_captured"], facts["open_questions_count"]
    line = f"Requirements captured: {n}. Open questions: {k}."
    if facts.get("open_questions"):
        line += " They are: " + "; ".join(q for q in facts["open_questions"] if q) + "."
    parts.append(line)
    if lead.get("first_move"):
        parts.append(f"The first move: {lead['first_move']}")
    return "\n\n".join(parts)
