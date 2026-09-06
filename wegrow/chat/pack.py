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

from ..catalogue import Extension, unknown_state
from .ach import matrix, observations_from

NEUTRAL = 1.0


def _shape(cat: Catalogue, ext: Extension, hid: str, p: float) -> Dict:
    h = cat.hypothesis(hid)
    return {"id": h.id, "name": h.name, "group": ext.hypothesis_group.get(hid, ""),
            "probability": round(p, 4), "summary": " ".join(h.summary.split()),
            "consequence": " ".join(h.consequence.split()), "first_move": " ".join(h.first_move.split())}


def open_questions(cat: Catalogue, ext: Extension, leader: str | None, rows: Sequence[Dict],
                   requirements: Sequence[Dict]) -> List[Dict]:
    """The leading shape's needs not known, then explicit open questions."""
    known = {r["evidence_id"] for r in rows if not cat.item(r["evidence_id"]).state(r["state_id"]).unknown}
    out: List[Dict] = []
    if leader:
        for eid in ext.needs.get(leader, ()):
            if eid not in known:
                item = cat.item(eid)
                out.append({"kind": "unfilled_need", "evidence_id": eid, "prompt": " ".join(item.prompt.split())})
    for r in requirements:
        if r.get("group") == "open_question":
            out.append({"kind": "stated", "req_id": r.get("req_id", ""), "statement": r.get("statement", ""),
                        "quote": r.get("quote", "")})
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
               *, questions_put: int, stop_reason: str, session_id: str) -> Dict:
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
        "open_questions": open_questions(cat, ext, leader, rows, requirements),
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
