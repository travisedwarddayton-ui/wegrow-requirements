"""The Analysis of Competing Hypotheses view of an observation log. [FR-06] [FR-07]

Deterministic. Heuer's method is a matrix of evidence against hypotheses, read
for INCONSISTENCY: the hypothesis with the least evidence against it wins, and
the analyst reports what argues against the leader and what would change the
conclusion. The engine carries the arithmetic; this module renders it.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from engine.inference import ranked as _ranked, update
from engine.selection import rank_candidates
from engine.types import Catalogue, Observation

from ..catalogue import Extension

NEUTRAL = 1.0


def observations_from(rows: Sequence[Dict]) -> List[Observation]:
    return [Observation(r["evidence_id"], r["state_id"], r.get("raw", "")) for r in rows]


def known_readings(cat: Catalogue, rows: Sequence[Dict]) -> int:
    """Diagnostic observations that moved something: unknowns do not count."""
    n = 0
    for r in rows:
        item = cat.item(r["evidence_id"])
        if item.kind == "diagnostic" and not item.state(r["state_id"]).unknown:
            n += 1
    return n


def enough_to_show(cat: Catalogue, rows: Sequence[Dict]) -> bool:
    """Nothing is ranked before the catalogue's own minimum has been gathered. [FR-07]"""
    return known_readings(cat, rows) >= cat.min_questions


def matrix(cat: Catalogue, rows: Sequence[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for r in rows:
        item = cat.item(r["evidence_id"])
        if item.kind != "diagnostic":
            continue
        state = item.state(r["state_id"])
        if state.unknown:
            continue
        cells = {}
        for h in cat.hypotheses:
            lr = float(state.lr.get(h.id, NEUTRAL))
            cells[h.id] = "consistent" if lr > NEUTRAL else "inconsistent" if lr < NEUTRAL else "neutral"
        out.append({"evidence_id": item.id, "prompt": " ".join(item.prompt.split()),
                    "state_id": state.id, "label": state.label, "cells": cells})
    return out


def view(cat: Catalogue, ext: Extension, rows: Sequence[Dict], prev_posterior: Dict[str, float] | None = None) -> Dict:
    obs = observations_from(rows)
    posterior = update(cat, obs)
    order = _ranked(posterior)
    leader = order[0][0] if order else None
    prev = prev_posterior or {}

    ranked_out = []
    for hid, p in order:
        h = cat.hypothesis(hid)
        ranked_out.append({"id": hid, "name": h.name, "group": ext.hypothesis_group.get(hid, ""),
                           "probability": round(p, 4),
                           "delta": round(p - prev.get(hid, p), 4) if prev else 0.0})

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

    asked = [r["evidence_id"] for r in rows]
    would = [{"evidence_id": e.id, "prompt": " ".join(e.prompt.split()), "gain": round(g, 3)}
             for e, g in rank_candidates(cat, posterior, asked)[:3] if g > 0]

    return {"posterior": posterior, "ranked": ranked_out, "leader": leader,
            "against_leader": against, "would_change": would, "matrix": matrix(cat, rows)}
