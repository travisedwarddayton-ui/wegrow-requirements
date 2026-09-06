"""Run one message through the graph in process with the real model and print
what was read, what was dropped and why. Diagnostic only; persistence off.

    WG_PERSIST=0 .venv/bin/python scripts/trace_turn.py "message" [pending_item]
"""
from __future__ import annotations

import asyncio
import json
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from engine.controller import advance

from wegrow.catalogue import catalogue
from wegrow.chat.graph import conversation


def main() -> None:
    cat = catalogue()
    msg = sys.argv[1]
    pending = sys.argv[2] if len(sys.argv) > 2 else advance(cat, []).evidence.id
    state = {"session_id": "trace", "turn_seq": 1, "topic": "", "message": msg, "history": [], "observations": [],
             "requirements": [], "pending": pending, "question_asked": " ".join(cat.item(pending).prompt.split()),
             "prev_posterior": {}, "claims": [], "req_candidates": [], "events": []}
    final = asyncio.run(conversation.ainvoke(state))
    print("candidates:", final["candidates"])
    print("observations:")
    for o in final["observations"]:
        print(f"   {o['evidence_id']} = {o['state_id']}  {o.get('raw','')!r}")
    print("dropped readings:")
    for d in final["dropped"]:
        print(f"   {d.get('evidence_id')}={d.get('state_id')} | {d.get('why')} | {d.get('quote')!r}")
    print("requirements:")
    for r in final["requirements"]:
        print(f"   R{r['seq']} [{r['group']}/{r['category']}] {r['statement']}  {r['quote']!r}")
    print("dropped requirements:")
    for r in final["reqs_dropped"]:
        print(f"   {r.get('statement')!r} | {r.get('why')}")
    print("attempts: req", final["req_attempt"], "extract", final["extract_attempt"])
    print("question:", (final.get("question") or {}).get("text"))
    print("reply:", final.get("reply"))


if __name__ == "__main__":
    main()
