"""Drive one real conversation against the running service and the real model,
printing the seconds each turn took. [NFR-10]

    .venv/bin/python scripts/chat_live.py [base_url] [--script tests/live/supplier_onboarding.json]

The script gives an opener, free text answers keyed by the item they answer,
and the option index to click for everything else, so a run is reproducible;
the timings are what the 4090 actually did, not a promise.
"""
from __future__ import annotations

import json
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "http://127.0.0.1:8149"


def events(text: str):
    out = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def main() -> None:
    script_path = sys.argv[sys.argv.index("--script") + 1] if "--script" in sys.argv else "tests/live/supplier_onboarding.json"
    script = json.load(open(script_path))
    answers = script.get("answers", {})
    best = script.get("best_option", {})
    with httpx.Client(base_url=BASE, timeout=600) as c:
        t0 = time.time()
        s = c.post("/session", json={"topic": script.get("topic", "")}).json()
        print(f"[open  {time.time() - t0:5.1f}s] {s['opener']}\n")
        sid, seq = s["session_id"], 0
        pending = s["question"]
        timings = []
        msg = script["opener"]
        while True:
            seq += 1
            t0 = time.time()
            r = c.post("/turn", json={"session_id": sid, "message": msg, "turn_seq": seq})
            ev = events(r.text)
            dt = time.time() - t0
            timings.append(dt)
            print(f"> {msg}")
            for e in ev:
                if e["type"] == "evidence":
                    print(f"   evidence  {e['evidence_id']} = {e['state_id']}  \"{e['quote']}\"")
                elif e["type"] == "requirement":
                    print(f"   R{e['seq']} [{e['group']}/{e['category']}] {e['statement']}  \"{e['quote']}\"")
                elif e["type"] == "hypotheses" and e["ready"]:
                    print("   board     " + ", ".join(f"{x['id']} {x['probability']:.2f}" for x in e["ranked"][:3]))
                elif e["type"] == "reply":
                    print(f"   reply     {e['text']}")
                elif e["type"] in ("warning", "error"):
                    print(f"   {e['type'].upper()}   {e['message']}")
            done = ev[-1]
            print(f"[turn {seq:2d} {dt:5.1f}s] asked {done.get('asked')} of {done.get('budget')} stored={done.get('stored')} finished={done.get('finished')}\n")
            if done.get("finished") or seq > 30:
                pack = c.get(f"/pack/{sid}.json").json()
                print(f"PACK leader={pack['leader']['id']} p={pack['leader']['probability']:.2f} requirements={pack['n_requirements']} open={len(pack['open_questions'])} questions_put={pack['questions_put']}")
                print(f"     {BASE}/pack/{sid}")
                break
            q = [e for e in ev if e["type"] == "question"]
            pending = q[-1] if q else pending
            eid = pending["evidence_id"]
            if eid in answers and answers[eid]:
                msg = answers.pop(eid)
            else:
                msg = pending["options"][best.get(eid, 0)]["label"]
        print(f"\nturns {len(timings)}  mean {sum(timings)/len(timings):.1f}s  max {max(timings):.1f}s  total {sum(timings):.1f}s")


if __name__ == "__main__":
    main()
