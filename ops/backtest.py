"""Backtest of the shape priors against real engagements. [FR-06] [NFR-14]

    .venv/bin/python -m ops.backtest            # prints per case ranking and the summary; exit 1 if top-2 accuracy < 100 percent

The cases (tests/backtest/cases.yaml) are real engagements on this box with a
recorded requirements artefact; each answer cites it. The engine's update and
ranking are run on those answers alone, and the shape that was actually built
is compared with the ranking. Top-1 and top-2 accuracy, the rank of the true
shape, and the Brier score are reported; the catalogue's CALIBRATION STATUS
line points here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import yaml

from engine.inference import ranked, update
from engine.types import Observation

from wegrow.catalogue import catalogue

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "tests" / "backtest" / "cases.yaml"


def run(cases_path: Path = CASES) -> Dict:
    cat = catalogue()
    cases = yaml.safe_load(cases_path.read_text(encoding="utf-8"))["cases"]
    rows: List[Dict] = []
    for c in cases:
        obs = []
        for eid, sid in (c.get("observations") or {}).items():
            item = cat.item(eid)
            item.state(sid)                       # raises on a state the catalogue lacks
            obs.append(Observation(evidence_id=eid, state_id=sid))
        post = update(cat, obs)
        order = ranked(post)
        ids = [h for h, _ in order]
        truth = c["true_shape"]
        rank = ids.index(truth) + 1
        p_true = dict(order)[truth]
        brier = sum((p - (1.0 if h == truth else 0.0)) ** 2 for h, p in order)
        rows.append({"id": c["id"], "true_shape": truth, "rank": rank, "p_true": round(p_true, 3),
                     "top": ids[:3], "p_top": round(order[0][1], 3), "brier": round(brier, 3), "n_answers": len(obs),
                     "source": c.get("source", "")})
    n = len(rows) or 1
    summary = {"cases": len(rows), "top1": sum(r["rank"] == 1 for r in rows), "top2": sum(r["rank"] <= 2 for r in rows),
               "mean_rank": round(sum(r["rank"] for r in rows) / n, 2), "mean_brier": round(sum(r["brier"] for r in rows) / n, 3),
               "catalogue": f"{cat.id}@{cat.version}"}
    return {"rows": rows, "summary": summary}


def main() -> int:
    out = run()
    for r in out["rows"]:
        flag = "ok " if r["rank"] == 1 else ("co " if r["rank"] == 2 else "MISS")
        print(f"{flag} {r['id']:26s} true={r['true_shape']:20s} rank={r['rank']} p={r['p_true']:.2f}  top={r['top']}  answers={r['n_answers']}")
    print(json.dumps(out["summary"]))
    return 0 if out["summary"]["top2"] == out["summary"]["cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
