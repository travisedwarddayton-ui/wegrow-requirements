"""The priors are measured against real engagements, and a change that drops one out of the top two fails. [FR-06] [FR-07]"""
from __future__ import annotations

import yaml

from ops.backtest import CASES, run
from wegrow.catalogue import catalogue


def test_every_case_cites_a_source_and_uses_catalogue_states():
    cat = catalogue()
    cases = yaml.safe_load(CASES.read_text())["cases"]
    assert len(cases) >= 6
    for c in cases:
        assert c["source"] and c["true_shape"] in [h.id for h in cat.hypotheses], c["id"]
        assert len(c["observations"]) >= 8, c["id"]
        for eid, sid in c["observations"].items():
            assert cat.item(eid).state(sid).unknown is False, (c["id"], eid, sid)


def test_real_engagements_land_in_the_top_two():
    """Measured 2026-09-06: top-1 4 of 6, top-2 6 of 6. The guard is the top two; the number is recorded, not promised."""
    out = run()
    s = out["summary"]
    assert s["top2"] == s["cases"], [r for r in out["rows"] if r["rank"] > 2]
    assert s["top1"] >= 4
    assert all(r["brier"] <= 1.0 for r in out["rows"])
