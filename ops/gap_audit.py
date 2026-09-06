"""Gap audit: the conversation's requirements against the running system. [NFR-14] [FR-02] [FR-04] [FR-05] [FR-08]

A deterministic process, not a reading. Each requirement grounded in the
recorded conversation (docs/REQUIREMENTS.md, sources S1 to S19) gets an
observable check; the checks run against the repository, the stored sessions
in the Bartholdi tenant, and (with --live) real conversations against the
service and the real model. The output is a list of gaps with evidence.

    .venv/bin/python -m ops.gap_audit                 # static + stored data
    .venv/bin/python -m ops.gap_audit --live          # plus scripted live conversations (minutes)
    .venv/bin/python -m ops.gap_audit --json out.json

Live checks are exact where the stored data is not: a question event carries
the item it puts, so "never ask again" (FR-02) is checked per item, per turn.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "static" / "index.html"
LIVE_DIR = ROOT / "tests" / "live"
CLASSES = ("stakeholder", "driver", "use_case", "functional", "data", "non_functional")
JARGON = ("langgraph", "qwen", "vllm", "llm", "posterior", "likelihood", "bayes", "gpu", "token", "prompt", "hallucinat")


def _visible(html: str) -> str:
    html = re.sub(r"<script.*?</script>", "", html, flags=re.S)
    html = re.sub(r"<style.*?</style>", "", html, flags=re.S)
    return re.sub(r"<[^>]+>", " ", html).lower()


def _verbatim(quote: str, message: str) -> bool:
    """FR-08's rule: every segment of the quote (split on an ellipsis) appears verbatim in the message."""
    norm = lambda t: " ".join(t.split()).lower()
    m = norm(message)
    return all(norm(seg) in m for seg in re.split(r"\s*(?:\.\.\.|…)\s*", quote) if seg.strip())


# ---------------------------------------------------------------- static
def static_checks() -> List[Dict]:
    out = []
    page = PAGE.read_text()
    text = _visible(page)
    hits = sorted({w for w in JARGON if w in text})
    out.append({"id": "S-jargon", "req": "item 8, no engineering vocabulary in front of leaders",
                "ok": not hits, "evidence": f"internal words on the page: {hits or 'none'}"})
    out.append({"id": "S-health-link", "req": "item 8, internals not exposed to a prospect",
                "ok": 'href="/health"' not in page,
                "evidence": "the top nav links /health, which names the model, the lakehouse tables and the speech model"
                if 'href="/health"' in page else "no public link to /health"})
    cat_src = (ROOT / "wegrow" / "catalogue.py").read_text()
    merged = bool(re.search(r"domain[_ ]pack|WG_DOMAIN|merge\(", cat_src))
    out.append({"id": "S-domain-pack", "req": "item 6, two levels deeper as a second YAML merged at load",
                "ok": merged, "evidence": "catalogue.py has a merge path" if merged else "catalogue.py loads one file; no merge path"})
    theme = (ROOT / "static" / "theme.css").read_text().lower()
    wg = {"#00b0f0", "#00acf0", "#068dbe", "#a1e6ff", "#0a113a", "#18181b", "#3f3f46", "#71717a"}
    used = sorted(c for c in wg if c in theme)
    out.append({"id": "S-wegrow-theme", "req": "item 2, the WeGrow design elements Arnaud sent on 21 August",
                "ok": bool(used), "evidence": f"WeGrow tokens present in theme.css: {used or 'none'}; theme is the Microsoft set; "
                "WeGrow file says radius 4 to 100px, font Noto Sans, primary #00b0f0 (fails 3:1, use #068dbe for marks)"})
    scen = sorted(p.stem for p in LIVE_DIR.glob("*.json")) if LIVE_DIR.exists() else []
    bart = [s for s in scen if any(k in s for k in ("pricing", "sales", "master_data"))]
    out.append({"id": "S-demo-topics", "req": "item 3 and 5, a demo on a named Bartholdi topic with asks per person",
                "ok": bool(bart), "evidence": f"scripted scenarios: {scen}; Bartholdi topics: {bart or 'none'}"})
    pack_src = (ROOT / "wegrow" / "chat" / "pack.py").read_text()
    owner = bool(re.search(r"owner|ask_of|needs_from", pack_src))
    out.append({"id": "S-asks-per-person", "req": "item 5, 'Yves, I need ... Arno, I need ...' from the pack",
                "ok": owner, "evidence": "pack names who each open question is for" if owner else
                "open questions are per shape (unfilled slots); no mapping to a Bartholdi owner or topic"})
    back = [p for g in ("**/*backtest*", "**/*calibrat*") for p in ROOT.glob(g) if ".venv" not in p.parts and ".git" not in p.parts]
    out.append({"id": "S-priors", "req": "item 11 and 16, the ranking rests on validated priors",
                "ok": bool(back), "evidence": f"backtest or calibration artefacts: {[str(p.relative_to(ROOT)) for p in back] or 'none'}"})
    voice_fr = "fr" in (ROOT / "tests" / "test_voice.py").read_text().lower().split("language")[-1][:400]
    out.append({"id": "S-voice-french", "req": "item 18, dictation for a French speaking WeGrow team",
                "ok": False, "evidence": "no French clip in the voice tests; synthetic French voice was too poor to judge"})
    return out


# ---------------------------------------------------------------- stored data
def data_checks() -> List[Dict]:
    import lancedb
    from wegrow.config import settings
    out = []
    db = lancedb.connect(settings.lakehouse_uri)
    S = db.open_table(settings.table_prefix + "sessions").to_arrow().to_pylist()
    R = db.open_table(settings.table_prefix + "requirements").to_arrow().to_pylist()
    T = db.open_table(settings.table_prefix + "turns").to_arrow().to_pylist()
    O = db.open_table(settings.table_prefix + "observations").to_arrow().to_pylist()
    visitor = {(t["session_id"], t["seq"]): t["text"] for t in T if t["role"] == "visitor"}
    bad = [(r["session_id"][:8], r["turn"], r["quote"][:60]) for r in R
           if (r["session_id"], r["turn"]) in visitor and not _verbatim(r["quote"], visitor[(r["session_id"], r["turn"])])]
    missing = sum(1 for r in R if (r["session_id"], r["turn"]) not in visitor)
    out.append({"id": "D-grounding", "req": "item 14, every stored requirement quote is verbatim in the visitor's message",
                "ok": not bad, "evidence": f"{len(R)} stored requirements, {len(bad)} not verbatim, {missing} without a stored visitor turn; {bad[:5]}"})
    bad_o = [(o["session_id"][:8], o["evidence_id"], o["quote"][:50]) for o in O
             if (o["session_id"], o["turn"]) in visitor and o["quote"] and not _verbatim(o["quote"], visitor[(o["session_id"], o["turn"])])]
    out.append({"id": "D-obs-grounding", "req": "item 14, every stored reading quotes the message",
                "ok": not bad_o, "evidence": f"{len(O)} readings, {len(bad_o)} not verbatim; {bad_o[:5]}"})
    fin = [s for s in S if s["finished"]]
    over = [(s["session_id"][:8], s["questions_put"]) for s in fin if s["questions_put"] > 14]
    out.append({"id": "D-budget", "req": "item 11, at most fourteen questions", "ok": not over,
                "evidence": f"{len(fin)} finished sessions, questions put {[s['questions_put'] for s in fin]}, over budget: {over or 'none'}"})
    cov = {}
    for s in fin:
        groups = {r["group"] for r in R if r["session_id"] == s["session_id"]}
        cov[s["session_id"][:8]] = sorted(set(CLASSES) - groups)
    full = [k for k, v in cov.items() if not v]
    out.append({"id": "D-classes", "req": "item 11 and 15, requirements from data to business (all six classes) per finished conversation",
                "ok": len(full) == len(cov) and bool(cov), "evidence": f"missing classes per session: {cov}"})
    topics = sorted({s["topic"] for s in S})
    out.append({"id": "D-topics", "req": "item 10, generic across topics: distinct topics run for real",
                "ok": len(topics) >= 3, "evidence": f"topics in the store: {topics}"})
    return out


# ---------------------------------------------------------------- live
def _events(text: str):
    out = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def run_script(base: str, script: Dict, max_turns: int = 30) -> Dict:
    """One scripted conversation; returns the exact record the checks need."""
    import httpx
    answers = dict(script.get("answers", {}))
    best = script.get("best_option", {})
    rec = {"topic": script.get("topic", ""), "asked": [], "observed_free": [], "reasked": [], "repeated_pending": [],
           "not_verbatim": [], "requirements": [], "seconds": [], "finished": False, "leader": None,
           "opener_only": "answers" not in script}
    with httpx.Client(base_url=base, timeout=600) as c:
        s = c.post("/session", json={"topic": rec["topic"]}).json()
        sid, seq, pending = s["session_id"], 0, s["question"]
        rec["asked"].append(pending["evidence_id"])
        msg = script["opener"]
        while True:
            seq += 1
            t0 = time.time()
            r = c.post("/turn", json={"session_id": sid, "message": msg, "turn_seq": seq})
            ev = _events(r.text)
            rec["seconds"].append(round(time.time() - t0, 1))
            for e in ev:
                if e["type"] == "evidence":
                    if e["evidence_id"] != pending["evidence_id"]:
                        rec["observed_free"].append((seq, e["evidence_id"]))
                    if e.get("quote") and not _verbatim(e["quote"], msg):
                        rec["not_verbatim"].append(("reading", seq, e["evidence_id"], e["quote"][:50]))
                elif e["type"] == "requirement":
                    rec["requirements"].append({"seq": e["seq"], "group": e["group"], "category": e["category"]})
                    if not _verbatim(e["quote"], msg):
                        rec["not_verbatim"].append(("requirement", seq, e["req_id"], e["quote"][:50]))
                elif e["type"] == "question":
                    seen = {i for _, i in rec["observed_free"]}
                    if e["evidence_id"] in seen:
                        rec["reasked"].append((seq, e["evidence_id"]))          # FR-02 violation
                    elif e["evidence_id"] == pending["evidence_id"]:
                        rec["repeated_pending"].append((seq, e["evidence_id"]))  # by design: put again once when the message skipped it
                    rec["asked"].append(e["evidence_id"])
                    pending = e
            done = ev[-1] if ev else {}
            if done.get("finished"):
                rec["finished"] = True
                pack = c.get(f"/pack/{sid}.json").json()
                rec["leader"] = pack["leader"]["id"]
                rec["questions_put"] = pack["questions_put"]
                rec["open_questions"] = len(pack["open_questions"])
                rec["pack"] = f"{base}/pack/{sid}"
                break
            if rec["opener_only"] or seq >= max_turns:
                break
            eid = pending["evidence_id"]
            msg = answers.pop(eid) if answers.get(eid) else pending["options"][best.get(eid, 0)]["label"]
    return rec


def live_checks(base: str) -> List[Dict]:
    out = []
    recs = {}
    for p in sorted(LIVE_DIR.glob("*.json")):
        recs[p.stem] = run_script(base, json.load(open(p)))
    full = {k: v for k, v in recs.items() if not v["opener_only"]}
    out.append({"id": "L-never-ask-again", "req": "item 13, an item observed in free text is never put as a question",
                "ok": all(not v["reasked"] for v in full.values()),
                "evidence": {k: {"observed_free": len(v["observed_free"]), "reasked": v["reasked"]} for k, v in full.items()}})
    out.append({"id": "L-opener-recall", "req": "item 13, the opener's own question is read from a rich opener rather than put again",
                "ok": all(not any(seq == 1 for seq, _ in v["repeated_pending"]) for v in full.values()),
                "evidence": {k: v["repeated_pending"] for k, v in full.items()}})
    out.append({"id": "L-budget", "req": "item 11, at most fourteen questions and a pack at the end",
                "ok": all(v["finished"] and v.get("questions_put", 99) <= 14 for v in full.values()),
                "evidence": {k: {"finished": v["finished"], "questions_put": v.get("questions_put"), "leader": v["leader"]} for k, v in full.items()}})
    out.append({"id": "L-grounding", "req": "item 14, every reading and requirement quotes the message verbatim",
                "ok": all(not v["not_verbatim"] for v in recs.values()),
                "evidence": {k: v["not_verbatim"] for k, v in recs.items() if v["not_verbatim"]} or "all verbatim"})
    cov = {k: sorted(set(CLASSES) - {r["group"] for r in v["requirements"]}) for k, v in full.items()}
    out.append({"id": "L-classes", "req": "item 11 and 15, all six classes captured per conversation",
                "ok": all(not m for m in cov.values()), "evidence": {"missing": cov, "captured": {k: len(v["requirements"]) for k, v in full.items()}}})
    out.append({"id": "L-generic", "req": "item 10, three unrelated topics each finish with a pack and a leader",
                "ok": len(full) >= 3 and all(v["finished"] for v in full.values()),
                "evidence": {k: v["leader"] for k, v in full.items()}})
    lat = {k: {"opener_s": v["seconds"][0], "mean_s": round(sum(v["seconds"]) / len(v["seconds"]), 1), "max_s": max(v["seconds"])} for k, v in recs.items()}
    out.append({"id": "L-latency", "req": "item 12, conversational: the wait after a message",
                "ok": all(v["opener_s"] <= 10 for v in lat.values()), "evidence": lat})
    if "french_opener" in recs:
        v = recs["french_opener"]
        out.append({"id": "L-french", "req": "item 6 and 18, a French message yields grounded readings and requirements",
                    "ok": len(v["requirements"]) >= 3 and len(v["observed_free"]) >= 2 and not v["not_verbatim"],
                    "evidence": {"readings": len(v["observed_free"]), "requirements": len(v["requirements"]), "not_verbatim": v["not_verbatim"], "seconds": v["seconds"]}})
    return out


def main() -> int:
    base = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--base=")), "http://127.0.0.1:8149")
    results = static_checks() + data_checks()
    if "--live" in sys.argv:
        results += live_checks(base)
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(results, indent=1, default=str))
    for r in results:
        print(f"{'ok ' if r['ok'] else 'GAP'} {r['id']:18s} {r['req']}\n     {json.dumps(r['evidence'], default=str)[:600]}")
    gaps = [r for r in results if not r["ok"]]
    print(f"\n{len(results)} checks, {len(gaps)} gaps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
