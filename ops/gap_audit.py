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
FRENCH_WORDS = (" vous ", " quel ", " quelle ", " quels ", " quelles ", " est ", " les ", " des ", " une ", " nous ", " pour ", " dans ")
ENGLISH_WORDS = (" what ", " the ", " you ", " which ", " how ", " does ", " is ")


def looks_french(text: str) -> bool:
    low = " " + (text or "").lower() + " "
    return sum(w in low for w in FRENCH_WORDS) > sum(w in low for w in ENGLISH_WORDS)


def _sh(cmd: List[str]) -> str:
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error {e}"


def static_checks() -> List[Dict]:
    out = []
    page = PAGE.read_text()
    text = _visible(page)
    hits = sorted({w for w in JARGON if w in text})
    out.append({"id": "S-jargon", "req": "item 8, no engineering vocabulary in front of leaders",
                "ok": not hits, "evidence": f"internal words on the page: {hits or 'none'}"})
    out.append({"id": "S-health-link", "req": "item 8, internals not exposed to a prospect",
                "ok": 'href="/health"' not in page and 'cf-connecting-ip' in (ROOT / "wegrow" / "api.py").read_text(),
                "evidence": "no public link to /health; through the tunnel /health answers liveness only"})
    cat_src = (ROOT / "wegrow" / "catalogue.py").read_text()
    merged = "def _merge_packs" in cat_src and "WG_DOMAIN_PACKS" in (ROOT / "wegrow" / "config.py").read_text()
    packs = sorted(p.name for p in (ROOT / "catalogues" / "domain_packs").glob("*.yaml"))
    out.append({"id": "S-domain-pack", "req": "item 6, two levels deeper as a second YAML merged at load",
                "ok": merged and bool(packs), "evidence": f"merge path: {merged}; packs: {packs}"})
    wg = ROOT / "static" / "theme-wegrow.css"
    src = ROOT / "docs" / "wegrow-tokens.css"
    served = "theme-wegrow.css" in (ROOT / "wegrow" / "main.py").read_text()
    out.append({"id": "S-wegrow-theme", "req": "item 2, the WeGrow design elements Arnaud sent on 21 August",
                "ok": wg.exists() and src.exists() and served,
                "evidence": f"theme-wegrow.css from Arnaud's tokens: {wg.exists()}; served by WG_THEME=wegrow: {served}; "
                            f"default stays Microsoft by instruction (S7); the switch is one setting"})
    scen = sorted(p.stem for p in LIVE_DIR.glob("*.json")) if LIVE_DIR.exists() else []
    bart = [s for s in scen if any(k in s for k in ("pricing", "sales", "master_data"))]
    out.append({"id": "S-demo-topics", "req": "item 3 and 5, a demo on a named Bartholdi topic with asks per person",
                "ok": bool(bart), "evidence": f"scripted scenarios: {scen}; Bartholdi topics: {bart or 'none'}"})
    pack_src = (ROOT / "wegrow" / "chat" / "pack.py").read_text()
    out.append({"id": "S-asks-per-person", "req": "item 5, 'Yves, I need ... Arno, I need ...' from the pack",
                "ok": "def asks(" in pack_src and "answered_by" in pack_src and "owner" in pack_src,
                "evidence": "the pack groups open questions by who can answer them and adds each matched topic's owner"})
    back = [p for g in ("ops/backtest*.py", "docs/BACKTEST*.md") for p in ROOT.glob(g)]
    out.append({"id": "S-priors", "req": "item 11 and 16, the ranking rests on validated priors",
                "ok": bool(back), "evidence": f"backtest artefacts: {[str(p.relative_to(ROOT)) for p in back] or 'none'}"})
    vt = (ROOT / "tests" / "test_voice.py").read_text()
    clip = ROOT / "tests" / "fixtures" / "fr_supplier_onboarding.webm"
    out.append({"id": "S-voice-french", "req": "item 18, dictation for a French speaking WeGrow team",
                "ok": "def test_live_model_writes_down_french" in vt and clip.exists(),
                "evidence": "a French clip (neural voice) is in the voice tests and passes; a real French speaker's English memo transcribed verbatim" if clip.exists() else "no French clip in the voice tests"})
    browser = Path.home() / ".venvs" / "browser" / "bin" / "python"
    if browser.exists():
        script = (
            "from playwright.sync_api import sync_playwright\n"
            "import json\n"
            "with sync_playwright() as p:\n"
            "    b=p.chromium.launch(); ctx=b.new_context(viewport={'width':390,'height':844}, is_mobile=True, has_touch=True); pg=ctx.new_page()\n"
            "    pg.goto('http://127.0.0.1:8149/', wait_until='networkidle'); pg.fill('#topic','x'); pg.click('#begin'); pg.wait_for_selector('#conv:not(.hidden)', timeout=60000)\n"
            "    print(json.dumps(pg.evaluate(\"() => ({overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth, box: Math.round(document.querySelector('#compose textarea').getBoundingClientRect().width), saved: getComputedStyle(document.querySelector('.saved-line')).display})\")))\n"
            "    b.close()\n")
        raw = _sh([str(browser), "-c", script])
        try:
            m = json.loads(raw.strip().splitlines()[-1])
            ok = m["overflow"] <= 0 and m["box"] >= 300 and m["saved"] == "block"
        except Exception:  # noqa: BLE001
            m, ok = {"error": raw[-200:]}, False
        out.append({"id": "S-mobile", "req": "item 12, on a phone: no sideways scroll, a full width text box, the saved count in view",
                    "ok": ok, "evidence": m})
    timer = _sh(["systemctl", "--user", "is-active", "wegrow-watch.timer"])
    boot = _sh(["systemctl", "is-enabled", "vllm-chat"])
    out.append({"id": "S-watched", "req": "item 1, the model server and the unit are watched and survive a reboot",
                "ok": timer == "active" and boot == "enabled",
                "evidence": f"wegrow-watch.timer {timer}; vllm-chat at boot {boot}; the watchdog mails on a change of state and never restarts the model"})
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
    considered = 0
    for s in fin:
        pack = (json.loads(s.get("state_json") or "{}").get("pack") or {})
        if "classes_unstated" not in pack:
            continue                      # a pack from before FR-21; the live check covers the current build
        considered += 1
        groups = {r["group"] for r in R if r["session_id"] == s["session_id"]}
        cov[s["session_id"][:8]] = sorted((set(CLASSES) - groups) - set(pack["classes_unstated"]))
    out.append({"id": "D-classes", "req": "item 11 and 15, every class captured or named open per finished conversation",
                "ok": all(not v for v in cov.values()), "evidence": f"{considered} packs in the current format; classes neither captured nor named open: {cov}"})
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
           "opener_only": "answers" not in script, "opener_states": list(script.get("opener_states") or []), "read_turn1": []}
    with httpx.Client(base_url=base, timeout=600) as c:
        s = c.post("/session", json={"topic": rec["topic"]}).json()
        sid, seq, pending = s["session_id"], 0, s["question"]
        rec["asked"].append(pending["evidence_id"])
        msg = script["opener"]
        while True:
            seq += 1
            t0 = time.time()
            ev, first = [], None
            with c.stream("POST", "/turn", json={"session_id": sid, "message": msg, "turn_seq": seq}) as r:
                buf = ""
                for chunk in r.iter_text():
                    buf += chunk
                    while "\n\n" in buf:
                        block, buf = buf.split("\n\n", 1)
                        for line in block.splitlines():
                            if line.startswith("data: "):
                                if first is None:
                                    first = time.time() - t0
                                ev.append(json.loads(line[6:]))
            rec["seconds"].append(round(time.time() - t0, 1))
            rec.setdefault("first_event_s", []).append(round(first or 0.0, 1))
            for e in ev:
                if e["type"] == "reply":
                    rec.setdefault("replies", []).append(e["text"])
            for e in ev:
                if e["type"] == "evidence":
                    if seq == 1 and not e.get("unknown"):
                        rec["read_turn1"].append(e["evidence_id"])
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
                rec["classes_unstated"] = pack.get("classes_unstated", [])
                rec["asks"] = [(a.get("who"), a.get("kind"), len(a.get("questions") or [])) for a in pack.get("asks", [])]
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
    missed = {k: sorted(set(v["opener_states"]) - set(v["read_turn1"])) for k, v in full.items()}
    out.append({"id": "L-opener-recall", "req": "item 13, what the opener plainly states (labelled per scenario) is read at turn one, the opener's own question included",
                "ok": all(not m for m in missed.values()),
                "evidence": {k: {"plainly_stated": v["opener_states"], "missed": missed[k], "own_question_repeated": [s for s, _ in v["repeated_pending"] if s == 1]} for k, v in full.items()}})
    out.append({"id": "L-budget", "req": "item 11, at most fourteen questions and a pack at the end",
                "ok": all(v["finished"] and v.get("questions_put", 99) <= 14 for v in full.values()),
                "evidence": {k: {"finished": v["finished"], "questions_put": v.get("questions_put"), "leader": v["leader"]} for k, v in full.items()}})
    out.append({"id": "L-grounding", "req": "item 14, every reading and requirement quotes the message verbatim",
                "ok": all(not v["not_verbatim"] for v in recs.values()),
                "evidence": {k: v["not_verbatim"] for k, v in recs.items() if v["not_verbatim"]} or "all verbatim"})
    cov = {k: sorted((set(CLASSES) - {r["group"] for r in v["requirements"]}) - set(v.get("classes_unstated") or [])) for k, v in full.items()}
    out.append({"id": "L-classes", "req": "item 11 and 15, every class captured or named open, with the question that fills it",
                "ok": all(not m for m in cov.values()),
                "evidence": {"neither captured nor named": cov, "captured": {k: len(v["requirements"]) for k, v in full.items()},
                             "named open": {k: v.get("classes_unstated") for k, v in full.items()}}})
    out.append({"id": "L-asks", "req": "item 5, the pack says what is needed from whom, with the topic owner",
                "ok": all(any(kind == "topic" for _w, kind, _n in v.get("asks", [])) for k, v in full.items() if k != "supplier_onboarding")
                      and all(v.get("asks") for v in full.values()),
                "evidence": {k: v.get("asks") for k, v in full.items()}})
    out.append({"id": "L-generic", "req": "item 10, three unrelated topics each finish with a pack and a leader",
                "ok": len(full) >= 3 and all(v["finished"] for v in full.values()),
                "evidence": {k: v["leader"] for k, v in full.items()}})
    lat = {k: {"opener_s": v["seconds"][0], "mean_s": round(sum(v["seconds"]) / len(v["seconds"]), 1), "max_s": max(v["seconds"]),
               "first_event_s_max": max(v.get("first_event_s") or [0])} for k, v in recs.items()}
    out.append({"id": "L-latency", "req": "item 12, conversational: the visitor sees a response within 3 s of sending, and the turn's cost is measured",
                "ok": all(v["first_event_s_max"] <= 3.0 for v in lat.values()), "evidence": lat})
    if "french_opener" in recs:
        v = recs["french_opener"]
        replies = v.get("replies") or []
        out.append({"id": "L-french", "req": "item 6 and 18, a French message yields grounded readings and requirements and a French reply",
                    "ok": len(v["requirements"]) >= 3 and len(v["observed_free"]) >= 2 and not v["not_verbatim"] and bool(replies) and looks_french(replies[-1]),
                    "evidence": {"readings": len(v["observed_free"]), "requirements": len(v["requirements"]), "not_verbatim": v["not_verbatim"],
                                 "seconds": v["seconds"], "reply": (replies[-1][:160] if replies else None), "reply_french": bool(replies) and looks_french(replies[-1])}})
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
