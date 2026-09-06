"""The printable requirements pack. [FR-09] [NFR-11] [NFR-12]

Server rendered from the pack dict, on the same theme file as the page, so
the deliverable and the conversation cannot drift apart in look. Every
visitor facing string here is free of dashes and bars.
"""
from __future__ import annotations

import html
from typing import Dict, List

GROUP_TITLES = {
    "stakeholder": "Stakeholders", "driver": "Business drivers", "use_case": "Use cases",
    "functional": "Functional requirements", "data": "Data requirements",
    "non_functional": "Non functional requirements", "scope": "Scope boundaries", "open_question": "Open questions stated",
}
GROUP_NAMES = {"process_automation": "Process automation", "cognitive_insight": "Cognitive insight",
               "cognitive_engagement": "Cognitive engagement"}


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""))


def _pct(p: float) -> str:
    return f"{int(round(100 * float(p or 0)))}%"


def render_pack(pack: Dict) -> str:
    lead = pack.get("leader") or {}
    co = pack.get("co_travelling") or {}
    opens: List[Dict] = pack.get("open_questions") or []
    parts: List[str] = []
    parts.append(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Requirements pack {_e(pack.get('session_id', '')[:8])}</title>
<link rel="stylesheet" href="/theme.css">
<style>
.head{{padding:36px 0 22px}}
.head h1{{font-size:34px;line-height:1.1}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:22px 0}}
.stats .tile b{{display:block;font-size:26px;color:var(--ink);font-family:var(--display)}}
section{{margin-top:32px}}
section h2{{font-size:22px;margin-bottom:10px}}
.req{{padding:10px 0;border-bottom:1px solid var(--line)}}
.req .n{{color:var(--muted);font-size:12px;margin-right:8px}}
.cells span{{display:inline-block;width:14px;height:14px;margin-right:2px;vertical-align:middle}}
.c-consistent{{background:var(--good)}}.c-inconsistent{{background:var(--warn)}}.c-neutral{{background:var(--line)}}
ol.open li{{margin:6px 0}}
</style></head><body>
<div class="rule4"><i></i><i></i><i></i><i></i></div>
<div class="topbar noprint"><div class="wrap"><a class="brand" href="/">Requirements <span>conversation</span></a>
<nav><a href="/pack/{_e(pack.get('session_id',''))}.json">JSON</a><a href="#" onclick="window.print();return false">Print</a></nav></div></div>
<div class="wrap">
<div class="head"><div class="eyebrow">Requirements pack</div>
<h1>{_e(lead.get('name') or 'No leading shape')}</h1>
<p class="muted">Reference {_e(pack.get('session_id','')[:8])} · catalogue {_e(pack.get('catalogue',{}).get('id',''))} {_e(pack.get('catalogue',{}).get('version',''))} · stopped because {_e(pack.get('stop_reason',''))}.</p></div>
<div class="stats">
<div class="tile"><h3>Most likely shape</h3><b>{_pct(lead.get('probability', 0))}</b>{_e(lead.get('name',''))}<div class="small muted">{_e(GROUP_NAMES.get(lead.get('group',''), lead.get('group','')))}</div></div>
<div class="tile"><h3>Travels with</h3><b>{_pct(co.get('probability', 0))}</b>{_e(co.get('name',''))}</div>
<div class="tile"><h3>Requirements captured</h3><b>{int(pack.get('n_requirements', 0))}</b>with the words they rest on</div>
<div class="tile"><h3>Open questions</h3><b>{len(opens)}</b>to settle before development</div>
<div class="tile"><h3>Questions put</h3><b>{int(pack.get('questions_put', 0))}</b>of {int(pack.get('budget', 0))}</div>
</div>""")

    parts.append(f"""<section><h2><span class="bar"></span>The shape and what argued against it</h2>
<p>{_e(lead.get('summary',''))}</p><p class="muted small">{_e(lead.get('consequence',''))}</p>
<p><b>First move:</b> {_e(lead.get('first_move',''))}</p>""")
    if pack.get("against_leader"):
        parts.append("<h3>What argued against it</h3><ul>")
        for a in pack["against_leader"]:
            parts.append(f"<li>{_e(a['prompt'])} <span class='chip'>{_e(a['label'])}</span></li>")
        parts.append("</ul>")
    if pack.get("load_bearing"):
        parts.append("<h3>Answers the conclusion rests on</h3><ul>")
        for d in pack["load_bearing"]:
            parts.append(f"<li>{_e(' '.join(str(d.get('prompt','')).split()))}</li>")
        parts.append("</ul>")
    parts.append("</section>")

    parts.append("<section><h2><span class='bar'></span>Requirements</h2>")
    for g in pack.get("requirements") or []:
        parts.append(f"<h3>{_e(GROUP_TITLES.get(g['group'], g['group']))}</h3>")
        for r in g.get("requirements", []):
            slot = f" <span class='chip'>{_e(r['slot'])}</span>" if r.get("slot") else ""
            parts.append(f"<div class='req'><span class='n'>R{int(r.get('seq',0))}</span><span class='chip'>{_e(r.get('category',''))}</span>{slot} {_e(r.get('statement',''))}"
                         f"<div class='quote'>{_e(r.get('quote',''))}</div></div>")
    if not pack.get("requirements"):
        parts.append("<p class='muted'>No requirement was stated in words that could be kept.</p>")
    parts.append("</section>")

    WHY = {"unfilled_need": "needed for this shape, not yet answered", "topic_slot": "a deeper question for this topic, not yet answered",
           "class_unstated": "no requirement of this class was stated", "stated": "stated as open"}
    parts.append("<section><h2><span class='bar'></span>Open questions</h2>")
    if opens:
        parts.append("<ol class='open'>")
        for o in opens:
            text = o.get("prompt") or o.get("statement") or ""
            parts.append(f"<li>{_e(text)} <span class='muted small'>({_e(WHY.get(o.get('kind',''), ''))}; ask {_e(o.get('answered_by',''))})</span></li>")
        parts.append("</ol>")
    else:
        parts.append("<p class='muted'>None. Every slot the leading shape needs was answered.</p>")
    parts.append("</section>")

    # [FR-20] [FR-22] who to ask for what
    asks = pack.get("asks") or []
    if asks:
        parts.append("<section><h2><span class='bar'></span>What is needed, and from whom</h2>")
        for a in asks:
            if a.get("kind") == "topic":
                head = f"{_e(a.get('who',''))}, for {_e(a.get('topic',''))}"
            else:
                head = _e(a.get("who", ""))
            parts.append(f"<div class='req'><b>{head}</b>")
            if a.get("questions"):
                parts.append("<ul>" + "".join(f"<li>{_e(q)}</li>" for q in a["questions"] if q) + "</ul>")
            if a.get("note"):
                parts.append(f"<div class='muted small'>{_e(a['note'])}</div>")
            parts.append("</div>")
        parts.append("</section>")

    parts.append("<section><h2><span class='bar'></span>All shapes</h2><div class='scroll'><table><tr><th>Shape</th><th>Group</th><th>Probability</th></tr>")
    for s in pack.get("shapes") or []:
        parts.append(f"<tr><td>{_e(s['name'])}</td><td>{_e(GROUP_NAMES.get(s.get('group',''), s.get('group','')))}</td><td>{_pct(s['probability'])}</td></tr>")
    parts.append("</table></div></section>")

    shapes = [s["id"] for s in pack.get("shapes") or []]
    parts.append("<section><h2><span class='bar'></span>Evidence matrix</h2><p class='muted small'>Green consistent, brown inconsistent, grey neutral, in the order of the shapes above.</p><div class='scroll'><table><tr><th>Question</th><th>Answer</th><th>Cells</th></tr>")
    for m in pack.get("matrix") or []:
        cells = "".join(f"<span class='c-{m['cells'].get(h, 'neutral')}' title='{_e(h)}'></span>" for h in shapes)
        parts.append(f"<tr><td>{_e(m['prompt'])}</td><td>{_e(m['label'])}</td><td class='cells'>{cells}</td></tr>")
    parts.append("</table></div></section>")

    parts.append("<section><h2><span class='bar'></span>Every answer</h2><div class='scroll'><table><tr><th>Question</th><th>Answer</th><th>Words</th></tr>")
    for a in pack.get("answers") or []:
        parts.append(f"<tr><td>{_e(a['prompt'])}</td><td>{_e(a['label'])}</td><td class='muted'>{_e(a.get('quote',''))}</td></tr>")
    parts.append("</table></div></section>")
    parts.append("<footer>Bartholdi Labs with WeGrow · requirements conversation · the words above are the visitor's own.</footer></div></body></html>")
    return "".join(parts)
