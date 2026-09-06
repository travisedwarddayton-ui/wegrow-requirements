"""The Monday brief: what is needed from whom, produced from the latest
finished conversation per matched topic. [FR-20] [FR-22]

    .venv/bin/python scripts/monday_brief.py [--out docs/MONDAY_BRIEF.md]

Arno, 4 September 2026: "you come with your demo, but you also come by saying
like, Yves, I need all those elements to fit the sales model. Arno, I need all
those elements about the pricing model". The pack of every conversation
carries that list (asks by role, and per matched topic its owner); this script
gathers the latest one per topic from the Bartholdi tenant and writes it down.
Nothing here is invented: every line comes from a stored pack.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lancedb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wegrow.catalogue import extension  # noqa: E402
from wegrow.config import settings  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "docs" / "MONDAY_BRIEF.md"
    db = lancedb.connect(settings.lakehouse_uri)
    rows = db.open_table(settings.table_prefix + "sessions").to_arrow().to_pylist()
    ext = extension()
    latest = {}
    for r in sorted(rows, key=lambda r: r["updated_at"]):
        if not r["finished"]:
            continue
        st = json.loads(r.get("state_json") or "{}")
        pack = st.get("pack") or {}
        if "asks" not in pack:
            continue
        for t in st.get("domain_topics") or []:
            latest[t] = (r, pack)
    lines = ["# What is needed, and from whom", "",
             f"Produced {time.strftime('%Y-%m-%d %H:%M')} from the latest finished conversation per topic in the "
             f"`Bartholdi` tenant. Every line is from a stored pack; the quotes are the visitor's words.", ""]
    for tid, topic in (ext.topics or {}).items():
        lines.append(f"## {topic.owner}: {topic.name}")
        if tid not in latest:
            lines.append(f"No finished conversation matched this topic yet. The pack for it holds {len(topic.slots)} deeper questions.")
            lines.append("")
            continue
        r, pack = latest[tid]
        lines.append(f"Conversation `{r['session_id']}` on \"{r['topic']}\": {pack.get('questions_put')} questions put, "
                     f"{pack.get('n_requirements')} requirements captured, leader {pack['leader']['name']} "
                     f"({int(round(100 * pack['leader']['probability']))} percent).")
        lines.append("")
        lines.append(f"**What the conversation could not fill, to be answered from {topic.owner}'s expertise on {topic.name[0].lower() + topic.name[1:]}:**")
        for a in pack.get("asks", []):
            if a.get("kind") == "topic" and a.get("topic_id") == tid:
                for q in a.get("questions", []):
                    lines.append(f"- {q}")
                if a.get("note"):
                    lines.append(f"- {a['note']}")
        lines.append("")
        lines.append("**Open questions by who can answer them:**")
        for a in pack.get("asks", []):
            if a.get("kind") == "role" and a.get("questions"):
                lines.append(f"- {a['who']}: " + "; ".join(a["questions"]))
        lines.append("")
        lines.append(f"Pack: {settings.public_origin}/pack/{r['session_id']}")
        lines.append("")
    out_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_path} for {len(latest)} matched topics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
