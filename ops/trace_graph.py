"""Traceability as a graph: are the requirements 100 percent grounded. [NFR-14]

Deterministic LangGraph, no model. Reads docs/REQUIREMENTS.md, scans the
implementation, the tests and the page, matches, and reports. The verdict is
the definition of "100 percent grounded in the functional and non functional
requirements" for this repository:

  1. every FR and NFR id has at least one implementation tag `[ID]`;
  2. every FR and NFR id has at least one test tag `[ID]`;
  3. every `data-req` on the page names an existing id;
  4. every interactive element on the page carries a `data-req`;
  5. no tag anywhere names an id that the requirements document lacks.

    .venv/bin/python -m ops.trace_graph            # prints the report, exit 1 below 100 percent
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, TypedDict

from langgraph.graph import END, StateGraph

ROOT = Path(__file__).resolve().parent.parent
REQ_DOC = ROOT / "docs" / "REQUIREMENTS.md"
IMPL_GLOBS = ("wegrow/**/*.py", "ops/*.py", "scripts/*.py", "systemd/*", "catalogues/*.yaml", "static/*.css", "static/*.html")
TEST_GLOBS = ("tests/*.py",)
PAGE = ROOT / "static" / "index.html"

ID = re.compile(r"\b((?:FR|NFR)-\d{2})\b")
TAG = re.compile(r"\[((?:FR|NFR)-\d{2})\]")
HEADING = re.compile(r"^### ((?:FR|NFR)-\d{2}) ", re.M)
DATA_REQ = re.compile(r"data-req=\"([^\"]+)\"")
JS_DATA_REQ = re.compile(r"setAttribute\(\"data-req\",\s*\"([^\"]+)\"\)")
INTERACTIVE = re.compile(r"<(button|input|textarea|select|a)\b([^>]*)>", re.I)


class TraceState(TypedDict, total=False):
    requirements: List[str]
    impl_tags: Dict[str, List[str]]     # id -> files
    test_tags: Dict[str, List[str]]
    ui_ids: Dict[str, int]              # id -> occurrences
    ui_untagged: List[str]              # interactive elements without data-req
    dangling: List[str]
    report: Dict


def _files(globs) -> List[Path]:
    out: List[Path] = []
    for g in globs:
        out.extend(p for p in ROOT.glob(g) if p.is_file())
    return sorted(set(out))


def parse_requirements(state: TraceState) -> Dict:
    ids = HEADING.findall(REQ_DOC.read_text(encoding="utf-8"))
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate requirement id in REQUIREMENTS.md")
    return {"requirements": ids}


def _scan(paths: List[Path], pattern: re.Pattern) -> Dict[str, List[str]]:
    found: Dict[str, Set[str]] = {}
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in pattern.findall(text):
            for i in (m.split() if " " in m else [m]):
                found.setdefault(i, set()).add(str(p.relative_to(ROOT)))
    return {k: sorted(v) for k, v in found.items()}


def scan_impl(state: TraceState) -> Dict:
    tags = _scan(_files(IMPL_GLOBS), TAG)
    page = PAGE.read_text(encoding="utf-8")
    for m in DATA_REQ.findall(page) + JS_DATA_REQ.findall(page):
        for i in m.split():
            tags.setdefault(i, [])
            if "static/index.html" not in tags[i]:
                tags[i] = sorted(tags[i] + ["static/index.html"])
    return {"impl_tags": tags}


def scan_tests(state: TraceState) -> Dict:
    return {"test_tags": _scan(_files(TEST_GLOBS), TAG)}


def scan_ui(state: TraceState) -> Dict:
    page = PAGE.read_text(encoding="utf-8")
    ids: Dict[str, int] = {}
    for m in DATA_REQ.findall(page) + JS_DATA_REQ.findall(page):
        for i in m.split():
            ids[i] = ids.get(i, 0) + 1
    untagged: List[str] = []
    for tag, attrs in INTERACTIVE.findall(page):
        if "data-req=" not in attrs:
            untagged.append(f"<{tag}{attrs[:60]}>")
    return {"ui_ids": ids, "ui_untagged": untagged}


def match(state: TraceState) -> Dict:
    known = set(state["requirements"])
    tagged = set(state["impl_tags"]) | set(state["test_tags"]) | set(state["ui_ids"])
    return {"dangling": sorted(tagged - known)}


def report(state: TraceState) -> Dict:
    reqs = state["requirements"]
    no_impl = [r for r in reqs if not state["impl_tags"].get(r)]
    no_test = [r for r in reqs if not state["test_tags"].get(r)]
    n = len(reqs) or 1
    impl_cov = 100.0 * (len(reqs) - len(no_impl)) / n
    test_cov = 100.0 * (len(reqs) - len(no_test)) / n
    ok = not no_impl and not no_test and not state["ui_untagged"] and not state["dangling"]
    rep = {
        "requirements": len(reqs),
        "implementation_coverage_percent": round(impl_cov, 1),
        "test_coverage_percent": round(test_cov, 1),
        "missing_implementation": no_impl,
        "missing_test": no_test,
        "ui_untagged_interactive_elements": state["ui_untagged"],
        "ui_ids_referenced": len(state["ui_ids"]),
        "dangling_tags": state["dangling"],
        "grounded_100_percent": ok,
        "by_requirement": {r: {"impl": state["impl_tags"].get(r, []), "tests": state["test_tags"].get(r, []),
                               "ui": state["ui_ids"].get(r, 0)} for r in reqs},
    }
    return {"report": rep}


def build():
    g = StateGraph(TraceState)
    for name, fn in (("parse_requirements", parse_requirements), ("scan_impl", scan_impl), ("scan_tests", scan_tests),
                     ("scan_ui", scan_ui), ("match", match), ("report", report)):
        g.add_node(name, fn)
    g.set_entry_point("parse_requirements")
    g.add_edge("parse_requirements", "scan_impl")
    g.add_edge("parse_requirements", "scan_tests")
    g.add_edge("parse_requirements", "scan_ui")
    g.add_edge("scan_impl", "match")
    g.add_edge("scan_tests", "match")
    g.add_edge("scan_ui", "match")
    g.add_edge("match", "report")
    g.add_edge("report", END)
    return g.compile()


trace = build()


def run() -> Dict:
    return trace.invoke({})["report"]


if __name__ == "__main__":
    rep = run()
    print(json.dumps({k: v for k, v in rep.items() if k != "by_requirement"}, indent=1))
    for r, d in rep["by_requirement"].items():
        print(f"{r:7s} impl {len(d['impl']):2d}  tests {len(d['tests']):2d}  ui {d['ui']:2d}")
    sys.exit(0 if rep["grounded_100_percent"] else 1)
