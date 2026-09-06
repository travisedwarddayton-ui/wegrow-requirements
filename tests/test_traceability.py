"""Requirements 100 percent grounded, both directions, checked by the trace graph. [NFR-14]"""
from __future__ import annotations

from ops.trace_graph import run


def test_every_requirement_is_implemented_and_tested_and_the_page_is_tagged():
    rep = run()
    assert rep["missing_implementation"] == [], rep["missing_implementation"]
    assert rep["missing_test"] == [], rep["missing_test"]
    assert rep["ui_untagged_interactive_elements"] == [], rep["ui_untagged_interactive_elements"]
    assert rep["dangling_tags"] == [], rep["dangling_tags"]
    assert rep["implementation_coverage_percent"] == 100.0
    assert rep["test_coverage_percent"] == 100.0
    assert rep["grounded_100_percent"] is True
