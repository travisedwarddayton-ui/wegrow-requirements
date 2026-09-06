"""The turn is a genuine graph: fan out, gates, budgeted loops. [NFR-04]"""
from __future__ import annotations

from wegrow.chat.graph import LOOPS, NODES, conversation


def test_node_set_and_loop_edges():
    g = conversation.get_graph()
    names = {n for n in g.nodes}
    for n in NODES:
        assert n in names, n
    edges = {(e.source, e.target) for e in g.edges}
    for gate, back in LOOPS:
        assert (gate, back) in edges, (gate, back)
        assert (back, "verify") in edges or (back, gate.replace("_gate", "")) in edges or (back, "wording_gate") in edges or (back, "reply_gate") in edges or (back, "narration_gate") in edges
    # fan out from scope reaches both classify and extract, and both join at verify
    assert ("scope", "classify") in edges and ("scope", "extract") in edges
    assert ("classify", "verify") in edges and ("extract", "verify") in edges
    # two exits from decide
    assert ("decide", "conclude") in edges and ("decide", "word_question") in edges


def test_budgets_are_finite():
    from wegrow.chat import nodes
    assert nodes.MAX_ATTEMPTS == 2
