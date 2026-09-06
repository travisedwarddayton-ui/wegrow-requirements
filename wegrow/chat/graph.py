"""The conversation graph. Wiring only; behaviour lives in nodes.py. [NFR-04]

ingest -> scope -> [Send] classify x N + extract -> verify -> ground_gate
   -> (refine_extract | refine_requirements -> verify)* -> commit -> ach_update -> decide
   -> word_question <-> wording_gate -> compose_reply <-> reply_gate -> persist
   -> conclude -> narrate <-> narration_gate -> persist
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from . import nodes
from .state import TurnState

NODES = ("ingest", "scope", "classify", "extract", "verify", "ground_gate", "refine_extract", "refine_requirements",
         "commit", "ach_update", "decide", "word_question", "wording_gate", "compose_reply", "reply_gate",
         "conclude", "narrate", "narration_gate", "persist")

LOOPS = (("ground_gate", "refine_extract"), ("ground_gate", "refine_requirements"),
         ("wording_gate", "word_question"), ("reply_gate", "compose_reply"), ("narration_gate", "narrate"))


def build():
    g = StateGraph(TurnState)
    for name in NODES:
        g.add_node(name, getattr(nodes, name))

    g.set_entry_point("ingest")
    g.add_edge("ingest", "scope")
    g.add_conditional_edges("scope", nodes.fan_out, ["classify", "extract", "verify"])
    g.add_edge("classify", "verify")
    g.add_edge("extract", "verify")
    g.add_edge("verify", "ground_gate")
    g.add_conditional_edges("ground_gate", nodes.after_ground,
                            {"refine_extract": "refine_extract", "refine_requirements": "refine_requirements", "commit": "commit"})
    g.add_edge("refine_extract", "verify")
    g.add_edge("refine_requirements", "verify")
    g.add_edge("commit", "ach_update")
    g.add_edge("ach_update", "decide")
    g.add_conditional_edges("decide", nodes.after_decide, {"conclude": "conclude", "word_question": "word_question"})
    g.add_edge("word_question", "wording_gate")
    g.add_conditional_edges("wording_gate", nodes.after_wording, {"compose_reply": "compose_reply", "word_question": "word_question"})
    g.add_edge("compose_reply", "reply_gate")
    g.add_conditional_edges("reply_gate", nodes.after_reply, {"persist": "persist", "compose_reply": "compose_reply"})
    g.add_edge("conclude", "narrate")
    g.add_edge("narrate", "narration_gate")
    g.add_conditional_edges("narration_gate", nodes.after_narration, {"persist": "persist", "narrate": "narrate"})
    g.add_edge("persist", END)
    return g.compile()


conversation = build()
