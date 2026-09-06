"""Drives the graph turn by turn the way the API does, without HTTP."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from engine.controller import advance

from wegrow.catalogue import catalogue
from wegrow.chat.graph import conversation


class Drive:
    def __init__(self, session_id: str = "test-session-0001", topic: str = "") -> None:
        self.cat = catalogue()
        self.session_id = session_id
        self.topic = topic
        self.observations: List[Dict] = []
        self.requirements: List[Dict] = []
        self.history: List[Dict] = []
        self.prev_posterior: Dict = {}
        self.misses: Dict = {}
        self.turn_seq = 0
        self.events: List[Dict] = []
        self.finished = False
        self.pack: Optional[Dict] = None
        step = advance(self.cat, [])
        self.pending = step.evidence.id
        self.question_asked = " ".join(step.evidence.prompt.split())
        self.questions: List[str] = [self.pending]

    async def turn(self, message: str) -> Dict:
        assert not self.finished
        self.turn_seq += 1
        state = {"session_id": self.session_id, "turn_seq": self.turn_seq, "topic": self.topic, "message": message,
                 "history": self.history, "observations": self.observations, "requirements": self.requirements,
                 "pending": self.pending, "question_asked": self.question_asked, "prev_posterior": self.prev_posterior,
                 "misses": self.misses, "claims": [], "req_candidates": [], "events": []}
        final = await conversation.ainvoke(state)
        self.observations = final["observations"]
        self.requirements = final["requirements"]
        self.history = final["history"]
        self.pending = final.get("pending")
        self.question_asked = final.get("question_asked", "")
        self.prev_posterior = final.get("prev_posterior", {})
        self.misses = final.get("misses", {})
        self.events.extend(final.get("events") or [])
        if final.get("finished"):
            self.finished = True
            self.pack = final.get("pack")
        elif self.pending:
            self.questions.append(self.pending)
        return final

    def label_for(self, evidence_id: str, chooser: Callable[[str], str]) -> str:
        item = self.cat.item(evidence_id)
        return item.state(chooser(evidence_id)).label

    async def run(self, answer: Callable[["Drive"], str], max_turns: int = 40) -> Dict:
        """Answer every question until the conversation finishes."""
        while not self.finished and self.turn_seq < max_turns:
            await self.turn(answer(self))
        assert self.finished, "conversation did not finish"
        return self.pack
