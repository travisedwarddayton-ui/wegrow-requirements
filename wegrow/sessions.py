"""In process session cache in front of the lakehouse. [NFR-02] [FR-10]

The observation log and the requirements are the state; both are persisted on
every turn, so this is a cache. A miss falls through to the persisted session
row and rebuilds the entry, which is how a service restart costs nobody their
conversation. Each session is isolated by an unguessable id. [NFR-06]
"""
from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import store
from .config import settings


@dataclass
class Session:
    id: str
    created: float
    updated: float
    topic: str = ""
    ip_hash: str = ""
    observations: List[Dict] = field(default_factory=list)
    requirements: List[Dict] = field(default_factory=list)
    history: List[Dict] = field(default_factory=list)
    pending: Optional[str] = None
    question_asked: str = ""
    turn_seq: int = 0
    prev_posterior: Dict = field(default_factory=dict)
    misses: Dict = field(default_factory=dict)
    finished: bool = False
    stop_reason: str = ""
    pack: Optional[Dict] = None
    last_events: List[Dict] = field(default_factory=list)
    language: str = ""                       # [FR-24]
    domain_topics: List[str] = field(default_factory=list)   # [FR-22]

    def snapshot(self) -> Dict:
        return {"session_id": self.id, "created_at": self.created, "topic": self.topic, "ip_hash": self.ip_hash,
                "language": self.language, "domain_topics": self.domain_topics,
                "observations": self.observations, "requirements": self.requirements, "history": self.history,
                "pending": self.pending, "question_asked": self.question_asked, "turn_seq": self.turn_seq,
                "prev_posterior": self.prev_posterior, "misses": self.misses, "finished": self.finished,
                "step": {"stop_reason": self.stop_reason}, "pack": self.pack, "last_events": self.last_events,
                "posterior": self.prev_posterior}

    @classmethod
    def from_snapshot(cls, sid: str, s: Dict) -> "Session":
        now = time.time()
        return cls(id=sid, created=float(s.get("created_at") or now), updated=now, topic=s.get("topic") or "",
                   ip_hash=s.get("ip_hash") or "", observations=list(s.get("observations") or []),
                   requirements=list(s.get("requirements") or []), history=list(s.get("history") or []),
                   pending=s.get("pending") or None, question_asked=s.get("question_asked") or "",
                   turn_seq=int(s.get("turn_seq") or 0), prev_posterior=dict(s.get("prev_posterior") or {}),
                   misses=dict(s.get("misses") or {}),
                   finished=bool(s.get("finished")), stop_reason=s.get("stop_reason") or "",
                   pack=s.get("pack"), last_events=list(s.get("last_events") or []),
                   language=s.get("language") or "", domain_topics=list(s.get("domain_topics") or []))


class SessionStore:
    def __init__(self) -> None:
        self._s: Dict[str, Session] = {}

    def create(self, *, topic: str = "", ip_hash: str = "") -> Session:
        self._evict()
        now = time.time()
        s = Session(id=secrets.token_urlsafe(24), created=now, updated=now, topic=topic, ip_hash=ip_hash)
        self._s[s.id] = s
        return s

    def get(self, sid: str) -> Optional[Session]:
        s = self._s.get(sid)
        if s and time.time() - s.updated > settings.session_ttl_s:
            self._s.pop(sid, None)
            s = None
        if s is None:
            snap = store.load_session(sid)
            if snap is None:
                return None
            s = Session.from_snapshot(sid, snap)
            self._s[sid] = s
        return s

    def touch(self, s: Session) -> None:
        s.updated = time.time()

    def forget(self, sid: str) -> None:
        self._s.pop(sid, None)

    def _evict(self) -> None:
        cutoff = time.time() - settings.session_ttl_s
        for sid in [k for k, v in self._s.items() if v.updated < cutoff]:
            self._s.pop(sid, None)

    def __len__(self) -> int:
        return len(self._s)


store_sessions = SessionStore()
