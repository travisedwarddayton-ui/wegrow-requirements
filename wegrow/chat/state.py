"""State of one conversational turn. Every field typed; reducers only where
fan in or accumulation needs them. [NFR-04]"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class Claim(TypedDict, total=False):
    evidence_id: str
    state_id: str
    quote: str
    confident: bool
    source: str          # scope | refine
    why: str


class ReqCandidate(TypedDict, total=False):
    group: str
    category: str
    statement: str
    quote: str
    confident: bool
    why: str
    source: str          # extract | refine | slot


class Requirement(TypedDict, total=False):
    req_id: str
    seq: int
    group: str
    category: str
    statement: str
    quote: str
    turn: int
    slot: str            # the capture slot it came from, or ""


class TurnState(TypedDict, total=False):
    session_id: str
    turn_seq: int
    topic: str
    message: str
    history: List[Dict[str, Any]]
    observations: List[Dict[str, Any]]      # one row per evidence id
    requirements: List[Requirement]
    pending: Optional[str]
    question_asked: str
    prev_posterior: Dict[str, float]
    misses: Dict[str, int]                  # pending items put and not answered, per item
    language: str                           # the visitor's language, read once from the first message [FR-24]
    domain_topics: List[str]                # pack topics matched from the visitor's words [FR-22]
    t0: float                               # when this turn began, for the progress events [FR-23]

    candidates: List[str]
    claims: Annotated[List[Claim], operator.add]
    req_candidates: Annotated[List[ReqCandidate], operator.add]
    claims_verified: List[Claim]
    reqs_verified: List[ReqCandidate]
    grounded: List[Claim]
    dropped: List[Dict[str, Any]]
    reqs_grounded: List[ReqCandidate]
    reqs_dropped: List[Dict[str, Any]]
    extract_attempt: int
    req_attempt: int
    req_findings: List[str]
    committed_now: List[Dict[str, Any]]
    reqs_committed_now: List[Requirement]

    posterior: Dict[str, float]
    ranked: List[Any]
    ach: Dict[str, Any]
    step: Dict[str, Any]

    question: Optional[Dict[str, Any]]
    wording_candidate: str
    wording_attempt: int
    wording_findings: List[str]

    reply: str
    reply_candidate: str
    reply_attempt: int
    reply_findings: List[str]

    pack: Optional[Dict[str, Any]]
    narration_candidate: str
    narration_attempt: int
    narration_findings: List[str]

    events: Annotated[List[Dict[str, Any]], operator.add]
    finished: bool
    stored: bool
