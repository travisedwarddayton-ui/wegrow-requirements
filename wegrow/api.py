"""HTTP surface. [NFR-08] Contract in docs/DESIGN.md.

    GET  /health                 liveness, model, catalogue, lakehouse   [FR-15]
    GET  /catalogue              shapes and taxonomy, no likelihoods      [NFR-06]
    POST /session                open a conversation                     [FR-10] [FR-17]
    POST /turn                   one streamed turn (SSE)                  [FR-01] [FR-10]
    POST /transcribe?session_id  audio bytes in, the words out            [FR-18] [NFR-16]
    GET  /pack/{id}.json         the requirements pack                    [FR-09]
    GET  /pack/{id}              the printable pack                       [FR-09]

One 4090 is the entire capacity of this service, so concurrency is capped and
rate limits are per client rather than global. [NFR-02]
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import defaultdict, deque
from typing import AsyncIterator, Deque, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from engine.controller import advance

from . import store
from .catalogue import catalogue, extension, match_topics
from .chat import llm_calls
from .chat.graph import conversation
from .chat.nodes import wording_findings
from .config import settings
from .llm import healthy
from .sessions import store_sessions as sessions
from .render import render_pack
from .voice import ClipRejected, VoiceUnavailable, transcriber

log = logging.getLogger("wg.api")
router = APIRouter()

# [FR-17] [NFR-15] what it is, how many questions, and that the words are kept.
OPENER = ("This is a requirements conversation. Describe, in your own words, the piece of work you want "
          "automated or helped by AI: what happens today, who is involved, what goes wrong. I will put at "
          "most {budget} questions, only the ones that separate what could be built, and I will save every "
          "requirement you state as you state it. What you write here is kept as the record the "
          "requirements rest on; no name or email is asked for.")

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}

_gen = asyncio.Semaphore(settings.max_concurrent_generations)
_hits: Dict[str, Deque[float]] = defaultdict(deque)


def client_hash(request: Request) -> str:
    """[NFR-06] the visitor's IP is never stored, only a salted hash."""
    ip = (request.headers.get("cf-connecting-ip")
          or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
          or (request.client.host if request.client else "unknown"))
    return hashlib.sha256((settings.ip_hash_salt + ip).encode()).hexdigest()[:32]


def rate_limit(bucket: str, who: str, limit: int) -> None:
    """[NFR-02]"""
    q = _hits[f"{bucket}:{who}"]
    now = time.time()
    while q and now - q[0] > settings.rate_window_s:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, "Too many requests. Try again shortly.")
    q.append(now)


class StartBody(BaseModel):
    topic: str = Field(default="", max_length=120)


class TurnBody(BaseModel):
    session_id: str = Field(min_length=8, max_length=64)
    message: str = Field(min_length=1, max_length=4000)
    turn_seq: int = Field(ge=1, le=200)


def _sse(event: Dict) -> str:
    return f"data: {json.dumps(event, separators=(',', ':'), ensure_ascii=False)}\n\n"


@router.get("/health")
async def health(request: Request):
    """[FR-15] Full detail for operators on the box or the tailnet; through the
    public tunnel (Cloudflare sets cf-connecting-ip) only liveness, so no
    model name, table or count reaches a prospect. [NFR-06]"""
    cat = catalogue()
    if request.headers.get("cf-connecting-ip"):
        return {"ok": True, "model_ready": await healthy(), "voice_ready": transcriber.ready}
    return {"ok": True, "model": settings.llm_model, "model_ready": await healthy(),
            "catalogue": f"{cat.id}@{cat.version}", "hypotheses": len(cat.hypotheses),
            "items": len(cat.diagnostic), "slots": len(cat.valuation),
            "lakehouse": await asyncio.to_thread(store.health) if settings.persist_enabled else {"ok": None, "tables": {}},
            "voice": transcriber.status(),
            "sessions_open": len(sessions)}


@router.get("/catalogue")
async def read_catalogue():
    """Shapes and the taxonomy. No likelihoods: the matrix is the intellectual
    property and is never served to a browser. [NFR-06]"""
    cat, ext = catalogue(), extension()
    return {"id": cat.id, "version": cat.version, "title": cat.title, "max_questions": cat.max_questions,
            "min_questions": cat.min_questions,
            "hypotheses": [{"id": h.id, "name": h.name, "group": ext.hypothesis_group.get(h.id, ""),
                            "summary": " ".join(h.summary.split())} for h in cat.hypotheses],
            "taxonomy": {g: list(c) for g, c in ext.taxonomy.items()}}


@router.post("/session")
async def start(body: StartBody, request: Request):
    who = client_hash(request)
    rate_limit("session", who, settings.max_sessions_per_window)
    s = sessions.create(topic=body.topic.strip(), ip_hash=who)
    s.domain_topics = match_topics(s.topic)          # [FR-22] the few words decide the pack topics; the opener may add more
    cat = catalogue(s.domain_topics)
    step = advance(cat, [])
    canonical = " ".join(step.evidence.prompt.split())
    cand = await llm_calls.word_question(step.evidence, s.topic, [])
    text = cand if cand and not wording_findings(cat, cand, canonical) else canonical
    s.pending = step.evidence.id
    s.question_asked = text
    s.turn_seq = 0
    opener = OPENER.format(budget=cat.max_questions) + " To start: " + text
    s.history = [{"role": "assistant", "text": opener, "seq": 0, "evidence_ids": [], "req_ids": []}]
    sessions.touch(s)
    if settings.persist_enabled:
        try:
            await asyncio.to_thread(store.persist_session, s.snapshot(), ip_hash=who, created_at=s.created)
        except store.StoreUnavailable as e:
            log.error("session not stored at open %s: %s", s.id, e)
    return {"session_id": s.id, "opener": opener,
            "question": {"evidence_id": step.evidence.id, "kind": step.evidence.kind, "text": text,
                         "options": [{"id": st.id, "label": st.label} for st in step.evidence.states
                                     if step.evidence.kind != "valuation" or st.unknown]},
            "needed": cat.min_questions, "budget": cat.max_questions,
            "voice": {"ready": transcriber.ready, "max_seconds": transcriber.max_seconds},
            "model_ready": await healthy(),        # [FR-13] [FR-25] the page tells the visitor when nothing is being read
            "topics": s.domain_topics}


@router.post("/transcribe")
async def transcribe(request: Request, session_id: str):
    """[FR-18] [NFR-16] The visitor's clip to words, on this box, for the text box.

    Only a live conversation may use it, so the endpoint is not a public
    transcription service; it is rate limited per client like every route.
    The bytes are decoded, transcribed and dropped.
    """
    who = client_hash(request)
    rate_limit("voice", who, settings.max_voice_per_window)
    s = sessions.get(session_id)
    if s is None:
        raise HTTPException(404, "That conversation has expired. Start again.")
    if s.finished:
        raise HTTPException(409, "That conversation is complete.")
    if not transcriber.ready:
        raise HTTPException(503, "Voice is not available right now. Type your answer.")
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > settings.voice_max_bytes:
        raise HTTPException(413, "That recording is too long.")
    raw = await request.body()
    if len(raw) > settings.voice_max_bytes:
        raise HTTPException(413, "That recording is too long.")
    try:
        out = await asyncio.to_thread(transcriber.transcribe, raw)
    except ClipRejected as e:
        raise HTTPException(422, f"That recording could not be used ({e}).")
    except VoiceUnavailable:
        raise HTTPException(503, "Voice is not available right now. Type your answer.")
    return JSONResponse(out, headers={"Cache-Control": "no-store"})


@router.post("/turn")
async def turn(body: TurnBody, request: Request):
    who = client_hash(request)
    rate_limit("turn", who, settings.max_turns_per_window)
    s = sessions.get(body.session_id)
    if s is None:
        raise HTTPException(404, "That conversation has expired. Start again.")
    if body.turn_seq == s.turn_seq and s.last_events:
        # Idempotent replay: the client re-sent the last turn. [FR-10] [NFR-01]
        async def replay() -> AsyncIterator[str]:
            for e in s.last_events:
                yield _sse(e)
        return StreamingResponse(replay(), media_type="text/event-stream", headers=SSE_HEADERS)
    if s.finished:
        raise HTTPException(409, "That conversation is complete.")
    if body.turn_seq != s.turn_seq + 1:
        raise HTTPException(409, f"Expected turn {s.turn_seq + 1}.")

    state = {"session_id": s.id, "turn_seq": body.turn_seq, "topic": s.topic, "message": body.message,
             "history": s.history, "observations": s.observations, "requirements": s.requirements,
             "pending": s.pending, "question_asked": s.question_asked, "prev_posterior": s.prev_posterior,
             "misses": s.misses, "ip_hash": s.ip_hash, "created_at": s.created, "claims": [], "req_candidates": [], "events": [],
             "language": s.language, "domain_topics": s.domain_topics}

    async def gen() -> AsyncIterator[str]:
        events = []
        final: Optional[Dict] = None
        if not await healthy():
            # [FR-25] the turn still completes (FR-13), and the visitor is told that nothing is being read
            w = {"type": "warning", "message": "model_down"}
            events.append(w)
            yield _sse(w)
        try:
            async with asyncio.timeout(settings.queue_wait_s + 5 * settings.llm_timeout_s):
                async with _gen:
                    async for mode, chunk in conversation.astream(state, stream_mode=["custom", "values"]):
                        if mode == "custom":
                            events.append(chunk)
                            yield _sse(chunk)
                        else:
                            final = chunk
        except TimeoutError:
            yield _sse({"type": "error", "message": "timeout"})
            return
        except Exception:  # noqa: BLE001
            log.exception("conversation turn failed")
            yield _sse({"type": "error", "message": "turn_failed"})
            return
        if not final:
            yield _sse({"type": "error", "message": "no_result"})
            return
        s.observations = final.get("observations", s.observations)
        s.requirements = final.get("requirements", s.requirements)
        s.history = final.get("history", s.history)
        s.pending = final.get("pending")
        s.question_asked = final.get("question_asked", "")
        s.prev_posterior = final.get("prev_posterior", {})
        s.misses = final.get("misses", s.misses)
        s.language = final.get("language") or s.language
        s.domain_topics = list(final.get("domain_topics") or s.domain_topics)
        s.turn_seq = body.turn_seq
        if final.get("finished"):
            s.finished = True
            s.pending = None
            s.pack = final.get("pack")
            s.stop_reason = (final.get("step") or {}).get("stop_reason", "")
        done = {"type": "done", "session_id": s.id, "asked": (final.get("step") or {}).get("asked", 0),
                "budget": catalogue(s.domain_topics).max_questions, "finished": bool(final.get("finished")),
                "stored": bool(final.get("stored")), "language": s.language, "topics": s.domain_topics,
                "seconds": round(time.time() - float(final.get("t0") or time.time()), 1)}
        events.append(done)
        s.last_events = events
        sessions.touch(s)
        if settings.persist_enabled and final.get("stored"):
            # the replay events and the finished flag live in the session row [FR-10]
            try:
                await asyncio.to_thread(store.persist_session, s.snapshot(), ip_hash=s.ip_hash, created_at=s.created)
            except store.StoreUnavailable as e:
                log.warning("session row not refreshed for %s: %s", s.id, e)
        yield _sse(done)

    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE_HEADERS)


def _finished(session_id: str, request: Request):
    rate_limit("pack", client_hash(request), settings.max_turns_per_window)
    s = sessions.get(session_id)
    if s is None or not s.finished or not s.pack:
        raise HTTPException(404, "No finished conversation with that id.")
    return s


@router.get("/pack/{session_id}.json")
async def pack_json(session_id: str, request: Request):
    """[FR-09] The pack as data. Possession of the link is possession of the result."""
    s = _finished(session_id, request)
    return JSONResponse(s.pack, headers={"Cache-Control": "private, no-store"})


@router.get("/pack/{session_id}", response_class=HTMLResponse)
async def pack_page(session_id: str, request: Request):
    """[FR-09] The printable pack."""
    s = _finished(session_id, request)
    return HTMLResponse(render_pack(s.pack), headers={"Cache-Control": "private, no-store"})
