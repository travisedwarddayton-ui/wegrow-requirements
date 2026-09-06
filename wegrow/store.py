"""Persistence into the Deathstar-Lakehouse, `Bartholdi` tenant, `wg_` tables.
[FR-11] [NFR-01] [FR-10]

Every write is a merge on a key, so a rewrite converges. The session row
carries `state_json`, the exact state a session needs to resume from, which is
what lets the service restart without losing a conversation. The visitor's
words are stored as the quotes: they are the evidence the requirements rest
on (Travis, 26 August: "draw it back to what the source was").

Tables are created with explicit schemas so a first row with an empty field
cannot fix the wrong type for every row after it.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Dict, List, Optional

import pyarrow as pa

from .config import settings

log = logging.getLogger("wg.store")


class StoreUnavailable(RuntimeError):
    """The lakehouse could not be written or read."""


def _t(name: str) -> str:
    return settings.table_prefix + name


SESSIONS = _t("sessions")
OBSERVATIONS = _t("observations")
REQUIREMENTS = _t("requirements")
TURNS = _t("turns")

SCHEMAS = {
    SESSIONS: pa.schema([
        ("session_id", pa.string()), ("created_at", pa.float64()), ("updated_at", pa.float64()),
        ("turn_seq", pa.int64()), ("topic", pa.string()), ("pending", pa.string()), ("question_asked", pa.string()),
        ("finished", pa.bool_()), ("stop_reason", pa.string()), ("ip_hash", pa.string()),
        ("catalogue_id", pa.string()), ("catalogue_version", pa.string()),
        ("leader", pa.string()), ("leader_probability", pa.float64()), ("questions_put", pa.int64()),
        ("n_requirements", pa.int64()), ("posterior_json", pa.string()), ("state_json", pa.string()),
    ]),
    OBSERVATIONS: pa.schema([
        ("key", pa.string()), ("session_id", pa.string()), ("evidence_id", pa.string()), ("state_id", pa.string()),
        ("quote", pa.string()), ("turn", pa.int64()), ("updated_at", pa.float64()),
    ]),
    REQUIREMENTS: pa.schema([
        ("key", pa.string()), ("session_id", pa.string()), ("req_id", pa.string()), ("seq", pa.int64()),
        ("group", pa.string()), ("category", pa.string()), ("statement", pa.string()), ("quote", pa.string()),
        ("slot", pa.string()), ("turn", pa.int64()), ("created_at", pa.float64()),
    ]),
    TURNS: pa.schema([
        ("key", pa.string()), ("session_id", pa.string()), ("seq", pa.int64()), ("role", pa.string()),
        ("text", pa.string()), ("evidence_ids_json", pa.string()), ("req_ids_json", pa.string()),
        ("created_at", pa.float64()),
    ]),
}

STATE_FIELDS = ("observations", "requirements", "history", "prev_posterior", "misses", "pending", "question_asked",
                "turn_seq", "topic", "finished", "last_events", "pack", "stop_reason", "ip_hash", "created_at",
                "language", "domain_topics")


def _db():
    import lancedb
    return lancedb.connect(settings.lakehouse_uri)


def _table(db, name: str):
    # Existence is tested by opening, not listing: LanceDB paginates listings
    # and this tenant has more than ten tables.
    try:
        return db.open_table(name)
    except Exception:  # noqa: BLE001  no such table
        return db.create_table(name, schema=SCHEMAS[name])


def _merge(db, name: str, rows: List[Dict], key: str) -> None:
    if not rows:
        return
    t = _table(db, name)
    (t.merge_insert(key).when_matched_update_all().when_not_matched_insert_all()
      .execute(pa.Table.from_pylist(rows, schema=SCHEMAS[name])))


def session_row(state: Dict, *, ip_hash: str = "", created_at: Optional[float] = None) -> Dict:
    now = time.time()
    posterior = state.get("posterior") or state.get("prev_posterior") or {}
    leader = max(posterior.items(), key=lambda kv: kv[1])[0] if posterior else ""
    pack = state.get("pack") or {}
    snapshot = {k: state.get(k) for k in STATE_FIELDS}
    snapshot["ip_hash"] = ip_hash or state.get("ip_hash", "")
    snapshot["created_at"] = created_at or state.get("created_at") or now
    return {
        "session_id": state["session_id"], "created_at": float(snapshot["created_at"]), "updated_at": now,
        "turn_seq": int(state.get("turn_seq", 0)), "topic": state.get("topic", "") or "",
        "pending": state.get("pending") or "", "question_asked": state.get("question_asked", "") or "",
        "finished": bool(state.get("finished", False)),
        "stop_reason": (state.get("step") or {}).get("stop_reason", "") or pack.get("stop_reason", "") or "",
        "ip_hash": snapshot["ip_hash"] or "",
        "catalogue_id": pack.get("catalogue", {}).get("id", "") or state.get("catalogue_id", ""),
        "catalogue_version": pack.get("catalogue", {}).get("version", "") or state.get("catalogue_version", ""),
        "leader": leader, "leader_probability": float(posterior.get(leader, 0.0)) if leader else 0.0,
        "questions_put": int(max(0, int(state.get("turn_seq", 0)) - 1)),
        "n_requirements": len(state.get("requirements") or []),
        "posterior_json": json.dumps(posterior, sort_keys=True),
        "state_json": json.dumps(snapshot, ensure_ascii=False, sort_keys=True),
    }


def persist_turn(state: Dict) -> None:
    """One turn's worth of rows, merged. Raises StoreUnavailable on failure."""
    sid = state["session_id"]
    now = time.time()
    turn = int(state.get("turn_seq", 0))
    obs_rows = [{"key": f"{sid}:{o['evidence_id']}", "session_id": sid, "evidence_id": o["evidence_id"],
                 "state_id": o["state_id"], "quote": o.get("raw", "") or "", "turn": int(o.get("turn", turn)),
                 "updated_at": now} for o in state.get("committed_now") or []]
    req_rows = [{"key": f"{sid}:{r['req_id']}", "session_id": sid, "req_id": r["req_id"], "seq": int(r["seq"]),
                 "group": r["group"], "category": r["category"], "statement": r["statement"], "quote": r.get("quote", "") or "",
                 "slot": r.get("slot", "") or "", "turn": int(r.get("turn", turn)), "created_at": now}
                for r in state.get("reqs_committed_now") or []]
    turn_rows = []
    for h in state.get("history") or []:
        if int(h.get("seq", -1)) != turn:
            continue
        turn_rows.append({"key": f"{sid}:{turn}:{h['role']}", "session_id": sid, "seq": turn, "role": h["role"],
                          "text": (h.get("text") or "")[:6000],
                          "evidence_ids_json": json.dumps(h.get("evidence_ids") or []),
                          "req_ids_json": json.dumps(h.get("req_ids") or []), "created_at": now})
    try:
        db = _db()
        _merge(db, SESSIONS, [session_row(state)], "session_id")
        _merge(db, OBSERVATIONS, obs_rows, "key")
        _merge(db, REQUIREMENTS, req_rows, "key")
        _merge(db, TURNS, turn_rows, "key")
    except Exception as e:  # noqa: BLE001
        raise StoreUnavailable(str(e)) from e


def persist_session(state: Dict, *, ip_hash: str = "", created_at: Optional[float] = None) -> None:
    """The session row alone (used at open, before any turn)."""
    try:
        _merge(_db(), SESSIONS, [session_row(state, ip_hash=ip_hash, created_at=created_at)], "session_id")
    except Exception as e:  # noqa: BLE001
        raise StoreUnavailable(str(e)) from e


def load_session(session_id: str) -> Optional[Dict]:
    """The resume state of a session, or None. [FR-10]"""
    if not settings.persist_enabled:
        return None
    safe = session_id.replace("'", "")
    try:
        t = _db().open_table(SESSIONS)
        rows = t.search().where(f"session_id = '{safe}'").limit(1).to_list()
    except Exception as e:  # noqa: BLE001
        log.warning("load_session failed for %s: %s", session_id, e)
        return None
    if not rows:
        return None
    try:
        return json.loads(rows[0]["state_json"])
    except (json.JSONDecodeError, TypeError, KeyError):
        return None


def health() -> Dict:
    """[FR-15]"""
    out = {"ok": False, "tables": {}}
    try:
        db = _db()
        for name in (SESSIONS, OBSERVATIONS, REQUIREMENTS, TURNS):
            try:
                out["tables"][name] = int(db.open_table(name).count_rows())
            except Exception:  # noqa: BLE001
                out["tables"][name] = None
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)[:200]
    return out
