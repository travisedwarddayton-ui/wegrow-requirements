"""Persistence converges. [FR-11] [NFR-01] [FR-10]"""
from __future__ import annotations

import lancedb

from tests.driver import Drive
from tests.scenarios import SCENARIOS, install
from wegrow import store
from wegrow.config import settings


def _counts(sid: str):
    db = lancedb.connect(settings.lakehouse_uri)
    out = {}
    for name in (store.SESSIONS, store.OBSERVATIONS, store.REQUIREMENTS, store.TURNS):
        t = db.open_table(name)
        out[name] = len(t.search().where(f"session_id = '{sid}'").limit(10000).to_list())
    return out


async def test_persist_twice_same_rows(fake):
    """[NFR-01] re-persisting a turn is a merge, not an append."""
    scenario = SCENARIOS[2]
    install(fake, scenario)
    d = Drive(session_id="store-idem")
    final = await d.turn(scenario["opener"])
    assert final["stored"] is True
    before = _counts("store-idem")
    store.persist_turn({**final, "session_id": "store-idem"})
    store.persist_turn({**final, "session_id": "store-idem"})
    assert _counts("store-idem") == before
    assert before[store.SESSIONS] == 1
    assert before[store.REQUIREMENTS] == len(final["requirements"])
    assert before[store.TURNS] == 2      # visitor and assistant of turn 1


async def test_load_session_round_trip(fake):
    """[FR-10] the stored state resumes exactly."""
    scenario = SCENARIOS[3]
    install(fake, scenario)
    d = Drive(session_id="store-load")
    final = await d.turn(scenario["opener"])
    snap = store.load_session("store-load")
    assert snap is not None
    assert snap["observations"] == final["observations"]
    assert snap["requirements"] == final["requirements"]
    assert snap["pending"] == final["pending"] and snap["turn_seq"] == 1
    assert store.load_session("never-existed") is None
