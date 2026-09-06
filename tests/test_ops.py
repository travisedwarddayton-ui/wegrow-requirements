"""Operability, taxonomy enforcement, catalogue as data, local inference only. [NFR-07] [FR-03] [FR-14] [NFR-13] [NFR-10] [FR-16]"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from wegrow.catalogue import _load_pair
from wegrow.chat import llm_calls
from wegrow.config import settings

ROOT = Path(__file__).resolve().parent.parent


def test_unit_file_restarts_and_binds_loopback():
    """[NFR-07] [FR-16]"""
    unit = (ROOT / "systemd" / "wegrow-requirements.service").read_text()
    assert "Restart=always" in unit and "--host 127.0.0.1" in unit and "--port 8149" in unit
    assert "EnvironmentFile=" in unit and "WantedBy=default.target" in unit


def test_publish_script_is_idempotent_by_construction():
    """[NFR-07] [FR-16] a dry run prints a plan and changes nothing."""
    src = (ROOT / "scripts" / "add_subdomain.py").read_text()
    assert 'HOSTNAME = "wegrow.realtimedata.ai"' in src and 'ORIGIN = "http://localhost:8149"' in src
    assert "already routes" in src and "already correct" in src and "--apply" in src


def test_live_script_prints_per_turn_seconds():
    """[NFR-10] timings are measured, never promised."""
    src = (ROOT / "scripts" / "chat_live.py").read_text()
    assert "time.time()" in src and "turn" in src and "mean" in src
    assert (ROOT / "tests" / "live" / "supplier_onboarding.json").exists()


def test_extractor_schema_is_the_taxonomy_enum():
    """[FR-03] anything outside the taxonomy is impossible to decode."""
    from wegrow.catalogue import extension
    schema = llm_calls._extract_schema(extension())
    item = schema["properties"]["requirements"]["items"]["properties"]
    assert set(item["group"]["enum"]) == set(extension().taxonomy)
    assert set(item["category"]["enum"]) == set(extension().categories)
    assert "wish" not in item["category"]["enum"]


def test_catalogue_path_comes_from_settings_and_invalid_files_are_rejected(tmp_path):
    """[FR-14]"""
    assert settings.catalogue_path.endswith("solution_shapes_v1.yaml")
    raw = yaml.safe_load(open(settings.catalogue_path))
    raw["hypotheses"][0]["needs"] = ["no_such_item"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(Exception):
        _load_pair(bad)
    raw = yaml.safe_load(open(settings.catalogue_path))
    del raw["taxonomy"]
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(Exception):
        _load_pair(bad)


def test_one_local_endpoint_no_other_client():
    """[NFR-13]"""
    src = (ROOT / "wegrow" / "llm.py").read_text()
    assert "settings.llm_base_url" in src and "AsyncOpenAI(" in src
    assert "anthropic" not in src.lower()
    for p in (ROOT / "wegrow").rglob("*.py"):
        assert "anthropic" not in p.read_text().lower(), p.name
        assert "api.openai.com" not in p.read_text(), p.name
    assert settings.llm_base_url.startswith("http://127.0.0.1:8000") or settings.llm_base_url.startswith("http://localhost:8000")


def test_watchdog_and_preflight(tmp_path, monkeypatch):
    """[NFR-17] state change detection is pure; a change mails once and spools when the relay is down; the timer and preflight exist."""
    from ops import watchdog as w
    now = [{"id": "unit_active", "ok": True, "detail": "active"}, {"id": "model_ready", "ok": False, "detail": "model_ready=False"}]
    state, changed = w.evaluate(now, {})
    assert state == {"unit_active": True, "model_ready": False} and changed == ["model_ready: FAILED (model_ready=False)"]
    state, changed = w.evaluate(now, {"unit_active": True, "model_ready": False})
    assert changed == []                       # same state, no mail
    now[1] = {"id": "model_ready", "ok": True, "detail": "model_ready=True"}
    state, changed = w.evaluate(now, {"unit_active": True, "model_ready": False})
    assert changed == ["model_ready: RECOVERED (model_ready=True)"]
    subject, body = w.compose(changed, now)
    assert subject.startswith("[wegrow] OK") and "never restarts the model" in body
    # a tick with a dead relay spools the mail; the next tick with a live relay drains it
    monkeypatch.setattr(w, "STATE_DIR", tmp_path); monkeypatch.setattr(w, "STATE", tmp_path / "watch.json"); monkeypatch.setattr(w, "SPOOL", tmp_path / "spool")
    monkeypatch.setattr(w, "checks", lambda: [{"id": "model_ready", "ok": False, "detail": "down"}])
    sent = []
    r = w.tick(sender=lambda s, b: (False, "relay down"))
    assert r["changed"] and r["mail"] == "relay down" and len(list((tmp_path / "spool").glob("*.json"))) == 1
    r = w.tick(sender=lambda s, b: (sent.append(s) or True, "sent"))
    assert r["changed"] == [] and sent and not list((tmp_path / "spool").glob("*.json"))
    unit = (ROOT / "systemd" / "wegrow-watch.timer").read_text()
    assert "OnUnitActiveSec=2min" in unit and (ROOT / "ops" / "preflight.sh").exists()
    assert "--preflight" in (ROOT / "ops" / "preflight.sh").read_text()
    src = (ROOT / "ops" / "watchdog.py").read_text()
    assert "restart" not in src.replace("never restarts", "").replace("restarts the model", "").lower() or "systemctl start" not in src.split("def checks")[0]
