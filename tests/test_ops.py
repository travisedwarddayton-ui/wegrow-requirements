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
