"""Environment driven settings. No secrets hardcoded, nothing here is logged.
[NFR-06] [NFR-07] [NFR-13]"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _csv(name: str, default: str) -> List[str]:
    return [v.strip() for v in os.getenv(name, default).split(",") if v.strip()]


@dataclass(frozen=True)
class Settings:
    # ---- the local model on the 4090 (vLLM, OpenAI compatible) [NFR-13] ----
    llm_base_url: str = os.getenv("WG_LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    llm_model: str = os.getenv("WG_LLM_MODEL", "qwen3-30b")
    llm_api_key: str = os.getenv("WG_LLM_API_KEY", "not-needed")
    llm_timeout_s: int = _int("WG_LLM_TIMEOUT_S", 90)
    llm_temperature: float = float(os.getenv("WG_LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = _int("WG_LLM_MAX_TOKENS", 400)

    # ---- catalogue as data [FR-14] ----
    catalogue_path: str = os.getenv("WG_CATALOGUE", str(ROOT / "catalogues" / "solution_shapes_v1.yaml"))
    # Domain packs, comma separated YAML paths, merged at load. [FR-22]
    domain_packs: str = os.getenv("WG_DOMAIN_PACKS", str(ROOT / "catalogues" / "domain_packs" / "bartholdi_v1.yaml"))

    # ---- service [FR-16] ----
    host: str = os.getenv("WG_HOST", "127.0.0.1")
    port: int = _int("WG_PORT", 8149)
    public_origin: str = os.getenv("WG_PUBLIC_ORIGIN", "https://wegrow.realtimedata.ai")
    allowed_origins: List[str] = field(default_factory=lambda: _csv(
        "WG_ALLOWED_ORIGINS", "https://wegrow.realtimedata.ai"))

    # ---- abuse control: one 4090 is the entire capacity [NFR-02] ----
    max_sessions_per_window: int = _int("WG_RATE_SESSIONS", 8)
    max_turns_per_window: int = _int("WG_RATE_TURNS", 120)
    rate_window_s: int = _int("WG_RATE_WINDOW_S", 600)
    max_concurrent_generations: int = _int("WG_MAX_CONCURRENCY", 3)
    queue_wait_s: int = _int("WG_QUEUE_WAIT_S", 25)
    max_input_chars: int = _int("WG_MAX_INPUT_CHARS", 1200)
    session_ttl_s: int = _int("WG_SESSION_TTL_S", 7200)

    # ---- persistence: the Bartholdi tenant, wg_ prefix [FR-11] ----
    lakehouse_uri: str = os.getenv("WG_LAKEHOUSE_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Bartholdi")
    table_prefix: str = os.getenv("WG_TABLE_PREFIX", "wg_")
    persist_enabled: bool = os.getenv("WG_PERSIST", "1") == "1"

    # ---- the look: microsoft (default, S6/S7) or wegrow (Arnaud's tokens, S2) [NFR-11] [FR-19] ----
    theme: str = os.getenv("WG_THEME", "microsoft")

    # ---- privacy [NFR-06] ----
    ip_hash_salt: str = os.getenv("WG_IP_SALT", "")

    # ---- voice dictation, transcribed on this box [FR-18] [NFR-16] ----
    # CPU by decision (Travis, 6 September 2026): the 4090 is the Qwen server's.
    voice_enabled: bool = os.getenv("WG_VOICE", "1") == "1"
    voice_model: str = os.getenv("WG_VOICE_MODEL", "small")
    voice_device: str = os.getenv("WG_VOICE_DEVICE", "cpu")
    voice_compute: str = os.getenv("WG_VOICE_COMPUTE", "int8")
    voice_threads: int = _int("WG_VOICE_THREADS", 8)
    voice_language: str = os.getenv("WG_VOICE_LANGUAGE", "")          # empty: detect per clip
    voice_max_seconds: int = _int("WG_VOICE_MAX_SECONDS", 90)
    voice_max_bytes: int = _int("WG_VOICE_MAX_BYTES", 8_000_000)
    max_voice_per_window: int = _int("WG_RATE_VOICE", 60)
    hf_home: str = os.getenv("HF_HOME", "/mnt/projects/cache/huggingface")


settings = Settings()
