"""Adapter over the local vLLM endpoint on the 4090. [NFR-13]

The graph talks to `chat()` only, so the model behind this can be swapped
without touching the conversation. Failures raise LLMUnavailable; every caller
fails closed to authored text rather than inventing anything. [FR-13]

Two things about this server, both load bearing (see local-llm-server notes):
  - `response_format={"type":"json_schema", ...}` is honoured; a top level
    `guided_json` is silently ignored on this build.
  - The chat template ends the prompt with a bare `<think>`; thinking is
    disabled on every call here because no job benefits from it and a tight
    `max_tokens` would otherwise be spent reasoning.
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

import httpx
from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI

from .config import settings

log = logging.getLogger("wg.llm")

_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


class LLMUnavailable(RuntimeError):
    """The local model could not be reached or produced nothing usable."""


_client: Optional[AsyncOpenAI] = None


def client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key,
                              timeout=settings.llm_timeout_s, max_retries=1)
    return _client


_health_cache = {"at": 0.0, "ok": False}
HEALTH_TTL_S = 5.0


async def healthy() -> bool:
    """[FR-15] cached for a few seconds: /session and every turn ask. [FR-25]"""
    now = time.time()
    if now - _health_cache["at"] < HEALTH_TTL_S:
        return _health_cache["ok"]
    ok = await _probe()
    _health_cache.update(at=now, ok=ok)
    return ok


async def _probe() -> bool:
    url = settings.llm_base_url.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=5) as h:
            r = await h.get(url)
            if r.status_code != 200:
                return False
            return settings.llm_model in [m.get("id") for m in r.json().get("data", [])]
    except Exception:  # noqa: BLE001
        return False


async def chat(messages: List[Dict[str, str]], *, temperature: Optional[float] = None,
               max_tokens: Optional[int] = None, json_schema: Optional[dict] = None,
               schema_name: str = "result") -> str:
    extra: Dict[str, object] = {"extra_body": dict(_NO_THINKING)}
    if json_schema is not None:
        # Constrained decoding: an invalid shape becomes impossible rather than
        # merely discouraged, so the caller never parses a guess.
        extra["response_format"] = {"type": "json_schema", "json_schema": {"name": schema_name, "schema": json_schema}}
    try:
        resp = await client().chat.completions.create(
            model=settings.llm_model, messages=messages,
            temperature=settings.llm_temperature if temperature is None else temperature,
            max_tokens=max_tokens or settings.llm_max_tokens, **extra)
    except (APIConnectionError, APITimeoutError) as e:
        raise LLMUnavailable(f"local model unreachable: {e}") from e
    except APIError as e:
        raise LLMUnavailable(f"local model error: {e}") from e
    if not resp.choices:
        raise LLMUnavailable("local model returned no choices")
    return (resp.choices[0].message.content or "").strip()
