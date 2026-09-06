"""Voice dictation: on this box, on the CPU, audio never kept. [FR-18] [NFR-16]

The speech model is not loaded in the unit tests; a stub stands in for it so
the contract is tested without the model. One live test loads the real model
on a synthetic clip when WG_LIVE_VOICE=1 and records the cost.
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import time
import wave
from pathlib import Path

import httpx
import pytest

from wegrow import voice as voice_module
from wegrow.config import settings
from wegrow.main import app
from wegrow.voice import ClipRejected, Transcriber, VoiceUnavailable

ROOT = Path(__file__).resolve().parent.parent


def _wav(seconds: float, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


@pytest.fixture
async def client(fresh_sessions):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
def voice_ready(monkeypatch):
    """A loaded model, without the model: the words come from the stub. [FR-18]"""
    t = Transcriber(enabled=True)
    t._model = object()

    def fake_transcribe(raw: bytes):
        audio, seconds = t.decode(raw)
        return {"text": "We onboard about forty suppliers a month.", "language": "en",
                "language_probability": 0.97, "seconds": round(seconds, 1), "took_s": 0.01}

    monkeypatch.setattr(t, "transcribe", fake_transcribe)
    monkeypatch.setattr(voice_module, "transcriber", t)
    monkeypatch.setattr("wegrow.api.transcriber", t)
    return t


@pytest.fixture
def voice_down(monkeypatch):
    t = Transcriber(enabled=True)
    monkeypatch.setattr(voice_module, "transcriber", t)
    monkeypatch.setattr("wegrow.api.transcriber", t)
    return t


async def _session(client) -> str:
    r = await client.post("/session", json={"topic": "supplier onboarding"})
    assert r.status_code == 200
    return r.json()["session_id"]


# ---- the transcriber itself [NFR-16] ----

def test_transcriber_is_cpu_int8_by_decision_and_refuses_before_load():
    """[NFR-16] S18: CPU, the same procedure as live-transcribe; not ready means refused, never a CPU fallback surprise."""
    t = Transcriber(enabled=True)
    assert t.device == "cpu" and t.compute == "int8" and t.model_name == "small"
    assert t.ready is False
    with pytest.raises(VoiceUnavailable):
        t.transcribe(_wav(1.0))
    assert t.status()["ready"] is False and t.status()["enabled"] is True


def test_disabled_transcriber_never_loads():
    """[NFR-16]"""
    t = Transcriber(enabled=False)
    t.load()
    assert t.ready is False and t.status()["enabled"] is False


def test_decode_rejects_garbage_empty_and_over_length_clips():
    """[NFR-16] [FR-18] caps are enforced before any model work."""
    t = Transcriber(enabled=True, max_seconds=3)
    with pytest.raises(ClipRejected):
        t.decode(b"")
    with pytest.raises(ClipRejected):
        t.decode(b"this is not audio at all, just bytes " * 40)
    audio, seconds = t.decode(_wav(2.0))
    assert abs(seconds - 2.0) < 0.05 and len(audio) == 32000
    with pytest.raises(ClipRejected, match="longer than 3 seconds"):
        t.decode(_wav(3.5))


def test_no_third_party_speech_anywhere():
    """[NFR-16] no browser speech API (that would send audio to a vendor) and no network client in the voice module."""
    page = (ROOT / "static" / "index.html").read_text()
    assert "SpeechRecognition" not in page and "speech.googleapis" not in page
    src = (ROOT / "wegrow" / "voice.py").read_text()
    for banned in ("httpx", "requests", "urllib", "openai", "socket"):
        assert not re.search(rf"^\s*(import|from)\s+{banned}\b", src, re.M), banned
    assert "device=self.device" in src and 'os.getenv("WG_VOICE_DEVICE", "cpu")' in (ROOT / "wegrow" / "config.py").read_text()


# ---- the page [FR-18] ----

def test_page_has_the_speak_control_tagged_and_never_sends_by_itself():
    """[FR-18] the control exists, is hidden until the session says ready, and the transcript lands in the box."""
    page = (ROOT / "static" / "index.html").read_text()
    m = re.search(r'<button[^>]*id="speak"[^>]*>', page)
    assert m and 'data-req="FR-18 NFR-16"' in m.group(0) and "hidden" in m.group(0)
    assert 'fetch("/transcribe?session_id="' in page
    upload = page[page.index("function upload()"):page.index("$(\"speak\").onclick")]
    assert "send(" not in upload, "the transcript must not be sent without the visitor"
    assert 't.value=' in upload and "then press Send" in upload
    assert "j.voice&&j.voice.ready&&canRecord()" in page
    assert "speak your answers" in page.lower()


# ---- the endpoint [FR-18] [NFR-16] ----

async def test_health_and_session_report_voice(client, fake, voice_down):
    """[FR-15] [FR-18]"""
    r = await client.get("/health")
    assert r.status_code == 200 and r.json()["voice"]["ready"] is False and r.json()["voice"]["device"] == "cpu"
    r = await client.post("/session", json={"topic": ""})
    assert r.json()["voice"] == {"ready": False, "max_seconds": settings.voice_max_seconds}


async def test_transcribe_refuses_without_a_session_and_while_not_ready(client, fake, voice_down):
    """[FR-18] [NFR-16] [NFR-06]"""
    r = await client.post("/transcribe", params={"session_id": "nope-nope-nope"}, content=_wav(1.0),
                          headers={"content-type": "audio/wav"})
    assert r.status_code == 404
    sid = await _session(client)
    r = await client.post("/transcribe", params={"session_id": sid}, content=_wav(1.0), headers={"content-type": "audio/wav"})
    assert r.status_code == 503 and "Type your answer" in r.json()["detail"]


async def test_transcribe_returns_the_words_and_enforces_the_caps(client, fake, voice_ready, monkeypatch):
    """[FR-18] [NFR-16] [NFR-02]"""
    sid = await _session(client)
    r = await client.post("/session", json={"topic": ""})
    assert r.json()["voice"]["ready"] is True
    r = await client.post("/transcribe", params={"session_id": sid}, content=_wav(2.0), headers={"content-type": "audio/wav"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["text"].startswith("We onboard") and j["language"] == "en" and abs(j["seconds"] - 2.0) < 0.1
    assert r.headers["cache-control"] == "no-store"
    # over the byte cap
    monkeypatch.setattr("wegrow.api.settings", type(settings)(voice_max_bytes=1000))
    r = await client.post("/transcribe", params={"session_id": sid}, content=_wav(2.0), headers={"content-type": "audio/wav"})
    assert r.status_code == 413
    monkeypatch.setattr("wegrow.api.settings", settings)
    # over the length cap and undecodable
    voice_ready.max_seconds = 1
    r = await client.post("/transcribe", params={"session_id": sid}, content=_wav(2.0), headers={"content-type": "audio/wav"})
    assert r.status_code == 422 and "longer than 1 seconds" in r.json()["detail"]
    r = await client.post("/transcribe", params={"session_id": sid}, content=b"garbage " * 100, headers={"content-type": "audio/webm"})
    assert r.status_code == 422


async def test_transcribe_is_rate_limited_per_client(client, fake, voice_ready, monkeypatch):
    """[NFR-02]"""
    from wegrow import api
    sid = await _session(client)
    api._hits.clear()
    monkeypatch.setattr(api, "settings", type(settings)(max_voice_per_window=2))
    codes = []
    for _ in range(3):
        r = await client.post("/transcribe", params={"session_id": sid}, content=_wav(1.0), headers={"content-type": "audio/wav"})
        codes.append(r.status_code)
    assert codes == [200, 200, 429]


# ---- the real model, once, when asked [NFR-16] [NFR-10] ----

@pytest.mark.skipif(os.getenv("WG_LIVE_VOICE") != "1", reason="set WG_LIVE_VOICE=1 to load the real model")
def test_live_model_on_the_cpu_writes_down_a_synthetic_clip(tmp_path):
    """[NFR-16] [FR-18] measured, not promised: a spoken requirement comes back with its nouns, in seconds."""
    wav = tmp_path / "clip.wav"
    subprocess.run(["espeak-ng", "-v", "en-us", "-s", "150", "-w", str(wav),
                    "We onboard about forty new suppliers a month and the finance team types the bank details into SAP."],
                   check=True)
    webm = tmp_path / "clip.webm"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "libopus", "-b:a", "32k", str(webm)], check=True)
    t = Transcriber(enabled=True)
    t0 = time.time(); t.load(); load_s = time.time() - t0
    assert t.ready, t.status()
    out = t.transcribe(webm.read_bytes())
    print(f"\nlive voice: load {load_s:.2f}s clip {out['seconds']}s took {out['took_s']}s lang {out['language']} :: {out['text']}")
    low = out["text"].lower()
    assert "suppliers" in low and "sap" in low and "bank details" in low
    assert out["took_s"] < 5.0


@pytest.mark.skipif(os.getenv("WG_LIVE_VOICE") != "1", reason="set WG_LIVE_VOICE=1 to load the real model")
def test_live_model_writes_down_french():
    """[NFR-16] [FR-18] [FR-24] French dictation: a neural French voice (Kokoro ff_siwis, 17 s, the supplier
    onboarding opener) comes back in French with its nouns; language detected, not pinned. The clip is
    tests/fixtures/fr_supplier_onboarding.webm. Proper nouns and jargon (Kbis) are the visitor's to correct."""
    t = Transcriber(enabled=True)
    t.load()
    assert t.ready, t.status()
    out = t.transcribe((ROOT / "tests" / "fixtures" / "fr_supplier_onboarding.webm").read_bytes())
    print(f"\nlive french: clip {out['seconds']}s took {out['took_s']}s lang {out['language']}({out['language_probability']}) :: {out['text']}")
    low = out["text"].lower()
    assert out["language"] == "fr" and out["language_probability"] > 0.9
    for words in ("nouveau fournisseur", "coordonnées bancaires", "certificat qualité", "deux jours", "quarantaine par mois", "fiche fournisseur"):
        assert words in low, words
    assert out["took_s"] < 5.0
