"""Voice dictation: the visitor speaks, the words are written down on this box. [FR-18] [NFR-16]

The browser records a clip and posts the bytes; this module decodes them,
runs faster-whisper, and hands the words back to the visitor's text box. The
words become part of the record only when the visitor sends them, so a
misheard word is corrected by the person before it can become a quote (FR-08
rests on verbatim words).

On the CPU by decision: Travis, 6 September 2026, "we can use CPU for voice
transcription, and the qwen model for generating responses". The 4090 is the
Qwen server's and is full. The procedure is the one already built in
~/live-transcribe: faster-whisper, int8, a fixed thread count. Measured on
this box before wiring (scratch bench, `small`, 8 threads): a 14 s clip in
about one second, English verbatim; `base` misread the language, so `small`
is the floor.

No third party is called. The audio bytes are transcribed and dropped; they
are not written anywhere.
"""
from __future__ import annotations

import io
import logging
import os
import threading
import time
from typing import Dict, Optional

from .config import settings

log = logging.getLogger("wg.voice")


class VoiceUnavailable(RuntimeError):
    """The speech model is not loaded (disabled, still loading, or failed)."""


class ClipRejected(ValueError):
    """The clip cannot be used: undecodable, empty, or over the length cap."""


class Transcriber:
    """One model, loaded once in the background, transcriptions serialised. [NFR-16]"""

    SAMPLE_RATE = 16000

    def __init__(self, model: str = settings.voice_model, device: str = settings.voice_device,
                 compute: str = settings.voice_compute, threads: int = settings.voice_threads,
                 language: str = settings.voice_language, max_seconds: int = settings.voice_max_seconds,
                 enabled: bool = settings.voice_enabled) -> None:
        self.model_name, self.device, self.compute, self.threads = model, device, compute, threads
        self.language = language or None
        self.max_seconds = max_seconds
        self.enabled = enabled
        self._model = None
        self._error: Optional[str] = None
        self._loading = False
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()

    # ---- lifecycle ----
    def load(self) -> None:
        """Blocking load. Errors are kept, not raised: the conversation must not depend on voice."""
        with self._load_lock:
            if self._model is not None or not self.enabled:
                return
            self._loading = True
            os.environ.setdefault("HF_HOME", settings.hf_home)   # the estate's shared model cache
            t0 = time.time()
            try:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute,
                                           cpu_threads=self.threads)
                self._error = None
                log.info("voice model %s loaded on %s %s in %.2fs", self.model_name, self.device, self.compute,
                         time.time() - t0)
            except Exception as e:  # noqa: BLE001
                self._error = f"{type(e).__name__}: {e}"
                log.error("voice model %s failed to load: %s", self.model_name, self._error)
            finally:
                self._loading = False

    def start_loading(self) -> None:
        if self.enabled and self._model is None and not self._loading:
            threading.Thread(target=self.load, name="wg-voice-load", daemon=True).start()

    @property
    def ready(self) -> bool:
        return self.enabled and self._model is not None

    def status(self) -> Dict:
        """[FR-15] what health reports."""
        return {"enabled": self.enabled, "ready": self.ready, "loading": self._loading,
                "model": self.model_name, "device": self.device, "compute": self.compute,
                "max_seconds": self.max_seconds, "error": self._error}

    # ---- the work ----
    def decode(self, raw: bytes):
        """Bytes in any container the browser records (webm/opus, ogg/opus, mp4/aac) to 16 kHz mono float32."""
        if not raw:
            raise ClipRejected("empty")
        from faster_whisper import decode_audio
        try:
            audio = decode_audio(io.BytesIO(raw), sampling_rate=self.SAMPLE_RATE)
        except Exception as e:  # noqa: BLE001
            raise ClipRejected("undecodable") from e
        seconds = len(audio) / self.SAMPLE_RATE
        if seconds > self.max_seconds:
            raise ClipRejected(f"longer than {self.max_seconds} seconds")
        return audio, seconds

    def transcribe(self, raw: bytes) -> Dict:
        """[FR-18] the words, the detected language, and the cost; nothing is kept."""
        if not self.ready:
            raise VoiceUnavailable(self._error or ("loading" if self._loading else "disabled"))
        audio, seconds = self.decode(raw)
        t0 = time.time()
        with self._lock:
            segments, info = self._model.transcribe(
                audio, language=self.language, beam_size=5, vad_filter=True,
                condition_on_previous_text=False)
            text = " ".join(seg.text.strip() for seg in segments).strip()
        took = time.time() - t0
        log.info("voice clip %.1fs transcribed in %.2fs lang=%s(%.2f) words=%d",
                 seconds, took, info.language, info.language_probability, len(text.split()))
        return {"text": text, "language": info.language, "language_probability": round(float(info.language_probability), 3),
                "seconds": round(seconds, 1), "took_s": round(took, 2)}


transcriber = Transcriber()
