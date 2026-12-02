"""OpenAI-compatible Whisper HTTP transcriber (defaults to Groq free tier) with bounded backoff."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
import os
from pathlib import Path
import random
import time
from typing import Any, Protocol

import httpx2
from pydantic import BaseModel, ConfigDict, Field

from adcut_mcp.models import TranscriptionError, WordSpan

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

logger = logging.getLogger(__name__)


def scrub_secret(message: str, secret: str) -> str:
    """Remove any occurrence of secret from a log or error message.
    
    >>> scrub_secret("Failed with key gsk_secret123", "gsk_secret123")
    'Failed with key [REDACTED]'
    """
    if not secret:
        return message
    return message.replace(secret, "[REDACTED]")


class Transcriber(Protocol):
    """Protocol for audio-to-word-timestamp transcription backends."""
    
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
    ) -> tuple[str, str, tuple[WordSpan, ...]]:
        """Return (detected_language, full_text, word_spans) for an audio file."""
        ...


class WhisperConfig(BaseModel):
    """Validated runtime settings for an OpenAI-compatible Whisper API."""
    
    model_config = ConfigDict(frozen=True)
    
    api_key: str = Field(min_length=1)
    base_url: str = Field(default=DEFAULT_GROQ_BASE_URL, min_length=1)
    model: str = Field(default=DEFAULT_WHISPER_MODEL, min_length=1)
    timeout_sec: float = Field(default=60.0, gt=0.0, le=300.0)
    max_attempts: int = Field(default=3, ge=1, le=5)
    base_backoff_sec: float = Field(default=0.5, gt=0.0, le=10.0)
    
    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> WhisperConfig:
        source = os.environ if env is None else env
        api_key = source.get("WHISPER_API_KEY", "").strip()
        if not api_key:
            raise TranscriptionError(
                "WHISPER_API_KEY environment variable is required (get a free Groq key at console.groq.com)"
            )
        base_url = source.get("WHISPER_BASE_URL", DEFAULT_GROQ_BASE_URL).strip() or DEFAULT_GROQ_BASE_URL
        model = source.get("WHISPER_MODEL", DEFAULT_WHISPER_MODEL).strip() or DEFAULT_WHISPER_MODEL
        return cls(api_key=api_key, base_url=base_url, model=model)


def parse_whisper_verbose_json(payload: Mapping[str, Any]) -> tuple[str, str, tuple[WordSpan, ...]]:
    """Parse a Whisper verbose_json response payload into typed word spans.
    
    >>> raw = {
    ...     "language": "nl",
    ...     "text": "Stop met scrollen",
    ...     "words": [
    ...         {"word": "Stop", "start": 0.0, "end": 0.3},
    ...         {"word": "met", "start": 0.35, "end": 0.55},
    ...     ],
    ... }
    >>> lang, text, words = parse_whisper_verbose_json(raw)
    >>> (lang, text, len(words), words[0].word)
    ('nl', 'Stop met scrollen', 2, 'Stop')
    """
    language = str(payload.get("language") or "unknown").strip() or "unknown"
    text = str(payload.get("text") or "").strip()
    raw_words = payload.get("words") or []
    spans: list[WordSpan] = []
    if isinstance(raw_words, list):
        for entry in raw_words:
            if not isinstance(entry, Mapping):
                continue
            word_text = str(entry.get("word") or "").strip()
            start_raw = entry.get("start")
            end_raw = entry.get("end")
            if not word_text or not isinstance(start_raw, (int, float)) or not isinstance(end_raw, (int, float)):
                continue
            start_val = max(0.0, float(start_raw))
            end_val = float(end_raw)
            if end_val > start_val:
                spans.append(WordSpan(word=word_text, start_sec=start_val, end_sec=end_val))
    return language, text, tuple(spans)


class WhisperHttpTranscriber:
    """Calls an OpenAI-compatible /audio/transcriptions endpoint with exponential backoff."""
    
    def __init__(
        self,
        config: WhisperConfig,
        client: httpx2.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn if jitter_fn is not None else (lambda: random.uniform(0.0, 0.25))
    
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
    ) -> tuple[str, str, tuple[WordSpan, ...]]:
        log = logger.getChild("WhisperHttpTranscriber.transcribe")
        if not audio_path.is_file():
            raise TranscriptionError(f"Audio file does not exist: {audio_path}")
        audio_bytes = audio_path.read_bytes()
        url = f"{self._config.base_url.rstrip('/')}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self._config.api_key}"}
        form_data: dict[str, str] = {
            "model": self._config.model,
            "response_format": "verbose_json",
            "timestamp_granularities[]": "word",
        }
        if language:
            form_data["language"] = language
        owns_client = self._client is None
        client = self._client if self._client is not None else httpx2.Client(timeout=self._config.timeout_sec, verify=True)
        try:
            for attempt in range(self._config.max_attempts):
                try:
                    response = client.post(
                        url,
                        headers=headers,
                        data=form_data,
                        files={"file": (audio_path.name, audio_bytes, "audio/mpeg")},
                    )
                except (httpx2.TimeoutException, httpx2.TransportError) as err:
                    safe_err = scrub_secret(str(err), self._config.api_key)
                    if attempt + 1 >= self._config.max_attempts:
                        raise TranscriptionError(
                            f"Whisper request failed after {self._config.max_attempts} attempts: {safe_err}"
                        ) from err
                    delay = self._config.base_backoff_sec * (2**attempt) + self._jitter_fn()
                    log.warning("Retrying Whisper request after transport error", extra={"attempt": attempt + 1, "delay_sec": round(delay, 3)})
                    self._sleep_fn(delay)
                    continue
                if response.status_code in RETRYABLE_STATUS_CODES:
                    if attempt + 1 >= self._config.max_attempts:
                        raise TranscriptionError(
                            f"Whisper API returned HTTP {response.status_code} after {self._config.max_attempts} attempts"
                        )
                    delay = self._config.base_backoff_sec * (2**attempt) + self._jitter_fn()
                    log.warning("Retrying Whisper request after retryable HTTP status", extra={"status_code": response.status_code, "attempt": attempt + 1})
                    self._sleep_fn(delay)
                    continue
                if response.status_code >= 400:
                    safe_body = scrub_secret(response.text[:300], self._config.api_key)
                    raise TranscriptionError(f"Whisper API error HTTP {response.status_code}: {safe_body}")
                try:
                    payload = response.json()
                except ValueError as err:
                    raise TranscriptionError("Whisper API returned invalid JSON") from err
                if not isinstance(payload, Mapping):
                    raise TranscriptionError("Whisper API returned unexpected JSON structure")
                return parse_whisper_verbose_json(payload)
            raise TranscriptionError("Whisper transcription exhausted all retry attempts")
        finally:
            if owns_client:
                client.close()
