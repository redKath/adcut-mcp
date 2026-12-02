"""Tests for WhisperHttpTranscriber retry backoff, parsing, and secret scrubbing."""

from __future__ import annotations

from pathlib import Path

import httpx2
import pytest

from adcut_mcp.models import TranscriptionError
from adcut_mcp.transcribe import WhisperConfig, WhisperHttpTranscriber


def _config(max_attempts: int = 3) -> WhisperConfig:
    return WhisperConfig(
        api_key="gsk_super_secret_token",
        base_url="https://api.groq.com/openai/v1",
        model="whisper-large-v3-turbo",
        max_attempts=max_attempts,
        base_backoff_sec=0.5,
    )


def test_whisper_config_from_env_requires_api_key() -> None:
    with pytest.raises(TranscriptionError):
        WhisperConfig.from_env({})
    cfg = WhisperConfig.from_env({"WHISPER_API_KEY": "gsk_test_123"})
    assert cfg.base_url == "https://api.groq.com/openai/v1"
    assert cfg.model == "whisper-large-v3-turbo"


def test_transcriber_retries_429_with_exponential_backoff_then_succeeds(tmp_path: Path) -> None:
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"ID3fake")
    attempts = 0
    recorded_delays: list[float] = []
    
    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx2.Response(429, text="rate limited")
        return httpx2.Response(
            200,
            json={
                "language": "nl",
                "text": "Stop met scrollen",
                "words": [
                    {"word": "Stop", "start": 0.1, "end": 0.4},
                    {"word": "met", "start": 0.45, "end": 0.65},
                ],
            },
        )
    
    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transcriber = WhisperHttpTranscriber(
        config=_config(max_attempts=3),
        client=client,
        sleep_fn=recorded_delays.append,
        jitter_fn=lambda: 0.1,
    )
    lang, text, words = transcriber.transcribe(audio_file, language="nl")
    assert lang == "nl"
    assert text == "Stop met scrollen"
    assert len(words) == 2
    assert recorded_delays == [0.6]


def test_transcriber_scrubs_secret_on_http_error_and_exhausted_retries(tmp_path: Path) -> None:
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"ID3fake")
    
    def bad_request_handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, text="Invalid key gsk_super_secret_token")
    
    client = httpx2.Client(transport=httpx2.MockTransport(bad_request_handler))
    transcriber = WhisperHttpTranscriber(config=_config(), client=client, sleep_fn=lambda _: None)
    with pytest.raises(TranscriptionError) as exc_info:
        transcriber.transcribe(audio_file)
    assert "gsk_super_secret_token" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_transcriber_raises_on_missing_file_and_invalid_json(tmp_path: Path) -> None:
    def invalid_json_handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text="not-json")
    
    client = httpx2.Client(transport=httpx2.MockTransport(invalid_json_handler))
    transcriber = WhisperHttpTranscriber(config=_config(max_attempts=1), client=client, sleep_fn=lambda _: None)
    with pytest.raises(TranscriptionError):
        transcriber.transcribe(tmp_path / "missing.mp3")
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"ID3fake")
    with pytest.raises(TranscriptionError):
        transcriber.transcribe(audio_file)
