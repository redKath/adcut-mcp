"""Tests for caption generation, silence cutting, and EDL store operations."""

from __future__ import annotations

from pathlib import Path

import pytest

from adcut_mcp.captions import (
    build_ass_subtitles,
    compute_speech_segments,
    format_ass_timestamp,
    split_caption_chunks,
)
from adcut_mcp.edl_store import EdlStore, apply_clip_swap, apply_clip_trim
from adcut_mcp.models import (
    AspectRatio,
    ClipEdit,
    EdlNotFoundError,
    ProjectEdl,
    ValidationBoundaryError,
    WordSpan,
)


def _sample_edl() -> ProjectEdl:
    return ProjectEdl(
        project_id="variant_1",
        source_folder="raw_clips",
        clips=(
            ClipEdit(clip_name="hook_a.mp4"),
            ClipEdit(clip_name="demo.mp4"),
        ),
        output_name="variant_1",
        caption_text="Stop met scrollen! Bekijk dit resultaat.",
    )


def test_format_ass_timestamp_rejects_negative() -> None:
    with pytest.raises(ValidationBoundaryError):
        format_ass_timestamp(-0.1)


def test_compute_speech_segments_cuts_long_pauses_and_validates_args() -> None:
    words = [
        WordSpan(word="Stop", start_sec=0.5, end_sec=0.8),
        WordSpan(word="nu", start_sec=0.9, end_sec=1.1),
        WordSpan(word="Kijk", start_sec=2.0, end_sec=2.4),
    ]
    segments = compute_speech_segments(words, silence_threshold_sec=0.4, pad_sec=0.05, max_duration_sec=2.42)
    assert [(s.start_sec, s.end_sec) for s in segments] == [(0.45, 1.15), (1.95, 2.42)]
    assert compute_speech_segments([]) == []
    with pytest.raises(ValidationBoundaryError):
        compute_speech_segments(words, silence_threshold_sec=0.0)
    with pytest.raises(ValidationBoundaryError):
        compute_speech_segments(words, pad_sec=-0.1)


def test_split_caption_chunks_and_build_ass_subtitles() -> None:
    with pytest.raises(ValidationBoundaryError):
        split_caption_chunks("hello", max_chars=4)
    with pytest.raises(ValidationBoundaryError):
        build_ass_subtitles("Hallo", total_duration_sec=0.0)
    ass = build_ass_subtitles("Stop met scrollen! Probeer dit vandaag.", 6.0, aspect_ratio=AspectRatio.FEED_4_5)
    assert "PlayResX: 1080" in ass
    assert "PlayResY: 1350" in ass
    assert ass.count("Dialogue: ") == 2


def test_apply_clip_swap_and_trim_error_paths() -> None:
    edl = _sample_edl()
    swapped = apply_clip_swap(edl, 0, "hook_b.mp4")
    assert swapped.clips[0].clip_name == "hook_b.mp4"
    assert edl.clips[0].clip_name == "hook_a.mp4"
    with pytest.raises(ValidationBoundaryError):
        apply_clip_swap(edl, 5, "hook_b.mp4")
    with pytest.raises(ValidationBoundaryError):
        apply_clip_swap(edl, 0, "   ")
    trimmed = apply_clip_trim(edl, 1, shorten_end_sec=2.0)
    assert trimmed.clips[1].trim_end_sec == 2.0
    with pytest.raises(ValidationBoundaryError):
        apply_clip_trim(edl, -1, shorten_end_sec=1.0)
    with pytest.raises(ValidationBoundaryError):
        apply_clip_trim(edl, 1, shorten_end_sec=0.0)
    with pytest.raises(ValidationBoundaryError):
        apply_clip_trim(edl, 1, shorten_start_sec=-1.0)


def test_edl_store_save_load_and_error_paths(tmp_path: Path) -> None:
    store = EdlStore(tmp_path / "projects")
    edl = _sample_edl()
    saved_path = store.save(edl)
    assert saved_path.is_file()
    loaded = store.load("variant_1")
    assert loaded == edl
    with pytest.raises(EdlNotFoundError):
        store.load("does_not_exist")
    corrupt_path = store.path_for("corrupt_id")
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValidationBoundaryError):
        store.load("corrupt_id")
