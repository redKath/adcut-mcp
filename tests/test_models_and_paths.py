"""Tests for domain model invariants and fail-closed path confinement."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError
import pytest

from adcut_mcp.models import AspectRatio, BrandStyle, PathBoundaryError, SpeechSegment, WordSpan
from adcut_mcp.paths import list_video_files, resolve_video_file, resolve_within_root, validate_safe_stem


def test_aspect_ratio_dimensions() -> None:
    assert AspectRatio.VERTICAL_9_16.dimensions == (1080, 1920)
    assert AspectRatio.FEED_4_5.dimensions == (1080, 1350)


def test_word_span_rejects_inverted_timestamps() -> None:
    with pytest.raises(ValidationError):
        WordSpan(word="hallo", start_sec=1.5, end_sec=1.2)


def test_speech_segment_rejects_zero_duration() -> None:
    with pytest.raises(ValidationError):
        SpeechSegment(start_sec=2.0, end_sec=2.0)


def test_brand_style_rejects_invalid_ass_color() -> None:
    with pytest.raises(ValidationError):
        BrandStyle(primary_color_ass="#FFFFFF")


def test_validate_safe_stem_rejects_traversal() -> None:
    with pytest.raises(PathBoundaryError):
        validate_safe_stem("../secret")
    with pytest.raises(PathBoundaryError):
        validate_safe_stem("a/b")


def test_resolve_within_root_blocks_escape(tmp_path: Path) -> None:
    with pytest.raises(PathBoundaryError):
        resolve_within_root(tmp_path, "../outside")
    with pytest.raises(PathBoundaryError):
        resolve_within_root(tmp_path, "")


def test_resolve_video_file_enforces_extension_and_existence(tmp_path: Path) -> None:
    valid_clip = tmp_path / "hook_a.mp4"
    valid_clip.write_bytes(b"mp4")
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    assert resolve_video_file(tmp_path, "hook_a.mp4") == valid_clip.resolve()
    with pytest.raises(PathBoundaryError):
        resolve_video_file(tmp_path, "notes.txt")
    with pytest.raises(PathBoundaryError):
        resolve_video_file(tmp_path, "missing.mp4")
    with pytest.raises(PathBoundaryError):
        resolve_video_file(tmp_path, "sub/hook_a.mp4")


def test_list_video_files_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b.mp4").write_bytes(b"1")
    (tmp_path / "a.mov").write_bytes(b"2")
    (tmp_path / "readme.txt").write_text("ignore", encoding="utf-8")
    found = list_video_files(tmp_path)
    assert [p.name for p in found] == ["a.mov", "b.mp4"]
    with pytest.raises(PathBoundaryError):
        list_video_files(tmp_path / "nonexistent")
