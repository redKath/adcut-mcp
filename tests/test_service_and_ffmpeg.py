"""End-to-end service and real FFmpeg rendering tests using synthetic video clips."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from adcut_mcp.edl_store import EdlStore
from adcut_mcp.ffmpeg_render import FfmpegRenderer, resolve_clip_segments
from adcut_mcp.models import AspectRatio, ClipEdit, RenderError, ValidationBoundaryError, WordSpan
from adcut_mcp.service import AdcutService


class StubTranscriber:
    """Deterministic local transcriber for offline end-to-end tests."""
    
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
    ) -> tuple[str, str, tuple[WordSpan, ...]]:
        words = (
            WordSpan(word="Stop", start_sec=0.1, end_sec=0.4),
            WordSpan(word="nu", start_sec=0.45, end_sec=0.7),
            WordSpan(word="Kijk", start_sec=1.4, end_sec=1.8),
        )
        return (language or "nl", "Stop nu Kijk", words)


def _create_synthetic_clip(output_path: Path, duration_sec: int = 2, color: str = "blue") -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=360x640:r=30:d={duration_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, shell=False)
    assert result.returncode == 0, result.stderr


def test_resolve_clip_segments_raises_when_trim_exceeds_duration() -> None:
    edit = ClipEdit(clip_name="demo.mp4", trim_start_sec=2.0, trim_end_sec=2.0)
    with pytest.raises(RenderError):
        resolve_clip_segments(edit, duration_sec=3.0, transcript=None, cut_pauses=False, silence_threshold_sec=0.4)


def test_ffmpeg_renderer_raises_on_missing_binary(tmp_path: Path) -> None:
    renderer = FfmpegRenderer(ffmpeg_bin="nonexistent_ffmpeg_bin", ffprobe_bin="nonexistent_ffprobe_bin")
    with pytest.raises(RenderError):
        renderer.probe_duration(tmp_path / "any.mp4")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_end_to_end_analyze_generate_swap_and_trim(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_clips"
    raw_dir.mkdir()
    _create_synthetic_clip(raw_dir / "hook_a.mp4", duration_sec=2, color="blue")
    _create_synthetic_clip(raw_dir / "hook_b.mp4", duration_sec=2, color="red")
    _create_synthetic_clip(raw_dir / "demo.mp4", duration_sec=3, color="green")
    
    renderer = FfmpegRenderer()
    service = AdcutService(
        workspace_dir=tmp_path,
        transcriber=StubTranscriber(),
        renderer=renderer,
        edl_store=EdlStore(tmp_path / "projects"),
    )
    
    summary = service.analyze_footage("raw_clips", language="nl")
    assert len(summary.clips) == 3
    assert (raw_dir / "transcripts.json").is_file()
    
    v1 = service.generate_ad_variant(
        folder_path="raw_clips",
        clip_order=["hook_a.mp4", "demo.mp4"],
        output_name="variant_1",
        cut_pauses=True,
        caption_text="Stop met scrollen! Probeer dit vandaag.",
        aspect_ratio="9:16",
    )
    output_file = Path(v1.output_path)
    assert output_file.is_file()
    assert output_file.stat().st_size > 0
    assert v1.aspect_ratio is AspectRatio.VERTICAL_9_16
    
    swapped = service.swap_clip(project_id="variant_1", position=0, new_clip="hook_b.mp4")
    assert swapped.clip_names == ("hook_b.mp4", "demo.mp4")
    assert Path(swapped.output_path).is_file()
    
    trimmed = service.trim_clip(project_id="variant_1", position=1, shorten_end_sec=0.5)
    assert Path(trimmed.output_path).is_file()
    assert renderer.probe_duration(Path(trimmed.output_path)) > 0.5
    
    with pytest.raises(ValidationBoundaryError):
        service.generate_ad_variant(
            folder_path="raw_clips",
            clip_order=["hook_a.mp4"],
            output_name="bad_ratio",
            aspect_ratio="16:9",
        )
