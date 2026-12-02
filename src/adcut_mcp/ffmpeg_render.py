"""Parameterized FFmpeg and FFprobe command builders and video rendering pipeline."""

from __future__ import annotations

from collections.abc import Mapping
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Protocol

from adcut_mcp.captions import build_ass_subtitles, compute_speech_segments
from adcut_mcp.models import (
    AspectRatio,
    ClipEdit,
    ClipTranscript,
    ProjectEdl,
    RenderError,
    SpeechSegment,
)
from adcut_mcp.paths import resolve_video_file

logger = logging.getLogger(__name__)


def build_scale_crop_filter(aspect_ratio: AspectRatio) -> str:
    """Build an FFmpeg video filter that center-crops and scales to the target aspect ratio.
    
    >>> build_scale_crop_filter(AspectRatio.VERTICAL_9_16)
    'scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1'
    >>> build_scale_crop_filter(AspectRatio.FEED_4_5)
    'scale=1080:1350:force_original_aspect_ratio=increase,crop=1080:1350,setsar=1'
    """
    width, height = aspect_ratio.dimensions
    return f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1"


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for use inside an FFmpeg filtergraph single-quoted argument.
    
    >>> escape_ffmpeg_filter_path(Path("C:/work/sub's.ass"))
    "C\\\\:/work/sub\\\\'s.ass"
    """
    posix_path = path.as_posix()
    return posix_path.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def build_extract_audio_command(ffmpeg_bin: str, video_path: Path, audio_path: Path) -> list[str]:
    """Build a parameterized FFmpeg command extracting 16kHz mono MP3 audio for Whisper.
    
    >>> build_extract_audio_command("ffmpeg", Path("in.mp4"), Path("out.mp3"))
    ['ffmpeg', '-y', '-i', 'in.mp4', '-vn', '-ac', '1', '-ar', '16000', '-b:a', '48k', 'out.mp3']
    """
    return [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "48k",
        str(audio_path),
    ]


def build_segment_render_command(
    ffmpeg_bin: str,
    input_video: Path,
    segment: SpeechSegment,
    aspect_ratio: AspectRatio,
    output_segment: Path,
) -> list[str]:
    """Build a parameterized FFmpeg command that cuts and normalizes one speech segment."""
    duration = round(segment.end_sec - segment.start_sec, 4)
    return [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{segment.start_sec:.4f}",
        "-i",
        str(input_video),
        "-t",
        f"{duration:.4f}",
        "-vf",
        build_scale_crop_filter(aspect_ratio),
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(output_segment),
    ]


def build_burn_captions_command(
    ffmpeg_bin: str,
    input_video: Path,
    ass_path: Path,
    output_video: Path,
) -> list[str]:
    """Build a parameterized FFmpeg command that burns an ASS subtitle file onto a video."""
    escaped_ass = escape_ffmpeg_filter_path(ass_path)
    return [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_video),
        "-vf",
        f"ass='{escaped_ass}'",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(output_video),
    ]


def resolve_clip_segments(
    clip_edit: ClipEdit,
    duration_sec: float,
    transcript: ClipTranscript | None,
    cut_pauses: bool,
    silence_threshold_sec: float,
) -> list[SpeechSegment]:
    """Compute final speech segments for a clip after applying trim offsets and pause cutting.
    
    >>> edit = ClipEdit(clip_name="demo.mp4", trim_start_sec=0.5, trim_end_sec=1.0)
    >>> [(s.start_sec, s.end_sec) for s in resolve_clip_segments(edit, 6.0, None, False, 0.4)]
    [(0.5, 5.0)]
    """
    window_start = clip_edit.trim_start_sec
    window_end = round(duration_sec - clip_edit.trim_end_sec, 4)
    if window_end <= window_start:
        raise RenderError(
            f"Trim offsets leave no playable video for {clip_edit.clip_name!r} "
            f"(duration={duration_sec:.2f}s, trim_start={window_start:.2f}s, trim_end={clip_edit.trim_end_sec:.2f}s)"
        )
    if not cut_pauses or transcript is None or not transcript.words:
        return [SpeechSegment(start_sec=window_start, end_sec=window_end)]
    raw_segments = compute_speech_segments(
        transcript.words,
        silence_threshold_sec=silence_threshold_sec,
        max_duration_sec=window_end,
    )
    clipped: list[SpeechSegment] = []
    for seg in raw_segments:
        clamped_start = round(max(window_start, seg.start_sec), 4)
        clamped_end = round(min(window_end, seg.end_sec), 4)
        if clamped_end > clamped_start:
            clipped.append(SpeechSegment(start_sec=clamped_start, end_sec=clamped_end))
    return clipped if clipped else [SpeechSegment(start_sec=window_start, end_sec=window_end)]


class VideoRenderer(Protocol):
    """Protocol for probing, extracting audio, and rendering a ProjectEdl."""
    
    def probe_duration(self, video_path: Path) -> float:
        ...
    
    def extract_audio(self, video_path: Path, output_audio_path: Path) -> Path:
        ...
    
    def render_edl(
        self,
        edl: ProjectEdl,
        source_folder: Path,
        transcripts: Mapping[str, ClipTranscript],
        output_path: Path,
    ) -> Path:
        ...


class FfmpegRenderer:
    """Executes parameterized FFmpeg and FFprobe subprocesses without shell interpolation."""
    
    def __init__(
        self,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        timeout_sec: float = 180.0,
    ) -> None:
        self._ffmpeg_bin = ffmpeg_bin
        self._ffprobe_bin = ffprobe_bin
        self._timeout_sec = timeout_sec
    
    def _run(self, command: list[str], step_name: str) -> subprocess.CompletedProcess[str]:
        log = logger.getChild("FfmpegRenderer._run")
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                shell=False,
                timeout=self._timeout_sec,
            )
        except FileNotFoundError as err:
            raise RenderError(f"Required binary not found on PATH: {command[0]!r}") from err
        except subprocess.TimeoutExpired as err:
            raise RenderError(f"{step_name} timed out after {self._timeout_sec}s") from err
        except OSError as err:
            raise RenderError(f"{step_name} failed to start: {err}") from err
        if result.returncode != 0:
            stderr_tail = (result.stderr or "").strip()[-400:]
            log.error("FFmpeg step failed", extra={"step": step_name, "returncode": result.returncode})
            raise RenderError(f"{step_name} failed (exit {result.returncode}): {stderr_tail}")
        return result
    
    def probe_duration(self, video_path: Path) -> float:
        command = [
            self._ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
        result = self._run(command, step_name="ffprobe_duration")
        try:
            duration = float(result.stdout.strip())
        except ValueError as err:
            raise RenderError(f"Could not parse duration from ffprobe output: {result.stdout!r}") from err
        if duration <= 0:
            raise RenderError(f"Invalid non-positive video duration: {duration}")
        return round(duration, 4)
    
    def extract_audio(self, video_path: Path, output_audio_path: Path) -> Path:
        command = build_extract_audio_command(self._ffmpeg_bin, video_path, output_audio_path)
        self._run(command, step_name="extract_audio")
        return output_audio_path
    
    def render_edl(
        self,
        edl: ProjectEdl,
        source_folder: Path,
        transcripts: Mapping[str, ClipTranscript],
        output_path: Path,
    ) -> Path:
        log = logger.getChild("FfmpegRenderer.render_edl")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="adcut_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            segment_paths: list[Path] = []
            total_duration_sec = 0.0
            for clip_idx, clip_edit in enumerate(edl.clips):
                clip_path = resolve_video_file(source_folder, clip_edit.clip_name)
                transcript = transcripts.get(clip_edit.clip_name)
                duration_sec = transcript.duration_sec if transcript is not None else self.probe_duration(clip_path)
                segments = resolve_clip_segments(
                    clip_edit=clip_edit,
                    duration_sec=duration_sec,
                    transcript=transcript,
                    cut_pauses=edl.cut_pauses,
                    silence_threshold_sec=edl.silence_threshold_sec,
                )
                for seg_idx, segment in enumerate(segments):
                    seg_file = tmp_dir / f"seg_{clip_idx:03d}_{seg_idx:03d}.mp4"
                    cmd = build_segment_render_command(
                        self._ffmpeg_bin,
                        clip_path,
                        segment,
                        edl.aspect_ratio,
                        seg_file,
                    )
                    self._run(cmd, step_name=f"render_segment_{clip_idx}_{seg_idx}")
                    segment_paths.append(seg_file)
                    total_duration_sec += segment.duration_sec
            concat_list_path = tmp_dir / "concat_list.txt"
            concat_lines = [
                f"file '{seg.as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                for seg in segment_paths
            ]
            concat_list_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
            stitched_path = tmp_dir / "stitched.mp4"
            concat_cmd = [
                self._ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list_path),
                "-c",
                "copy",
                str(stitched_path),
            ]
            self._run(concat_cmd, step_name="concat_segments")
            if edl.caption_text.strip():
                ass_path = tmp_dir / "captions.ass"
                ass_content = build_ass_subtitles(
                    caption_text=edl.caption_text,
                    total_duration_sec=max(0.1, total_duration_sec),
                    aspect_ratio=edl.aspect_ratio,
                    brand=edl.brand,
                )
                ass_path.write_text(ass_content, encoding="utf-8")
                burn_cmd = build_burn_captions_command(
                    self._ffmpeg_bin,
                    stitched_path,
                    ass_path,
                    output_path,
                )
                self._run(burn_cmd, step_name="burn_captions")
            else:
                shutil.copy2(stitched_path, output_path)
        log.info("Rendered variant", extra={"project_id": edl.project_id, "output_path": str(output_path)})
        return output_path
