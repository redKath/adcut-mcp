"""Application service orchestrating footage analysis, ad generation, and EDL revisions."""

from __future__ import annotations

from collections.abc import Sequence
import json
import logging
import os
from pathlib import Path
import tempfile

from pydantic import TypeAdapter, ValidationError

from adcut_mcp.edl_store import EdlStore, apply_clip_swap, apply_clip_trim
from adcut_mcp.ffmpeg_render import VideoRenderer
from adcut_mcp.models import (
    AspectRatio,
    BrandStyle,
    ClipEdit,
    ClipTranscript,
    FootageSummary,
    ProjectEdl,
    RenderResult,
    ValidationBoundaryError,
)
from adcut_mcp.paths import list_video_files, resolve_video_file, resolve_within_root, validate_safe_stem
from adcut_mcp.transcribe import Transcriber

TRANSCRIPT_FILENAME = "transcripts.json"
_TRANSCRIPT_LIST_ADAPTER: TypeAdapter[list[ClipTranscript]] = TypeAdapter(list[ClipTranscript])

logger = logging.getLogger(__name__)


class AdcutService:
    """Explicitly injected orchestration layer for adcut-mcp tools."""
    
    def __init__(
        self,
        workspace_dir: Path,
        transcriber: Transcriber,
        renderer: VideoRenderer,
        edl_store: EdlStore,
    ) -> None:
        self._workspace_dir = workspace_dir.resolve()
        self._workspace_dir.mkdir(parents=True, exist_ok=True)
        self._outputs_dir = self._workspace_dir / "outputs"
        self._outputs_dir.mkdir(parents=True, exist_ok=True)
        self._transcriber = transcriber
        self._renderer = renderer
        self._edl_store = edl_store
    
    def analyze_footage(self, folder_path: str, language: str | None = None) -> FootageSummary:
        log = logger.getChild("AdcutService.analyze_footage")
        folder = resolve_within_root(self._workspace_dir, folder_path)
        video_files = list_video_files(folder)
        if not video_files:
            raise ValidationBoundaryError(f"No supported video clips found in {folder_path!r}")
        transcripts: list[ClipTranscript] = []
        with tempfile.TemporaryDirectory(prefix="adcut_audio_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for video_file in video_files:
                duration_sec = self._renderer.probe_duration(video_file)
                audio_file = tmp_dir / f"{video_file.stem}.mp3"
                self._renderer.extract_audio(video_file, audio_file)
                detected_lang, text, words = self._transcriber.transcribe(audio_file, language=language)
                transcripts.append(
                    ClipTranscript(
                        clip_name=video_file.name,
                        duration_sec=duration_sec,
                        language=detected_lang,
                        text=text,
                        words=words,
                    )
                )
        transcript_path = folder / TRANSCRIPT_FILENAME
        tmp_json = transcript_path.with_suffix(".tmp")
        serialized = json.dumps([item.model_dump(mode="json") for item in transcripts], indent=2)
        tmp_json.write_text(serialized, encoding="utf-8")
        os.replace(tmp_json, transcript_path)
        log.info("Analyzed footage", extra={"folder": str(folder), "clip_count": len(transcripts)})
        return FootageSummary(
            folder_path=str(folder),
            transcript_path=str(transcript_path),
            clips=tuple(transcripts),
        )
    
    def _load_folder_transcripts(self, folder: Path) -> dict[str, ClipTranscript]:
        transcript_path = folder / TRANSCRIPT_FILENAME
        if not transcript_path.is_file():
            return {}
        raw_text = transcript_path.read_text(encoding="utf-8")
        try:
            items = _TRANSCRIPT_LIST_ADAPTER.validate_json(raw_text)
        except ValidationError as err:
            raise ValidationBoundaryError(f"Corrupt transcript file at {transcript_path}: {err}") from err
        return {item.clip_name: item for item in items}
    
    def generate_ad_variant(
        self,
        folder_path: str,
        clip_order: Sequence[str],
        output_name: str,
        cut_pauses: bool = True,
        caption_text: str = "",
        aspect_ratio: str = "9:16",
        silence_threshold_sec: float = 0.4,
        brand: BrandStyle | None = None,
    ) -> RenderResult:
        folder = resolve_within_root(self._workspace_dir, folder_path)
        safe_output = validate_safe_stem(output_name, field_name="output_name")
        if not clip_order:
            raise ValidationBoundaryError("clip_order must include at least one clip filename")
        for clip_name in clip_order:
            resolve_video_file(folder, clip_name)
        try:
            ratio_enum = AspectRatio(aspect_ratio)
        except ValueError as err:
            raise ValidationBoundaryError(
                f"Unsupported aspect_ratio {aspect_ratio!r}; expected '9:16' or '4:5'"
            ) from err
        relative_folder = folder.relative_to(self._workspace_dir).as_posix() or "."
        try:
            edl = ProjectEdl(
                project_id=safe_output,
                source_folder=relative_folder,
                clips=tuple(ClipEdit(clip_name=name) for name in clip_order),
                cut_pauses=cut_pauses,
                silence_threshold_sec=silence_threshold_sec,
                caption_text=caption_text,
                aspect_ratio=ratio_enum,
                output_name=safe_output,
                brand=brand if brand is not None else BrandStyle(),
            )
        except ValidationError as err:
            raise ValidationBoundaryError(f"Invalid ad variant parameters: {err}") from err
        return self._persist_and_render(edl)
    
    def swap_clip(self, project_id: str, position: int, new_clip: str) -> RenderResult:
        edl = self._edl_store.load(project_id)
        folder = resolve_within_root(self._workspace_dir, edl.source_folder)
        resolve_video_file(folder, new_clip)
        updated_edl = apply_clip_swap(edl, position=position, new_clip=new_clip)
        return self._persist_and_render(updated_edl)
    
    def trim_clip(
        self,
        project_id: str,
        position: int,
        shorten_start_sec: float = 0.0,
        shorten_end_sec: float = 0.0,
    ) -> RenderResult:
        edl = self._edl_store.load(project_id)
        updated_edl = apply_clip_trim(
            edl,
            position=position,
            shorten_start_sec=shorten_start_sec,
            shorten_end_sec=shorten_end_sec,
        )
        return self._persist_and_render(updated_edl)
    
    def _persist_and_render(self, edl: ProjectEdl) -> RenderResult:
        folder = resolve_within_root(self._workspace_dir, edl.source_folder)
        transcripts = self._load_folder_transcripts(folder)
        edl_path = self._edl_store.save(edl)
        output_path = self._outputs_dir / f"{edl.output_name}.mp4"
        self._renderer.render_edl(edl, folder, transcripts, output_path)
        return RenderResult(
            project_id=edl.project_id,
            edl_path=str(edl_path),
            output_path=str(output_path),
            aspect_ratio=edl.aspect_ratio,
            clip_names=tuple(clip.clip_name for clip in edl.clips),
            cut_pauses=edl.cut_pauses,
        )
