"""Immutable Edit Decision List (EDL) transforms and atomic JSON persistence."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from pydantic import ValidationError

from adcut_mcp.models import (
    ClipEdit,
    EdlNotFoundError,
    ProjectEdl,
    ValidationBoundaryError,
)
from adcut_mcp.paths import validate_safe_stem

logger = logging.getLogger(__name__)


def apply_clip_swap(edl: ProjectEdl, position: int, new_clip: str) -> ProjectEdl:
    """Return a new ProjectEdl with the clip at zero-based position replaced by new_clip.
    
    >>> base = ProjectEdl(
    ...     project_id="demo_v1",
    ...     source_folder="raw_clips",
    ...     clips=(ClipEdit(clip_name="hook_a.mp4"), ClipEdit(clip_name="demo.mp4")),
    ...     output_name="variant_1",
    ... )
    >>> updated = apply_clip_swap(base, 0, "hook_b.mp4")
    >>> [c.clip_name for c in updated.clips]
    ['hook_b.mp4', 'demo.mp4']
    """
    if position < 0 or position >= len(edl.clips):
        raise ValidationBoundaryError(
            f"position {position} out of range for {len(edl.clips)} clips"
        )
    if not new_clip.strip():
        raise ValidationBoundaryError("new_clip must be non-empty")
    updated_clips = list(edl.clips)
    updated_clips[position] = ClipEdit(clip_name=new_clip)
    return edl.model_copy(update={"clips": tuple(updated_clips)})


def apply_clip_trim(
    edl: ProjectEdl,
    position: int,
    shorten_start_sec: float = 0.0,
    shorten_end_sec: float = 0.0,
) -> ProjectEdl:
    """Return a new ProjectEdl with additional start/end trim applied to the clip at position.
    
    >>> base = ProjectEdl(
    ...     project_id="demo_v1",
    ...     source_folder="raw_clips",
    ...     clips=(ClipEdit(clip_name="hook_a.mp4"), ClipEdit(clip_name="demo.mp4")),
    ...     output_name="variant_1",
    ... )
    >>> updated = apply_clip_trim(base, 1, shorten_end_sec=2.0)
    >>> updated.clips[1].trim_end_sec
    2.0
    """
    if position < 0 or position >= len(edl.clips):
        raise ValidationBoundaryError(
            f"position {position} out of range for {len(edl.clips)} clips"
        )
    if shorten_start_sec < 0 or shorten_end_sec < 0:
        raise ValidationBoundaryError("trim values must be non-negative")
    if shorten_start_sec == 0 and shorten_end_sec == 0:
        raise ValidationBoundaryError("at least one trim offset must be greater than 0")
    existing = edl.clips[position]
    updated_clip = ClipEdit(
        clip_name=existing.clip_name,
        trim_start_sec=round(existing.trim_start_sec + shorten_start_sec, 4),
        trim_end_sec=round(existing.trim_end_sec + shorten_end_sec, 4),
    )
    updated_clips = list(edl.clips)
    updated_clips[position] = updated_clip
    return edl.model_copy(update={"clips": tuple(updated_clips)})


class EdlStore:
    """Persists and loads ProjectEdl JSON files inside a dedicated directory."""
    
    def __init__(self, projects_dir: Path) -> None:
        self._projects_dir = projects_dir.resolve()
        self._projects_dir.mkdir(parents=True, exist_ok=True)
    
    def path_for(self, project_id: str) -> Path:
        safe_id = validate_safe_stem(project_id, field_name="project_id")
        return self._projects_dir / f"{safe_id}.edl.json"
    
    def save(self, edl: ProjectEdl) -> Path:
        log = logger.getChild("EdlStore.save")
        target = self.path_for(edl.project_id)
        tmp_path = target.with_suffix(".tmp")
        tmp_path.write_text(edl.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, target)
        log.info("Saved EDL", extra={"project_id": edl.project_id, "path": str(target)})
        return target
    
    def load(self, project_id: str) -> ProjectEdl:
        target = self.path_for(project_id)
        if not target.is_file():
            raise EdlNotFoundError(f"Project EDL not found: {project_id!r}")
        raw_text = target.read_text(encoding="utf-8")
        try:
            return ProjectEdl.model_validate_json(raw_text)
        except ValidationError as err:
            raise ValidationBoundaryError(f"Corrupt EDL for {project_id!r}: {err}") from err
