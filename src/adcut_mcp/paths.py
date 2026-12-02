"""Fail-closed path validation confining all file operations to the configured workspace."""

from __future__ import annotations

from pathlib import Path
import re

from adcut_mcp.models import PathBoundaryError

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm"})
SAFE_STEM_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_safe_stem(name: str, field_name: str = "name") -> str:
    """Validate a filename stem free of path separators or traversal tokens.
    
    >>> validate_safe_stem("variant_hook_a")
    'variant_hook_a'
    >>> validate_safe_stem("../escape")
    Traceback (most recent call last):
        ...
    adcut_mcp.models.PathBoundaryError: Invalid name: '../escape'
    """
    if not SAFE_STEM_PATTERN.match(name):
        raise PathBoundaryError(f"Invalid {field_name}: {name!r}")
    return name


def resolve_within_root(root_dir: Path, raw_path: str) -> Path:
    """Resolve a relative or absolute path and fail closed if it escapes root_dir.
    
    >>> from pathlib import Path
    >>> base = Path.cwd()
    >>> resolve_within_root(base, "clips") == (base / "clips").resolve()
    True
    >>> resolve_within_root(base, "../outside")
    Traceback (most recent call last):
        ...
    adcut_mcp.models.PathBoundaryError: Path escapes workspace root: '../outside'
    """
    if not raw_path or "\x00" in raw_path:
        raise PathBoundaryError(f"Invalid path: {raw_path!r}")
    resolved_root = root_dir.resolve()
    candidate = Path(raw_path)
    resolved_target = (candidate if candidate.is_absolute() else resolved_root / candidate).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as err:
        raise PathBoundaryError(f"Path escapes workspace root: {raw_path!r}") from err
    return resolved_target


def resolve_video_file(folder: Path, clip_name: str) -> Path:
    """Resolve a video clip inside folder, rejecting traversal and unsupported extensions."""
    if "/" in clip_name or "\\" in clip_name or clip_name in {".", ".."}:
        raise PathBoundaryError(f"Clip name must be a plain filename: {clip_name!r}")
    target = resolve_within_root(folder, clip_name)
    if target.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise PathBoundaryError(f"Unsupported video extension for {clip_name!r}")
    if not target.is_file():
        raise PathBoundaryError(f"Clip file does not exist: {clip_name!r}")
    return target


def list_video_files(folder: Path) -> list[Path]:
    """Return sorted video files inside an existing folder."""
    if not folder.is_dir():
        raise PathBoundaryError(f"Footage folder does not exist: {folder}")
    return sorted(
        entry
        for entry in folder.iterdir()
        if entry.is_file() and entry.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS
    )
