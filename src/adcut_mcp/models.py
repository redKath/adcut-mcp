"""Domain models, invariants, and typed exception hierarchy for adcut-mcp."""

from __future__ import annotations

from enum import StrEnum
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SAFE_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ASS_COLOR_PATTERN = re.compile(r"^&H[0-9A-Fa-f]{8}$")


class AdcutError(Exception):
    """Base error raised across adcut-mcp domain boundaries."""


class PathBoundaryError(AdcutError):
    """Raised when a path escapes the allowed workspace or uses a disallowed file type."""


class ValidationBoundaryError(AdcutError):
    """Raised when input or persisted data violates domain invariants."""


class EdlNotFoundError(AdcutError):
    """Raised when a requested project EDL does not exist."""


class TranscriptionError(AdcutError):
    """Raised when audio extraction or Whisper transcription fails."""


class RenderError(AdcutError):
    """Raised when FFmpeg or FFprobe fails during video inspection or rendering."""


class AspectRatio(StrEnum):
    """Supported short-form ad output aspect ratios."""
    
    VERTICAL_9_16 = "9:16"
    FEED_4_5 = "4:5"
    
    @property
    def dimensions(self) -> tuple[int, int]:
        """Return (width, height) in pixels for the aspect ratio."""
        if self is AspectRatio.VERTICAL_9_16:
            return (1080, 1920)
        return (1080, 1350)


class WordSpan(BaseModel):
    """Single transcribed word with start and end timestamps in seconds."""
    
    model_config = ConfigDict(frozen=True)
    
    word: str = Field(min_length=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    
    @model_validator(mode="after")
    def validate_time_order(self) -> WordSpan:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be strictly greater than start_sec")
        return self


class SpeechSegment(BaseModel):
    """Contiguous speech interval to keep when removing dead-air pauses."""
    
    model_config = ConfigDict(frozen=True)
    
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    
    @model_validator(mode="after")
    def validate_time_order(self) -> SpeechSegment:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be strictly greater than start_sec")
        return self
    
    @property
    def duration_sec(self) -> float:
        return round(self.end_sec - self.start_sec, 4)


class ClipTranscript(BaseModel):
    """Saved transcription and duration metadata for one raw video clip."""
    
    model_config = ConfigDict(frozen=True)
    
    clip_name: str = Field(min_length=1)
    duration_sec: float = Field(gt=0.0)
    language: str = Field(default="unknown", min_length=1)
    text: str
    words: tuple[WordSpan, ...] = ()


class BrandStyle(BaseModel):
    """Reusable brand caption styling in ASS format."""
    
    model_config = ConfigDict(frozen=True)
    
    font_name: str = Field(default="Arial", min_length=1, max_length=64)
    font_size: int = Field(default=64, ge=16, le=160)
    primary_color_ass: str = Field(default="&H00FFFFFF")
    outline_color_ass: str = Field(default="&H00000000")
    outline_width: int = Field(default=4, ge=0, le=16)
    margin_v: int = Field(default=220, ge=20, le=800)
    
    @field_validator("primary_color_ass", "outline_color_ass")
    @classmethod
    def validate_ass_color(cls, value: str) -> str:
        if not ASS_COLOR_PATTERN.match(value):
            raise ValueError("ASS color must match &H followed by 8 hex digits")
        return value


class ClipEdit(BaseModel):
    """Reference to one clip in an Edit Decision List with optional trim offsets."""
    
    model_config = ConfigDict(frozen=True)
    
    clip_name: str = Field(min_length=1)
    trim_start_sec: float = Field(default=0.0, ge=0.0)
    trim_end_sec: float = Field(default=0.0, ge=0.0)


class ProjectEdl(BaseModel):
    """Immutable Edit Decision List persisted as JSON for fast conversational revisions."""
    
    model_config = ConfigDict(frozen=True)
    
    project_id: str
    source_folder: str = Field(min_length=1)
    clips: tuple[ClipEdit, ...] = Field(min_length=1)
    cut_pauses: bool = True
    silence_threshold_sec: float = Field(default=0.4, gt=0.0, le=5.0)
    caption_text: str = ""
    aspect_ratio: AspectRatio = AspectRatio.VERTICAL_9_16
    output_name: str
    brand: BrandStyle = Field(default_factory=BrandStyle)
    
    @field_validator("project_id", "output_name")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not SAFE_IDENTIFIER_PATTERN.match(value):
            raise ValueError("Identifier must be 1-64 chars of letters, digits, '_' or '-'")
        return value


class FootageSummary(BaseModel):
    """Summary returned to Claude after analyzing a folder of raw clips."""
    
    model_config = ConfigDict(frozen=True)
    
    folder_path: str
    transcript_path: str
    clips: tuple[ClipTranscript, ...]


class RenderResult(BaseModel):
    """Result returned to Claude after generating or revising an ad variant."""
    
    model_config = ConfigDict(frozen=True)
    
    project_id: str
    edl_path: str
    output_path: str
    aspect_ratio: AspectRatio
    clip_names: tuple[str, ...]
    cut_pauses: bool
