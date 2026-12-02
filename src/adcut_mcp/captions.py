"""Pure functions for pause detection, speech segment merging, and ASS caption generation."""

from __future__ import annotations

from collections.abc import Sequence

from adcut_mcp.models import AspectRatio, BrandStyle, SpeechSegment, ValidationBoundaryError, WordSpan


def format_ass_timestamp(seconds: float) -> str:
    """Format non-negative seconds as an ASS timestamp (H:MM:SS.cc).
    
    >>> format_ass_timestamp(0.0)
    '0:00:00.00'
    >>> format_ass_timestamp(65.432)
    '0:01:05.43'
    >>> format_ass_timestamp(3661.5)
    '1:01:01.50'
    """
    if seconds < 0:
        raise ValidationBoundaryError(f"Timestamp must be non-negative, got {seconds}")
    total_centiseconds = round(seconds * 100)
    centiseconds = total_centiseconds % 100
    total_seconds = total_centiseconds // 100
    secs = total_seconds % 60
    total_minutes = total_seconds // 60
    mins = total_minutes % 60
    hours = total_minutes // 60
    return f"{hours}:{mins:02d}:{secs:02d}.{centiseconds:02d}"


def compute_speech_segments(
    words: Sequence[WordSpan],
    silence_threshold_sec: float = 0.4,
    pad_sec: float = 0.08,
    max_duration_sec: float | None = None,
) -> list[SpeechSegment]:
    """Merge word timestamps into speech segments, cutting gaps longer than silence_threshold_sec.
    
    >>> spans = [
    ...     WordSpan(word="Stop", start_sec=0.2, end_sec=0.5),
    ...     WordSpan(word="scrolling", start_sec=0.6, end_sec=1.1),
    ...     WordSpan(word="Try", start_sec=2.0, end_sec=2.3),
    ... ]
    >>> [(s.start_sec, s.end_sec) for s in compute_speech_segments(spans, silence_threshold_sec=0.4, pad_sec=0.05)]
    [(0.15, 1.15), (1.95, 2.35)]
    """
    if silence_threshold_sec <= 0:
        raise ValidationBoundaryError("silence_threshold_sec must be greater than 0")
    if pad_sec < 0:
        raise ValidationBoundaryError("pad_sec must be non-negative")
    if not words:
        return []
    ordered = sorted(words, key=lambda item: item.start_sec)
    merged: list[tuple[float, float]] = []
    cur_start = ordered[0].start_sec
    cur_end = ordered[0].end_sec
    for span in ordered[1:]:
        gap = span.start_sec - cur_end
        if gap > silence_threshold_sec:
            merged.append((cur_start, cur_end))
            cur_start = span.start_sec
            cur_end = span.end_sec
        else:
            cur_end = max(cur_end, span.end_sec)
    merged.append((cur_start, cur_end))
    segments: list[SpeechSegment] = []
    for seg_start, seg_end in merged:
        padded_start = round(max(0.0, seg_start - pad_sec), 4)
        padded_end = round(seg_end + pad_sec, 4)
        if max_duration_sec is not None:
            padded_end = round(min(max_duration_sec, padded_end), 4)
        if padded_end > padded_start:
            segments.append(SpeechSegment(start_sec=padded_start, end_sec=padded_end))
    return segments


def split_caption_chunks(caption_text: str, max_chars: int = 34) -> list[str]:
    """Split caption text into short, punchy ad chunks under max_chars each.
    
    >>> split_caption_chunks("Stop met scrollen! Probeer dit vandaag nog.", max_chars=24)
    ['Stop met scrollen!', 'Probeer dit vandaag nog.']
    >>> split_caption_chunks("   ")
    []
    """
    if max_chars < 8:
        raise ValidationBoundaryError("max_chars must be at least 8")
    words = caption_text.split()
    if not words:
        return []
    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0
    for word in words:
        projected = current_len + (1 if current_words else 0) + len(word)
        if current_words and projected > max_chars:
            chunks.append(" ".join(current_words))
            current_words = [word]
            current_len = len(word)
        else:
            current_words.append(word)
            current_len = projected
    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def escape_ass_text(text: str) -> str:
    """Escape ASS control characters so user caption text cannot inject style overrides.
    
    >>> escape_ass_text(r"50% {off}\\now")
    '50% (off)/now'
    """
    return (
        text.replace("\\", "/")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\r", " ")
        .replace("\n", r"\N")
    )


def build_ass_subtitles(
    caption_text: str,
    total_duration_sec: float,
    aspect_ratio: AspectRatio = AspectRatio.VERTICAL_9_16,
    brand: BrandStyle | None = None,
) -> str:
    """Build a complete ASS subtitle document evenly timed across total_duration_sec.
    
    >>> doc = build_ass_subtitles("Klaar in 5 seconden", 4.0)
    >>> "Dialogue: 0,0:00:00.00,0:00:04.00,BrandCaption,,0,0,0,,Klaar in 5 seconden" in doc
    True
    """
    if total_duration_sec <= 0:
        raise ValidationBoundaryError("total_duration_sec must be greater than 0")
    active_brand = brand if brand is not None else BrandStyle()
    width, height = aspect_ratio.dimensions
    chunks = split_caption_chunks(caption_text)
    header_lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        (
            f"Style: BrandCaption,{active_brand.font_name},{active_brand.font_size},"
            f"{active_brand.primary_color_ass},&H000000FF,{active_brand.outline_color_ass},&H80000000,"
            f"-1,0,0,0,100,100,0,0,1,{active_brand.outline_width},0,2,60,60,{active_brand.margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if not chunks:
        return "\n".join(header_lines) + "\n"
    slice_sec = total_duration_sec / len(chunks)
    event_lines: list[str] = []
    for index, chunk in enumerate(chunks):
        start_ts = format_ass_timestamp(index * slice_sec)
        end_ts = format_ass_timestamp((index + 1) * slice_sec)
        safe_chunk = escape_ass_text(chunk)
        event_lines.append(f"Dialogue: 0,{start_ts},{end_ts},BrandCaption,,0,0,0,,{safe_chunk}")
    return "\n".join([*header_lines, *event_lines]) + "\n"
