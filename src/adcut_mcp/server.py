"""MCP server boundary exposing adcut-mcp video ad editing tools to Claude."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer

from adcut_mcp.edl_store import EdlStore
from adcut_mcp.ffmpeg_render import FfmpegRenderer
from adcut_mcp.service import AdcutService
from adcut_mcp.transcribe import WhisperConfig, WhisperHttpTranscriber

logger = logging.getLogger(__name__)


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON written to stderr."""
    
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        return json.dumps(payload)


def configure_stderr_logging() -> None:
    """Route structured JSON logs to stderr so MCP stdio stdout stays clean."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonLogFormatter())
    root_logger = logging.getLogger("adcut_mcp")
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)


def create_server(service: AdcutService) -> MCPServer:
    """Create an MCPServer bound to an injected AdcutService instance."""
    mcp = MCPServer("adcut-mcp")
    
    @mcp.tool()
    def analyze_footage(folder_path: str, language: str | None = None) -> dict[str, Any]:
        """Transcribe all video clips in folder_path with word-level timestamps and save transcripts.json."""
        summary = service.analyze_footage(folder_path=folder_path, language=language)
        return summary.model_dump(mode="json")
    
    @mcp.tool()
    def generate_ad_variant(
        folder_path: str,
        clip_order: list[str],
        output_name: str,
        cut_pauses: bool = True,
        caption_text: str = "",
        aspect_ratio: str = "9:16",
        silence_threshold_sec: float = 0.4,
    ) -> dict[str, Any]:
        """Cut silence (>0.4s), stitch clips in order, crop to 9:16 or 4:5, burn styled captions, and save an EDL."""
        result = service.generate_ad_variant(
            folder_path=folder_path,
            clip_order=clip_order,
            output_name=output_name,
            cut_pauses=cut_pauses,
            caption_text=caption_text,
            aspect_ratio=aspect_ratio,
            silence_threshold_sec=silence_threshold_sec,
        )
        return result.model_dump(mode="json")
    
    @mcp.tool()
    def swap_clip(project_id: str, position: int, new_clip: str) -> dict[str, Any]:
        """Replace the clip at zero-based position in a saved EDL and re-render the ad variant."""
        result = service.swap_clip(project_id=project_id, position=position, new_clip=new_clip)
        return result.model_dump(mode="json")
    
    @mcp.tool()
    def trim_clip(
        project_id: str,
        position: int,
        shorten_start_sec: float = 0.0,
        shorten_end_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Shorten the start or end of a clip at zero-based position in a saved EDL and re-render."""
        result = service.trim_clip(
            project_id=project_id,
            position=position,
            shorten_start_sec=shorten_start_sec,
            shorten_end_sec=shorten_end_sec,
        )
        return result.model_dump(mode="json")
    
    return mcp


def build_default_service() -> AdcutService:
    """Construct AdcutService from environment variables."""
    workspace_dir = Path(os.environ.get("ADCUT_WORKSPACE_DIR", "./workspace")).resolve()
    whisper_config = WhisperConfig.from_env()
    transcriber = WhisperHttpTranscriber(config=whisper_config)
    renderer = FfmpegRenderer()
    edl_store = EdlStore(projects_dir=workspace_dir / "projects")
    return AdcutService(
        workspace_dir=workspace_dir,
        transcriber=transcriber,
        renderer=renderer,
        edl_store=edl_store,
    )


def main() -> None:
    """CLI entrypoint running the adcut-mcp server over stdio."""
    configure_stderr_logging()
    log = logger.getChild("main")
    service = build_default_service()
    server = create_server(service)
    log.info("Starting adcut-mcp server")
    server.run()
