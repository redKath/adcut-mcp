"""Tests for MCP server tool registration and JSON logging configuration."""

from __future__ import annotations

import logging
from pathlib import Path

from adcut_mcp.edl_store import EdlStore
from adcut_mcp.ffmpeg_render import FfmpegRenderer
from adcut_mcp.models import WordSpan
from adcut_mcp.server import JsonLogFormatter, configure_stderr_logging, create_server
from adcut_mcp.service import AdcutService


class _NoOpTranscriber:
    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
    ) -> tuple[str, str, tuple[WordSpan, ...]]:
        return ("nl", "", ())


def test_create_server_registers_expected_tools(tmp_path: Path) -> None:
    service = AdcutService(
        workspace_dir=tmp_path,
        transcriber=_NoOpTranscriber(),
        renderer=FfmpegRenderer(),
        edl_store=EdlStore(tmp_path / "projects"),
    )
    server = create_server(service)
    tool_names = {tool.name for tool in server._tool_manager.list_tools()}
    assert tool_names == {"analyze_footage", "generate_ad_variant", "swap_clip", "trim_clip"}


def test_json_log_formatter_emits_valid_json() -> None:
    configure_stderr_logging()
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="adcut_mcp.server.main",
        level=logging.INFO,
        pathname="server.py",
        lineno=1,
        msg="Started",
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert '"level": "INFO"' in formatted
    assert '"logger": "adcut_mcp.server.main"' in formatted
    assert '"message": "Started"' in formatted
