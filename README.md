An MCP server that turns raw UGC & product demo footage into multi-hook 9:16 / 4:5 video ads with localized captions using Claude and FFmpeg.

## How It Works

```text
raw_clips/  ->  analyze_footage (Whisper + ffprobe)  ->  transcripts.json (word timestamps)
transcripts ->  generate_ad_variant (EDL + FFmpeg)   ->  variant.mp4 (9:16/4:5 + .ass) + edl.json
edl.json    ->  swap_clip / trim_clip (EDL update)   ->  revised variant.mp4 in seconds
```

## MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `analyze_footage(folder_path, language?)` | Probes each clip, extracts 16kHz audio, transcribes word-level timestamps via Whisper, and writes `transcripts.json`. |
| `generate_ad_variant(folder_path, clip_order, output_name, cut_pauses, caption_text, aspect_ratio, silence_threshold_sec)` | Cuts pauses (`> 0.4s`), stitches clips in order, center-crops to `9:16` (`1080x1920`) or `4:5` (`1080x1350`), burns styled `.ass` captions, and saves a JSON EDL. |
| `swap_clip(project_id, position, new_clip)` | Replaces a clip in the saved JSON EDL (e.g., swapping Hook A for Hook B) and re-renders. |
| `trim_clip(project_id, position, shorten_start_sec, shorten_end_sec)` | Tightens the intro or outro of a clip in the saved JSON EDL and re-renders. |

## Setup (Free Tier with Groq Whisper)

1. Install **FFmpeg** (with `ffprobe` on `PATH`) and **Python 3.12+**.
2. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

3. Get a free Groq API key at `https://console.groq.com/keys` and set environment variables (see `.env.example`):
   - `WHISPER_API_KEY`: your Groq key (`gsk_...`)
   - `WHISPER_BASE_URL`: `https://api.groq.com/openai/v1` (default; switch to `https://api.openai.com/v1` + `WHISPER_MODEL=whisper-1` for OpenAI)
   - `ADCUT_WORKSPACE_DIR`: folder containing your `raw_clips/` directory

## Claude Desktop / Claude Code Config

Add to `claude_desktop_config.json` (or `.mcp.json` for Claude Code):

```json
{
  "mcpServers": {
    "adcut-mcp": {
      "command": "C:\\Users\\kate88\\Documents\\Side-Projects\\adcut-mcp\\.venv\\Scripts\\python.exe",
      "args": ["-m", "adcut_mcp"],
      "env": {
        "WHISPER_API_KEY": "gsk_your_free_groq_key_here",
        "ADCUT_WORKSPACE_DIR": "C:\\Users\\kate88\\Documents\\Side-Projects\\adcut-mcp\\workspace"
      }
    }
  }
}
```

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m mypy src tests
```
