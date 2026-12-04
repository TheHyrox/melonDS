# melonDS MCP Connector

Model Context Protocol (MCP) connector for **melonDS**, enabling AI agents (**agy CLI**, **Gemini**, **Claude Code**, **Claude Desktop**) to inspect and control a running Nintendo DS / DSi emulation session.

## Architecture

1. **In-Emulator Control Server** (`src/frontend/qt_sdl/McpControlServer.{h,cpp}`)
   - Listens on `127.0.0.1:7878` by default (newline-delimited JSON-RPC 2.0).
   - Configure port with `--mcp-port <port>` or `MELONDS_MCP_PORT=<port>` (`0` disables the server).
2. **Stdio MCP Bridge** (`tools/melonds_mcp/server.py`)
   - Pure Python 3 standard-library MCP server (no `pip install` required).
   - Exposes Gemini- and Claude-compatible tool schemas over `stdio`.

## Directory Layout

- `server.py` — Stdio MCP bridge (pure Python 3 stdlib, connects to melonDS on `127.0.0.1:7878`)
- `core/` — `ollama_agent.py`, `game_profiles.py`, `pokemon_pearl_ram.py`, `library.py`, `battle_engine.py`, `action_macros.py`, `memory_store.py`, `watchdog.py`
- `agents/` — `play_agent.py`, `fast_explorer.py`, `swarm_runner.py`, `restart_swarm.py`, `bug_hunter.py`
- `training/` — `export_training_data.py`, `colab_setup.sh`, `colab_pokemon_ai.ipynb` (SQLite → JSONL + Colab QLoRA 14B pipeline)
- `ui/` — `map_visualizer.py`, `dashboard.py`
- `data/` — Gen 4 Pokédex, moves, type chart, and Sinnoh maps JSONs
- `tests/` — `test_agent_suite.py`, `test_mcp.py`

## Setup

### agy CLI (Antigravity)
Add to `~/.gemini/config/mcp_config.json` (see `mcp_config.example.json`):

```json
{
  "mcpServers": {
    "melonds": {
      "command": "python3",
      "args": ["/Users/hyrox/Documents/Code/melonDS/tools/melonds_mcp/server.py"],
      "env": {
        "MELONDS_MCP_HOST": "127.0.0.1",
        "MELONDS_MCP_PORT": "7878"
      }
    }
  }
}
```

### Claude Code
```bash
claude mcp add melonds -- python3 /Users/hyrox/Documents/Code/melonDS/tools/melonds_mcp/server.py
```

### Claude Desktop / Gemini CLI
Add the same `melonds` entry under `"mcpServers"` in your `claude_desktop_config.json` or `~/.gemini/settings.json`.

### Ollama (Qwen3-VL 8B / Vision Models)
Pull the vision model and run the included bridge (`ollama_agent.py`), which connects Ollama `/api/chat` to `server.py` over MCP stdio and automatically routes `take_screenshot` PNGs into the model's vision input:

```bash
ollama pull qwen3-vl:8b

# Interactive session
python3 tools/melonds_mcp/core/ollama_agent.py --model qwen3-vl:8b

# Single prompt
python3 tools/melonds_mcp/core/ollama_agent.py \
  --model qwen3-vl:8b \
  --prompt "Take a screenshot of melonDS and describe what is on screen."
```

### Autonomous Play / Swarm / Multi-Provider / Colab Training
```bash
# Local RAM-only autonomous agent (Ollama)
python3 tools/melonds_mcp/agents/play_agent.py --ram-only --profile auto --model qwen3:14b

# OpenAI-compatible / vLLM server on Google Colab
python3 tools/melonds_mcp/agents/play_agent.py --ram-only --provider openai --api-url https://YOUR_TUNNEL/v1 --model Qwen/Qwen3-32B

# Google Gemini API
GEMINI_API_KEY=... python3 tools/melonds_mcp/agents/play_agent.py --ram-only --provider gemini --model gemini-2.5-flash

# Multi-instance swarm (1 LLM + N-1 fast explorers)
python3 tools/melonds_mcp/agents/swarm_runner.py --workers 2 --ram-only --profile pearl_usa_rev5

# Export trajectories for Colab QLoRA fine-tuning (or open training/colab_pokemon_ai.ipynb)
python3 tools/melonds_mcp/training/export_training_data.py --db reports/pearl_swarm/agent_memory.sqlite --output train.jsonl --emit-colab-config colab_qlora
```

## Available Tools

| Tool | Description |
| :--- | :--- |
| `connect` | Connect/reconnect to melonDS on a given host/port |
| `launch_emulator` | Launch melonDS with `--mcp-port` and optional ROM |
| `get_status` | Get running/paused state, frame count, FPS, ROM info, active inputs |
| `load_rom` | Load (and optionally boot) an NDS ROM |
| `pause` / `resume` / `reset` | Control emulation lifecycle |
| `step_frames` | Advance deterministically by `1..600` frames |
| `set_speed` | Toggle `fast_forward` and `limit_fps` |
| `read_memory` | Read `arm9`, `arm7`, `main_ram`, `dtcm`, or `itcm` (`hex`, `u8/u16/u32`, `s8/s16/s32`, `ascii`) |
| `write_memory` | Write raw hex or typed little-endian integers (invalidates JIT) |
| `search_memory` | Scan Main RAM for hex bytes, ASCII strings, or typed integers |
| `get_registers` | Read ARM9/ARM7 registers (`R0-R15`, `SP`, `LR`, `PC`, `CPSR`) |
| `save_state` / `load_state` / `undo_state_load` | Manage savestates by slot (`1..9`) or file path |
| `inject_input` / `clear_input` | Press/hold/release DS buttons, touchscreen `(x,y)`, and lid state |
| `take_screenshot` | Capture top/bottom/both screens as PNG (MCP image block + optional `save_path`) |
