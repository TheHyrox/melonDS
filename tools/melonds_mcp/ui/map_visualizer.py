#!/usr/bin/env python3
"""
Live Map Visualization ("What the AI Sees") for Pokémon Pearl.

Generates a self-contained HTML tracing/transparency overlay combining:
- Live DS Top Screen screenshot with a semi-transparent tile grid aligned to the player
- Color-coded translucent overlays for Visited (.), Blocked (#), Warps (W), NPCs (N), Interactables (I), and Player (@ + facing arrow)
- Exact ASCII Local Map, coordinates, party, and RAM telemetry
"""

from __future__ import annotations

import argparse
import base64
import html
import signal
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from library import GameLibrary
from memory_store import MemoryStore
from llm_client import MCPStdioClient
from pokemon_pearl_ram import PearlGameState, PokemonPearlRAMReader, render_local_ascii_map

FACING_ARROWS = {
    "Up": "↑",
    "Down": "↓",
    "Left": "←",
    "Right": "→",
}


def render_map_html(
    *,
    state: PearlGameState,
    memory: MemoryStore | None = None,
    screenshot_b64: str | None = None,
    turn: int = 0,
    progress_score: float = 0.0,
    auto_refresh_sec: int = 0.5,
) -> str:
    """Build a self-contained HTML page showing the AI's live map perception & tracing overlay."""
    cur_map = int(state.overworld["map_id"]) if state.game_loaded else None
    px = int(state.overworld.get("x", 0)) if state.game_loaded else 0
    py = int(state.overworld.get("y", 0)) if state.game_loaded else 0
    if memory and cur_map is not None:
        if hasattr(memory, "get_exploration_tiles"):
            visited, blocked = memory.get_exploration_tiles(cur_map, px, py, swarm=False)
        else:
            visited = memory.get_visited_tiles(cur_map)
            blocked = memory.get_blocked_tiles(cur_map)
    else:
        visited = set()
        blocked = set()

    facing = state.overworld.get("facing", "Up") if state.game_loaded else "Up"
    arrow = FACING_ARROWS.get(facing, "@")

    warps = {(int(w["x"]), int(w["y"])): w for w in (state.map_events.get("warps") or [])}
    npcs = {(int(n["x"]), int(n["y"])): n for n in (state.map_events.get("npcs") or [])}
    inters = {(int(it["x"]), int(it["y"])): it for it in (state.map_events.get("interactables") or [])}
    terrain = getattr(state, "terrain", None) or {}
    for bx, by in terrain.get("blocked_tiles") or []:
        blocked.add((int(bx), int(by)))
    grass_tiles = {(int(gx), int(gy)) for gx, gy in (terrain.get("grass_tiles") or [])}
    water_tiles = {(int(wx), int(wy)) for wx, wy in (terrain.get("water_tiles") or [])}
    ledge_tiles: dict[tuple[int, int], str] = {}
    for entry in terrain.get("ledge_tiles") or []:
        if len(entry) >= 3:
            ledge_tiles[(int(entry[0]), int(entry[1]))] = str(entry[2])
        else:
            ledge_tiles[(int(entry[0]), int(entry[1]))] = "_"

    # Align tile grid to Gen 4's DS top-screen 3D camera:
    # player tile (px, py) is centered horizontally at x=128 (120..136) and vertically at y=85.5..101.0.
    svg_cells: list[str] = []
    if state.game_loaded:
        for dy in range(-6, 8):
            for dx in range(-8, 9):
                tx = px + dx
                ty = py + dy
                pos = (tx, ty)
                sx, sy = 120 + dx * 16, 85.5 + dy * 15.5
                fill = "none"
                stroke = "rgba(255,255,255,0.14)"
                label = ""
                text_color = "#ffffff"
                title = f"({tx}, {ty})"

                if pos == (px, py):
                    fill = "rgba(250, 204, 21, 0.45)"
                    stroke = "rgba(250, 204, 21, 0.95)"
                    label = arrow
                    text_color = "#fef08a"
                    title = f"Player @ ({tx},{ty}) facing {facing}"
                elif pos in warps:
                    fill = "rgba(34, 197, 94, 0.50)"
                    stroke = "rgba(74, 222, 128, 0.95)"
                    label = "W"
                    title = f"Warp ({tx},{ty}) -> {warps[pos]['dest_map_name']}"
                elif pos in npcs:
                    fill = "rgba(249, 115, 22, 0.50)"
                    stroke = "rgba(251, 146, 60, 0.95)"
                    label = "N"
                    title = f"NPC #{npcs[pos]['id']} @ ({tx},{ty})"
                elif pos in inters:
                    fill = "rgba(59, 130, 246, 0.48)"
                    stroke = "rgba(96, 165, 250, 0.95)"
                    label = "I"
                    title = f"Interactable @ ({tx},{ty}) script={inters[pos]['script']}"
                elif pos in blocked:
                    fill = "rgba(239, 68, 68, 0.45)"
                    stroke = "rgba(248, 113, 113, 0.8)"
                    label = "#"
                    title = f"Blocked ({tx},{ty})"
                elif pos in water_tiles:
                    fill = "rgba(14, 165, 233, 0.40)"
                    stroke = "rgba(56, 189, 248, 0.75)"
                    label = "~"
                    title = f"Water ({tx},{ty})"
                elif pos in ledge_tiles:
                    fill = "rgba(234, 179, 8, 0.42)"
                    stroke = "rgba(250, 204, 21, 0.85)"
                    label = ledge_tiles[pos]
                    title = f"Ledge {label} ({tx},{ty})"
                elif pos in grass_tiles:
                    fill = "rgba(22, 163, 74, 0.35)"
                    stroke = "rgba(74, 222, 128, 0.65)"
                    label = "g"
                    title = f"Grass ({tx},{ty})"
                elif pos in visited:
                    fill = "rgba(56, 189, 248, 0.22)"
                    stroke = "rgba(56, 189, 248, 0.45)"
                    label = "·"
                    title = f"Visited ({tx},{ty})"

                svg_cells.append(
                    f'<g><title>{html.escape(title)}</title>'
                    f'<rect x="{sx}" y="{sy}" width="16" height="15.5" fill="{fill}" stroke="{stroke}" stroke-width="0.6"/>'
                    + (
                        f'<text x="{sx+8}" y="{sy+11.5}" font-size="10" font-weight="bold" '
                        f'text-anchor="middle" fill="{text_color}" font-family="monospace">{html.escape(label)}</text>'
                        if label
                        else ""
                    )
                    + "</g>"
                )

    ascii_map = render_local_ascii_map(state, visited_tiles=visited, blocked_tiles=blocked)
    summary_esc = html.escape(state.to_summary())
    ascii_esc = html.escape(ascii_map)
    refresh_tag = f'<meta http-equiv="refresh" content="{auto_refresh_sec}">' if auto_refresh_sec > 0 else ""

    img_html = (
        f'<img src="data:image/png;base64,{screenshot_b64}" alt="DS Top Screen" '
        'style="width:512px;height:384px;object-fit:cover;object-position:top;image-rendering:pixelated;display:block;"/>'
        if screenshot_b64
        else '<div style="width:512px;height:384px;background:#111827;display:flex;align-items:center;justify-content:center;color:#6b7280;">No Screenshot</div>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
{refresh_tag}
<title>Pokémon Pearl AI Vision — Turn {turn}</title>
<style>
  body {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background:#0f172a; color:#e2e8f0; margin:20px; }}
  .wrap {{ display:flex; gap:24px; flex-wrap:wrap; align-items:flex-start; }}
  .overlay-box {{ position:relative; width:512px; height:384px; border:2px solid #334155; border-radius:8px; overflow:hidden; }}
  .overlay-svg {{ position:absolute; top:0; left:0; width:512px; height:384px; pointer-events:auto; }}
  .panel {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:16px; min-width:380px; max-width:560px; }}
  pre {{ background:#0f172a; padding:12px; border-radius:6px; overflow-x:auto; font-size:13px; line-height:1.45; }}
  .legend {{ display:flex; gap:10px; flex-wrap:wrap; font-size:12px; margin-top:10px; }}
  .chip {{ padding:2px 8px; border-radius:4px; border:1px solid rgba(255,255,255,0.2); }}
</style>
</head>
<body>
  <h2>Pokémon Pearl AI Perception Overlay — Turn {turn} | Score: {progress_score}</h2>
  <div class="wrap">
    <div>
      <div class="overlay-box">
        {img_html}
        <svg class="overlay-svg" viewBox="0 0 256 192" xmlns="http://www.w3.org/2000/svg">
          {''.join(svg_cells)}
        </svg>
      </div>
      <div class="legend">
        <span class="chip" style="background:rgba(250,204,21,0.35)">{arrow} Player</span>
        <span class="chip" style="background:rgba(34,197,94,0.4)">W Warp/Stairs</span>
        <span class="chip" style="background:rgba(249,115,22,0.4)">N NPC</span>
        <span class="chip" style="background:rgba(59,130,246,0.4)">I Interactable</span>
        <span class="chip" style="background:rgba(239,68,68,0.4)"># Blocked</span>
        <span class="chip" style="background:rgba(56,189,248,0.25)">· Visited</span>
      </div>
    </div>
    <div class="panel">
      <h3>RAM Summary</h3>
      <pre>{summary_esc}</pre>
      <h3>ASCII Local Map (AI Input)</h3>
      <pre>{ascii_esc}</pre>
    </div>
  </div>
</body>
</html>
"""


def write_map_html(
    out_path: str | Path,
    *,
    state: PearlGameState,
    memory: MemoryStore | None = None,
    screenshot_b64: str | None = None,
    turn: int = 0,
    progress_score: float = 0.0,
    auto_refresh_sec: int = 0.5,
) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    html_str = render_map_html(
        state=state,
        memory=memory,
        screenshot_b64=screenshot_b64,
        turn=turn,
        progress_score=progress_score,
        auto_refresh_sec=auto_refresh_sec,
    )
    tmp = target.with_suffix(".html.tmp")
    tmp.write_text(html_str, encoding="utf-8")
    tmp.replace(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate live HTML tracing/transparency map overlay from melonDS.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7878)
    parser.add_argument("--memory-db", help="Optional SQLite memory DB to show visited/blocked tiles.")
    parser.add_argument("--worker-id", default="default")
    parser.add_argument("--out", default="reports/pearl_agent/map_view.html")
    parser.add_argument("--watch", action="store_true", help="Continuously refresh the HTML overlay every 1s.")
    args = parser.parse_args()

    stop = False

    def _sig(_s: int, _f: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    mem = MemoryStore(args.memory_db, worker_id=args.worker_id) if args.memory_db else None
    lib = GameLibrary(memory_store=mem)
    mcp = MCPStdioClient(args.host, args.port)
    try:
        mcp.start()
        reader = PokemonPearlRAMReader(mcp, library=lib)
        turn = 0
        while not stop:
            turn += 1
            state = reader.read_state()
            shot_b64 = None
            try:
                res = mcp.call_tool("take_screenshot", {"screen": "top"})
                for blk in res.get("content", []):
                    if blk.get("type") == "image" and blk.get("data"):
                        shot_b64 = str(blk["data"])
                        break
            except Exception:
                pass
            out = write_map_html(
                args.out,
                state=state,
                memory=mem,
                screenshot_b64=shot_b64,
                turn=turn,
                auto_refresh_sec=0.5 if args.watch else 0,
            )
            print(f"[map_visualizer] Wrote {out} (ui={state.ui_state})")
            if not args.watch:
                break
            time.sleep(1.0)
        return 0
    finally:
        if mem is not None:
            mem.close()
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
