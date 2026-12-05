#!/usr/bin/env python3
"""
Autonomous Play & Investigate Mode Agent for Pokémon Pearl (USA).

Combines:
- Hybrid Perception: DS RAM-to-JSON + live screenshots via melonDS MCP
- High-Level Action Macros: move_steps, A* navigate_to, press_sequence, tap_screen
- Searchable Library: Gen 4 Type Chart, 493-entry Pokédex, 467 Moves, and Agent Memory
- Persistent Memory: SQLite scratchpad + long-term knowledge base + Markdown export
- Zero-Human Watchdog: progress score, 60s rolling savestates, 40-turn anti-stuck,
  and 50-turn / blackout Reflexion loop.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
from pathlib import Path
from typing import Any

_MCP_ROOT = Path(__file__).resolve().parents[1]
for _p in (_MCP_ROOT, _MCP_ROOT / "core", _MCP_ROOT / "ui", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from action_macros import ActionMacros
from battle_engine import BattleAnalyzer
from game_profiles import detect_profile_from_ram, get_profile
from library import GameLibrary
from llm_client import create_llm_client
from memory_store import MemoryStore
from ollama_agent import (
    MCPStdioClient,
    OllamaClient,
    build_prompt_tool_system,
    mcp_tools_to_ollama,
    parse_prompt_tool_calls,
)
from pokemon_pearl_ram import (
    PearlGameState,
    PearlMemoryProfile,
    PokemonPearlRAMReader,
    log_dialogue_if_present,
    render_local_ascii_map,
)
from watchdog import ProgressWatchdog, WatchdogTick

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[3] / "reports" / "pearl_agent"

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "move_steps",
        "description": "Walk or run 1..20 tiles in a cardinal direction (Up, Down, Left, Right). Stops automatically if blocked, entering battle/dialogue, or changing maps.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["Up", "Down", "Left", "Right"], "description": "Direction to move."},
                "count": {"type": "integer", "description": "Number of tiles to move (1..20, default 1)."},
                "run": {"type": "boolean", "description": "Hold B to run (default false)."},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "explore_direction",
        "description": "Push in a cardinal direction (Up, Down, Left, Right) for up to 32 steps, automatically sidestepping around trees, fences, and obstacles until reaching a new map or battle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["Up", "Down", "Left", "Right"], "description": "Primary direction to push toward."},
                "max_steps": {"type": "integer", "description": "Maximum total steps (1..32, default 16)."},
                "run": {"type": "boolean", "description": "Hold B to run (default true)."},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "navigate_to",
        "description": "Navigate to target (x, y) coordinates on the current overworld map using A* pathfinding around known obstacles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Target X coordinate."},
                "y": {"type": "integer", "description": "Target Y coordinate."},
                "max_steps": {"type": "integer", "description": "Maximum steps to attempt (1..60, default 30)."},
                "run": {"type": "boolean", "description": "Hold B to run (default false)."},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "enter_warp",
        "description": "Navigate to a Warp/Stairs/Door tile (W) at (x, y) and automatically take the extra step into it to change maps.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Warp tile X coordinate."},
                "y": {"type": "integer", "description": "Warp tile Y coordinate."},
                "max_steps": {"type": "integer", "description": "Maximum steps to attempt (1..60, default 30)."},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "talk_npc",
        "description": "Walk adjacent to an NPC (N) from the RAM summary/Local Map, face them, and press A to talk.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "npc_id": {"type": "integer", "description": "Optional NPC ID from the RAM summary (defaults to nearest NPC)."},
            },
        },
    },
    {
        "name": "press_sequence",
        "description": "Press a sequence of DS buttons (Up, Down, Left, Right, A, B, X, Y) for menus, dialogue, or title screens.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "buttons": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["Up", "Down", "Left", "Right", "A", "B", "X", "Y"]},
                    "description": "Ordered list of DS buttons to press.",
                },
                "hold_frames": {"type": "integer", "description": "Frames to hold each button (default 6)."},
            },
            "required": ["buttons"],
        },
    },
    {
        "name": "tap_screen",
        "description": "Tap the DS bottom touchscreen at (x in 0..255, y in 0..191) for battles, Pokétch, or naming/touch prompts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Touch X coordinate (0..255)."},
                "y": {"type": "integer", "description": "Touch Y coordinate (0..191)."},
                "hold_frames": {"type": "integer", "description": "Frames to hold touch (default 6)."},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "wait_seconds",
        "description": "Wait 0.1 to 5.0 seconds for cutscenes, screen fades, or animations to finish.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seconds": {"type": "number", "description": "Seconds to wait (0.1 to 5.0)."},
            },
            "required": ["seconds"],
        },
    },
    {
        "name": "search_library",
        "description": "Search the Gen 4 Type Chart, complete 493-entry Pokédex, Gen 4 Moves, and your own persistent Knowledge Base.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Pokémon name/ID, type, move, or memory keyword."},
                "category": {
                    "type": "string",
                    "enum": ["all", "pokedex", "type_chart", "moves", "memory"],
                    "description": "Which section of the library to search (default 'all').",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "check_type_matchup",
        "description": "Calculate exact Gen 4 type effectiveness of an attack type against a defender Pokémon or type list.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "attack_type": {"type": "string", "description": "Attacking move type (e.g. 'Water', 'Electric')."},
                "defender": {"type": "string", "description": "Defender Pokémon name/ID (e.g. 'Geodude') or type(s) like 'Rock/Ground'."},
            },
            "required": ["attack_type", "defender"],
        },
    },
    {
        "name": "update_goal",
        "description": "Update your short-term scratchpad goal and immediate sub-goal.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "current_goal": {"type": "string", "description": "Main goal (e.g. 'Beat Roark in Oreburgh Gym')."},
                "sub_goal": {"type": "string", "description": "Immediate next sub-goal (e.g. 'Heal at Pokémon Center')."},
            },
        },
    },
    {
        "name": "save_knowledge",
        "description": "Save a newly discovered fact or lesson into your persistent long-term Knowledge Base.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Short topic label (e.g. 'battle', 'map', 'npc', 'item')."},
                "fact": {"type": "string", "description": "Concise factual discovery to remember across turns and restarts."},
                "map_id": {"type": "integer", "description": "Optional Sinnoh Map ID this fact applies to."},
            },
            "required": ["topic", "fact"],
        },
    },
    {
        "name": "analyze_battle",
        "description": "Compute exact Gen 4/5 damage %, OHKO thresholds, speed order, and switch-in scores for the active battle.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "switch_pokemon",
        "description": "Switch to a healthy bench Pokémon (party slot 2..6) during battle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slot": {"type": "integer", "description": "Party slot number to switch into (2..6)."},
            },
            "required": ["slot"],
        },
    },
    {
        "name": "battle_move",
        "description": "Execute a move in slot 1..4 in one turn during battle (taps FIGHT, selects the move slot, and advances battle text).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slot": {"type": "integer", "description": "Move slot number (1..4)."},
            },
            "required": ["slot"],
        },
    },
    {
        "name": "battle_run",
        "description": "Attempt to flee from a wild battle in one turn (taps RUN and advances battle text).",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]

BASE_SYSTEM_PROMPT = """You are an autonomous AI playing "Pokémon Pearl Version (USA)" on Nintendo DS via melonDS.

## Basic DS Controls You Know
- D-pad: `Up`, `Down`, `Left`, `Right` (move character or navigate menus)
- Face buttons: `A` (confirm / talk / interact), `B` (cancel / run), `X` (open pause menu), `Y` (registered key item)
- Bottom Touchscreen: `tap_screen(x, y)` with `x` in `0..255` and `y` in `0..191` (the screenshot shows Top Screen on top y=0..191 and Bottom Touchscreen on bottom y=192..383; subtract 192 from bottom-half y to get `touch_y`).

## Hybrid Perception & Tools
Before every turn, you receive:
1. A compact RAM-to-JSON state + human-readable summary (Map ID, X/Y/Z coordinates, facing, badges, money, party HP/moves/PP/status, opponent HP, and UI state). Trust RAM coordinates and HP math over visual guesses!
2. A live DS screenshot.
3. Your persistent Scratchpad (goals + last 10 actions) and relevant Long-Term Knowledge.

## How to Play Efficiently (Sinnoh Region — Pokémon Pearl)
- You are in **Sinnoh** (Twinleaf Town → Route 201 → Sandgem Town → Route 202 (north of Sandgem Town) → Jubilife City → Oreburgh). Jubilife City is beyond Route 202, north of Sandgem Town. Never invent Kanto locations like Route 22.
- In the overworld, you receive an ASCII Local Map (`@`=You, `W`=Warp/Stairs/Door, `N`=NPC, `I`=Interactable, `#`=Blocked, `.`=Visited, `?`=Unexplored) plus exact `(x, y)` coordinates for every Warp, NPC, and Interactable!
- To leave a room or building, call `enter_warp(x, y)` on a `W` (stairs/door) tile — it walks onto the mat and takes the extra step into the stairs/door to trigger the map change. To talk to an NPC (`N`) or inspect an object (`I`), walk next to it and press `A`.
- **DO NOT** use `tap_screen` in the overworld (the bottom Pokéball is idle; touchscreen is ONLY for battles, Pokétch, or naming screens).
- **DO NOT** call `wait_seconds` in the overworld; only use it during black-screen fades/cutscenes.
- Use `explore_direction(direction, max_steps=16)` to push across routes (e.g. East on Route 201 toward Sandgem Town, or North on Route 202 toward Jubilife City) — it automatically sidesteps trees/obstacles. Use `move_steps` or `navigate_to(x, y)` for short/exact moves.
- Use `press_sequence` to advance dialogue (`["A"]` or `["A", "A"]`) or navigate menus.
- In battles (`UI: battle`), prefer `battle_move(slot)` (1..4) for attacking or `battle_run()` to flee wild battles in a single turn; use `switch_pokemon(slot)` to switch, or `press_sequence(["A"])` when opponent HP is 0.
- Save important story/map discoveries with `save_knowledge` and keep your goal current with `update_goal`.
- Keep your internal reasoning brief (1–3 short sentences) and ALWAYS call a tool immediately."""

RAM_ONLY_SYSTEM_PROMPT = """You are an autonomous AI playing a Gen 4/Gen 5 Pokémon game on Nintendo DS via melonDS in pure RAM-only mode (no screenshots).

## Basic DS Controls You Know
- D-pad: `Up`, `Down`, `Left`, `Right` (move character or navigate menus)
- Face buttons: `A` (confirm / talk / interact), `B` (cancel / run), `X` (open pause menu), `Y` (registered key item)
- Bottom Touchscreen: `tap_screen(x, y)` with `x` in `0..255` and `y` in `0..191` (only for battles, Pokétch, or naming screens).

## RAM-Only Perception & Tools
Before every turn, you receive:
1. A compact RAM-to-JSON state + human-readable summary (Map ID, X/Y/Z coordinates, facing, badges, money, party HP/moves/PP/status, opponent HP, dialogue text, and UI state).
2. In overworld (`UI: overworld`), an ASCII Local Map (`@`=You, `W`=Warp/Stairs/Door, `N`=NPC, `I`=Interactable, `#`=Blocked, `.`=Visited, `?`=Unexplored) plus exact `(x, y)` coordinates for every Warp, NPC, and Interactable.
3. In battles (`UI: battle`), a Battle Analysis block with exact min/max % damage, OHKO/2HKO flags, speed order, switch-in scores, and recommended action.
4. Your persistent Scratchpad (goals + last actions) and relevant Long-Term Knowledge.

## How to Play Efficiently
- To leave a room or building, call `enter_warp(x, y)` on a `W` tile. To talk to an NPC (`N`) or inspect an object (`I`), call `talk_npc` or walk next to it and press `A`.
- **DO NOT** use `tap_screen` or `wait_seconds` in the overworld unless fading/locked.
- Use `explore_direction(direction, max_steps=16)` to push across routes, or `navigate_to(x, y)` / `move_steps` for exact movement.
- Use `press_sequence` to advance dialogue (`["A"]`) or navigate menus.
- In battles (`UI: battle`), follow the Battle Analysis: call `battle_move(slot)` (1..4) to attack, `battle_run()` to flee wild battles, or `switch_pokemon(slot)` if your lead is disadvantaged and a healthy bench Pokémon has a strong matchup.
- Keep your internal reasoning brief (1–3 short sentences) and ALWAYS call a tool immediately."""


def dispatch_agent_tool(
    name: str,
    args: dict[str, Any],
    *,
    macros: ActionMacros,
    library: GameLibrary,
    memory: MemoryStore,
    state: PearlGameState,
    turn_num: int,
) -> dict[str, Any]:
    """Execute one high-level agent tool and return a JSON-serializable result."""
    if name == "move_steps":
        raw_count = args.get("count", args.get("steps_requested", args.get("steps", 1)))
        return macros.move_steps(
            direction=str(args.get("direction", "Down")),
            count=int(raw_count),
            run=bool(args.get("run", False)),
            turn_num=turn_num,
        )
    if name == "explore_direction":
        direction = str(args.get("direction", "Up"))
        return macros.explore_direction(
            direction=direction,
            max_steps=int(args.get("max_steps", 16)),
            run=bool(args.get("run", True)),
            turn_num=turn_num,
        )
    if name == "navigate_to":
        if args.get("x") is None or args.get("y") is None:
            return {"arrived": False, "error": "navigate_to requires integer 'x' and 'y' target coordinates."}
        return macros.navigate_to(
            target_x=int(args["x"]),
            target_y=int(args["y"]),
            max_steps=int(args.get("max_steps", 30)),
            run=bool(args.get("run", False)),
            turn_num=turn_num,
        )
    if name == "enter_warp":
        if args.get("x") is None or args.get("y") is None:
            return {"warped": False, "error": "enter_warp requires integer 'x' and 'y' coordinates of a W (Warp) tile."}
        return macros.enter_warp(
            target_x=int(args["x"]),
            target_y=int(args["y"]),
            max_steps=int(args.get("max_steps", 30)),
            turn_num=turn_num,
        )
    if name == "talk_npc":
        if not state.game_loaded or state.ui_state != "overworld":
            return {"talked": False, "reason": f"not_in_overworld:{state.ui_state}"}
        npcs = state.map_events.get("npcs") or []
        if not npcs:
            return {"talked": False, "reason": "no_npcs_on_map"}
        px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
        req_id = args.get("npc_id")
        target_npc = None
        if req_id is not None:
            target_npc = next((n for n in npcs if int(n["id"]) == int(req_id)), None)
        if target_npc is None:
            target_npc = min(npcs, key=lambda n: abs(int(n["x"]) - px) + abs(int(n["y"]) - py))
        nx, ny, nid = int(target_npc["x"]), int(target_npc["y"]), int(target_npc["id"])
        from action_macros import VALID_DIRECTIONS
        opposite = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}
        blocked = memory.get_blocked_tiles(int(state.overworld["map_id"]))
        adj = [
            (nx + dx, ny + dy, opposite[d])
            for d, (dx, dy) in VALID_DIRECTIONS.items()
            if (nx + dx, ny + dy) == (px, py) or (nx + dx, ny + dy) not in blocked
        ]
        if not adj:
            return {"talked": False, "npc_id": nid, "reason": "no_adjacent_tile"}
        adj.sort(key=lambda c: abs(c[0] - px) + abs(c[1] - py))
        ax, ay, face_dir = adj[0]
        if (ax, ay) != (px, py):
            nav = macros.navigate_to(ax, ay, max_steps=16, run=False, turn_num=turn_num)
            if not nav.get("arrived"):
                return {"talked": False, "npc_id": nid, "reason": nav.get("reason", "nav_failed")}
        macros.press_sequence([face_dir, "A", "A"], hold_frames=4, delay_frames=6)
        return {"talked": True, "npc_id": nid, "x": nx, "y": ny, "facing": face_dir}
    if name == "press_sequence":
        btns = args.get("buttons", ["A"])
        if isinstance(btns, str):
            btns = [b.strip() for b in btns.split(",") if b.strip()]
        return macros.press_sequence(
            buttons=[str(b) for b in btns],
            hold_frames=int(args.get("hold_frames", 6)),
        )
    if name == "tap_screen":
        tx = args.get("x") if args.get("x") is not None else args.get("touch_x")
        ty = args.get("y") if args.get("y") is not None else args.get("touch_y")
        if tx is None or ty is None:
            raise ValueError("tap_screen requires 'x' and 'y' integer coordinates (0..255, 0..191)")
        return macros.tap_screen(
            x=int(tx),
            y=int(ty),
            hold_frames=int(args.get("hold_frames", 6)),
        )
    if name == "wait_seconds":
        return macros.wait_seconds(float(args.get("seconds", 1.0)))
    if name == "search_library":
        return library.search(
            query=str(args.get("query", "")),
            category=str(args.get("category", "all")),
        )
    if name == "check_type_matchup":
        defender_raw = str(args.get("defender", ""))
        mon = library.get_pokemon(defender_raw)
        def_types = mon["types"] if mon else [p.strip() for p in defender_raw.replace("/", ",").split(",") if p.strip()]
        res = library.type_effectiveness(str(args.get("attack_type", "")), def_types)
        if mon:
            res["defender_name"] = mon["name"]
        return res
    if name == "update_goal":
        return memory.update_goal(
            current_goal=args.get("current_goal"),
            sub_goal=args.get("sub_goal"),
        )
    if name == "save_knowledge":
        map_id = args.get("map_id")
        if map_id is None and state.game_loaded:
            map_id = state.overworld.get("map_id")
        fact_id = memory.add_knowledge(
            topic=str(args.get("topic", "general")),
            fact=str(args.get("fact", "")),
            map_id=int(map_id) if map_id is not None else None,
            source="agent",
        )
        memory.export_markdown()
        return {"saved": True, "id": fact_id}
    if name == "analyze_battle":
        ab = BattleAnalyzer(library).analyze_battle(state)
        opp_b = (state.battle or {}).get("opponent") if state.battle else None
        if opp_b is not None and int(opp_b.get("hp", 0)) == 0:
            ab["note"] = "Opponent already has 0 HP. Press A to advance text or move if battle ended; do not call analyze_battle again."
        return ab
    if name == "switch_pokemon":
        return macros.switch_pokemon(int(args.get("slot", 2)))
    if name == "battle_move":
        slot = max(1, min(4, int(args.get("slot", 1))))
        bmoves = (state.battle or {}).get("moves") or []
        default_coords = ((68, 66), (188, 66), (68, 128), (188, 128))
        tx, ty = default_coords[slot - 1]
        for mv in bmoves:
            if int(mv.get("slot", 0)) == slot:
                tx = int(mv.get("touch_x", tx))
                ty = int(mv.get("touch_y", ty))
                break
        opp_before = (state.battle or {}).get("opponent") if state.battle else None
        prev_opp_hp = int(opp_before["hp"]) if (opp_before and "hp" in opp_before) else None
        fight_xy = ((state.battle or {}).get("options") or {}).get("FIGHT") or {"x": 128, "y": 96}
        macros.press_sequence(["B", "B", "A", "A"], hold_frames=4, delay_frames=6)
        macros._sleep_frames(15)
        macros.tap_screen(int(fight_xy.get("x", 128)), int(fight_xy.get("y", 96)), hold_frames=6)
        macros._sleep_frames(28)
        macros.tap_screen(tx, ty, hold_frames=6)
        macros._sleep_frames(20)
        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=10)
        # Wait for attack animation + HP drain / text boxes before returning so the teacher doesn't waste API calls.
        after = macros.ram.read_state()
        for _ in range(4):
            opp_after = (after.battle or {}).get("opponent") if after.battle else None
            cur_opp_hp = int(opp_after["hp"]) if (opp_after and "hp" in opp_after) else None
            if after.ui_state != "battle" or cur_opp_hp != prev_opp_hp or cur_opp_hp == 0:
                break
            macros._sleep_frames(35)
            macros.press_sequence(["A"], hold_frames=4, delay_frames=8)
            after = macros.ram.read_state()
        opp_after = (after.battle or {}).get("opponent") if after.battle else None
        return {
            "used_move_slot": slot,
            "ui_state": after.ui_state,
            "opp_hp": int(opp_after["hp"]) if (opp_after and "hp" in opp_after) else None,
        }
    if name == "battle_run":
        run_xy = ((state.battle or {}).get("options") or {}).get("RUN") or {"x": 210, "y": 160}
        macros.press_sequence(["B", "B"], hold_frames=4, delay_frames=6)
        macros._sleep_frames(12)
        macros.tap_screen(int(run_xy.get("x", 210)), int(run_xy.get("y", 160)), hold_frames=6)
        macros._sleep_frames(20)
        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=6)
        after = macros.ram.read_state()
        return {"attempted_run": True, "ui_state": after.ui_state}
    raise ValueError(f"Unknown agent tool: {name}")


def _is_poisoned_goal(current_goal: str, sub_goal: str) -> bool:
    """Detect meta/warp-debugging goals that trap the VLM in coordinate loops."""
    combined = f"{current_goal} {sub_goal}".lower()
    poison_markers = (
        "warp offset",
        "warp route",
        "warp trigger frequency",
        "monitoring the warp",
        "30 consecutive steps",
        "consistent warp",
        "utilizing the pokémon center",
        "utilizing the pokemon center",
        "npc#2 at (105,875)",
        "npc#2 at (105, 875)",
    )
    if any(m in combined for m in poison_markers):
        return True
    if re.search(r"\(\s*\d+\s*,\s*\d+\s*\)", current_goal or ""):
        return True
    return False


def _summarize_action_entry(entry: dict[str, Any]) -> str:
    """Format a recent action without raw JSON dicts so small VLMs don't copy output keys as args."""
    turn = entry.get("turn", "?")
    action = str(entry.get("action", "?"))
    args = entry.get("args") or {}
    outcome = str(entry.get("outcome", ""))
    arg_str = ""
    if "x" in args and "y" in args:
        arg_str = f"({args['x']},{args['y']})"
    elif "direction" in args:
        arg_str = f"({args['direction']})"
    elif "buttons" in args:
        arg_str = f"({','.join(str(b) for b in args['buttons'])})"

    short_out = outcome[:50]
    m_json = re.search(r"\{.*\}", outcome)
    if m_json:
        try:
            obj = json.loads(m_json.group(0))
            if isinstance(obj, dict):
                if obj.get("warped"):
                    short_out = f"warped:{obj.get('from_map')}->{obj.get('to_map')}"
                elif obj.get("arrived"):
                    short_out = f"arrived({obj.get('steps_taken', 0)}steps)"
                elif "reason" in obj:
                    short_out = str(obj["reason"])
                elif "stopped_reason" in obj:
                    short_out = f"{obj['stopped_reason']}({obj.get('steps_completed', 0)}steps)"
                elif "error" in obj:
                    short_out = f"error:{str(obj['error'])[:35]}"
                elif "pressed" in obj:
                    short_out = f"pressed:{','.join(obj['pressed'])}"
        except Exception:
            pass
    return f"T{turn}:{action}{arg_str}->{short_out}"


def build_turn_prompt(
    *,
    turn: int,
    state: PearlGameState,
    tick: WatchdogTick,
    memory: MemoryStore,
    library: GameLibrary | None = None,
) -> str:
    """Build a compact, bounded per-turn user prompt from RAM + persistent memory."""
    pad = memory.get_scratchpad()
    if _is_poisoned_goal(pad.get("current_goal", ""), pad.get("sub_goal", "")):
        pad = memory.update_goal(
            current_goal="Advance Pokémon Pearl story through Sinnoh: go to Jubilife City and find your rival to give him a parcel",
            sub_goal="Go to Jubilife City (beyond Route 202, north of Sandgem Town) and find your rival to give him a parcel",
        )
    cur_map = state.overworld.get("map_id") if state.game_loaded else None
    kb_facts = memory.get_relevant_knowledge(map_id=cur_map, limit=6)
    reflections = memory.get_recent_reflections(limit=2, actionable_only=True)

    lines = [
        f"=== TURN {turn} | Progress Score: {tick.progress_score} (delta {tick.score_delta:+}) | Loop Penalty: -{tick.loop_penalty} | Stuck Turns: {tick.turns_since_progress} ===",
        "",
        "## RAM Summary",
        state.to_summary(),
        "",
        "## RAM JSON",
        state.to_json(),
    ]
    if state.game_loaded and state.battle.get("active"):
        battle_block = BattleAnalyzer(library).format_prompt_block(BattleAnalyzer(library).analyze_battle(state))
        if battle_block:
            lines.extend(["", battle_block])
    if state.game_loaded and state.ui_state == "overworld" and cur_map is not None:
        visited = memory.get_visited_tiles(int(cur_map))
        blocked = memory.get_blocked_tiles(int(cur_map))
        ascii_map = render_local_ascii_map(
            state,
            visited_tiles=visited,
            blocked_tiles=blocked,
        )
        lines.extend(["", "## Local Map", ascii_map])
        from action_macros import VALID_DIRECTIONS
        from fast_explorer import _find_nearest_frontier
        px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
        blocked_dirs = [
            f"{d} ({px + dx},{py + dy})"
            for d, (dx, dy) in VALID_DIRECTIONS.items()
            if (px + dx, py + dy) in blocked
        ]
        open_dirs = [
            d for d, (dx, dy) in VALID_DIRECTIONS.items()
            if (px + dx, py + dy) not in blocked
        ]
        if blocked_dirs:
            lines.append(f"Blocked Adjacent: {', '.join(blocked_dirs)} | Open Adjacent: {', '.join(open_dirs) or 'none'}")
        frontier = _find_nearest_frontier((px, py), visited, blocked, max_radius=30)
        if frontier is not None:
            lines.append(f"Suggested Unexplored Tile: navigate_to(x={frontier[0]}, y={frontier[1]})")
        warps = state.map_events.get("warps") or []
        if warps:
            visited_maps = memory.get_visited_maps()
            unvisited_w = [
                f"({w['x']},{w['y']})->{w.get('dest_map_name', w.get('dest_map_id'))} (Map {w['dest_map_id']})"
                for w in warps
                if int(w["dest_map_id"]) not in visited_maps
            ]
            visited_w = [
                f"({w['x']},{w['y']})->{w.get('dest_map_name', w.get('dest_map_id'))} (Map {w['dest_map_id']})"
                for w in warps
                if int(w["dest_map_id"]) in visited_maps
            ]
            if unvisited_w:
                lines.append(f"Unvisited Warps (PRIORITY enter_warp): {', '.join(unvisited_w[:4])}")
            if visited_w:
                lines.append(f"Already-Visited Warps: {', '.join(visited_w[:4])}")

    lines.extend([
        "",
        "## Scratchpad",
        f"- Goal: {pad['current_goal']}",
        f"- Sub-Goal: {pad['sub_goal']}",
    ])
    if pad["last_actions"]:
        recent = ", ".join(_summarize_action_entry(a) for a in pad["last_actions"][-5:])
        lines.append(f"- Recent Actions: {recent}")

    if kb_facts:
        lines.append("")
        lines.append("## Relevant Knowledge")
        for f in kb_facts:
            lines.append(f"- [{f['topic']}] {f['fact']}")

    if reflections:
        lines.append("")
        lines.append("## Recent Lessons")
        for r in reflections:
            for lesson in r["lessons"][:2]:
                lines.append(f"- (T{r['turn']} {r['trigger']}) {lesson}")

    recent_dialogs = memory.get_dialogues(limit=4)
    if recent_dialogs:
        lines.append("")
        lines.append("## Recent NPC/Object Dialogues")
        for d in recent_dialogs:
            lines.append(f"- [{d['map_name']} | {d['speaker']}]: \"{d['text'][:140]}\"")

    recent_press_a = (
        len(pad["last_actions"]) >= 4
        and all(
            a.get("action") == "press_sequence" and '"pressed":["A"]' in str(a.get("outcome", ""))
            for a in pad["last_actions"][-4:]
        )
    )
    recent_blocked_move = (
        len(pad["last_actions"]) >= 2
        and all(
            a.get("action") == "move_steps" and '"stopped_reason":"blocked"' in str(a.get("outcome", ""))
            for a in pad["last_actions"][-2:]
        )
    )
    recent_failed_nav = (
        len(pad["last_actions"]) >= 2
        and all(
            a.get("action") == "navigate_to"
            and any(err in str(a.get("outcome", "")) for err in ("too_many_obstacles", "no_path_found", "target_out_of_map_range"))
            for a in pad["last_actions"][-2:]
        )
    )
    cutscene_lock_hits = sum(
        1
        for a in pad["last_actions"][-6:]
        if a.get("action") in ("enter_warp", "navigate_to")
        and "ui_changed:cutscene_or_locked" in str(a.get("outcome", ""))
    )
    recent_cutscene_lock_loop = cutscene_lock_hits >= 2
    goal_coord_mismatch = False
    if state.game_loaded and state.ui_state == "overworld" and cur_map is not None:
        px_cur = state.overworld.get("x")
        py_cur = state.overworld.get("y")
        if px_cur is not None and py_cur is not None:
            for m_coord in re.finditer(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", f"{pad['current_goal']} {pad['sub_goal']}"):
                gx, gy = int(m_coord.group(1)), int(m_coord.group(2))
                if abs(gx - int(px_cur)) + abs(gy - int(py_cur)) > 80:
                    goal_coord_mismatch = True
                    break

    if tick.stuck_alert:
        lines.extend(["", tick.stuck_alert])
    elif goal_coord_mismatch:
        lines.extend([
            "",
            f"[HINT: Your goal mentions coordinates from another map, NOT Map {cur_map}. Do NOT call navigate_to on out-of-range coordinates — use enter_warp(x, y) on a W tile on THIS map first!]",
        ])
    elif state.ui_state in ("cutscene_or_locked", "dialogue", "title_or_intro"):
        lines.extend([
            "",
            f"[HINT: UI state is '{state.ui_state}' — movement tools are LOCKED. Call press_sequence(buttons=[\"A\"]) to advance, or wait_seconds(1.0) if fading.]",
        ])
    elif recent_cutscene_lock_loop and state.game_loaded and state.ui_state == "overworld":
        lines.extend([
            "",
            "[HINT: Repeated enter_warp/navigate_to calls are triggering ui_changed:cutscene_or_locked! STOP repeating that target and call explore_direction(direction='Up' or 'Right', max_steps=16) to leave the area.]",
        ])
    elif recent_failed_nav and state.game_loaded and state.ui_state == "overworld":
        lines.extend([
            "",
            "[HINT: Your recent navigate_to calls failed (obstacles/out-of-range). Use ONLY coordinates from the current Local Map, or call enter_warp(x, y) on an Unvisited Warp, or move_steps in an Open Adjacent direction!]",
        ])
    elif recent_blocked_move and state.game_loaded and state.ui_state == "overworld":
        last_dir = pad["last_actions"][-1].get("args", {}).get("direction", "that direction")
        lines.extend([
            "",
            f"[HINT: Your recent move_steps({last_dir}) calls were BLOCKED. Do NOT repeat move_steps({last_dir}) — call navigate_to(x, y) to the Suggested Unexplored Tile or enter_warp(x, y) on a W tile!]",
        ])
    elif recent_press_a and state.game_loaded and state.ui_state == "overworld" and not state.dialogue_text:
        lines.extend([
            "",
            "[HINT: You pressed A repeatedly in the overworld without triggering dialogue (you may be toggling a signpost). Do NOT press A again here — call move_steps or navigate_to toward an unexplored '?' tile or map exit!]",
        ])
    elif tick.turns_since_progress >= 3 and state.game_loaded and cur_map is not None:
        visited_maps = memory.get_visited_maps()
        warps = state.map_events.get("warps") or []
        unvisited_warps = [w for w in warps if int(w["dest_map_id"]) not in visited_maps]
        if unvisited_warps:
            w0 = unvisited_warps[0]
            lines.extend([
                "",
                f"[HINT: You are losing score to loop penalties on this map. Call enter_warp(x={w0['x']}, y={w0['y']}) to explore unvisited {w0.get('dest_map_name', w0['dest_map_id'])}!]",
            ])
        elif int(cur_map) == 411:
            lines.extend([
                "",
                "[HINT: All houses in Twinleaf Town are already visited. Do NOT re-enter house doors — head NORTH (Up) toward the top exit around (111,864)..(113,864) to reach Route 201!]",
            ])
        elif int(cur_map) == 342:
            lines.extend([
                "",
                "[HINT: You are on Route 201 (Map 342). Call explore_direction('Right', max_steps=20) to push EAST toward Sandgem Town, or explore_direction('Left', max_steps=20) toward Lake Verity.]",
            ])
        elif warps and int(cur_map) in (412, 413, 414, 415, 416, 417):
            # Prefer exiting to Twinleaf Town (411) or downstairs (1F) rather than bouncing upstairs.
            exit_w = sorted(
                warps,
                key=lambda w: (0 if int(w["dest_map_id"]) == 411 else 1, -len(memory.get_visited_tiles(int(w["dest_map_id"])))),
            )[0]
            lines.extend([
                "",
                f"[HINT: Exit this indoor room via enter_warp(x={exit_w['x']}, y={exit_w['y']}) toward {exit_w.get('dest_map_name', exit_w['dest_map_id'])}!]",
            ])

    lines.extend(["", "Inspect the screenshot and RAM state above, then call the best tool(s) to advance."])
    return "\n".join(lines)


def _extract_json_block(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def run_reflection(
    *,
    turn: int,
    trigger: str,
    state: PearlGameState,
    ollama: OllamaClient,
    mcp: MCPStdioClient | Any,
    memory: MemoryStore,
    model: str,
    think: bool | None = None,
    num_ctx: int = 8192,
    num_predict: int = 2048,
) -> dict[str, Any]:
    """Pause gameplay, review trajectory, extract 1-3 lessons, and update Knowledge Base."""
    try:
        mcp.call_tool("pause", {})
    except Exception:
        pass

    try:
        trajectory = memory.get_recent_turns(limit=25)
        pad = memory.get_scratchpad()
        recent_dialogs = memory.get_dialogues(limit=8)
        traj_lines = [
            f"T{t['turn']} | {t['ui_state']} Map={t['map_id']} ({t['x']},{t['y']}) Score={t['progress_score']} | {t['action_name']} -> {t['outcome'][:80]}"
            for t in trajectory
        ]
        dlg_lines = [
            f"- [{d['map_name']} | {d['speaker']}]: \"{d['text'][:160]}\""
            for d in recent_dialogs
        ]
        map_context_lines: list[str] = []
        if state.game_loaded and state.ui_state == "overworld":
            cur_mid = int(state.overworld.get("map_id", 0))
            px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
            visited_set = memory.get_visited_tiles(cur_mid)
            blocked_set = memory.get_blocked_tiles(cur_mid)
            from fast_explorer import _find_nearest_frontier
            frontier = _find_nearest_frontier((px, py), visited_set, blocked_set, max_radius=30)
            warps_str = ", ".join(
                f"({w['x']},{w['y']})->{w.get('dest_map_name', w.get('dest_map_id'))}"
                for w in (state.map_events.get("warps") or [])[:6]
            )
            npcs_str = ", ".join(
                f"NPC#{n['id']}@({n['x']},{n['y']})"
                for n in (state.map_events.get("npcs") or [])[:6]
            )
            map_context_lines = [
                f"Map Context: Map {cur_mid} | Pos=({px},{py}) | Visited={len(visited_set)} | Blocked={len(blocked_set)}",
                f"Known Warps: {warps_str or 'none'}",
                f"Known NPCs: {npcs_str or 'none'}",
                f"Nearest Unexplored Frontier: {frontier if frontier else 'none'}",
            ]
        prompt = (
            f"Reflection Trigger: {trigger} at Turn {turn}.\n"
            f"Current Goal: {pad['current_goal']} | Sub-Goal: {pad['sub_goal']}\n"
            f"Current State: {state.to_summary()}\n"
            + ("\n".join(map_context_lines) + "\n\n" if map_context_lines else "\n")
            + ("Recent Dialogues:\n" + "\n".join(dlg_lines) + "\n\n" if dlg_lines else "")
            + "Last trajectory:\n"
            + ("\n".join(traj_lines) if traj_lines else "(no turns recorded)")
            + "\n\nRespond ONLY with valid JSON:\n"
            '{"summary": "short 1-2 sentence summary", "lessons": ["lesson 1", "lesson 2"], '
            '"new_goal": "optional high-level Sinnoh story goal WITHOUT raw (x,y) coords", '
            '"new_sub_goal": "optional immediate next sub-goal"}'
        )

        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if trigger == "stall_15":
            shot = _capture_screenshot_b64(mcp, 256)
            if shot:
                user_msg["images"] = [shot]

        resp = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are reflecting on your Pokémon Pearl (Sinnoh) gameplay trajectory to extract 1-3 concrete, "
                        "actionable lessons. Name specific (x, y) warp, NPC, or frontier coordinates from Map Context, "
                        "or concrete battle/menu actions. NEVER output generic platitudes like 'route planning is unreliable', "
                        "'visual confirmation is crucial', or 'assess the environment'. Never invent Kanto locations."
                    ),
                },
                user_msg,
            ],
            tools=None,
            think=think,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )
        raw_text = (resp.get("message", {}).get("content", "") or "").strip()
        parsed = _extract_json_block(raw_text)

        if parsed:
            summary = str(parsed.get("summary") or f"Reflection ({trigger}) at turn {turn}")
            lessons_raw = parsed.get("lessons") or []
            lessons = [str(l).strip() for l in lessons_raw if str(l).strip()][:3]
            new_goal = parsed.get("new_goal")
            new_sub = parsed.get("new_sub_goal")
        else:
            summary = raw_text[:300] or f"Reflection ({trigger}) at turn {turn}"
            lessons = [summary]
            new_goal = None
            new_sub = None

        cur_map = state.overworld.get("map_id") if state.game_loaded else None
        scores = [float(t.get("progress_score", 0.0)) for t in trajectory]
        stagnant_periodic = (
            trigger == "periodic_50"
            and len(scores) >= 2
            and (max(scores) - min(scores)) <= 5.0
        )
        from memory_store import _is_generic_platitude
        memory.add_reflection(turn=turn, trigger=trigger, summary=summary, lessons=lessons)
        if not stagnant_periodic:
            for lesson in lessons:
                if not _is_generic_platitude(lesson):
                    memory.add_knowledge(topic="reflection", fact=lesson, map_id=cur_map, source="reflection")
        # Keep the main story current_goal anchored during stagnant periodic reflections
        # and never let raw (x, y) coordinates hijack the long-term current_goal.
        goal_has_coords = bool(new_goal and re.search(r"\(\s*\d+\s*,\s*\d+\s*\)", str(new_goal)))
        allow_new_goal = bool(new_goal and not stagnant_periodic and not goal_has_coords)
        if new_sub or allow_new_goal:
            memory.update_goal(
                current_goal=str(new_goal) if allow_new_goal else None,
                sub_goal=new_sub,
            )
        memory.export_markdown()
        return {"turn": turn, "trigger": trigger, "summary": summary, "lessons": lessons}
    finally:
        try:
            mcp.call_tool("resume", {})
        except Exception:
            pass


def _capture_screenshot_b64(mcp: Any, max_width: int) -> str | None:
    args: dict[str, Any] = {"screen": "both"}
    if max_width > 0:
        args["max_width"] = max_width
    try:
        res = mcp.call_tool("take_screenshot", args)
        for block in res.get("content", []):
            if block.get("type") == "image" and block.get("data"):
                return str(block["data"])
    except Exception:
        pass
    return None


def _record_overworld_warps(state: PearlGameState, memory: MemoryStore) -> None:
    """Persist newly seen map warps into shared long-term knowledge after map_events stabilize."""
    if not state.game_loaded or state.ui_state != "overworld":
        setattr(memory, "_prev_stable_warp_map_id", None)
        return
    map_id = state.overworld.get("map_id")
    if map_id is None:
        setattr(memory, "_prev_stable_warp_map_id", None)
        return
    mid = int(map_id)
    if getattr(memory, "_prev_stable_warp_map_id", None) != mid:
        # Wait 1 overworld turn after map transition so map_events in RAM finishes updating.
        setattr(memory, "_prev_stable_warp_map_id", mid)
        return
    px = state.overworld.get("x")
    py = state.overworld.get("y")
    map_name = state.overworld.get("map_name", f"Map#{mid}")
    for w in state.map_events.get("warps") or []:
        dest_id = int(w["dest_map_id"])
        if dest_id == mid:
            continue
        wx, wy = int(w["x"]), int(w["y"])
        if px is not None and py is not None and (abs(wx - int(px)) + abs(wy - int(py)) > 80):
            continue
        memory.add_knowledge(
            topic="warp",
            fact=f"In {map_name} (Map {mid}), warp at ({wx},{wy}) leads to {w['dest_map_name']} (Map {dest_id}).",
            map_id=mid,
            source=f"worker:{memory.worker_id}",
        )


def run_single_turn(
    *,
    turn: int,
    ollama: OllamaClient,
    mcp: Any,
    ram_reader: PokemonPearlRAMReader,
    macros: ActionMacros,
    library: GameLibrary,
    memory: MemoryStore,
    watchdog: ProgressWatchdog,
    model: str,
    native_tools: bool,
    screenshot_max_width: int = 256,
    use_screenshot: bool = True,
    think: bool | None = None,
    num_ctx: int = 8192,
    num_predict: int = 2048,
    vis_html_path: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute one complete Perceive -> Watchdog -> (Reflect) -> Think -> Act -> Record turn."""
    state = ram_reader.read_state()
    if state.game_loaded and state.ui_state == "battle" and watchdog.turns_since_progress >= 4:
        opp_now = (state.battle or {}).get("opponent")
        if (opp_now is None or int(opp_now.get("hp", 0)) == 0) and ram_reader.probe_stale_battle():
            state = ram_reader.read_state()
    tick = watchdog.on_turn(turn, state)
    if state.ui_state == "emulator_unavailable":
        macros.wait_seconds(0.5)
        return {
            "turn": turn,
            "ui_state": state.ui_state,
            "progress_score": tick.progress_score,
            "turns_since_progress": tick.turns_since_progress,
            "stuck_alert": False,
            "reflection": None,
            "actions": [],
            "outcome": "wait:emulator_unavailable",
        }
    log_dialogue_if_present(state, memory, turn)
    _record_overworld_warps(state, memory)

    # Auto-rollback if trapped for >= 30 turns with repeated blocked/obstacle/cutscene failures.
    if watchdog.turns_since_progress >= 30:
        last_actions = memory.get_scratchpad().get("last_actions") or []
        recent_10 = last_actions[-10:]
        recent_5 = last_actions[-5:]
        _stuck_markers = ("blocked_all_sides", "too_many_obstacles", "no_path_found", "not_in_overworld:cutscene_or_locked")
        if (
            len(recent_5) >= 5
            and not any(a.get("action") == "load_state" for a in recent_10)
            and all(any(m in str(a.get("outcome", "")) for m in _stuck_markers) for a in recent_5)
        ):
            sdir = getattr(watchdog, "savestate_dir", None)
            if sdir and Path(sdir).is_dir():
                rings = sorted(Path(sdir).glob("ring_*.ml1"), key=lambda p: p.stat().st_mtime, reverse=True)
                if rings:
                    ring_path = rings[(turn // 10) % len(rings)]
                    try:
                        rb_res = mcp.call_tool("load_state", {"path": str(ring_path)})
                        if not rb_res.get("isError"):
                            if hasattr(watchdog, "on_rollback"):
                                watchdog.on_rollback()
                            rb_out = f"stuck_rollback:{ring_path.name}"
                            memory.record_action(turn, "load_state", {"path": str(ring_path)}, rb_out)
                            cur_map = state.overworld.get("map_id") if state.game_loaded else None
                            cur_x = state.overworld.get("x") if state.game_loaded else None
                            cur_y = state.overworld.get("y") if state.game_loaded else None
                            memory.record_turn(
                                turn=turn,
                                map_id=cur_map,
                                x=cur_x,
                                y=cur_y,
                                ui_state=state.ui_state,
                                progress_score=tick.progress_score,
                                action_name="load_state",
                                action_args={"path": str(ring_path)},
                                outcome=rb_out,
                            )
                            return {
                                "turn": turn,
                                "ui_state": state.ui_state,
                                "progress_score": tick.progress_score,
                                "turns_since_progress": watchdog.turns_since_progress,
                                "stuck_alert": True,
                                "reflection": None,
                                "actions": [{"name": "load_state", "arguments": {"path": str(ring_path)}}],
                                "outcome": rb_out,
                            }
                    except Exception:
                        pass

    reflection_result = None
    if tick.reflection_trigger:
        reflection_result = run_reflection(
            turn=turn,
            trigger=tick.reflection_trigger,
            state=state,
            ollama=ollama,
            mcp=mcp,
            memory=memory,
            model=model,
            think=think,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )

    if native_tools:
        sys_content = BASE_SYSTEM_PROMPT if use_screenshot else RAM_ONLY_SYSTEM_PROMPT
    else:
        sys_content = build_prompt_tool_system(AGENT_TOOLS)
    user_prompt = build_turn_prompt(turn=turn, state=state, tick=tick, memory=memory, library=library)
    shot_b64 = _capture_screenshot_b64(mcp, screenshot_max_width) if (use_screenshot or vis_html_path) else None

    if vis_html_path:
        try:
            from map_visualizer import write_map_html

            write_map_html(
                vis_html_path,
                state=state,
                memory=memory,
                screenshot_b64=shot_b64,
                turn=turn,
                progress_score=tick.progress_score,
            )
        except Exception:
            pass

    user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
    if use_screenshot and shot_b64:
        user_msg["images"] = [shot_b64]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_content},
        user_msg,
    ]

    ollama_tools = mcp_tools_to_ollama(AGENT_TOOLS) if native_tools else None
    resp = ollama.chat(
        model=model,
        messages=messages,
        tools=ollama_tools,
        think=think,
        num_ctx=num_ctx,
        num_predict=num_predict,
    )
    def _extract_calls(r: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
        amsg = r.get("message", {})
        cnt = amsg.get("content", "") or ""
        raw_tc = amsg.get("tool_calls") or []
        calls: list[dict[str, Any]] = []
        if native_tools and raw_tc:
            for tc in raw_tc:
                fn = tc.get("function", {})
                fn_args = fn.get("arguments") or {}
                if isinstance(fn_args, str):
                    try:
                        fn_args = json.loads(fn_args)
                    except json.JSONDecodeError:
                        fn_args = {}
                calls.append({"name": fn.get("name", ""), "arguments": fn_args})
        else:
            calls = parse_prompt_tool_calls(cnt)
        return calls, amsg, cnt

    parsed_calls, assistant_msg, content = _extract_calls(resp)
    if not parsed_calls and resp.get("done_reason") == "length":
        terse_msg = {"role": "user", "content": user_prompt + "\n\nRespond IMMEDIATELY with a single tool call. No long reasoning."}
        resp = ollama.chat(
            model=model,
            messages=[{"role": "system", "content": sys_content}, terse_msg],
            tools=ollama_tools,
            think=think,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )
        parsed_calls, assistant_msg, content = _extract_calls(resp)

    outcomes: list[str] = []
    last_action_name = "none"
    last_action_args: dict[str, Any] = {}

    if not parsed_calls:
        if state.ui_state in ("dialogue", "cutscene_or_locked", "title_or_intro"):
            parsed_calls = [{"name": "press_sequence", "arguments": {"buttons": ["A"]}}]
        elif state.game_loaded and state.ui_state == "overworld" and watchdog.same_pos_streak >= 2:
            from fast_explorer import _find_nearest_frontier
            cur_mid = state.overworld.get("map_id")
            px, py = state.overworld.get("x"), state.overworld.get("y")
            if cur_mid is not None and px is not None and py is not None:
                frontier = _find_nearest_frontier(
                    (int(px), int(py)),
                    memory.get_visited_tiles(int(cur_mid)),
                    memory.get_blocked_tiles(int(cur_mid)),
                    max_radius=30,
                )
                if frontier is not None:
                    parsed_calls = [{"name": "navigate_to", "arguments": {"x": frontier[0], "y": frontier[1], "max_steps": 20, "run": True}}]

    if not parsed_calls:
        outcomes.append(f"no_tool_call: {content[:120]}")
        if verbose:
            done_reason = resp.get("done_reason")
            thinking_snip = (assistant_msg.get("thinking") or "")[:200]
            sys.stderr.write(
                f"[T{turn}] no_tool_call (done_reason={done_reason}) thinking={thinking_snip!r}\n"
            )
    else:
        for call in parsed_calls[:3]:
            tname = call["name"]
            targs = dict(call.get("arguments") or {})
            # Break out of repeated dead tap_screen loops in battle (e.g., tapping Move 1 while text is waiting).
            if (
                tname == "tap_screen"
                and state.game_loaded
                and state.ui_state == "battle"
                and watchdog.stuck_action_streak >= 2
            ):
                recent_acts = memory.get_scratchpad().get("last_actions", [])[-3:]
                same_tap_hits = sum(
                    1
                    for a in recent_acts
                    if a.get("action") == "tap_screen"
                    and (a.get("args") or {}).get("x") == targs.get("x")
                    and (a.get("args") or {}).get("y") == targs.get("y")
                )
                if same_tap_hits >= 2:
                    tname = "press_sequence"
                    targs = {"buttons": ["B", "A", "A"], "hold_frames": 4}

            # Escalate when A-only presses loop forever (Yes/No prompt, learn-move, nickname, etc.).
            if tname == "press_sequence" and list(targs.get("buttons") or []) == ["A"]:
                a_run = 0
                for a in reversed(memory.get_scratchpad().get("last_actions", [])):
                    if a.get("action") == "press_sequence" and '"pressed":["A"]' in str(a.get("outcome", "")):
                        a_run += 1
                    else:
                        break
                if a_run >= 8:
                    phase = (a_run - 8) // 4 % 4
                    targs = {
                        "buttons": [
                            ["B", "B"],
                            ["Down", "A"],
                            ["B", "A"],
                            ["Up", "A"],
                        ][phase],
                        "hold_frames": 4,
                    }

            # Break out of repeated explore_direction(..., blocked_all_sides) in the same direction.
            if (
                tname == "explore_direction"
                and state.game_loaded
                and state.ui_state == "overworld"
            ):
                req_dir = str(targs.get("direction", "Up")).strip().capitalize()
                recent_acts = memory.get_scratchpad().get("last_actions", [])[-3:]
                same_dir_blocked = sum(
                    1
                    for a in recent_acts
                    if a.get("action") == "explore_direction"
                    and str((a.get("args") or {}).get("direction", "")).strip().capitalize() == req_dir
                    and "blocked_all_sides" in str(a.get("outcome", ""))
                )
                if same_dir_blocked >= 2:
                    perp = ("Up", "Down") if req_dir in ("Left", "Right") else ("Right", "Left")
                    # Avoid picking a direction that just bounced across a map border in recent turns.
                    recent_map_dirs = {
                        str((a.get("args") or {}).get("direction", "")).strip().capitalize()
                        for a in memory.get_scratchpad().get("last_actions", [])[-6:]
                        if "map_changed:" in str(a.get("outcome", ""))
                    }
                    choices = [d for d in perp if d not in recent_map_dirs] or list(perp)
                    targs["direction"] = choices[(turn // 3) % len(choices)]

            # Break out of hard-blocked pockets (blocked_all_sides / too_many_obstacles) in overworld.
            if (
                state.game_loaded
                and state.ui_state == "overworld"
                and watchdog.same_pos_streak >= 6
            ):
                recent_acts = memory.get_scratchpad().get("last_actions", [])[-6:]
                hard_block_hits = sum(
                    1
                    for a in recent_acts
                    if any(b in str(a.get("outcome", "")) for b in ("blocked_all_sides", "too_many_obstacles"))
                )
                if hard_block_hits >= 2:
                    rolled_back = False
                    if watchdog.same_pos_streak >= (6 if hard_block_hits >= 4 else 10):
                        sdir = getattr(watchdog, "savestate_dir", None)
                        if sdir and Path(sdir).is_dir():
                            rings = sorted(Path(sdir).glob("ring_*.ml1"), key=lambda p: p.stat().st_mtime, reverse=True)
                            if rings:
                                try:
                                    rb_res = mcp.call_tool("load_state", {"path": str(rings[0])})
                                    if not rb_res.get("isError"):
                                        watchdog.on_rollback()
                                        outcomes.append(f"rollback={rings[0].name}")
                                        last_action_name = "load_state"
                                        last_action_args = {"path": str(rings[0])}
                                        rolled_back = True
                                except Exception:
                                    pass
                    if rolled_back:
                        break
                    last_act_name = recent_acts[-1].get("action") if recent_acts else None
                    if last_act_name != "press_sequence":
                        tname = "press_sequence"
                        targs = {"buttons": ["B", "B", "B"], "hold_frames": 4}
                    else:
                        esc_dir = ("Right", "Up", "Left", "Down")[turn % 4]
                        tname = "explore_direction"
                        targs = {"direction": esc_dir, "max_steps": 16, "run": True}

            # Break out of cutscene_or_locked ping-pong loops on repeated enter_warp/navigate_to
            if (
                tname in ("enter_warp", "navigate_to")
                and state.game_loaded
                and state.ui_state == "overworld"
            ):
                recent_acts = memory.get_scratchpad().get("last_actions", [])[-6:]
                cutscene_lock_hits = sum(
                    1
                    for a in recent_acts
                    if a.get("action") in ("enter_warp", "navigate_to")
                    and "ui_changed:cutscene_or_locked" in str(a.get("outcome", ""))
                )
                same_target_fails = sum(
                    1
                    for a in recent_acts
                    if a.get("action") == tname
                    and (a.get("args") or {}).get("x") == targs.get("x")
                    and (a.get("args") or {}).get("y") == targs.get("y")
                    and any(
                        bad in str(a.get("outcome", ""))
                        for bad in ("\"warped\":false", "\"arrived\":false", "too_many_obstacles", "max_steps_reached")
                    )
                )
                if cutscene_lock_hits >= 2 or (watchdog.turns_since_progress >= 8 and same_target_fails >= 2):
                    esc_dir = ("Up", "Right", "Left", "Down")[(turn // 2) % 4]
                    tname = "explore_direction"
                    targs = {"direction": esc_dir, "max_steps": 16, "run": True}

            # Auto-escape missing coords on navigate_to/enter_warp immediately, or repeated blocked/oscillating moves.
            missing_coords = tname in ("navigate_to", "enter_warp") and (
                targs.get("x") is None or targs.get("y") is None
            )
            osc_streak = int(getattr(watchdog, "oscillation_streak", 0))
            talk_repeat = False
            if tname == "talk_npc" and state.game_loaded and state.ui_state == "overworld":
                recent_talks = memory.get_scratchpad().get("last_actions", [])[-4:]
                talk_repeat = sum(
                    1
                    for a in recent_talks
                    if a.get("action") == "talk_npc"
                    and (a.get("args") or {}).get("npc_id") == targs.get("npc_id")
                ) >= 2
            if (
                tname in ("move_steps", "navigate_to", "enter_warp", "talk_npc")
                and state.game_loaded
                and state.ui_state == "overworld"
                and (missing_coords or talk_repeat or watchdog.same_pos_streak >= 2 or osc_streak >= 4)
            ):
                from action_macros import VALID_DIRECTIONS, _canonical_direction
                from fast_explorer import _find_nearest_frontier
                try:
                    cur_mid = int(state.overworld["map_id"])
                    px, py = int(state.overworld["x"]), int(state.overworld["y"])
                    should_escape = missing_coords or talk_repeat
                    if not should_escape and tname == "move_steps":
                        dname = _canonical_direction(str(targs.get("direction", "Down")))
                        dx, dy = VALID_DIRECTIONS[dname]
                        should_escape = (px + dx, py + dy) in memory.get_blocked_tiles(cur_mid)
                    elif not should_escape and tname == "navigate_to":
                        tx, ty = targs.get("x"), targs.get("y")
                        if tx is None or ty is None or abs(int(tx) - px) + abs(int(ty) - py) > 80:
                            should_escape = True
                        elif watchdog.same_pos_streak >= 4 or osc_streak >= 4:
                            should_escape = True
                    elif not should_escape and tname == "enter_warp":
                        if targs.get("x") is None or targs.get("y") is None:
                            should_escape = True
                        elif watchdog.same_pos_streak >= 4:
                            should_escape = True
                    if should_escape:
                        visited_maps = memory.get_visited_maps()
                        warps = state.map_events.get("warps") or []
                        unvisited_warp = next((w for w in warps if int(w["dest_map_id"]) not in visited_maps), None)
                        visited_set = memory.get_visited_tiles(cur_mid)
                        blocked_set = memory.get_blocked_tiles(cur_mid)
                        frontier = _find_nearest_frontier((px, py), visited_set, blocked_set, max_radius=30)
                        if unvisited_warp is not None and (tname != "enter_warp" or missing_coords):
                            tname = "enter_warp"
                            targs = {"x": int(unvisited_warp["x"]), "y": int(unvisited_warp["y"]), "max_steps": 20}
                        elif frontier is not None:
                            tname = "navigate_to"
                            targs = {"x": frontier[0], "y": frontier[1], "max_steps": 20, "run": True}
                        elif warps and (tname != "enter_warp" or missing_coords):
                            w0 = sorted(
                                warps,
                                key=lambda w: (0 if int(w["dest_map_id"]) == 411 else 1, -len(memory.get_visited_tiles(int(w["dest_map_id"])))),
                            )[0]
                            tname = "enter_warp"
                            targs = {"x": int(w0["x"]), "y": int(w0["y"]), "max_steps": 20}
                except Exception:
                    pass
            last_action_name = tname
            last_action_args = targs
            try:
                res = dispatch_agent_tool(
                    tname,
                    targs,
                    macros=macros,
                    library=library,
                    memory=memory,
                    state=state,
                    turn_num=turn,
                )
                if (
                    tname in ("move_steps", "explore_direction", "navigate_to")
                    and isinstance(res, dict)
                    and str(res.get("stopped_reason") or res.get("reason") or "").startswith("map_changed:")
                ):
                    cur_pair = str(res.get("stopped_reason") or res.get("reason")).split(":", 1)[1]
                    prev_hits = sum(
                        1
                        for a in memory.get_scratchpad().get("last_actions", [])[-8:]
                        if "map_changed:" in str(a.get("outcome", ""))
                    )
                    if prev_hits >= 3:
                        res["warning"] = (
                            f"PING-PONG: you keep crossing a warp ({cur_pair}). That door/edge is NOT the way "
                            "forward. Stay on this map and head AWAY from that tile (different direction, "
                            "at least 6 tiles), or use navigate_to to a far unexplored tile."
                        )
                out_str = json.dumps(res, separators=(",", ":"))
                if (
                    tname in ("move_steps", "explore_direction", "navigate_to")
                    and state.game_loaded
                    and isinstance(res, dict)
                ):
                    stop_r = str(res.get("stopped_reason") or res.get("reason") or "")
                    if stop_r.startswith("map_changed:"):
                        try:
                            from_id_s, to_id_s = stop_r.split(":", 1)[1].split("->")
                            from_id, to_id = int(from_id_s), int(to_id_s)
                            from_name = state.overworld.get("map_name") or f"Map#{from_id}"
                            to_name = ram_reader._resolve_map_name(to_id) if hasattr(ram_reader, "_resolve_map_name") else f"Map#{to_id}"
                            d_hint = targs.get("direction") or "across border"
                            px_s, py_s = state.overworld.get("x"), state.overworld.get("y")
                            memory.add_knowledge(
                                topic="map_border",
                                fact=f"From {from_name} (Map {from_id}), heading {d_hint} near ({px_s},{py_s}) leads to {to_name} (Map {to_id}).",
                                map_id=from_id,
                                source=f"worker:{memory.worker_id}",
                            )
                        except Exception:
                            pass
            except Exception as exc:
                out_str = f"error: {exc}"
            outcomes.append(f"{tname}={out_str[:180]}")
            if verbose:
                sys.stderr.write(f"[T{turn}] {tname}({targs}) -> {out_str[:200]}\n")

    combined_outcome = "; ".join(outcomes)
    cur_map = state.overworld.get("map_id") if state.game_loaded else None
    cur_x = state.overworld.get("x") if state.game_loaded else None
    cur_y = state.overworld.get("y") if state.game_loaded else None

    memory.record_action(turn, last_action_name, last_action_args, combined_outcome)
    memory.record_turn(
        turn=turn,
        map_id=cur_map,
        x=cur_x,
        y=cur_y,
        ui_state=state.ui_state,
        progress_score=tick.progress_score,
        action_name=last_action_name,
        action_args=last_action_args,
        outcome=combined_outcome,
        prompt_text=user_prompt,
        assistant_thought=(assistant_msg.get("thinking") or content or "")[:1500],
        tool_calls=parsed_calls[:3],
        score_delta=tick.score_delta,
        model_name=model,
        profile_id=getattr(ram_reader.profile, "profile_id", "pearl_usa_rev5"),
    )

    return {
        "turn": turn,
        "ui_state": state.ui_state,
        "progress_score": tick.progress_score,
        "turns_since_progress": tick.turns_since_progress,
        "stuck_alert": tick.stuck_alert is not None,
        "reflection": reflection_result,
        "actions": parsed_calls[:3],
        "outcome": combined_outcome,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous Play & Investigate Mode agent for Pokémon Pearl.")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", os.environ.get("OLLAMA_MODEL", "qwen3:14b")))
    parser.add_argument("--provider", choices=["auto", "ollama", "openai", "gemini"], default=os.environ.get("LLM_PROVIDER", "auto"))
    parser.add_argument("--ollama-url", "--api-url", dest="api_url", default=os.environ.get("LLM_API_URL", os.environ.get("OPENAI_BASE_URL", os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--mcp-host", default=os.environ.get("MELONDS_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--mcp-port", type=int, default=int(os.environ.get("MELONDS_MCP_PORT", "7878")))
    parser.add_argument("--max-turns", type=int, default=0, help="Max turns to run (0 = run indefinitely).")
    parser.add_argument("--memory-db", default=str(DEFAULT_STATE_DIR / "agent_memory.sqlite"))
    parser.add_argument("--worker-id", default="default", help="Unique worker ID for shared SQLite memory.")
    parser.add_argument("--savestate-dir", default=str(DEFAULT_STATE_DIR / "savestates"))
    parser.add_argument("--savestate-interval", type=float, default=60.0)
    parser.add_argument("--stuck-turns", type=int, default=40)
    parser.add_argument("--reflect-every", type=int, default=50)
    parser.add_argument("--screenshot-max-width", type=int, default=256)
    parser.add_argument("--no-screenshot", "--ram-only", dest="no_screenshot", action="store_true", help="RAM-only mode (do not send screenshots to Ollama).")
    parser.add_argument("--fast-forward", action="store_true", help="Enable melonDS fast-forward + shorter macro waits.")
    parser.add_argument("--vis-html", help="Optional HTML file path to write the live AI map overlay each turn.")
    parser.add_argument("--num-predict", type=int, default=4096, help="Max tokens per Ollama response (keep >=2048 for thinking VLMs).")
    parser.add_argument("--tool-mode", choices=["auto", "native", "prompt"], default="auto")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--profile", help="GameProfile ID (e.g. pearl_usa_rev5, auto) or JSON file overriding offsets.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    memory = MemoryStore(args.memory_db, worker_id=args.worker_id)
    library = GameLibrary(memory_store=memory)
    ollama = create_llm_client(
        provider=args.provider,
        model=args.model,
        base_url=args.api_url,
        api_key=args.api_key,
    )
    mcp = MCPStdioClient(args.mcp_host, args.mcp_port)

    try:
        mcp.start()
        if args.profile and args.profile.strip().lower() == "auto":
            detected, meta = detect_profile_from_ram(mcp)
            profile = detected or PearlMemoryProfile()
            print(f"[play_agent] Auto-detected profile: {meta}")
        elif args.profile:
            profile = get_profile(args.profile)
        else:
            profile = PearlMemoryProfile()
        if args.fast_forward:
            try:
                mcp.call_tool("set_speed", {"fast_forward": True, "limit_fps": False})
            except Exception:
                pass
        caps = ollama.get_capabilities(args.model)
        native_tools = ("tools" in caps) if args.tool_mode == "auto" else (args.tool_mode == "native")
        think_param: bool | None = (True if args.think else False) if "thinking" in caps else None

        ram_reader = PokemonPearlRAMReader(mcp, library=library, profile=profile)
        macros = ActionMacros(mcp, ram_reader, memory, frame_sleep=0.004 if args.fast_forward else 1.0 / 60.0)
        watchdog = ProgressWatchdog(
            mcp,
            memory,
            savestate_dir=args.savestate_dir,
            savestate_interval_sec=args.savestate_interval,
            stuck_threshold_turns=args.stuck_turns,
            reflect_interval_turns=args.reflect_every,
        )

        print(
            f"[play_agent] Connected {args.model} to melonDS ({args.mcp_host}:{args.mcp_port}) "
            f"| native_tools={native_tools} | db={args.memory_db}"
        )

        turn = 1
        while not stop_requested:
            if args.max_turns > 0 and turn > args.max_turns:
                break
            try:
                info = run_single_turn(
                    turn=turn,
                    ollama=ollama,
                    mcp=mcp,
                    ram_reader=ram_reader,
                    macros=macros,
                    library=library,
                    memory=memory,
                    watchdog=watchdog,
                    model=args.model,
                    native_tools=native_tools,
                    screenshot_max_width=args.screenshot_max_width,
                    use_screenshot=not args.no_screenshot,
                    think=think_param,
                    num_ctx=args.num_ctx,
                    num_predict=args.num_predict,
                    vis_html_path=args.vis_html,
                    verbose=args.verbose,
                )
                print(
                    f"[Turn {info['turn']}] ui={info['ui_state']} score={info['progress_score']} "
                    f"stuck={info['turns_since_progress']} -> {info['outcome'][:120]}"
                )
            except (TimeoutError, RuntimeError) as exc:
                sys.stderr.write(f"[Turn {turn}] LLM error/timeout ({exc}); retrying next turn...\n")
            turn += 1

        memory.export_markdown()
        return 0
    finally:
        memory.export_markdown()
        memory.close()
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
