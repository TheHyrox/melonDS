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
from battle_controller import battle_switch, battle_use_item, decide_move_learn, throw_pokeball
from battle_engine import BattleAnalyzer
from game_profiles import detect_profile_from_ram, get_profile
from intro_controller import choose_starter, type_name
from library import GameLibrary
from llm_client import GeminiClient, create_llm_client
from memory_store import MemoryStore
from navigator import OverworldNavigator, format_typed_exits
from ollama_agent import (
    DirectEmulatorMCPAdapter,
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
from team_architect import TeamArchitect
from town_macros import buy_items_at_mart, heal_at_pokemon_center, use_field_hm
from watchdog import ProgressWatchdog, WatchdogTick

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[3] / "reports" / "pearl_agent"

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "go_to_connected_map",
        "description": "Walk deterministically to an adjacent connected route or town via an Open Road Exit (border crossing) or connecting gate/cave, verifying the map change in RAM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_map_name": {"type": "string", "description": "Name or Map ID of the connected map (e.g. 'Route 202', 'Sandgem Town', 'Jubilife City')."},
                "max_steps": {"type": "integer", "description": "Maximum steps to attempt (1..80)."},
            },
            "required": ["target_map_name"],
        },
    },
    {
        "name": "enter_building",
        "description": "Walk to a Building Door / Warp (Pokémon Center, Poké Mart, Lab, House, Gym, Cave, or 'exit' to leave an interior) and step inside.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "building_name": {"type": "string", "description": "Building or destination name (e.g. \"Professor Rowan's Lab\", 'Pokémon Center', 'exit')."},
                "max_steps": {"type": "integer", "description": "Maximum steps to attempt (1..60)."},
            },
            "required": ["building_name"],
        },
    },
    {
        "name": "interact_target",
        "description": "Walk adjacent to an NPC or interactable object at (x, y), face it, and press A to talk or inspect.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Target X coordinate."},
                "y": {"type": "integer", "description": "Target Y coordinate."},
                "max_steps": {"type": "integer", "description": "Maximum steps to attempt (1..60)."},
            },
            "required": ["x", "y"],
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
    {
        "name": "battle_use_item",
        "description": "Use a medicine or battle item from the Battle Bag (e.g. 'Potion', 'Super Potion', 'Antidote') on a party slot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_name": {"type": "string", "description": "Name of the item in Bag (e.g. 'Potion', 'Full Restore')."},
                "target_slot": {"type": "integer", "description": "Optional party slot (1..6) to heal (defaults to active Pokémon)."},
            },
            "required": ["item_name"],
        },
    },
    {
        "name": "throw_pokeball",
        "description": "Throw a Poké Ball in a wild battle (automatically chooses the optimal ball from Bag if ball_name is omitted).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ball_name": {"type": "string", "description": "Optional Poké Ball name (e.g. 'Quick Ball', 'Great Ball', 'Poké Ball')."},
            },
        },
    },
    {
        "name": "decide_move_learn",
        "description": "During a move-learn prompt, pass replace_slot (1..4) to overwrite that move, or omit/null to decline learning.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "replace_slot": {"type": "integer", "description": "Move slot (1..4) to forget, or omit to skip learning."},
            },
        },
    },
    {
        "name": "heal_at_pokemon_center",
        "description": "Enter the Pokémon Center (if outside) and talk to Nurse Joy to restore party HP/PP to full.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "buy_items_at_mart",
        "description": "Buy `quantity` of an item at `item_index` (0-indexed) from the Poké Mart clerk.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_index": {"type": "integer", "description": "0-based menu index of the item to buy."},
                "quantity": {"type": "integer", "description": "Number of items to purchase (1..99)."},
            },
            "required": ["item_index"],
        },
    },
    {
        "name": "use_field_hm",
        "description": "Face an overworld HM obstacle (Cut tree, Rock Smash rock, Surf water, Strength boulder) and trigger it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["Up", "Down", "Left", "Right"], "description": "Direction of the HM obstacle."},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "type_name",
        "description": "Type a 1..7 character player/rival name on the DS touchscreen naming keyboard and confirm.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name to type (e.g. 'DAWN', 'LUCAS')."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "choose_starter",
        "description": "Select your starter Pokémon ('Turtwig', 'Chimchar', or 'Piplup') from Prof. Rowan's briefcase.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "starter": {"type": "string", "enum": ["Turtwig", "Chimchar", "Piplup"], "description": "Starter Pokémon to pick."},
            },
            "required": ["starter"],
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
- To move to an adjacent route or town listed under `Open Road Exits`, call `go_to_connected_map(target_map_name)` (e.g. `go_to_connected_map(target_map_name="Route 202")` from Sandgem Town). NEVER enter a house door when trying to cross an open road border!
- To enter a building, cave, or exit an interior listed under `Building Doors / Warps`, call `enter_building(building_name)`.
- To talk to an NPC (`N`) or inspect an object (`I`), call `interact_target(x, y)`. Use `navigate_to(x, y)` to reach a specific tile on the current map.
- **DO NOT** use `tap_screen` in the overworld (the bottom Pokéball is idle; touchscreen is ONLY for battles, Pokétch, or naming screens).
- **DO NOT** call `wait_seconds` in the overworld; only use it during black-screen fades/cutscenes.
- Use `press_sequence` to advance dialogue (`["A"]` or `["A", "A"]`) or navigate menus.
- In battles (`UI: battle`), prefer `battle_move(slot)` (1..4), `battle_use_item(item_name)`, `throw_pokeball()` for valuable wild Pokémon (check Wild Catch & Team Value), `switch_pokemon(slot)`, or `battle_run()` to flee. Use `decide_move_learn(replace_slot)` for move-learn prompts.
- In towns, use `heal_at_pokemon_center()` when low on HP/PP, `buy_items_at_mart(item_index, quantity)` for supplies, `use_field_hm(direction)` for HM obstacles, and `type_name(name)` / `choose_starter(starter)` during New Game setup.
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
- Use `go_to_connected_map(target_map_name)` for `Open Road Exits`, `enter_building(building_name)` for `Building Doors / Warps`, `interact_target(x, y)` for NPCs/objects, or `navigate_to(x, y)` for exact tiles.
- **DO NOT** use `tap_screen` or `wait_seconds` in the overworld unless fading/locked.
- Use `press_sequence` to advance dialogue (`["A"]`) or navigate menus.
- In battles (`UI: battle`), follow the Battle Analysis & Wild Catch Value: call `battle_move(slot)` (1..4) to attack, `battle_use_item(item_name)` to heal, `throw_pokeball()` to catch high-value wild Pokémon, `switch_pokemon(slot)` to switch, `decide_move_learn(replace_slot)` for new moves, or `battle_run()` to flee.
- In towns/overworld, use `heal_at_pokemon_center()`, `buy_items_at_mart(item_index, quantity)`, `use_field_hm(direction)`, and `type_name(name)` / `choose_starter(starter)` during intro setup.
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
    if name == "go_to_connected_map":
        target = str(args.get("target_map_name") or args.get("target") or "").strip()
        if not target:
            return {"arrived": False, "error": "go_to_connected_map requires 'target_map_name'."}
        nav = OverworldNavigator(macros=macros, library=library, memory=memory)
        return nav.go_to_connected_map(
            target_map_name=target,
            max_steps=int(args.get("max_steps", 48)),
            turn_num=turn_num,
        )
    if name == "enter_building":
        bname = str(args.get("building_name") or args.get("target") or "").strip()
        if not bname:
            return {"entered": False, "error": "enter_building requires 'building_name'."}
        nav = OverworldNavigator(macros=macros, library=library, memory=memory)
        return nav.enter_building(
            building_name=bname,
            max_steps=int(args.get("max_steps", 40)),
            turn_num=turn_num,
        )
    if name == "interact_target":
        if args.get("x") is None or args.get("y") is None:
            return {"interacted": False, "error": "interact_target requires integer 'x' and 'y' coordinates."}
        nav = OverworldNavigator(macros=macros, library=library, memory=memory)
        return nav.interact_target(
            x=int(args["x"]),
            y=int(args["y"]),
            max_steps=int(args.get("max_steps", 30)),
            turn_num=turn_num,
        )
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
        cur_g = str(args.get("current_goal") or "")
        sub_g = str(args.get("sub_goal") or "")
        if _is_poisoned_goal(cur_g, sub_g, state=state):
            hint = _milestone_hint(state)
            return {
                "rejected": True,
                "reason": "goal_conflicts_with_sinnoh_geography_or_meta_loop",
                "suggested_milestone": hint,
                **memory.get_scratchpad(),
            }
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
        return battle_switch(macros, macros.ram, int(args.get("slot", 2)))
    if name == "battle_use_item":
        return battle_use_item(
            macros,
            macros.ram,
            item_name=str(args.get("item_name", "")),
            target_slot=int(args["target_slot"]) if args.get("target_slot") is not None else None,
        )
    if name == "throw_pokeball":
        return throw_pokeball(
            macros,
            macros.ram,
            ball_name=str(args["ball_name"]) if args.get("ball_name") else None,
            library=library,
            turn_num=turn_num,
        )
    if name == "decide_move_learn":
        rslot = int(args["replace_slot"]) if args.get("replace_slot") is not None else None
        return decide_move_learn(macros, macros.ram, replace_slot=rslot)
    if name == "heal_at_pokemon_center":
        return heal_at_pokemon_center(macros, macros.ram, memory=memory, turn_num=turn_num)
    if name == "buy_items_at_mart":
        return buy_items_at_mart(
            macros,
            macros.ram,
            item_index=int(args.get("item_index", 0)),
            quantity=int(args.get("quantity", 1)),
            turn_num=turn_num,
        )
    if name == "use_field_hm":
        return use_field_hm(macros, macros.ram, direction=str(args.get("direction", "Up")))
    if name == "type_name":
        return type_name(macros, str(args.get("name", "DAWN")))
    if name == "choose_starter":
        return choose_starter(macros, str(args.get("starter", "Chimchar")))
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
        party_before = getattr(state, "party", None) or []
        prev_own_hp = int(party_before[0]["hp"]) if (party_before and "hp" in party_before[0]) else None
        fight_xy = ((state.battle or {}).get("options") or {}).get("FIGHT") or {"x": 128, "y": 96}
        macros.press_sequence(["B", "B", "A", "A"], hold_frames=4, delay_frames=6)
        macros._sleep_frames(15)
        macros.tap_screen(int(fight_xy.get("x", 128)), int(fight_xy.get("y", 96)), hold_frames=6)
        macros._sleep_frames(28)
        macros.tap_screen(tx, ty, hold_frames=6)
        macros._sleep_frames(20)
        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=10)
        # Wait for the full turn (attack animation, HP drain, enemy counterattack, text boxes) to settle.
        after = macros.ram.read_state()
        battle_messages: list[str] = []
        quiet_polls = 0
        for _ in range(10):
            dlg = str(getattr(after, "dialogue_text", "") or "").strip()
            if dlg and (not battle_messages or battle_messages[-1] != dlg[:100]):
                battle_messages.append(dlg[:100])
            opp_after = (after.battle or {}).get("opponent") if after.battle else None
            cur_opp_hp = int(opp_after["hp"]) if (opp_after and "hp" in opp_after) else None
            party_after = getattr(after, "party", None) or []
            cur_own_hp = int(party_after[0]["hp"]) if (party_after and "hp" in party_after[0]) else None
            if after.ui_state != "battle" or cur_opp_hp == 0:
                break
            hp_changed = (cur_opp_hp != prev_opp_hp) or (cur_own_hp != prev_own_hp)
            if hp_changed and not dlg:
                quiet_polls += 1
                if quiet_polls >= 2:
                    break
            else:
                quiet_polls = 0
            macros._sleep_frames(25)
            if dlg or after.ui_state == "dialogue":
                macros.press_sequence(["A"], hold_frames=4, delay_frames=8)
            after = macros.ram.read_state()
        opp_after = (after.battle or {}).get("opponent") if after.battle else None
        cur_opp_hp = int(opp_after["hp"]) if (opp_after and "hp" in opp_after) else None
        party_after = getattr(after, "party", None) or []
        cur_own_hp = int(party_after[0]["hp"]) if (party_after and "hp" in party_after[0]) else None
        return {
            "used_move_slot": slot,
            "ui_state": after.ui_state,
            "can_move": after.can_move,
            "opp_hp": cur_opp_hp,
            "damage_dealt": (prev_opp_hp - cur_opp_hp) if (prev_opp_hp is not None and cur_opp_hp is not None) else None,
            "own_hp": cur_own_hp,
            "own_hp_lost": (prev_own_hp - cur_own_hp) if (prev_own_hp is not None and cur_own_hp is not None) else None,
            "battle_messages": battle_messages[-4:],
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


# Sinnoh progression milestones keyed by (max_badges, map_prefixes) -> (objective, wrong_dirs)
SINNOH_MILESTONES: list[tuple[int, tuple[str, ...], str, tuple[str, ...]]] = [
    (0, ("Twinleaf Town", "Twinleaf House", "Player's House", "Rival's House"),
     "Exit Twinleaf Town heading NORTH (Up) to Route 201.", ("south",)),
    (0, ("Route 201", "Lake Verity"),
     "Walk EAST (Right) on Route 201 to reach Sandgem Town (West is Lake Verity, a dead end after the starter).", ("west",)),
    (0, ("Sandgem Town", "Professor Rowan's Lab"),
     "Visit Professor Rowan's Lab / Poké Mart in Sandgem Town, then head NORTH (Up) onto Route 202.", ("south",)),
    (0, ("Route 202",),
     "Push NORTH (Up) through Route 202 to reach Jubilife City.", ("south",)),
    (0, ("Jubilife City", "Jubilife TV", "Trainers' School", "Pokétch Co."),
     "Get the Pokétch in Jubilife City, then head EAST (Right) to Route 203 -> Oreburgh Gate -> Oreburgh City.", ("west",)),
    (0, ("Route 203", "Oreburgh Gate"),
     "Head EAST (Right) through Route 203 and Oreburgh Gate to reach Oreburgh City (1st Gym).", ("west",)),
]


def _milestone_hint(state: PearlGameState | None) -> str | None:
    if state is None or not state.game_loaded:
        return None
    badges = len(state.overworld.get("badges") or [])
    mname = str(state.overworld.get("map_name") or "")
    for max_b, prefixes, obj, _ in SINNOH_MILESTONES:
        if badges <= max_b and any(mname.startswith(p) for p in prefixes):
            return obj
    return None


def _is_poisoned_goal(current_goal: str, sub_goal: str, state: PearlGameState | None = None) -> bool:
    """Detect meta/warp-debugging goals or wrong Sinnoh compass directions that trap the VLM."""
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
    # Reject known impossible Sinnoh geography (e.g. heading West from Route 201 to Sandgem Town).
    if ("sandgem" in combined or "route 201" in combined) and "west" in combined:
        return True
    if ("jubilife" in combined or "route 202" in combined) and "south" in combined:
        return True
    if ("oreburgh" in combined or "route 203" in combined) and "west" in combined:
        return True
    if state is not None and state.game_loaded:
        badges = len(state.overworld.get("badges") or [])
        mname = str(state.overworld.get("map_name") or "")
        for max_b, prefixes, _, bad_dirs in SINNOH_MILESTONES:
            if badges <= max_b and any(mname.startswith(p) for p in prefixes):
                if any(bd in combined for bd in bad_dirs) and ("exit" in combined or "reach" in combined or "head" in combined):
                    return True
    return False


def _facing_tile_summary(state: PearlGameState, memory: MemoryStore) -> str:
    """Describe what sits on the tile immediately in front of the player."""
    if not state.game_loaded or state.ui_state != "overworld":
        return "n/a"
    from action_macros import VALID_DIRECTIONS
    facing = str(state.overworld.get("facing") or "Down")
    dx, dy = VALID_DIRECTIONS.get(facing, (0, 1))
    fx = int(state.overworld.get("x", 0)) + dx
    fy = int(state.overworld.get("y", 0)) + dy
    for npc in state.map_events.get("npcs") or []:
        if int(npc["x"]) == fx and int(npc["y"]) == fy:
            return f"npc:#{npc['id']}"
    for w in state.map_events.get("warps") or []:
        if int(w["x"]) == fx and int(w["y"]) == fy:
            return f"warp:{w.get('dest_map_name', w['dest_map_id'])}"
    for it in state.map_events.get("interactables") or []:
        if int(it["x"]) == fx and int(it["y"]) == fy:
            return "interactable"
    mid = int(state.overworld.get("map_id", 0))
    if (fx, fy) in memory.get_blocked_tiles(mid):
        return "blocked"
    return "open"


def _attach_post_action_state(
    res: Any,
    *,
    macros: ActionMacros,
    memory: MemoryStore,
) -> Any:
    """Augment tool result with post-action ui_state, can_move, dialogue_text, and facing_tile."""
    if not isinstance(res, dict) or not hasattr(macros, "ram") or macros.ram is None:
        return res
    if "ui_state" in res and "can_move" in res:
        return res
    try:
        after = macros.ram.read_state()
    except Exception:
        return res
    if not getattr(after, "game_loaded", False):
        return res
    res.setdefault("ui_state", after.ui_state)
    res.setdefault("can_move", after.can_move)
    if after.ui_state == "overworld":
        res.setdefault("facing_tile", _facing_tile_summary(after, memory))
    dlg = str(getattr(after, "dialogue_text", "") or "").strip()
    if dlg:
        res.setdefault("dialogue_text", dlg[:120])
    return res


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
    watchdog: ProgressWatchdog | None = None,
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
    ]
    if state.game_loaded and state.battle.get("active"):
        battle_block = BattleAnalyzer(library).format_prompt_block(BattleAnalyzer(library).analyze_battle(state))
        if battle_block:
            lines.extend(["", battle_block])
        if state.battle.get("is_wild") is not False and state.battle.get("opponent"):
            catch_block = TeamArchitect(library).format_catch_prompt_block(state, turn_num=turn)
            if catch_block:
                lines.extend(["", catch_block])
    if state.game_loaded and state.ui_state == "overworld" and cur_map is not None:
        px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
        if hasattr(memory, "get_exploration_tiles"):
            visited, blocked = memory.get_exploration_tiles(int(cur_map), px, py, swarm=False)
        else:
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
        frontier_avoid: set[tuple[int, int]] = set()
        if int(cur_map) == 342:
            # Never suggest Twinleaf Town tiles (y >= 864) as frontiers from Route 201 (Map 342).
            frontier_avoid = {(x, y) for x in range(px - 30, px + 31) for y in range(864, py + 31)}
        frontier = _find_nearest_frontier((px, py), visited, blocked, max_radius=30, avoid=frontier_avoid)
        if frontier is not None:
            lines.append(f"Suggested Unexplored Tile: navigate_to(x={frontier[0]}, y={frontier[1]})")
        lines.extend(format_typed_exits(state, library, memory))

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

    nav_alert = watchdog.get_nav_blacklist_alert(turn) if watchdog is not None else None
    if nav_alert:
        lines.extend(["", nav_alert])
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
        open_borders = library.get_open_borders(int(cur_map)) if library is not None else []
        unvisited_borders = [b for b in open_borders if int(b["target_map_id"]) not in visited_maps]
        warps = state.map_events.get("warps") or []
        unvisited_warps = [w for w in warps if int(w["dest_map_id"]) not in visited_maps]
        if int(cur_map) == 342 and int(state.overworld.get("y", 860)) > 856:
            lines.extend([
                "",
                "[HINT: You are in the southern entrance corridor of Route 201 (trees block East/West until y<=855). Push NORTH (Up) first until y<=855, then call go_to_connected_map(target_map_name=\"Sandgem Town\")!]",
            ])
        elif unvisited_borders:
            from map_tiers import map_tier
            b0 = max(unvisited_borders, key=lambda b: map_tier(int(b["target_map_id"])))
            lines.extend([
                "",
                f"[HINT: You are losing score to loop penalties. Call go_to_connected_map(target_map_name=\"{b0['target_map_name']}\") to cross the {b0.get('compass', '')} Open Road Exit!]",
            ])
        elif unvisited_warps:
            w0 = unvisited_warps[0]
            bname = w0.get("dest_map_name") or f"Map {w0['dest_map_id']}"
            lines.extend([
                "",
                f"[HINT: You are losing score to loop penalties on this map. Call enter_building(building_name=\"{bname}\") to explore unvisited {bname}!]",
            ])
        elif int(cur_map) == 411:
            lines.extend([
                "",
                "[HINT: All houses in Twinleaf Town are already visited. Do NOT re-enter house doors — call go_to_connected_map(target_map_name=\"Route 201\") to head NORTH!]",
            ])
        elif int(cur_map) == 342:
            lines.extend([
                "",
                "[HINT: You are on Route 201 (Map 342). Call go_to_connected_map(target_map_name=\"Sandgem Town\") to head EAST!]",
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

    milestone = _milestone_hint(state)
    if milestone and state.game_loaded and state.ui_state == "overworld":
        lines.extend(["", f"## Story Milestone Hint\n- {milestone}"])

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
    use_screenshot: bool = True,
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
            if hasattr(memory, "get_exploration_tiles"):
                visited_set, blocked_set = memory.get_exploration_tiles(cur_mid, px, py, swarm=False)
            else:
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
        if trigger == "stall_15" and use_screenshot:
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


def _is_choice_prompt(dialogue_text: str) -> bool:
    low = (dialogue_text or "").lower()
    if not low.strip():
        return False
    return "?" in low or any(
        kw in low for kw in ("yes", "no", "which", "choose", "forget", "learn", "nickname", "switch", "next pokemon")
    )


def _should_auto_advance(state: PearlGameState, memory: MemoryStore) -> list[str] | None:
    """Return button sequence to auto-advance non-choice dialogue/cutscenes/battle text without calling LLM."""
    if not state.game_loaded:
        return None
    recent = memory.get_scratchpad().get("last_actions") or []
    auto_streak = 0
    for a in reversed(recent):
        if a.get("action") == "auto_advance":
            auto_streak += 1
        else:
            break
    if auto_streak >= 10:
        return None

    if state.ui_state in ("dialogue", "cutscene_or_locked", "title_or_intro"):
        if state.ui_state == "dialogue" and _is_choice_prompt(getattr(state, "dialogue_text", "")):
            return None
        return ["A"]

    if state.ui_state == "battle":
        opp = (state.battle or {}).get("opponent")
        opp_hp = int(opp["hp"]) if (opp and "hp" in opp) else None
        if opp_hp is None or opp_hp == 0:
            if _is_choice_prompt(getattr(state, "dialogue_text", "")):
                return None
            return ["A", "A"]

    return None


def _extract_tool_calls(resp: dict[str, Any], native_tools: bool) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    amsg = resp.get("message", {})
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


def _run_best_of_n_branch(
    *,
    turn: int,
    branch_n: int,
    ollama: OllamaClient,
    mcp: Any,
    ram_reader: PokemonPearlRAMReader,
    macros: ActionMacros,
    library: GameLibrary,
    memory: MemoryStore,
    watchdog: ProgressWatchdog,
    model: str,
    native_tools: bool,
    messages: list[dict[str, Any]],
    ollama_tools: list[dict[str, Any]] | None,
    think: bool | None,
    num_ctx: int,
    num_predict: int,
    state: PearlGameState,
) -> tuple[list[dict[str, Any]], dict[str, Any], str, float] | None:
    """Sample `branch_n` candidate actions from savestate root, step each, and keep the highest-scoring branch."""
    sdir = getattr(watchdog, "savestate_dir", None)
    if not sdir:
        return None
    sdir_p = Path(sdir)
    sdir_p.mkdir(parents=True, exist_ok=True)
    root_path = sdir_p / "_branch_root.ml1"
    try:
        save_res = mcp.call_tool("save_state", {"path": str(root_path)})
        if save_res.get("isError") or not root_path.is_file():
            return None
    except Exception:
        return None

    best_tuple: tuple[float, list[dict[str, Any]], dict[str, Any], str, Path] | None = None
    seen_sigs: set[str] = set()
    for bi in range(branch_n):
        if bi > 0:
            try:
                mcp.call_tool("load_state", {"path": str(root_path)})
            except Exception:
                break
        temp = 0.2 if bi == 0 else 0.7
        try:
            if isinstance(ollama, GeminiClient):
                resp = ollama.chat(
                    model=model, messages=messages, tools=ollama_tools,
                    think=think, num_ctx=num_ctx, num_predict=num_predict, temperature=temp,
                )
            else:
                resp = ollama.chat(
                    model=model, messages=messages, tools=ollama_tools,
                    think=think, num_ctx=num_ctx, num_predict=num_predict,
                )
        except Exception:
            continue
        calls, amsg, cnt = _extract_tool_calls(resp, native_tools)
        if not calls:
            continue
        sig = json.dumps(calls[:1], sort_keys=True)
        if sig in seen_sigs and bi > 0:
            continue
        seen_sigs.add(sig)
        c0 = calls[0]
        try:
            dispatch_agent_tool(
                c0["name"], dict(c0.get("arguments") or {}),
                macros=macros, library=library, memory=memory, state=state, turn_num=turn,
            )
            after = ram_reader.read_state()
            b_score = watchdog.compute_progress_score(after)
        except Exception:
            b_score = -1.0
        b_save = sdir_p / f"_branch_{bi}.ml1"
        try:
            mcp.call_tool("save_state", {"path": str(b_save)})
        except Exception:
            pass
        if best_tuple is None or b_score > best_tuple[0]:
            best_tuple = (b_score, calls, amsg, cnt, b_save)

    if best_tuple is None:
        try:
            mcp.call_tool("load_state", {"path": str(root_path)})
        except Exception:
            pass
        return None
    try:
        if best_tuple[4].is_file():
            mcp.call_tool("load_state", {"path": str(best_tuple[4])})
    except Exception:
        pass
    return best_tuple[1], best_tuple[2], best_tuple[3], best_tuple[0]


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
    escalate_model: str | None = None,
    branch_n: int = 1,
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

    # Auto-rollback if trapped for >= 30 turns (or same_pos_streak >= 15) with repeated blocked/obstacle/cutscene failures.
    if watchdog.turns_since_progress >= 30 or watchdog.same_pos_streak >= 15:
        last_actions = memory.get_scratchpad().get("last_actions") or []
        recent_10 = last_actions[-10:]
        recent_5 = last_actions[-5:]
        _stuck_markers = ("blocked_all_sides", "too_many_obstacles", "no_path_found", "not_in_overworld:cutscene_or_locked", "cannot_move_in_state:")
        if (
            not any(a.get("action") == "load_state" for a in recent_10)
            and (
                watchdog.same_pos_streak >= 15
                or (len(recent_5) >= 5 and all(any(m in str(a.get("outcome", "")) for m in _stuck_markers) for a in recent_5))
            )
        ):
            # Go-Explore: prefer shared best_checkpoint.ml1 if it has a higher score than local best.
            rb_target: Path | None = None
            cdir = getattr(watchdog, "_checkpoint_dir", None)
            if cdir and Path(cdir).is_dir():
                bckpt = Path(cdir) / "best_checkpoint.ml1"
                bmeta = Path(cdir) / "best_checkpoint.json"
                if bckpt.is_file() and bckpt.stat().st_size > 0 and bmeta.is_file():
                    try:
                        bscore = float(json.loads(bmeta.read_text(encoding="utf-8")).get("best_score", -1.0))
                        if bscore > watchdog.best_score:
                            rb_target = bckpt
                    except Exception:
                        pass
            if rb_target is None:
                sdir = getattr(watchdog, "savestate_dir", None)
                if sdir and Path(sdir).is_dir():
                    rings = sorted(Path(sdir).glob("ring_*.ml1"), key=lambda p: p.stat().st_mtime, reverse=True)
                    if rings:
                        rb_target = rings[(turn // 10) % len(rings)]
            if rb_target is not None:
                try:
                    rb_res = mcp.call_tool("load_state", {"path": str(rb_target)})
                    if not rb_res.get("isError"):
                        if hasattr(watchdog, "on_rollback"):
                            watchdog.on_rollback()
                        rb_out = f"stuck_rollback:{rb_target.name}"
                        memory.record_action(turn, "load_state", {"path": str(rb_target)}, rb_out)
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
                            action_args={"path": str(rb_target)},
                            outcome=rb_out,
                        )
                        return {
                            "turn": turn,
                            "ui_state": state.ui_state,
                            "progress_score": tick.progress_score,
                            "turns_since_progress": watchdog.turns_since_progress,
                            "stuck_alert": True,
                            "reflection": None,
                            "actions": [{"name": "load_state", "arguments": {"path": str(rb_target)}}],
                            "outcome": rb_out,
                        }
                except Exception:
                    pass

    # Auto-advance non-choice dialogue, cutscenes, and battle intro/victory text without calling the LLM.
    auto_btns = _should_auto_advance(state, memory)
    if auto_btns is not None:
        ares = macros.press_sequence(auto_btns, hold_frames=4, delay_frames=6)
        aout = f"auto_advance={json.dumps(ares, separators=(',', ':'))}"
        memory.record_action(turn, "auto_advance", {"buttons": auto_btns}, aout)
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
            action_name="auto_advance",
            action_args={"buttons": auto_btns},
            outcome=aout,
            prompt_text="",  # Empty prompt_text so --require-prompt excludes routine text advances.
            score_delta=tick.score_delta,
            model_name=model,
            profile_id=getattr(ram_reader.profile, "profile_id", "pearl_usa_rev5"),
        )
        if verbose:
            sys.stderr.write(f"[T{turn}] auto_advance({auto_btns}) -> {aout[:160]}\n")
        return {
            "turn": turn,
            "ui_state": state.ui_state,
            "progress_score": tick.progress_score,
            "turns_since_progress": watchdog.turns_since_progress,
            "stuck_alert": tick.stuck_alert is not None,
            "reflection": None,
            "actions": [{"name": "press_sequence", "arguments": {"buttons": auto_btns}}],
            "outcome": aout,
        }

    # Escalate to a stronger teacher model when stuck, and force reflection on same_pos_streak == 8.
    active_model = model
    if escalate_model and (watchdog.turns_since_progress >= 12 or watchdog.same_pos_streak >= 8):
        active_model = escalate_model

    refl_trigger = tick.reflection_trigger
    if not refl_trigger and watchdog.same_pos_streak == 8:
        refl_trigger = "stuck_same_pos"

    reflection_result = None
    if refl_trigger:
        reflection_result = run_reflection(
            turn=turn,
            trigger=refl_trigger,
            state=state,
            ollama=ollama,
            mcp=mcp,
            memory=memory,
            model=active_model,
            think=think,
            num_ctx=num_ctx,
            num_predict=num_predict,
            use_screenshot=use_screenshot,
        )

    if native_tools:
        sys_content = BASE_SYSTEM_PROMPT if use_screenshot else RAM_ONLY_SYSTEM_PROMPT
    else:
        sys_content = build_prompt_tool_system(AGENT_TOOLS)
    user_prompt = build_turn_prompt(turn=turn, state=state, tick=tick, memory=memory, library=library, watchdog=watchdog)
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
    used_branching = False
    if (
        branch_n > 1
        and state.game_loaded
        and state.ui_state in ("overworld", "battle")
        and (watchdog.same_pos_streak >= 2 or watchdog.turns_since_progress >= 4)
    ):
        branch_res = _run_best_of_n_branch(
            turn=turn, branch_n=branch_n, ollama=ollama, mcp=mcp, ram_reader=ram_reader,
            macros=macros, library=library, memory=memory, watchdog=watchdog,
            model=active_model, native_tools=native_tools, messages=messages,
            ollama_tools=ollama_tools, think=think, num_ctx=num_ctx,
            num_predict=num_predict, state=state,
        )
        if branch_res is not None:
            parsed_calls, assistant_msg, content, branch_score = branch_res
            used_branching = True

    if not used_branching:
        try:
            resp = ollama.chat(
                model=active_model,
                messages=messages,
                tools=ollama_tools,
                think=think,
                num_ctx=num_ctx,
                num_predict=num_predict,
            )
        except Exception:
            if active_model != model:
                active_model = model
                resp = ollama.chat(
                    model=model,
                    messages=messages,
                    tools=ollama_tools,
                    think=think,
                    num_ctx=num_ctx,
                    num_predict=num_predict,
                )
            else:
                raise
        parsed_calls, assistant_msg, content = _extract_tool_calls(resp, native_tools)
        if not parsed_calls and resp.get("done_reason") == "length":
            terse_msg = {"role": "user", "content": user_prompt + "\n\nRespond IMMEDIATELY with a single tool call. No long reasoning."}
            resp = ollama.chat(
                model=active_model,
                messages=[{"role": "system", "content": sys_content}, terse_msg],
                tools=ollama_tools,
                think=think,
                num_ctx=num_ctx,
                num_predict=num_predict,
            )
            parsed_calls, assistant_msg, content = _extract_tool_calls(resp, native_tools)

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
                if hasattr(memory, "get_exploration_tiles"):
                    vis_fb, blk_fb = memory.get_exploration_tiles(int(cur_mid), int(px), int(py), swarm=False)
                else:
                    vis_fb = memory.get_visited_tiles(int(cur_mid))
                    blk_fb = memory.get_blocked_tiles(int(cur_mid))
                frontier = _find_nearest_frontier(
                    (int(px), int(py)),
                    vis_fb,
                    blk_fb,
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
                    opp = {"Right": "Left", "Left": "Right", "Up": "Down", "Down": "Up"}[req_dir]
                    recent_blocked_dirs = {
                        str((a.get("args") or {}).get("direction", "")).strip().capitalize()
                        for a in memory.get_scratchpad().get("last_actions", [])[-6:]
                        if a.get("action") == "explore_direction"
                        and "blocked_all_sides" in str(a.get("outcome", ""))
                    }
                    # Avoid picking a direction that just bounced across a map border in recent turns.
                    recent_map_dirs = {
                        str((a.get("args") or {}).get("direction", "")).strip().capitalize()
                        for a in memory.get_scratchpad().get("last_actions", [])[-6:]
                        if "map_changed:" in str(a.get("outcome", ""))
                    }
                    choices = [d for d in (*perp, opp) if d not in recent_blocked_dirs and d not in recent_map_dirs]
                    if not choices:
                        choices = [d for d in (*perp, opp) if d not in recent_map_dirs] or [*perp, opp]
                    targs["direction"] = choices[(turn // 2) % len(choices)]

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
                    # Try A* navigate_to an unvisited frontier tile before random explore_direction.
                    frontier_escape = None
                    try:
                        from fast_explorer import _find_nearest_frontier
                        cur_mid = int(state.overworld["map_id"])
                        px_e, py_e = int(state.overworld["x"]), int(state.overworld["y"])
                        if hasattr(memory, "get_exploration_tiles"):
                            vis_e, blk_e = memory.get_exploration_tiles(cur_mid, px_e, py_e, swarm=False)
                        else:
                            vis_e, blk_e = memory.get_visited_tiles(cur_mid), memory.get_blocked_tiles(cur_mid)
                        frontier_escape = _find_nearest_frontier((px_e, py_e), vis_e, blk_e, max_radius=24)
                    except Exception:
                        frontier_escape = None
                    last_act_name = recent_acts[-1].get("action") if recent_acts else None
                    if frontier_escape is not None and last_act_name != "navigate_to":
                        tname = "navigate_to"
                        targs = {"x": frontier_escape[0], "y": frontier_escape[1], "max_steps": 16, "run": True}
                    elif last_act_name != "press_sequence":
                        tname = "press_sequence"
                        targs = {"buttons": ["B", "B", "B"], "hold_frames": 4}
                    else:
                        esc_dir = ("Left", "Up", "Right", "Down")[turn % 4]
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
                        if hasattr(memory, "get_exploration_tiles"):
                            visited_set, blocked_set = memory.get_exploration_tiles(cur_mid, px, py, swarm=False)
                        else:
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
                if used_branching:
                    # First action of winning branch was already executed during branching.
                    res = {"branched": True, "branch_score": branch_score, "action": tname}
                    _attach_post_action_state(res, macros=macros, memory=memory)
                    used_branching = False
                else:
                    res = dispatch_agent_tool(
                        tname,
                        targs,
                        macros=macros,
                        library=library,
                        memory=memory,
                        state=state,
                        turn_num=turn,
                    )
                    if tname in (
                        "go_to_connected_map", "enter_building", "interact_target",
                        "move_steps", "explore_direction", "navigate_to", "enter_warp",
                        "talk_npc", "press_sequence", "tap_screen", "wait_seconds",
                        "switch_pokemon", "battle_move", "battle_run",
                    ):
                        _attach_post_action_state(res, macros=macros, memory=memory)
                if isinstance(res, dict) and tname in ("go_to_connected_map", "enter_building", "enter_warp", "navigate_to"):
                    if tname == "go_to_connected_map":
                        nav_ok = bool(res.get("arrived"))
                        nav_key = str(targs.get("target_map_name") or "")
                    elif tname == "enter_building":
                        nav_ok = bool(res.get("entered"))
                        nav_key = str(targs.get("building_name") or "")
                    elif tname == "enter_warp":
                        nav_ok = bool(res.get("warped"))
                        nav_key = f"{targs.get('x')},{targs.get('y')}"
                    else:
                        nav_ok = bool(res.get("arrived"))
                        nav_key = f"{targs.get('x')},{targs.get('y')}"
                    bl_warn = watchdog.record_nav_outcome(
                        tname,
                        nav_key,
                        nav_ok,
                        turn,
                        reason=str(res.get("reason") or ""),
                    )
                    if bl_warn:
                        res["warning"] = bl_warn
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

    recorded_calls = (
        [{"name": last_action_name, "arguments": last_action_args}]
        if last_action_name != "none"
        else parsed_calls[:3]
    )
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
        tool_calls=recorded_calls,
        score_delta=tick.score_delta,
        model_name=active_model,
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
    parser.add_argument("--escalate-model", default=os.environ.get("ESCALATE_MODEL", ""), help="Stronger model to call when stuck.")
    parser.add_argument("--branch-n", type=int, default=1, help="Best-of-N savestate branching on stuck/decision turns.")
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
    mcp = DirectEmulatorMCPAdapter(args.mcp_host, args.mcp_port)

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
        is_gemini = args.provider == "gemini" or "gemini" in args.model.lower()
        if is_gemini:
            think_param: bool | None = True
        else:
            think_param = (True if args.think else False) if "thinking" in caps else None
        escalate_model = args.escalate_model.strip() or (
            args.model.replace("-lite", "") if "-lite" in args.model else None
        )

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
                    escalate_model=escalate_model,
                    branch_n=max(1, int(args.branch_n)),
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
