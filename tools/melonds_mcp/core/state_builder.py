#!/usr/bin/env python3
"""
Prompt & Tool-Schema State Builder for the autonomous DS Pokémon agent.

Builds compact, high-signal per-turn prompts from RAM state, map graph exits,
battle/capture analysis, persistent memory, and watchdog loop-breaker alerts.
"""

from __future__ import annotations

import json
import re
from typing import Any

from action_macros import VALID_DIRECTIONS, ActionMacros
from battle_controller import can_capture_pokemon, filter_battle_tools
from battle_engine import BattleAnalyzer
from library import GameLibrary
from map_tiers import map_tier
from memory_store import MemoryStore
from navigator import _find_nearest_frontier, format_typed_exits
from pokemon_pearl_ram import PearlGameState, render_local_ascii_map
from team_architect import TeamArchitect
from watchdog import ProgressWatchdog, WatchdogTick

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
                "fact": {"type": "string", "description": "Concise verified fact to remember."},
                "map_id": {"type": "integer", "description": "Optional Map ID this fact belongs to."},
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

_INTRO_ONLY_TOOLS: frozenset[str] = frozenset({"type_name", "choose_starter"})
_BATTLE_ONLY_TOOLS: frozenset[str] = frozenset({
    "analyze_battle",
    "battle_move",
    "battle_run",
    "battle_use_item",
    "switch_pokemon",
    "throw_pokeball",
    "decide_move_learn",
})
_OVERWORLD_ONLY_TOOLS: frozenset[str] = frozenset({
    "go_to_connected_map",
    "enter_building",
    "interact_target",
    "navigate_to",
    "heal_at_pokemon_center",
    "buy_items_at_mart",
    "use_field_hm",
})


def get_active_tools(
    state: PearlGameState | Any,
    *,
    tools: list[dict[str, Any]] | None = None,
    watchdog: ProgressWatchdog | None = None,
    turn: int = 0,
) -> list[dict[str, Any]]:
    """Filter AGENT_TOOLS by game phase (intro/overworld/battle/dialogue) and battle legality."""
    base_tools = list(tools if tools is not None else AGENT_TOOLS)
    candidates = filter_battle_tools(base_tools, state, watchdog=watchdog, turn=turn)

    game_loaded = bool(getattr(state, "game_loaded", False))
    ui_state = str(getattr(state, "ui_state", "") or "")
    battle = getattr(state, "battle", None) or {}
    in_battle = game_loaded and (bool(battle.get("active")) or ui_state == "battle")
    has_starter = bool(getattr(state, "party", None))
    in_overworld = game_loaded and not in_battle and ui_state == "overworld"
    in_dialogue = (not in_battle) and ui_state in ("dialogue", "cutscene_or_locked", "title_or_intro")
    capture_ok = can_capture_pokemon(state)[0]
    dlg_low = str(getattr(state, "dialogue_text", "") or "").lower()
    allow_move_learn_in_dlg = "learn" in dlg_low or "forget" in dlg_low

    filtered: list[dict[str, Any]] = []
    for tool in candidates:
        name = str(tool.get("name", ""))
        if name == "throw_pokeball" and not capture_ok:
            continue
        if (has_starter or in_battle) and name in _INTRO_ONLY_TOOLS:
            continue
        if in_battle:
            if name in _OVERWORLD_ONLY_TOOLS:
                continue
        elif in_overworld:
            if name in _BATTLE_ONLY_TOOLS:
                continue
        elif in_dialogue:
            if name in _OVERWORLD_ONLY_TOOLS:
                continue
            if name in _BATTLE_ONLY_TOOLS and not (name == "decide_move_learn" and allow_move_learn_in_dlg):
                continue
        filtered.append(tool)
    return filtered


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
- In the overworld, you receive an ASCII Local Map (`@`=You, `W`=Warp/Stairs/Door, `N`=NPC, `I`=Interactable, `#`=Blocked, `~`=Water, `>`/`<`/`^`/`v`=One-Way Ledge, `g`=Tall Grass, `.`=Visited, `?`=Unexplored) plus exact `(x, y)` coordinates for every Warp, NPC, and Interactable!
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
2. In overworld (`UI: overworld`), an ASCII Local Map (`@`=You, `W`=Warp/Stairs/Door, `N`=NPC, `I`=Interactable, `#`=Blocked, `~`=Water, `>`/`<`/`^`/`v`=One-Way Ledge, `g`=Tall Grass, `.`=Visited, `?`=Unexplored) plus exact `(x, y)` coordinates for every Warp, NPC, and Interactable.
3. In battles (`UI: battle`), a Battle Analysis block with exact min/max % damage, OHKO/2HKO flags, speed order, switch-in scores, and recommended action.
4. Your persistent Scratchpad (goals + last actions) and relevant Long-Term Knowledge.

## How to Play Efficiently
- Use `go_to_connected_map(target_map_name)` for `Open Road Exits`, `enter_building(building_name)` for `Building Doors / Warps`, `interact_target(x, y)` for NPCs/objects, or `navigate_to(x, y)` for exact tiles.
- **DO NOT** use `tap_screen` or `wait_seconds` in the overworld unless fading/locked.
- Use `press_sequence` to advance dialogue (`["A"]`) or navigate menus.
- In battles (`UI: battle`), follow the Battle Analysis & Wild Catch Value: call `battle_move(slot)` (1..4) to attack, `battle_use_item(item_name)` to heal, `throw_pokeball()` to catch high-value wild Pokémon, `switch_pokemon(slot)` to switch, `decide_move_learn(replace_slot)` for new moves, or `battle_run()` to flee.
- In towns/overworld, use `heal_at_pokemon_center()`, `buy_items_at_mart(item_index, quantity)`, `use_field_hm(direction)`, and `type_name(name)` / `choose_starter(starter)` during intro setup.
- Keep your internal reasoning brief (1–3 short sentences) and ALWAYS call a tool immediately."""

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


def _get_quest_statuses(state: PearlGameState | Any) -> tuple[str, str]:
    """Return `(parcel_status, poketch_status)` derived from RAM flags and bag key items."""
    ov = getattr(state, "overworld", None) or {}
    bag = getattr(state, "bag", None) or {}
    key_names = {
        str(e.get("name") or "").strip().lower()
        for e in (bag.get("key_items") or [])
        if int(e.get("qty", 0)) > 0
    }
    m_flags = getattr(state, "story_milestones", None) or ov.get("story_milestones") or {}
    if not isinstance(m_flags, dict):
        m_flags = {}

    if m_flags.get("parcel_delivered") or "town map" in key_names:
        parcel_status = "delivered"
    elif "parcel" in key_names:
        parcel_status = "in_bag"
    else:
        parcel_status = "pending"

    poketch_status = (
        "yes"
        if (m_flags.get("poketch_obtained") or ov.get("has_poketch") or any("pok" in k and "tch" in k for k in key_names))
        else "no"
    )
    return parcel_status, poketch_status


def _milestone_hint(state: PearlGameState | None) -> str | None:
    if state is None or not state.game_loaded:
        return None
    badges = len(state.overworld.get("badges") or [])
    mname = str(state.overworld.get("map_name") or "")
    if badges == 0 and any(
        mname.startswith(p) for p in ("Jubilife City", "Jubilife TV", "Trainers' School", "Pokétch Co.")
    ):
        parcel_status, poketch_status = _get_quest_statuses(state)
        if parcel_status != "delivered":
            return (
                "Deliver the Parcel to your rival inside the Trainers' School in Jubilife City "
                "(then get the Pokétch and head EAST to Route 203)."
            )
        if poketch_status != "yes":
            return (
                "Parcel delivered! Find the 3 Pokétch Clowns in Jubilife City to get the Pokétch, "
                "then head EAST (Right) to Route 203 -> Oreburgh Gate -> Oreburgh City."
            )
        return "Head EAST (Right) from Jubilife City to Route 203 -> Oreburgh Gate -> Oreburgh City (1st Gym)."
    if badges == 0 and any(mname.startswith(p) for p in ("Oreburgh City", "Oreburgh Mine", "Oreburgh Gym")):
        m_flags = getattr(state, "story_milestones", None) or state.overworld.get("story_milestones") or {}
        if not isinstance(m_flags, dict) or not m_flags.get("roark_left_mine"):
            return "Find Roark inside Oreburgh Mine (south of Oreburgh City) so he returns to Oreburgh Gym."
        return "Roark has returned! Challenge Oreburgh Gym to earn the Coal Badge."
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
    if args.get("target_map_name"):
        arg_str = f"({args['target_map_name']})"
    elif args.get("building_name"):
        arg_str = f"({args['building_name']})"
    elif "x" in args and "y" in args:
        arg_str = f"({args['x']},{args['y']})"
    elif args.get("slot") is not None:
        arg_str = f"(slot={args['slot']})"
    elif args.get("item_name"):
        arg_str = f"({args['item_name']})"
    elif args.get("ball_name"):
        arg_str = f"({args['ball_name']})"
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


def format_bag_essentials(state: PearlGameState) -> str:
    """Format essential Bag counts (Poké Balls, Medicine, Key Items) concisely."""
    bag = getattr(state, "bag", None) or {}
    parts: list[str] = []

    balls = [e for e in (bag.get("pokeballs") or []) if int(e.get("qty", 0)) > 0]
    if balls:
        total_balls = sum(int(e.get("qty", 0)) for e in balls)
        ball_desc = ", ".join(f"{e['name']} x{e['qty']}" for e in balls[:3])
        parts.append(f"Poké Balls: {total_balls} ({ball_desc})")
    else:
        parts.append("Poké Balls: 0")

    meds = [e for e in (bag.get("medicine") or []) if int(e.get("qty", 0)) > 0]
    if meds:
        parts.append("Medicine: " + ", ".join(f"{e['name']} x{e['qty']}" for e in meds[:4]))

    keys = [e for e in (bag.get("key_items") or []) if int(e.get("qty", 0)) > 0]
    if keys:
        parts.append("Key Items: " + ", ".join(str(e["name"]) for e in keys[:5]))

    return " | ".join(parts)


def format_quest_flags(state: PearlGameState, memory: MemoryStore) -> str:
    """Summarize RAM badges, story flags, and Milestone 1 quest status."""
    ov = getattr(state, "overworld", None) or {}
    badges = list(ov.get("badges") or [])
    visited_maps = memory.get_visited_maps() if hasattr(memory, "get_visited_maps") else set()
    parcel_status, poketch_status = _get_quest_statuses(state)
    m_flags = getattr(state, "story_milestones", None) or ov.get("story_milestones") or {}
    if not isinstance(m_flags, dict):
        m_flags = {}
    clowns = int(m_flags.get("poketch_clowns_found", 0) or 0)
    poketch_desc = "yes" if poketch_status == "yes" else f"no ({clowns}/3 clowns)"
    coal_cleared = len(badges) >= 1 or any(str(b).lower() == "coal" for b in badges)
    coal_status = "cleared" if coal_cleared else "pending"
    roark_status = "in_gym" if (coal_cleared or m_flags.get("roark_left_mine")) else "in_mine"
    badge_txt = ", ".join(badges) if badges else "None"
    return (
        f"Badges ({len(badges)}): {badge_txt} | RAM Story Flags: {getattr(state, 'story_flags_count', 0)} | "
        f"Parcel: {parcel_status} | Pokétch: {poketch_desc} | Roark: {roark_status} | Gym 1 (Coal): {coal_status} | Maps Visited: {len(visited_maps)}"
    )


def build_turn_prompt(
    *,
    turn: int,
    state: PearlGameState,
    tick: WatchdogTick,
    memory: MemoryStore,
    library: GameLibrary | None = None,
    watchdog: ProgressWatchdog | None = None,
    ram_only: bool = False,
) -> str:
    """Build a compact, bounded per-turn user prompt from RAM + persistent memory."""
    pad = memory.get_scratchpad()
    if _is_poisoned_goal(pad.get("current_goal", ""), pad.get("sub_goal", ""), state=state):
        pad = memory.update_goal(
            current_goal="Advance Pokémon Pearl story through Sinnoh: go to Jubilife City and find your rival to give him a parcel",
            sub_goal="Go to Jubilife City (beyond Route 202, north of Sandgem Town) and find your rival to give him a parcel",
        )
    cur_map = state.overworld.get("map_id") if state.game_loaded else None
    kb_facts = memory.get_relevant_knowledge(map_id=cur_map, limit=5)
    reflections = memory.get_recent_reflections(limit=2, actionable_only=True)
    milestone_obj = _milestone_hint(state)

    lines = [
        f"=== TURN {turn} | Progress Score: {tick.progress_score} (delta {tick.score_delta:+}) | Loop Penalty: -{tick.loop_penalty} | Stuck Turns: {tick.turns_since_progress} ===",
        "",
        "## RAM Summary",
        state.to_summary(),
    ]
    if state.game_loaded:
        lines.extend([
            "",
            "## Story Objective & Quest Flags",
            f"- Objective: {milestone_obj or pad['current_goal']}",
            f"- RAM Flags: {format_quest_flags(state, memory)}",
        ])
        if state.bag:
            lines.extend(["", "## Bag Essentials", f"- {format_bag_essentials(state)}"])
    if state.game_loaded and state.battle.get("active"):
        analyzer = BattleAnalyzer(library)
        battle_block = analyzer.format_prompt_block(analyzer.analyze_battle(state))
        if battle_block:
            lines.extend(["", battle_block])
        if can_capture_pokemon(state)[0]:
            catch_block = TeamArchitect(library).format_catch_prompt_block(state, turn_num=turn)
            if catch_block:
                lines.extend(["", catch_block])
    if state.game_loaded and state.ui_state == "overworld" and cur_map is not None:
        px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
        if hasattr(memory, "get_exploration_tiles"):
            visited, blocked = memory.get_exploration_tiles(int(cur_map), px, py, swarm=False)
            blocked = set(blocked)
        else:
            visited = memory.get_visited_tiles(int(cur_map))
            blocked = set(memory.get_blocked_tiles(int(cur_map)))
        terrain = getattr(state, "terrain", None) or {}
        blocked |= {
            (int(t[0]), int(t[1]))
            for t in ((terrain.get("blocked_tiles") or []) + (terrain.get("water_tiles") or []))
        }
        _ledge_dir_map = {">": "Right", "<": "Left", "^": "Up", "v": "Down"}
        ledge_by_pos: dict[tuple[int, int], str] = {}
        for entry in (terrain.get("ledge_tiles") or []):
            if len(entry) >= 3:
                ledge_by_pos[(int(entry[0]), int(entry[1]))] = _ledge_dir_map.get(str(entry[2]), str(entry[2]))
        ascii_map = render_local_ascii_map(
            state,
            visited_tiles=visited,
            blocked_tiles=blocked,
        )
        lines.extend(["", "## Local Map", ascii_map])

        def _adj_blocked(dname: str, dx: int, dy: int) -> bool:
            npos = (px + dx, py + dy)
            if npos in blocked:
                return True
            ldir = ledge_by_pos.get(npos)
            return ldir is not None and ldir != dname

        blocked_dirs = [
            f"{d} ({px + dx},{py + dy})"
            for d, (dx, dy) in VALID_DIRECTIONS.items()
            if _adj_blocked(d, dx, dy)
        ]
        open_dirs = [
            d for d, (dx, dy) in VALID_DIRECTIONS.items()
            if not _adj_blocked(d, dx, dy)
        ]
        if blocked_dirs:
            lines.append(f"Blocked Adjacent: {', '.join(blocked_dirs)} | Open Adjacent: {', '.join(open_dirs) or 'none'}")
        frontier_avoid: set[tuple[int, int]] = set(ledge_by_pos.keys())
        if int(cur_map) == 342:
            frontier_avoid |= {(x, y) for x in range(px - 30, px + 31) for y in range(864, py + 31)}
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
        recent = ", ".join(_summarize_action_entry(a) for a in pad["last_actions"][-3:])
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

    recent_dialogs = memory.get_dialogues(limit=2)
    if recent_dialogs:
        lines.append("")
        lines.append("## Recent NPC/Object Dialogues")
        for d in recent_dialogs:
            lines.append(f"- [{d['map_name']} | {d['speaker']}]: \"{d['text'][:100]}\"")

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
            a.get("action") in ("go_to_connected_map", "enter_building", "navigate_to")
            and any(
                tok in str(a.get("outcome", ""))
                for tok in ('"stopped_reason":"blocked"', '"reason":"blocked"', '"reason":"no_progress"')
            )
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
        if a.get("action") in ("enter_building", "go_to_connected_map", "navigate_to")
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
    battle_alert = watchdog.get_battle_blacklist_alert(turn) if watchdog is not None else None
    if battle_alert:
        lines.extend(["", battle_alert])
    if hasattr(memory, "get_active_failed_actions") and not nav_alert and not battle_alert:
        persisted_failed = memory.get_active_failed_actions(turn)
        if persisted_failed:
            fa_str = "; ".join(f"{f['action_name']}({f['target_key']}) [{f['reason']}]" for f in persisted_failed[:4])
            lines.extend(["", f"[BLACKLISTED FAILED ACTIONS — DO NOT REPEAT: {fa_str}]"])
    if tick.stuck_alert:
        lines.extend(["", tick.stuck_alert])
    elif goal_coord_mismatch:
        lines.extend([
            "",
            f"[HINT: Your goal mentions coordinates from another map, NOT Map {cur_map}. Do NOT call navigate_to on out-of-range coordinates — use go_to_connected_map(target_map_name) or enter_building(building_name) from THIS map's exits first!]",
        ])
    elif state.ui_state in ("cutscene_or_locked", "dialogue", "title_or_intro"):
        lines.extend([
            "",
            f"[HINT: UI state is '{state.ui_state}' — movement tools are LOCKED. Call press_sequence(buttons=[\"A\"]) to advance, or wait_seconds(1.0) if fading.]",
        ])
    elif recent_cutscene_lock_loop and state.game_loaded and state.ui_state == "overworld":
        lines.extend([
            "",
            "[HINT: Repeated enter_building/go_to_connected_map/navigate_to calls are triggering ui_changed:cutscene_or_locked! STOP repeating that target and call go_to_connected_map(target_map_name) or navigate_to(x, y) toward the Suggested Unexplored Tile to leave the area.]",
        ])
    elif recent_failed_nav and state.game_loaded and state.ui_state == "overworld":
        lines.extend([
            "",
            "[HINT: Your recent navigate_to calls failed (obstacles/out-of-range). Use ONLY coordinates from the current Local Map, or call go_to_connected_map(target_map_name) for an Open Road Exit, or enter_building(building_name) for a Building Door!]",
        ])
    elif recent_blocked_move and state.game_loaded and state.ui_state == "overworld":
        last_args = pad["last_actions"][-1].get("args") or {}
        if last_args.get("target_map_name"):
            last_target = str(last_args["target_map_name"])
        elif last_args.get("building_name"):
            last_target = str(last_args["building_name"])
        elif "x" in last_args and "y" in last_args:
            last_target = f"({last_args['x']},{last_args['y']})"
        else:
            last_target = "that target"
        lines.extend([
            "",
            f"[HINT: Your recent navigation to {last_target} was BLOCKED. Do NOT repeat it — call navigate_to(x, y) to the Suggested Unexplored Tile, go_to_connected_map(target_map_name), or enter_building(building_name)!]",
        ])
    elif recent_press_a and state.game_loaded and state.ui_state == "overworld" and not state.dialogue_text:
        lines.extend([
            "",
            "[HINT: You pressed A repeatedly in the overworld without triggering dialogue (you may be toggling a signpost). Do NOT press A again here — call navigate_to(x, y) toward an unexplored '?' tile or go_to_connected_map(target_map_name) toward a map exit!]",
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
            exit_w = sorted(
                warps,
                key=lambda w: (0 if int(w["dest_map_id"]) == 411 else 1, -len(memory.get_visited_tiles(int(w["dest_map_id"])))),
            )[0]
            dest_label = exit_w.get("dest_map_name", exit_w["dest_map_id"])
            lines.extend([
                "",
                f"[HINT: Exit this indoor room via enter_building(building_name=\"exit\") toward {dest_label}!]",
            ])

    closing = (
        "Inspect the RAM state above, then call the best tool(s) to advance."
        if ram_only
        else "Inspect the screenshot and RAM state above, then call the best tool(s) to advance."
    )
    lines.extend(["", closing])
    return "\n".join(lines)
