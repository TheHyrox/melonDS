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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from action_macros import ActionMacros
from library import GameLibrary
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

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[2] / "reports" / "pearl_agent"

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
- You are in **Sinnoh** (Twinleaf Town → Rival's House → Route 201 → Lake Verity → Sandgem Town → Oreburgh). Never invent Kanto locations like Route 22.
- In the overworld, you receive an ASCII Local Map (`@`=You, `W`=Warp/Stairs/Door, `N`=NPC, `I`=Interactable, `#`=Blocked, `.`=Visited, `?`=Unexplored) plus exact `(x, y)` coordinates for every Warp, NPC, and Interactable!
- To leave a room or building, call `enter_warp(x, y)` on a `W` (stairs/door) tile — it walks onto the mat and takes the extra step into the stairs/door to trigger the map change. To talk to an NPC (`N`) or inspect an object (`I`), walk next to it and press `A`.
- **DO NOT** use `tap_screen` in the overworld (the bottom Pokéball is idle; touchscreen is ONLY for battles, Pokétch, or naming screens).
- **DO NOT** call `wait_seconds` in the overworld; only use it during black-screen fades/cutscenes.
- Use `move_steps` or `navigate_to(x, y)` in the overworld instead of pressing one tile at a time.
- Use `press_sequence` to advance dialogue (`["A"]` or `["A", "A"]`) or navigate menus.
- In battles (`UI: battle`), the RAM summary lists all 4 battle menu options (`FIGHT=(128,96)`, `BAG=(45,160)`, `POKEMON=(128,165)`, `RUN=(210,160)`) and all usable moves with their exact type effectiveness and touchscreen coordinates (`tap_screen(x, y)`). Tap `FIGHT (128, 96)`, then tap the best move slot (or press `A` to advance battle text).
- Save important story/map discoveries with `save_knowledge` and keep your goal current with `update_goal`.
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
        return macros.move_steps(
            direction=str(args.get("direction", "Down")),
            count=int(args.get("count", 1)),
            run=bool(args.get("run", False)),
            turn_num=turn_num,
        )
    if name == "navigate_to":
        return macros.navigate_to(
            target_x=int(args["x"]),
            target_y=int(args["y"]),
            max_steps=int(args.get("max_steps", 30)),
            run=bool(args.get("run", False)),
            turn_num=turn_num,
        )
    if name == "enter_warp":
        return macros.enter_warp(
            target_x=int(args["x"]),
            target_y=int(args["y"]),
            max_steps=int(args.get("max_steps", 30)),
            turn_num=turn_num,
        )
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
    raise ValueError(f"Unknown agent tool: {name}")


def build_turn_prompt(
    *,
    turn: int,
    state: PearlGameState,
    tick: WatchdogTick,
    memory: MemoryStore,
) -> str:
    """Build a compact, bounded per-turn user prompt from RAM + persistent memory."""
    pad = memory.get_scratchpad()
    cur_map = state.overworld.get("map_id") if state.game_loaded else None
    kb_facts = memory.get_relevant_knowledge(map_id=cur_map, limit=6)
    reflections = memory.get_recent_reflections(limit=2)

    lines = [
        f"=== TURN {turn} | Progress Score: {tick.progress_score} (delta {tick.score_delta:+}) | Loop Penalty: -{tick.loop_penalty} | Stuck Turns: {tick.turns_since_progress} ===",
        "",
        "## RAM Summary",
        state.to_summary(),
        "",
        "## RAM JSON",
        state.to_json(),
    ]
    if state.game_loaded and state.ui_state == "overworld" and cur_map is not None:
        visited = memory.get_visited_tiles(int(cur_map))
        blocked = memory.get_blocked_tiles(int(cur_map))
        ascii_map = render_local_ascii_map(
            state,
            visited_tiles=visited,
            blocked_tiles=blocked,
        )
        lines.extend(["", "## Local Map", ascii_map])
        from fast_explorer import _find_nearest_frontier
        px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
        frontier = _find_nearest_frontier((px, py), visited, blocked)
        if frontier is not None:
            lines.append(f"Suggested Unexplored Tile: navigate_to(x={frontier[0]}, y={frontier[1]})")

    lines.extend([
        "",
        "## Scratchpad",
        f"- Goal: {pad['current_goal']}",
        f"- Sub-Goal: {pad['sub_goal']}",
    ])
    if pad["last_actions"]:
        recent = ", ".join(f"T{a['turn']}:{a['action']}->{a['outcome'][:60]}" for a in pad["last_actions"][-5:])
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
    if tick.stuck_alert:
        lines.extend(["", tick.stuck_alert])
    elif recent_press_a and state.game_loaded and state.ui_state == "overworld" and not state.dialogue:
        lines.extend([
            "",
            "[HINT: You pressed A repeatedly in the overworld without triggering dialogue (you may be toggling a signpost). Do NOT press A again here — call move_steps or navigate_to toward an unexplored '?' tile or map exit!]",
        ])
    elif tick.turns_since_progress >= 6 and state.game_loaded and (state.map_events.get("warps") or []):
        lines.extend([
            "",
            "[HINT: You are losing score to loop penalties on this map. Use enter_warp(x, y) on a Warp/Stairs/Door (W) to explore a new map!]",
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
        prompt = (
            f"Reflection Trigger: {trigger} at Turn {turn}.\n"
            f"Current Goal: {pad['current_goal']} | Sub-Goal: {pad['sub_goal']}\n"
            f"Current State: {state.to_summary()}\n\n"
            + ("Recent Dialogues:\n" + "\n".join(dlg_lines) + "\n\n" if dlg_lines else "")
            + "Last trajectory:\n"
            + ("\n".join(traj_lines) if traj_lines else "(no turns recorded)")
            + "\n\nRespond ONLY with valid JSON:\n"
            '{"summary": "short 1-2 sentence summary", "lessons": ["lesson 1", "lesson 2"], '
            '"new_goal": "optional updated goal", "new_sub_goal": "optional updated sub-goal"}'
        )

        resp = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are reflecting on your Pokémon Pearl (Sinnoh) gameplay trajectory to extract 1-3 concrete, "
                        "actionable lessons. Focus on concrete next actions (talking to NPCs, entering warps, moving to Route 201 / Lake Verity). "
                        "Never invent Kanto locations or passive 'visual scan' sub-goals."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            tools=None,
            think=think,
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
            and max(scores) <= min(scores)
        )
        memory.add_reflection(turn=turn, trigger=trigger, summary=summary, lessons=lessons)
        if not stagnant_periodic:
            for lesson in lessons:
                memory.add_knowledge(topic="reflection", fact=lesson, map_id=cur_map, source="reflection")
        # Keep the main story current_goal anchored during stagnant periodic reflections;
        # only allow sub_goal updates so micro-debugging loops don't hijack the primary goal.
        if new_sub or (new_goal and not stagnant_periodic):
            memory.update_goal(
                current_goal=None if stagnant_periodic else new_goal,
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
    num_predict: int = 2048,
    vis_html_path: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute one complete Perceive -> Watchdog -> (Reflect) -> Think -> Act -> Record turn."""
    state = ram_reader.read_state()
    tick = watchdog.on_turn(turn, state)
    log_dialogue_if_present(state, memory, turn)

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
            num_predict=num_predict,
        )

    sys_content = BASE_SYSTEM_PROMPT if native_tools else build_prompt_tool_system(AGENT_TOOLS)
    user_prompt = build_turn_prompt(turn=turn, state=state, tick=tick, memory=memory)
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
            num_predict=num_predict,
        )
        parsed_calls, assistant_msg, content = _extract_calls(resp)

    outcomes: list[str] = []
    last_action_name = "none"
    last_action_args: dict[str, Any] = {}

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
                out_str = json.dumps(res, separators=(",", ":"))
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
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "qwen3-vl:4b"))
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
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
    parser.add_argument("--no-screenshot", action="store_true", help="RAM-only mode (do not send screenshots to Ollama).")
    parser.add_argument("--fast-forward", action="store_true", help="Enable melonDS fast-forward + shorter macro waits.")
    parser.add_argument("--vis-html", help="Optional HTML file path to write the live AI map overlay each turn.")
    parser.add_argument("--num-predict", type=int, default=4096, help="Max tokens per Ollama response (keep >=2048 for thinking VLMs).")
    parser.add_argument("--tool-mode", choices=["auto", "native", "prompt"], default="auto")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--profile", help="Optional JSON file overriding PearlMemoryProfile offsets.")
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
    profile = PearlMemoryProfile.from_json(args.profile) if args.profile else PearlMemoryProfile()
    ollama = OllamaClient(args.ollama_url)
    mcp = MCPStdioClient(args.mcp_host, args.mcp_port)

    try:
        mcp.start()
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
                num_predict=args.num_predict,
                vis_html_path=args.vis_html,
                verbose=args.verbose,
            )
            print(
                f"[Turn {info['turn']}] ui={info['ui_state']} score={info['progress_score']} "
                f"stuck={info['turns_since_progress']} -> {info['outcome'][:120]}"
            )
            turn += 1

        memory.export_markdown()
        return 0
    finally:
        memory.export_markdown()
        memory.close()
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
