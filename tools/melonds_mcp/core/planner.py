#!/usr/bin/env python3
"""
LLM Strategic Planner & Tool Dispatcher for the autonomous DS Pokémon agent.

Handles:
- High-level tool execution (`dispatch_agent_tool`)
- Non-choice dialogue/cutscene auto-advance (`_should_auto_advance`)
- Best-of-N savestate branching (`_run_best_of_n_branch`)
- Turn-level LLM decision-making (`decide_turn_actions`) with unified client & tool filtering
- Episodic trajectory reflection (`run_reflection`)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from action_macros import VALID_DIRECTIONS, ActionMacros
from battle_controller import (
    battle_move,
    battle_run,
    battle_switch,
    battle_use_item,
    decide_move_learn,
    filter_battle_tools,
    throw_pokeball,
)
from battle_engine import BattleAnalyzer
from intro_controller import choose_starter, type_name
from library import GameLibrary
from llm_client import (
    build_prompt_tool_system,
    extract_tool_calls,
    mcp_tools_to_ollama,
)
from memory_store import MemoryStore
from navigator import OverworldNavigator
from pokemon_pearl_ram import PearlGameState, PokemonPearlRAMReader
from state_builder import (
    AGENT_TOOLS,
    BASE_SYSTEM_PROMPT,
    RAM_ONLY_SYSTEM_PROMPT,
    _is_poisoned_goal,
    _milestone_hint,
    get_active_tools,
)
from town_macros import buy_items_at_mart, heal_at_pokemon_center, use_field_hm
from watchdog import ProgressWatchdog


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


def _extract_json_block(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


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
    return extract_tool_calls(resp, native_tools)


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
        return battle_move(macros, macros.ram, int(args.get("slot", 1)), state=state)
    if name == "battle_run":
        return battle_run(macros, macros.ram, state=state)
    raise ValueError(f"Unknown agent tool: {name}")


def run_reflection(
    *,
    turn: int,
    trigger: str,
    state: PearlGameState,
    ollama: Any,
    mcp: Any,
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


def _run_best_of_n_branch(
    *,
    turn: int,
    branch_n: int,
    ollama: Any,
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
            resp = ollama.chat(
                model=model,
                messages=messages,
                tools=ollama_tools,
                think=think,
                num_ctx=num_ctx,
                num_predict=num_predict,
                temperature=temp,
            )
        except Exception:
            continue
        calls, amsg, cnt = extract_tool_calls(resp, native_tools)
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


def decide_turn_actions(
    *,
    turn: int,
    state: PearlGameState,
    user_prompt: str,
    shot_b64: str | None,
    use_screenshot: bool,
    ollama: Any,
    mcp: Any,
    ram_reader: PokemonPearlRAMReader,
    macros: ActionMacros,
    library: GameLibrary,
    memory: MemoryStore,
    watchdog: ProgressWatchdog,
    model: str,
    active_model: str,
    native_tools: bool,
    think: bool | None,
    num_ctx: int,
    num_predict: int,
    branch_n: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any], str, bool, float, dict[str, Any]]:
    """Select tool calls for a turn via unified LLM client + hard-filtered tools."""
    available_tools = get_active_tools(state, tools=AGENT_TOOLS, watchdog=watchdog, turn=turn)
    if native_tools:
        sys_content = BASE_SYSTEM_PROMPT if use_screenshot else RAM_ONLY_SYSTEM_PROMPT
    else:
        sys_content = build_prompt_tool_system(available_tools)

    user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
    if use_screenshot and shot_b64:
        user_msg["images"] = [shot_b64]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_content},
        user_msg,
    ]
    ollama_tools = mcp_tools_to_ollama(available_tools) if native_tools else None

    if (
        branch_n > 1
        and state.game_loaded
        and state.ui_state in ("overworld", "battle")
        and (watchdog.same_pos_streak >= 2 or watchdog.turns_since_progress >= 4)
    ):
        branch_res = _run_best_of_n_branch(
            turn=turn,
            branch_n=branch_n,
            ollama=ollama,
            mcp=mcp,
            ram_reader=ram_reader,
            macros=macros,
            library=library,
            memory=memory,
            watchdog=watchdog,
            model=active_model,
            native_tools=native_tools,
            messages=messages,
            ollama_tools=ollama_tools,
            think=think,
            num_ctx=num_ctx,
            num_predict=num_predict,
            state=state,
        )
        if branch_res is not None:
            parsed_calls, assistant_msg, content, branch_score = branch_res
            return parsed_calls, assistant_msg, content, True, branch_score, {}

    resp: dict[str, Any] = {}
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
    parsed_calls, assistant_msg, content = extract_tool_calls(resp, native_tools)
    if not parsed_calls and resp.get("done_reason") == "length":
        terse_msg = {
            "role": "user",
            "content": user_prompt + "\n\nRespond IMMEDIATELY with a single tool call. No long reasoning.",
        }
        resp = ollama.chat(
            model=active_model,
            messages=[{"role": "system", "content": sys_content}, terse_msg],
            tools=ollama_tools,
            think=think,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )
        parsed_calls, assistant_msg, content = extract_tool_calls(resp, native_tools)

    return parsed_calls, assistant_msg, content, False, 0.0, resp
