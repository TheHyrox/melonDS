#!/usr/bin/env python3
"""
Thin Orchestrator Loop for the autonomous Gen 4 / Gen 5 DS Pokémon agent.

Delegates state building to `core/state_builder.py`, overworld navigation & stuck
recovery to `core/navigator.py`, LLM strategic planning & tool dispatch to
`core/planner.py`, and provider-agnostic LLM calls to `core/llm_client.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

_MCP_ROOT = Path(__file__).resolve().parents[1]
for _p in (_MCP_ROOT, _MCP_ROOT / "core", _MCP_ROOT / "ui", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from action_macros import ActionMacros  # noqa: E402
from battle_engine import BattleAnalyzer  # noqa: E402
from game_profiles import detect_profile_from_ram, get_profile  # noqa: E402
from library import GameLibrary  # noqa: E402
from llm_client import DirectEmulatorMCPAdapter, create_llm_client  # noqa: E402
from memory_store import MemoryStore  # noqa: E402
from navigator import find_frontier_fallback, resolve_overworld_stuck_call  # noqa: E402
from planner import (  # noqa: E402, F401
    _capture_screenshot_b64,
    _should_auto_advance,
    decide_turn_actions,
    dispatch_agent_tool,
    run_reflection,
)
from pokemon_pearl_ram import (  # noqa: E402
    PearlMemoryProfile,
    PokemonPearlRAMReader,
    log_dialogue_if_present,
)
from state_builder import (  # noqa: E402, F401
    AGENT_TOOLS,
    BASE_SYSTEM_PROMPT,
    RAM_ONLY_SYSTEM_PROMPT,
    SINNOH_MILESTONES,
    _attach_post_action_state,
    _is_poisoned_goal,
    _record_overworld_warps,
    build_turn_prompt,
    get_active_tools,
)
from watchdog import ProgressWatchdog  # noqa: E402

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[3] / "reports" / "pearl_agent"


def _maybe_stuck_rollback(
    *,
    turn: int,
    state: Any,
    tick: Any,
    mcp: Any,
    memory: MemoryStore,
    watchdog: ProgressWatchdog,
) -> dict[str, Any] | None:
    if watchdog.turns_since_progress < 30 and watchdog.same_pos_streak < 15:
        return None
    last_actions = memory.get_scratchpad().get("last_actions") or []
    recent_10 = last_actions[-10:]
    recent_5 = last_actions[-5:]
    stuck_markers = (
        "blocked_all_sides",
        "too_many_obstacles",
        "no_path_found",
        "not_in_overworld:cutscene_or_locked",
        "cannot_move_in_state:",
    )
    if any(a.get("action") == "load_state" for a in recent_10):
        return None
    if not (
        watchdog.same_pos_streak >= 15
        or (len(recent_5) >= 5 and all(any(m in str(a.get("outcome", "")) for m in stuck_markers) for a in recent_5))
    ):
        return None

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
    if rb_target is None:
        return None

    try:
        rb_res = mcp.call_tool("load_state", {"path": str(rb_target)})
        if rb_res.get("isError"):
            return None
        if hasattr(watchdog, "on_rollback"):
            watchdog.on_rollback()
        rb_out = f"stuck_rollback:{rb_target.name}"
        memory.record_action(turn, "load_state", {"path": str(rb_target)}, rb_out)
        memory.record_turn(
            turn=turn,
            map_id=state.overworld.get("map_id") if state.game_loaded else None,
            x=state.overworld.get("x") if state.game_loaded else None,
            y=state.overworld.get("y") if state.game_loaded else None,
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
        return None


def _record_tool_side_effects(
    *,
    tname: str,
    targs: dict[str, Any],
    res: Any,
    turn: int,
    state: Any,
    ram_reader: PokemonPearlRAMReader,
    memory: MemoryStore,
    watchdog: ProgressWatchdog,
) -> None:
    if not isinstance(res, dict):
        return
    if tname in ("throw_pokeball", "battle_use_item", "battle_move", "battle_run", "switch_pokemon"):
        err_code = res.get("error_code")
        if tname == "throw_pokeball":
            battle_ok = bool(res.get("threw")) and err_code is None
        elif tname == "battle_use_item":
            battle_ok = bool(res.get("used")) and err_code is None
        elif tname == "battle_move":
            battle_ok = res.get("used") is not False and err_code is None
        elif tname == "battle_run":
            battle_ok = bool(res.get("attempted_run")) and err_code is None
        else:
            battle_ok = bool(res.get("switched")) and err_code is None
        bl_warn = watchdog.record_battle_outcome(
            tname,
            battle_ok,
            turn,
            error_code=err_code,
            reason=str(res.get("reason") or ""),
        )
        if bl_warn:
            res["warning"] = bl_warn

    if tname in ("go_to_connected_map", "enter_building", "enter_warp", "navigate_to", "interact_target"):
        if tname == "go_to_connected_map":
            nav_ok = bool(res.get("arrived"))
            nav_key = str(targs.get("target_map_name") or "")
        elif tname == "enter_building":
            nav_ok = bool(res.get("entered"))
            nav_key = str(targs.get("building_name") or "")
        elif tname == "enter_warp":
            nav_ok = bool(res.get("warped"))
            nav_key = f"{targs.get('x')},{targs.get('y')}"
        elif tname == "interact_target":
            nav_ok = bool(res.get("interacted"))
            nav_key = f"{targs.get('x')},{targs.get('y')}"
        else:
            nav_ok = bool(res.get("arrived"))
            nav_key = f"{targs.get('x')},{targs.get('y')}"
        reason_str = str(res.get("reason") or "")
        transient_interruption = (not nav_ok) and reason_str.startswith(
            ("not_in_overworld:", "cannot_navigate_in_state:", "ui_changed:")
        )
        if not transient_interruption:
            bl_warn = watchdog.record_nav_outcome(
                tname,
                nav_key,
                nav_ok,
                turn,
                reason=reason_str,
            )
            if bl_warn:
                res["warning"] = bl_warn

    if tname == "enter_building" and bool(res.get("entered")):
        from_id = res.get("from_map_id")
        to_id = res.get("to_map_id")
        if from_id is not None and to_id is not None:
            pair = {int(from_id), int(to_id)}
            recent_building_hits = 0
            for a in memory.get_scratchpad().get("last_actions", [])[-12:]:
                if a.get("action") == "enter_building" and '"entered":true' in str(a.get("outcome", "")):
                    out_s = str(a.get("outcome", ""))
                    if f'"from_map_id":{from_id}' in out_s or f'"from_map_id":{to_id}' in out_s:
                        if f'"to_map_id":{to_id}' in out_s or f'"to_map_id":{from_id}' in out_s:
                            recent_building_hits += 1
            if recent_building_hits >= 2:
                b_keys = {str(targs.get("building_name") or "").strip(), str(res.get("building_name") or "").strip()}
                for bk in b_keys:
                    if bk:
                        watchdog.record_nav_outcome("enter_building", bk, False, turn, reason="building_ping_pong")
                        watchdog.record_nav_outcome("enter_building", bk, False, turn, reason="building_ping_pong")
                res["warning"] = (
                    f"PING-PONG: you keep entering/exiting between Map {sorted(pair)[0]} and Map {sorted(pair)[1]}. "
                    "Do NOT use enter_building to go back; explore this map or take an Open Road Exit instead."
                )

    if (
        tname in ("move_steps", "explore_direction", "navigate_to")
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
        if state.game_loaded:
            try:
                from_id_s, to_id_s = cur_pair.split("->")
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


def run_single_turn(
    *,
    turn: int,
    ollama: Any,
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
    """Execute one complete Perceive -> Watchdog -> (Reflect) -> Plan -> Act -> Record turn."""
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

    rb_hit = _maybe_stuck_rollback(
        turn=turn, state=state, tick=tick, mcp=mcp, memory=memory, watchdog=watchdog
    )
    if rb_hit is not None:
        return rb_hit

    auto_btns = _should_auto_advance(state, memory)
    if auto_btns is not None:
        ares = macros.press_sequence(auto_btns, hold_frames=4, delay_frames=6)
        aout = f"auto_advance={json.dumps(ares, separators=(',', ':'))}"
        memory.record_action(turn, "auto_advance", {"buttons": auto_btns}, aout)
        memory.record_turn(
            turn=turn,
            map_id=state.overworld.get("map_id") if state.game_loaded else None,
            x=state.overworld.get("x") if state.game_loaded else None,
            y=state.overworld.get("y") if state.game_loaded else None,
            ui_state=state.ui_state,
            progress_score=tick.progress_score,
            action_name="auto_advance",
            action_args={"buttons": auto_btns},
            outcome=aout,
            prompt_text="",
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

    user_prompt = build_turn_prompt(
        turn=turn, state=state, tick=tick, memory=memory, library=library, watchdog=watchdog, ram_only=not use_screenshot
    )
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

    parsed_calls, assistant_msg, content, used_branching, branch_score, resp = decide_turn_actions(
        turn=turn,
        state=state,
        user_prompt=user_prompt,
        shot_b64=shot_b64,
        use_screenshot=use_screenshot,
        ollama=ollama,
        mcp=mcp,
        ram_reader=ram_reader,
        macros=macros,
        library=library,
        memory=memory,
        watchdog=watchdog,
        model=model,
        active_model=active_model,
        native_tools=native_tools,
        think=think,
        num_ctx=num_ctx,
        num_predict=num_predict,
        branch_n=branch_n,
    )

    if not parsed_calls:
        if state.ui_state in ("dialogue", "cutscene_or_locked", "title_or_intro"):
            parsed_calls = [{"name": "press_sequence", "arguments": {"buttons": ["A"]}}]
        elif state.game_loaded and state.ui_state == "battle":
            best_slot = 1
            try:
                rec = (BattleAnalyzer(library).analyze_battle(state) or {}).get("recommendation") or {}
                if rec.get("best_move_slot") is not None:
                    best_slot = int(rec["best_move_slot"])
                else:
                    bmoves = (state.battle or {}).get("moves") or []
                    avail = next((m for m in bmoves if int(m.get("pp", 0)) > 0), None)
                    if avail is not None and avail.get("slot") is not None:
                        best_slot = int(avail["slot"])
            except Exception:
                best_slot = 1
            parsed_calls = [{"name": "battle_move", "arguments": {"slot": best_slot}}]
        elif watchdog.same_pos_streak >= 2:
            fb = find_frontier_fallback(state, memory, max_radius=30)
            if fb is not None:
                parsed_calls = [fb]

    outcomes: list[str] = []
    last_action_name = "none"
    last_action_args: dict[str, Any] = {}

    if not parsed_calls:
        outcomes.append(f"no_tool_call: {content[:120]}")
        if verbose:
            sys.stderr.write(
                f"[T{turn}] no_tool_call (done_reason={resp.get('done_reason')}) "
                f"thinking={(assistant_msg.get('thinking') or '')[:200]!r}\n"
            )
    else:
        for call in parsed_calls[:3]:
            tname = call["name"]
            targs = dict(call.get("arguments") or {})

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
                        "buttons": [["B", "B"], ["Down", "A"], ["B", "A"], ["Up", "A"]][phase],
                        "hold_frames": 4,
                    }

            tname, targs, rb_res = resolve_overworld_stuck_call(
                tname,
                targs,
                state=state,
                memory=memory,
                watchdog=watchdog,
                mcp=mcp,
                turn=turn,
            )
            if rb_res is not None:
                outcomes.append(f"rollback={rb_res['rollback']}")
                last_action_name = "load_state"
                last_action_args = targs
                break

            last_action_name = tname
            last_action_args = targs
            try:
                if used_branching:
                    res: Any = {"branched": True, "branch_score": branch_score, "action": tname}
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
                        "battle_use_item", "throw_pokeball", "decide_move_learn",
                    ):
                        _attach_post_action_state(res, macros=macros, memory=memory)
                _record_tool_side_effects(
                    tname=tname,
                    targs=targs,
                    res=res,
                    turn=turn,
                    state=state,
                    ram_reader=ram_reader,
                    memory=memory,
                    watchdog=watchdog,
                )
                out_str = json.dumps(res, separators=(",", ":"))
            except Exception as exc:
                out_str = f"error: {exc}"
            outcomes.append(f"{tname}={out_str[:180]}")
            if verbose:
                sys.stderr.write(f"[T{turn}] {tname}({targs}) -> {out_str[:200]}\n")

    combined_outcome = "; ".join(outcomes)
    recorded_calls = (
        [{"name": last_action_name, "arguments": last_action_args}]
        if last_action_name != "none"
        else parsed_calls[:3]
    )
    memory.record_action(turn, last_action_name, last_action_args, combined_outcome)
    memory.record_turn(
        turn=turn,
        map_id=state.overworld.get("map_id") if state.game_loaded else None,
        x=state.overworld.get("x") if state.game_loaded else None,
        y=state.overworld.get("y") if state.game_loaded else None,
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
        think_param: bool | None = True if is_gemini else ((True if args.think else False) if "thinking" in caps else None)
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
