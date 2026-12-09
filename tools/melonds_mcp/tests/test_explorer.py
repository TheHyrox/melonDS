#!/usr/bin/env python3
"""Focused test suite module for melonds_mcp."""

from __future__ import annotations

import base64
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

from test_fixtures import FakeMCPClient, FakeOllamaClient

from action_macros import ActionMacros, astar_path
from library import GameLibrary
from memory_store import MemoryStore
from play_agent import AGENT_TOOLS, run_single_turn
from pokemon_pearl_ram import (
    PearlMemoryProfile,
    PokemonPearlRAMReader,
    decrypt_gen4_pkm,
    encrypt_gen4_pkm,
    render_local_ascii_map,
)
from watchdog import ProgressWatchdog


def test_multi_worker_fast_explorer_and_visualizer() -> None:
    from fast_explorer import FastExplorerWorker
    from map_visualizer import write_map_html

    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "shared.sqlite"
        m1 = MemoryStore(db_path, worker_id="vlm-0")
        m2 = MemoryStore(db_path, worker_id="fast-1")
        try:
            m1.update_goal("Beat Roark", "Go to Oreburgh")
            m2.update_goal("Explore Sinnoh", "Map Route 201")
            assert m1.get_scratchpad()["current_goal"] == "Beat Roark"
            assert m2.get_scratchpad()["current_goal"] == "Explore Sinnoh"

            m1.record_visited_tile(415, 4, 6, 1)
            assert m1.get_visited_stats()["unique_tiles"] == 1
            assert m2.get_visited_stats()["unique_tiles"] == 0

            m2.mark_blocked_tile(415, 5, 6)
            assert (5, 6) in m1.get_blocked_tiles(415)

            mcp = FakeMCPClient()
            profile = PearlMemoryProfile()
            base = 0x02200000
            mcp.write_u32(profile.base_ptr_addr, base)
            mcp.write_u16(base + profile.map_id_offset, 415)
            mcp.write_s16(base + profile.x_offset, 6)
            mcp.write_s16(base + profile.y_offset, 6)
            warp_ptr = base + 0x24200
            mcp.write_ram(base + profile.map_events_offset, struct.pack("<8I", 0, 0, 1, 0, 0, 0, warp_ptr, 0))
            mcp.write_ram(warp_ptr, struct.pack("<HHHHI", 8, 4, 414, 1, 0))

            lib = GameLibrary(memory_store=m2)
            reader = PokemonPearlRAMReader(mcp, library=lib, profile=profile)
            macros = ActionMacros(mcp, reader, m2, frame_sleep=0.0)
            wd = ProgressWatchdog(mcp, m2, savestate_dir=Path(td) / "states")
            explorer = FastExplorerWorker(mcp, reader, macros, lib, m2, wd, rng_seed=42)
            info = explorer.step(1)
            explorer.step(2)
            assert info["worker_id"] == "fast-1"
            assert len(m1.search_knowledge("Player's House 1F")) == 1
            assert lib.get_map_name(411) == "Twinleaf Town"
            assert lib.get_map_name(342) == "Route 201"

            # NPC interaction + cooldown
            obj_ptr = base + 0x24100
            obj_buf = bytearray(32)
            struct.pack_into("<H", obj_buf, 0, 7)
            struct.pack_into("<HH", obj_buf, 0x18, 7, 6)
            mcp.write_ram(obj_ptr, bytes(obj_buf))
            mcp.write_ram(base + profile.map_events_offset, struct.pack("<8I", 0, 1, 0, 0, 0, obj_ptr, 0, 0))
            talked1, out1 = explorer._try_talk_to_npc(reader.read_state(), turn=2, blocked=set())
            talked2, _ = explorer._try_talk_to_npc(reader.read_state(), turn=3, blocked=set())
            assert talked1 is True and "#7" in out1
            assert talked2 is False  # on cooldown

            # Visualizer HTML + RAM-only play_agent turn
            vis_path = Path(td) / "map_view.html"
            ollama = FakeOllamaClient([
                {"tool_calls": [{"function": {"name": "wait_seconds", "arguments": {"seconds": 0.2}}}]},
            ])
            wd1 = ProgressWatchdog(mcp, m1, savestate_dir=Path(td) / "states1")
            res_turn = run_single_turn(
                turn=1,
                ollama=ollama,  # type: ignore[arg-type]
                mcp=mcp,
                ram_reader=reader,
                macros=ActionMacros(mcp, reader, m1, frame_sleep=0.0),
                library=GameLibrary(memory_store=m1),
                memory=m1,
                watchdog=wd1,
                model="mock-text",
                native_tools=True,
                use_screenshot=False,
                vis_html_path=vis_path,
            )
            assert "wait_seconds" in res_turn["outcome"]
            assert "images" not in ollama.requests[-1][-1]
            assert vis_path.is_file()
            html_text = vis_path.read_text(encoding="utf-8")
            assert "<svg" in html_text and "Map 415" in html_text

            out_direct = write_map_html(Path(td) / "direct.html", state=reader.read_state(), memory=m1)
            assert out_direct.is_file()

            from dashboard import write_dashboard_html
            # Write a Gen 4 dialogue string ("TV") at dialogue_ptr_offset and verify capture + dashboard
            str_ptr = base + 0x25000
            mcp.write_u32(base + profile.dialogue_ptr_offset, str_ptr)
            mcp.write_ram(str_ptr, struct.pack("<HHI3H", 1024, 3, 0, 0x013E, 0x0140, 0xFFFF))
            st_dlg = reader.read_state()
            assert st_dlg.ui_state == "dialogue" and st_dlg.dialogue_text == "TV"
            from pokemon_pearl_ram import log_dialogue_if_present
            log_dialogue_if_present(st_dlg, m1, turn=9)
            assert len(m1.get_dialogues(10)) == 1

            dash_path = write_dashboard_html(db_path, Path(td) / "dashboard.html")
            dash_html = dash_path.read_text(encoding="utf-8")
            assert "vlm-0" in dash_html and "fast-1" in dash_html and "Map 415" in dash_html
            assert "Dialogue Timeline" in dash_html and "TV" in dash_html
        finally:
            m1.close()
            m2.close()
    print("[PASS] Multi-worker MemoryStore, FastExplorerWorker, RAM-only mode & MapVisualizer tests")


def test_anti_stagnation_fixes() -> None:
    from llm_client import parse_prompt_tool_calls
    from play_agent import dispatch_agent_tool
    from fast_explorer import FastExplorerWorker
    from memory_store import MemoryStore
    from action_macros import ActionMacros
    from library import GameLibrary
    from watchdog import ProgressWatchdog
    from pokemon_pearl_ram import PearlMemoryProfile, PokemonPearlRAMReader, PearlGameState

    # 1. Malformed tool_call markers from VLM
    c1 = parse_prompt_tool_calls('```tool_call>{"name": "navigate_to", "arguments": {"x": 111, "y": 864}}</tool_call>')
    assert len(c1) == 1 and c1[0]["name"] == "navigate_to" and c1[0]["arguments"]["x"] == 111
    c2 = parse_prompt_tool_calls('```tool_call>\n{\n  "name": "move_steps",\n  "arguments": {"direction": "Right", "count": 2}\n}')
    assert len(c2) == 1 and c2[0]["name"] == "move_steps" and c2[0]["arguments"]["count"] == 2

    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "mem.sqlite"
        mem = MemoryStore(db_path, worker_id="test-anti")
        try:
            # 2. Reflection cap per map_id keeps at most 3, without touching warp facts
            mem.add_knowledge("warp", "Warp at (2,3) -> Map 413", map_id=412, source="worker:fast-1")
            for i in range(6):
                mem.add_knowledge("reflection", f"Lesson {i}", map_id=412, source="reflection")
            rows = mem.conn.execute("SELECT topic, fact FROM knowledge WHERE map_id = 412").fetchall()
            refl_rows = [r for r in rows if r["topic"] == "reflection"]
            warp_rows = [r for r in rows if r["topic"] == "warp"]
            assert len(refl_rows) == 3, f"Expected 3 reflections, got {len(refl_rows)}"
            assert len(warp_rows) == 1

            # 3. dispatch_agent_tool handles missing enter_warp coords & steps_requested alias
            mcp = FakeMCPClient()
            lib = GameLibrary(memory_store=mem)
            profile = PearlMemoryProfile()
            reader = PokemonPearlRAMReader(mcp, library=lib, profile=profile)
            macros = ActionMacros(mcp, reader, mem, frame_sleep=0.0)
            st = PearlGameState(game_loaded=False, ui_state="overworld", overworld={"map_id": 412, "x": 2, "y": 3})

            bad_warp = dispatch_agent_tool("enter_warp", {"warped": True}, macros=macros, library=lib, memory=mem, state=st, turn_num=1)
            assert bad_warp.get("warped") is False and "error" in bad_warp

            mv = dispatch_agent_tool("move_steps", {"direction": "Right", "steps_requested": 3}, macros=macros, library=lib, memory=mem, state=st, turn_num=2)
            assert mv["steps_requested"] == 3

            # 4. FastExplorerWorker handles emulator_unavailable without spamming A and advances fainted battle text
            wd = ProgressWatchdog(mcp, mem, savestate_dir=Path(td) / "ss")
            worker = FastExplorerWorker(mcp, reader, macros, lib, mem, wd, rng_seed=1)
            st_unavail = PearlGameState(game_loaded=False, ui_state="emulator_unavailable")
            worker.ram.read_state = lambda: st_unavail  # type: ignore[assignment]
            res_unavail = worker.step(1)
            assert res_unavail["outcome"] == "wait:emulator_unavailable"

            st_fainted = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                overworld={"map_id": 342, "x": 111, "y": 862},
                battle={"active": True, "opponent": {"species": "Starly", "hp": 0, "max_hp": 15}, "moves": []},
            )
            worker.ram.read_state = lambda: st_fainted  # type: ignore[assignment]
            res_battle = worker.step(2)
            assert res_battle["outcome"].startswith("battle_advance_text")

            # 5. Fainted-battle stagnation triggers savestate rollback & cycles rings
            ss_dir = Path(td) / "ss"
            ss_dir.mkdir(parents=True, exist_ok=True)
            (ss_dir / "ring_0.ml1").write_bytes(b"state0")
            (ss_dir / "ring_1.ml1").write_bytes(b"state1")
            worker._battle_turns = 46
            worker._battle_stagnant_turns = 30
            worker._last_rollback_turn = -1000
            rb1 = worker.step(100)
            assert rb1["outcome"].startswith("battle_rollback:"), f"Expected rollback, got {rb1}"

            # 6. navigate_to rejects cross-map out-of-range coords immediately
            st_map412 = PearlGameState(game_loaded=True, ui_state="overworld", overworld={"map_id": 412, "x": 6, "y": 10})
            reader.read_state = lambda: st_map412  # type: ignore[assignment]
            nav_oor = macros.navigate_to(105, 875, max_steps=10, turn_num=3)
            assert nav_oor["arrived"] is False and nav_oor["reason"] == "target_out_of_map_range"

            # 7. enter_warp confirms map change across cutscene_or_locked fade
            states_seq = iter([
                PearlGameState(game_loaded=True, ui_state="overworld", overworld={"map_id": 412, "x": 6, "y": 10}),
                PearlGameState(game_loaded=True, ui_state="overworld", overworld={"map_id": 412, "x": 6, "y": 10}),
                PearlGameState(game_loaded=True, ui_state="overworld", overworld={"map_id": 412, "x": 6, "y": 10}),
                PearlGameState(game_loaded=True, ui_state="overworld", overworld={"map_id": 412, "x": 6, "y": 10}),
                PearlGameState(game_loaded=True, ui_state="cutscene_or_locked", overworld={"map_id": 412, "x": 6, "y": 10}),
                PearlGameState(game_loaded=True, ui_state="cutscene_or_locked", overworld={"map_id": 412, "x": 6, "y": 10}),
                PearlGameState(game_loaded=True, ui_state="overworld", overworld={"map_id": 411, "x": 105, "y": 875, "map_name": "Twinleaf Town"}),
            ])
            reader.read_state = lambda: next(states_seq)  # type: ignore[assignment]
            warp_res = macros.enter_warp(6, 10, max_steps=10, turn_num=4)
            assert warp_res.get("warped") is True and warp_res.get("to_map") == 411, f"Expected warp to 411, got {warp_res}"

            # 8. actionable_only filters generic platitudes while keeping concrete lessons
            mem.add_reflection(50, "periodic_50", "Generic", ["Route planning is unreliable: adjust manually."])
            mem.add_reflection(60, "periodic_50", "Concrete", ["Enter warp at (2,3) to reach Map 413."])
            act_refs = mem.get_recent_reflections(limit=2, actionable_only=True)
            assert len(act_refs) == 1 and "(2,3)" in act_refs[0]["lessons"][0]

            # 9. add_knowledge rejects generic reflection platitudes
            assert mem.add_knowledge("reflection", "Route planning is unreliable: adjust manually.", map_id=413) == 0
            assert mem.add_knowledge("reflection", "Enter warp at (2,3) to reach Map 413.", map_id=413) > 0

            # 10. FastExplorer caps RUN attempts at 3 per battle, then commits to FIGHT
            st_active_battle = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                battle={
                    "active": True,
                    "opponent": {"species": "Starly", "hp": 12, "max_hp": 12},
                    "moves": [{"name": "Scratch", "type": "Normal", "category": "Physical", "power": 40, "pp": 35, "multiplier": 1.0, "touch_x": 64, "touch_y": 64}],
                },
            )
            worker.ram.read_state = lambda: st_active_battle  # type: ignore[assignment]
            worker._battle_turns = 11
            worker._run_attempts = 3
            worker._battle_stagnant_turns = 0
            res_commit_fight = worker._step_battle(st_active_battle, turn=200)
            assert res_commit_fight.startswith("battle_move:Scratch"), f"Expected FIGHT after 3 RUNs, got {res_commit_fight}"

            # 11. FastExplorer stops rolling back once consec_rollbacks_no_progress >= len(rings) (before cooldown)
            worker._battle_turns = 46
            worker._battle_stagnant_turns = 30
            worker._last_rollback_turn = 250
            worker._consec_rollbacks_no_progress = 2
            worker._last_rollback_best_score = float(worker.watchdog.best_score)
            no_rb = worker._step_battle(st_active_battle, turn=300)
            assert not no_rb.startswith("battle_rollback:"), f"Expected rollback cap, got {no_rb}"

            # 12. After extended stagnation cooldown (>=60 stagnant, >=160 turns since rollback), rollback unlocks again
            worker._battle_turns = 100
            worker._battle_stagnant_turns = 65
            rb_unlock = worker._step_battle(st_active_battle, turn=420)
            assert rb_unlock.startswith("battle_rollback:"), f"Expected rollback unlock after cooldown, got {rb_unlock}"

            # 13. FastExplorer switches out fainted lead when another party member is alive
            st_fainted_lead = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                party=[{"species": "Chimchar", "hp": 0, "max_hp": 20}, {"species": "Starly", "hp": 14, "max_hp": 14}],
                battle={"active": True, "opponent": {"species": "Bidoof", "hp": 0, "max_hp": 15}, "moves": []},
            )
            worker._battle_last_opp_hp = 0
            worker._battle_stagnant_turns = 5
            res_switch = worker._step_battle(st_fainted_lead, turn=425)
            assert res_switch.startswith("battle_switch_fainted"), f"Expected fainted switch, got {res_switch}"

            # 14. build_turn_prompt handles recent_press_a in overworld without AttributeError
            from play_agent import build_turn_prompt
            for t_idx in range(1, 5):
                mem.record_action(t_idx, "press_sequence", {"buttons": ["A"]}, '{"pressed":["A"]}')
            st_ov = PearlGameState(game_loaded=True, ui_state="overworld", overworld={"map_id": 412, "x": 5, "y": 10})
            tick_ov = wd.on_turn(5, st_ov)
            prompt_ov = build_turn_prompt(turn=5, state=st_ov, tick=tick_ov, memory=mem)
            assert "toggling a signpost" in prompt_ov

            # 15. ActionMacros.navigate_to and enter_warp handle empty overworld without KeyError: 'x'
            st_empty_ov = PearlGameState(game_loaded=True, ui_state="overworld", overworld={})
            macros.ram.read_state = lambda: st_empty_ov  # type: ignore[assignment]
            nav_empty = macros.navigate_to(5, 10)
            assert nav_empty["reason"] == "overworld_coords_unavailable"
            warp_empty = macros.enter_warp(5, 10)
            assert warp_empty["reason"] == "overworld_coords_unavailable"

            # 16. Generic platitudes without concrete coordinates/entities are rejected
            assert mem.add_knowledge("reflection", "Strategic Movement: Don't just move in a single direction.", map_id=342) == 0
            assert mem.add_knowledge("reflection", "Warp triggers are highly sensitive to positioning.", map_id=342) == 0

            # 17. Stale in_battle RAM flag detection: moving in overworld breaks out of battle_advance_text
            worker._reset_battle_state()
            st_stale1 = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                overworld={"map_id": 342, "x": 120, "y": 852},
                battle={"active": True, "opponent": None, "moves": []},
            )
            st_stale2 = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                overworld={"map_id": 342, "x": 120, "y": 853},
                battle={"active": True, "opponent": None, "moves": []},
            )
            worker.ram.read_state = lambda: st_stale1  # type: ignore[assignment]
            r_stale1 = worker.step(430)
            assert r_stale1["outcome"].startswith("battle_advance_text")
            worker.ram.read_state = lambda: st_stale2  # type: ignore[assignment]
            r_stale2 = worker.step(431)
            assert not r_stale2["outcome"].startswith("battle_advance_text"), f"Expected stale battle escape, got {r_stale2}"
            assert worker._stale_battle_detected is True

            # 18. Anti-ping-pong warp preference: avoid bouncing back to _last_warp_from_map and prefer larger map
            mem.record_visited_tile(411, 105, 875, 1)
            mem.record_visited_tile(411, 105, 876, 1)
            mem.record_visited_tile(413, 3, 4, 1)
            mem.record_visited_tile(412, 4, 5, 1)
            worker._reset_battle_state()
            worker._last_warp_from_map = 413
            worker._last_warp_turn = 435
            worker.watchdog.best_score = 99999.0
            worker.watchdog.turns_since_progress = 10
            chosen_warps: list[tuple[int, int]] = []
            orig_enter_warp = worker.macros.enter_warp
            def _capture_warp(wx: int, wy: int, max_steps: int = 16, turn_num: int = 0) -> dict[str, Any]:
                chosen_warps.append((wx, wy))
                return {"warped": True, "from_map": 412, "to_map": 411, "to_map_name": "Twinleaf Town"}
            worker.macros.enter_warp = _capture_warp  # type: ignore[assignment]
            st_412_warps = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 412, "x": 4, "y": 5, "map_name": "Rival's House 1F"},
                map_events={"warps": [
                    {"x": 2, "y": 3, "dest_map_id": 413, "dest_map_name": "Rival's House 2F"},
                    {"x": 6, "y": 10, "dest_map_id": 411, "dest_map_name": "Twinleaf Town"},
                ]},
            )
            worker.ram.read_state = lambda: st_412_warps  # type: ignore[assignment]
            worker.step(440)
            worker.macros.enter_warp = orig_enter_warp  # type: ignore[assignment]
            assert chosen_warps == [(6, 10)], f"Expected exit warp (6,10) to Twinleaf Town, got {chosen_warps}"

            # 19. _record_overworld_warps requires 2 stable turns and rejects cross-map >80 distance coords
            from play_agent import _record_overworld_warps
            st_bad_warp = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 415, "x": 5, "y": 8, "map_name": "Player's House 2F"},
                map_events={"warps": [
                    {"x": 116, "y": 885, "dest_map_id": 414, "dest_map_name": "Player's House 1F"},
                    {"x": 8, "y": 4, "dest_map_id": 414, "dest_map_name": "Player's House 1F"},
                ]},
            )
            _record_overworld_warps(st_bad_warp, mem)  # 1st turn: stabilizes map_id
            _record_overworld_warps(st_bad_warp, mem)  # 2nd turn: records only valid (8,4)
            w_facts = [r["fact"] for r in mem.conn.execute("SELECT fact FROM knowledge WHERE map_id = 415 AND topic = 'warp'").fetchall()]
            assert any("(8,4)" in f for f in w_facts) and not any("(116,885)" in f for f in w_facts), f"Unexpected warps: {w_facts}"

            # 20. talk_npc tool dispatch & out-of-range goal coord hint in build_turn_prompt
            st_npc_ov = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 415, "x": 4, "y": 6, "map_name": "Player's House 2F"},
                map_events={"npcs": [{"id": 0, "x": 4, "y": 5}]},
            )
            macros.ram.read_state = lambda: st_npc_ov  # type: ignore[assignment]
            npc_res = dispatch_agent_tool("talk_npc", {"npc_id": 0}, macros=macros, library=lib, memory=mem, state=st_npc_ov, turn_num=10)
            assert npc_res.get("talked") is True and npc_res.get("facing") == "Up", f"Unexpected talk_npc: {npc_res}"

            mem.update_goal(current_goal="Explore Twinleaf Town", sub_goal="Check (119,878)")
            tick_mismatch = wd.on_turn(450, st_npc_ov)
            tick_mismatch.stuck_alert = None
            prompt_mismatch = build_turn_prompt(turn=450, state=st_npc_ov, tick=tick_mismatch, memory=mem)
            assert "coordinates from another map" in prompt_mismatch

            # 21. Poisoned warp-offset goal in scratchpad self-heals on build_turn_prompt
            mem.update_goal(
                current_goal="Establish a consistent warp route",
                sub_goal="Refine the warp offset for 30 consecutive steps near (119,878)",
            )
            build_turn_prompt(turn=450, state=st_npc_ov, tick=tick_mismatch, memory=mem)
            assert "Advance Pokémon Pearl story" in mem.get_scratchpad()["current_goal"]

            # 22. Stale battle detection self-recovers if overworld navigation is actually locked in battle
            worker._reset_battle_state()
            worker._stale_battle_detected = True
            worker.ram.read_state = lambda: st_stale2  # type: ignore[assignment]
            r_recover = worker.step(451)
            assert worker._stale_battle_detected is False, "Expected stale_battle flag to reset on cannot_navigate_in_state:battle"
            assert r_recover["outcome"].startswith("battle_advance_text"), f"Expected battle fallback, got {r_recover}"

            # 23. Twinleaf Town (Map 411) hints north exit to Route 201 when all house warps are visited, and recent actions omit raw JSON
            mem.record_action(452, "enter_warp", {"x": 6, "y": 10}, '{"warped":true,"from_map":412,"to_map":411}')
            mem.record_visited_tile(412, 6, 10, 1)
            st_411_visited = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 411, "x": 111, "y": 870, "map_name": "Twinleaf Town"},
                map_events={"warps": [{"x": 105, "y": 875, "dest_map_id": 412, "dest_map_name": "Rival's House 1F"}]},
            )
            tick_411 = wd.on_turn(453, st_411_visited)
            tick_411.turns_since_progress = 8
            tick_411.stuck_alert = None
            prompt_411 = build_turn_prompt(turn=453, state=st_411_visited, tick=tick_411, memory=mem)
            assert "Route 201" in prompt_411
            assert '{"warped":true' not in prompt_411 and "warped:412->411" in prompt_411

            # 24. Alternating opp_hp None <-> 0 does not reset _battle_stagnant_turns
            worker._reset_battle_state()
            st_opp_none = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                battle={"active": True, "opponent": None, "moves": []},
            )
            st_opp_zero = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                battle={"active": True, "opponent": {"species": "Bidoof", "hp": 0, "max_hp": 15}, "moves": []},
            )
            worker._step_battle(st_opp_none, turn=500)
            worker._step_battle(st_opp_zero, turn=501)
            worker._step_battle(st_opp_none, turn=502)
            assert worker._battle_stagnant_turns == 3, f"Expected stagnant=3 across None/0 flicker, got {worker._battle_stagnant_turns}"

            # 25. _find_nearest_frontier respects avoid set (skips visited warp tiles)
            from navigator import _find_nearest_frontier
            frontier_avoid = _find_nearest_frontier(
                (105, 875),
                visited={(105, 875), (104, 875), (106, 875), (105, 876)},
                blocked=set(),
                max_radius=5,
                avoid={(105, 874)},
            )
            assert frontier_avoid != (105, 874), f"Expected frontier to avoid warp tile (105,874), got {frontier_avoid}"

            # 26. get_relevant_knowledge filters out legacy poisoned reflection rows and _is_poisoned_goal catches NPC#2/(105,875)
            mem.conn.execute(
                "INSERT INTO knowledge (topic, fact, map_id, source, created_at, updated_at) VALUES ('reflection', 'Utilizing the Pokémon Center as a staging point.', 342, 'reflection', '2026-01-01', '2026-01-01')"
            )
            mem.conn.commit()
            rel_342 = mem.get_relevant_knowledge(map_id=342, limit=8)
            assert not any("Pokémon Center" in r["fact"] for r in rel_342), f"Poisoned reflection leaked: {rel_342}"
            from play_agent import _is_poisoned_goal
            assert _is_poisoned_goal("Reach Sandgem Town", "Locate and interact with NPC#2 at (105,875)")
            assert not _is_poisoned_goal("Reach Sandgem Town", "Heal at Pokémon Center")

            # 27. ActionMacros.explore_direction sidesteps blocked tiles
            from action_macros import ActionMacros
            mock_exp = FakeMCPClient()
            prof_exp = PearlMemoryProfile()
            base_exp = 0x02200000
            mock_exp.write_u32(prof_exp.base_ptr_addr, base_exp)
            mock_exp.write_u16(base_exp + prof_exp.map_id_offset, 342)
            mock_exp.write_s16(base_exp + prof_exp.x_offset, 10)
            mock_exp.write_s16(base_exp + prof_exp.y_offset, 10)

            def _sim_exp(args: dict[str, Any]) -> None:
                btns = args.get("buttons", [])
                cx = struct.unpack("<h", mock_exp.ram[base_exp - 0x02000000 + prof_exp.x_offset : base_exp - 0x02000000 + prof_exp.x_offset + 2])[0]
                cy = struct.unpack("<h", mock_exp.ram[base_exp - 0x02000000 + prof_exp.y_offset : base_exp - 0x02000000 + prof_exp.y_offset + 2])[0]
                dx, dy = 0, 0
                if "Right" in btns:
                    dx = 1
                elif "Left" in btns:
                    dx = -1
                elif "Up" in btns:
                    dy = -1
                elif "Down" in btns:
                    dy = 1
                if (cx + dx, cy + dy) != (11, 10):
                    mock_exp.write_s16(base_exp + prof_exp.x_offset, cx + dx)
                    mock_exp.write_s16(base_exp + prof_exp.y_offset, cy + dy)

            mock_exp.on_inject = _sim_exp
            ram_exp = PokemonPearlRAMReader(mock_exp, library=GameLibrary(), profile=prof_exp)
            macros_exp = ActionMacros(mock_exp, ram_exp, mem, frame_sleep=0.0)
            exp_res = macros_exp.explore_direction("Right", max_steps=6, run=True, turn_num=1)
            assert exp_res["end_pos"][1] >= 11, f"Expected explore_direction to pass x=11 obstacle, got {exp_res}"

            # 28. ProgressWatchdog saves best_checkpoint.ml1 + best_checkpoint.json on new map milestone
            from watchdog import ProgressWatchdog
            wdir = Path(td) / "worker_0" / "savestates"
            wd = ProgressWatchdog(mock_exp, mem, savestate_dir=wdir, savestate_interval_sec=0)
            st_chk = ram_exp.read_state()
            chk_path = wd._maybe_save_best_checkpoint(st_chk, 250.0)
            assert chk_path is not None and Path(chk_path).is_file()
            assert (Path(td) / "best_checkpoint.json").is_file()
        finally:
            mem.close()
    print("[PASS] Anti-stagnation fixes (tool parsing, reflection cap, warp/move guards, battle/unavail)")


def test_fast_explorer_loop_escapes() -> None:
    from fast_explorer import FastExplorerWorker
    from pokemon_pearl_ram import PearlGameState
    from watchdog import ProgressWatchdog

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ring_file = tmp_path / "ring_001.ml1"
        ring_file.write_bytes(b"ML1_STUB")
        mem = MemoryStore(tmp_path / "mem.sqlite", worker_id="fast-test")
        try:
            mock = FakeMCPClient()
            lib = GameLibrary()
            class _FakeRAM:
                def __init__(self, st: PearlGameState) -> None:
                    self.state = st
                    self._stale_battle_override = False

                def read_state(self) -> PearlGameState:
                    return self.state

            locked_state = PearlGameState(
                game_loaded=True,
                ui_state="cutscene_or_locked",
                can_move=False,
                overworld={"map_id": 414, "map_name": "Player's House 1F", "x": 6, "y": 8},
            )
            fake_ram = _FakeRAM(locked_state)
            macros = ActionMacros(mock, fake_ram, mem, frame_sleep=0.0)
            wd = ProgressWatchdog(mock, mem, savestate_dir=tmp_path)
            worker = FastExplorerWorker(mock, fake_ram, macros, lib, mem, wd, rng_seed=42)

            outcomes: list[str] = []
            for t in range(1, 32):
                res = worker.step(t)
                outcomes.append(res["outcome"])
            assert outcomes[0].startswith("press_A:"), f"Expected press_A initially, got {outcomes[0]}"
            assert outcomes[8].startswith("press_B:"), f"Expected press_B escape at turn 9, got {outcomes[8]}"
            assert any(o.startswith("locked_rollback:") for o in outcomes), f"Expected locked_rollback, got {outcomes[-3:]}"

            # Verify no immediate warp bounce-back when the only exit leads to _last_warp_from_map
            ov_state = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                can_move=True,
                overworld={"map_id": 413, "map_name": "Rival's House 2F", "x": 3, "y": 4},
                map_events={"warps": [{"x": 3, "y": 4, "dest_map_id": 412, "dest_map_name": "Rival's House 1F"}], "npcs": []},
            )
            fake_ram.state = ov_state
            mem.record_visited_tile(412, 2, 3, turn=1)
            worker._last_warp_from_map = 412
            worker._last_warp_turn = 10
            worker._last_overworld_map_id = 413
            worker._post_rollback_roam_turns = 0

            class _StubMacros:
                def __init__(self) -> None:
                    self.nav_targets: list[tuple[int, int]] = []

                def enter_warp(self, *a: Any, **kw: Any) -> dict[str, Any]:
                    raise AssertionError("Should not bounce back through the only warp immediately")

                def navigate_to(self, x: int, y: int, **kw: Any) -> dict[str, Any]:
                    self.nav_targets.append((x, y))
                    return {"arrived": False, "reason": "ui_changed:cutscene_or_locked"}

                def move_steps(self, d: str, **kw: Any) -> dict[str, Any]:
                    return {"stopped_reason": "completed"}

            stub_macros = _StubMacros()
            worker.macros = stub_macros  # type: ignore[assignment]
            # Even when turns_since_progress >= 25, hard 12-turn cooldown prevents immediate bounce-back.
            tick = type("Tick", (), {"turns_since_progress": 30, "progress_score": 100.0})()
            worker._step_overworld(ov_state, turn=15, tick=tick)
            first_nav = stub_macros.nav_targets[0]
            assert (413, first_nav[0], first_nav[1]) in worker._avoid_nav_until
            worker._step_overworld(ov_state, turn=16, tick=tick)
            assert stub_macros.nav_targets[1] != first_nav, "Should not re-pick cooled-down nav target"

            # Verify play_agent.run_single_turn auto-rolls back when stuck >= 30 turns on blocked/obstacle failures.
            from play_agent import run_single_turn

            for pt in range(1, 11):
                mem.record_action(pt, "explore_direction", {"direction": "Left"}, 'explore_direction={"stopped_reason":"blocked_all_sides"}')
            wd.on_turn(1, ov_state)
            wd.best_score = 9999.0
            wd.turns_since_progress = 30
            rb_info = run_single_turn(
                turn=35,
                ram_reader=fake_ram,
                macros=stub_macros,
                library=lib,
                memory=mem,
                watchdog=wd,
                ollama=None,
                mcp=mock,
                model="dummy",
                native_tools=True,
                use_screenshot=False,
            )
            assert str(rb_info["outcome"]).startswith("stuck_rollback:"), f"Expected stuck_rollback, got {rb_info['outcome']}"
        finally:
            mem.close()
    print("[PASS] FastExplorer cutscene/warp-pingpong escape regression test")


def test_oscillation_npc_cooldown_and_battle_tap_escape() -> None:
    from fast_explorer import FastExplorerWorker
    from pokemon_pearl_ram import PearlGameState

    with tempfile.TemporaryDirectory() as tmp:
        mem = MemoryStore(Path(tmp) / "mem.sqlite", worker_id="test_osc")
        lib = GameLibrary(memory_store=mem)
        mock = FakeMCPClient()
        wd = ProgressWatchdog(mock, mem, savestate_dir=Path(tmp) / "ss", savestate_interval_sec=0)
        try:
            # 1. Watchdog 2-tile oscillation detection
            for t in range(1, 8):
                x = 112 if (t % 2 == 1) else 113
                st = PearlGameState(
                    game_loaded=True,
                    ui_state="overworld",
                    overworld={"map_id": 342, "map_name": "Route 202", "x": x, "y": 855, "badges": []},
                    can_move=True,
                )
                wd.on_turn(t, st)
            assert wd.oscillation_streak >= 2, f"Expected oscillation_streak >= 2, got {wd.oscillation_streak}"

            # 2. FastExplorer escalating NPC cooldown & post-rollback skip
            class _StubMacros:
                def __init__(self) -> None:
                    self.seqs: list[list[str]] = []
                    self.roams: list[str] = []

                def navigate_to(self, x: int, y: int, max_steps: int = 12, run: bool = False, turn_num: int = 0) -> dict[str, Any]:
                    return {"arrived": True, "steps_taken": 1, "reason": "arrived"}

                def press_sequence(self, buttons: list[str], hold_frames: int = 4, delay_frames: int = 6) -> dict[str, Any]:
                    self.seqs.append(list(buttons))
                    return {"pressed": buttons}

                def move_steps(self, direction: str, count: int = 6, run: bool = True, turn_num: int = 0) -> dict[str, Any]:
                    self.roams.append(direction)
                    return {"stopped_reason": "completed"}

            ov = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 342, "map_name": "Route 202", "x": 122, "y": 854, "badges": []},
                map_events={"npcs": [{"id": 0, "x": 123, "y": 854}], "warps": []},
                can_move=True,
                story_flags_count=5,
            )

            class _StubRam:
                def read_state(self) -> PearlGameState:
                    return ov

            macros = _StubMacros()
            worker = FastExplorerWorker(mock, _StubRam(), macros, lib, mem, wd, rng_seed=1)
            tick = type("Tick", (), {"turns_since_progress": 0, "progress_score": 100.0})()
            act, out = worker._step_overworld(ov, turn=10, tick=tick)
            assert act == "talk_npc", f"Expected talk_npc, got {act}"
            assert worker._npc_cooldown_until[(342, 0)] >= 130, "Expected >=120-turn NPC cooldown when story flags don't advance"

            # During post-rollback roam, _try_talk_to_npc must be skipped
            worker._npc_cooldown_until.clear()
            worker._post_rollback_roam_turns = 5
            act2, _ = worker._step_overworld(ov, turn=20, tick=tick)
            assert act2 == "move_steps", f"Expected move_steps during post-rollback roam, got {act2}"

            # 3. play_agent battle repeated tap_screen escape
            class _StubOllama:
                def chat(self, **kwargs: Any) -> dict[str, Any]:
                    return {
                        "message": {
                            "content": "",
                            "tool_calls": [{"function": {"name": "tap_screen", "arguments": {"x": 68, "y": 66}}}],
                        }
                    }

            battle_state = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                overworld={"map_id": 342, "map_name": "Route 202", "x": 122, "y": 854, "badges": []},
                battle={"active": True, "opponent": {"species": "Bidoof", "level": 3, "hp": 12, "max_hp": 12, "status": "OK"}, "moves": []},
                can_move=False,
            )

            class _BattleRam:
                profile = None

                def read_state(self) -> PearlGameState:
                    return battle_state

            class _BattleMacros(_StubMacros):
                def __init__(self) -> None:
                    super().__init__()
                    self.taps: list[tuple[int, int]] = []

                def tap_screen(self, x: int, y: int, hold_frames: int = 6) -> dict[str, Any]:
                    self.taps.append((x, y))
                    return {"tapped": {"x": x, "y": y}}

            b_macros = _BattleMacros()
            mem.record_action(1, "tap_screen", {"x": 68, "y": 66}, "ok")
            mem.record_action(2, "tap_screen", {"x": 68, "y": 66}, "ok")
            wd.on_turn(1, battle_state)
            wd.on_turn(2, battle_state)
            info = run_single_turn(
                turn=3,
                ram_reader=_BattleRam(),
                macros=b_macros,
                library=lib,
                memory=mem,
                watchdog=wd,
                ollama=_StubOllama(),
                mcp=mock,
                model="dummy",
                native_tools=True,
                use_screenshot=False,
            )
            assert b_macros.seqs and b_macros.seqs[-1] == ["B", "A", "A"], f"Expected battle tap escape to press B/A/A, got {info}"
        finally:
            mem.close()
    print("[PASS] Oscillation, NPC cooldown, and battle tap escape regression test")


def test_swarm_diversity_and_border_logging() -> None:
    from fast_explorer import FastExplorerWorker, _worker_exploration_profile
    from pokemon_pearl_ram import PearlGameState

    s1, d1, _ = _worker_exploration_profile("fast-1")
    s2, d2, _ = _worker_exploration_profile("fast-2")
    s3, d3, _ = _worker_exploration_profile("fast-3")
    assert len({s1, s2, s3}) == 3 and len({d1, d2, d3}) == 3, "Workers must have distinct profiles"

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "swarm.sqlite"
        m1 = MemoryStore(db, worker_id="fast-1")
        m2 = MemoryStore(db, worker_id="fast-2")
        try:
            m1.record_visited_tile(342, 112, 855, turn=1)
            m2.record_visited_tile(342, 120, 855, turn=1)
            assert m1.get_visited_tiles(342) == {(112, 855)}
            assert m1.get_swarm_visited_tiles(342) == {(112, 855), (120, 855)}

            lib = GameLibrary(memory_store=m1)
            mock = FakeMCPClient()
            wd = ProgressWatchdog(mock, m1, savestate_dir=Path(tmp) / "ss", savestate_interval_sec=0)

            class _RamStub:
                def _resolve_map_name(self, map_id: int) -> str:
                    return "Sandgem Town" if map_id == 336 else f"Map#{map_id}"

            worker = FastExplorerWorker(mock, _RamStub(), None, lib, m1, wd)
            ov = PearlGameState(game_loaded=True, ui_state="overworld", overworld={"map_id": 342, "map_name": "Route 201"})
            worker._record_border_transition(ov, "map_changed:342->336", (148, 844), direction="East")
            facts = m2.search_knowledge("Sandgem Town")
            assert any("East" in f["fact"] and "336" in f["fact"] for f in facts), f"Expected border fact, got {facts}"
        finally:
            m1.close()
            m2.close()
    print("[PASS] Swarm worker diversity, shared frontier & border logging test")


def test_swarm_teacher_and_exporter_improvements() -> None:
    from export_training_data import export_trajectories
    from fast_explorer import FastExplorerWorker, _dest_already_visited
    from llm_client import GeminiClient
    from play_agent import _is_poisoned_goal, _should_auto_advance, dispatch_agent_tool, run_single_turn
    from pokemon_pearl_ram import PearlGameState

    with tempfile.TemporaryDirectory() as tmp:
        mem = MemoryStore(Path(tmp) / "mem.sqlite", worker_id="vlm-0")
        lib = GameLibrary(memory_store=mem)
        mock = FakeMCPClient()
        wd = ProgressWatchdog(mock, mem, savestate_dir=Path(tmp) / "ss", savestate_interval_sec=0)
        try:
            # 1. Shared outdoor visited/blocked tile pooling across map ids (334 <-> 342)
            mem.record_visited_tile(334, 95, 852, turn=1)
            mem.mark_blocked_tile(334, 96, 852)
            visited_342, blocked_342 = mem.get_exploration_tiles(342, 94, 852, swarm=True)
            assert (95, 852) in visited_342, "Outdoor visited tile should pool across map ids"
            assert (96, 852) in blocked_342, "Outdoor blocked tile should pool across map ids"
            assert _dest_already_visited(365, {366}), "Route 211 split map id 365 should match visited Route 211 id 366"

            # 2. FastExplorer (map, action, outcome) cycle ban
            fe = FastExplorerWorker(mock, None, None, lib, mem, wd)
            for t in range(1, 5):
                fe._record_action_cycle(342, "enter_warp", "warp(80,840)->Route 201", t)
            assert fe._is_action_banned(342, "enter_warp", "warp(80,840)->Route 201", 6)

            # 3. Auto-advance non-choice dialogue vs calling LLM on Yes/No prompt
            dlg_st = PearlGameState(game_loaded=True, ui_state="dialogue", dialogue_text="Hello there!", can_move=False)
            assert _should_auto_advance(dlg_st, mem) == ["A"]
            yn_st = PearlGameState(game_loaded=True, ui_state="dialogue", dialogue_text="Learn Tackle? Yes / No", can_move=False)
            assert _should_auto_advance(yn_st, mem) is None

            # 4. Sinnoh milestone geography guard in update_goal
            r201_st = PearlGameState(
                game_loaded=True, ui_state="overworld",
                overworld={"map_id": 342, "map_name": "Route 201", "x": 110, "y": 852, "badges": []},
                can_move=True,
            )
            assert _is_poisoned_goal("Head west through Route 201 to reach Sandgem Town.", "Walk west", state=r201_st)
            ug_res = dispatch_agent_tool(
                "update_goal",
                {"current_goal": "Head west through Route 201 to Sandgem Town.", "sub_goal": "Walk west"},
                macros=None, library=lib, memory=mem, state=r201_st, turn_num=1,  # type: ignore[arg-type]
            )
            assert ug_res.get("rejected") is True and "EAST" in (ug_res.get("suggested_milestone") or "")

            # 5. Gemini 3+ thinkingConfig + thought extraction
            gem = GeminiClient(api_key="test-key")
            gem_payloads: list[dict[str, Any]] = []

            def _fake_gem(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
                gem_payloads.append(payload)
                return {
                    "candidates": [{
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"text": "Route 201 leads east to Sandgem.", "thought": True},
                                {"text": "Moving east."},
                                {"functionCall": {"name": "explore_direction", "args": {"direction": "Right"}}},
                            ]
                        },
                    }]
                }

            gem._post_json = _fake_gem  # type: ignore[method-assign]
            gres = gem.chat(model="gemini-3.5-flash-lite", messages=[{"role": "user", "content": "hi"}], think=True)
            assert gem_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low", "includeThoughts": True}
            assert "Route 201 leads east" in gres["message"]["thinking"]

            # 6. Exporter lookahead scoring, stuck-stretch drop, and press_A cap
            for t in range(1, 5):
                # Stuck stretch at same pos/action with no future gain -> should be dropped
                mem.record_turn(
                    t, 342, 123, 853, "overworld", 100.0, "explore_direction", {"direction": "Left"},
                    'explore_direction={"steps_completed":0}', prompt_text=f"P{t}",
                    tool_calls=[{"name": "explore_direction", "arguments": {"direction": "Left"}}], score_delta=0.0,
                )
            # Zero-delta turn followed by a +10 score gain within lookahead_k=5 -> should be KEPT
            mem.record_turn(
                5, 342, 124, 853, "overworld", 100.0, "move_steps", {"direction": "Right"},
                'move_steps={"steps_completed":1}', prompt_text="P5",
                tool_calls=[{"name": "move_steps", "arguments": {"direction": "Right"}}], score_delta=0.0,
            )
            mem.record_turn(
                6, 342, 125, 853, "overworld", 110.0, "move_steps", {"direction": "Right"},
                'move_steps={"steps_completed":1}', prompt_text="P6",
                tool_calls=[{"name": "move_steps", "arguments": {"direction": "Right"}}], score_delta=10.0,
            )
            # Many pure press_A turns -> should be capped
            for t in range(7, 17):
                mem.record_turn(
                    t, 342, 125 + t, 853, "dialogue", 110.0, "press_sequence", {"buttons": ["A"]},
                    'press_sequence={"pressed":["A"]}', prompt_text=f"P{t}",
                    tool_calls=[{"name": "press_sequence", "arguments": {"buttons": ["A"]}}], score_delta=0.0,
                )
            out_jsonl = Path(tmp) / "train.jsonl"
            estats = export_trajectories(
                db_paths=[Path(tmp) / "mem.sqlite"],
                output_path=out_jsonl,
                require_prompt=True,
                lookahead_k=2,
                max_press_a_ratio=0.05,
            )
            assert estats["skipped_stuck_stretch"] == 3, f"Expected 3 stuck rows skipped, got {estats}"
            assert estats["skipped_press_a_cap"] >= 8, f"Expected press_A cap to drop extras, got {estats}"
            assert estats["exported"] == 4, f"Expected 4 exported, got {estats}"
        finally:
            mem.close()
    print("[PASS] Swarm, teacher, Gemini thinking & exporter improvements test")


def test_phase3_swarm_rewards_and_border_crossing() -> None:
    from action_macros import VALID_DIRECTIONS, ActionMacros
    from fast_explorer import FastExplorerWorker
    from library import GameLibrary
    from map_tiers import progression_milestone_bonus, rank_open_borders
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlGameState, PokemonPearlRAMReader
    from swarm_runner import read_swarm_progress
    from watchdog import ProgressWatchdog

    lib = GameLibrary()

    # 1. Capped/decaying local rewards + progression milestones
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite", worker_id="fast-1")
        try:
            mock = FakeMCPClient()
            wd = ProgressWatchdog(mock, mem, Path(td) / "saves", savestate_interval_sec=0.0)
            st_r201 = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 342, "map_name": "Route 201", "x": 140, "y": 845, "badges": []},
                party=[{"slot": 1, "species_id": 390, "species": "Chimchar", "level": 5, "hp": 20, "max_hp": 20, "xp": 150}],
                bag={"key_items": [{"id": 442, "name": "Parcel", "qty": 1}]},
            )
            wd.on_turn(1, st_r201)

            # Visit 60 tiles on Route 201, then 150 tiles -> score must cap at 62.5 tile points
            for idx in range(60):
                mem.record_visited_tile(342, 100 + idx, 845, turn=idx + 1)
            score_60 = wd.compute_progress_score(st_r201)
            for idx in range(60, 150):
                mem.record_visited_tile(342, 100 + idx, 845, turn=idx + 1)
            score_150 = wd.compute_progress_score(st_r201)
            assert score_60 == score_150, f"Expected tile score to cap after 50 tiles: {score_60} vs {score_150}"

            # Farming 10 wild battles on Route 201 decays & caps battle reward
            for b_idx in range(10):
                st_b = PearlGameState(
                    game_loaded=True,
                    ui_state="battle",
                    overworld={"map_id": 342, "map_name": "Route 201", "x": 140, "y": 845, "badges": []},
                    party=st_r201.party,
                    battle={"active": True, "is_wild": True, "opponent": {"hp": 10, "max_hp": 10}},
                )
                wd.on_turn(200 + b_idx * 3, st_b)
                st_b2 = PearlGameState(
                    game_loaded=True,
                    ui_state="battle",
                    overworld={"map_id": 342, "map_name": "Route 201", "x": 140, "y": 845, "badges": []},
                    party=st_r201.party,
                    battle={"active": True, "is_wild": True, "opponent": {"hp": 0, "max_hp": 10}},
                )
                wd.on_turn(201 + b_idx * 3, st_b2)
                wd.on_turn(202 + b_idx * 3, st_r201)
            assert wd._battle_damage_reward <= 60.0
            assert wd._battles_cleared_reward == 35.0, f"Expected 20+10+5=35 clear cap, got {wd._battles_cleared_reward}"

            # XP farming on Route 201 is capped per tier
            st_xp_farm = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 342, "map_name": "Route 201", "x": 140, "y": 845, "badges": []},
                party=[{"slot": 1, "species_id": 390, "species": "Chimchar", "level": 5, "hp": 20, "max_hp": 20, "xp": 999999}],
            )
            st_xp_mid = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 342, "map_name": "Route 201", "x": 140, "y": 845, "badges": []},
                party=[{"slot": 1, "species_id": 390, "species": "Chimchar", "level": 5, "hp": 20, "max_hp": 20, "xp": 50000}],
            )
            assert wd.compute_progress_score(st_xp_farm) == wd.compute_progress_score(st_xp_mid)

            # Entering Sandgem Town, Route 202, Jubilife City, Trainers' School, Oreburgh City + story milestones
            b_r201, _ = progression_milestone_bonus({342}, st_r201, had_parcel=True)
            b_sand, ach_sand = progression_milestone_bonus({342, 418}, st_r201, had_parcel=True)
            b_jubilife, ach_jub = progression_milestone_bonus({342, 418, 343, 3, 29}, st_r201, had_parcel=True)
            assert b_sand > b_r201 and "map:Sandgem Town" in ach_sand
            assert b_jubilife > b_sand and {"map:Route 202", "map:Jubilife City", "map:Trainers' School"}.issubset(ach_jub)

            st_story = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 45, "map_name": "Oreburgh City", "x": 300, "y": 750, "badges": ["Coal"]},
                party=st_r201.party,
                bag={"key_items": [{"id": 443, "name": "Town Map", "qty": 1}, {"id": 450, "name": "Pokétch", "qty": 1}]},
            )
            b_ore, ach_ore = progression_milestone_bonus({342, 418, 343, 3, 29, 344, 290, 45}, st_story, had_parcel=True)
            assert {"story:parcel_delivered", "story:poketch_obtained", "story:badge_1_coal", "map:Oreburgh City"}.issubset(ach_ore)
            assert b_ore > b_jubilife

            # Watchdog persists milestones in best_checkpoint.json & swarm_runner reads it
            wd.on_turn(250, st_story)
            prog = read_swarm_progress(Path(td) / "saves")
            assert "story:badge_1_coal" in prog["milestones"] and prog["max_tier"] >= 8
        finally:
            mem.close()

    # 2. rank_open_borders prefers forward progression over backtracking
    r201_borders = lib.get_open_borders(342)
    ranked_r201 = rank_open_borders(342, r201_borders, {342})
    assert int(ranked_r201[0]["target_map_id"]) == 418

    # 3. Verification Gate: all 3 FastExplorerWorker roles advance Route 201 -> Sandgem -> Route 202 -> Jubilife
    class _CorridorSimEnv:
        def __init__(self, profile: Any) -> None:
            self.profile = profile
            self.map_id = 342
            self.x = 120
            self.y = 850
            self.facing = "Right"
            self.blocked: set[tuple[int, int]] = {
                (140, 845), (140, 846),  # hedge obstacle on Route 201
                (186, 835), (187, 835),  # obstacle south of Sandgem->Route 202 border
            }

        def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
            if name in ("step_action", "inject_input"):
                btns = args.get("buttons") or []
                for b in btns:
                    if b in VALID_DIRECTIONS:
                        self.facing = b
                        dx, dy = VALID_DIRECTIONS[b]
                        nx, ny = self.x + dx, self.y + dy
                        if (nx, ny) not in self.blocked:
                            self.x, self.y = nx, ny
                            self._update_map()
                return {"content": [{"type": "text", "text": json.dumps({"ok": True, "frames_stepped": 6})}]}
            return {"content": [{"type": "text", "text": json.dumps({"ok": True})}]}

        def _update_map(self) -> None:
            if self.map_id == 342:
                if self.x >= 160 and 843 <= self.y <= 847:
                    self.map_id = 418
                elif self.y >= 864 and 110 <= self.x <= 113:
                    self.map_id = 411
            elif self.map_id == 418:
                if self.x <= 159 and 843 <= self.y <= 847:
                    self.map_id = 342
                elif self.y <= 831 and 184 <= self.x <= 189:
                    self.map_id = 343
            elif self.map_id == 343:
                if self.y >= 832 and 184 <= self.x <= 189:
                    self.map_id = 418
                elif self.y <= 799 and 170 <= self.x <= 177:
                    self.map_id = 3
            elif self.map_id == 3:
                if self.y >= 800 and 170 <= self.x <= 177:
                    self.map_id = 343

        def read_state(self) -> PearlGameState:
            return PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={
                    "map_id": self.map_id,
                    "map_name": lib.get_map_name(self.map_id),
                    "x": self.x,
                    "y": self.y,
                    "facing": self.facing,
                    "badges": [],
                },
                party=[{"slot": 1, "species_id": 390, "species": "Chimchar", "level": 5, "hp": 20, "max_hp": 20, "xp": 150}],
                can_move=True,
            )

    ram_base = PokemonPearlRAMReader(FakeMCPClient(), library=lib)
    for wid in ("fast-1", "fast-2", "fast-3"):
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.sqlite", worker_id=wid)
            try:
                env = _CorridorSimEnv(ram_base.profile)
                macros = ActionMacros(env, env, mem, frame_sleep=0.0)
                wd = ProgressWatchdog(env, mem, Path(td) / "saves", savestate_interval_sec=0.0)
                worker = FastExplorerWorker(env, env, macros, lib, mem, wd)
                for t in range(1, 35):
                    worker.step(t)
                    if 3 in mem.get_visited_maps():
                        break
                vmaps = mem.get_visited_maps()
                assert {342, 418, 343, 3}.issubset(vmaps), f"Worker {wid} failed to reach Jubilife: visited={vmaps}"
                assert 411 not in vmaps, f"Worker {wid} backtracked to Twinleaf Town: visited={vmaps}"
            finally:
                mem.close()

    print("[PASS] Phase 3 swarm reward caps, milestones & open-border corridor gate tests")


def test_swarm_log_regression_fixes() -> None:
    import tempfile
    import play_agent
    from action_macros import ActionMacros
    from battle_controller import battle_move, battle_run, filter_battle_tools
    from fast_explorer import FastExplorerWorker
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlGameState
    from state_builder import AGENT_TOOLS
    from watchdog import ProgressWatchdog

    lib = GameLibrary()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mem = MemoryStore(tmp_path / "mem.sqlite", worker_id="test")
        try:
            mock = FakeMCPClient()
            wd = ProgressWatchdog(mock, mem, savestate_dir=tmp_path)

            # 1. filter_battle_tools hides raw UI & overworld tools in battle, keeps battle_move fallback
            battle_st = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                party=[{"slot": 1, "species": "Chimchar", "hp": 19, "max_hp": 19, "level": 5, "status": "OK", "moves": [{"slot": 1, "name": "Scratch", "pp": 35}]}],
                bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 3}]},
                battle={
                    "active": True,
                    "is_wild": True,
                    "opponent": {"species": "Starly", "hp": 14, "max_hp": 14, "level": 3, "status": "OK"},
                    "moves": [{"slot": 1, "name": "Scratch", "type": "Normal", "pp": 35, "touch_x": 68, "touch_y": 66}],
                },
            )
            filtered_names = {t["name"] for t in filter_battle_tools(AGENT_TOOLS, battle_st, watchdog=wd, turn=1)}
            for forbidden in ("tap_screen", "press_sequence", "go_to_connected_map", "enter_building", "navigate_to", "move_steps", "talk_npc"):
                assert forbidden not in filtered_names, f"{forbidden} should be filtered out in battle"
            assert "battle_move" in filtered_names

            wd.record_battle_outcome("battle_move", False, turn=1, error_code="MENU_DESYNC")
            wd.record_battle_outcome("battle_run", False, turn=1, error_code="MENU_DESYNC")
            wd.record_battle_outcome("throw_pokeball", False, turn=1, error_code="NO_POKEBALLS")
            wd.record_battle_outcome("battle_use_item", False, turn=1, error_code="MENU_DESYNC")
            wd.record_battle_outcome("switch_pokemon", False, turn=1, error_code="MENU_DESYNC")
            wd.record_battle_outcome("decide_move_learn", False, turn=1, error_code="MENU_DESYNC")
            fallback_names = {t["name"] for t in filter_battle_tools(AGENT_TOOLS, battle_st, watchdog=wd, turn=1)}
            assert "battle_move" in fallback_names, "battle_move must remain as last-resort combat tool"

            # 2. battle_move & battle_run work when menu_state is None and dialogue_text is empty
            class _NoMenuStateRAM:
                def __init__(self) -> None:
                    self.calls = 0
                    self.mode = "move"

                def read_state(self) -> PearlGameState:
                    self.calls += 1
                    if self.mode == "move":
                        opp_hp = 8 if self.calls >= 6 else 14
                        return PearlGameState(
                            game_loaded=True,
                            ui_state="battle",
                            party=[{"slot": 1, "species": "Chimchar", "hp": 19, "max_hp": 19, "level": 5}],
                            battle={
                                "active": True,
                                "is_wild": True,
                                "opponent": {"species": "Starly", "hp": opp_hp, "max_hp": 14, "level": 3},
                                "moves": [{"slot": 1, "name": "Scratch", "type": "Normal", "pp": 35, "touch_x": 68, "touch_y": 66}],
                            },
                        )
                    if self.calls >= 6:
                        return PearlGameState(game_loaded=True, ui_state="overworld", can_move=True, overworld={"map_id": 342, "x": 100, "y": 870})
                    return PearlGameState(
                        game_loaded=True,
                        ui_state="battle",
                        battle={"active": True, "is_wild": True, "opponent": {"species": "Starly", "hp": 14, "max_hp": 14}},
                    )

            class _StubMacros:
                def __init__(self, ram: Any) -> None:
                    self.ram = ram
                    self.sleeps: list[int] = []
                    self.seqs: list[list[str]] = []
                    self.taps: list[tuple[int, int]] = []

                def _sleep_frames(self, f: int) -> None:
                    self.sleeps.append(f)

                def press_sequence(self, buttons: list[str], hold_frames: int = 4, delay_frames: int = 4) -> dict[str, Any]:
                    self.seqs.append(list(buttons))
                    return {"pressed": list(buttons)}

                def tap_screen(self, x: int, y: int, hold_frames: int = 6) -> dict[str, Any]:
                    self.taps.append((x, y))
                    return {"tapped": {"x": x, "y": y}}

            nm_ram = _NoMenuStateRAM()
            nm_macros = _StubMacros(nm_ram)
            mv_res = battle_move(nm_macros, nm_ram, 1, max_attempts=1)
            assert mv_res["used"] is True and mv_res["opp_hp"] == 8
            assert 15 in nm_macros.sleeps and 28 in nm_macros.sleeps

            nm_ram.mode = "run"
            nm_ram.calls = 0
            run_res = battle_run(nm_macros, nm_ram, max_attempts=1)
            assert run_res["escaped"] is True

            # 3. play_agent does not blacklist nav on battle interruption & falls back to battle_move
            wd2 = ProgressWatchdog(mock, mem, savestate_dir=tmp_path)
            for t in (1, 2):
                play_agent._record_tool_side_effects(
                    tname="go_to_connected_map",
                    targs={"target_map_name": "Sandgem Town"},
                    res={"arrived": False, "reason": "not_in_overworld:battle"},
                    turn=t,
                    state=battle_st,
                    ram_reader=nm_ram,  # type: ignore[arg-type]
                    memory=mem,
                    watchdog=wd2,
                )
            assert not wd2.is_nav_blacklisted("go_to_connected_map", "Sandgem Town", turn=3)

            class _EmptyLLM:
                def chat(self, **kwargs: Any) -> dict[str, Any]:
                    return {"message": {"content": "", "tool_calls": []}, "done_reason": "stop"}

                def chat_with_tools(self, **kwargs: Any) -> dict[str, Any]:
                    return {"message": {"content": "", "tool_calls": []}, "done_reason": "stop"}

                def parse_tool_calls(self, resp: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
                    return [], {"content": ""}, ""

            class _LocalFakeRAM:
                def __init__(self, st: PearlGameState) -> None:
                    self.state = st
                    self.profile = None

                def read_state(self) -> PearlGameState:
                    return self.state

            fake_ram_b = _LocalFakeRAM(battle_st)
            fb_macros = ActionMacros(mock, fake_ram_b, mem, frame_sleep=0.0)
            turn_info = play_agent.run_single_turn(
                turn=1,
                ollama=_EmptyLLM(),
                mcp=mock,
                ram_reader=fake_ram_b,  # type: ignore[arg-type]
                macros=fb_macros,
                library=lib,
                memory=mem,
                watchdog=wd2,
                model="qwen3:30b-a3b",
                native_tools=True,
                use_screenshot=False,
            )
            assert turn_info["actions"][0]["name"] == "battle_move"

            # 4. FastExplorerWorker: too_many_obstacles avoidance, roam->blocked recovery, trainer no-run, locked B & NPC ban
            ring_path = tmp_path / "ring_0.ml1"
            ring_path.write_bytes(b"RING")

            class _BlockedWorkerMacros:
                def __init__(self, ram: Any) -> None:
                    self.ram = ram
                    self.seqs: list[list[str]] = []
                    self.nav_calls = 0

                def _sleep_frames(self, f: int) -> None:
                    pass

                def press_sequence(self, buttons: list[str], hold_frames: int = 4, delay_frames: int = 4) -> dict[str, Any]:
                    self.seqs.append(list(buttons))
                    return {"pressed": list(buttons)}

                def tap_screen(self, x: int, y: int, hold_frames: int = 6) -> dict[str, Any]:
                    return {"tapped": {"x": x, "y": y}}

                def navigate_to(self, x: int, y: int, max_steps: int = 12, run: bool = True, turn_num: int = 0) -> dict[str, Any]:
                    self.nav_calls += 1
                    return {"arrived": False, "steps_taken": 0, "reason": "too_many_obstacles"}

                def move_steps(self, d: str, count: int = 6, run: bool = True, turn_num: int = 0) -> dict[str, Any]:
                    return {"stopped_reason": "blocked"}

                def wait_seconds(self, s: float) -> None:
                    pass

            ov_st = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                can_move=True,
                overworld={"map_id": 418, "map_name": "Sandgem Town", "x": 4, "y": 9},
                map_events={"warps": [], "npcs": []},
            )
            fe_ram = _LocalFakeRAM(ov_st)
            fe_macros = _BlockedWorkerMacros(fe_ram)
            fe_wd = ProgressWatchdog(mock, mem, savestate_dir=tmp_path)
            worker = FastExplorerWorker(mock, fe_ram, fe_macros, lib, mem, fe_wd, rng_seed=7)  # type: ignore[arg-type]
            worker.navigator = None  # force local frontier nav / roam
            mem.mark_blocked_tile(418, 5, 9)

            outcomes_fe = [worker.step(t)["outcome"] for t in range(1, 20)]
            assert any(s == ["B", "B"] for s in fe_macros.seqs), "Expected B,B recovery on blocked streak"
            assert (418, 5, 9) not in mem.get_blocked_tiles(418), "Adjacent blocked tiles should be cleared on recovery"
            assert any(o.startswith("overworld_rollback:") for o in outcomes_fe), f"Expected overworld_rollback, got {outcomes_fe}"

            # Trainer battle never attempts battle_run
            trainer_st = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                party=[{"slot": 1, "species": "Chimchar", "hp": 19, "max_hp": 19, "level": 5}],
                battle={
                    "active": True,
                    "is_wild": False,
                    "opponent": {"species": "Starly", "hp": 14, "max_hp": 14, "level": 5},
                    "moves": [{"slot": 1, "name": "Scratch", "type": "Normal", "pp": 35, "touch_x": 68, "touch_y": 66}],
                },
            )
            worker._reset_battle_state()
            worker._battle_turns = 15
            tr_out = worker._step_battle(trainer_st, turn=25)
            assert tr_out.startswith("battle_move:"), f"Trainer battle must not run, got {tr_out}"

            # locked_rollback after talk_npc bans the triggering NPC
            worker._last_npc_talked = (418, 0, 30)
            worker._locked_turns = 29
            worker._last_rollback_turn = -100
            fe_ram.state = PearlGameState(
                game_loaded=True,
                ui_state="cutscene_or_locked",
                can_move=False,
                overworld={"map_id": 418, "x": 7, "y": 8},
            )
            rb_info = worker.step(35)
            assert rb_info["outcome"].startswith("locked_rollback:")
            assert worker._npc_cooldown_until.get((418, 0), 0) >= 600
        finally:
            mem.close()

    print("[PASS] Swarm & VLM log regression fixes (tool filter, battle fallback, blocked/NPC recovery)")


def main() -> int:
    test_multi_worker_fast_explorer_and_visualizer()
    test_anti_stagnation_fixes()
    test_fast_explorer_loop_escapes()
    test_oscillation_npc_cooldown_and_battle_tap_escape()
    test_swarm_diversity_and_border_logging()
    test_swarm_teacher_and_exporter_improvements()
    test_phase3_swarm_rewards_and_border_crossing()
    test_swarm_log_regression_fixes()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
