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

from test_fixtures import FakeMCPClient, FakeOllamaClient, _MCP_ROOT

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


def _check_no_forbidden_schema_keys(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in ("oneOf", "anyOf", "allOf"), f"Forbidden schema key {k!r} at {path}"
            _check_no_forbidden_schema_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_forbidden_schema_keys(item, f"{path}[{idx}]")


def test_memory_store_and_library() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "mem.sqlite"
        mem = MemoryStore(db_path)
        try:
            mem.update_goal("Beat Roark", "Heal at Pokémon Center")
            for i in range(12):
                mem.record_action(i + 1, "move_steps", {"direction": "Up"}, "ok")
            pad = mem.get_scratchpad()
            assert pad["current_goal"] == "Beat Roark"
            assert len(pad["last_actions"]) == 10
            assert pad["last_actions"][0]["turn"] == 3

            id1 = mem.add_knowledge("battle", "Water moves deal 4x to Geodude", map_id=46)
            id2 = mem.add_knowledge("battle", "Water moves deal 4x to Geodude", map_id=46)
            assert id1 == id2

            mem.add_reflection(50, "periodic_50", "Explored Oreburgh", ["Heal before gym"])
            md_path = mem.export_markdown()
            assert md_path.is_file()
            md_text = md_path.read_text(encoding="utf-8")
            assert "Beat Roark" in md_text and "Geodude" in md_text

            lib = GameLibrary(memory_store=mem)
            res = lib.search("Geodude", category="all")
            assert res["pokedex"][0]["name"] == "Geodude"
            assert res["type_chart"][0]["weak_4x"] == ["Water", "Grass"]
            assert len(res["memory"]) == 1
        finally:
            mem.close()
    print("[PASS] MemoryStore & searchable GameLibrary tests")


def test_watchdog_and_agent_loop() -> None:
    for tool in AGENT_TOOLS:
        _check_no_forbidden_schema_keys(tool["inputSchema"], tool["name"])
    press_tool = next(t for t in AGENT_TOOLS if t["name"] == "press_sequence")
    assert press_tool["inputSchema"]["properties"]["buttons"]["items"]["enum"] == [
        "Up", "Down", "Left", "Right", "A", "B", "X", "Y"
    ]

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite")
        lib = GameLibrary(memory_store=mem)
        mcp = FakeMCPClient()
        profile = PearlMemoryProfile()
        base = 0x02200000
        mcp.write_u32(profile.base_ptr_addr, base)
        mcp.write_u16(base + profile.map_id_offset, 302)
        mcp.write_s16(base + profile.x_offset, 5)
        mcp.write_s16(base + profile.y_offset, 5)
        pkm = encrypt_gen4_pkm(pid=0x11223344, species_id=390, level=5, hp=20, max_hp=20, xp=100)
        mcp.write_u8(base + profile.party_count_offset, 1)
        mcp.write_ram(base + profile.party_data_offset, pkm)

        reader = PokemonPearlRAMReader(mcp, library=lib, profile=profile)
        macros = ActionMacros(mcp, reader, mem, frame_sleep=0.0)
        wd = ProgressWatchdog(
            mcp,
            mem,
            savestate_dir=Path(td) / "states",
            savestate_interval_sec=60.0,
            ring_size=3,
            stuck_threshold_turns=3,
            reflect_interval_turns=5,
        )

        # Turn 1: saves ring_0.ml1, gains progress
        t1 = wd.on_turn(1, reader.read_state(), now=100.0)
        assert t1.savestate_path is not None and t1.savestate_path.endswith("ring_0.ml1")
        assert t1.turns_since_progress == 0

        # Turns 2..4: no progress -> triggers stuck alert at 3 stuck turns
        wd.on_turn(2, reader.read_state(), now=110.0)
        wd.on_turn(3, reader.read_state(), now=120.0)
        t4 = wd.on_turn(4, reader.read_state(), now=165.0)
        assert t4.savestate_path is not None and t4.savestate_path.endswith("ring_1.ml1")
        assert t4.stuck_alert is not None
        assert t4.loop_penalty > 0 and t4.score_delta < 0
        assert "stuck in the same area" in t4.stuck_alert

        # Turn 5: periodic reflection + end-to-end run_single_turn
        ollama = FakeOllamaClient([
            {"content": json.dumps({"summary": "Got stuck at (5,5)", "lessons": ["Try walking North"], "new_sub_goal": "Walk North"})},
            {"tool_calls": [{"function": {"name": "check_type_matchup", "arguments": {"attack_type": "Water", "defender": "Geodude"}}}]},
        ])
        turn_res = run_single_turn(
            turn=5,
            ollama=ollama,  # type: ignore[arg-type]
            mcp=mcp,
            ram_reader=reader,
            macros=macros,
            library=lib,
            memory=mem,
            watchdog=wd,
            model="mock-vlm",
            native_tools=True,
            screenshot_max_width=256,
        )
        assert turn_res["reflection"] is not None
        assert turn_res["reflection"]["trigger"] == "periodic_50"
        assert "4.0" in turn_res["outcome"]
        assert len(mem.get_recent_reflections(1)) == 1
        mem.close()
    print("[PASS] Watchdog & PlayAgent end-to-end turn + reflection tests")


def test_training_exporter() -> None:
    import sqlite3
    from export_training_data import emit_colab_bundle, export_trajectories
    from memory_store import MemoryStore

    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "legacy.sqlite"
        # Create a legacy turns table without the new columns to test ALTER TABLE migration
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE turns (
                worker_id TEXT NOT NULL,
                turn INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                map_id INTEGER,
                x INTEGER,
                y INTEGER,
                ui_state TEXT NOT NULL,
                progress_score REAL NOT NULL,
                action_name TEXT NOT NULL,
                action_args_json TEXT NOT NULL,
                outcome TEXT NOT NULL,
                PRIMARY KEY (worker_id, turn)
            );
            """
        )
        conn.close()

        mem = MemoryStore(db_path, worker_id="w0")
        try:
            # 1. Good positive-delta turn
            mem.record_turn(
                1, 411, 5, 5, "overworld", 152.0, "move_steps", {"direction": "Up", "count": 2},
                'move_steps={"steps_completed":2}',
                prompt_text="TURN 1 PROMPT",
                assistant_thought="Move north toward Route 201.",
                tool_calls=[{"name": "move_steps", "arguments": {"direction": "Up", "count": 2}}],
                score_delta=4.0,
                model_name="qwen3:32b",
                profile_id="pearl_usa_rev5",
            )
            # 2. Duplicate of turn 1 -> should be deduplicated
            mem.record_turn(
                2, 411, 5, 5, "overworld", 152.0, "move_steps", {"direction": "Up", "count": 2},
                'move_steps={"steps_completed":2}',
                prompt_text="TURN 1 PROMPT",
                assistant_thought="Move north toward Route 201.",
                tool_calls=[{"name": "move_steps", "arguments": {"direction": "Up", "count": 2}}],
                score_delta=4.0,
            )
            # 3. Bad outcome -> should be filtered out
            mem.record_turn(
                3, 411, 5, 5, "overworld", 152.0, "navigate_to", {"x": 99, "y": 99},
                'navigate_to={"arrived":false,"reason":"no_path_found"}',
                prompt_text="TURN 3 PROMPT",
                tool_calls=[{"name": "navigate_to", "arguments": {"x": 99, "y": 99}}],
                score_delta=0.0,
            )
            # 4. Empty action -> should be filtered out
            mem.record_turn(
                4, 411, 5, 5, "overworld", 152.0, "none", {},
                "no_tool_call: ...",
                prompt_text="TURN 4 PROMPT",
                tool_calls=[],
                score_delta=0.0,
            )
        finally:
            mem.close()

        out_chatml = Path(td) / "train_chatml.jsonl"
        stats = export_trajectories(db_paths=[db_path], output_path=out_chatml, fmt="chatml")
        assert stats["exported"] == 1
        assert stats["skipped_duplicate"] == 1
        assert stats["skipped_bad_outcome"] == 2
        lines = out_chatml.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["messages"][0]["role"] == "system"
        assert rec["messages"][2]["tool_calls"][0]["function"]["name"] == "move_steps"

        out_sg = Path(td) / "train_sharegpt.jsonl"
        stats_sg = export_trajectories(db_paths=[db_path], output_path=out_sg, fmt="sharegpt")
        assert stats_sg["exported"] == 1
        sg_rec = json.loads(out_sg.read_text(encoding="utf-8").strip())
        assert "<tool_call>" in sg_rec["conversations"][2]["value"]

        tp, mp = emit_colab_bundle(Path(td) / "colab_bundle")
        assert tp.is_file() and mp.is_file()
    print("[PASS] SQLite migration, trajectory filtering/dedup & Colab QLoRA exporter tests")


def test_llm_clients_and_colab_kit() -> None:
    from llm_client import GeminiClient, OpenAICompatClient, RemoteOllamaClient, create_llm_client

    assert isinstance(create_llm_client(provider="auto", model="qwen3:14b"), RemoteOllamaClient)
    assert isinstance(create_llm_client(provider="auto", base_url="http://localhost:8000/v1", model="Qwen/Qwen3-32B"), OpenAICompatClient)
    assert isinstance(create_llm_client(provider="auto", model="gemini-2.5-flash", api_key="test-key"), GeminiClient)

    captured: list[tuple[str, dict[str, Any]]] = []
    oai = OpenAICompatClient(base_url="http://colab.local:8000/v1", api_key="secret")

    def _fake_oai_post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        captured.append((url, payload))
        assert headers.get("Authorization") == "Bearer secret"
        return {
            "choices": [{
                "finish_reason": "length",
                "message": {
                    "content": "Moving up.",
                    "reasoning_content": "Need to exit room.",
                    "tool_calls": [{
                        "type": "function",
                        "function": {"name": "move_steps", "arguments": '{"direction":"Up","count":2}'},
                    }],
                },
            }]
        }

    oai._post_json = _fake_oai_post  # type: ignore[method-assign]
    oai_resp = oai.chat(
        model="Qwen/Qwen3-32B",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "move_steps", "description": "move", "parameters": {"type": "object", "properties": {}}}}],
        num_predict=512,
    )
    assert captured[0][0].endswith("/v1/chat/completions")
    assert oai_resp["done_reason"] == "length"
    assert oai_resp["message"]["tool_calls"][0]["function"]["name"] == "move_steps"
    assert oai_resp["message"]["tool_calls"][0]["function"]["arguments"] == {"direction": "Up", "count": 2}

    gem = GeminiClient(api_key="gem-secret")
    gem_captured: list[tuple[str, dict[str, Any]]] = []

    def _fake_gem_post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        gem_captured.append((url, payload))
        return {
            "candidates": [{
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"text": "Entering warp."},
                        {"functionCall": {"name": "enter_warp", "args": {"x": 8, "y": 2}}},
                    ]
                },
            }]
        }

    gem._post_json = _fake_gem_post  # type: ignore[method-assign]
    gem_resp = gem.chat(
        model="gemini-2.5-flash",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "warp"}],
        tools=[{"type": "function", "function": {"name": "enter_warp", "description": "warp", "parameters": {"type": "object", "additionalProperties": False, "properties": {"x": {"type": "integer"}}}}}],
        num_predict=256,
    )
    assert "gemini-2.5-flash:generateContent" in gem_captured[0][0]
    assert "systemInstruction" in gem_captured[0][1]
    assert "additionalProperties" not in json.dumps(gem_captured[0][1]["tools"])
    assert gem_resp["done_reason"] == "stop"
    assert gem_resp["message"]["tool_calls"][0]["function"] == {"name": "enter_warp", "arguments": {"x": 8, "y": 2}}

    nb_path = _MCP_ROOT / "training" / "colab_pokemon_ai.ipynb"
    sh_path = _MCP_ROOT / "training" / "colab_setup.sh"
    assert nb_path.is_file() and sh_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 6
    print("[PASS] Multi-provider LLM connector (Ollama/OpenAI/Gemini) & Colab kit tests")


def test_cutscene_lock_escape() -> None:
    import play_agent
    from action_macros import ActionMacros
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlMemoryProfile, PokemonPearlRAMReader
    from watchdog import ProgressWatchdog, WatchdogTick

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite")
        try:
            lib = GameLibrary(memory_store=mem)
            mock = FakeMCPClient()
            prof = PearlMemoryProfile()
            base = 0x02200000
            mock.write_u32(prof.base_ptr_addr, base)
            mock.write_u16(base + prof.map_id_offset, 411)
            mock.write_s16(base + prof.x_offset, 10)
            mock.write_s16(base + prof.y_offset, 10)

            ram = PokemonPearlRAMReader(mock, library=lib, profile=prof)
            macros = ActionMacros(mock, ram, mem, frame_sleep=0.0)
            wd = ProgressWatchdog(mock, mem, savestate_dir=Path(td) / "ss", savestate_interval_sec=0)

            # Record two prior navigate_to failures with ui_changed:cutscene_or_locked
            mem.record_action(1, "navigate_to", {"x": 116, "y": 885}, 'navigate_to={"arrived":false,"reason":"ui_changed:cutscene_or_locked"}')
            mem.record_action(2, "press_sequence", {"buttons": ["A"]}, 'press_sequence={"pressed":["A"]}')
            mem.record_action(3, "navigate_to", {"x": 116, "y": 885}, 'navigate_to={"arrived":false,"reason":"ui_changed:cutscene_or_locked"}')

            st = ram.read_state()
            prompt = play_agent.build_turn_prompt(
                turn=4,
                state=st,
                tick=WatchdogTick(progress_score=100.0, score_delta=0.0, turns_since_progress=4),
                memory=mem,
                library=lib,
            )
            assert "ui_changed:cutscene_or_locked" in prompt and "go_to_connected_map" in prompt and "explore_direction" not in prompt

            fake_llm = FakeOllamaClient([{
                "content": "",
                "tool_calls": [{"function": {"name": "navigate_to", "arguments": {"x": 116, "y": 885}}}],
            }])
            res = play_agent.run_single_turn(
                turn=4,
                ollama=fake_llm,
                mcp=mock,
                ram_reader=ram,
                macros=macros,
                library=lib,
                memory=mem,
                watchdog=wd,
                model="qwen3:32b",
                native_tools=True,
                use_screenshot=False,
            )
            assert res["outcome"].startswith("explore_direction="), f"Expected explore_direction override, got {res['outcome']}"
        finally:
            mem.close()
    print("[PASS] Cutscene-lock ping-pong auto-escape regression test")


def test_colab_log_regression_fixes() -> None:
    import play_agent
    from action_macros import ActionMacros
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlGameState, PokemonPearlRAMReader
    from watchdog import WatchdogTick

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite")
        try:
            lib = GameLibrary(memory_store=mem)
            profile = PokemonPearlRAMReader(FakeMCPClient(), library=lib).profile
            base = 0x02200000

            # 1. explore_direction('Right') clears an 8-tile vertical corridor (y=863 -> y=855)
            mcp = FakeMCPClient()
            mcp.write_u32(profile.base_ptr_addr, base)
            mcp.write_u16(base + profile.map_id_offset, 342)
            mcp.write_s16(base + profile.x_offset, 113)
            mcp.write_s16(base + profile.y_offset, 863)

            def sim_corridor(args: dict[str, Any]) -> None:
                btns = args.get("buttons", [])
                cx = struct.unpack("<h", mcp.ram[base - 0x02000000 + profile.x_offset : base - 0x02000000 + profile.x_offset + 2])[0]
                cy = struct.unpack("<h", mcp.ram[base - 0x02000000 + profile.y_offset : base - 0x02000000 + profile.y_offset + 2])[0]
                dx, dy = (1, 0) if "Right" in btns else ((-1, 0) if "Left" in btns else ((0, -1) if "Up" in btns else (0, 1)))
                nx, ny = cx + dx, cy + dy
                # Trees block x=112 everywhere and x=114 for y=856..863; open East at y<=855
                if nx == 112 or (nx == 114 and ny >= 856) or ny > 863:
                    return
                mcp.write_s16(base + profile.x_offset, nx)
                mcp.write_s16(base + profile.y_offset, ny)

            mcp.on_inject = sim_corridor
            reader = PokemonPearlRAMReader(mcp, library=lib, profile=profile)
            macros = ActionMacros(mcp, reader, mem, frame_sleep=0.0)
            res_exp = macros.explore_direction("Right", max_steps=20, run=False)
            assert res_exp["end_pos"][1] >= 114 and res_exp["end_pos"][2] <= 855, (
                f"Expected explore_direction('Right') to clear corridor to x=114, y<=855, got {res_exp}"
            )

            # 2. navigate_to avoids unintended warp tiles in map_events
            mcp_w = FakeMCPClient()
            mcp_w.write_u32(profile.base_ptr_addr, base)
            mcp_w.write_u16(base + profile.map_id_offset, 411)
            mcp_w.write_s16(base + profile.x_offset, 0)
            mcp_w.write_s16(base + profile.y_offset, 0)

            class _WarpReader(PokemonPearlRAMReader):
                def read_state(self) -> PearlGameState:
                    st = super().read_state()
                    st.map_events = {
                        "warps": [{"x": 1, "y": 0, "dest_map_id": 412, "dest_map_name": "House"}],
                        "npcs": [],
                        "interactables": [],
                    }
                    return st

            visited_nav: list[tuple[int, int]] = []
            def sim_warp_avoid(args: dict[str, Any]) -> None:
                btns = args.get("buttons", [])
                cx = struct.unpack("<h", mcp_w.ram[base - 0x02000000 + profile.x_offset : base - 0x02000000 + profile.x_offset + 2])[0]
                cy = struct.unpack("<h", mcp_w.ram[base - 0x02000000 + profile.y_offset : base - 0x02000000 + profile.y_offset + 2])[0]
                dx, dy = (1, 0) if "Right" in btns else ((-1, 0) if "Left" in btns else ((0, -1) if "Up" in btns else (0, 1)))
                mcp_w.write_s16(base + profile.x_offset, cx + dx)
                mcp_w.write_s16(base + profile.y_offset, cy + dy)
                visited_nav.append((cx + dx, cy + dy))

            mcp_w.on_inject = sim_warp_avoid
            nav_res = ActionMacros(mcp_w, _WarpReader(mcp_w, library=lib, profile=profile), mem, frame_sleep=0.0).navigate_to(2, 0, max_steps=10)
            assert nav_res["arrived"] is True and (1, 0) not in visited_nav, (
                f"Expected navigate_to to route around warp (1, 0), visited={visited_nav}"
            )

            # 3. run_reflection(stall_15, use_screenshot=False) must NOT attach images
            seen_messages: list[dict[str, Any]] = []
            class _NoVisionLLM:
                def chat(self, **kwargs: Any) -> dict[str, Any]:
                    seen_messages.extend(kwargs.get("messages") or [])
                    return {"message": {"content": '{"summary":"ok","lessons":["Head Up to y=855"]}'}}

            st_r201 = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 342, "map_name": "Route 201", "x": 113, "y": 863, "facing": "Right", "badges": []},
                can_move=True,
            )
            play_agent.run_reflection(
                turn=15,
                trigger="stall_15",
                state=st_r201,
                ollama=_NoVisionLLM(),
                mcp=mcp,
                memory=mem,
                model="qwen3:32b",
                use_screenshot=False,
            )
            assert all("images" not in m for m in seen_messages), "stall_15 attached images in RAM-only mode"

            # 4. Route 201 southern corridor hint & South-border frontier exclusion
            tick = WatchdogTick(progress_score=100.0, score_delta=0.0, turns_since_progress=5)
            prompt = play_agent.build_turn_prompt(turn=10, state=st_r201, tick=tick, memory=mem, library=lib)
            assert "y<=855" in prompt and "Up" in prompt, f"Expected Route 201 corridor North hint, got:\n{prompt}"
            assert "navigate_to(x=114, y=865)" not in prompt and "y=864)" not in prompt, (
                f"Expected Twinleaf tiles (y>=864) excluded from Route 201 frontier:\n{prompt}"
            )
        finally:
            mem.close()
    print("[PASS] Colab log regression fixes (corridor clear, warp avoid, stall_15 ram-only, R201 hint)")


def test_phase4_decomposition_and_unified_client() -> None:
    import llm_client
    import navigator
    import planner
    import play_agent
    import state_builder
    from action_macros import ActionMacros
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlMemoryProfile, PokemonPearlRAMReader, encrypt_gen4_pkm
    from watchdog import ProgressWatchdog

    # 1. Verify decomposition boundaries & slim play_agent.py
    play_agent_path = Path(__file__).resolve().parents[1] / "agents" / "play_agent.py"
    line_count = len(play_agent_path.read_text(encoding="utf-8").splitlines())
    assert line_count < 700, f"Expected slim play_agent.py (<700 lines), got {line_count}"
    assert hasattr(state_builder, "build_turn_prompt") and hasattr(state_builder, "AGENT_TOOLS")
    assert hasattr(navigator, "resolve_overworld_stuck_call") and hasattr(navigator, "find_frontier_fallback")
    assert hasattr(planner, "decide_turn_actions") and hasattr(planner, "dispatch_agent_tool")
    assert hasattr(llm_client, "create_llm_client") and hasattr(llm_client, "extract_tool_calls")

    # 2. Verification Gate: run_single_turn works with BOTH Ollama (Qwen) and Gemini via unified client
    lib = GameLibrary()
    mock = FakeMCPClient()
    prof = PearlMemoryProfile()
    base = 0x02200000
    mock.write_u32(prof.base_ptr_addr, base)
    mock.write_u16(base + prof.map_id_offset, 418)  # Sandgem Town
    mock.write_s16(base + prof.x_offset, 185)
    mock.write_s16(base + prof.y_offset, 845)
    mock.write_ram(base + prof.facing_offset, b"\x00")
    mock.write_u32(prof.overworld_overlay_addr, prof.overworld_overlay_sig)
    mock.write_ram(base + prof.party_count_offset, b"\x01")
    mock.write_ram(
        base + prof.party_data_offset,
        encrypt_gen4_pkm(pid=0x11223344, species_id=390, level=7, hp=24, max_hp=24, moves=[(10, 35)]),
    )

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite", worker_id="phase4-test")
        try:
            ram = PokemonPearlRAMReader(mock, library=lib, profile=prof)
            macros = ActionMacros(mock, ram, mem, frame_sleep=0.0)
            wd = ProgressWatchdog(mock, mem, Path(td) / "saves", savestate_interval_sec=0.0)

            # Ollama (Qwen) via unified client
            qwen_client = llm_client.create_llm_client(provider="ollama", model="qwen3:14b")
            captured_qwen_tools: list[str] = []

            def _fake_qwen_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
                if path == "/api/chat":
                    for t in payload.get("tools") or []:
                        captured_qwen_tools.append(t["function"]["name"])
                    return {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": "search_library", "arguments": {"query": "Chimchar"}}}
                            ],
                        },
                        "done_reason": "stop",
                    }
                return {"capabilities": ["tools"]}

            qwen_client._post = _fake_qwen_post  # type: ignore[method-assign]
            res_qwen = play_agent.run_single_turn(
                turn=1,
                ollama=qwen_client,
                mcp=mock,
                ram_reader=ram,
                macros=macros,
                library=lib,
                memory=mem,
                watchdog=wd,
                model="qwen3:14b",
                native_tools=True,
                use_screenshot=False,
            )
            assert "search_library=" in res_qwen["outcome"]
            assert "throw_pokeball" not in captured_qwen_tools  # hard-filtered in overworld too

            # Gemini via unified client
            gem_client = llm_client.create_llm_client(
                provider="gemini", model="gemini-2.5-flash", api_key="test-key"
            )
            gem_client.min_interval_sec = 0.0
            captured_gem_tools: list[str] = []

            def _fake_gem_post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
                for decl in (payload.get("tools") or [{}])[0].get("functionDeclarations") or []:
                    captured_gem_tools.append(decl["name"])
                return {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {"functionCall": {"name": "search_library", "args": {"query": "Starly"}}}
                                ]
                            },
                        }
                    ]
                }

            gem_client._post_json = _fake_gem_post  # type: ignore[method-assign]
            res_gem = play_agent.run_single_turn(
                turn=2,
                ollama=gem_client,
                mcp=mock,
                ram_reader=ram,
                macros=macros,
                library=lib,
                memory=mem,
                watchdog=wd,
                model="gemini-2.5-flash",
                native_tools=True,
                use_screenshot=False,
            )
            assert "search_library=" in res_gem["outcome"]
            assert captured_qwen_tools == captured_gem_tools
        finally:
            mem.close()

    print("[PASS] Phase 4 module decomposition & unified Ollama/Gemini client tests")


def test_phase5_strategic_state_and_training_readiness() -> None:
    from export_training_data import check_milestone1_readiness, export_trajectories
    from game_profiles import get_profile
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlGameState
    from state_builder import build_turn_prompt
    from watchdog import ProgressWatchdog, WatchdogTick

    # 1. Multi-game adapter boundary
    p_pearl = get_profile("pearl_usa_rev5")
    p_plat = get_profile("platinum_usa_rev0")
    p_hg = get_profile("heartgold_usa_rev0")
    p_blk = get_profile("black_usa_rev0")
    assert p_pearl.region_name == "Sinnoh" and p_pearl.map_data_file == "sinnoh_maps.json"
    assert p_plat.region_name == "Sinnoh"
    assert p_hg.region_name == "Johto/Kanto" and p_hg.map_data_file == "johto_maps.json"
    assert p_blk.region_name == "Unova" and p_blk.map_data_file == "unova_maps.json"
    assert "pokeballs" in p_pearl.battle_bag_pocket_coords and p_pearl.battle_bag_use_coords == (128, 168)

    # GameLibrary accepts map_file and falls back cleanly to sinnoh_maps.json when missing
    lib_custom = GameLibrary(map_file="unova_maps.json")
    assert lib_custom.get_map_name(418) == "Sandgem Town"

    # 2. Compact strategic prompt state + last 3 actions + persisted failed_actions + verified facts
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "mem.sqlite"
        mem = MemoryStore(db_path, worker_id="phase5")
        try:
            for t in range(1, 7):
                mem.record_action(t, "move_steps", {"direction": "Right"}, f'{{"stopped_reason":"completed","step":{t}}}')

            # Platitude rejected; concrete world fact accepted
            assert mem.add_verified_fact("reflection", "Route planning is unreliable without visual confirmation.") == 0
            assert mem.add_verified_fact("map", "Sandgem Town North Exit (185, 832) leads to Route 202.", map_id=418) > 0

            # Watchdog persists failed_actions on 2 consecutive nav failures
            mock = FakeMCPClient()
            wd = ProgressWatchdog(mock, mem, Path(td) / "saves", savestate_interval_sec=0.0)
            wd.record_nav_outcome("enter_building", "House 1", False, turn=4, reason="wrong_exit")
            wd.record_nav_outcome("enter_building", "House 1", False, turn=5, reason="wrong_exit")
            active_fa = mem.get_active_failed_actions(current_turn=6)
            assert len(active_fa) == 1 and active_fa[0]["target_key"] == "house 1"
            assert mem.get_active_failed_actions(current_turn=12) == []  # expired at turn 10

            # Re-record active failure for prompt test (with watchdog=None to test DB-persisted alert)
            mem.record_failed_action("enter_building", "house 1", "wrong_exit", expires_turn=15)
            st = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 418, "map_name": "Sandgem Town", "x": 185, "y": 845, "badges": []},
                party=[{"slot": 1, "species_id": 390, "species": "Chimchar", "level": 7, "hp": 24, "max_hp": 24, "status": "OK", "moves": [{"name": "Scratch", "pp": 35}]}],
                bag={
                    "pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 5}],
                    "medicine": [{"id": 17, "name": "Potion", "qty": 2}],
                    "key_items": [{"id": 442, "name": "Parcel", "qty": 1}],
                },
                story_flags_count=12,
            )
            tick = WatchdogTick(progress_score=500.0, score_delta=10.0, turns_since_progress=0)
            prompt = build_turn_prompt(turn=6, state=st, tick=tick, memory=mem, library=lib_custom, watchdog=None)
            assert "## Story Objective & Quest Flags" in prompt
            assert "Parcel: in_bag" in prompt and "Gym 1 (Coal): pending" in prompt
            assert "## Bag Essentials" in prompt and "Poké Balls: 5" in prompt and "Potion x2" in prompt
            assert "Open Road Exits" in prompt and "Building Doors / Warps" in prompt
            assert "T4:" in prompt and "T5:" in prompt and "T6:" in prompt
            assert "T1:" not in prompt and "T2:" not in prompt and "T3:" not in prompt
            assert "BLACKLISTED FAILED ACTIONS" in prompt and "house 1" in prompt

            # 3. Milestone 1 export gate blocks stalled runs and allows cleared runs
            mem.record_turn(
                turn=1,
                map_id=342,
                x=130,
                y=850,
                ui_state="overworld",
                progress_score=100.0,
                action_name="go_to_connected_map",
                action_args={"target_map_name": "Sandgem Town"},
                outcome='{"arrived":true}',
                prompt_text="TURN 1",
                tool_calls=[{"name": "go_to_connected_map", "arguments": {"target_map_name": "Sandgem Town"}}],
                score_delta=150.0,
            )
        finally:
            mem.close()

        out_jsonl = Path(td) / "train.jsonl"
        blocked = export_trajectories(
            db_paths=[db_path],
            output_path=out_jsonl,
            require_milestone1=True,
        )
        assert blocked.get("blocked_by_milestone1") is True and blocked["exported"] == 0
        assert not out_jsonl.exists()

        # Mark Milestone 1 complete in best_checkpoint.json -> export succeeds
        ckpt_meta = Path(td) / "best_checkpoint.json"
        ckpt_meta.write_text(
            json.dumps({"badges": 1, "milestones": ["story:parcel_delivered", "story:badge_1_coal"]}),
            encoding="utf-8",
        )
        assert check_milestone1_readiness([db_path])["ready"] is True
        allowed = export_trajectories(
            db_paths=[db_path],
            output_path=out_jsonl,
            require_milestone1=True,
        )
        assert not allowed.get("blocked_by_milestone1") and allowed["exported"] == 1
        assert out_jsonl.is_file()

    print("[PASS] Phase 5 strategic prompt state, blacklists, adapter boundary & Milestone 1 export gate tests")


def test_phase1_prompt_and_tool_schema_fixes() -> None:
    import re
    import play_agent
    from battle_engine import BattleAnalyzer
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlGameState
    from state_builder import AGENT_TOOLS, _summarize_action_entry, build_turn_prompt, get_active_tools
    from watchdog import ProgressWatchdog, WatchdogTick

    valid_tool_names = {t["name"] for t in AGENT_TOOLS}
    legacy_tools = ("enter_warp", "move_steps", "explore_direction", "talk_npc")

    def _assert_no_legacy_hints(prompt_text: str) -> None:
        for legacy in legacy_tools:
            assert legacy not in prompt_text, f"Legacy tool {legacy!r} leaked into prompt:\n{prompt_text}"
        for line in prompt_text.splitlines():
            if line.startswith("[HINT:") or line.startswith("[SYSTEM:"):
                for m in re.finditer(r"\b([a-z][a-z0-9_]+)\(", line):
                    tname = m.group(1)
                    assert tname in valid_tool_names, f"Hint references unknown tool {tname!r} in line: {line}"

    # 1. _summarize_action_entry preserves semantic tool arguments
    assert _summarize_action_entry({
        "turn": 1, "action": "go_to_connected_map", "args": {"target_map_name": "Route 202"}, "outcome": '{"arrived":true}'
    }).startswith("T1:go_to_connected_map(Route 202)->")
    assert _summarize_action_entry({
        "turn": 2, "action": "enter_building", "args": {"building_name": "Trainers' School"}, "outcome": '{"reason":"blocked"}'
    }).startswith("T2:enter_building(Trainers' School)->")
    assert _summarize_action_entry({
        "turn": 3, "action": "battle_move", "args": {"slot": 2}, "outcome": "ok"
    }).startswith("T3:battle_move(slot=2)->")
    assert _summarize_action_entry({
        "turn": 4, "action": "battle_use_item", "args": {"item_name": "Potion"}, "outcome": "ok"
    }).startswith("T4:battle_use_item(Potion)->")
    assert _summarize_action_entry({
        "turn": 5, "action": "throw_pokeball", "args": {"ball_name": "Great Ball"}, "outcome": "ok"
    }).startswith("T5:throw_pokeball(Great Ball)->")

    lib = GameLibrary()
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite", worker_id="phase1_check")
        try:
            mock = FakeMCPClient()
            wd = ProgressWatchdog(mock, mem, Path(td) / "saves", savestate_interval_sec=0.0)
            party = [{"slot": 1, "species_id": 390, "species": "Chimchar", "level": 7, "hp": 24, "max_hp": 24, "status": "OK", "moves": [{"name": "Scratch", "pp": 35}]}]

            # 2. All hint branches in build_turn_prompt + watchdog stuck_alert avoid legacy tools
            st_ov = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 412, "map_name": "Rival's House 1F", "x": 5, "y": 8, "badges": []},
                map_events={"warps": [{"x": 6, "y": 10, "dest_map_id": 411, "dest_map_name": "Twinleaf Town"}]},
                party=party,
            )
            # 2a. goal_coord_mismatch
            mem.update_goal(current_goal="Explore", sub_goal="Check (180,840)")
            _assert_no_legacy_hints(build_turn_prompt(turn=1, state=st_ov, tick=WatchdogTick(100.0, 0.0, 1), memory=mem, library=lib))

            # 2b. cutscene_lock_loop
            mem.update_goal(current_goal="Advance story", sub_goal="Leave house")
            mem.record_action(1, "enter_building", {"building_name": "Exit"}, '{"reason":"ui_changed:cutscene_or_locked"}')
            mem.record_action(2, "enter_building", {"building_name": "Exit"}, '{"reason":"ui_changed:cutscene_or_locked"}')
            _assert_no_legacy_hints(build_turn_prompt(turn=3, state=st_ov, tick=WatchdogTick(100.0, 0.0, 1), memory=mem, library=lib))

            # 2c. recent_failed_nav
            mem.record_action(4, "navigate_to", {"x": 3, "y": 8}, '{"reason":"no_path_found"}')
            mem.record_action(5, "navigate_to", {"x": 4, "y": 8}, '{"reason":"too_many_obstacles"}')
            _assert_no_legacy_hints(build_turn_prompt(turn=6, state=st_ov, tick=WatchdogTick(100.0, 0.0, 1), memory=mem, library=lib))

            # 2d. recent_blocked_move
            mem.record_action(7, "go_to_connected_map", {"target_map_name": "Route 202"}, '{"reason":"blocked"}')
            mem.record_action(8, "go_to_connected_map", {"target_map_name": "Route 202"}, '{"stopped_reason":"blocked"}')
            p_blocked = build_turn_prompt(turn=9, state=st_ov, tick=WatchdogTick(100.0, 0.0, 1), memory=mem, library=lib)
            assert "Route 202" in p_blocked
            _assert_no_legacy_hints(p_blocked)

            # 2e. recent_press_a
            for ti in range(10, 14):
                mem.record_action(ti, "press_sequence", {"buttons": ["A"]}, '{"pressed":["A"]}')
            _assert_no_legacy_hints(build_turn_prompt(turn=14, state=st_ov, tick=WatchdogTick(100.0, 0.0, 1), memory=mem, library=lib))

            # 2f. indoor room exit hint (412..417)
            mem.record_action(15, "enter_building", {"building_name": "exit"}, '{"warped":true}')
            _assert_no_legacy_hints(build_turn_prompt(turn=16, state=st_ov, tick=WatchdogTick(100.0, 0.0, 8), memory=mem, library=lib))

            # 2g. watchdog same_pos_streak >= 12 alert
            wd.same_pos_streak = 12
            tick_stuck = WatchdogTick(
                100.0, 0.0, 12,
                stuck_alert="[SYSTEM: You have been at Map 412 (5,8) for 12 turns without moving! STOP pressing A on any signpost/object in front of you and use go_to_connected_map or navigate_to to walk away.]",
            )
            _assert_no_legacy_hints(build_turn_prompt(turn=17, state=st_ov, tick=tick_stuck, memory=mem, library=lib))

            # 3. state=state passed to _is_poisoned_goal + no duplicate ## Story Milestone Hint
            mem.update_goal(current_goal="Head south to exit Twinleaf Town", sub_goal="Walk south")
            st_twinleaf = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 411, "map_name": "Twinleaf Town", "x": 111, "y": 870, "badges": []},
                party=party,
            )
            p_tl = build_turn_prompt(turn=18, state=st_twinleaf, tick=WatchdogTick(100.0, 0.0, 0), memory=mem, library=lib)
            assert "## Story Milestone Hint" not in p_tl
            assert "Advance Pokémon Pearl story" in mem.get_scratchpad()["current_goal"]

            # 4. Jubilife milestone progression conditional on parcel_status & poketch_status
            st_jubilife_parcel = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 343, "map_name": "Jubilife City", "x": 160, "y": 800, "badges": []},
                bag={"key_items": [{"id": 442, "name": "Parcel", "qty": 1}]},
                party=party,
            )
            p_j1 = build_turn_prompt(turn=19, state=st_jubilife_parcel, tick=WatchdogTick(200.0, 0.0, 0), memory=mem, library=lib)
            assert "Trainers' School" in p_j1 and "Parcel" in p_j1

            st_jubilife_clowns = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 343, "map_name": "Jubilife City", "x": 160, "y": 800, "badges": [], "story_milestones": {"parcel_delivered": True}},
                bag={"key_items": [{"id": 443, "name": "Town Map", "qty": 1}]},
                party=party,
            )
            p_j2 = build_turn_prompt(turn=20, state=st_jubilife_clowns, tick=WatchdogTick(200.0, 0.0, 0), memory=mem, library=lib)
            assert "Pokétch Clowns" in p_j2

            st_jubilife_done = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 343, "map_name": "Jubilife City", "x": 160, "y": 800, "badges": [], "story_milestones": {"parcel_delivered": True, "poketch_obtained": True}},
                bag={"key_items": [{"id": 443, "name": "Town Map", "qty": 1}]},
                party=party,
            )
            p_j3 = build_turn_prompt(turn=21, state=st_jubilife_done, tick=WatchdogTick(200.0, 0.0, 0), memory=mem, library=lib)
            assert "Head EAST (Right) from Jubilife City to Route 203" in p_j3

            # 5. ram_only flag controls closing screenshot sentence
            p_ram = build_turn_prompt(turn=22, state=st_jubilife_done, tick=WatchdogTick(200.0, 0.0, 0), memory=mem, library=lib, ram_only=True)
            p_vis = build_turn_prompt(turn=22, state=st_jubilife_done, tick=WatchdogTick(200.0, 0.0, 0), memory=mem, library=lib, ram_only=False)
            assert "screenshot" not in p_ram.lower()
            assert "screenshot" in p_vis.lower()

            # 6. get_active_tools filters accurately across overworld, battle, and dialogue
            ov_names = {t["name"] for t in get_active_tools(st_jubilife_done)}
            assert "go_to_connected_map" in ov_names and "enter_building" in ov_names
            for forbidden in ("type_name", "choose_starter", "battle_move", "battle_run", "throw_pokeball", "analyze_battle"):
                assert forbidden not in ov_names, f"Unexpected tool {forbidden} in overworld"

            st_wild_balls = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                party=party,
                bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 3}]},
                battle={"active": True, "is_wild": True, "opponent": {"species": "Starly", "level": 3, "hp": 14, "max_hp": 14, "status": "OK"}},
            )
            wild_names = {t["name"] for t in get_active_tools(st_wild_balls)}
            assert {"battle_move", "battle_run", "throw_pokeball", "analyze_battle"}.issubset(wild_names)
            for forbidden in ("go_to_connected_map", "enter_building", "navigate_to", "type_name", "choose_starter"):
                assert forbidden not in wild_names, f"Unexpected tool {forbidden} in wild battle"

            st_wild_noballs = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                party=party,
                bag={"pokeballs": []},
                battle={"active": True, "is_wild": True, "opponent": {"species": "Starly", "level": 3, "hp": 14, "max_hp": 14, "status": "OK"}},
            )
            assert "throw_pokeball" not in {t["name"] for t in get_active_tools(st_wild_noballs)}

            st_trainer = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                party=party,
                bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 3}]},
                battle={"active": True, "is_wild": False, "opponent": {"species": "Bidoof", "level": 5, "hp": 18, "max_hp": 18}},
            )
            tr_names = {t["name"] for t in get_active_tools(st_trainer)}
            assert "throw_pokeball" not in tr_names and "battle_run" not in tr_names and "battle_move" in tr_names

            st_dlg_post = PearlGameState(game_loaded=True, ui_state="dialogue", party=party, dialogue_text="Hello there!")
            dlg_names = {t["name"] for t in get_active_tools(st_dlg_post)}
            assert "press_sequence" in dlg_names
            for forbidden in ("go_to_connected_map", "battle_move", "throw_pokeball", "type_name", "choose_starter"):
                assert forbidden not in dlg_names, f"Unexpected tool {forbidden} in post-starter dialogue"

            st_intro = PearlGameState(game_loaded=True, ui_state="title_or_intro", party=[], dialogue_text="What is your name?")
            intro_names = {t["name"] for t in get_active_tools(st_intro)}
            assert "type_name" in intro_names and "choose_starter" in intro_names

            # 7. BattleAnalyzer instantiated once per turn in build_turn_prompt
            orig_init = BattleAnalyzer.__init__
            init_count = 0

            def _counting_init(self_ba: Any, lib_arg: Any = None) -> None:
                nonlocal init_count
                init_count += 1
                orig_init(self_ba, lib_arg)

            BattleAnalyzer.__init__ = _counting_init  # type: ignore[assignment]
            try:
                build_turn_prompt(turn=23, state=st_wild_balls, tick=WatchdogTick(200.0, 0.0, 0), memory=mem, library=lib, ram_only=True)
            finally:
                BattleAnalyzer.__init__ = orig_init  # type: ignore[assignment]
            assert init_count == 1, f"Expected BattleAnalyzer instantiated once per turn, got {init_count}"

            # 8. Logged Qwen3:30B-A3B turn stays bounded and passes filtered tools via decide_turn_actions
            seen_tools: list[list[str]] = []

            class _FakeQwenClient:
                def chat(self, *, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **kw: Any) -> dict[str, Any]:
                    seen_tools.append([t["function"]["name"] for t in (tools or [])])
                    return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "go_to_connected_map", "arguments": {"target_map_name": "Route 203"}}}]}}

            class _FakeRam:
                profile = None

                def read_state(self) -> PearlGameState:
                    return st_jubilife_done

            macros = ActionMacros(mock, _FakeRam(), mem, frame_sleep=0.0)
            play_agent.run_single_turn(
                turn=24,
                ollama=_FakeQwenClient(),
                mcp=mock,
                ram_reader=_FakeRam(),  # type: ignore[arg-type]
                macros=macros,
                library=lib,
                memory=mem,
                watchdog=wd,
                model="qwen3:30b-a3b",
                native_tools=True,
                use_screenshot=False,
            )
            assert seen_tools and "type_name" not in seen_tools[0] and "battle_move" not in seen_tools[0]
            row = mem.conn.execute("SELECT prompt_text FROM turns ORDER BY turn DESC LIMIT 1").fetchone()
            assert row is not None and row["prompt_text"]
            logged_prompt = str(row["prompt_text"])
            assert "screenshot" not in logged_prompt.lower()
            _assert_no_legacy_hints(logged_prompt)
            assert len(logged_prompt) < 6000, f"Prompt unexpectedly large: {len(logged_prompt)} chars"
        finally:
            mem.close()
    print("[PASS] Phase 1 prompt & tool-schema fixes tests")


def test_phase2_dedup_and_boundaries() -> None:
    import battle_controller
    import fast_explorer
    import navigator

    mcp_root = Path(__file__).resolve().parents[1]
    core_dir = mcp_root / "core"
    assert not (core_dir / "ollama_agent.py").exists(), "core/ollama_agent.py must be deleted"

    for py_file in sorted(core_dir.glob("*.py")):
        txt = py_file.read_text(encoding="utf-8")
        assert "fast_explorer" not in txt, f"core/{py_file.name} still references fast_explorer"
        assert "from agents" not in txt and "import agents" not in txt, f"core/{py_file.name} imports agents"
        assert "ollama_agent" not in txt, f"core/{py_file.name} still references ollama_agent"

    assert navigator._find_nearest_frontier.__module__ == "navigator"
    assert fast_explorer._find_nearest_frontier is navigator._find_nearest_frontier
    assert fast_explorer.execute_heuristic_battle_turn is battle_controller.execute_heuristic_battle_turn
    assert fast_explorer.probe_stale_battle is battle_controller.probe_stale_battle
    assert fast_explorer.advance_battle_dialogue_step is battle_controller.advance_battle_dialogue_step
    assert fast_explorer.detect_map_pingpong is navigator.detect_map_pingpong
    assert fast_explorer.select_warp_target is navigator.select_warp_target
    print("[PASS] Phase 2 deduplication, boundary & ollama_agent removal tests")


def test_phase3_jubilife_oreburgh_quest_flags() -> None:
    from pokemon_pearl_ram import PearlGameState
    from state_builder import _milestone_hint, format_quest_flags

    lib = GameLibrary()
    prof = PearlMemoryProfile()
    mcp = FakeMCPClient()
    base = 0x02200000
    mcp.write_u32(prof.base_ptr_addr, base)
    mcp.write_u16(base + prof.map_id_offset, 343)  # Jubilife City
    mcp.write_s16(base + prof.x_offset, 160)
    mcp.write_s16(base + prof.y_offset, 800)
    mcp.write_u32(prof.overworld_overlay_addr or 0x021D74E0, prof.overworld_overlay_sig or 0x1C04B510)

    # Set parcel_delivered (0x80), poketch_clown_1 (0x84), poketch_clown_2 (0x85)
    raw_base_off = prof.event_flags_raw_offset
    for fid in (0x0080, 0x0084, 0x0085):
        addr = base + raw_base_off + (fid // 8)
        cur = mcp.ram[addr - 0x02000000]
        mcp.write_u8(addr, cur | (1 << (fid % 8)))

    reader = PokemonPearlRAMReader(mcp, library=lib, profile=prof)
    st = reader.read_state()
    assert st.story_milestones["parcel_delivered"] is True
    assert st.story_milestones["poketch_clowns_found"] == 2
    assert st.story_milestones["poketch_obtained"] is False
    assert st.story_milestones["roark_in_mine"] is True

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "qflags.sqlite", worker_id="p3_qflags")
        try:
            q_str = format_quest_flags(st, mem)
            assert "Parcel: delivered" in q_str
            assert "Pokétch: no (2/3 clowns)" in q_str
            assert "Roark: in_mine" in q_str

            # Now set poketch_clown_3 (0x86), poketch_obtained (0x83), roark_left_mine (0x93)
            for fid in (0x0083, 0x0086, 0x0093):
                addr = base + raw_base_off + (fid // 8)
                cur = mcp.ram[addr - 0x02000000]
                mcp.write_u8(addr, cur | (1 << (fid % 8)))
            st2 = reader.read_state()
            assert st2.story_milestones["poketch_clowns_found"] == 3
            assert st2.story_milestones["poketch_obtained"] is True
            assert st2.story_milestones["roark_left_mine"] is True
            q_str2 = format_quest_flags(st2, mem)
            assert "Pokétch: yes" in q_str2 and "Roark: in_gym" in q_str2
        finally:
            mem.close()

    st_ore_mine = PearlGameState(
        game_loaded=True,
        ui_state="overworld",
        overworld={"map_id": 100, "map_name": "Oreburgh City", "x": 10, "y": 10, "badges": []},
        story_milestones={"roark_left_mine": False, "roark_in_mine": True},
    )
    assert "Oreburgh Mine" in (_milestone_hint(st_ore_mine) or "")
    st_ore_gym = PearlGameState(
        game_loaded=True,
        ui_state="overworld",
        overworld={"map_id": 100, "map_name": "Oreburgh City", "x": 10, "y": 10, "badges": []},
        story_milestones={"roark_left_mine": True, "roark_in_mine": False},
    )
    assert "Oreburgh Gym" in (_milestone_hint(st_ore_gym) or "")
    print("[PASS] Phase 3 Jubilife & Oreburgh RAM quest flag tests")


def test_phase4_map_graph_and_profile_boundaries() -> None:
    import re
    import game_profiles
    from battle_controller import battle_move
    from game_profiles import get_profile
    from pokemon_pearl_ram import PearlGameState
    from test_fixtures import _MCP_ROOT

    data_dir = _MCP_ROOT / "data"
    if str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    import build_map_graph

    # 1. sinnoh_maps.json passes schema validation & reproducible normalization
    sinnoh_path = data_dir / "sinnoh_maps.json"
    raw = json.loads(sinnoh_path.read_text(encoding="utf-8"))
    errors = build_map_graph.validate_map_graph(raw)
    assert errors == [], f"sinnoh_maps.json schema errors: {errors[:5]}"

    normalized = build_map_graph.normalize_map_graph(raw)
    assert build_map_graph.validate_map_graph(normalized) == []
    patched = build_map_graph.merge_patch(
        raw,
        {
            "maps": {"999": "Test Zone"},
            "graph": {"999": {"name": "Test Zone", "open_borders": [], "warps": []}},
        },
    )
    assert build_map_graph.validate_map_graph(patched) == []
    assert "999" in patched["maps"] and "999" in patched["graph"]

    # 2. Zero Pearl map IDs or Pearl RAM offsets hardcoded in shared core modules
    core_dir = _MCP_ROOT / "core"
    pearl_map_re = re.compile(r"\b(?:342|411|412|413|414|415|416|417)\b")
    pearl_off_re = re.compile(r"0x(?:02106FC0|11F0|11F8|229F0|24A5C|29C68)\b", re.IGNORECASE)
    for mod_name in ("state_builder.py", "navigator.py", "battle_controller.py"):
        txt = (core_dir / mod_name).read_text(encoding="utf-8")
        assert not pearl_map_re.search(txt), f"Pearl map ID found in core/{mod_name}"
        assert not pearl_off_re.search(txt), f"Pearl RAM offset found in core/{mod_name}"

    # 3. SINNOH_MILESTONES lives in game_profiles and non-Sinnoh profiles stay isolated
    assert hasattr(game_profiles, "SINNOH_MILESTONES")
    for non_sinnoh in ("heartgold_usa_rev0", "black_usa_rev0"):
        prof = get_profile(non_sinnoh)
        assert prof.home_town_map_id is None
        assert prof.starter_indoor_map_ids == ()
        assert prof.map_stuck_hints == {}
        assert prof.map_frontier_avoid_y_min == {}
        assert prof.story_milestones == ()

    # 4. battle_controller.battle_move reads touchscreen coordinates from profile adapter
    tapped: list[tuple[int, int]] = []

    class _StubMacros:
        def tap_screen(self, x: int, y: int, hold_frames: int = 6) -> dict[str, Any]:
            tapped.append((x, y))
            return {"tapped": {"x": x, "y": y}}

        def press_sequence(self, buttons: list[str], hold_frames: int = 4, delay_frames: int = 6) -> dict[str, Any]:
            return {"pressed": buttons}

        def _sleep_frames(self, frames: int) -> None:
            pass

    custom_prof = get_profile("pearl_usa_rev5")
    custom_prof = game_profiles.GameProfile(
        **{
            **{f.name: getattr(custom_prof, f.name) for f in custom_prof.__dataclass_fields__.values()},
            "move_slot_coords": ((11, 22), (33, 44), (55, 66), (77, 88)),
        }
    )
    st_fight = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        battle={
            "active": True,
            "menu_state": "main",
            "moves": [{"slot": 2, "name": "Ember", "pp": 25}],
            "opponent": {"species": "Starly", "level": 3, "hp": 12, "max_hp": 12, "status": "OK"},
        },
    )
    st_after = PearlGameState(game_loaded=True, ui_state="overworld", battle={"active": False})

    class _SeqRam:
        def __init__(self) -> None:
            self.profile = custom_prof
            self.calls = 0

        def read_state(self) -> PearlGameState:
            self.calls += 1
            return st_fight if self.calls == 1 else st_after

    bm_res = battle_move(_StubMacros(), _SeqRam(), slot=2, state=st_fight, max_attempts=1)
    assert bm_res["used"] is True and (33, 44) in tapped, f"Expected custom move_slot_coords (33, 44), got {tapped}"
    print("[PASS] Phase 4 map-graph schema & Gen 4/Gen 5 adapter boundary tests")


def main() -> int:
    test_memory_store_and_library()
    test_watchdog_and_agent_loop()
    test_training_exporter()
    test_llm_clients_and_colab_kit()
    test_cutscene_lock_escape()
    test_colab_log_regression_fixes()
    test_phase4_decomposition_and_unified_client()
    test_phase5_strategic_state_and_training_readiness()
    test_phase1_prompt_and_tool_schema_fixes()
    test_phase2_dedup_and_boundaries()
    test_phase3_jubilife_oreburgh_quest_flags()
    test_phase4_map_graph_and_profile_boundaries()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
