#!/usr/bin/env python3
"""
Automated test suite for the Play & Investigate Mode autonomous Pokémon Pearl agent:
1. Gen 4 static data integrity (493 Pokédex, 467 Moves, 17x17 Type Chart, Sinnoh maps)
2. Pokémon Pearl RAM-to-JSON reader & Gen 4 236-byte Pokémon decryption
3. SQLite persistent MemoryStore & Markdown export
4. Searchable GameLibrary (Pokédex, Type Chart, Moves, Memory)
5. ActionMacros (move_steps, A* navigate_to, press_sequence, tap_screen)
6. ProgressWatchdog (score, 60s savestate ring buffer, 40-turn stuck alert, 50-turn/blackout reflection)
7. PlayAgent tool schemas & end-to-end mock turn + reflection cycle
"""

from __future__ import annotations

import base64
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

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


class FakeMCPClient:
    """In-memory mock MCP client supporting read_memory, inject_input, save_state, pause, resume, take_screenshot."""

    def __init__(self) -> None:
        self.ram: bytearray = bytearray(0x400000)  # 4 MB DS Main RAM (0x02000000..0x023FFFFF)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.on_inject: Any = None
        self._png_1x1 = base64.b64encode(
            base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
            )
        ).decode("ascii")

    def write_ram(self, addr: int, data: bytes) -> None:
        off = addr - 0x02000000
        assert 0 <= off and off + len(data) <= len(self.ram), f"Out of range write: {hex(addr)}"
        self.ram[off : off + len(data)] = data

    def write_u32(self, addr: int, val: int) -> None:
        self.write_ram(addr, struct.pack("<I", val))

    def write_u16(self, addr: int, val: int) -> None:
        self.write_ram(addr, struct.pack("<H", val))

    def write_s16(self, addr: int, val: int) -> None:
        self.write_ram(addr, struct.pack("<h", val))

    def write_u8(self, addr: int, val: int) -> None:
        self.write_ram(addr, bytes([val & 0xFF]))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        self.calls.append((name, args))

        if name == "read_memory":
            addr = int(str(args["address"]), 0)
            length = int(args["length"])
            off = addr - 0x02000000
            if off < 0 or off + length > len(self.ram):
                return {"isError": True, "content": [{"type": "text", "text": "Out of range"}]}
            raw = bytes(self.ram[off : off + length])
            return {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps({"hex": raw.hex().upper()})}],
            }

        if name == "inject_input":
            if self.on_inject is not None:
                self.on_inject(args)
            return {"isError": False, "content": [{"type": "text", "text": json.dumps({"ok": True})}]}

        if name == "save_state":
            p = Path(args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"MOCK_ML1")
            return {"isError": False, "content": [{"type": "text", "text": json.dumps({"ok": True, "path": str(p)})}]}

        if name == "take_screenshot":
            return {
                "isError": False,
                "content": [
                    {"type": "image", "data": self._png_1x1, "mimeType": "image/png"},
                    {"type": "text", "text": json.dumps({"width": 256, "height": 384})},
                ],
            }

        return {"isError": False, "content": [{"type": "text", "text": json.dumps({"ok": True})}]}


class FakeOllamaClient:
    """Mock Ollama client returning scripted tool calls or reflection JSON."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.requests: list[list[dict[str, Any]]] = []

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
        think: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.requests.append(messages)
        if not self.responses:
            return {"message": {"content": '<tool_call>{"name": "wait_seconds", "arguments": {"seconds": 0.5}}</tool_call>'}}
        return {"message": self.responses.pop(0)}


def _check_no_forbidden_schema_keys(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in ("oneOf", "anyOf", "allOf"), f"Forbidden schema key {k!r} at {path}"
            _check_no_forbidden_schema_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_forbidden_schema_keys(item, f"{path}[{idx}]")


def test_gen4_data_integrity() -> None:
    lib = GameLibrary()
    assert len(lib.types) == 17
    assert "Fairy" not in lib.types
    assert len(lib.pokedex_by_id) == 493
    assert set(lib.pokedex_by_id.keys()) == set(range(1, 494))
    assert len(lib.moves_by_id) == 467
    assert lib.get_pokemon("Clefairy")["types"] == ["Normal"]
    assert lib.get_pokemon("Rotom")["types"] == ["Electric", "Ghost"]
    assert lib.type_effectiveness("Ghost", ["Steel"])["multiplier"] == 0.5
    assert lib.type_effectiveness("Dark", ["Steel"])["multiplier"] == 0.5
    assert lib.type_effectiveness("Water", ["Rock", "Ground"])["multiplier"] == 4.0
    assert lib.type_effectiveness("Electric", ["Ground"])["multiplier"] == 0.0
    print("[PASS] Gen 4 static data integrity (493 Pokémon, 467 moves, 17x17 Gen 4 chart)")


def test_ram_reader_and_pkm_decryption() -> None:
    lib = GameLibrary()
    # 1. Encrypt -> Decrypt round-trip
    raw_pkm = encrypt_gen4_pkm(
        pid=0x12345678,
        species_id=393,  # Piplup
        level=7,
        hp=22,
        max_hp=25,
        xp=310,
        moves=[(1, 35), (45, 40), (145, 30)],  # Pound, Growl, Bubble
        status=0x40,  # PAR
    )
    assert len(raw_pkm) == 236
    parsed = decrypt_gen4_pkm(
        raw_pkm,
        resolve_species=lambda sid: lib.get_pokemon(sid)["name"],
        resolve_move=lambda mid: lib.get_move(mid),
    )
    assert parsed is not None
    assert parsed["species"] == "Piplup"
    assert parsed["level"] == 7
    assert parsed["hp"] == 22 and parsed["max_hp"] == 25
    assert parsed["status"] == "PAR"
    assert [m["name"] for m in parsed["moves"]] == ["Pound", "Growl", "Bubble"]

    # Bad checksum rejected
    corrupt = bytearray(raw_pkm)
    corrupt[0x06] ^= 0x01
    assert decrypt_gen4_pkm(bytes(corrupt)) is None

    # 2. Mock MCP RAM reader: uninitialized -> title_or_intro
    mcp = FakeMCPClient()
    profile = PearlMemoryProfile()
    reader = PokemonPearlRAMReader(mcp, library=lib, profile=profile)
    st0 = reader.read_state()
    assert st0.game_loaded is False
    assert st0.ui_state == "title_or_intro"

    # 2b. Valid base pointer on title screen (map_id == 0) -> title_or_intro
    base = 0x02200000
    mcp.write_u32(profile.base_ptr_addr, base)
    mcp.write_u16(base + profile.map_id_offset, 0)
    st0b = reader.read_state()
    assert st0b.game_loaded is False
    assert st0b.ui_state == "title_or_intro"

    # 3. Populate RAM with valid overworld + party + battle
    mcp.write_u16(base + profile.map_id_offset, 411)  # Twinleaf Town
    mcp.write_s16(base + profile.x_offset, 12)
    mcp.write_s16(base + profile.y_offset, 18)
    mcp.write_s16(base + profile.z_offset, 0)
    mcp.write_u8(base + profile.facing_offset, 1)  # Down
    mcp.write_u32(base + profile.money_offset, 3000)
    mcp.write_u8(base + profile.badges_offset, 0b00000011)  # Coal, Forest
    mcp.write_u8(base + profile.event_flags_offset, 0b00001111)  # 4 flags
    mcp.write_u8(base + profile.party_count_offset, 1)
    mcp.write_ram(base + profile.party_data_offset, raw_pkm)

    # Map events (1 bg interactable, 1 npc, 1 warp)
    bg_ptr = base + 0x24000
    obj_ptr = base + 0x24100
    warp_ptr = base + 0x24200
    mcp.write_ram(
        base + profile.map_events_offset,
        struct.pack("<8I", 1, 1, 1, 0, bg_ptr, obj_ptr, warp_ptr, 0),
    )
    mcp.write_ram(bg_ptr, struct.pack("<HHIIIH2x", 6, 0, 10, 18, 0, 0))
    obj_buf = bytearray(32)
    struct.pack_into("<H", obj_buf, 0, 1)
    struct.pack_into("<H", obj_buf, 0x0A, 100)
    struct.pack_into("<HH", obj_buf, 0x18, 13, 18)
    mcp.write_ram(obj_ptr, bytes(obj_buf))
    mcp.write_ram(warp_ptr, struct.pack("<HHHHI", 14, 18, 414, 1, 0))

    st1 = reader.read_state()
    assert st1.game_loaded is True
    assert st1.ui_state == "overworld"
    assert st1.overworld["map_name"] == "Twinleaf Town"
    assert st1.overworld["badges"] == ["Coal", "Forest"]
    assert st1.party[0]["species"] == "Piplup"
    assert st1.story_flags_count == 4
    assert len(st1.map_events["warps"]) == 1 and st1.map_events["warps"][0]["dest_map_name"] == "Player's House 1F"
    assert len(st1.map_events["npcs"]) == 1 and st1.map_events["npcs"][0]["x"] == 13
    assert len(st1.map_events["interactables"]) == 1 and st1.map_events["interactables"][0]["x"] == 10
    ascii_map = render_local_ascii_map(st1, visited_tiles={(12, 17)}, blocked_tiles={(11, 18)})
    assert "@" in ascii_map and "W" in ascii_map and "N" in ascii_map and "I" in ascii_map and "#" in ascii_map and "." in ascii_map
    assert "Twinleaf Town" in st1.to_summary()
    assert st1.can_move is True

    # Cutscene / input lock via task_lock_offset
    mcp.write_u32(base + profile.task_lock_offset, base + 0x2967C)
    st_lock = reader.read_state()
    assert st_lock.ui_state == "cutscene_or_locked"
    assert st_lock.can_move is False
    assert "CONTROL LOCKED" in st_lock.to_summary()
    mcp.write_u32(base + profile.task_lock_offset, 0)

    # Battle state
    opp_pkm = encrypt_gen4_pkm(pid=0xAABBCCDD, species_id=399, level=3, hp=15, max_hp=15, moves=[(33, 35)])
    opp_ptr = base + 0x29500
    mcp.write_u8(base + profile.in_battle_offset, 1)
    mcp.write_u32(base + profile.enemy_pkm_ptr_offset, opp_ptr)
    mcp.write_ram(opp_ptr + profile.enemy_pkm_struct_offset, opp_pkm)
    st2 = reader.read_state()
    assert st2.ui_state == "battle"
    assert st2.battle["active"] is True
    assert st2.battle["opponent"]["species"] == "Bidoof"
    assert "FIGHT" in st2.battle["options"] and "RUN" in st2.battle["options"]
    assert len(st2.battle["moves"]) == 3 and st2.battle["moves"][2]["name"] == "Bubble"
    assert "Battle Menu" in st2.to_summary() and "Battle Moves" in st2.to_summary()
    print("[PASS] Pokémon Pearl RAM-to-JSON & Gen 4 decryption tests")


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


def test_action_macros() -> None:
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite")
        mcp = FakeMCPClient()
        profile = PearlMemoryProfile()
        base = 0x02200000
        mcp.write_u32(profile.base_ptr_addr, base)
        mcp.write_u16(base + profile.map_id_offset, 301)  # Route 201
        mcp.write_s16(base + profile.x_offset, 0)
        mcp.write_s16(base + profile.y_offset, 0)

        # Wall at (1, 0)
        walls = {(1, 0)}

        def sim_step(args: dict[str, Any]) -> None:
            btns = args.get("buttons", [])
            cx = struct.unpack("<h", mcp.ram[base - 0x02000000 + profile.x_offset : base - 0x02000000 + profile.x_offset + 2])[0]
            cy = struct.unpack("<h", mcp.ram[base - 0x02000000 + profile.y_offset : base - 0x02000000 + profile.y_offset + 2])[0]
            dx, dy = 0, 0
            if "Right" in btns:
                dx = 1
            elif "Left" in btns:
                dx = -1
            elif "Down" in btns:
                dy = 1
            elif "Up" in btns:
                dy = -1
            if (cx + dx, cy + dy) not in walls:
                mcp.write_s16(base + profile.x_offset, cx + dx)
                mcp.write_s16(base + profile.y_offset, cy + dy)

        mcp.on_inject = sim_step
        reader = PokemonPearlRAMReader(mcp, library=GameLibrary(), profile=profile)
        macros = ActionMacros(mcp, reader, mem, frame_sleep=0.0)

        # move_steps hits wall at (1, 0) and learns blocked tile
        res_wall = macros.move_steps("Right", count=3)
        assert res_wall["stopped_reason"] == "blocked"
        assert (1, 0) in mem.get_blocked_tiles(301)

        # A* navigate_to (2, 0) routes around (1, 0)
        res_nav = macros.navigate_to(2, 0, max_steps=10)
        assert res_nav["arrived"] is True
        assert res_nav["position"] == {"map_id": 301, "x": 2, "y": 0}

        # Pure A* check
        path = astar_path((0, 0), (2, 0), {(1, 0)})
        assert path is not None and len(path) == 4

        ps = macros.press_sequence(["A", "B"])
        assert ps["pressed"] == ["A", "B"]
        for forbidden in ("Start", "Select", "L", "R"):
            try:
                macros.press_sequence([forbidden])
                raise AssertionError(f"Expected {forbidden} to be rejected")
            except ValueError:
                pass
        ts = macros.tap_screen(300, -10, hold_frames=1)
        assert ts["tapped"] == {"x": 255, "y": 0} and ts["hold_frames"] == 4
        from ollama_agent import parse_prompt_tool_calls
        assert parse_prompt_tool_calls('```tool_call\n{"name":"tap_screen","arguments":{"x":128,"y":96}}\n```') == [
            {"name": "tap_screen", "arguments": {"x": 128, "y": 96}}
        ]

        # enter_warp: stepping onto (2, 1) from (2, 0) triggers map change 301 -> 331
        def sim_warp(args: dict[str, Any]) -> None:
            sim_step(args)
            cx = struct.unpack("<h", mcp.ram[base - 0x02000000 + profile.x_offset : base - 0x02000000 + profile.x_offset + 2])[0]
            cy = struct.unpack("<h", mcp.ram[base - 0x02000000 + profile.y_offset : base - 0x02000000 + profile.y_offset + 2])[0]
            if (cx, cy) == (2, 1):
                mcp.write_u16(base + profile.map_id_offset, 331)

        mcp.on_inject = sim_warp
        ew = macros.enter_warp(2, 0)
        assert ew["warped"] is True and ew["to_map"] == 331
        mem.close()
    print("[PASS] ActionMacros (move_steps, A* navigate_to, press_sequence, tap_screen) tests")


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


def main() -> int:
    test_gen4_data_integrity()
    test_ram_reader_and_pkm_decryption()
    test_memory_store_and_library()
    test_action_macros()
    test_watchdog_and_agent_loop()
    test_multi_worker_fast_explorer_and_visualizer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
