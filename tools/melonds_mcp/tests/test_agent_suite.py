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

_MCP_ROOT = Path(__file__).resolve().parents[1]
for _p in (_MCP_ROOT, _MCP_ROOT / "core", _MCP_ROOT / "agents", _MCP_ROOT / "training", _MCP_ROOT / "ui"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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


def test_anti_stagnation_fixes() -> None:
    from ollama_agent import parse_prompt_tool_calls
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
            from fast_explorer import _find_nearest_frontier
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


def test_game_profiles() -> None:
    from game_profiles import (
        GAME_PROFILES,
        detect_profile_from_header,
        detect_profile_from_ram,
        get_profile,
        list_profiles,
    )
    from pokemon_pearl_ram import _lcg_next, _xor_crypt_words, decrypt_gen5_pkm

    assert "pearl_usa_rev5" in GAME_PROFILES and "pearl_usa_rev0" in GAME_PROFILES
    assert get_profile("pearl_usa_rev5").verified is True
    assert get_profile("pearl_usa_rev0").verified is False
    assert get_profile("pearl_usa_rev5").base_ptr_addr != get_profile("pearl_usa_rev0").base_ptr_addr

    gen4 = list_profiles(generation=4)
    gen5 = list_profiles(generation=5)
    assert len(gen4) >= 8 and len(gen5) >= 4
    assert all(p.party_struct_size == 236 for p in gen4)
    assert all(p.party_struct_size == 220 for p in gen5)

    p_exact, exact = detect_profile_from_header("APAE", 5)
    assert exact is True and p_exact is not None and p_exact.profile_id == "pearl_usa_rev5"
    p_fb, exact_fb = detect_profile_from_header("APAE", 99)
    assert exact_fb is False and p_fb is not None and p_fb.game_code == "APAE"

    mock = FakeMCPClient()
    mock.write_ram(0x023FFE0C, b"CPUE")
    mock.write_u8(0x023FFE1E, 1)
    prof_ram, meta = detect_profile_from_ram(mock)
    assert prof_ram is not None and prof_ram.profile_id == "platinum_usa_rev1"
    assert meta["exact_revision_match"] is True

    # Build a synthetic 220-byte Gen 5 party struct (pid=0 so shift=0, no block shuffle)
    pid = 0x00000001
    block_a = bytearray(32)
    struct.pack_into("<HH", block_a, 0x00, 495, 0)  # Snivy (#495)
    struct.pack_into("<I", block_a, 0x08, 120)
    block_b = bytearray(32)
    struct.pack_into("<H", block_b, 0x00, 33)  # Tackle
    block_b[0x08] = 35
    dec_core = bytes(block_a) + bytes(block_b) + bytes(64)
    checksum = sum(struct.unpack_from("<64H", dec_core, 0)) & 0xFFFF
    enc_core = _xor_crypt_words(dec_core, checksum)
    dec_battle = bytearray(84)
    dec_battle[0x04] = 5  # level
    struct.pack_into("<HH", dec_battle, 0x06, 20, 20)
    struct.pack_into("<5H", dec_battle, 0x0A, 11, 12, 14, 11, 12)
    enc_battle = _xor_crypt_words(bytes(dec_battle), pid)
    header = bytearray(8)
    struct.pack_into("<I", header, 0x00, pid)
    struct.pack_into("<H", header, 0x06, checksum)
    # Note: shift=((1>>13)&0x1F)%24 == 0, so order=(0,1,2,3)
    raw_g5 = bytes(header) + enc_core + enc_battle
    assert len(raw_g5) == 220
    mon5 = decrypt_gen5_pkm(raw_g5)
    assert mon5 is not None and mon5["species_id"] == 495 and mon5["level"] == 5 and mon5["hp"] == 20
    print("[PASS] Revision-aware GameProfile library & Gen 5 220-byte decryption tests")


def test_battle_engine() -> None:
    from battle_engine import BattleAnalyzer
    from library import GameLibrary
    from pokemon_pearl_ram import PearlGameState

    lib = GameLibrary()
    analyzer = BattleAnalyzer(lib)

    charizard = {
        "slot": 1, "species_id": 6, "species": "Charizard", "level": 36,
        "hp": 110, "max_hp": 110, "status": "OK", "types": ["Fire", "Flying"],
        "stats": {"atk": 70, "def": 65, "spe": 95, "spa": 100, "spd": 75},
        "moves": [
            {"slot": 1, "id": 53, "name": "Flamethrower", "type": "Fire", "category": "Special", "power": 95, "pp": 15},
            {"slot": 2, "id": 163, "name": "Slash", "type": "Normal", "category": "Physical", "power": 70, "pp": 20},
        ],
    }
    parasect = {
        "slot": 1, "species_id": 47, "species": "Parasect", "level": 30,
        "hp": 80, "max_hp": 80, "status": "OK", "types": ["Bug", "Grass"],
        "stats": {"atk": 75, "def": 65, "spe": 30, "spa": 50, "spd": 65},
    }
    est_4x = analyzer.estimate_damage(charizard, parasect, charizard["moves"][0])
    assert est_4x["multiplier"] == 4.0 and est_4x["stab"] is True and est_4x["guaranteed_ohko"] is True

    # Burn halves physical damage
    est_norm = analyzer.estimate_damage(charizard, parasect, charizard["moves"][1])
    charizard_brn = dict(charizard, status="BRN")
    est_brn = analyzer.estimate_damage(charizard_brn, parasect, charizard["moves"][1])
    assert est_brn["max_dmg"] < est_norm["max_dmg"]

    # 0x immunity
    gengar = {
        "species_id": 94, "species": "Gengar", "level": 35,
        "hp": 90, "max_hp": 90, "status": "OK", "types": ["Ghost", "Poison"],
        "stats": {"atk": 60, "def": 55, "spe": 100, "spa": 110, "spd": 65},
    }
    est_0x = analyzer.estimate_damage(charizard, gengar, charizard["moves"][1])
    assert est_0x["multiplier"] == 0.0 and est_0x["max_dmg"] == 0

    # Switch recommendation when lead is walled/0x and bench has strong SE move
    weak_lead = {
        "slot": 1, "species_id": 19, "species": "Rattata", "level": 10,
        "hp": 25, "max_hp": 25, "status": "OK", "types": ["Normal"],
        "stats": {"atk": 20, "def": 15, "spe": 25, "spa": 12, "spd": 15},
        "moves": [{"slot": 1, "id": 33, "name": "Tackle", "type": "Normal", "category": "Physical", "power": 35, "pp": 35}],
    }
    bench_mon = {
        "slot": 2, "species_id": 390, "species": "Chimchar", "level": 14,
        "hp": 40, "max_hp": 40, "status": "OK", "types": ["Fire"],
        "stats": {"atk": 26, "def": 20, "spe": 28, "spa": 26, "spd": 20},
        "moves": [{"slot": 1, "id": 52, "name": "Ember", "type": "Fire", "category": "Special", "power": 40, "pp": 25}],
    }
    opp_mon = {
        "species_id": 92, "species": "Gastly", "level": 12,
        "hp": 30, "max_hp": 30, "status": "OK", "types": ["Ghost", "Poison"],
        "stats": {"atk": 15, "def": 15, "spe": 24, "spa": 30, "spd": 15},
    }
    st = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        party=[weak_lead, bench_mon],
        battle={"active": True, "opponent": opp_mon, "moves": weak_lead["moves"]},
    )
    analysis = analyzer.analyze_battle(st)
    assert analysis["recommendation"]["action"] == "switch"
    assert analysis["recommendation"]["best_switch_slot"] == 2
    block = analyzer.format_prompt_block(analysis)
    assert "Battle Analysis" in block and "SWITCH" in block
    print("[PASS] BattleEngine damage, STAB/Burn/4x/0x, speed & switch recommendation tests")


def test_ram_only_and_switch_macro() -> None:
    import play_agent
    from action_macros import ActionMacros
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlGameState, PokemonPearlRAMReader
    from watchdog import WatchdogTick

    assert "no screenshots" in play_agent.RAM_ONLY_SYSTEM_PROMPT.lower()
    assert "take_screenshot" not in play_agent.RAM_ONLY_SYSTEM_PROMPT.lower()

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite")
        try:
            lib = GameLibrary(memory_store=mem)
            mock = FakeMCPClient()
            ram = PokemonPearlRAMReader(mock, library=lib)
            macros = ActionMacros(mock, ram, mem, frame_sleep=0.0)

            sw_res = macros.switch_pokemon(2)
            assert sw_res["switched"] is True and sw_res["slot"] == 2
            assert any(
                call[0] == "inject_input" and call[1].get("touch_x") == 192 and call[1].get("touch_y") == 48
                for call in mock.calls
            )

            st = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                party=[{
                    "slot": 1, "species_id": 390, "species": "Chimchar", "level": 10,
                    "hp": 28, "max_hp": 28, "status": "OK", "types": ["Fire"],
                    "stats": {"atk": 20, "def": 16, "spe": 22, "spa": 20, "spd": 16},
                    "moves": [{"slot": 1, "id": 52, "name": "Ember", "type": "Fire", "category": "Special", "power": 40, "pp": 25}],
                }],
                battle={
                    "active": True,
                    "opponent": {
                        "species_id": 396, "species": "Starly", "level": 4,
                        "hp": 18, "max_hp": 18, "status": "OK", "types": ["Normal", "Flying"],
                        "stats": {"atk": 12, "def": 10, "spe": 14, "spa": 10, "spd": 10},
                    },
                    "moves": [{"slot": 1, "id": 52, "name": "Ember", "type": "Fire", "category": "Special", "power": 40, "pp": 25, "touch_x": 68, "touch_y": 66}],
                },
            )
            prompt = play_agent.build_turn_prompt(
                turn=1,
                state=st,
                tick=WatchdogTick(progress_score=10.0, score_delta=0.0, turns_since_progress=0),
                memory=mem,
                library=lib,
            )
            assert "Battle Analysis" in prompt and "Ember" in prompt
            ab = play_agent.dispatch_agent_tool(
                "analyze_battle", {}, macros=macros, library=lib, memory=mem, state=st, turn_num=1
            )
            assert ab["active"] is True and ab["recommendation"]["action"] == "attack"
        finally:
            mem.close()
    print("[PASS] RAM-only system prompt, battle prompt injection & switch_pokemon macro tests")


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


def test_stale_battle_probe_recovery() -> None:
    from library import GameLibrary
    from pokemon_pearl_ram import PearlMemoryProfile, PokemonPearlRAMReader, encrypt_gen4_pkm

    mock = FakeMCPClient()
    prof = PearlMemoryProfile()
    base = 0x02200000
    mock.write_u32(prof.base_ptr_addr, base)
    mock.write_u16(base + prof.map_id_offset, 342)
    mock.write_s16(base + prof.x_offset, 118)
    mock.write_s16(base + prof.y_offset, 852)

    # Simulate stale in_battle_raw=4 with defeated opponent (hp=0, max_hp=13)
    mock.write_u8(base + prof.in_battle_offset, 4)
    opp_ptr = 0x02250000
    mock.write_u32(base + prof.enemy_pkm_ptr_offset, opp_ptr)
    opp_raw = encrypt_gen4_pkm(pid=0x22222222, species_id=396, level=2, hp=0, max_hp=13)
    mock.write_ram(opp_ptr + prof.enemy_pkm_struct_offset, opp_raw)

    def _on_inject(args: dict[str, Any]) -> None:
        if "Down" in (args.get("buttons") or []):
            mock.write_s16(base + prof.y_offset, 853)

    mock.on_inject = _on_inject
    ram = PokemonPearlRAMReader(mock, library=GameLibrary(), profile=prof)
    st1 = ram.read_state()
    assert st1.ui_state == "battle"

    assert ram.probe_stale_battle() is True
    st2 = ram.read_state()
    assert st2.ui_state == "overworld" and st2.can_move is True

    # New battle with opp hp > 0 clears the stale override automatically
    opp_live = encrypt_gen4_pkm(pid=0x33333333, species_id=396, level=3, hp=15, max_hp=15)
    mock.write_ram(opp_ptr + prof.enemy_pkm_struct_offset, opp_live)
    st3 = ram.read_state()
    assert st3.ui_state == "battle"
    print("[PASS] Stale-battle overworld probe & automatic override reset test")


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


def test_bag_pokedex_and_terrain_grid_ram() -> None:
    mcp = FakeMCPClient()
    base = 0x02200000
    prof = PearlMemoryProfile(collision_grid_addr=0x02280000)
    mcp.write_u32(prof.base_ptr_addr, base)
    mcp.write_u16(base + prof.map_id_offset, 342)
    mcp.write_u16(base + prof.x_offset, 111)
    mcp.write_u16(base + prof.y_offset, 862)
    mcp.write_u32(base + prof.money_offset, 3000)

    # Permanent event flags at prof.event_flags_offset (within 356-byte window 0x11F8..0x135C)
    mcp.write_ram(base + prof.event_flags_offset, b"\x0F")

    # Bag: Poke Ball x5 at pokeballs pocket, Potion x2 at medicine pocket
    mcp.write_ram(base + prof.bag_pokeballs_offset, struct.pack("<HH", 4, 5))
    mcp.write_ram(base + prof.bag_medicine_offset, struct.pack("<HH", 17, 2))

    # Pokedex: Chimchar (#390) caught & seen, Starly (#396) seen
    caught_buf = bytearray(64)
    caught_buf[(390 - 1) >> 3] |= 1 << ((390 - 1) & 7)
    seen_buf = bytearray(caught_buf)
    seen_buf[(396 - 1) >> 3] |= 1 << ((396 - 1) & 7)
    mcp.write_ram(base + prof.pokedex_caught_offset, bytes(caught_buf))
    mcp.write_ram(base + prof.pokedex_seen_offset, bytes(seen_buf))

    # Terrain 32x32 u16 grid: (110, 862) blocked (0x8000), (112, 862) grass (0x0002)
    grid = bytearray(2048)
    rx_blk, ry_blk = 110 % 32, 862 % 32
    rx_grs, ry_grs = 112 % 32, 862 % 32
    struct.pack_into("<H", grid, (ry_blk * 32 + rx_blk) * 2, 0x8000)
    struct.pack_into("<H", grid, (ry_grs * 32 + rx_grs) * 2, 0x0002)
    mcp.write_ram(0x02280000, bytes(grid))

    lib = GameLibrary()
    reader = PokemonPearlRAMReader(mcp, library=lib, profile=prof)
    st = reader.read_state()
    assert st.story_flags_count == 4, f"Expected 4 story flags, got {st.story_flags_count}"
    assert st.bag["pokeballs"] == [{"id": 4, "name": "Poké Ball", "qty": 5}]
    assert st.bag["medicine"] == [{"id": 17, "name": "Potion", "qty": 2}]
    assert st.pokedex["caught_count"] == 1 and st.pokedex["caught_species"] == ["Chimchar"]
    assert st.pokedex["seen_count"] == 2 and st.pokedex["seen_species"] == ["Chimchar", "Starly"]
    assert [110, 862] in st.terrain["blocked_tiles"]
    assert [112, 862] in st.terrain["grass_tiles"]
    summary = st.to_summary()
    assert "Poké Ball x5" in summary and "Caught 1 (Chimchar)" in summary
    ascii_map = render_local_ascii_map(st, radius_x=2, radius_y=1)
    assert "#" in ascii_map and "g" in ascii_map
    print("[PASS] Bag, Pokedex, event_flags_len & Terrain grid RAM-2-JSON test")


def test_play_agent_battle_macros() -> None:
    from play_agent import AGENT_TOOLS, dispatch_agent_tool
    from pokemon_pearl_ram import PearlGameState

    tool_names = {t["name"] for t in AGENT_TOOLS}
    assert "battle_move" in tool_names and "battle_run" in tool_names

    class _StubRam:
        def read_state(self) -> PearlGameState:
            return PearlGameState(
                game_loaded=True,
                ui_state="battle",
                battle={"active": True, "opponent": {"species": "Bidoof", "hp": 5, "max_hp": 12}},
            )

    class _StubMacros:
        def __init__(self) -> None:
            self.ram = _StubRam()
            self.taps: list[tuple[int, int]] = []
            self.seqs: list[list[str]] = []

        def press_sequence(self, buttons: list[str], hold_frames: int = 4, delay_frames: int = 6) -> dict[str, Any]:
            self.seqs.append(list(buttons))
            return {"pressed": buttons}

        def tap_screen(self, x: int, y: int, hold_frames: int = 6) -> dict[str, Any]:
            self.taps.append((x, y))
            return {"tapped": {"x": x, "y": y}}

        def _sleep_frames(self, frames: int) -> None:
            pass

    with tempfile.TemporaryDirectory() as tmp:
        mem = MemoryStore(Path(tmp) / "m.sqlite", worker_id="t")
        lib = GameLibrary(memory_store=mem)
        try:
            macros = _StubMacros()
            st = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                battle={
                    "active": True,
                    "options": {"FIGHT": {"x": 128, "y": 96}, "RUN": {"x": 210, "y": 160}},
                    "moves": [{"slot": 2, "name": "Ember", "touch_x": 188, "touch_y": 66}],
                },
            )
            res_mv = dispatch_agent_tool("battle_move", {"slot": 2}, macros=macros, library=lib, memory=mem, state=st, turn_num=1)
            assert res_mv["used_move_slot"] == 2 and res_mv["opp_hp"] == 5
            assert macros.taps == [(128, 96), (188, 66)]

            res_run = dispatch_agent_tool("battle_run", {}, macros=macros, library=lib, memory=mem, state=st, turn_num=2)
            assert res_run["attempted_run"] is True
            assert macros.taps[-1] == (210, 160)
        finally:
            mem.close()
    print("[PASS] PlayAgent battle_move & battle_run composite macro test")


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


def test_phase1_overworld_and_determinism_fixes() -> None:
    import restart_swarm
    from export_training_data import emit_colab_bundle
    from play_agent import build_turn_prompt
    from pokemon_pearl_ram import PearlGameState
    from watchdog import ProgressWatchdog, WatchdogTick
    assert hasattr(restart_swarm, "start_swarm")

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite", worker_id="vlm-0")
        try:
            # 1. Outdoor tile pooling in build_turn_prompt: Twinleaf (411) @ (113, 864) must not be
            #    suggested as an unexplored frontier when standing on Route 201 (342) @ (113, 863).
            mem.record_visited_tile(411, 113, 864, 1)
            mem.record_visited_tile(342, 113, 863, 2)
            st_r201 = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={
                    "map_id": 342,
                    "map_name": "Route 201",
                    "x": 113,
                    "y": 863,
                    "z": 0,
                    "facing": "Up",
                    "money": 3000,
                    "badges": [],
                },
                can_move=True,
            )
            tick = WatchdogTick(progress_score=100.0, score_delta=0.0, turns_since_progress=0)
            prompt = build_turn_prompt(turn=3, state=st_r201, tick=tick, memory=mem)
            assert "navigate_to(x=113, y=864)" not in prompt, f"Border tile leaked into frontier: {prompt}"
            assert "## RAM JSON" not in prompt, "Duplicate RAM JSON block should be removed"

            # 2. ActionMacros frame counts (8 run / 16 walk), NPC non-poisoning, and directed blocked_edges.
            mcp = FakeMCPClient()
            profile = PearlMemoryProfile()
            base = 0x02200000
            mcp.write_u32(profile.base_ptr_addr, base)
            mcp.write_u16(base + profile.map_id_offset, 342)
            mcp.write_s16(base + profile.x_offset, 120)
            mcp.write_s16(base + profile.y_offset, 855)
            mcp.write_u8(base + profile.facing_offset, 3)  # Right

            recorded_frames: list[int] = []
            def sim_move(args: dict[str, Any]) -> None:
                recorded_frames.append(int(args.get("frames", 0)))
                btns = args.get("buttons", [])
                cx = struct.unpack("<h", mcp.ram[base - 0x02000000 + profile.x_offset : base - 0x02000000 + profile.x_offset + 2])[0]
                if "Right" in btns and cx == 120:
                    mcp.write_s16(base + profile.x_offset, 121)

            mcp.on_inject = sim_move
            reader = PokemonPearlRAMReader(mcp, library=GameLibrary(), profile=profile)
            macros = ActionMacros(mcp, reader, mem, frame_sleep=0.0)
            macros.move_steps("Right", count=1, run=True)
            assert recorded_frames[-1] == 8, f"Expected 8 frames for straight run step, got {recorded_frames[-1]}"

            # Walk into an NPC at (122, 855) -> must NOT mark (122, 855) in blocked_tiles.
            class _NpcReader:
                profile = PearlMemoryProfile()
                def read_state(self) -> PearlGameState:
                    return PearlGameState(
                        game_loaded=True,
                        ui_state="overworld",
                        overworld={"map_id": 342, "x": 121, "y": 855, "facing": "Right"},
                        map_events={"warps": [], "npcs": [{"id": 1, "x": 122, "y": 855, "script": 1}], "interactables": []},
                        can_move=True,
                    )
            macros_npc = ActionMacros(mcp, _NpcReader(), mem, frame_sleep=0.0)
            res_npc = macros_npc.move_steps("Right", count=1, run=False)
            assert res_npc["stopped_reason"] == "blocked"
            assert recorded_frames[-1] == 16, f"Expected 16 frames for straight walk step, got {recorded_frames[-1]}"
            assert (122, 855) not in mem.get_blocked_tiles(342), "NPC tile should not poison blocked_tiles"

            # Directed A* edge check: block (0,0)->Right only, verify (0,0)->(1,0) routes around via (0,1)->(1,1)->(1,0).
            edge_path = astar_path((0, 0), (1, 0), blocked=set(), blocked_edges={(0, 0, "Right")})
            assert edge_path is not None and edge_path[0] != "Right", f"Expected directed edge bypass, got {edge_path}"

            # 3. Watchdog story-milestone checkpointing & rollback re-baseline.
            wd = ProgressWatchdog(mcp, mem, savestate_dir=Path(td) / "worker_0" / "savestates")
            st_r201_chk = PearlGameState(
                game_loaded=True, ui_state="overworld",
                overworld={"map_id": 342, "x": 120, "y": 855, "badges": []},
                party=[{"species_id": 390, "level": 5, "hp": 20, "max_hp": 20, "xp": 135}],
                story_flags_count=5,
            )
            wd._maybe_save_best_checkpoint(st_r201_chk, 2000.0)
            st_twinleaf_farm = PearlGameState(
                game_loaded=True, ui_state="overworld",
                overworld={"map_id": 411, "x": 105, "y": 875, "badges": []},
                party=[{"species_id": 390, "level": 6, "hp": 22, "max_hp": 22, "xp": 300}],
                story_flags_count=5,
            )
            overwrote = wd._maybe_save_best_checkpoint(st_twinleaf_farm, 3500.0)
            assert overwrote is None, "Twinleaf XP farming must not overwrite higher-tier Route 201 checkpoint"
            wd.best_score = 3500.0
            wd.on_rollback()
            assert wd.best_score == 0.0, f"Expected best_score reset on rollback, got {wd.best_score}"

            # 4. Colab exporter emits tools= and train_on_responses_only.
            tp, _ = emit_colab_bundle(Path(td) / "colab_out")
            script_txt = tp.read_text(encoding="utf-8")
            assert "train_on_responses_only" in script_txt
            assert "tools=TOOLS" in script_txt
        finally:
            mem.close()
    print("[PASS] Phase 1 overworld, determinism, watchdog & exporter regression tests")


def test_phase2_battle_catching_town_and_intro() -> None:
    import play_agent
    from action_macros import ActionMacros
    from battle_controller import battle_switch, battle_use_item, decide_move_learn, throw_pokeball
    from battle_engine import BattleAnalyzer
    from intro_controller import choose_starter, tap_rowan_pokeball, type_name
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlGameState, PokemonPearlRAMReader
    from team_architect import TeamArchitect, calculate_catch_probability, recommend_pokeball
    from town_macros import buy_items_at_mart, heal_at_pokemon_center, use_field_hm
    from watchdog import WatchdogTick

    lib = GameLibrary()
    analyzer = BattleAnalyzer(lib)

    # 1. Stage multipliers, Levitate immunity, and Bag healing recommendation
    gible = {
        "slot": 1, "species_id": 443, "species": "Gible", "level": 18,
        "hp": 10, "max_hp": 50, "status": "OK", "types": ["Dragon", "Ground"],
        "stats": {"atk": 35, "def": 25, "spe": 25, "spa": 20, "spd": 25},
        "stages": {"atk": 2},
        "moves": [
            {"slot": 1, "id": 89, "name": "Earthquake", "type": "Ground", "category": "Physical", "power": 100, "pp": 10},
            {"slot": 2, "id": 33, "name": "Tackle", "type": "Normal", "category": "Physical", "power": 35, "pp": 35},
        ],
    }
    bronzong_lev = {
        "species_id": 437, "species": "Bronzong", "level": 20,
        "hp": 60, "max_hp": 60, "status": "OK", "types": ["Steel", "Psychic"],
        "ability": "Levitate",
        "stats": {"atk": 45, "def": 60, "spe": 20, "spa": 45, "spd": 60},
    }
    eq_est = analyzer.estimate_damage(gible, bronzong_lev, gible["moves"][0])
    assert eq_est["multiplier"] == 0.0 and eq_est["max_dmg"] == 0, f"Expected Levitate 0x Ground, got {eq_est}"

    st_heal = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        party=[gible],
        bag={"medicine": [{"id": 26, "name": "Super Potion", "qty": 2}]},
        battle={"active": True, "is_wild": False, "active_party_slot": 1, "opponent": bronzong_lev, "moves": gible["moves"]},
    )
    an_heal = analyzer.analyze_battle(st_heal)
    assert an_heal["recommendation"]["action"] == "use_item", f"Expected use_item at 20% HP, got {an_heal['recommendation']}"
    assert an_heal["recommendation"]["best_item_name"] == "Super Potion"

    # 2. Catch probability & TeamArchitect Pillar vs Skip evaluation
    prob_full = calculate_catch_probability(hp=20, max_hp=20, catch_rate=255, ball_mult=1.0, status="OK")
    prob_weak_sleep = calculate_catch_probability(hp=1, max_hp=20, catch_rate=255, ball_mult=2.0, status="SLP(2)")
    assert 0.25 < prob_full < 0.55 and prob_weak_sleep == 1.0, f"Unexpected catch probs: {prob_full}, {prob_weak_sleep}"

    bag_balls = {
        "pokeballs": [
            {"id": 4, "name": "Poké Ball", "qty": 5},
            {"id": 15, "name": "Quick Ball", "qty": 2},
            {"id": 1, "name": "Master Ball", "qty": 1},
        ]
    }
    starly_opp = {"species_id": 396, "species": "Starly", "level": 3, "hp": 14, "max_hp": 14, "status": "OK", "types": ["Normal", "Flying"]}
    ball_rec = recommend_pokeball(starly_opp, bag_balls, turn_num=1)
    assert ball_rec["best_ball"] == "Quick Ball", f"Expected Quick Ball on Turn 1, got {ball_rec}"

    architect = TeamArchitect(lib)
    st_wild_starly = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        overworld={"map_id": 342, "map_name": "Route 201", "badges": []},
        party=[{"slot": 1, "species_id": 390, "species": "Chimchar", "level": 6, "hp": 22, "max_hp": 22, "status": "OK", "types": ["Fire"]}],
        bag=bag_balls,
        pokedex={"caught_count": 1, "caught_species": ["Chimchar"]},
        battle={"active": True, "is_wild": True, "opponent": starly_opp, "moves": []},
    )
    ev_starly = architect.evaluate_wild_catch_value(st_wild_starly, turn_num=1)
    assert ev_starly["verdict"] == "PILLAR" and ev_starly["final_evolution"] == "Staraptor", f"Expected Starly=PILLAR, got {ev_starly}"

    tick = WatchdogTick(progress_score=100.0, score_delta=0.0, turns_since_progress=0)
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite")
        try:
            prompt_wild = play_agent.build_turn_prompt(turn=1, state=st_wild_starly, tick=tick, memory=mem, library=lib)
            assert "## Wild Catch & Team Value" in prompt_wild and "Staraptor" in prompt_wild

            # 3. Deterministic battle_controller, town_macros, and intro_controller
            mock = FakeMCPClient()
            ram = PokemonPearlRAMReader(mock, library=lib)
            macros = ActionMacros(mock, ram, mem, frame_sleep=0.0)

            class _BattleStubRam:
                profile = ram.profile
                def __init__(self, st_obj: PearlGameState, mcp_mock: FakeMCPClient | None = None) -> None:
                    import copy as _copy
                    self._st = _copy.deepcopy(st_obj)
                    self._mcp = mcp_mock
                    self._last_use_taps = (
                        sum(
                            1 for c in mcp_mock.calls
                            if c[0] == "inject_input" and c[1].get("touch_x") == 128 and c[1].get("touch_y") == 168
                        )
                        if mcp_mock is not None
                        else 0
                    )
                    self._last_slot2_taps = (
                        sum(
                            1 for c in mcp_mock.calls
                            if c[0] == "inject_input" and c[1].get("touch_x") == 192 and c[1].get("touch_y") == 48
                        )
                        if mcp_mock is not None
                        else 0
                    )
                def read_state(self) -> PearlGameState:
                    if self._mcp is not None:
                        use_taps = sum(
                            1 for c in self._mcp.calls
                            if c[0] == "inject_input" and c[1].get("touch_x") == 128 and c[1].get("touch_y") == 168
                        )
                        if use_taps > self._last_use_taps:
                            self._last_use_taps = use_taps
                            for pocket in ("medicine", "pokeballs"):
                                entries = (self._st.bag or {}).get(pocket) or []
                                target = next(
                                    (e for e in entries if "quick" in str(e.get("name", "")).lower() and int(e.get("qty", 0)) > 0),
                                    next((e for e in entries if int(e.get("qty", 0)) > 0), None),
                                )
                                if target is not None:
                                    target["qty"] = int(target["qty"]) - 1
                                    break
                        slot2_taps = sum(
                            1 for c in self._mcp.calls
                            if c[0] == "inject_input" and c[1].get("touch_x") == 192 and c[1].get("touch_y") == 48
                        )
                        if slot2_taps > self._last_slot2_taps:
                            self._last_slot2_taps = slot2_taps
                            if isinstance(self._st.battle, dict):
                                self._st.battle["active_party_slot"] = 2
                    return self._st

            stub_ram = _BattleStubRam(st_heal, mock)
            use_res = battle_use_item(macros, stub_ram, "Super Potion", target_slot=1)
            assert use_res["used"] is True and use_res["pocket"] == "medicine"

            # Refuses throwing Poké Ball in trainer battle
            trainer_throw = throw_pokeball(macros, stub_ram, library=lib)
            assert trainer_throw["threw"] is False and trainer_throw["reason"] == "cannot_catch_trainer_pokemon"

            # Allows throwing Poké Ball in wild battle
            wild_ram = _BattleStubRam(st_wild_starly, mock)
            wild_throw = throw_pokeball(macros, wild_ram, library=lib, turn_num=1)
            assert wild_throw["threw"] is True and wild_throw["ball_name"] == "Quick Ball"

            # Forced-faint switch skips POKEMON button and taps party slot directly
            fainted_st = PearlGameState(
                game_loaded=True,
                ui_state="battle",
                party=[
                    {"slot": 1, "species_id": 390, "species": "Chimchar", "hp": 0, "max_hp": 22},
                    {"slot": 2, "species_id": 396, "species": "Starly", "hp": 16, "max_hp": 16},
                ],
                battle={"active": True, "active_party_slot": 1},
            )
            sw_forced = battle_switch(macros, _BattleStubRam(fainted_st, mock), slot=2)
            assert sw_forced["switched"] is True and sw_forced["forced_faint"] is True

            ml_res = decide_move_learn(macros, stub_ram, replace_slot=2)
            assert ml_res["learned"] is True and ml_res["replaced_slot"] == 2

            # Town macros & Intro controllers
            center_st = PearlGameState(
                game_loaded=True,
                ui_state="overworld",
                overworld={"map_id": 338, "map_name": "Sandgem Town Pokémon Center 1F", "x": 7, "y": 5, "money": 3000},
                party=[{"slot": 1, "species_id": 390, "hp": 22, "max_hp": 22}],
                map_events={"warps": [], "npcs": [{"id": 1, "x": 7, "y": 4}], "interactables": []},
                can_move=True,
            )
            heal_res = heal_at_pokemon_center(macros, _BattleStubRam(center_st), mem)
            assert heal_res["healed"] is True

            mart_res = buy_items_at_mart(macros, _BattleStubRam(center_st), item_index=0, quantity=3)
            assert mart_res["quantity"] == 3

            hm_res = use_field_hm(macros, _BattleStubRam(center_st), "Up")
            assert hm_res["activated"] is True

            name_res = type_name(macros, "Dawn")
            assert name_res["typed_name"] == "DAWN"

            starter_res = choose_starter(macros, "Chimchar")
            assert starter_res["chosen"] is True and starter_res["starter"] == "Chimchar"

            pb_res = tap_rowan_pokeball(macros)
            assert pb_res["tapped_pokeball"] is True

            # Verify play_agent dispatch for new tools
            disp_name = play_agent.dispatch_agent_tool(
                "type_name", {"name": "Lucas"}, macros=macros, library=lib, memory=mem, state=center_st, turn_num=1
            )
            assert disp_name["typed_name"] == "LUCAS"
        finally:
            mem.close()
    print("[PASS] Phase 2 battle, catching, town logistics & intro controller tests")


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


def test_pearl_rev5_ram_fixes() -> None:
    lib = GameLibrary()
    assert lib.get_map_name(311) == "Lake Verity"
    assert lib.get_map_name(312) == "Verity Cavern"
    assert lib.get_map_name(334) == "Verity Lakefront"
    assert lib.get_map_name(342) == "Route 201"
    assert lib.get_map_name(343) == "Route 202"
    assert lib.get_map_name(391) == "Route 219"
    assert lib.get_map_name(418) == "Sandgem Town"
    assert lib.get_map_name(419) == "Sandgem Town Poké Mart"
    assert lib.get_map_name(420) == "Sandgem Town Pokémon Center 1F"
    assert lib.get_map_name(421) == "Sandgem Town Pokémon Center 2F"
    assert lib.get_map_name(422) == "Professor Rowan's Lab"

    mln_path = Path(__file__).resolve().parents[3] / "bootAfterStarterAndCaptureTutorialSaveState.mln"
    if mln_path.is_file():
        mln = mln_path.read_bytes()
        ram_slice = mln[0x24 : 0x24 + 0x400000]
        mcp = FakeMCPClient()
        mcp.ram[:] = ram_slice
        prof = PearlMemoryProfile()
        reader = PokemonPearlRAMReader(mcp, library=lib, profile=prof)
        st = reader.read_state()
        assert st.game_loaded is True
        assert st.overworld["map_id"] == 342
        assert st.overworld["map_name"] == "Route 201"

        npcs = st.map_events["npcs"]
        assert len(npcs) == 7, f"Expected 7 active NPCs on Route 201, got {len(npcs)}: {npcs}"
        coords = {(n["x"], n["y"]) for n in npcs}
        ids = {n["id"] for n in npcs}
        assert 255 not in ids, "Player (id=255) must not appear in NPC list"
        for hidden_pos in ((112, 855), (104, 853), (104, 854), (165, 843), (108, 869)):
            assert hidden_pos not in coords, f"Hidden/border NPC at {hidden_pos} leaked into {coords}"
        assert (122, 854) in coords, f"Expected moving NPC#0 at live pos (122, 854), got {coords}"
        assert (143, 855) in coords, f"Expected moving NPC#11 at live pos (143, 855), got {coords}"

        # Story flags must ignore step counter (var[0x4020] at base+0x0FF0) and local temp flags (base+0x11F0)
        base = struct.unpack_from("<I", ram_slice, prof.base_ptr_addr - 0x02000000)[0]
        initial_flags = st.story_flags_count
        mcp.write_u16(base + 0x0FF0, 999)
        mcp.write_u8(base + 0x11F0, 0xFF)
        st_step = reader.read_state()
        assert st_step.story_flags_count == initial_flags, (
            f"story_flags_count changed from {initial_flags} to {st_step.story_flags_count} on step/temp flag edit"
        )

        # Overworld Overlay 5 guard must suppress false-positive battle flags
        for fake_val in (1, 2, 3, 4):
            mcp.write_u8(base + prof.in_battle_offset, fake_val)
            st_ov = reader.read_state()
            assert st_ov.battle["active"] is False and st_ov.ui_state == "overworld", (
                f"False-positive battle for in_battle={fake_val} while OV5 is loaded"
            )

        # When OV5 is unloaded (battle overlay loaded), in_battle=1 must still trigger battle
        mcp.write_u32(prof.overworld_overlay_addr, 0)
        mcp.write_u8(base + prof.in_battle_offset, 1)
        st_bat = reader.read_state()
        assert st_bat.battle["active"] is True and st_bat.ui_state == "battle"

    print("[PASS] Pokémon Pearl Rev 5 RAM fixes (maps, live NPCs, story flags, OV5 battle guard)")


def test_phase1_map_graph_and_open_border_navigation() -> None:
    from map_tiers import map_tier
    from navigator import OverworldNavigator
    from play_agent import AGENT_TOOLS, build_turn_prompt, dispatch_agent_tool
    from watchdog import ProgressWatchdog, WatchdogTick

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "phase1_nav.sqlite")
        lib = GameLibrary(memory_store=mem)

        # 1. Verify sinnoh_maps.json graph & map_tiers separation and early-game corridor connectivity
        assert len(lib.map_graph) >= 480, f"Expected full ROM map graph, got {len(lib.map_graph)} nodes"
        assert map_tier(418) > map_tier(342) > map_tier(411)
        corridor = [411, 342, 418, 343, 3, 344, 258, 45]
        for a, b in zip(corridor, corridor[1:]):
            p_fwd = lib.find_map_path(a, b)
            p_rev = lib.find_map_path(b, a)
            assert p_fwd is not None and len(p_fwd) == 1, f"Missing edge {a} -> {b}: {p_fwd}"
            assert p_rev is not None and len(p_rev) == 1, f"Missing edge {b} -> {a}: {p_rev}"
        assert lib.find_map_path(411, 172) is not None, "Expected Twinleaf Town -> Pokémon League path"

        sg_borders = lib.get_open_borders(418)
        sg_warps = lib.get_map_warps(418)
        assert any(int(b["target_map_id"]) == 343 and b["direction"] == "Up" for b in sg_borders)
        assert not any(int(w["target_map_id"]) == 343 for w in sg_warps)
        assert any(int(w["target_map_id"]) == 420 for w in sg_warps)

        # 2. Verification Gate 1: Sandgem Town (418) -> Route 202 (343) without entering any house
        prof = PearlMemoryProfile()
        base = 0x02200000
        sandgem_doors = {
            (172, 842): (422, "Professor Rowan's Lab"),
            (175, 840): (420, "Sandgem Town Pokémon Center 1F"),
            (178, 842): (419, "Sandgem Town Poké Mart"),
            (175, 838): (423, "Dawn/Lucas's House 1F"),
        }
        sandgem_blocked = {(174, 839), (175, 839), (176, 839)}

        class _SandgemMCP(FakeMCPClient):
            def __init__(self) -> None:
                super().__init__()
                self.entered_doors: list[int] = []

            def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
                res = super().call_tool(name, arguments)
                if name == "inject_input":
                    args = arguments or {}
                    btns = args.get("buttons") or []
                    off_base = base - 0x02000000
                    cur_map = int.from_bytes(bytes(self.ram[off_base + prof.map_id_offset : off_base + prof.map_id_offset + 2]), "little")
                    cx = int.from_bytes(bytes(self.ram[off_base + prof.x_offset : off_base + prof.x_offset + 2]), "little", signed=True)
                    cy = int.from_bytes(bytes(self.ram[off_base + prof.y_offset : off_base + prof.y_offset + 2]), "little", signed=True)
                    dx, dy = 0, 0
                    if "Up" in btns:
                        dy = -1
                    elif "Down" in btns:
                        dy = 1
                    elif "Left" in btns:
                        dx = -1
                    elif "Right" in btns:
                        dx = 1
                    if dx or dy:
                        nx, ny = cx + dx, cy + dy
                        if (nx, ny) not in sandgem_blocked:
                            self.write_s16(base + prof.x_offset, nx)
                            self.write_s16(base + prof.y_offset, ny)
                            if (nx, ny) in sandgem_doors and cur_map == 418:
                                dest_id, _ = sandgem_doors[(nx, ny)]
                                self.entered_doors.append(dest_id)
                                self.write_u16(base + prof.map_id_offset, dest_id)
                            elif cur_map == 418 and 184 <= nx <= 189 and ny <= 831:
                                self.write_u16(base + prof.map_id_offset, 343)
                            elif cur_map == 342 and nx >= 160 and 842 <= ny <= 854:
                                self.write_u16(base + prof.map_id_offset, 418)
                return res

        class _DoorReader(PokemonPearlRAMReader):
            def _read_map_events(self, map_events_addr: int, hdr: bytes | None = None, **kwargs: Any) -> dict[str, list[dict[str, Any]]]:
                return {
                    "warps": [
                        {"x": wx, "y": wy, "dest_map_id": did, "dest_map_name": dname}
                        for (wx, wy), (did, dname) in sandgem_doors.items()
                    ],
                    "npcs": [{"id": 0, "x": 171, "y": 845}],
                    "interactables": [],
                }

        mcp_sg = _SandgemMCP()
        mcp_sg.write_u32(prof.base_ptr_addr, base)
        mcp_sg.write_u16(base + prof.map_id_offset, 418)
        mcp_sg.write_s16(base + prof.x_offset, 175)
        mcp_sg.write_s16(base + prof.y_offset, 845)
        mcp_sg.write_u32(prof.overworld_overlay_addr, prof.overworld_overlay_sig)
        reader_sg = _DoorReader(mcp_sg, library=lib, profile=prof)
        macros_sg = ActionMacros(mcp_sg, reader_sg, mem, frame_sleep=0.0)
        st_sg = reader_sg.read_state()

        # Verify prompt separates Open Road Exits vs Building Doors / Warps
        wd = ProgressWatchdog(mcp_sg, mem, Path(td) / "wd_saves", savestate_interval_sec=0.0)
        tick = WatchdogTick(progress_score=100.0, score_delta=0.0, turns_since_progress=0)
        prompt_sg = build_turn_prompt(turn=1, state=st_sg, tick=tick, memory=mem, library=lib, watchdog=wd)
        assert "Open Road Exits (use go_to_connected_map):" in prompt_sg
        assert "Building Doors / Warps (use enter_building):" in prompt_sg
        assert "Route 202 (Map 343" in prompt_sg

        # Execute go_to_connected_map("Route 202") via dispatch_agent_tool
        res_202 = dispatch_agent_tool(
            "go_to_connected_map",
            {"target_map_name": "Route 202", "max_steps": 40},
            macros=macros_sg,
            library=lib,
            memory=mem,
            state=st_sg,
            turn_num=1,
        )
        assert res_202.get("arrived") is True, f"Failed Sandgem->Route 202: {res_202}"
        assert res_202.get("to_map_id") == 343
        assert mcp_sg.entered_doors == [], f"Agent entered a house door unexpectedly: {mcp_sg.entered_doors}"

        # 3. Verification Gate 2: Route 201 (342) -> Sandgem Town (418)
        mcp_r201 = _SandgemMCP()
        mcp_r201.write_u32(prof.base_ptr_addr, base)
        mcp_r201.write_u16(base + prof.map_id_offset, 342)
        mcp_r201.write_s16(base + prof.x_offset, 152)
        mcp_r201.write_s16(base + prof.y_offset, 848)
        mcp_r201.write_u32(prof.overworld_overlay_addr, prof.overworld_overlay_sig)
        reader_r201 = PokemonPearlRAMReader(mcp_r201, library=lib, profile=prof)
        macros_r201 = ActionMacros(mcp_r201, reader_r201, mem, frame_sleep=0.0)
        st_r201 = reader_r201.read_state()
        res_sg = dispatch_agent_tool(
            "go_to_connected_map",
            {"target_map_name": "Sandgem Town", "max_steps": 30},
            macros=macros_r201,
            library=lib,
            memory=mem,
            state=st_r201,
            turn_num=2,
        )
        assert res_sg.get("arrived") is True, f"Failed Route 201->Sandgem: {res_sg}"
        assert res_sg.get("to_map_id") == 418

        # 4. enter_building("Pokémon Center") enters the Pokémon Center (418 -> 420)
        mcp_b = _SandgemMCP()
        mcp_b.write_u32(prof.base_ptr_addr, base)
        mcp_b.write_u16(base + prof.map_id_offset, 418)
        mcp_b.write_s16(base + prof.x_offset, 175)
        mcp_b.write_s16(base + prof.y_offset, 843)
        mcp_b.write_u32(prof.overworld_overlay_addr, prof.overworld_overlay_sig)
        reader_b = _DoorReader(mcp_b, library=lib, profile=prof)
        macros_b = ActionMacros(mcp_b, reader_b, mem, frame_sleep=0.0)
        st_b = reader_b.read_state()
        res_pc = dispatch_agent_tool(
            "enter_building",
            {"building_name": "Pokémon Center"},
            macros=macros_b,
            library=lib,
            memory=mem,
            state=st_b,
            turn_num=3,
        )
        assert res_pc.get("entered") is True and res_pc.get("to_map_id") == 420, f"enter_building failed: {res_pc}"

        # 5. interact_target(171, 845) walks adjacent and presses A
        mcp_i = _SandgemMCP()
        mcp_i.write_u32(prof.base_ptr_addr, base)
        mcp_i.write_u16(base + prof.map_id_offset, 418)
        mcp_i.write_s16(base + prof.x_offset, 173)
        mcp_i.write_s16(base + prof.y_offset, 845)
        mcp_i.write_u32(prof.overworld_overlay_addr, prof.overworld_overlay_sig)
        reader_i = _DoorReader(mcp_i, library=lib, profile=prof)
        macros_i = ActionMacros(mcp_i, reader_i, mem, frame_sleep=0.0)
        st_i = reader_i.read_state()
        res_int = dispatch_agent_tool(
            "interact_target",
            {"x": 171, "y": 845},
            macros=macros_i,
            library=lib,
            memory=mem,
            state=st_i,
            turn_num=4,
        )
        assert res_int.get("interacted") is True and res_int.get("facing") == "Left", f"interact_target failed: {res_int}"

        # 6. Watchdog blacklists repeated navigation failure after 2 consecutive failures
        assert wd.record_nav_outcome("enter_building", "Rowan's Lab", False, turn=5, reason="blocked") is None
        warn = wd.record_nav_outcome("enter_building", "Rowan's Lab", False, turn=6, reason="blocked")
        assert warn is not None and wd.is_nav_blacklisted("enter_building", "Rowan's Lab", turn=7)
        assert not wd.is_nav_blacklisted("enter_building", "Rowan's Lab", turn=11)

        # 7. AGENT_TOOLS exposes semantic navigation tools without directional guessing tools
        tool_names = {t["name"] for t in AGENT_TOOLS}
        assert {"go_to_connected_map", "enter_building", "interact_target"}.issubset(tool_names)
        assert "move_steps" not in tool_names and "explore_direction" not in tool_names

        mem.close()
    print("[PASS] Phase 1 map graph, open-border navigation, semantic tools & watchdog blacklist tests")


def test_phase2_hardened_battle_and_capture() -> None:
    import play_agent
    from action_macros import ActionMacros
    from battle_controller import (
        battle_move,
        battle_run,
        can_capture_pokemon,
        filter_battle_tools,
        throw_pokeball,
    )
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlGameState, PokemonPearlRAMReader
    from watchdog import ProgressWatchdog

    lib = GameLibrary()

    # 1. Hard-filtering of capture tools in Python before prompting
    opp_starly = {"species_id": 396, "species": "Starly", "level": 3, "hp": 14, "max_hp": 14, "status": "OK"}
    base_party = [{"slot": 1, "species_id": 390, "species": "Chimchar", "level": 8, "hp": 24, "max_hp": 24, "status": "OK"}]

    # Trainer battle -> throw_pokeball & battle_run both filtered out
    st_trainer = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        party=base_party,
        bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 5}]},
        battle={"active": True, "is_wild": False, "opponent": opp_starly},
    )
    ok_t, code_t, _ = can_capture_pokemon(st_trainer)
    assert not ok_t and code_t == "TRAINER_BATTLE"
    trainer_tools = {t["name"] for t in filter_battle_tools(play_agent.AGENT_TOOLS, st_trainer)}
    assert "throw_pokeball" not in trainer_tools and "battle_run" not in trainer_tools
    assert "battle_move" in trainer_tools

    # Unknown battle type -> throw_pokeball filtered out
    st_unknown = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        party=base_party,
        bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 5}]},
        battle={"active": True, "is_wild": None, "opponent": opp_starly},
    )
    assert can_capture_pokemon(st_unknown)[1] == "UNKNOWN_BATTLE_TYPE"
    assert "throw_pokeball" not in {t["name"] for t in filter_battle_tools(play_agent.AGENT_TOOLS, st_unknown)}

    # 0 Poké Balls -> throw_pokeball filtered out
    st_noballs = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        party=base_party,
        bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 0}]},
        battle={"active": True, "is_wild": True, "opponent": opp_starly},
    )
    assert can_capture_pokemon(st_noballs)[1] == "NO_POKEBALLS"
    assert "throw_pokeball" not in {t["name"] for t in filter_battle_tools(play_agent.AGENT_TOOLS, st_noballs)}

    # Full party (6) & PC box full -> filtered out; PC box has space -> allowed
    full_party = [dict(base_party[0], slot=i + 1) for i in range(6)]
    st_box_full = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        party=full_party,
        bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 3}]},
        battle={"active": True, "is_wild": True, "opponent": opp_starly},
        pc_box_has_space=False,
    )
    assert can_capture_pokemon(st_box_full)[1] == "BOX_FULL"
    assert "throw_pokeball" not in {t["name"] for t in filter_battle_tools(play_agent.AGENT_TOOLS, st_box_full)}

    st_box_ok = PearlGameState(
        game_loaded=True,
        ui_state="battle",
        party=full_party,
        bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": 3}]},
        battle={"active": True, "is_wild": True, "opponent": opp_starly},
        pc_box_has_space=True,
    )
    assert can_capture_pokemon(st_box_ok)[0] is True
    assert "throw_pokeball" in {t["name"] for t in filter_battle_tools(play_agent.AGENT_TOOLS, st_box_ok)}

    # 2. Stateful battle simulator: dialogue clearing, MENU_DESYNC + watchdog blacklist, 10 wild + 2 trainer battles
    class _SimBattleEnv:
        def __init__(self, ram_reader: PokemonPearlRAMReader) -> None:
            self.profile = ram_reader.profile
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.desync_mode = False
            self.dialogue_queue: list[str] = []
            self.ui_state = "battle"
            self.in_battle = True
            self.is_wild = True
            self.menu_state = "main"
            self.opp_hp = 16
            self.opp_max_hp = 16
            self.own_hp = 24
            self.own_max_hp = 24
            self.pokeballs = 5
            self.caught_count = 1
            self.party_count = 1
            self.scripted_outcome = "catch"  # "catch", "break_then_catch", "ko", "run"
            self._ball_throws = 0
            self._fight_tapped = False
            self._bag_tapped = False
            self._use_tapped = False

        def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
            self.calls.append((name, dict(args)))
            if name == "step_action":
                btns = args.get("buttons") or []
                if self.dialogue_queue:
                    self.dialogue_queue.pop(0)
                    if not self.dialogue_queue and self.in_battle:
                        self.ui_state = "battle"
                elif "B" in btns and self.in_battle:
                    self.menu_state = "main"
                    self._fight_tapped = False
                    self._bag_tapped = False
                return {"content": [{"type": "text", "text": json.dumps({"ok": True, "frames_stepped": 6})}]}

            if name == "inject_input":
                btns = args.get("buttons") or []
                tx = args.get("touch_x")
                ty = args.get("touch_y")
                if self.desync_mode:
                    return {"content": [{"type": "text", "text": json.dumps({"ok": True})}]}
                if btns:
                    if self.dialogue_queue:
                        self.dialogue_queue.pop(0)
                        if not self.dialogue_queue and self.in_battle:
                            self.ui_state = "battle"
                    elif "B" in btns and self.in_battle:
                        self.menu_state = "main"
                        self._fight_tapped = False
                        self._bag_tapped = False
                elif tx is not None and ty is not None:
                    if (tx, ty) == (128, 96):  # FIGHT
                        self.menu_state = "fight"
                        self._fight_tapped = True
                    elif (tx, ty) == (45, 160):  # BAG
                        self.menu_state = "bag"
                        self._bag_tapped = True
                    elif (tx, ty) == (128, 168) and self._bag_tapped:  # USE ball
                        self._use_tapped = True
                        self._bag_tapped = False
                        self.menu_state = "dialogue"
                        if self.pokeballs > 0:
                            self.pokeballs -= 1
                        self._ball_throws += 1
                        if not self.is_wild:
                            self.dialogue_queue = ["You can't catch a trainer's Pokémon!"]
                        elif self.scripted_outcome == "break_then_catch" and self._ball_throws == 1:
                            self.dialogue_queue = ["Oh, no! The Pokémon broke free!"]
                        else:
                            self.caught_count += 1
                            self.party_count = min(6, self.party_count + 1)
                            self.in_battle = False
                            self.ui_state = "overworld"
                            self.dialogue_queue = ["Gotcha! STARLY was caught!", "Give a nickname to STARLY?"]
                    elif (tx, ty) == (68, 66) and self._fight_tapped:  # Move 1
                        self._fight_tapped = False
                        self.menu_state = "main"
                        self.opp_hp = max(0, self.opp_hp - 8)
                        if self.opp_hp == 0:
                            self.in_battle = False
                            self.ui_state = "overworld"
                            self.dialogue_queue = ["Foe STARLY fainted!"]
                        else:
                            self.dialogue_queue = ["CHIMCHAR used Scratch!"]
                    elif (tx, ty) == (210, 160):  # RUN
                        if not self.is_wild:
                            self.dialogue_queue = ["No! There's no running from a Trainer battle!"]
                        else:
                            self.in_battle = False
                            self.ui_state = "overworld"
                            self.dialogue_queue = ["Got away safely!"]
                return {"content": [{"type": "text", "text": json.dumps({"ok": True})}]}
            return {"content": [{"type": "text", "text": json.dumps({"ok": True})}]}

        def start_encounter(self, *, is_wild: bool, outcome: str) -> None:
            self.in_battle = True
            self.ui_state = "battle"
            self.is_wild = is_wild
            self.menu_state = "main"
            self.opp_hp = 16
            self.scripted_outcome = outcome
            self._ball_throws = 0
            self._fight_tapped = False
            self._bag_tapped = False
            self._use_tapped = False
            self.dialogue_queue = []

        def read_state(self) -> PearlGameState:
            dlg = self.dialogue_queue[0] if self.dialogue_queue else ""
            party = [
                {
                    "slot": 1,
                    "species_id": 390,
                    "species": "Chimchar",
                    "level": 8,
                    "hp": self.own_hp,
                    "max_hp": self.own_max_hp,
                    "status": "OK",
                    "moves": [{"slot": 1, "id": 10, "name": "Scratch", "type": "Normal", "pp": 30, "touch_x": 68, "touch_y": 66}],
                }
            ]
            for s in range(2, self.party_count + 1):
                party.append({"slot": s, "species_id": 396, "species": "Starly", "level": 3, "hp": 14, "max_hp": 14, "status": "OK"})
            return PearlGameState(
                game_loaded=True,
                ui_state="dialogue" if (dlg and not self.in_battle) else self.ui_state,
                party=party,
                bag={"pokeballs": [{"id": 4, "name": "Poké Ball", "qty": self.pokeballs}]},
                pokedex={"caught_count": self.caught_count},
                dialogue_text=dlg,
                battle={
                    "active": self.in_battle,
                    "is_wild": self.is_wild,
                    "menu_state": self.menu_state,
                    "active_party_slot": 1,
                    "opponent": {"species_id": 396, "species": "Starly", "level": 3, "hp": self.opp_hp, "max_hp": self.opp_max_hp, "status": "OK"},
                    "moves": party[0]["moves"],
                    "options": {"FIGHT": {"x": 128, "y": 96}, "BAG": {"x": 45, "y": 160}, "POKEMON": {"x": 128, "y": 165}, "RUN": {"x": 210, "y": 160}},
                },
            )

    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "mem.sqlite")
        try:
            ram_base = PokemonPearlRAMReader(FakeMCPClient(), library=lib)
            env = _SimBattleEnv(ram_base)
            macros = ActionMacros(env, env, mem, frame_sleep=0.0)
            wd = ProgressWatchdog(env, mem, Path(td) / "saves", savestate_interval_sec=0.0)

            # Test MENU_DESYNC -> structured error + watchdog blacklist
            env.start_encounter(is_wild=True, outcome="catch")
            env.desync_mode = True
            desync_res = battle_move(macros, env, 1, max_attempts=2)
            assert desync_res["used"] is False and desync_res["error_code"] == "MENU_DESYNC"
            warn = wd.record_battle_outcome("battle_move", False, turn=1, error_code=desync_res["error_code"], reason=desync_res["reason"])
            assert warn is not None and wd.is_battle_action_blacklisted("battle_move", turn=1)
            assert "battle_move" not in {t["name"] for t in filter_battle_tools(play_agent.AGENT_TOOLS, env.read_state(), watchdog=wd, turn=1)}
            wd.clear_battle_blacklist()
            env.desync_mode = False

            # Verification Gate: 10 consecutive wild encounters + 2 trainer battles without hanging (including balls -> 0)
            wild_plan = [
                "catch",          # 1: balls 5 -> 4
                "break_then_catch",  # 2: breaks free once, catches on 2nd -> balls 4 -> 2
                "ko",             # 3: fight KO
                "run",            # 4: flee
                "catch",          # 5: balls 2 -> 1
                "catch",          # 6: balls 1 -> 0
                "ko",             # 7: 0 balls left -> throw_pokeball filtered out, fights KO
                "run",            # 8: flee with 0 balls
                "ko",             # 9: fight KO with 0 balls
                "run",            # 10: flee with 0 balls
            ]
            for idx, outcome in enumerate(wild_plan, start=1):
                env.start_encounter(is_wild=True, outcome=outcome)
                if outcome in ("catch", "break_then_catch"):
                    assert can_capture_pokemon(env.read_state())[0] is True
                    r1 = throw_pokeball(macros, env, library=lib, turn_num=idx)
                    assert r1["threw"] is True, f"Wild #{idx} throw failed: {r1}"
                    if outcome == "break_then_catch":
                        assert r1["caught"] is False and r1["escaped"] is True
                        r2 = throw_pokeball(macros, env, library=lib, turn_num=idx)
                        assert r2["threw"] is True and r2["caught"] is True
                    else:
                        assert r1["caught"] is True
                elif outcome == "ko":
                    if env.pokeballs == 0:
                        assert "throw_pokeball" not in {t["name"] for t in filter_battle_tools(play_agent.AGENT_TOOLS, env.read_state())}
                    m1 = battle_move(macros, env, 1)
                    assert m1["used"] is True and m1["opp_hp"] == 8
                    m2 = battle_move(macros, env, 1)
                    assert m2["used"] is True and m2["opp_hp"] == 0
                elif outcome == "run":
                    rr = battle_run(macros, env)
                    assert rr["attempted_run"] is True and rr["escaped"] is True
                assert not env.in_battle, f"Wild #{idx} did not finish cleanly"

            assert env.pokeballs == 0

            # 2 trainer battles (capture & run filtered out, KO completes cleanly)
            for tidx in range(2):
                env.start_encounter(is_wild=False, outcome="ko")
                st_tr = env.read_state()
                t_tools = {t["name"] for t in filter_battle_tools(play_agent.AGENT_TOOLS, st_tr)}
                assert "throw_pokeball" not in t_tools and "battle_run" not in t_tools
                assert throw_pokeball(macros, env, library=lib)["error_code"] == "TRAINER_BATTLE"
                assert battle_run(macros, env)["error_code"] == "TRAINER_BATTLE"
                assert battle_move(macros, env, 1)["used"] is True
                assert battle_move(macros, env, 1)["opp_hp"] == 0
                assert not env.in_battle
        finally:
            mem.close()
    print("[PASS] Phase 2 hardened battle, capture filtering, dialogue recovery & 10+2 gate tests")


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


def test_border_pingpong_and_door_fade_fixes() -> None:
    import tempfile
    from action_macros import ActionMacros, astar_path
    from library import GameLibrary
    from memory_store import MemoryStore
    from navigator import OverworldNavigator
    from pokemon_pearl_ram import PearlGameState

    lib = GameLibrary()
    with tempfile.TemporaryDirectory() as tmp:
        mem = MemoryStore(Path(tmp) / "mem.sqlite", worker_id="test")
        try:
            mock = FakeMCPClient()

            # 1. _other_border_edges forbids stepping south from Route 202 (343) into Sandgem Town (418)
            class _BorderRAM:
                def __init__(self) -> None:
                    self.x = 184
                    self.y = 831
                    self.map_id = 343

                def read_state(self) -> PearlGameState:
                    return PearlGameState(
                        game_loaded=True,
                        ui_state="overworld",
                        can_move=True,
                        overworld={"map_id": self.map_id, "map_name": "Route 202", "x": self.x, "y": self.y},
                        map_events={"warps": [], "npcs": []},
                    )

            bram = _BorderRAM()
            bmacros = ActionMacros(mock, bram, mem, frame_sleep=0.0)
            nav = OverworldNavigator(bmacros, lib, mem)
            avoid_edges = nav._other_border_edges(343, 3)
            assert (184, 831, "Down") in avoid_edges
            assert (170, 800, "Up") not in avoid_edges

            # Even with (184, 830) blocked directly north, A* must NOT step south across (184, 831, "Down")
            path = astar_path((184, 831), (174, 800), {(184, 830)}, blocked_edges=avoid_edges)
            assert path is not None and path[0] != "Down", f"Path must not step south into 418: {path[:5] if path else None}"

            # _safe_step also refuses to step across a non-target border
            sres, _ = nav._safe_step("Down", set(), set(), turn_num=1, avoid_edges=avoid_edges)
            assert sres["stopped_reason"] == "blocked"

            # 2. _check_warp_transition / enter_building succeeds after 10 polls of cutscene_or_locked
            class _DoorFadeRAM:
                def __init__(self) -> None:
                    self.stepping = False
                    self.polls = 0

                def read_state(self) -> PearlGameState:
                    if not self.stepping:
                        return PearlGameState(
                            game_loaded=True,
                            ui_state="overworld",
                            can_move=True,
                            overworld={"map_id": 418, "map_name": "Sandgem Town", "x": 175, "y": 845},
                            map_events={"warps": [{"x": 175, "y": 845, "dest_map_id": 422, "dest_map_name": "Professor Rowan's Lab"}], "npcs": []},
                        )
                    self.polls += 1
                    if self.polls <= 10:
                        return PearlGameState(
                            game_loaded=True,
                            ui_state="cutscene_or_locked",
                            can_move=False,
                            overworld={"map_id": 418, "map_name": "Sandgem Town", "x": 175, "y": 845},
                        )
                    return PearlGameState(
                        game_loaded=True,
                        ui_state="overworld",
                        can_move=True,
                        overworld={"map_id": 422, "map_name": "Professor Rowan's Lab", "x": 7, "y": 15},
                    )

            dram = _DoorFadeRAM()
            dmacros = ActionMacros(mock, dram, mem, frame_sleep=0.0)

            def _fake_move_steps(*a: Any, **kw: Any) -> dict[str, Any]:
                dram.stepping = True
                return {"steps_completed": 0, "stopped_reason": "ui_changed:cutscene_or_locked"}

            dmacros.move_steps = _fake_move_steps  # type: ignore[method-assign]
            dnav = OverworldNavigator(dmacros, lib, mem)
            res_enter = dnav.enter_building("Professor Rowan's Lab")
            assert res_enter["entered"] is True and res_enter["to_map_id"] == 422, f"Expected entered=True, got {res_enter}"
        finally:
            mem.close()

    print("[PASS] Border ping-pong prevention & 16-poll door-fade warp verification tests")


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


def test_live_land_data_terrain_and_ledge_pathing() -> None:
    import tempfile
    from action_macros import ActionMacros
    from library import GameLibrary
    from memory_store import MemoryStore
    from pokemon_pearl_ram import PearlMemoryProfile, PokemonPearlRAMReader, render_local_ascii_map

    lib = GameLibrary()

    # 1. Synthetic 0x803B (jump-down ledge 'v') + 0x8010 (water) decoding & A* routing around ledge wall
    mcp = FakeMCPClient()
    base = 0x02200000
    prof = PearlMemoryProfile(collision_grid_addr=0x02280000)
    mcp.write_u32(prof.base_ptr_addr, base)
    mcp.write_u16(base + prof.map_id_offset, 343)
    mcp.write_u16(base + prof.x_offset, 188)
    mcp.write_u16(base + prof.y_offset, 824)

    grid = bytearray(2048)
    # Ledge wall along y=823 for x=186..190 (0x803B = 'v'), gap at x=185
    for lx in range(186, 191):
        struct.pack_into("<H", grid, ((823 % 32) * 32 + (lx % 32)) * 2, 0x803B)
    # Water tile at (189, 825) (0x8010)
    struct.pack_into("<H", grid, ((825 % 32) * 32 + (189 % 32)) * 2, 0x8010)
    mcp.write_ram(0x02280000, bytes(grid))

    reader = PokemonPearlRAMReader(mcp, library=lib, profile=prof)
    st = reader.read_state()
    assert [188, 823, "v"] in st.terrain["ledge_tiles"], f"0x803B must decode as ledge 'v', got {st.terrain}"
    assert [188, 823] not in st.terrain["blocked_tiles"], "Ledge must not be duplicated in blocked_tiles"
    assert [189, 825] in st.terrain["water_tiles"], "0x8010 must decode as water"
    ascii_out = render_local_ascii_map(st, radius_x=4, radius_y=2)
    assert "v" in ascii_out and "~" in ascii_out, f"Expected v and ~ in ASCII map:\n{ascii_out}"

    with tempfile.TemporaryDirectory() as tmp:
        mem = MemoryStore(Path(tmp) / "mem.sqlite", worker_id="test")
        try:
            macros = ActionMacros(mcp, reader, mem, frame_sleep=0.0)
            # Verify navigate_to routes West around x=185 instead of trying to step Up into (188, 823)
            moved: list[str] = []

            def _fake_move(direction: str, count: int = 1, run: bool = False, turn_num: int = 0) -> dict[str, Any]:
                dx, dy = {"Up": (0, -1), "Down": (0, 1), "Left": (-1, 0), "Right": (1, 0)}[direction]
                cx = struct.unpack_from("<h", mcp.ram, base - 0x02000000 + prof.x_offset)[0]
                cy = struct.unpack_from("<h", mcp.ram, base - 0x02000000 + prof.y_offset)[0]
                nx, ny = cx + dx, cy + dy
                assert not (ny == 823 and 186 <= nx <= 190 and direction == "Up"), f"Stepped Up into 'v' ledge at ({nx},{ny})!"
                mcp.write_u16(base + prof.x_offset, nx)
                mcp.write_u16(base + prof.y_offset, ny)
                moved.append(direction)
                return {"steps_completed": 1, "stopped_reason": "completed"}

            macros.move_steps = _fake_move  # type: ignore[method-assign]
            nav_res = macros.navigate_to(188, 822, max_steps=15, run=True, turn_num=1)
            assert nav_res["arrived"] is True, f"Expected arrival around ledge wall, got {nav_res}"
            assert "Left" in moved, f"Expected detour Left around ledge, got {moved}"
        finally:
            mem.close()

    # 2. Live 2x2 LandDataManager decoding on bootAfterStarterAndCaptureTutorialSaveState.mln (if present)
    mln_path = Path(__file__).resolve().parents[3] / "bootAfterStarterAndCaptureTutorialSaveState.mln"
    if mln_path.is_file():
        mln = mln_path.read_bytes()
        mcp2 = FakeMCPClient()
        mcp2.ram[:] = mln[0x24 : 0x24 + 0x400000]
        reader2 = PokemonPearlRAMReader(mcp2, library=lib, profile=PearlMemoryProfile())
        st2 = reader2.read_state()
        assert st2.terrain.get("blocked_tiles"), "Expected live blocked_tiles from LandDataManager"
        assert st2.terrain.get("grass_tiles"), "Expected live grass_tiles from LandDataManager"
        assert st2.terrain.get("ledge_tiles"), "Expected live ledge_tiles from LandDataManager"

    print("[PASS] Live LandDataManager 2x2 terrain & one-way ledge pathing tests")


def test_building_pingpong_interact_blacklist_and_lock_ban() -> None:
    from types import SimpleNamespace
    from agents.play_agent import _record_tool_side_effects
    from agents.fast_explorer import FastExplorerWorker
    from core.navigator import resolve_overworld_stuck_call
    from core.watchdog import ProgressWatchdog

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mem = MemoryStore(tmp_path / "mem.sqlite", worker_id="vlm-0")
        lib = GameLibrary()
        mcp = FakeMCPClient()
        ram = PokemonPearlRAMReader(mcp, library=lib, profile=PearlMemoryProfile())
        wd = ProgressWatchdog(mcp, mem, savestate_dir=tmp_path)

        state = SimpleNamespace(
            game_loaded=True,
            ui_state="overworld",
            overworld={"map_id": 422, "map_name": "Rowan's Lab", "x": 7, "y": 14},
            map_events={"warps": [{"x": 7, "y": 15, "dest_map_id": 418, "dest_map_name": "Sandgem Town"}]},
        )

        # 1. interact_target(7, 15) failing twice with no_adjacent_tile blacklists it.
        for t in (1, 2):
            res = {"interacted": False, "target": {"x": 7, "y": 15}, "reason": "no_adjacent_tile"}
            _record_tool_side_effects(
                tname="interact_target", targs={"x": 7, "y": 15}, res=res,
                turn=t, state=state, ram_reader=ram, memory=mem, watchdog=wd,
            )
        assert wd.is_nav_blacklisted("interact_target", "7,15", turn=3)
        rw_name, rw_args, _ = resolve_overworld_stuck_call(
            "interact_target", {"x": 7, "y": 15},
            state=state, memory=mem, watchdog=wd, mcp=mcp, turn=3,
        )
        assert rw_name != "interact_target", f"Expected blacklisted interact_target to be rewritten, got {rw_name}"

        # 2. enter_building ping-pong (418 <-> 422) blacklists enter_building.
        mem.record_action(10, "enter_building", {"building_name": "Professor Rowan's Lab"},
                          '{"entered":true,"from_map_id":418,"to_map_id":422}')
        mem.record_action(11, "enter_building", {"building_name": "exit"},
                          '{"entered":true,"from_map_id":422,"to_map_id":418}')
        res_eb = {
            "entered": True, "building_name": "Professor Rowan's Lab",
            "from_map_id": 418, "to_map_id": 422, "reason": "entered",
        }
        _record_tool_side_effects(
            tname="enter_building", targs={"building_name": "Professor Rowan's Lab"}, res=res_eb,
            turn=12, state=state, ram_reader=ram, memory=mem, watchdog=wd,
        )
        assert "PING-PONG" in str(res_eb.get("warning", ""))
        assert wd.is_nav_blacklisted("enter_building", "Professor Rowan's Lab", turn=13)
        rw_eb, _, _ = resolve_overworld_stuck_call(
            "enter_building", {"building_name": "Professor Rowan's Lab"},
            state=state, memory=mem, watchdog=wd, mcp=mcp, turn=13,
        )
        assert rw_eb != "enter_building", f"Expected blacklisted enter_building to be rewritten, got {rw_eb}"

        # 3. FastExplorerWorker._ban_recent_lock_triggers bans border & 3x3 nav neighborhood.
        macros = ActionMacros(mcp, ram, mem)
        worker = FastExplorerWorker(mcp, ram, macros, lib, mem, wd, rng_seed=42)
        worker._last_border_attempted = (343, 3, 50)
        worker._last_nav_target = (343, 166, 813, 52)
        worker._ban_recent_lock_triggers(60)
        assert worker._failed_borders_until.get((343, 3), 0) > 60
        assert worker._banned_transition_until.get((343, 3), 0) > 60
        assert worker._avoid_nav_until.get((343, 166, 813), 0) > 60
        assert worker._avoid_nav_until.get((343, 165, 812), 0) > 60

    print("[PASS] Building ping-pong, interact_target blacklist & lock trigger ban tests")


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


def main() -> int:
    test_gen4_data_integrity()
    test_ram_reader_and_pkm_decryption()
    test_memory_store_and_library()
    test_action_macros()
    test_watchdog_and_agent_loop()
    test_multi_worker_fast_explorer_and_visualizer()
    test_anti_stagnation_fixes()
    test_game_profiles()
    test_battle_engine()
    test_ram_only_and_switch_macro()
    test_training_exporter()
    test_llm_clients_and_colab_kit()
    test_cutscene_lock_escape()
    test_stale_battle_probe_recovery()
    test_fast_explorer_loop_escapes()
    test_oscillation_npc_cooldown_and_battle_tap_escape()
    test_swarm_diversity_and_border_logging()
    test_bag_pokedex_and_terrain_grid_ram()
    test_play_agent_battle_macros()
    test_swarm_teacher_and_exporter_improvements()
    test_phase1_overworld_and_determinism_fixes()
    test_phase2_battle_catching_town_and_intro()
    test_colab_log_regression_fixes()
    test_pearl_rev5_ram_fixes()
    test_phase1_map_graph_and_open_border_navigation()
    test_phase2_hardened_battle_and_capture()
    test_phase3_swarm_rewards_and_border_crossing()
    test_phase4_decomposition_and_unified_client()
    test_swarm_log_regression_fixes()
    test_border_pingpong_and_door_fade_fixes()
    test_phase5_strategic_state_and_training_readiness()
    test_live_land_data_terrain_and_ledge_pathing()
    test_building_pingpong_interact_blacklist_and_lock_ban()
    test_phase1_prompt_and_tool_schema_fixes()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
