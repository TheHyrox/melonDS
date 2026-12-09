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
        from llm_client import parse_prompt_tool_calls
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


def test_phase3_live_ram_audit_and_dialogue_macros() -> None:
    from pokemon_pearl_ram import PearlGameState
    from state_builder import format_quest_flags

    lib = GameLibrary()
    # 1. Live LandDataManager & key-item audit on bootAfterStarterAndCaptureTutorialSaveState.mln
    mln_path = Path(__file__).resolve().parents[3] / "bootAfterStarterAndCaptureTutorialSaveState.mln"
    if mln_path.is_file():
        mln = mln_path.read_bytes()
        mcp = FakeMCPClient()
        mcp.ram[:] = mln[0x24 : 0x24 + 0x400000]
        prof = PearlMemoryProfile()
        reader = PokemonPearlRAMReader(mcp, library=lib, profile=prof)
        st = reader.read_state()
        assert st.game_loaded and st.overworld["map_id"] == 342
        px, py = int(st.overworld["x"]), int(st.overworld["y"])
        assert (px, py) == (111, 862) and st.overworld["facing"] == "Down"

        blocked = {(int(a), int(b)) for a, b in st.terrain.get("blocked_tiles", [])}
        water = {(int(a), int(b)) for a, b in st.terrain.get("water_tiles", [])}
        assert (px, py) not in blocked and (px, py) not in water
        # Corridor x=110..113 at y=862..863 must be open; tree edges x=109, 114 at y=862 must be blocked
        for cx in range(110, 114):
            assert (cx, 862) not in blocked and (cx, 863) not in blocked, f"Expected corridor tile ({cx},862/863) open"
        assert (109, 862) in blocked and (114, 862) in blocked
        for npc in st.map_events.get("npcs", []):
            assert (int(npc["x"]), int(npc["y"])) not in blocked, f"NPC on blocked tile: {npc}"

        key_names = {e["name"] for e in (st.bag.get("key_items") or []) if int(e.get("qty", 0)) > 0}
        assert "Parcel" in key_names, f"Expected Parcel (item 459) in key_items, got {st.bag.get('key_items')}"
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryStore(Path(td) / "mem.sqlite", worker_id="p3_audit")
            try:
                qflags = format_quest_flags(st, mem)
                assert "Parcel: in_bag" in qflags, f"Unexpected quest flags: {qflags}"
            finally:
                mem.close()

    # 2. Hardened NPC dialogue & Yes/No macros (RAM-verified)
    with tempfile.TemporaryDirectory() as td:
        mem = MemoryStore(Path(td) / "dlg.sqlite", worker_id="p3_dlg")
        try:
            class _SeqRam:
                def __init__(self, states: list[PearlGameState]) -> None:
                    self.states = list(states)
                    self.idx = 0

                def read_state(self) -> PearlGameState:
                    return self.states[min(self.idx, len(self.states) - 1)]

            class _SeqMCP(FakeMCPClient):
                def __init__(self, ram_obj: _SeqRam, advance_on_buttons: bool = True) -> None:
                    super().__init__()
                    self.ram_obj = ram_obj
                    self.advance_on_buttons = advance_on_buttons

                def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
                    res = super().call_tool(name, arguments)
                    if name == "inject_input" and self.advance_on_buttons:
                        self.ram_obj.idx += 1
                    return res

            # 2a. Multi-box NPC dialogue completes on return to overworld
            s_d1 = PearlGameState(game_loaded=True, ui_state="dialogue", can_move=False, dialogue_text="Welcome to Trainers' School!")
            s_d2 = PearlGameState(game_loaded=True, ui_state="dialogue", can_move=False, dialogue_text="Oh! You brought the Parcel!")
            s_ov = PearlGameState(game_loaded=True, ui_state="overworld", can_move=True, dialogue_text="")
            ram1 = _SeqRam([s_d1, s_d2, s_ov])
            mcp1 = _SeqMCP(ram1)
            macros1 = ActionMacros(mcp1, ram1, mem, frame_sleep=0.0)
            adv_ok = macros1.advance_npc_dialogue(max_boxes=8, step_frames=1)
            assert adv_ok["completed"] is True and adv_ok["boxes_advanced"] == 2
            assert len(adv_ok["messages"]) == 2

            # 2b. Multi-box dialogue stops cleanly on Yes/No prompt
            s_yn = PearlGameState(game_loaded=True, ui_state="dialogue", can_move=False, dialogue_text="Do you want the Pokétch? YES / NO")
            ram2 = _SeqRam([s_d1, s_yn])
            mcp2 = _SeqMCP(ram2)
            macros2 = ActionMacros(mcp2, ram2, mem, frame_sleep=0.0)
            adv_choice = macros2.advance_npc_dialogue(max_boxes=8, step_frames=1, stop_on_choice=True)
            assert adv_choice["completed"] is False and adv_choice["stopped_on_choice"] is True
            assert "Pokétch" in adv_choice["choice_prompt"]

            # 2c. Stalled dialogue fails fast with DIALOGUE_STALLED
            ram3 = _SeqRam([s_d1])
            mcp3 = _SeqMCP(ram3, advance_on_buttons=False)
            macros3 = ActionMacros(mcp3, ram3, mem, frame_sleep=0.0)
            adv_stall = macros3.advance_npc_dialogue(max_boxes=8, step_frames=1)
            assert adv_stall["completed"] is False and adv_stall["error_code"] == "DIALOGUE_STALLED"

            # 2d. answer_yes_no("yes") and answer_yes_no("no") verify RAM transition & advance post-text
            s_post = PearlGameState(game_loaded=True, ui_state="dialogue", can_move=False, dialogue_text="Here is your Pokétch!")
            ram4 = _SeqRam([s_yn, s_post, s_ov])
            mcp4 = _SeqMCP(ram4)
            macros4 = ActionMacros(mcp4, ram4, mem, frame_sleep=0.0)
            yn_yes = macros4.answer_yes_no("yes", step_frames=1)
            assert yn_yes["answered"] is True and yn_yes["choice"] == "yes" and yn_yes["post_dialogue_completed"] is True
            inject_btns = [args["buttons"] for nm, args in mcp4.calls if nm == "inject_input"]
            assert inject_btns[0] == ["Up", "A"]

            ram5 = _SeqRam([s_yn, s_ov])
            mcp5 = _SeqMCP(ram5)
            macros5 = ActionMacros(mcp5, ram5, mem, frame_sleep=0.0)
            yn_no = macros5.answer_yes_no("no", step_frames=1)
            assert yn_no["answered"] is True and yn_no["choice"] == "no"
            assert [args["buttons"] for nm, args in mcp5.calls if nm == "inject_input"][0] == ["Down", "A"]

            # 2e. answer_yes_no fails fast in clean overworld or on unresponsive prompt
            ram6 = _SeqRam([s_ov])
            macros6 = ActionMacros(_SeqMCP(ram6), ram6, mem, frame_sleep=0.0)
            assert macros6.answer_yes_no("yes", step_frames=1)["error_code"] == "NOT_IN_PROMPT"

            ram7 = _SeqRam([s_yn])
            macros7 = ActionMacros(_SeqMCP(ram7, advance_on_buttons=False), ram7, mem, frame_sleep=0.0)
            assert macros7.answer_yes_no("yes", step_frames=1)["error_code"] == "PROMPT_DESYNC"
        finally:
            mem.close()

    print("[PASS] Phase 3 live LandDataManager audit & hardened NPC dialogue/Yes-No macro tests")


def main() -> int:
    test_gen4_data_integrity()
    test_ram_reader_and_pkm_decryption()
    test_action_macros()
    test_game_profiles()
    test_bag_pokedex_and_terrain_grid_ram()
    test_phase1_overworld_and_determinism_fixes()
    test_pearl_rev5_ram_fixes()
    test_phase1_map_graph_and_open_border_navigation()
    test_border_pingpong_and_door_fade_fixes()
    test_live_land_data_terrain_and_ledge_pathing()
    test_building_pingpong_interact_blacklist_and_lock_ban()
    test_phase3_live_ram_audit_and_dialogue_macros()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
