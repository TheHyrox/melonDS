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


def main() -> int:
    test_battle_engine()
    test_ram_only_and_switch_macro()
    test_stale_battle_probe_recovery()
    test_play_agent_battle_macros()
    test_phase2_battle_catching_town_and_intro()
    test_phase2_hardened_battle_and_capture()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
