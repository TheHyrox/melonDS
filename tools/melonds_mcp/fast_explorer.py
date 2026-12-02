#!/usr/bin/env python3
"""
Fast non-LLM heuristic/RL explorer worker for Pokémon Pearl.

Runs in fast-forward mode alongside (or independently of) the VLM brain,
exploring overworld tiles/warps, resolving battles using the Gen 4 Type Chart,
and writing discovered warps, blocked tiles, and battle facts into the shared
SQLite Knowledge Base.
"""

from __future__ import annotations

import argparse
import os
import random
import signal
import sys
from collections import deque
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from action_macros import VALID_DIRECTIONS, ActionMacros
from library import GameLibrary
from memory_store import MemoryStore
from ollama_agent import MCPStdioClient
from pokemon_pearl_ram import (
    PearlGameState,
    PearlMemoryProfile,
    PokemonPearlRAMReader,
    log_dialogue_if_present,
)
from watchdog import ProgressWatchdog

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[2] / "reports" / "pearl_agent"


def _find_nearest_frontier(
    start: tuple[int, int],
    visited: set[tuple[int, int]],
    blocked: set[tuple[int, int]],
    max_radius: int = 18,
) -> tuple[int, int] | None:
    """BFS for the closest unvisited, non-blocked tile."""
    q: deque[tuple[int, int]] = deque([start])
    seen = {start}
    while q:
        cx, cy = q.popleft()
        if (cx, cy) != start and (cx, cy) not in visited and (cx, cy) not in blocked:
            return (cx, cy)
        for dx, dy in VALID_DIRECTIONS.values():
            nx, ny = cx + dx, cy + dy
            if (nx, ny) in seen or (nx, ny) in blocked:
                continue
            if abs(nx - start[0]) > max_radius or abs(ny - start[1]) > max_radius:
                continue
            seen.add((nx, ny))
            q.append((nx, ny))
    return None


class FastExplorerWorker:
    """High-speed RAM-driven explorer that feeds discoveries into shared MemoryStore."""

    def __init__(
        self,
        mcp_client: Any,
        ram_reader: PokemonPearlRAMReader,
        macros: ActionMacros,
        library: GameLibrary,
        memory: MemoryStore,
        watchdog: ProgressWatchdog,
        rng_seed: int | None = None,
    ) -> None:
        self.mcp = mcp_client
        self.ram = ram_reader
        self.macros = macros
        self.library = library
        self.memory = memory
        self.watchdog = watchdog
        self.rng = random.Random(rng_seed)
        self._recorded_warps: set[tuple[int, int, int, int]] = set()
        self._recorded_matchups: set[tuple[str, str]] = set()
        self._failed_warps_until: dict[tuple[int, int, int], int] = {}
        self._npc_cooldown_until: dict[tuple[int, int], int] = {}
        self._prev_stable_map_id: int | None = None
        self._battle_turns: int = 0
        self._battle_stagnant_turns: int = 0
        self._battle_last_opp_hp: int | None = None

    def _record_map_discoveries(self, state: PearlGameState) -> None:
        if not state.game_loaded:
            self._prev_stable_map_id = None
            return
        map_id = int(state.overworld["map_id"])
        if map_id != self._prev_stable_map_id:
            # Wait 1 turn after a map transition so map_events finishes loading in RAM.
            self._prev_stable_map_id = map_id
            return
        map_name = state.overworld.get("map_name", f"Map#{map_id}")
        for w in state.map_events.get("warps") or []:
            dest_id = int(w["dest_map_id"])
            if dest_id == map_id:
                continue
            key = (map_id, int(w["x"]), int(w["y"]), dest_id)
            if key not in self._recorded_warps:
                self._recorded_warps.add(key)
                self.memory.add_knowledge(
                    topic="warp",
                    fact=f"In {map_name} (Map {map_id}), warp at ({w['x']},{w['y']}) leads to {w['dest_map_name']} (Map {dest_id}).",
                    map_id=map_id,
                    source=f"worker:{self.memory.worker_id}",
                )

    def _step_battle(self, state: PearlGameState) -> str:
        self._battle_turns += 1
        opp = (state.battle or {}).get("opponent")
        opp_hp = int(opp["hp"]) if (opp and "hp" in opp) else None
        if opp_hp is not None and opp_hp == self._battle_last_opp_hp:
            self._battle_stagnant_turns += 1
        elif opp_hp is None:
            self._battle_stagnant_turns += 1
        else:
            self._battle_stagnant_turns = 0
        self._battle_last_opp_hp = opp_hp

        if self._battle_turns > 45 and self._battle_stagnant_turns >= 30:
            sdir = getattr(self.watchdog, "savestate_dir", None)
            if sdir and Path(sdir).is_dir():
                rings = sorted(Path(sdir).glob("ring_*.ml1"), key=lambda p: p.stat().st_mtime, reverse=True)
                for ring_path in rings:
                    try:
                        res = self.mcp.call_tool("load_state", {"path": str(ring_path)})
                        if not res.get("isError"):
                            self._battle_turns = 0
                            self._battle_stagnant_turns = 0
                            self._battle_last_opp_hp = None
                            return f"battle_rollback:{ring_path.name}"
                    except Exception:
                        continue

        bmoves = (state.battle or {}).get("moves") or []
        best_mv = None
        best_score = 0.0
        for mv in bmoves:
            if mv.get("pp", 0) <= 0:
                continue
            if mv.get("category") == "Status":
                continue
            power = int(mv.get("power", 0))
            eff_power = power if power > 0 else 30
            score = eff_power * float(mv.get("multiplier", 1.0))
            if score > best_score:
                best_score = score
                best_mv = mv

        if self._battle_turns > 10 or best_mv is None:
            # Back out of any sub-screen (e.g. Party/Bag/Switch) before attempting RUN or FIGHT.
            if (self._battle_turns % 4) == 1:
                self.macros.tap_screen(236, 172, hold_frames=6)
                self.macros._sleep_frames(15)
                self.macros.press_sequence(["B", "B"], hold_frames=4, delay_frames=6)
                self.macros._sleep_frames(15)

            # If RUN has failed repeatedly (e.g., trainer battle or un-escapable state) and we have an attack move, fight instead.
            if self._battle_turns > 15 and best_mv is not None and (self._battle_turns % 3) == 0:
                self.macros.tap_screen(128, 96, hold_frames=6)
                self.macros._sleep_frames(25)
                self.macros.tap_screen(int(best_mv["touch_x"]), int(best_mv["touch_y"]), hold_frames=6)
                self.macros._sleep_frames(15)
                self.macros.press_sequence(["A"], hold_frames=4, delay_frames=4)
                return f"battle_recover_move:{best_mv['name']}(t={self._battle_turns})"

            # Escape prolonged or zero-PP wild battles via RUN (210, 160)
            self.macros.tap_screen(210, 160, hold_frames=6)
            self.macros._sleep_frames(20)
            self.macros.press_sequence(["A"], hold_frames=4, delay_frames=4)
            return f"battle_run(t={self._battle_turns})"

        if opp and float(best_mv.get("multiplier", 1.0)) != 1.0:
            key = (best_mv["type"], opp["species"])
            if key not in self._recorded_matchups:
                self._recorded_matchups.add(key)
                self.memory.add_knowledge(
                    topic="battle",
                    fact=f"{best_mv['type']} moves deal {best_mv['multiplier']}x to {opp['species']}.",
                    source=f"worker:{self.memory.worker_id}",
                )

        # Tap FIGHT (128, 96), wait 25 frames for move menu animation, tap best move slot, advance text
        self.macros.tap_screen(128, 96, hold_frames=6)
        self.macros._sleep_frames(25)
        self.macros.tap_screen(int(best_mv["touch_x"]), int(best_mv["touch_y"]), hold_frames=6)
        self.macros._sleep_frames(15)
        self.macros.press_sequence(["A"], hold_frames=4, delay_frames=4)
        return f"battle_move:{best_mv['name']}({best_mv.get('effectiveness', '1x')})"

    def _try_talk_to_npc(
        self,
        state: PearlGameState,
        turn: int,
        blocked: set[tuple[int, int]],
    ) -> tuple[bool, str]:
        map_id = int(state.overworld["map_id"])
        px, py = int(state.overworld["x"]), int(state.overworld["y"])
        npcs = state.map_events.get("npcs") or []
        opposite = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}

        for npc in npcs:
            nid = int(npc["id"])
            if turn < self._npc_cooldown_until.get((map_id, nid), 0):
                continue
            nx, ny = int(npc["x"]), int(npc["y"])

            # Check if already adjacent, else pick a non-blocked adjacent tile
            adj_candidates: list[tuple[int, int, str]] = []
            for dname, (dx, dy) in VALID_DIRECTIONS.items():
                ax, ay = nx + dx, ny + dy
                if (ax, ay) == (px, py):
                    adj_candidates.insert(0, (ax, ay, opposite[dname]))
                    break
                if (ax, ay) not in blocked:
                    adj_candidates.append((ax, ay, opposite[dname]))

            if not adj_candidates:
                self._npc_cooldown_until[(map_id, nid)] = turn + 15
                continue

            ax, ay, face_dir = adj_candidates[0]
            if (ax, ay) != (px, py):
                nav = self.macros.navigate_to(ax, ay, max_steps=12, run=False, turn_num=turn)
                if not nav.get("arrived"):
                    self._npc_cooldown_until[(map_id, nid)] = turn + 15
                    continue

            self._npc_cooldown_until[(map_id, nid)] = turn + 30
            self.macros.press_sequence([face_dir, "A", "A", "A"], hold_frames=4, delay_frames=6)
            after = self.ram.read_state()
            if after.game_loaded and after.story_flags_count > state.story_flags_count:
                self.memory.add_knowledge(
                    topic="story",
                    fact=f"Talked to NPC #{nid} in {state.overworld.get('map_name')} (Map {map_id}) @ ({nx},{ny}) and advanced story flags.",
                    map_id=map_id,
                    source=f"worker:{self.memory.worker_id}",
                )
            return True, f"talk_npc(#{nid}@{nx},{ny})"
        return False, ""

    def step(self, turn: int) -> dict[str, Any]:
        """Execute one fast exploration/battle step and return telemetry."""
        state = self.ram.read_state()
        tick = self.watchdog.on_turn(turn, state)
        self._record_map_discoveries(state)
        log_dialogue_if_present(state, self.memory, turn)

        if state.ui_state == "battle":
            outcome = self._step_battle(state)
            action_name = "battle_step"
        elif not state.game_loaded or not state.can_move or state.ui_state in ("title_or_intro", "dialogue", "menu", "cutscene_or_locked"):
            self._battle_turns = 0
            res = self.macros.press_sequence(["A"], hold_frames=4, delay_frames=4)
            outcome = f"press_A:{res}"
            action_name = "press_sequence"
        else:
            self._battle_turns = 0
            map_id = int(state.overworld["map_id"])
            px = int(state.overworld["x"])
            py = int(state.overworld["y"])
            visited = self.memory.get_visited_tiles(map_id)
            visited_maps = self.memory.get_visited_maps()
            blocked = self.memory.get_blocked_tiles(map_id)
            warps = state.map_events.get("warps") or []

            warp_target: tuple[int, int] | None = None
            # 1. Highest priority: enter any warp leading to an unvisited map (unless on cooldown)!
            for w in warps:
                wpos = (int(w["x"]), int(w["y"]))
                cooldown = self._failed_warps_until.get((map_id, wpos[0], wpos[1]), 0)
                if int(w["dest_map_id"]) not in visited_maps and wpos not in blocked and turn >= cooldown:
                    warp_target = wpos
                    break

            # 2. Anti-loop escape: only warp out if inside a small/indoor room (< 100 visited tiles)
            #    so we don't warp back indoors when exploring an outdoor town/route!
            if warp_target is None and tick.turns_since_progress >= 8 and warps and len(visited) < 100:
                candidates = [
                    (int(w["x"]), int(w["y"]))
                    for w in warps
                    if (int(w["x"]), int(w["y"])) not in blocked
                    and turn >= self._failed_warps_until.get((map_id, int(w["x"]), int(w["y"])), 0)
                ]
                if candidates:
                    warp_target = self.rng.choice(candidates)

            executed = False
            if warp_target is not None:
                res = self.macros.enter_warp(warp_target[0], warp_target[1], max_steps=16, turn_num=turn)
                action_name = "enter_warp"
                outcome = f"warp({warp_target[0]},{warp_target[1]})->{res.get('to_map_name') or res.get('reason')}"
                if res.get("warped"):
                    executed = True
                else:
                    self._failed_warps_until[(map_id, warp_target[0], warp_target[1])] = turn + 10

            if not executed:
                talked, talk_out = self._try_talk_to_npc(state, turn, blocked)
                if talked:
                    action_name = "talk_npc"
                    outcome = talk_out
                    executed = True

            if not executed:
                target = _find_nearest_frontier((px, py), visited, blocked)
                if target is not None and tick.turns_since_progress < 15:
                    res = self.macros.navigate_to(target[0], target[1], max_steps=8, run=True, turn_num=turn)
                    action_name = "navigate_to"
                    outcome = f"nav({target[0]},{target[1]})->{res['reason']}"
                    if res.get("reason") != "no_path_found":
                        executed = True

            if not executed:
                # On large outdoor maps (e.g. Twinleaf Town), bias roaming North/Up to push toward Route 201!
                if len(visited) >= 100:
                    d = self.rng.choice(["Up", "Up", "Left", "Right", "Down"])
                else:
                    d = self.rng.choice(["Up", "Down", "Left", "Right"])
                res = self.macros.move_steps(d, count=4, run=True, turn_num=turn)
                action_name = "move_steps"
                outcome = f"roam({d})->{res['stopped_reason']}"

        cur_map = state.overworld.get("map_id") if state.game_loaded else None
        cur_x = state.overworld.get("x") if state.game_loaded else None
        cur_y = state.overworld.get("y") if state.game_loaded else None
        self.memory.record_action(turn, action_name, {}, outcome)
        self.memory.record_turn(
            turn=turn,
            map_id=cur_map,
            x=cur_x,
            y=cur_y,
            ui_state=state.ui_state,
            progress_score=tick.progress_score,
            action_name=action_name,
            action_args={},
            outcome=outcome,
        )
        return {
            "turn": turn,
            "worker_id": self.memory.worker_id,
            "ui_state": state.ui_state,
            "progress_score": tick.progress_score,
            "outcome": outcome,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast non-LLM RL/heuristic explorer worker for Pokémon Pearl.")
    parser.add_argument("--mcp-host", default=os.environ.get("MELONDS_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--mcp-port", type=int, default=7879)
    parser.add_argument("--worker-id", default="fast-1")
    parser.add_argument("--memory-db", default=str(DEFAULT_STATE_DIR / "agent_memory.sqlite"))
    parser.add_argument("--savestate-dir", default=str(DEFAULT_STATE_DIR / "savestates_fast"))
    parser.add_argument("--max-steps", type=int, default=0, help="0 = run indefinitely.")
    parser.add_argument("--no-fast-forward", action="store_true")
    parser.add_argument("--profile", help="Optional JSON file overriding PearlMemoryProfile offsets.")
    args = parser.parse_args()

    stop_requested = False

    def _handle_sig(_s: int, _f: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    memory = MemoryStore(args.memory_db, worker_id=args.worker_id)
    library = GameLibrary(memory_store=memory)
    profile = PearlMemoryProfile.from_json(args.profile) if args.profile else PearlMemoryProfile()
    mcp = MCPStdioClient(args.mcp_host, args.mcp_port)
    try:
        mcp.start()
        if not args.no_fast_forward:
            try:
                mcp.call_tool("set_speed", {"fast_forward": True, "limit_fps": False})
            except Exception:
                pass
        reader = PokemonPearlRAMReader(mcp, library=library, profile=profile)
        macros = ActionMacros(mcp, reader, memory, frame_sleep=0.004 if not args.no_fast_forward else 1.0 / 60.0)
        watchdog = ProgressWatchdog(mcp, memory, savestate_dir=args.savestate_dir)
        worker = FastExplorerWorker(mcp, reader, macros, library, memory, watchdog)

        turn = 1
        while not stop_requested:
            if args.max_steps > 0 and turn > args.max_steps:
                break
            info = worker.step(turn)
            print(f"[{args.worker_id} T{info['turn']}] ui={info['ui_state']} score={info['progress_score']} -> {info['outcome']}")
            turn += 1
        memory.export_markdown()
        return 0
    finally:
        memory.export_markdown()
        memory.close()
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
