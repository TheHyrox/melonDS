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
from pokemon_pearl_ram import PearlGameState, PearlMemoryProfile, PokemonPearlRAMReader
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

    def _record_map_discoveries(self, state: PearlGameState) -> None:
        if not state.game_loaded:
            return
        map_id = int(state.overworld["map_id"])
        map_name = state.overworld.get("map_name", f"Map#{map_id}")
        for w in state.map_events.get("warps") or []:
            key = (map_id, int(w["x"]), int(w["y"]), int(w["dest_map_id"]))
            if key not in self._recorded_warps:
                self._recorded_warps.add(key)
                self.memory.add_knowledge(
                    topic="warp",
                    fact=f"In {map_name} (Map {map_id}), warp at ({w['x']},{w['y']}) leads to {w['dest_map_name']} (Map {w['dest_map_id']}).",
                    map_id=map_id,
                    source=f"worker:{self.memory.worker_id}",
                )

    def _step_battle(self, state: PearlGameState) -> str:
        opp = (state.battle or {}).get("opponent")
        if opp and state.party:
            lead = state.party[0]
            opp_mon = self.library.get_pokemon(opp["species_id"])
            if opp_mon:
                best_move = None
                best_mult = -1.0
                for mv in lead.get("moves", []):
                    if mv.get("pp", 0) <= 0:
                        continue
                    mtype = mv.get("type", "Unknown")
                    if self.library.canonical_type(mtype) is None:
                        continue
                    eff = self.library.type_effectiveness(mtype, opp_mon["types"])
                    if eff["multiplier"] > best_mult:
                        best_mult = eff["multiplier"]
                        best_move = (mv, eff)
                if best_move is not None:
                    mv, eff = best_move
                    key = (mv["type"], opp_mon["name"])
                    if key not in self._recorded_matchups and eff["multiplier"] != 1.0:
                        self._recorded_matchups.add(key)
                        self.memory.add_knowledge(
                            topic="battle",
                            fact=f"{mv['type']} moves deal {eff['multiplier']}x to {opp_mon['name']} ({'/'.join(opp_mon['types'])}).",
                            source=f"worker:{self.memory.worker_id}",
                        )
        res = self.macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=4)
        return f"battle_press:{res['pressed']}"

    def step(self, turn: int) -> dict[str, Any]:
        """Execute one fast exploration/battle step and return telemetry."""
        state = self.ram.read_state()
        tick = self.watchdog.on_turn(turn, state)
        self._record_map_discoveries(state)

        if not state.game_loaded or state.ui_state in ("title_or_intro", "dialogue", "menu"):
            res = self.macros.press_sequence(["A"], hold_frames=4, delay_frames=4)
            outcome = f"press_A:{res}"
            action_name = "press_sequence"
        elif state.ui_state == "battle":
            outcome = self._step_battle(state)
            action_name = "battle_step"
        else:
            map_id = int(state.overworld["map_id"])
            px = int(state.overworld["x"])
            py = int(state.overworld["y"])
            visited = self.memory.get_visited_tiles(map_id)
            blocked = self.memory.get_blocked_tiles(map_id)

            target: tuple[int, int] | None = None
            for w in state.map_events.get("warps") or []:
                wpos = (int(w["x"]), int(w["y"]))
                if wpos not in visited and wpos not in blocked:
                    target = wpos
                    break

            if target is None:
                target = _find_nearest_frontier((px, py), visited, blocked)

            if target is not None and tick.turns_since_progress < 15:
                warp_coords = {(int(w["x"]), int(w["y"])) for w in (state.map_events.get("warps") or [])}
                if target in warp_coords:
                    res = self.macros.enter_warp(target[0], target[1], max_steps=12, turn_num=turn)
                    action_name = "enter_warp"
                    outcome = f"warp({target[0]},{target[1]})->{res.get('to_map_name') or res.get('reason')}"
                else:
                    res = self.macros.navigate_to(target[0], target[1], max_steps=8, run=True, turn_num=turn)
                    action_name = "navigate_to"
                    outcome = f"nav({target[0]},{target[1]})->{res['reason']}"
            else:
                d = self.rng.choice(["Up", "Down", "Left", "Right"])
                res = self.macros.move_steps(d, count=3, run=True, turn_num=turn)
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
