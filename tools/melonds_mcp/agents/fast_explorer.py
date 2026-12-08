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

_MCP_ROOT = Path(__file__).resolve().parents[1]
for _p in (_MCP_ROOT, _MCP_ROOT / "core", _MCP_ROOT / "ui", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from action_macros import VALID_DIRECTIONS, ActionMacros
from battle_controller import battle_move as ctrl_battle_move, battle_run as ctrl_battle_run
from battle_engine import BattleAnalyzer
from game_profiles import detect_profile_from_ram, get_profile
from library import GameLibrary
from map_tiers import map_tier, rank_open_borders
from memory_store import MemoryStore
from navigator import OverworldNavigator
from llm_client import MCPStdioClient
from pokemon_pearl_ram import (
    PearlGameState,
    PearlMemoryProfile,
    PokemonPearlRAMReader,
    log_dialogue_if_present,
)
from watchdog import ProgressWatchdog

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[3] / "reports" / "pearl_agent"


def _find_nearest_frontier(
    start: tuple[int, int],
    visited: set[tuple[int, int]],
    blocked: set[tuple[int, int]],
    max_radius: int = 18,
    avoid: set[tuple[int, int]] | None = None,
    dir_order: tuple[str, ...] | None = None,
    heading: tuple[int, int] | None = None,
    slack: int = 4,
) -> tuple[int, int] | None:
    """BFS for the closest unvisited, non-blocked tile.

    With `heading`, every frontier tile within `slack` extra BFS steps of the nearest one is a
    candidate and the one pointing most along `heading` wins, so workers sharing a map fan out
    in different directions instead of all walking to the same tile.
    """
    avoid_set = avoid or set()
    order = dir_order or tuple(VALID_DIRECTIONS.keys())
    deltas = [VALID_DIRECTIONS[d] for d in order if d in VALID_DIRECTIONS]
    q: deque[tuple[int, int, int]] = deque([(start[0], start[1], 0)])
    seen = {start}
    indoor = start[0] < 64 and start[1] < 64
    best_dist: int | None = None
    candidates: list[tuple[int, int, int]] = []
    while q:
        cx, cy, dist = q.popleft()
        if best_dist is not None and dist > best_dist + slack:
            break
        if (cx, cy) != start and (cx, cy) not in visited and (cx, cy) not in blocked and (cx, cy) not in avoid_set:
            if heading is None:
                return (cx, cy)
            if best_dist is None:
                best_dist = dist
            candidates.append((cx, cy, dist))
        for dx, dy in deltas:
            nx, ny = cx + dx, cy + dy
            if indoor and (nx < 0 or ny < 0):
                continue
            if (nx, ny) in seen or (nx, ny) in blocked:
                continue
            if abs(nx - start[0]) > max_radius or abs(ny - start[1]) > max_radius:
                continue
            seen.add((nx, ny))
            q.append((nx, ny, dist + 1))
    if not candidates:
        return None
    hx, hy = heading

    def _score(c: tuple[int, int, int]) -> float:
        return (c[0] - start[0]) * hx + (c[1] - start[1]) * hy - 0.5 * c[2]

    best = max(candidates, key=_score)
    return (best[0], best[1])


def _map_name(map_id: int) -> str:
    try:
        from map_tiers import _names

        return _names().get(int(map_id), "")
    except Exception:
        return ""


def _dest_already_visited(dest_id: int, visited_maps: set[int]) -> bool:
    """True if `dest_id` or any visited map with the same name was visited.

    Warp tables often point at a header map id (e.g. Route 201 = 301) while the player actually
    lands in the seamless overworld id (Route 201 = 342). Without name matching the warp looks
    "unvisited" forever and gets top priority every turn.
    """
    if dest_id in visited_maps:
        return True
    name = _map_name(dest_id)
    return bool(name) and any(_map_name(m) == name for m in visited_maps)


def _worker_exploration_profile(worker_id: str) -> tuple[int, tuple[str, ...], list[str]]:
    """Return (seed, bfs_dir_order, roam_choices) diversified by worker ID."""
    digits = "".join(ch for ch in worker_id if ch.isdigit())
    slot = int(digits) % 3 if digits else (sum(ord(c) for c in worker_id) % 3)
    if slot == 1:
        # fast-1: East/North bias (pushes across outdoor routes)
        return 101, ("Right", "Up", "Down", "Left"), ["Right", "Right", "Up", "Up", "Down", "Left"]
    if slot == 2:
        # fast-2: South/West bias (explores towns & side paths)
        return 202, ("Left", "Down", "Up", "Right"), ["Left", "Left", "Down", "Down", "Up", "Right"]
    # fast-3 / default: North/Left/Right balanced
    return 303, ("Up", "Left", "Right", "Down"), ["Up", "Up", "Right", "Left", "Down"]


def _worker_role(worker_id: str) -> str:
    """Assign a distinct swarm role per worker ID."""
    digits = "".join(ch for ch in worker_id if ch.isdigit())
    slot = int(digits) % 3 if digits else (sum(ord(c) for c in worker_id) % 3)
    if slot == 1:
        return "warp_hunter"
    if slot == 2:
        return "frontier_explorer"
    return "story_follower"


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
        self.navigator = OverworldNavigator(macros, library, memory) if macros is not None else None
        wid = getattr(memory, "worker_id", "default")
        default_seed, self._dir_order, self._roam_bias = _worker_exploration_profile(wid)
        self._role = _worker_role(wid)
        self.rng = random.Random(default_seed if rng_seed is None else rng_seed)
        self._recorded_warps: set[tuple[int, int, int, int]] = set()
        self._recorded_borders: set[tuple[int, int]] = set()
        self._recorded_matchups: set[tuple[str, str]] = set()
        self._failed_warps_until: dict[tuple[int, int, int], int] = {}
        self._failed_borders_until: dict[tuple[int, int], int] = {}
        self._avoid_nav_until: dict[tuple[int, int, int], int] = {}
        self._npc_cooldown_until: dict[tuple[int, int], int] = {}
        self._npc_no_progress_count: dict[tuple[int, int], int] = {}
        self._prev_stable_map_id: int | None = None
        self._last_overworld_map_id: int | None = None
        self._oob_limits: dict[int, list[tuple[str, int, int]]] = {}
        self._last_warp_from_map: int | None = None
        self._last_warp_turn: int = -1000
        self._locked_turns: int = 0
        self._battle_turns: int = 0
        self._battle_stagnant_turns: int = 0
        self._battle_last_opp_hp: int | None = None
        self._battle_overworld_pos: tuple[int, int, int] | None = None
        self._stale_battle_detected: bool = False
        self._run_attempts: int = 0
        self._switch_attempts: int = 0
        self._last_rollback_turn: int = -1000
        self._rollback_count: int = 0
        self._last_rollback_ring_name: str | None = None
        self._consec_rollbacks_no_progress: int = 0
        self._last_rollback_best_score: float = -1.0
        self._post_rollback_roam_turns: int = 0
        self._overworld_blocked_streak: int = 0
        self._last_overworld_pos: tuple[int, int, int] | None = None
        self._last_npc_talked: tuple[int, int, int] | None = None
        self._last_border_attempted: tuple[int, int, int] | None = None
        self._last_nav_target: tuple[int, int, int, int] | None = None
        self._border_fail_counts: dict[tuple[int, int], int] = {}
        self._heading: tuple[int, int] = VALID_DIRECTIONS[self._dir_order[0]]
        # Cycle detection: recent per-turn map ids, banned (from_map, to_map) transitions and the
        # frontier targets that triggered each crossing (so nav can steer clear of banned borders).
        self._map_history: deque[int] = deque(maxlen=30)
        self._banned_transition_until: dict[tuple[int, int], int] = {}
        self._crossing_targets: dict[tuple[int, int], set[tuple[int, int]]] = {}
        self._warp_arrivals: dict[int, int] = {}
        self._recent_action_outcomes: deque[tuple[int, str, str]] = deque(maxlen=10)
        self._banned_action_until: dict[tuple[int, str, str], int] = {}

    def _record_map_discoveries(self, state: PearlGameState) -> None:
        if not state.game_loaded or state.ui_state != "overworld" or "map_id" not in state.overworld:
            self._prev_stable_map_id = None
            return
        map_id = int(state.overworld["map_id"])
        if map_id != self._prev_stable_map_id:
            # Wait 1 turn after a map transition so map_events finishes loading in RAM.
            self._prev_stable_map_id = map_id
            return
        px = state.overworld.get("x")
        py = state.overworld.get("y")
        map_name = state.overworld.get("map_name", f"Map#{map_id}")
        for w in state.map_events.get("warps") or []:
            dest_id = int(w["dest_map_id"])
            if dest_id == map_id:
                continue
            wx, wy = int(w["x"]), int(w["y"])
            if px is not None and py is not None and (abs(wx - int(px)) + abs(wy - int(py)) > 80):
                # Reject stale map_events coordinates left over from a previous map.
                continue
            key = (map_id, wx, wy, dest_id)
            if key not in self._recorded_warps:
                self._recorded_warps.add(key)
                self.memory.add_knowledge(
                    topic="warp",
                    fact=f"In {map_name} (Map {map_id}), warp at ({wx},{wy}) leads to {w['dest_map_name']} (Map {dest_id}).",
                    map_id=map_id,
                    source=f"worker:{self.memory.worker_id}",
                )

    def _try_ring_rollback(
        self,
        turn: int,
        *,
        stagnant_turns: int,
        min_cooldown: int = 80,
        prefix: str = "rollback",
    ) -> str | None:
        """Load Go-Explore best_checkpoint.ml1 (if ahead) or an older ring savestate if cooldown allows."""
        if (turn - self._last_rollback_turn) < min_cooldown:
            return None
        # Go-Explore: if the swarm has a shared best_checkpoint.ml1 with a higher score, jump there first.
        cdir = getattr(self.watchdog, "_checkpoint_dir", None)
        if cdir and Path(cdir).is_dir():
            best_ckpt = Path(cdir) / "best_checkpoint.ml1"
            best_meta = Path(cdir) / "best_checkpoint.json"
            if best_ckpt.is_file() and best_ckpt.stat().st_size > 0:
                ckpt_score = -1.0
                if best_meta.is_file():
                    try:
                        import json as _json
                        ckpt_score = float(_json.loads(best_meta.read_text(encoding="utf-8")).get("best_score", -1.0))
                    except Exception:
                        pass
                cur_best = float(getattr(self.watchdog, "best_score", 0.0))
                if ckpt_score > cur_best or (self._rollback_count % 2 == 1):
                    try:
                        res = self.mcp.call_tool("load_state", {"path": str(best_ckpt)})
                        if not res.get("isError"):
                            self._last_rollback_turn = turn
                            self._rollback_count += 1
                            self._post_rollback_roam_turns = 15
                            if hasattr(self.watchdog, "on_rollback"):
                                self.watchdog.on_rollback()
                            return f"{prefix}:best_checkpoint.ml1"
                    except Exception:
                        pass
        sdir = getattr(self.watchdog, "savestate_dir", None)
        if not sdir or not Path(sdir).is_dir():
            return None
        rings = sorted(Path(sdir).glob("ring_*.ml1"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not rings:
            return None
        cur_best = float(getattr(self.watchdog, "best_score", 0.0))
        if cur_best > self._last_rollback_best_score:
            self._consec_rollbacks_no_progress = 0
        # Never permanently disable rollback: after a longer stagnation cooldown, reset and retry rings.
        if self._consec_rollbacks_no_progress >= len(rings):
            if stagnant_turns >= 60 and (turn - self._last_rollback_turn) >= (min_cooldown * 2):
                self._consec_rollbacks_no_progress = 0
            else:
                return None
        start_idx = self._rollback_count % len(rings)
        ordered_rings = rings[start_idx:] + rings[:start_idx]
        if len(ordered_rings) > 1 and ordered_rings[0].name == self._last_rollback_ring_name:
            ordered_rings = ordered_rings[1:] + ordered_rings[:1]
        for ring_path in ordered_rings:
            try:
                res = self.mcp.call_tool("load_state", {"path": str(ring_path)})
                if not res.get("isError"):
                    self._last_rollback_turn = turn
                    self._rollback_count += 1
                    self._last_rollback_ring_name = ring_path.name
                    self._consec_rollbacks_no_progress += 1
                    self._last_rollback_best_score = cur_best
                    self._post_rollback_roam_turns = 15
                    if hasattr(self.watchdog, "on_rollback"):
                        self.watchdog.on_rollback()
                    return f"{prefix}:{ring_path.name}"
            except Exception:
                continue
        return None

    def _step_battle(self, state: PearlGameState, turn: int = 0) -> str:
        self._battle_turns += 1
        opp = (state.battle or {}).get("opponent")
        opp_hp = int(opp["hp"]) if (opp and "hp" in opp) else None
        # Treat None and 0 uniformly as "no active opponent HP" so flickering between None and 0 never resets stagnation.
        if opp_hp is None or opp_hp == 0:
            self._battle_stagnant_turns += 1
        elif opp_hp == self._battle_last_opp_hp:
            self._battle_stagnant_turns += 1
        else:
            self._battle_stagnant_turns = 0
        self._battle_last_opp_hp = opp_hp

        # Guard against infinite savestate-rollback loops: roll back before any early return
        # (including opp_hp is None/0, so post-battle move-learn/victory loops also recover).
        if self._battle_turns > 45 and self._battle_stagnant_turns >= 30:
            rb = self._try_ring_rollback(
                turn,
                stagnant_turns=self._battle_stagnant_turns,
                min_cooldown=80,
                prefix="battle_rollback",
            )
            if rb is not None:
                self._battle_turns = 0
                self._battle_stagnant_turns = 0
                self._battle_last_opp_hp = None
                self._run_attempts = 0
                return rb

        # If opponent is already fainted or battle is in intro/victory dialogue, advance text instead of tapping FIGHT/RUN.
        if opp_hp is None or opp_hp == 0:
            if state.game_loaded and "map_id" in state.overworld and "x" in state.overworld and "y" in state.overworld:
                cur_pos = (int(state.overworld["map_id"]), int(state.overworld["x"]), int(state.overworld["y"]))
                if self._battle_overworld_pos is None:
                    self._battle_overworld_pos = cur_pos
                if cur_pos != self._battle_overworld_pos and self._battle_turns >= 2:
                    # Overworld coordinates moved while ui_state stayed "battle" -> stale in_battle RAM flag.
                    self._stale_battle_detected = True
                    self.ram._stale_battle_override = True
                    return "stale_battle_overworld"
            party = getattr(state, "party", None) or []
            if (
                self._battle_stagnant_turns >= 4
                and len(party) > 1
                and int(party[0].get("hp", 1)) == 0
                and any(int(p.get("hp", 0)) > 0 for p in party[1:])
            ):
                # Lead fainted on forced switch screen: tap second/third party slot or press Down + A.
                slot_coords = [(192, 56), (64, 104), (192, 104), (64, 152), (192, 152)]
                alive_idx = next((i for i, p in enumerate(party[1:]) if int(p.get("hp", 0)) > 0), 0)
                tx, ty = slot_coords[min(alive_idx, len(slot_coords) - 1)]
                self.macros.tap_screen(tx, ty, hold_frames=6)
                self.macros._sleep_frames(10)
                self.macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=6)
                return f"battle_switch_fainted(t={self._battle_turns})"
            if self._battle_stagnant_turns >= 12 and (self._battle_stagnant_turns % 6) == 0:
                # Probe whether the emulator is actually in the overworld with a stale in_battle RAM flag.
                if state.game_loaded and "map_id" in state.overworld and "x" in state.overworld and "y" in state.overworld:
                    try:
                        self.mcp.call_tool("inject_input", {"buttons": ["Down"], "mode": "press", "frames": 16})
                        self.macros._sleep_frames(20)
                        probed = self.ram.read_state()
                        if probed.game_loaded and "map_id" in probed.overworld:
                            probed_pos = (int(probed.overworld["map_id"]), int(probed.overworld["x"]), int(probed.overworld["y"]))
                            cur_pos = (int(state.overworld["map_id"]), int(state.overworld["x"]), int(state.overworld["y"]))
                            if probed_pos != cur_pos:
                                self._stale_battle_detected = True
                                self.ram._stale_battle_override = True
                                return "stale_battle_overworld"
                    except Exception:
                        pass
            if self._battle_stagnant_turns >= 10:
                # Cycle recovery inputs for move-learn Yes/No prompts or stuck sub-menus.
                phase = (self._battle_turns // 3) % 4
                if phase == 0:
                    self.macros.tap_screen(236, 172, hold_frames=6)
                    self.macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=6)
                elif phase == 1:
                    self.macros.press_sequence(["Down", "A", "A"], hold_frames=4, delay_frames=6)
                elif phase == 2:
                    self.macros.press_sequence(["Up", "A", "A"], hold_frames=4, delay_frames=6)
                else:
                    self.macros.press_sequence(["B", "B", "A"], hold_frames=4, delay_frames=6)
            elif self._battle_stagnant_turns >= 6 and (self._battle_turns % 4) == 0:
                # Break out of move-learn Yes/No or sub-menu loops instead of repeating the same A/A/B cadence.
                self.macros.tap_screen(236, 172, hold_frames=6)
                self.macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=6)
            elif self._battle_stagnant_turns >= 3:
                self.macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=6)
            else:
                self.macros.press_sequence(["A", "A", "B"], hold_frames=4, delay_frames=6)
            return f"battle_advance_text(t={self._battle_turns})"

        bmoves = (state.battle or {}).get("moves") or []
        analyzer = BattleAnalyzer(self.library)
        analysis = analyzer.analyze_battle(state)
        rec = analysis.get("recommendation") or {}

        if rec.get("action") == "switch" and self._switch_attempts < 1 and rec.get("best_switch_slot"):
            self._switch_attempts += 1
            sw_res = self.macros.switch_pokemon(int(rec["best_switch_slot"]))
            if sw_res.get("switched"):
                return f"battle_switch:slot={rec['best_switch_slot']}"

        best_mv = None
        best_slot = rec.get("best_move_slot")
        if best_slot is not None:
            for mv in bmoves:
                if int(mv.get("slot", 0)) == int(best_slot) and int(mv.get("pp", 0)) > 0:
                    best_mv = mv
                    break
        if best_mv is None:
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

        party = getattr(state, "party", None) or []
        low_hp = bool(
            party
            and int(party[0].get("max_hp", 0)) > 0
            and int(party[0].get("hp", 0)) * 10 < int(party[0].get("max_hp", 1)) * 4
        )
        run_turn_threshold = 4 if low_hp else 10

        can_run = (state.battle or {}).get("is_wild") is not False
        # Only try RUN up to 3 times per wild battle; if it fails (or in trainer battles), commit to FIGHT.
        if best_mv is None or (can_run and self._battle_turns > run_turn_threshold and self._run_attempts < 3):
            if best_mv is None:
                # Zero PP or no damaging moves: mash A to use Struggle or advance text.
                self.macros.press_sequence(["A", "A", "A"], hold_frames=4, delay_frames=6)
                return f"battle_struggle_or_advance(t={self._battle_turns})"

            # Escape prolonged wild battles via RUN, capped at 3 attempts per battle.
            self._run_attempts += 1
            ctrl_battle_run(self.macros, self.ram, state=state, max_attempts=1)
            return f"battle_run(t={self._battle_turns},attempt={self._run_attempts})"

        if opp and float(best_mv.get("multiplier", 1.0)) != 1.0:
            key = (best_mv["type"], opp["species"])
            if key not in self._recorded_matchups:
                self._recorded_matchups.add(key)
                self.memory.add_knowledge(
                    topic="battle",
                    fact=f"{best_mv['type']} moves deal {best_mv['multiplier']}x to {opp['species']}.",
                    source=f"worker:{self.memory.worker_id}",
                )

        ctrl_battle_move(self.macros, self.ram, int(best_mv.get("slot") or 1), state=state, max_attempts=1)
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
            if self._is_action_banned(map_id, "talk_npc", f"talk_npc(#{nid}@{nx},{ny})", turn):
                continue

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

            self.macros.press_sequence([face_dir, "A", "A", "A"], hold_frames=4, delay_frames=6)
            after = self.ram.read_state()
            if after.game_loaded and after.story_flags_count > state.story_flags_count:
                self._npc_no_progress_count[(map_id, nid)] = 0
                self._npc_cooldown_until[(map_id, nid)] = turn + 90
                self.memory.add_knowledge(
                    topic="story",
                    fact=f"Talked to NPC #{nid} in {state.overworld.get('map_name')} (Map {map_id}) @ ({nx},{ny}) and advanced story flags.",
                    map_id=map_id,
                    source=f"worker:{self.memory.worker_id}",
                )
            else:
                cnt = self._npc_no_progress_count.get((map_id, nid), 0) + 1
                self._npc_no_progress_count[(map_id, nid)] = cnt
                self._npc_cooldown_until[(map_id, nid)] = turn + min(600, 120 * (2 ** min(3, cnt - 1)))
            self._last_npc_talked = (map_id, nid, turn)
            return True, f"talk_npc(#{nid}@{nx},{ny})"
        return False, ""

    def _ban_recent_lock_triggers(self, turn: int) -> None:
        """Cooldown/ban the NPC, border, or nav tile that preceded a rollback trap."""
        if self._last_npc_talked is not None:
            npc_map, npc_id, npc_turn = self._last_npc_talked
            if (turn - npc_turn) <= 40:
                self._npc_cooldown_until[(npc_map, npc_id)] = turn + 600
            self._last_npc_talked = None
        if self._last_border_attempted is not None:
            bmap, btid, bturn = self._last_border_attempted
            if (turn - bturn) <= 40:
                self._failed_borders_until[(bmap, btid)] = turn + 120
                self._banned_transition_until[(bmap, btid)] = turn + 120
            self._last_border_attempted = None
        if self._last_nav_target is not None:
            nmap, nx, ny, nturn = self._last_nav_target
            if (turn - nturn) <= 40:
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        self._avoid_nav_until[(nmap, nx + ox, ny + oy)] = turn + 120
            self._last_nav_target = None

    def _reset_battle_state(self) -> None:
        self._battle_turns = 0
        self._battle_stagnant_turns = 0
        self._battle_last_opp_hp = None
        self._battle_overworld_pos = None
        self._stale_battle_detected = False
        self._run_attempts = 0
        self._switch_attempts = 0

    def _is_action_banned(self, map_id: int, action_name: str, outcome_sig: str, turn: int) -> bool:
        return turn < self._banned_action_until.get((map_id, action_name, outcome_sig), 0)

    def _record_action_cycle(self, map_id: int | None, action_name: str, outcome: str, turn: int) -> None:
        """If the same (map, action, outcome) repeats >= 3 times in 10 turns, ban it for 100 turns."""
        if map_id is None or not outcome:
            return
        sig = outcome.split(";", 1)[0][:80]
        key = (int(map_id), action_name, sig)
        self._recent_action_outcomes.append(key)
        if sum(1 for k in self._recent_action_outcomes if k == key) >= 3:
            self._banned_action_until[key] = turn + 100

    def _goal_heading(self) -> tuple[int, int]:
        """For story_follower workers, orient heading toward the teacher's current_goal compass hint."""
        if self._role == "story_follower":
            try:
                sp = self.memory.get_scratchpad()
                goal_txt = f"{sp.get('current_goal', '')} {sp.get('sub_goal', '')}".lower()
                for word, dname in (("north", "Up"), ("south", "Down"), ("east", "Right"), ("west", "Left")):
                    if word in goal_txt:
                        return VALID_DIRECTIONS[dname]
            except Exception:
                pass
        return self._heading

    def _is_banned(self, from_map: int, to_map: int, turn: int) -> bool:
        to_map = self._warp_arrivals.get(to_map, to_map)
        until = self._banned_transition_until.get((from_map, to_map), 0)
        return turn < until

    def _detect_map_cycle(
        self, map_id: int, turn: int, *, px: int = 0, py: int = 0, warps: list[dict[str, Any]] | None = None
    ) -> str | None:
        """Ban a border/warp after bouncing A<->B repeatedly (never ban the only exit of an indoor room)."""
        if self._map_history and self._map_history[-1] == map_id:
            return None
        self._map_history.append(map_id)
        hist = list(self._map_history)
        if len(hist) < 6:
            return None
        transitions = list(zip(hist, hist[1:]))
        prev_map = hist[-2]
        back = sum(1 for t in transitions if t == (prev_map, map_id))
        forth = sum(1 for t in transitions if t == (map_id, prev_map))
        if back >= 3 and forth >= 2:
            indoor_dead_end = (px < 64 and py < 64) and (not warps or len(warps) <= 1)
            if indoor_dead_end:
                # We are inside a dead-end room: ban re-entering this room from outside, NOT exiting it!
                self._banned_transition_until[(prev_map, map_id)] = turn + 150
                self._map_history.clear()
                self._map_history.append(map_id)
                return f"cycle_ban({prev_map}->{map_id})"
            # Stay on the map we just arrived in; forbid returning to prev_map for a while.
            self._banned_transition_until[(map_id, prev_map)] = turn + 150
            self._map_history.clear()
            self._map_history.append(map_id)
            return f"cycle_ban({map_id}->{prev_map})"
        return None

    def _try_cross_open_border(
        self,
        state: PearlGameState,
        turn: int,
        tick: Any,
        visited_maps: set[int],
        local_visited_count: int,
    ) -> tuple[bool, str, str]:
        """Cross a forward or unvisited open map border using Phase 1 OverworldNavigator."""
        if self.navigator is None or self.library is None:
            return False, "", ""
        map_id = int(state.overworld["map_id"])
        px = int(state.overworld.get("x", 0))
        py = int(state.overworld.get("y", 0))
        cur_tier = map_tier(map_id)
        open_borders = self.library.get_open_borders(map_id)
        if not open_borders:
            return False, "", ""

        candidates = [
            b
            for b in open_borders
            if not self._is_banned(map_id, int(b["target_map_id"]), turn)
            and turn >= self._failed_borders_until.get((map_id, int(b["target_map_id"])), 0)
        ]
        if not candidates:
            return False, "", ""

        ranked = rank_open_borders(map_id, candidates, visited_maps)
        best = ranked[0]
        target_id = int(best["target_map_id"])
        target_tier = map_tier(target_id)
        if not (target_tier > cur_tier or (target_id not in visited_maps and target_tier >= cur_tier)):
            return False, "", ""

        if self._role == "frontier_explorer" and local_visited_count < 12 and int(getattr(tick, "turns_since_progress", 0)) < 4:
            return False, "", ""

        res = self.navigator.go_to_connected_map(str(target_id), max_steps=48, turn_num=turn)
        if res.get("arrived"):
            self._border_fail_counts.pop((map_id, target_id), None)
            to_id = int(res.get("to_map_id") or target_id)
            self._record_border_transition(
                state,
                f"map_changed:{map_id}->{to_id}",
                (px, py),
                direction=str(best.get("direction") or ""),
            )
            self._last_warp_from_map = map_id
            self._last_warp_turn = turn
            to_name = res.get("to_map_name") or best.get("target_map_name") or f"Map#{to_id}"
            return True, "go_to_connected_map", f"border({map_id}->{to_id}:{to_name})"

        reason = str(res.get("reason") or "border_failed")
        steps_taken = int(res.get("steps_taken", 0))
        if reason.startswith("ui_changed:"):
            self._last_border_attempted = (map_id, target_id, turn)
        elif not (reason == "max_steps_reached_without_border_crossing" and steps_taken > 0):
            cnt = self._border_fail_counts.get((map_id, target_id), 0) + 1
            self._border_fail_counts[(map_id, target_id)] = cnt
            cooldown = min(120, 15 * (2 ** min(3, cnt - 1)))
            self._failed_borders_until[(map_id, target_id)] = turn + cooldown
        if steps_taken > 0 or reason.startswith("ui_changed:"):
            return True, "go_to_connected_map", f"border({map_id}->{target_id})->{reason}"
        return False, "", ""

    def _step_overworld(self, state: PearlGameState, turn: int, tick: Any) -> tuple[str, str]:
        map_id = int(state.overworld["map_id"])
        if self._last_overworld_map_id is not None and map_id != self._last_overworld_map_id:
            self._last_warp_from_map = self._last_overworld_map_id
            self._last_warp_turn = turn
        self._last_overworld_map_id = map_id
        px = int(state.overworld["x"])
        py = int(state.overworld["y"])
        cur_pos = (map_id, px, py)
        if self._last_overworld_pos is not None and cur_pos != self._last_overworld_pos:
            self._overworld_blocked_streak = 0
        self._last_overworld_pos = cur_pos
        if self._overworld_blocked_streak >= 16:
            rb = self._try_ring_rollback(
                turn,
                stagnant_turns=self._overworld_blocked_streak,
                min_cooldown=40,
                prefix="overworld_rollback",
            )
            if rb is not None:
                self._overworld_blocked_streak = 0
                self._locked_turns = 0
                self._ban_recent_lock_triggers(turn)
                return "load_state", rb
        if self._overworld_blocked_streak >= 6 and (self._overworld_blocked_streak % 6) == 0:
            seq = ["B", "B"] if (self._overworld_blocked_streak % 12) == 6 else ["A", "A"]
            self.macros.press_sequence(seq, hold_frames=4, delay_frames=6)
            if self._last_npc_talked is not None:
                npc_map, npc_id, npc_turn = self._last_npc_talked
                if (turn - npc_turn) <= 20:
                    self._npc_cooldown_until[(npc_map, npc_id)] = turn + 600
            if hasattr(self.memory, "unmark_blocked_tile"):
                for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    self.memory.unmark_blocked_tile(map_id, px + dx, py + dy)
        raw_warps = state.map_events.get("warps") or []
        cycle_note = self._detect_map_cycle(map_id, turn, px=px, py=py, warps=raw_warps)
        # Outdoor maps share world coordinates: pool tiles across map ids (see MemoryStore docs).
        if hasattr(self.memory, "get_exploration_tiles"):
            visited, blocked = self.memory.get_exploration_tiles(map_id, px, py, swarm=False)
            blocked = set(blocked)
        else:
            visited = self.memory.get_visited_tiles(map_id)
            blocked = set(self.memory.get_blocked_tiles(map_id))
        terrain = getattr(state, "terrain", None) or {}
        blocked |= {
            (int(t[0]), int(t[1]))
            for t in ((terrain.get("blocked_tiles") or []) + (terrain.get("water_tiles") or []))
        }
        visited_maps = self.memory.get_visited_maps()
        warps = state.map_events.get("warps") or []
        warps = [w for w in warps if not self._is_banned(map_id, int(w["dest_map_id"]), turn)]

        warp_target: tuple[int, int] | None = None
        warp_dest: int | None = None
        # 1. Highest priority: enter any warp leading to an unvisited map (unless on cooldown or banned)!
        #    frontier_explorer defers warps on large maps so it sweeps unvisited tiles first.
        allow_unvisited_warp = self._role != "frontier_explorer" or len(visited) < 40 or tick.turns_since_progress >= 8
        if allow_unvisited_warp:
            for w in warps:
                wpos = (int(w["x"]), int(w["y"]))
                cooldown = self._failed_warps_until.get((map_id, wpos[0], wpos[1]), 0)
                dest = int(w["dest_map_id"])
                warp_sig = f"warp({wpos[0]},{wpos[1]})->{w.get('dest_map_name') or ''}"
                if (
                    not _dest_already_visited(self._warp_arrivals.get(dest, dest), visited_maps)
                    and wpos not in blocked
                    and turn >= cooldown
                    and not self._is_action_banned(map_id, "enter_warp", warp_sig, turn)
                ):
                    warp_target = wpos
                    warp_dest = dest
                    break

        # 2. Anti-loop escape: only warp out if inside a small/indoor room (< 100 visited tiles)
        #    and avoid immediately bouncing back to the map we just came from.
        if warp_target is None and tick.turns_since_progress >= 8 and warps and len(visited) < 100:
            candidates = [
                w
                for w in warps
                if (int(w["x"]), int(w["y"])) not in blocked
                and turn >= self._failed_warps_until.get((map_id, int(w["x"]), int(w["y"])), 0)
            ]
            if candidates:
                recent_back = (turn - self._last_warp_turn) < 20 and self._last_warp_from_map is not None
                hard_back_cooldown = (turn - self._last_warp_turn) < 12 and self._last_warp_from_map is not None
                non_back = [w for w in candidates if not (recent_back and int(w["dest_map_id"]) == self._last_warp_from_map)]
                # Never bounce right back through the only exit within 12 turns, even if turns_since_progress >= 25.
                pool = non_back if non_back else (
                    candidates if (not hard_back_cooldown and (not recent_back or tick.turns_since_progress >= 25)) else []
                )
                if pool:
                    # Prefer warps leading to larger/outdoor maps (e.g. Twinleaf Town) over dead-end rooms.
                    pool.sort(key=lambda w: len(self.memory.get_visited_tiles(int(w["dest_map_id"]))), reverse=True)
                    chosen = pool[0]
                    warp_target = (int(chosen["x"]), int(chosen["y"]))
                    warp_dest = int(chosen["dest_map_id"])

        executed = False
        action_name = "move_steps"
        outcome = ""
        if warp_target is not None:
            res = self.macros.enter_warp(warp_target[0], warp_target[1], max_steps=16, turn_num=turn)
            action_name = "enter_warp"
            outcome = f"warp({warp_target[0]},{warp_target[1]})->{res.get('to_map_name') or res.get('reason')}"
            if res.get("warped"):
                self._last_warp_from_map = map_id
                self._last_warp_turn = turn
                executed = True
                arrived = res.get("to_map_id")
                if arrived is None:
                    try:
                        after = self.ram.read_state()
                        arrived = after.overworld.get("map_id") if after.game_loaded else None
                    except Exception:
                        arrived = None
                if warp_dest is not None and arrived is not None and int(arrived) != warp_dest:
                    # Remember that this warp's header id resolves to another (seamless) map id.
                    self._warp_arrivals[warp_dest] = int(arrived)
            else:
                self._failed_warps_until[(map_id, warp_target[0], warp_target[1])] = turn + 10

        if not executed and self._post_rollback_roam_turns <= 0:
            talked, talk_out = self._try_talk_to_npc(state, turn, blocked)
            if talked:
                action_name = "talk_npc"
                outcome = talk_out
                executed = True

        if not executed and self._post_rollback_roam_turns <= 0:
            local_cnt = len(self.memory.get_visited_tiles(map_id))
            crossed, border_act, border_out = self._try_cross_open_border(
                state, turn, tick, visited_maps, local_cnt
            )
            if crossed:
                action_name = border_act
                outcome = border_out
                executed = True

        if not executed and self._post_rollback_roam_turns <= 0:
            # Avoid picking known warp tiles to already-visited maps or recently failed nav targets as frontiers.
            avoid_warps = {
                (int(w["x"]), int(w["y"]))
                for w in warps
                if int(w["dest_map_id"]) in visited_maps
            }
            for (amid, ax, ay), until_turn in list(self._avoid_nav_until.items()):
                if turn >= until_turn:
                    del self._avoid_nav_until[(amid, ax, ay)]
                elif amid == map_id:
                    avoid_warps.add((ax, ay))
            for ledge in (terrain.get("ledge_tiles") or []):
                if len(ledge) >= 2:
                    avoid_warps.add((int(ledge[0]), int(ledge[1])))
            frontier_border_edges: set[tuple[int, int, str]] = set()
            # Avoid wandering backward across lower-tier or banned open borders during local BFS.
            if self.library is not None:
                cur_tier = map_tier(map_id)
                for ob in self.library.get_open_borders(map_id):
                    tid = int(ob["target_map_id"])
                    if map_tier(tid) < cur_tier or self._is_banned(map_id, tid, turn):
                        bdir = str(ob.get("direction") or "")
                        x_lo, x_hi = int(ob["x_range"][0]), int(ob["x_range"][1])
                        y_lo, y_hi = int(ob["y_range"][0]), int(ob["y_range"][1])
                        for bx in range(min(x_lo, x_hi), max(x_lo, x_hi) + 1):
                            for by in range(min(y_lo, y_hi), max(y_lo, y_hi) + 1):
                                avoid_warps.add((bx, by))
                                if bdir:
                                    frontier_border_edges.add((bx, by, bdir))
            # Keep away from borders whose crossing is currently banned (anti ping-pong).
            for (fmap, tmap), tiles in self._crossing_targets.items():
                if fmap == map_id and self._is_banned(fmap, tmap, turn):
                    for cx, cy in tiles:
                        for ox in range(-2, 3):
                            for oy in range(-2, 3):
                                avoid_warps.add((cx + ox, cy + oy))
            for axis, sign, val in self._oob_limits.get(map_id, []):
                for ax_ in range(px - 40, px + 41):
                    for ay_ in range(py - 40, py + 41):
                        c = ax_ if axis == "x" else ay_
                        if (c - val) * sign >= 0:
                            avoid_warps.add((ax_, ay_))
            if hasattr(self.memory, "get_exploration_tiles"):
                swarm_visited, _ = self.memory.get_exploration_tiles(map_id, px, py, swarm=True)
            elif hasattr(self.memory, "get_swarm_visited_tiles"):
                swarm_visited = self.memory.get_swarm_visited_tiles(map_id)
            else:
                swarm_visited = visited
            heading = self._goal_heading()
            target = _find_nearest_frontier(
                (px, py), swarm_visited, blocked, max_radius=18, avoid=avoid_warps,
                dir_order=self._dir_order, heading=heading,
            )
            if target is None or tick.turns_since_progress >= 15:
                target = _find_nearest_frontier(
                    (px, py), swarm_visited, blocked, max_radius=40, avoid=avoid_warps,
                    dir_order=self._dir_order, heading=heading,
                )
            if target is None:
                target = _find_nearest_frontier(
                    (px, py), visited, blocked, max_radius=40, avoid=avoid_warps,
                    dir_order=self._dir_order, heading=heading,
                )
            if target is not None:
                if frontier_border_edges:
                    try:
                        res = self.macros.navigate_to(
                            target[0], target[1], max_steps=12, run=True, turn_num=turn,
                            extra_blocked_edges=frontier_border_edges,
                        )
                    except TypeError:
                        res = self.macros.navigate_to(target[0], target[1], max_steps=12, run=True, turn_num=turn)
                else:
                    res = self.macros.navigate_to(target[0], target[1], max_steps=12, run=True, turn_num=turn)
                action_name = "navigate_to"
                reason = str(res.get("reason", ""))
                outcome = f"nav({target[0]},{target[1]})->{reason}"
                if reason.startswith("map_changed:"):
                    self._record_border_transition(state, reason, (px, py), target)
                    to_id = None
                    try:
                        to_id = int(reason.split("->", 1)[1])
                        self._crossing_targets.setdefault((map_id, to_id), set()).add(target)
                    except (IndexError, ValueError):
                        pass
                    # Only treat a border crossing as an OOB limit if it leads to a lower-tier map.
                    dx, dy = target[0] - px, target[1] - py
                    if (dx or dy) and to_id is not None and map_tier(to_id) < map_tier(map_id):
                        if abs(dx) >= abs(dy):
                            lim = ("x", 1 if dx > 0 else -1, target[0])
                        else:
                            lim = ("y", 1 if dy > 0 else -1, target[1])
                        lims = self._oob_limits.setdefault(map_id, [])
                        if lim not in lims:
                            lims.append(lim)
                if reason == "ui_changed:cutscene_or_locked":
                    self._last_nav_target = (map_id, target[0], target[1], turn)
                if (
                    reason in ("target_out_of_map_range", "ui_changed:cutscene_or_locked", "no_path_found", "too_many_obstacles")
                    or (reason == "max_steps_reached" and int(res.get("steps_taken", 0)) == 0)
                    or (reason.startswith(("cannot_move_in_state:", "cannot_navigate_in_state:")) and not reason.endswith(":battle"))
                ):
                    self._avoid_nav_until[(map_id, target[0], target[1])] = turn + 40
                if reason != "no_path_found":
                    executed = True

        if not executed:
            if self._post_rollback_roam_turns > 0:
                self._post_rollback_roam_turns -= 1
            if len(visited) >= 100:
                d = self.rng.choice(self._roam_bias)
            else:
                d = self.rng.choice(list(self._dir_order))
            res = self.macros.move_steps(d, count=6, run=True, turn_num=turn)
            action_name = "move_steps"
            reason = str(res["stopped_reason"])
            outcome = f"roam({d})->{reason}"
            if reason.startswith("map_changed:"):
                self._record_border_transition(state, reason, (px, py), direction=d)

        if outcome.endswith(("->blocked", "->too_many_obstacles", "->max_steps_reached")):
            self._overworld_blocked_streak += 1
        elif any(tok in outcome for tok in ("->completed", "->arrived", "map_changed:", "border(", "warp(")):
            self._overworld_blocked_streak = 0
        if cycle_note:
            outcome = f"{cycle_note};{outcome}"
        return action_name, outcome

    def _record_border_transition(
        self,
        state: PearlGameState,
        reason: str,
        start_pos: tuple[int, int],
        target_pos: tuple[int, int] | None = None,
        direction: str | None = None,
    ) -> None:
        """Record seamless outdoor map_changed transitions into shared Knowledge Base."""
        try:
            parts = reason.split(":", 1)[1].split("->")
            from_id, to_id = int(parts[0]), int(parts[1])
        except (IndexError, ValueError):
            return
        if (from_id, to_id) in self._recorded_borders:
            return
        self._recorded_borders.add((from_id, to_id))
        from_name = state.overworld.get("map_name") or f"Map#{from_id}"
        to_name = self.ram._resolve_map_name(to_id) if hasattr(self.ram, "_resolve_map_name") else f"Map#{to_id}"
        if direction:
            dir_hint = direction
        elif target_pos is not None:
            dx = target_pos[0] - start_pos[0]
            dy = target_pos[1] - start_pos[1]
            if abs(dx) >= abs(dy):
                dir_hint = "East" if dx > 0 else "West"
            else:
                dir_hint = "South" if dy > 0 else "North"
        else:
            dir_hint = "across border"
        self.memory.add_knowledge(
            topic="map_border",
            fact=f"From {from_name} (Map {from_id}), heading {dir_hint} near ({start_pos[0]},{start_pos[1]}) leads to {to_name} (Map {to_id}).",
            map_id=from_id,
            source=f"worker:{self.memory.worker_id}",
        )

    def step(self, turn: int) -> dict[str, Any]:
        """Execute one fast exploration/battle step and return telemetry."""
        state = self.ram.read_state()
        tick = self.watchdog.on_turn(turn, state)
        self._record_map_discoveries(state)
        log_dialogue_if_present(state, self.memory, turn)

        if state.ui_state == "emulator_unavailable":
            self.macros.wait_seconds(0.25)
            outcome = "wait:emulator_unavailable"
            action_name = "wait_seconds"
        elif state.ui_state == "battle" and not self._stale_battle_detected:
            self._locked_turns = 0
            outcome = self._step_battle(state, turn=turn)
            if outcome == "stale_battle_overworld" and state.game_loaded and "map_id" in state.overworld:
                self.ram._stale_battle_override = True
                state = self.ram.read_state()
                action_name, outcome = self._step_overworld(state, turn, tick)
            else:
                action_name = "battle_step"
        elif state.ui_state == "battle" and self._stale_battle_detected and state.game_loaded and "map_id" in state.overworld:
            self._locked_turns = 0
            opp = (state.battle or {}).get("opponent")
            if opp and int(opp.get("hp", 0)) > 0:
                self._stale_battle_detected = False
                outcome = self._step_battle(state, turn=turn)
                action_name = "battle_step"
            else:
                action_name, outcome = self._step_overworld(state, turn, tick)
                if any(
                    err in outcome
                    for err in ("cannot_navigate_in_state:", "cannot_move_in_state:", "not_in_overworld:")
                ):
                    # Emulator is genuinely in battle (movement locked); clear stale flag and resume battle handling.
                    self._stale_battle_detected = False
                    self._battle_overworld_pos = (
                        int(state.overworld["map_id"]),
                        int(state.overworld.get("x", 0)),
                        int(state.overworld.get("y", 0)),
                    )
                    outcome = self._step_battle(state, turn=turn)
                    action_name = "battle_step"
        elif not state.game_loaded or not state.can_move or state.ui_state in ("title_or_intro", "dialogue", "menu", "cutscene_or_locked"):
            self._reset_battle_state()
            self._locked_turns += 1
            rb = None
            if self._locked_turns >= 30:
                rb = self._try_ring_rollback(
                    turn,
                    stagnant_turns=self._locked_turns,
                    min_cooldown=60,
                    prefix="locked_rollback",
                )
            if rb is not None:
                self._locked_turns = 0
                self._overworld_blocked_streak = 0
                self._ban_recent_lock_triggers(turn)
                outcome = rb
                action_name = "load_state"
            else:
                if self._locked_turns <= 6:
                    seq = ["A"]
                elif self._locked_turns <= 14:
                    seq = ["B"]
                else:
                    escape_cycle = (["B"], ["A"], ["Down", "A"], ["B", "B"], ["Up", "A"], ["Left", "A"], ["Right", "A"])
                    seq = escape_cycle[(self._locked_turns - 15) % len(escape_cycle)]
                res = self.macros.press_sequence(seq, hold_frames=4, delay_frames=4)
                outcome = f"press_{'+'.join(seq)}:{res}"
                action_name = "press_sequence"
        else:
            self._reset_battle_state()
            self._locked_turns = 0
            action_name, outcome = self._step_overworld(state, turn, tick)
            if "cannot_navigate_in_state:battle" in outcome:
                live_state = self.ram.read_state()
                if getattr(live_state, "game_loaded", False) and live_state.ui_state == "battle":
                    state = live_state
                    outcome = self._step_battle(state, turn=turn)
                    action_name = "battle_step"

        cur_map = state.overworld.get("map_id") if state.game_loaded else None
        cur_x = state.overworld.get("x") if state.game_loaded else None
        cur_y = state.overworld.get("y") if state.game_loaded else None
        self._record_action_cycle(cur_map, action_name, outcome, turn)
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
    parser.add_argument("--profile", help="GameProfile ID (e.g. pearl_usa_rev5, auto) or JSON file overriding offsets.")
    args = parser.parse_args()

    stop_requested = False

    def _handle_sig(_s: int, _f: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    memory = MemoryStore(args.memory_db, worker_id=args.worker_id)
    library = GameLibrary(memory_store=memory)
    mcp = MCPStdioClient(args.mcp_host, args.mcp_port)
    try:
        mcp.start()
        if args.profile and args.profile.strip().lower() == "auto":
            detected, meta = detect_profile_from_ram(mcp)
            profile = detected or PearlMemoryProfile()
            print(f"[{args.worker_id}] Auto-detected profile: {meta}")
        elif args.profile:
            profile = get_profile(args.profile)
        else:
            profile = PearlMemoryProfile()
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
