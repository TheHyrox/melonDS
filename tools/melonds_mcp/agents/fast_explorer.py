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
from battle_controller import (
    advance_battle_dialogue_step,
    battle_switch,
    execute_heuristic_battle_turn,
    probe_stale_battle,
)
from game_profiles import detect_profile_from_ram, get_profile
from library import GameLibrary
from llm_client import MCPStdioClient
from map_tiers import map_tier, rank_open_borders
from memory_store import MemoryStore
from navigator import (
    OverworldNavigator,
    _find_nearest_frontier,
    build_frontier_avoid_set,
    collect_exploration_grid,
    detect_map_pingpong,
    record_border_transition,
    record_overworld_warp_discoveries,
    recover_blocked_overworld_streak,
    select_warp_target,
)
from pokemon_pearl_ram import (
    PearlGameState,
    PearlMemoryProfile,
    PokemonPearlRAMReader,
    log_dialogue_if_present,
)
from watchdog import ProgressWatchdog

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[3] / "reports" / "pearl_agent"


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
        self._prev_stable_map_id = record_overworld_warp_discoveries(
            state,
            self.memory,
            prev_stable_map_id=self._prev_stable_map_id,
            recorded_warps=self._recorded_warps,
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
            stale, self._battle_overworld_pos = probe_stale_battle(
                self.mcp,
                self.macros,
                self.ram,
                state,
                self._battle_overworld_pos,
                self._battle_turns,
                self._battle_stagnant_turns,
            )
            if stale:
                self._stale_battle_detected = True
                return "stale_battle_overworld"
            party = getattr(state, "party", None) or []
            if (
                self._battle_stagnant_turns >= 4
                and len(party) > 1
                and int(party[0].get("hp", 1)) == 0
                and any(int(p.get("hp", 0)) > 0 for p in party[1:])
            ):
                alive_slot = next((i + 2 for i, p in enumerate(party[1:]) if int(p.get("hp", 0)) > 0), 2)
                battle_switch(self.macros, self.ram, alive_slot, forced_faint=True, max_attempts=1)
                return f"battle_switch_fainted(t={self._battle_turns})"
            return advance_battle_dialogue_step(self.macros, self._battle_turns, self._battle_stagnant_turns)

        outcome, self._run_attempts, self._switch_attempts = execute_heuristic_battle_turn(
            self.macros,
            self.ram,
            self.library,
            state,
            battle_turns=self._battle_turns,
            run_attempts=self._run_attempts,
            switch_attempts=self._switch_attempts,
            memory=self.memory,
            worker_id=self.memory.worker_id,
            recorded_matchups=self._recorded_matchups,
        )
        return outcome

    def _try_talk_to_npc(
        self,
        state: PearlGameState,
        turn: int,
        blocked: set[tuple[int, int]],
    ) -> tuple[bool, str]:
        map_id = int(state.overworld["map_id"])
        npcs = state.map_events.get("npcs") or []
        for npc in npcs:
            nid = int(npc["id"])
            if turn < self._npc_cooldown_until.get((map_id, nid), 0):
                continue
            nx, ny = int(npc["x"]), int(npc["y"])
            if self._is_action_banned(map_id, "talk_npc", f"talk_npc(#{nid}@{nx},{ny})", turn):
                continue
            if self.navigator is None:
                continue
            res = self.navigator.interact_target(nx, ny, max_steps=12, turn_num=turn, ram=self.ram)
            if not res.get("interacted"):
                self._npc_cooldown_until[(map_id, nid)] = turn + 15
                continue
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
        return detect_map_pingpong(
            self._map_history,
            map_id,
            turn,
            px=px,
            py=py,
            warps=warps,
            banned_transition_until=self._banned_transition_until,
        )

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
        if recover_blocked_overworld_streak(self.macros, self.memory, map_id, px, py, self._overworld_blocked_streak):
            if self._last_npc_talked is not None:
                npc_map, npc_id, npc_turn = self._last_npc_talked
                if (turn - npc_turn) <= 20:
                    self._npc_cooldown_until[(npc_map, npc_id)] = turn + 600
        raw_warps = state.map_events.get("warps") or []
        cycle_note = self._detect_map_cycle(map_id, turn, px=px, py=py, warps=raw_warps)
        visited, blocked, terrain = collect_exploration_grid(state, self.memory, map_id, px, py)
        visited_maps = self.memory.get_visited_maps()
        warps = [w for w in raw_warps if not self._is_banned(map_id, int(w["dest_map_id"]), turn)]

        allow_unvisited_warp = self._role != "frontier_explorer" or len(visited) < 40 or tick.turns_since_progress >= 8
        warp_target, warp_dest = select_warp_target(
            map_id,
            warps,
            visited_maps=visited_maps,
            blocked=blocked,
            failed_warps_until=self._failed_warps_until,
            action_banned_fn=self._is_action_banned,
            warp_arrivals=self._warp_arrivals,
            dest_visited_fn=_dest_already_visited,
            memory=self.memory,
            turn=turn,
            turns_since_progress=tick.turns_since_progress,
            last_warp_from_map=self._last_warp_from_map,
            last_warp_turn=self._last_warp_turn,
            visited_count=len(visited),
            allow_unvisited_warp=allow_unvisited_warp,
        )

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
            avoid_warps, frontier_border_edges = build_frontier_avoid_set(
                map_id,
                px,
                py,
                warps=warps,
                visited_maps=visited_maps,
                terrain=terrain,
                library=self.library,
                avoid_nav_until=self._avoid_nav_until,
                turn=turn,
                is_banned_fn=self._is_banned,
                crossing_targets=self._crossing_targets,
                oob_limits=self._oob_limits,
            )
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
        record_border_transition(
            self.ram,
            self.memory,
            state,
            reason,
            start_pos,
            target_pos=target_pos,
            direction=direction,
            recorded_borders=self._recorded_borders,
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
