#!/usr/bin/env python3
"""
Zero-human watchdog, progress reward tracker, rolling savestate ring buffer,
and episodic reflection trigger for the autonomous Pokémon Pearl agent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class WatchdogTick:
    progress_score: float
    score_delta: float
    turns_since_progress: int
    loop_penalty: float = 0.0
    stuck_alert: str | None = None
    reflection_trigger: str | None = None
    savestate_path: str | None = None


class ProgressWatchdog:
    """Tracks RAM-based progress, saves rolling ring-buffer states, and detects stuck/blackout states."""

    def __init__(
        self,
        mcp_client: Any,
        memory_store: Any,
        savestate_dir: str | Path,
        savestate_interval_sec: float = 60.0,
        ring_size: int = 5,
        stuck_threshold_turns: int = 40,
        reflect_interval_turns: int = 50,
    ) -> None:
        self.mcp = mcp_client
        self.memory = memory_store
        self.savestate_dir = Path(savestate_dir)
        self.savestate_dir.mkdir(parents=True, exist_ok=True)
        self.savestate_interval_sec = float(savestate_interval_sec)
        self.ring_size = max(1, int(ring_size))
        self.stuck_threshold_turns = max(1, int(stuck_threshold_turns))
        self.reflect_interval_turns = max(1, int(reflect_interval_turns))

        self.best_score: float = 0.0
        self.last_score: float = 0.0
        self.turns_since_progress: int = 0
        self.repeat_tile_streak: int = 0
        self.ring_idx: int = 0
        self.last_savestate_time: float = 0.0

        self._prev_in_battle: bool = False
        self._prev_map_id: int | None = None
        self._prev_hp_ratio: float = 1.0
        self._blackout_reported: bool = False

    def current_loop_penalty(self) -> float:
        if self.repeat_tile_streak < 3:
            return 0.0
        return round(min(25.0, (self.repeat_tile_streak - 2) * 0.5), 2)

    def compute_progress_score(self, state: Any) -> float:
        """Compute automatic progress score from RAM + exploration reward - loop penalty."""
        stats = self.memory.get_visited_stats()
        dlg_count = self.memory.get_dialogue_count() if hasattr(self.memory, "get_dialogue_count") else 0
        score = stats["unique_tiles"] * 2.0 + stats["unique_maps"] * 150.0 + dlg_count * 25.0

        if getattr(state, "game_loaded", False):
            ov = state.overworld or {}
            badges_count = len(ov.get("badges", []))
            story_flags = int(getattr(state, "story_flags_count", 0))
            party = getattr(state, "party", []) or []
            total_xp = sum(int(p.get("xp", 0)) for p in party)
            total_levels = sum(int(p.get("level", 0)) for p in party)

            score += (
                badges_count * 500.0
                + len(party) * 200.0
                + story_flags * 50.0
                + total_xp * 0.05
                + total_levels * 10.0
            )
        score = max(0.0, score - self.current_loop_penalty())
        return round(score, 2)

    def _maybe_save_ring_state(self, now: float) -> str | None:
        if self.savestate_interval_sec <= 0:
            return None
        if self.last_savestate_time != 0.0 and (now - self.last_savestate_time) < self.savestate_interval_sec:
            return None

        target = self.savestate_dir / f"ring_{self.ring_idx}.ml1"
        try:
            res = self.mcp.call_tool("save_state", {"path": str(target)})
            if not res.get("isError"):
                self.ring_idx = (self.ring_idx + 1) % self.ring_size
                self.last_savestate_time = now
                return str(target)
        except Exception:
            pass
        return None

    def _detect_reflection_trigger(self, turn: int, state: Any) -> str | None:
        party = getattr(state, "party", []) or []
        in_battle = bool((getattr(state, "battle", {}) or {}).get("active", False))
        cur_map = (getattr(state, "overworld", {}) or {}).get("map_id") if getattr(state, "game_loaded", False) else None

        total_hp = sum(int(p.get("hp", 0)) for p in party)
        total_max_hp = sum(int(p.get("max_hp", 0)) for p in party)
        hp_ratio = (total_hp / total_max_hp) if total_max_hp > 0 else 1.0

        trigger: str | None = None
        if party and total_max_hp > 0 and total_hp == 0:
            if not self._blackout_reported:
                self._blackout_reported = True
                trigger = "battle_loss" if self._prev_in_battle else "blackout"
        else:
            if (
                self._prev_in_battle
                and not in_battle
                and self._prev_hp_ratio <= 0.25
                and hp_ratio == 1.0
                and cur_map is not None
                and self._prev_map_id is not None
                and cur_map != self._prev_map_id
            ):
                trigger = "blackout"
            self._blackout_reported = False

        if trigger is None and turn > 0 and turn % self.reflect_interval_turns == 0:
            trigger = "periodic_50"

        self._prev_in_battle = in_battle
        self._prev_map_id = cur_map
        self._prev_hp_ratio = hp_ratio
        return trigger

    def on_turn(self, turn: int, state: Any, now: float | None = None) -> WatchdogTick:
        """Update spatial tracking, score, savestate ring buffer, anti-stuck, and reflection triggers."""
        ts = time.monotonic() if now is None else now

        if getattr(state, "game_loaded", False) and state.ui_state == "overworld":
            ov = state.overworld
            if "map_id" in ov and "x" in ov and "y" in ov:
                is_new = self.memory.record_visited_tile(int(ov["map_id"]), int(ov["x"]), int(ov["y"]), turn)
                if is_new:
                    self.repeat_tile_streak = 0
                else:
                    self.repeat_tile_streak += 1

        loop_penalty = self.current_loop_penalty()
        score = self.compute_progress_score(state)
        delta = round(score - self.last_score, 2)
        self.last_score = score

        if score > self.best_score:
            self.best_score = score
            self.turns_since_progress = 0
        else:
            self.turns_since_progress += 1

        savestate_path = self._maybe_save_ring_state(ts)
        stuck_alert: str | None = None
        if self.turns_since_progress >= self.stuck_threshold_turns:
            stuck_alert = (
                f"[SYSTEM: You have been stuck in the same area for {self.stuck_threshold_turns} turns. "
                "Summarize why and choose a completely different direction or goal]"
            )

        reflection_trigger = self._detect_reflection_trigger(turn, state)
        return WatchdogTick(
            progress_score=score,
            score_delta=delta,
            turns_since_progress=self.turns_since_progress,
            loop_penalty=loop_penalty,
            stuck_alert=stuck_alert,
            reflection_trigger=reflection_trigger,
            savestate_path=savestate_path,
        )
