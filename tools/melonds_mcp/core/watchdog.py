#!/usr/bin/env python3
"""
Zero-human watchdog, progress reward tracker, rolling savestate ring buffer,
and episodic reflection trigger for the autonomous Pokémon Pearl agent.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import deque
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
        self.stuck_action_streak: int = 0
        self.same_pos_streak: int = 0
        self.oscillation_streak: int = 0
        self.ring_idx: int = 0
        self.last_savestate_time: float = 0.0
        self._checkpoint_dir = (
            self.savestate_dir.parents[1]
            if self.savestate_dir.parent.name.startswith("worker_")
            else self.savestate_dir
        )

        self._prev_in_battle: bool = False
        self._prev_map_id: int | None = None
        self._prev_pos: tuple[int | None, int | None, int | None] | None = None
        self._recent_positions: deque[tuple[int | None, int | None, int | None]] = deque(maxlen=8)
        self._prev_hp_ratio: float = 1.0
        self._prev_opp_hp: int | None = None
        self._prev_state_sig: tuple[Any, ...] | None = None
        self._battle_damage_reward: float = 0.0
        self._battle_damage_by_map: dict[int, float] = {}
        self._battles_cleared: int = 0
        self._battles_cleared_by_map: dict[int, int] = {}
        self._battles_cleared_reward: float = 0.0
        self._had_parcel: bool = False
        self._achieved_milestones: set[str] = set()
        self._milestone_bonus_total: float = 0.0
        self._blackout_reported: bool = False
        self._last_stall_reflect_turn: int = -100
        self._nav_failure_counts: dict[tuple[str, str], int] = {}
        self._nav_blacklist_until: dict[tuple[str, str], tuple[int, str]] = {}
        self._battle_failure_counts: dict[str, int] = {}
        self._battle_blacklist: dict[str, tuple[int, str, str]] = {}

    def on_rollback(self) -> None:
        """Reset transient battle/streak state after a savestate rollback so score doesn't inflate."""
        self.repeat_tile_streak = 0
        self.stuck_action_streak = 0
        self.same_pos_streak = 0
        self.oscillation_streak = 0
        self._recent_positions.clear()
        self._prev_in_battle = False
        self._prev_opp_hp = None
        self._prev_state_sig = None
        self._battle_damage_reward = 0.0
        self._battle_damage_by_map.clear()
        self._battles_cleared = 0
        self._battles_cleared_by_map.clear()
        self._battles_cleared_reward = 0.0
        self._achieved_milestones.clear()
        self._milestone_bonus_total = 0.0
        self.best_score = 0.0
        self.last_score = 0.0
        self.turns_since_progress = 0
        self._last_stall_reflect_turn = -100
        self._nav_failure_counts.clear()
        self._nav_blacklist_until.clear()
        self._battle_failure_counts.clear()
        self._battle_blacklist.clear()

    def record_nav_outcome(
        self,
        action_name: str,
        target_key: str,
        success: bool,
        turn: int,
        reason: str = "",
    ) -> str | None:
        """Track repeated navigation failures/repeat warps and blacklist on 2 consecutive hits."""
        key = (str(action_name), str(target_key).strip().lower())
        if success:
            self._nav_failure_counts.pop(key, None)
            self._nav_blacklist_until.pop(key, None)
            if hasattr(self.memory, "clear_failed_action"):
                self.memory.clear_failed_action(key[0], key[1])
            return None
        count = self._nav_failure_counts.get(key, 0) + 1
        self._nav_failure_counts[key] = count
        if count >= 2:
            until_turn = int(turn) + 5
            why = reason or "failed twice in a row"
            self._nav_blacklist_until[key] = (until_turn, why)
            if hasattr(self.memory, "record_failed_action"):
                self.memory.record_failed_action(key[0], key[1], why, until_turn)
            return (
                f"BLACKLISTED {action_name}({target_key}) for 5 turns: {why}. "
                "Choose a different exit or Open Road Exit."
            )
        return None

    def is_nav_blacklisted(self, action_name: str, target_key: str, turn: int) -> bool:
        key = (str(action_name), str(target_key).strip().lower())
        entry = self._nav_blacklist_until.get(key)
        if entry is None:
            return False
        until_turn, _ = entry
        if int(turn) >= until_turn:
            self._nav_blacklist_until.pop(key, None)
            self._nav_failure_counts.pop(key, None)
            return False
        return True

    def get_nav_blacklist_alert(self, turn: int) -> str | None:
        active: list[str] = []
        expired: list[tuple[str, str]] = []
        for key, (until_turn, why) in self._nav_blacklist_until.items():
            if int(turn) >= until_turn:
                expired.append(key)
            else:
                active.append(f"{key[0]}({key[1]}) [{why}]")
        for key in expired:
            self._nav_blacklist_until.pop(key, None)
            self._nav_failure_counts.pop(key, None)
        if not active:
            return None
        return "[BLACKLISTED NAVIGATION GOALS — DO NOT REPEAT: " + "; ".join(active) + "]"

    def clear_battle_blacklist(self) -> None:
        """Clear per-battle failure counts and blacklists once battle ends."""
        self._battle_failure_counts.clear()
        self._battle_blacklist.clear()

    def record_battle_outcome(
        self,
        action_name: str,
        success: bool,
        turn: int,
        error_code: str | None = None,
        reason: str = "",
        *,
        max_failures: int = 2,
    ) -> str | None:
        """Track battle action failures and blacklist illegal or desynced actions."""
        key = str(action_name).strip()
        if success:
            self._battle_failure_counts.pop(key, None)
            self._battle_blacklist.pop(key, None)
            if hasattr(self.memory, "clear_failed_action"):
                self.memory.clear_failed_action(key)
            return None

        code = str(error_code or "BATTLE_ERROR").strip()
        why = reason or code
        if code in ("NO_POKEBALLS", "TRAINER_BATTLE", "BOX_FULL", "NO_PP"):
            until_turn = int(turn) + 20
            self._battle_blacklist[key] = (until_turn, code, why)
            if hasattr(self.memory, "record_failed_action"):
                self.memory.record_failed_action(key, code, why, until_turn)
            return f"BLACKLISTED {key} for this battle ({code}): {why}. Choose a different battle action."

        count = self._battle_failure_counts.get(key, 0) + 1
        self._battle_failure_counts[key] = count
        if code == "MENU_DESYNC" or count >= max(1, int(max_failures)):
            until_turn = int(turn) + 2
            self._battle_blacklist[key] = (until_turn, code, why)
            if hasattr(self.memory, "record_failed_action"):
                self.memory.record_failed_action(key, code, why, until_turn)
            return f"BLACKLISTED {key} for this turn ({code}): {why}. Choose a different battle action."
        return None

    def is_battle_action_blacklisted(self, action_name: str, turn: int) -> bool:
        key = str(action_name).strip()
        entry = self._battle_blacklist.get(key)
        if entry is None:
            return False
        until_turn, _, _ = entry
        if int(turn) >= until_turn:
            self._battle_blacklist.pop(key, None)
            self._battle_failure_counts.pop(key, None)
            return False
        return True

    def get_battle_blacklist_alert(self, turn: int) -> str | None:
        active: list[str] = []
        expired: list[str] = []
        for key, (until_turn, code, why) in self._battle_blacklist.items():
            if int(turn) >= until_turn:
                expired.append(key)
            else:
                active.append(f"{key} [{code}: {why}]")
        for key in expired:
            self._battle_blacklist.pop(key, None)
            self._battle_failure_counts.pop(key, None)
        if not active:
            return None
        return "[BLACKLISTED BATTLE ACTIONS — DO NOT REPEAT: " + "; ".join(active) + "]"

    def current_loop_penalty(self) -> float:
        effective_streak = max(
            self.repeat_tile_streak,
            self.stuck_action_streak,
            self.same_pos_streak,
            self.oscillation_streak,
        )
        if effective_streak < 3:
            return 0.0
        return round(min(40.0, (effective_streak - 2) * 0.5), 2)

    def compute_progress_score(self, state: Any) -> float:
        """Compute automatic progress score from RAM + capped exploration + progression milestones."""
        stats = self.memory.get_visited_stats()
        dlg_count = self.memory.get_dialogue_count() if hasattr(self.memory, "get_dialogue_count") else 0

        # Cap and decay per-map tile rewards so workers cannot farm infinite score on one route.
        if hasattr(self.memory, "get_visited_tiles_per_map"):
            tile_score = 0.0
            for cnt in self.memory.get_visited_tiles_per_map().values():
                first = min(cnt, 25) * 2.0
                second = min(max(0, cnt - 25), 25) * 0.5
                tile_score += first + second
        else:
            tile_score = min(stats["unique_tiles"], 50) * 2.0

        visited_maps = self.memory.get_visited_maps() if hasattr(self.memory, "get_visited_maps") else set()
        score = (
            tile_score
            + stats["unique_maps"] * 150.0
            + min(dlg_count, 20) * 25.0
            + self._battle_damage_reward
            + self._battles_cleared_reward
        )
        max_tier = 0
        try:
            from map_tiers import map_tier, progression_milestone_bonus, tier_bonus

            score += tier_bonus(visited_maps)
            max_tier = max((map_tier(m) for m in visited_maps), default=0)
            m_bonus, m_achieved = progression_milestone_bonus(
                visited_maps, state, had_parcel=self._had_parcel
            )
            self._achieved_milestones |= m_achieved
            if m_bonus > self._milestone_bonus_total:
                self._milestone_bonus_total = m_bonus
            score += self._milestone_bonus_total
        except Exception:
            pass

        if getattr(state, "game_loaded", False):
            ov = state.overworld or {}
            badges_count = len(ov.get("badges", []))
            story_flags = int(getattr(state, "story_flags_count", 0))
            party = getattr(state, "party", []) or []
            total_xp = sum(int(p.get("xp", 0)) for p in party)
            total_levels = sum(int(p.get("level", 0)) for p in party)
            xp_cap = (max_tier + 1) * 50.0
            xp_score = min(total_xp * 0.1, xp_cap)

            score += (
                badges_count * 500.0
                + len(party) * 200.0
                + story_flags * 50.0
                + xp_score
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

    def _maybe_save_best_checkpoint(self, state: Any, score: float) -> str | None:
        """Persist a shared best_checkpoint.ml1 only on true irreversible story progression."""
        ov = getattr(state, "overworld", {}) or {}
        cur_map = ov.get("map_id")
        badges_count = len(ov.get("badges", []))
        story_flags = int(getattr(state, "story_flags_count", 0))
        party_count = len(getattr(state, "party", []) or [])
        cur_tier = 0
        if cur_map is not None:
            try:
                from map_tiers import map_tier
                cur_tier = map_tier(int(cur_map))
            except Exception:
                cur_tier = 0

        checkpoint_path = self._checkpoint_dir / "best_checkpoint.ml1"
        meta_path = self._checkpoint_dir / "best_checkpoint.json"

        persisted_score = -1.0
        persisted_badges = -1
        persisted_max_tier = -1
        persisted_story_flags = -1
        persisted_party_count = -1
        persisted_maps: list[int] = []
        persisted_milestones: list[str] = []
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                persisted_score = float(meta.get("best_score", -1.0))
                persisted_badges = int(meta.get("badges", -1))
                persisted_max_tier = int(meta.get("max_tier", -1))
                persisted_story_flags = int(meta.get("story_flags", -1))
                persisted_party_count = int(meta.get("party_count", -1))
                persisted_maps = [int(m) for m in meta.get("maps", [])]
                persisted_milestones = [str(m) for m in meta.get("milestones", [])]
            except Exception:
                pass

        new_map_reached = cur_map is not None and int(cur_map) not in persisted_maps
        new_milestone_reached = len(self._achieved_milestones) > len(persisted_milestones)
        should_save = (
            not checkpoint_path.is_file()
            or badges_count > persisted_badges
            or cur_tier > persisted_max_tier
            or story_flags > persisted_story_flags
            or party_count > persisted_party_count
            or new_milestone_reached
            or (new_map_reached and cur_tier >= persisted_max_tier)
        )
        if not should_save:
            return None

        local_tmp = self.savestate_dir / "best_local.ml1"
        try:
            res = self.mcp.call_tool("save_state", {"path": str(local_tmp)})
            if res.get("isError") or not local_tmp.is_file():
                return None
            pid = os.getpid()
            tmp_mln = self._checkpoint_dir / f".best_checkpoint_{pid}.tmp"
            shutil.copy2(local_tmp, tmp_mln)
            os.replace(tmp_mln, checkpoint_path)

            all_maps = sorted(set(persisted_maps) | ({int(cur_map)} if cur_map is not None else set()))
            new_meta = {
                "best_score": round(max(score, persisted_score), 2),
                "badges": max(badges_count, persisted_badges),
                "max_tier": max(cur_tier, persisted_max_tier),
                "story_flags": max(story_flags, persisted_story_flags),
                "party_count": max(party_count, persisted_party_count),
                "map_id": cur_map,
                "x": ov.get("x"),
                "y": ov.get("y"),
                "maps": all_maps,
                "milestones": sorted(set(persisted_milestones) | self._achieved_milestones),
                "worker_id": getattr(self.memory, "worker_id", "unknown"),
                "updated_at": time.time(),
            }
            tmp_meta = self._checkpoint_dir / f".best_checkpoint_{pid}.json.tmp"
            tmp_meta.write_text(json.dumps(new_meta, indent=2), encoding="utf-8")
            os.replace(tmp_meta, meta_path)
            return str(checkpoint_path)
        except Exception:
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
        elif (
            trigger is None
            and turn > 0
            and self.turns_since_progress >= 15
            and (turn - self._last_stall_reflect_turn) >= 15
        ):
            self._last_stall_reflect_turn = turn
            trigger = "stall_15"

        self._prev_in_battle = in_battle
        self._prev_map_id = cur_map
        self._prev_hp_ratio = hp_ratio
        return trigger

    def on_turn(self, turn: int, state: Any, now: float | None = None) -> WatchdogTick:
        """Update spatial tracking, score, savestate ring buffer, anti-stuck, and reflection triggers."""
        ts = time.monotonic() if now is None else now
        game_loaded = bool(getattr(state, "game_loaded", False))
        ui_state = str(getattr(state, "ui_state", ""))
        ov = getattr(state, "overworld", {}) or {}
        battle = getattr(state, "battle", {}) or {}
        in_battle = bool(battle.get("active", False))
        opp = battle.get("opponent") or {}
        opp_hp = int(opp["hp"]) if "hp" in opp else None
        opp_max_hp = int(opp["max_hp"]) if "max_hp" in opp else 0
        party = getattr(state, "party", []) or []
        party_hp = sum(int(p.get("hp", 0)) for p in party)
        dlg = (getattr(state, "dialogue_text", "") or "")[:40]

        if game_loaded and ui_state == "overworld":
            if "map_id" in ov and "x" in ov and "y" in ov:
                is_new = self.memory.record_visited_tile(int(ov["map_id"]), int(ov["x"]), int(ov["y"]), turn)
                if is_new:
                    self.repeat_tile_streak = 0
                else:
                    self.repeat_tile_streak += 1

        if game_loaded:
            bag = getattr(state, "bag", None) or {}
            if any(
                "parcel" in str(e.get("name") or "").lower() and int(e.get("qty", 0)) > 0
                for e in (bag.get("key_items") or [])
            ):
                self._had_parcel = True

        # Reward dealing battle damage and cleanly finishing battles with per-map decay & cap
        if game_loaded and in_battle and opp_hp is not None and opp_max_hp > 0:
            if self._prev_in_battle and self._prev_opp_hp is not None and opp_hp < self._prev_opp_hp:
                bmap = int(ov["map_id"]) if ov.get("map_id") is not None else -1
                prev_cleared = self._battles_cleared_by_map.get(bmap, 0)
                decay = 1.0 / (1.0 + 0.5 * prev_cleared)
                dmg_ratio = (self._prev_opp_hp - opp_hp) / float(opp_max_hp)
                raw_gain = round(max(1.0, dmg_ratio * 25.0) * decay, 2)
                cur_map_dmg = self._battle_damage_by_map.get(bmap, 0.0)
                capped_gain = min(raw_gain, max(0.0, 60.0 - cur_map_dmg))
                self._battle_damage_by_map[bmap] = round(cur_map_dmg + capped_gain, 2)
                self._battle_damage_reward = round(sum(self._battle_damage_by_map.values()), 2)
        elif game_loaded and self._prev_in_battle and not in_battle and party_hp > 0:
            bmap = int(self._prev_map_id) if self._prev_map_id is not None else -1
            prev_cnt = self._battles_cleared_by_map.get(bmap, 0)
            self._battles_cleared_by_map[bmap] = prev_cnt + 1
            self._battles_cleared += 1
            clear_bonus = (20.0, 10.0, 5.0)[prev_cnt] if prev_cnt < 3 else 0.0
            self._battles_cleared_reward = round(self._battles_cleared_reward + clear_bonus, 2)

        sig = (
            ui_state,
            ov.get("map_id"),
            ov.get("x"),
            ov.get("y"),
            opp_hp,
            party_hp,
            dlg,
        )
        if sig == self._prev_state_sig:
            self.stuck_action_streak += 1
        else:
            self.stuck_action_streak = 0
        self._prev_state_sig = sig
        self._prev_opp_hp = opp_hp if in_battle else None

        pos = (ov.get("map_id"), ov.get("x"), ov.get("y"))
        if game_loaded and not in_battle and pos[0] is not None:
            if pos == self._prev_pos:
                self.same_pos_streak += 1
            else:
                self.same_pos_streak = 0
            self._prev_pos = pos
            self._recent_positions.append(pos)
            if len(self._recent_positions) >= 6 and len(set(self._recent_positions)) <= 2:
                self.oscillation_streak += 1
            else:
                self.oscillation_streak = 0
        else:
            self.same_pos_streak = 0
            self.oscillation_streak = 0
        if not in_battle:
            self.clear_battle_blacklist()

        loop_penalty = self.current_loop_penalty()
        score = self.compute_progress_score(state)
        delta = round(score - self.last_score, 2)
        self.last_score = score

        if score > self.best_score:
            self.best_score = score
            self.turns_since_progress = 0
        else:
            self.turns_since_progress += 1

        # Only snapshot ring savestates when actively moving in clean overworld so stuck/locked states never overwrite good rings.
        can_snapshot = (
            ui_state == "overworld"
            and getattr(state, "can_move", True)
            and self.same_pos_streak < 5
            and self.stuck_action_streak < 5
        )
        savestate_path = self._maybe_save_ring_state(ts) if can_snapshot else None
        if can_snapshot and delta > 0:
            self._maybe_save_best_checkpoint(state, score)
        stuck_alert: str | None = None
        if ui_state == "battle" and self.stuck_action_streak >= 10:
            stuck_alert = (
                f"[SYSTEM: Battle state has not changed for {self.stuck_action_streak} turns. "
                "If on a sub-screen (Party/Bag/Summary), press B or tap the back arrow (236, 172); "
                "otherwise tap FIGHT (128, 96) + a move slot, or RUN (210, 160).]"
            )
        elif not in_battle and self.same_pos_streak >= 12:
            stuck_alert = (
                f"[SYSTEM: You have been at Map {ov.get('map_id')} ({ov.get('x')},{ov.get('y')}) for {self.same_pos_streak} turns without moving! "
                "STOP pressing A on any signpost/object in front of you and use go_to_connected_map or navigate_to to walk away.]"
            )
        elif self.turns_since_progress >= self.stuck_threshold_turns:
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
