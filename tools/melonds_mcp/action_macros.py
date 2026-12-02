#!/usr/bin/env python3
"""
High-level DS action macros built on top of melonDS MCP `inject_input` + RAM feedback.

Provides:
- `move_steps(direction, count, run)`
- `navigate_to(x, y, max_steps, run)` with A* pathfinding & blocked-tile learning
- `press_sequence(buttons, hold_frames, delay_frames)`
- `tap_screen(x, y, hold_frames)`
- `wait_seconds(seconds)`
"""

from __future__ import annotations

import heapq
import time
from typing import Any

VALID_DIRECTIONS: dict[str, tuple[int, int]] = {
    "Up": (0, -1),
    "Down": (0, 1),
    "Left": (-1, 0),
    "Right": (1, 0),
}

_DIR_CANONICAL = {k.lower(): k for k in VALID_DIRECTIONS}

VALID_BUTTONS = {
    "Up", "Down", "Left", "Right", "A", "B", "X", "Y",
}
_BTN_CANONICAL = {b.lower(): b for b in VALID_BUTTONS}


def _canonical_direction(direction: str) -> str:
    d = _DIR_CANONICAL.get(direction.strip().lower())
    if d is None:
        raise ValueError(f"Invalid direction {direction!r}; expected Up, Down, Left, or Right.")
    return d


def _canonical_button(btn: str) -> str:
    b = _BTN_CANONICAL.get(btn.strip().lower())
    if b is None:
        raise ValueError(f"Invalid DS button {btn!r}; expected one of {sorted(VALID_BUTTONS)}.")
    return b


def astar_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked: set[tuple[int, int]],
    max_nodes: int = 2500,
) -> list[str] | None:
    """Find a 4-directional grid path from start to goal avoiding blocked tiles."""
    if start == goal:
        return []
    if goal in blocked:
        return None

    min_x = min(start[0], goal[0]) - 20
    max_x = max(start[0], goal[0]) + 20
    min_y = min(start[1], goal[1]) - 20
    max_y = max(start[1], goal[1]) + 20

    def heuristic(pos: tuple[int, int]) -> int:
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    open_heap: list[tuple[int, int, tuple[int, int]]] = [(heuristic(start), 0, start)]
    came_from: dict[tuple[int, int], tuple[tuple[int, int], str]] = {}
    g_score: dict[tuple[int, int], int] = {start: 0}
    visited = 0

    while open_heap and visited < max_nodes:
        _, g, cur = heapq.heappop(open_heap)
        if cur == goal:
            dirs: list[str] = []
            node = goal
            while node != start:
                prev, dname = came_from[node]
                dirs.append(dname)
                node = prev
            dirs.reverse()
            return dirs

        if g > g_score.get(cur, 10**9):
            continue
        visited += 1

        for dname, (dx, dy) in VALID_DIRECTIONS.items():
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (min_x <= nxt[0] <= max_x and min_y <= nxt[1] <= max_y):
                continue
            if nxt in blocked:
                continue
            tentative_g = g + 1
            if tentative_g < g_score.get(nxt, 10**9):
                g_score[nxt] = tentative_g
                came_from[nxt] = (cur, dname)
                heapq.heappush(open_heap, (tentative_g + heuristic(nxt), tentative_g, nxt))

    return None


class ActionMacros:
    """High-level DS input wrappers with RAM-backed collision and state awareness."""

    def __init__(
        self,
        mcp_client: Any,
        ram_reader: Any,
        memory_store: Any,
        frame_sleep: float = 1.0 / 60.0,
    ) -> None:
        self.mcp = mcp_client
        self.ram = ram_reader
        self.memory = memory_store
        self.frame_sleep = frame_sleep

    def _get_frame_count(self) -> int | None:
        try:
            res = self.mcp.call_tool("get_status", {})
            for blk in res.get("content", []):
                if blk.get("type") == "text":
                    import json as _json
                    data = _json.loads(blk["text"])
                    if "frame_count" in data:
                        return int(data["frame_count"])
        except Exception:
            pass
        return None

    def _sleep_frames(self, frames: int) -> None:
        if self.frame_sleep <= 0 or frames <= 0:
            return
        start_fc = self._get_frame_count()
        if start_fc is not None:
            target_fc = start_fc + frames
            deadline = time.monotonic() + max(1.0, frames * 0.05)
            while time.monotonic() < deadline:
                cur_fc = self._get_frame_count()
                if cur_fc is None or cur_fc >= target_fc:
                    return
                time.sleep(0.005)
            return
        time.sleep(frames * self.frame_sleep)

    def move_steps(
        self,
        direction: str,
        count: int = 1,
        run: bool = False,
        turn_num: int = 0,
    ) -> dict[str, Any]:
        """Move `count` tiles in `direction` (1..20), stopping early on obstacles, warps, or battles."""
        dname = _canonical_direction(direction)
        dx, dy = VALID_DIRECTIONS[dname]
        steps_req = max(1, min(20, int(count)))
        hold_frames = 16
        buttons = [dname, "B"] if run else [dname]

        state = self.ram.read_state()
        if state.game_loaded and (state.ui_state != "overworld" or not state.can_move):
            return {
                "direction": dname,
                "steps_requested": steps_req,
                "steps_completed": 0,
                "stopped_reason": f"cannot_move_in_state:{state.ui_state}",
                "position": state.overworld,
            }

        start_pos = (
            (state.overworld.get("map_id"), state.overworld.get("x"), state.overworld.get("y"))
            if state.game_loaded
            else None
        )
        completed = 0
        stopped_reason = "completed"

        for _ in range(steps_req):
            prev_x = state.overworld.get("x") if state.game_loaded else None
            prev_y = state.overworld.get("y") if state.game_loaded else None
            prev_map = state.overworld.get("map_id") if state.game_loaded else None

            self.mcp.call_tool("inject_input", {"buttons": buttons, "mode": "press", "frames": hold_frames})
            self._sleep_frames(hold_frames + 4)

            new_state = self.ram.read_state()
            if not state.game_loaded:
                completed += 1
                state = new_state
                continue

            if not new_state.game_loaded or new_state.ui_state != "overworld":
                stopped_reason = f"ui_changed:{new_state.ui_state}"
                state = new_state
                break

            new_map = new_state.overworld.get("map_id")
            new_x = new_state.overworld.get("x")
            new_y = new_state.overworld.get("y")

            if new_map != prev_map:
                completed += 1
                self.memory.record_visited_tile(new_map, new_x, new_y, turn_num)
                stopped_reason = f"map_changed:{prev_map}->{new_map}"
                state = new_state
                break

            if new_x == prev_x and new_y == prev_y:
                if prev_x is not None and prev_y is not None and prev_map is not None:
                    self.memory.mark_blocked_tile(prev_map, prev_x + dx, prev_y + dy)
                stopped_reason = "blocked"
                state = new_state
                break

            completed += 1
            self.memory.unmark_blocked_tile(new_map, new_x, new_y)
            self.memory.record_visited_tile(new_map, new_x, new_y, turn_num)
            state = new_state

        end_pos = (
            (state.overworld.get("map_id"), state.overworld.get("x"), state.overworld.get("y"))
            if state.game_loaded
            else None
        )
        return {
            "direction": dname,
            "steps_requested": steps_req,
            "steps_completed": completed,
            "stopped_reason": stopped_reason,
            "start_pos": start_pos,
            "end_pos": end_pos,
        }

    def navigate_to(
        self,
        target_x: int,
        target_y: int,
        max_steps: int = 30,
        run: bool = False,
        turn_num: int = 0,
    ) -> dict[str, Any]:
        """Navigate to (target_x, target_y) on the current map using A* and RAM feedback."""
        max_steps = max(1, min(60, int(max_steps)))
        state = self.ram.read_state()
        if not state.game_loaded or state.ui_state != "overworld":
            return {
                "arrived": False,
                "steps_taken": 0,
                "reason": f"cannot_navigate_in_state:{state.ui_state}",
            }

        start_map = state.overworld["map_id"]
        steps_taken = 0
        replans = 0

        while steps_taken < max_steps:
            cur_x = state.overworld["x"]
            cur_y = state.overworld["y"]
            if (cur_x, cur_y) == (target_x, target_y):
                return {
                    "arrived": True,
                    "steps_taken": steps_taken,
                    "position": {"map_id": start_map, "x": cur_x, "y": cur_y},
                    "reason": "arrived",
                }

            blocked = self.memory.get_blocked_tiles(start_map)
            path = astar_path((cur_x, cur_y), (target_x, target_y), blocked)
            if not path and blocked:
                # Moving NPCs can temporarily poison blocked_tiles; retry ignoring stale blocks once.
                fallback_path = astar_path((cur_x, cur_y), (target_x, target_y), set())
                if fallback_path:
                    cx_f, cy_f = cur_x, cur_y
                    for d_f in fallback_path:
                        dx_f, dy_f = VALID_DIRECTIONS[d_f]
                        cx_f += dx_f
                        cy_f += dy_f
                        self.memory.unmark_blocked_tile(start_map, cx_f, cy_f)
                    path = fallback_path
            if not path:
                return {
                    "arrived": False,
                    "steps_taken": steps_taken,
                    "position": {"map_id": start_map, "x": cur_x, "y": cur_y},
                    "reason": "no_path_found",
                }

            replan_needed = False
            for dname in path:
                if steps_taken >= max_steps:
                    break
                res = self.move_steps(dname, count=1, run=run, turn_num=turn_num)
                steps_taken += res["steps_completed"]
                if res["stopped_reason"] == "blocked":
                    replans += 1
                    replan_needed = True
                    state = self.ram.read_state()
                    break
                if res["stopped_reason"] != "completed":
                    return {
                        "arrived": False,
                        "steps_taken": steps_taken,
                        "reason": res["stopped_reason"],
                    }
            state = self.ram.read_state()
            if not state.game_loaded or state.overworld.get("map_id") != start_map:
                return {
                    "arrived": False,
                    "steps_taken": steps_taken,
                    "reason": "map_or_state_changed",
                }
            if replan_needed and replans > 3:
                return {
                    "arrived": False,
                    "steps_taken": steps_taken,
                    "position": {"map_id": start_map, "x": state.overworld["x"], "y": state.overworld["y"]},
                    "reason": "too_many_obstacles",
                }

        cur_pos = (state.overworld["x"], state.overworld["y"])
        return {
            "arrived": cur_pos == (target_x, target_y),
            "steps_taken": steps_taken,
            "position": {"map_id": start_map, "x": cur_pos[0], "y": cur_pos[1]},
            "reason": "arrived" if cur_pos == (target_x, target_y) else "max_steps_reached",
        }

    def enter_warp(
        self,
        target_x: int,
        target_y: int,
        max_steps: int = 30,
        turn_num: int = 0,
    ) -> dict[str, Any]:
        """Walk onto a warp/stairs/door tile (x, y) and take the extra step into it to trigger the map transition."""
        state = self.ram.read_state()
        if not state.game_loaded or state.ui_state != "overworld":
            return {"warped": False, "reason": f"not_in_overworld:{state.ui_state}"}

        start_map = int(state.overworld["map_id"])
        nav = self.navigate_to(target_x, target_y, max_steps=max_steps, turn_num=turn_num)
        after_nav = self.ram.read_state()
        if after_nav.game_loaded and int(after_nav.overworld["map_id"]) != start_map:
            return {
                "warped": True,
                "from_map": start_map,
                "to_map": int(after_nav.overworld["map_id"]),
                "to_map_name": after_nav.overworld.get("map_name"),
            }
        if not nav.get("arrived"):
            return {"warped": False, "reason": nav.get("reason", "could_not_reach_warp")}

        # Gen 4 doors/stairs often trigger 1 tile past the visual mat (e.g. Down for doors, Right/Left/Up for stairs).
        opposite = {"Down": "Up", "Up": "Down", "Left": "Right", "Right": "Left"}
        for dname in ("Down", "Right", "Left", "Up"):
            res = self.move_steps(dname, count=1, turn_num=turn_num)
            if "map_changed" in res.get("stopped_reason", ""):
                cur = self.ram.read_state()
                return {
                    "warped": True,
                    "direction": dname,
                    "from_map": start_map,
                    "to_map": int(cur.overworld["map_id"]) if cur.game_loaded else None,
                    "to_map_name": cur.overworld.get("map_name") if cur.game_loaded else None,
                }
            if res.get("steps_completed", 0) > 0:
                # Stepped onto open floor instead of warp; step back to the warp mat
                self.move_steps(opposite[dname], count=1, turn_num=turn_num)

        return {"warped": False, "reason": "warp_not_triggered"}

    def press_sequence(
        self,
        buttons: list[str],
        hold_frames: int = 6,
        delay_frames: int = 10,
    ) -> dict[str, Any]:
        """Press a sequence of DS buttons one after another."""
        if not buttons:
            raise ValueError("buttons list cannot be empty")
        hold = max(1, min(120, int(hold_frames)))
        delay = max(0, min(120, int(delay_frames)))
        seq = [_canonical_button(b) for b in buttons[:20]]

        for btn in seq:
            self.mcp.call_tool("inject_input", {"buttons": [btn], "mode": "press", "frames": hold})
            self._sleep_frames(hold + delay)

        return {"pressed": seq, "count": len(seq), "hold_frames": hold}

    def tap_screen(self, x: int, y: int, hold_frames: int = 6) -> dict[str, Any]:
        """Tap the DS bottom touchscreen at (x in 0..255, y in 0..191)."""
        tx = max(0, min(255, int(x)))
        ty = max(0, min(191, int(y)))
        hold = max(1, min(120, int(hold_frames)))

        self.mcp.call_tool("inject_input", {"touch_x": tx, "touch_y": ty, "mode": "press", "frames": hold})
        self._sleep_frames(hold + 4)
        return {"tapped": {"x": tx, "y": ty}, "hold_frames": hold}

    def wait_seconds(self, seconds: float) -> dict[str, Any]:
        """Wait for cutscenes, fades, or animations."""
        secs = max(0.1, min(5.0, float(seconds)))
        if self.frame_sleep > 0:
            time.sleep(secs)
        return {"waited_seconds": secs}
