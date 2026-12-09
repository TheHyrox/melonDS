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


def _is_choice_dialogue(text: str) -> bool:
    """Return True if dialogue text appears to present a Yes/No or menu choice."""
    low = (text or "").strip().lower()
    if not low:
        return False
    return "?" in low or any(
        cue in low for cue in ("yes", "no", "which", "choose", "forget", "learn", "nickname", "switch")
    )


def astar_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked: set[tuple[int, int]],
    max_nodes: int = 2500,
    blocked_edges: set[tuple[int, int, str]] | None = None,
) -> list[str] | None:
    """Find a 4-directional grid path from start to goal avoiding blocked tiles and directed blocked edges."""
    if start == goal:
        return []
    if goal in blocked:
        return None
    edge_blocks = blocked_edges or set()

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
            if (cur[0], cur[1], dname) in edge_blocks:
                continue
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

    def _step_or_inject(self, buttons: list[str], hold_frames: int, wait_frames: int = 4) -> None:
        """Execute input deterministically via step_action when supported, else fall back to inject_input + sleep."""
        try:
            res = self.mcp.call_tool(
                "step_action",
                {
                    "buttons": buttons,
                    "hold_frames": hold_frames,
                    "wait_frames": wait_frames,
                    "resume_after": True,
                },
            )
            if not res.get("isError"):
                import json as _json
                for blk in res.get("content", []):
                    if blk.get("type") == "text":
                        data = _json.loads(blk["text"])
                        if isinstance(data, dict) and data.get("ok") and "frames_stepped" in data:
                            return
        except Exception:
            pass
        self.mcp.call_tool("inject_input", {"buttons": buttons, "mode": "press", "frames": hold_frames})
        self._sleep_frames(hold_frames + wait_frames)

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
        opposite = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}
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
            prev_facing = state.overworld.get("facing") if state.game_loaded else None

            turning = bool(prev_facing and prev_facing != dname)
            if run:
                hold_frames = 12 if turning else 8
            else:
                hold_frames = 22 if turning else 16

            self._step_or_inject(buttons, hold_frames=hold_frames, wait_frames=4)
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
            new_facing = new_state.overworld.get("facing")

            if new_map != prev_map:
                completed += 1
                self.memory.record_visited_tile(new_map, new_x, new_y, turn_num)
                stopped_reason = f"map_changed:{prev_map}->{new_map}"
                state = new_state
                break

            if new_x == prev_x and new_y == prev_y:
                # If we only turned in place to face the target direction, step once more before declaring blocked.
                if prev_facing != dname and new_facing == dname:
                    self._step_or_inject(buttons, hold_frames=(8 if run else 16), wait_frames=4)
                    retry_state = self.ram.read_state()
                    if not retry_state.game_loaded or retry_state.ui_state != "overworld":
                        stopped_reason = f"ui_changed:{retry_state.ui_state}"
                        state = retry_state
                        break
                    new_map = retry_state.overworld.get("map_id")
                    new_x = retry_state.overworld.get("x")
                    new_y = retry_state.overworld.get("y")
                    new_state = retry_state
                    if new_map != prev_map:
                        completed += 1
                        self.memory.record_visited_tile(new_map, new_x, new_y, turn_num)
                        stopped_reason = f"map_changed:{prev_map}->{new_map}"
                        state = new_state
                        break

            if new_x == prev_x and new_y == prev_y:
                if prev_x is not None and prev_y is not None and prev_map is not None:
                    target_tx, target_ty = prev_x + dx, prev_y + dy
                    npc_blocking = any(
                        int(n.get("x", -999)) == target_tx and int(n.get("y", -999)) == target_ty
                        for n in (state.map_events.get("npcs") or [])
                    )
                    if not npc_blocking:
                        self.memory.mark_blocked_tile(prev_map, target_tx, target_ty)
                        if hasattr(self.memory, "mark_blocked_edge"):
                            self.memory.mark_blocked_edge(prev_map, prev_x, prev_y, dname)
                stopped_reason = "blocked"
                state = new_state
                break

            completed += 1
            # Detect 2-tile ledge jump: unmark middle tile and record reverse direction as blocked edge.
            if (
                prev_x is not None
                and prev_y is not None
                and new_x is not None
                and new_y is not None
                and (abs(new_x - prev_x) == 2 or abs(new_y - prev_y) == 2)
            ):
                mid_x = (prev_x + new_x) // 2
                mid_y = (prev_y + new_y) // 2
                self.memory.unmark_blocked_tile(new_map, mid_x, mid_y)
                if hasattr(self.memory, "mark_blocked_edge"):
                    self.memory.mark_blocked_edge(new_map, new_x, new_y, opposite[dname])

            self.memory.unmark_blocked_tile(new_map, new_x, new_y)
            if prev_x is not None and prev_y is not None and hasattr(self.memory, "unmark_blocked_edge"):
                self.memory.unmark_blocked_edge(prev_map, prev_x, prev_y, dname)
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

    def explore_direction(
        self,
        direction: str,
        max_steps: int = 16,
        run: bool = True,
        turn_num: int = 0,
    ) -> dict[str, Any]:
        """Push in a cardinal direction, sidestepping around trees/ledges/obstacles until map change or max_steps."""
        dname = direction.strip().capitalize()
        if dname not in VALID_DIRECTIONS:
            raise ValueError(f"Invalid direction {direction!r}; expected Up/Down/Left/Right")
        max_steps = max(1, min(32, int(max_steps)))
        perp_dirs = ["Left", "Right"] if dname in ("Up", "Down") else ["Up", "Down"]

        state = self.ram.read_state()
        if not state.game_loaded or state.ui_state != "overworld":
            return {
                "direction": dname,
                "steps_completed": 0,
                "stopped_reason": f"not_in_overworld:{state.ui_state}",
                "start_pos": None,
                "end_pos": None,
            }
        if not state.can_move:
            return {
                "direction": dname,
                "steps_completed": 0,
                "stopped_reason": f"cannot_move_in_state:{state.ui_state}",
                "start_pos": (state.overworld.get("map_id"), state.overworld.get("x"), state.overworld.get("y")),
                "end_pos": (state.overworld.get("map_id"), state.overworld.get("x"), state.overworld.get("y")),
            }

        start_map = state.overworld.get("map_id")
        start_x = state.overworld.get("x")
        start_y = state.overworld.get("y")
        start_pos = (start_map, start_x, start_y)
        total_steps = 0
        stopped_reason = "completed"
        perp_idx = 0

        while total_steps < max_steps:
            res = self.move_steps(dname, 1, run=run, turn_num=turn_num)
            total_steps += int(res.get("steps_completed", 0))
            reason = str(res.get("stopped_reason", "completed"))
            if reason.startswith(("map_changed:", "ui_changed:", "cannot_move_in_state:")):
                stopped_reason = reason
                break
            if reason == "blocked":
                # Try sidestepping around the obstacle, then resume primary direction.
                escaped = False
                for attempt in range(2):
                    sdir = perp_dirs[(perp_idx + attempt) % 2]
                    for _ in range(min(12, max(2, max_steps - total_steps))):
                        if total_steps >= max_steps:
                            break
                        sres = self.move_steps(sdir, 1, run=run, turn_num=turn_num)
                        total_steps += int(sres.get("steps_completed", 0))
                        sreason = str(sres.get("stopped_reason", "completed"))
                        if sreason.startswith("map_changed:") or sreason.startswith("ui_changed:"):
                            stopped_reason = sreason
                            escaped = True
                            break
                        if sreason == "blocked":
                            break
                        # Check if primary direction opened up after this sidestep.
                        probe = self.move_steps(dname, 1, run=run, turn_num=turn_num)
                        total_steps += int(probe.get("steps_completed", 0))
                        preason = str(probe.get("stopped_reason", "completed"))
                        if preason.startswith("map_changed:") or preason.startswith("ui_changed:"):
                            stopped_reason = preason
                            escaped = True
                            break
                        if preason == "completed":
                            perp_idx = (perp_idx + attempt) % 2
                            escaped = True
                            break
                    if escaped:
                        break
                if stopped_reason.startswith("map_changed:") or stopped_reason.startswith("ui_changed:"):
                    break
                if not escaped:
                    stopped_reason = "blocked_all_sides"
                    break

        end_state = self.ram.read_state()
        end_pos = (
            (end_state.overworld.get("map_id"), end_state.overworld.get("x"), end_state.overworld.get("y"))
            if end_state.game_loaded
            else None
        )
        return {
            "direction": dname,
            "steps_completed": total_steps,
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
        extra_blocked_edges: set[tuple[int, int, str]] | None = None,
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

        start_map = state.overworld.get("map_id")
        init_x = state.overworld.get("x")
        init_y = state.overworld.get("y")
        if start_map is None or init_x is None or init_y is None:
            return {
                "arrived": False,
                "steps_taken": 0,
                "reason": "overworld_coords_unavailable",
            }
        if abs(target_x - init_x) + abs(target_y - init_y) > 80:
            return {
                "arrived": False,
                "steps_taken": 0,
                "position": {"map_id": start_map, "x": init_x, "y": init_y},
                "reason": "target_out_of_map_range",
            }
        steps_taken = 0
        replans = 0

        while steps_taken < max_steps:
            cur_x = state.overworld.get("x")
            cur_y = state.overworld.get("y")
            if cur_x is None or cur_y is None:
                return {
                    "arrived": False,
                    "steps_taken": steps_taken,
                    "reason": "overworld_coords_unavailable",
                }
            if (cur_x, cur_y) == (target_x, target_y):
                return {
                    "arrived": True,
                    "steps_taken": steps_taken,
                    "position": {"map_id": start_map, "x": cur_x, "y": cur_y},
                    "reason": "arrived",
                }

            if hasattr(self.memory, "get_exploration_tiles"):
                _, blocked = self.memory.get_exploration_tiles(start_map, cur_x, cur_y, swarm=False)
                blocked = set(blocked)
            else:
                blocked = set(self.memory.get_blocked_tiles(start_map))
            terrain = getattr(state, "terrain", None) or {}
            terrain_blocked = {
                (int(t[0]), int(t[1]))
                for t in ((terrain.get("blocked_tiles") or []) + (terrain.get("water_tiles") or []))
                if (int(t[0]), int(t[1])) not in ((target_x, target_y), (cur_x, cur_y))
            }
            npc_blocked = {
                (int(n["x"]), int(n["y"]))
                for n in (state.map_events.get("npcs") or [])
                if (int(n["x"]), int(n["y"])) not in ((target_x, target_y), (cur_x, cur_y))
            }
            avoid_warps = {
                (int(w["x"]), int(w["y"]))
                for w in (state.map_events.get("warps") or [])
                if (int(w["x"]), int(w["y"])) not in ((target_x, target_y), (cur_x, cur_y))
            }
            blocked_edges = set(
                self.memory.get_blocked_edges(start_map, cur_x, cur_y)
                if hasattr(self.memory, "get_blocked_edges")
                else set()
            )
            if extra_blocked_edges:
                blocked_edges |= extra_blocked_edges
            _ledge_dir_map = {">": "Right", "<": "Left", "^": "Up", "v": "Down"}
            for ledge in (terrain.get("ledge_tiles") or []):
                if len(ledge) >= 3:
                    lx, ly = int(ledge[0]), int(ledge[1])
                    jdir = _ledge_dir_map.get(str(ledge[2]), str(ledge[2]))
                    for dname, (dx, dy) in VALID_DIRECTIONS.items():
                        if dname != jdir:
                            blocked_edges.add((lx - dx, ly - dy, dname))
                            blocked_edges.add((lx, ly, dname))
            all_blocked = blocked | terrain_blocked | npc_blocked | avoid_warps
            path = astar_path((cur_x, cur_y), (target_x, target_y), all_blocked, blocked_edges=blocked_edges)
            if not path and blocked:
                # Moving NPCs can temporarily poison blocked_tiles; retry ignoring stale memory blocks once.
                fallback_blocked = terrain_blocked | npc_blocked | avoid_warps
                fallback_path = astar_path((cur_x, cur_y), (target_x, target_y), fallback_blocked, blocked_edges=blocked_edges)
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
                    "position": {"map_id": start_map, "x": state.overworld.get("x"), "y": state.overworld.get("y")},
                    "reason": "too_many_obstacles",
                }

        cur_x = state.overworld.get("x")
        cur_y = state.overworld.get("y")
        cur_pos = (cur_x, cur_y)
        return {
            "arrived": cur_pos == (target_x, target_y),
            "steps_taken": steps_taken,
            "position": {"map_id": start_map, "x": cur_pos[0], "y": cur_pos[1]},
            "reason": "arrived" if cur_pos == (target_x, target_y) else "max_steps_reached",
        }

    def _check_warp_transition(
        self,
        start_map: int,
        direction: str | None = None,
        polls: int = 16,
    ) -> dict[str, Any] | None:
        """Poll briefly across a warp screen-fade (cutscene_or_locked) to confirm map change."""
        for i in range(max(1, polls)):
            cur = self.ram.read_state()
            cur_map = cur.overworld.get("map_id") if cur.game_loaded else None
            if cur.game_loaded and cur_map is not None and int(cur_map) != start_map:
                out: dict[str, Any] = {
                    "warped": True,
                    "from_map": start_map,
                    "to_map": int(cur_map),
                    "to_map_name": cur.overworld.get("map_name"),
                }
                if direction is not None:
                    out["direction"] = direction
                return out
            if cur.ui_state != "cutscene_or_locked" and i >= 1:
                break
            self._sleep_frames(15)
        return None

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

        start_map_raw = state.overworld.get("map_id")
        if start_map_raw is None:
            return {"warped": False, "reason": "overworld_coords_unavailable"}
        start_map = int(start_map_raw)
        nav = self.navigate_to(target_x, target_y, max_steps=max_steps, run=True, turn_num=turn_num)
        after_nav = self.ram.read_state()
        after_map = after_nav.overworld.get("map_id") if after_nav.game_loaded else None
        if after_nav.game_loaded and after_map is not None and int(after_map) != start_map:
            return {
                "warped": True,
                "from_map": start_map,
                "to_map": int(after_map),
                "to_map_name": after_nav.overworld.get("map_name"),
            }
        if nav.get("reason") == "ui_changed:cutscene_or_locked":
            warped = self._check_warp_transition(start_map)
            if warped is not None:
                return warped
        if not nav.get("arrived"):
            # If we stopped adjacent to the warp tile (e.g. door/stairs tile marked blocked), step into it directly.
            if after_nav.game_loaded and after_nav.ui_state == "overworld":
                ax_raw, ay_raw = after_nav.overworld.get("x"), after_nav.overworld.get("y")
                if ax_raw is not None and ay_raw is not None:
                    ax, ay = int(ax_raw), int(ay_raw)
                    if abs(ax - target_x) + abs(ay - target_y) == 1:
                        for dname, (dx, dy) in VALID_DIRECTIONS.items():
                            if (ax + dx, ay + dy) == (target_x, target_y):
                                res = self.move_steps(dname, count=1, turn_num=turn_num)
                                stopped = res.get("stopped_reason", "")
                                if "map_changed" in stopped or stopped == "ui_changed:cutscene_or_locked":
                                    warped = self._check_warp_transition(start_map, direction=dname)
                                    if warped is not None:
                                        return warped
                                break
            return {"warped": False, "reason": nav.get("reason", "could_not_reach_warp")}

        # Gen 4 doors/stairs often trigger 1 tile past the visual mat (e.g. Down for doors, Right/Left/Up for stairs).
        opposite = {"Down": "Up", "Up": "Down", "Left": "Right", "Right": "Left"}
        open_back_dirs: list[str] = []
        for dname in ("Down", "Right", "Left", "Up"):
            res = self.move_steps(dname, count=1, turn_num=turn_num)
            stopped = res.get("stopped_reason", "")
            if "map_changed" in stopped or stopped == "ui_changed:cutscene_or_locked":
                warped = self._check_warp_transition(start_map, direction=dname)
                if warped is not None:
                    return warped
                if stopped == "ui_changed:cutscene_or_locked":
                    return {"warped": False, "reason": "ui_changed:cutscene_or_locked"}
            elif res.get("steps_completed", 0) == 0:
                # Door/stairs fade animations can lag a few frames behind move_steps; poll briefly before trying another dir.
                warped = self._check_warp_transition(start_map, direction=dname, polls=3)
                if warped is not None:
                    return warped
            if res.get("steps_completed", 0) > 0:
                open_back_dirs.append(dname)
                # Stepped onto open floor instead of warp; step back to the warp mat
                back_res = self.move_steps(opposite[dname], count=1, turn_num=turn_num)
                back_stopped = back_res.get("stopped_reason", "")
                if "map_changed" in back_stopped or back_stopped == "ui_changed:cutscene_or_locked":
                    warped = self._check_warp_transition(start_map, direction=opposite[dname])
                    if warped is not None:
                        return warped
                else:
                    warped = self._check_warp_transition(start_map, direction=opposite[dname], polls=2)
                    if warped is not None:
                        return warped

        # Fallback: if we started already standing on (target_x, target_y) and none of the above triggered,
        # step off onto an open adjacent tile and back onto the warp tile once.
        if not open_back_dirs:
            return {"warped": False, "reason": "warp_not_triggered"}

        d_off = open_back_dirs[0]
        off_res = self.move_steps(d_off, count=1, turn_num=turn_num)
        off_stopped = off_res.get("stopped_reason", "")
        if "map_changed" in off_stopped or off_stopped == "ui_changed:cutscene_or_locked":
            warped = self._check_warp_transition(start_map, direction=d_off)
            if warped is not None:
                return warped
        if off_res.get("steps_completed", 0) > 0:
            d_on = opposite[d_off]
            on_res = self.move_steps(d_on, count=1, turn_num=turn_num)
            on_stopped = on_res.get("stopped_reason", "")
            if "map_changed" in on_stopped or on_stopped == "ui_changed:cutscene_or_locked":
                warped = self._check_warp_transition(start_map, direction=d_on)
                if warped is not None:
                    return warped
            warped = self._check_warp_transition(start_map, direction=d_on, polls=3)
            if warped is not None:
                return warped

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
        hold = max(4, min(120, int(hold_frames)))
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
        hold = max(4, min(120, int(hold_frames)))

        self.mcp.call_tool("inject_input", {"touch_x": tx, "touch_y": ty, "mode": "press", "frames": hold})
        self._sleep_frames(hold + 4)
        return {"tapped": {"x": tx, "y": ty}, "hold_frames": hold}

    def poll_state(
        self,
        predicate: Any,
        *,
        max_polls: int = 12,
        step_frames: int = 6,
    ) -> tuple[bool, Any]:
        """Poll RAM state until `predicate(state)` is truthy or `max_polls` is reached."""
        last_state = self.ram.read_state()
        for _ in range(max(1, int(max_polls))):
            if predicate(last_state):
                return True, last_state
            self._sleep_frames(step_frames)
            last_state = self.ram.read_state()
        return bool(predicate(last_state)), last_state

    def clear_dialogue_text(
        self,
        *,
        max_presses: int = 10,
        step_frames: int = 6,
        cancel_prompts: bool = False,
    ) -> tuple[list[str], Any]:
        """Advance/clear active dialogue boxes in RAM, recording unique messages."""
        messages: list[str] = []
        state = self.ram.read_state()
        for _ in range(max(1, int(max_presses))):
            if not getattr(state, "game_loaded", False):
                break
            dlg = str(getattr(state, "dialogue_text", "") or "").strip()
            if not dlg and getattr(state, "ui_state", "") != "dialogue":
                break
            if dlg:
                snippet = dlg[:140]
                if not messages or messages[-1] != snippet:
                    messages.append(snippet)
            dlg_lower = dlg.lower()
            btn = "A"
            if cancel_prompts and any(
                cue in dlg_lower for cue in ("nickname", "give a nickname", "yes", "no")
            ):
                btn = "B"
            self._step_or_inject([btn], hold_frames=4, wait_frames=step_frames)
            state = self.ram.read_state()
        return messages, state

    def advance_npc_dialogue(
        self,
        *,
        max_boxes: int = 16,
        step_frames: int = 6,
        stop_on_choice: bool = True,
    ) -> dict[str, Any]:
        """Advance multi-box NPC dialogue via RAM state checks, stopping on choice prompts or overworld return."""
        state = self.ram.read_state()
        if not getattr(state, "game_loaded", False):
            return {"completed": False, "error_code": "GAME_NOT_LOADED", "boxes_advanced": 0, "messages": []}

        def _is_clean_overworld(st: Any) -> bool:
            return (
                getattr(st, "game_loaded", False)
                and getattr(st, "ui_state", "") == "overworld"
                and bool(getattr(st, "can_move", False))
                and not str(getattr(st, "dialogue_text", "") or "").strip()
            )

        if _is_clean_overworld(state):
            return {
                "completed": True,
                "stopped_on_choice": False,
                "boxes_advanced": 0,
                "messages": [],
                "ui_state": "overworld",
                "can_move": True,
            }

        messages: list[str] = []
        boxes = 0
        stagnant = 0
        for _ in range(max(1, int(max_boxes))):
            dlg = str(getattr(state, "dialogue_text", "") or "").strip()
            if dlg:
                snippet = dlg[:140]
                if not messages or messages[-1] != snippet:
                    messages.append(snippet)
            if stop_on_choice and _is_choice_dialogue(dlg):
                return {
                    "completed": False,
                    "stopped_on_choice": True,
                    "choice_prompt": dlg,
                    "boxes_advanced": boxes,
                    "messages": messages,
                    "ui_state": getattr(state, "ui_state", ""),
                    "can_move": bool(getattr(state, "can_move", False)),
                }

            prev_ui = getattr(state, "ui_state", "")
            self._step_or_inject(["A"], hold_frames=4, wait_frames=step_frames)
            changed, after = self.poll_state(
                lambda st: (
                    _is_clean_overworld(st)
                    or str(getattr(st, "dialogue_text", "") or "").strip() != dlg
                    or getattr(st, "ui_state", "") != prev_ui
                ),
                max_polls=4,
                step_frames=step_frames,
            )
            boxes += 1
            state = after
            if _is_clean_overworld(state):
                return {
                    "completed": True,
                    "stopped_on_choice": False,
                    "boxes_advanced": boxes,
                    "messages": messages,
                    "ui_state": "overworld",
                    "can_move": True,
                }
            if changed:
                stagnant = 0
            else:
                stagnant += 1
                if stagnant >= 3:
                    return {
                        "completed": False,
                        "error_code": "DIALOGUE_STALLED",
                        "reason": "dialogue_did_not_advance",
                        "boxes_advanced": boxes,
                        "messages": messages,
                        "ui_state": getattr(state, "ui_state", ""),
                        "can_move": bool(getattr(state, "can_move", False)),
                    }

        return {
            "completed": False,
            "error_code": "MAX_BOXES_REACHED",
            "boxes_advanced": boxes,
            "messages": messages,
            "ui_state": getattr(state, "ui_state", ""),
            "can_move": bool(getattr(state, "can_move", False)),
        }

    def answer_yes_no(
        self,
        choice: str = "yes",
        *,
        step_frames: int = 6,
        advance_after: bool = True,
        max_post_boxes: int = 10,
    ) -> dict[str, Any]:
        """Select Yes or No in a Gen 4 dialogue choice box and verify the RAM transition."""
        norm = (choice or "").strip().lower()
        if norm not in ("yes", "no"):
            return {"answered": False, "error_code": "INVALID_CHOICE", "choice": choice}

        state = self.ram.read_state()
        if not getattr(state, "game_loaded", False):
            return {"answered": False, "error_code": "NOT_IN_PROMPT", "choice": norm, "ui_state": getattr(state, "ui_state", "")}

        dlg = str(getattr(state, "dialogue_text", "") or "").strip()
        ui = str(getattr(state, "ui_state", "") or "")
        if ui == "overworld" and bool(getattr(state, "can_move", False)) and not dlg:
            return {"answered": False, "error_code": "NOT_IN_PROMPT", "choice": norm, "ui_state": ui}

        def _prompt_changed(st: Any) -> bool:
            return (
                str(getattr(st, "dialogue_text", "") or "").strip() != dlg
                or str(getattr(st, "ui_state", "") or "") != ui
                or bool(getattr(st, "can_move", False)) != bool(getattr(state, "can_move", False))
            )

        primary = ["Up", "A"] if norm == "yes" else ["Down", "A"]
        fallback = ["A"] if norm == "yes" else ["B"]
        changed = False
        after = state
        for seq in (primary, fallback):
            self._step_or_inject(seq, hold_frames=4, wait_frames=step_frames)
            changed, after = self.poll_state(_prompt_changed, max_polls=4, step_frames=step_frames)
            if changed:
                break

        if not changed:
            return {
                "answered": False,
                "error_code": "PROMPT_DESYNC",
                "choice": norm,
                "ui_state": getattr(after, "ui_state", ""),
                "dialogue_text": str(getattr(after, "dialogue_text", "") or ""),
            }

        result: dict[str, Any] = {
            "answered": True,
            "choice": norm,
            "ui_state": getattr(after, "ui_state", ""),
            "can_move": bool(getattr(after, "can_move", False)),
            "messages": [],
        }
        if advance_after and not (
            getattr(after, "ui_state", "") == "overworld"
            and bool(getattr(after, "can_move", False))
            and not str(getattr(after, "dialogue_text", "") or "").strip()
        ):
            adv = self.advance_npc_dialogue(max_boxes=max_post_boxes, step_frames=step_frames, stop_on_choice=True)
            result["messages"] = adv.get("messages", [])
            result["ui_state"] = adv.get("ui_state", result["ui_state"])
            result["can_move"] = adv.get("can_move", result["can_move"])
            result["post_dialogue_completed"] = bool(adv.get("completed"))
        return result

    def switch_pokemon(self, slot: int) -> dict[str, Any]:
        """Switch to party slot (2..6) during a battle via touchscreen menu with RAM verification."""
        s = int(slot)
        if not (2 <= s <= 6):
            return {
                "switched": False,
                "error_code": "INVALID_SLOT",
                "reason": f"invalid_slot:{slot} (must be 2..6)",
            }

        profile = getattr(self.ram, "profile", None)
        menu_coords = getattr(profile, "battle_menu_coords", None) or {}
        poke_btn = menu_coords.get("POKEMON", {"x": 128, "y": 165})
        party_coords = getattr(profile, "party_switch_coords", None) or (
            (64, 48),
            (192, 48),
            (64, 96),
            (192, 96),
            (64, 144),
            (192, 144),
        )
        sx, sy = party_coords[s - 1]

        state = self.ram.read_state()
        if not getattr(state, "game_loaded", False):
            self.tap_screen(int(poke_btn["x"]), int(poke_btn["y"]), hold_frames=6)
            self._sleep_frames(20)
            self.tap_screen(int(sx), int(sy), hold_frames=6)
            self._sleep_frames(15)
            self.press_sequence(["A", "A"], hold_frames=6, delay_frames=10)
            return {
                "switched": True,
                "slot": s,
                "tapped_menu": poke_btn,
                "tapped_slot": {"x": int(sx), "y": int(sy)},
            }

        battle = getattr(state, "battle", None) or {}
        if not battle.get("active"):
            return {
                "switched": False,
                "error_code": "NOT_IN_BATTLE",
                "reason": f"not_in_battle:{getattr(state, 'ui_state', 'unknown')}",
            }

        msgs, state = self.clear_dialogue_text(max_presses=4, step_frames=4)
        self.tap_screen(int(poke_btn["x"]), int(poke_btn["y"]), hold_frames=6)
        if (getattr(state, "battle", None) or {}).get("menu_state") is not None:
            self.poll_state(
                lambda st: not (getattr(st, "battle", None) or {}).get("active")
                or (getattr(st, "battle", None) or {}).get("menu_state") == "party",
                max_polls=6,
                step_frames=4,
            )
        else:
            self._sleep_frames(8)

        self.tap_screen(int(sx), int(sy), hold_frames=6)
        self._sleep_frames(6)
        self.press_sequence(["A"], hold_frames=6, delay_frames=6)

        def _switch_done(st: Any) -> bool:
            if not getattr(st, "game_loaded", False):
                return True
            b = getattr(st, "battle", None) or {}
            if not b.get("active"):
                return True
            return int(b.get("active_party_slot", -1)) == s

        ok, after = self.poll_state(_switch_done, max_polls=8, step_frames=6)
        if not ok:
            more_msgs, after = self.clear_dialogue_text(max_presses=4, step_frames=4)
            msgs.extend(more_msgs)
            ok = _switch_done(after)

        after_battle = getattr(after, "battle", None) or {}
        if (
            not ok
            and getattr(after, "game_loaded", False)
            and after_battle.get("active")
            and int(after_battle.get("active_party_slot", -1)) != s
        ):
            self.press_sequence(["B", "B"], hold_frames=4, delay_frames=4)
            return {
                "switched": False,
                "slot": s,
                "error_code": "MENU_DESYNC",
                "reason": "switch_not_confirmed_in_ram",
                "ui_state": after.ui_state,
                "battle_messages": msgs[-4:],
            }

        return {
            "switched": True,
            "slot": s,
            "tapped_menu": poke_btn,
            "tapped_slot": {"x": int(sx), "y": int(sy)},
            "ui_state": after.ui_state,
            "battle_messages": msgs[-4:],
        }

    def wait_seconds(self, seconds: float) -> dict[str, Any]:
        """Wait for cutscenes, fades, or animations."""
        secs = max(0.1, min(5.0, float(seconds)))
        if self.frame_sleep > 0:
            time.sleep(secs)
        return {"waited_seconds": secs}
