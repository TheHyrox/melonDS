#!/usr/bin/env python3
"""
Deterministic, game-agnostic overworld navigator for Gen 4 / Gen 5 Pokémon.

Separates seamless `open_borders` (walkable map edges) from `warps` (doors, stairs,
caves, gatehouses) and verifies every map transition directly against RAM.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

from action_macros import VALID_DIRECTIONS, _canonical_direction
from game_profiles import get_profile
from map_tiers import map_tier


def _match_by_name_or_id(
    query: str,
    items: list[dict[str, Any]],
    name_key: str,
    id_key: str,
) -> dict[str, Any] | None:
    """Match a target name or numeric ID against candidate exits (exact then substring)."""
    q = query.strip().lower()
    if not q:
        return None
    if q.isdigit():
        qid = int(q)
        for item in items:
            if item.get(id_key) is not None and int(item[id_key]) == qid:
                return item
    for item in items:
        name = str(item.get(name_key) or "").strip().lower()
        if name == q:
            return item
    for item in items:
        name = str(item.get(name_key) or "").strip().lower()
        if q in name or (name and name in q):
            return item
    return None


def _all_matching_warps(query: str, warps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return all RAM warps matching `query`, preferring exact matches."""
    q = query.strip().lower()
    if not q:
        return []
    if q.isdigit():
        qid = int(q)
        return [w for w in warps if w.get("dest_map_id") is not None and int(w["dest_map_id"]) == qid]
    exact = [w for w in warps if str(w.get("dest_map_name") or "").strip().lower() == q]
    if exact:
        return exact
    return [
        w
        for w in warps
        if q in str(w.get("dest_map_name") or "").strip().lower()
    ]


class OverworldNavigator:
    """Deterministic overworld navigation over open borders, warps, and interactables."""

    def __init__(self, macros: Any, library: Any, memory: Any) -> None:
        self.macros = macros
        self.library = library
        self.memory = memory

    def _blocked_and_warps(
        self,
        state: Any,
        cur_map: int,
        px: int,
        py: int,
    ) -> tuple[set[tuple[int, int]], set[tuple[int, int]], set[tuple[int, int]]]:
        if hasattr(self.memory, "get_exploration_tiles"):
            _, mem_blocked = self.memory.get_exploration_tiles(cur_map, px, py, swarm=False)
            blocked = set(mem_blocked)
        else:
            blocked = set(self.memory.get_blocked_tiles(cur_map))
        terrain = getattr(state, "terrain", None) or {}
        blocked |= {
            (int(t[0]), int(t[1]))
            for t in ((terrain.get("blocked_tiles") or []) + (terrain.get("water_tiles") or []))
        }
        warps = {
            (int(w["x"]), int(w["y"]))
            for w in (state.map_events.get("warps") or [])
        }
        npcs = {
            (int(n["x"]), int(n["y"]))
            for n in (state.map_events.get("npcs") or [])
        }
        return blocked, warps, npcs

    def _other_border_edges(self, start_map: int, target_id: int) -> set[tuple[int, int, str]]:
        """Return directed (x, y, direction) edges for all open borders on `start_map` except `target_id`."""
        edges: set[tuple[int, int, str]] = set()
        if self.library is None or not hasattr(self.library, "get_open_borders"):
            return edges
        for ob in self.library.get_open_borders(start_map) or []:
            if int(ob.get("target_map_id", -1)) == target_id:
                continue
            bdir = str(ob.get("direction") or "")
            if not bdir:
                continue
            x_lo, x_hi = int(ob["x_range"][0]), int(ob["x_range"][1])
            y_lo, y_hi = int(ob["y_range"][0]), int(ob["y_range"][1])
            for bx in range(min(x_lo, x_hi), max(x_lo, x_hi) + 1):
                for by in range(min(y_lo, y_hi), max(y_lo, y_hi) + 1):
                    edges.add((bx, by, bdir))
        return edges

    def _safe_step(
        self,
        direction: str,
        avoid_warps: set[tuple[int, int]],
        npc_coords: set[tuple[int, int]],
        turn_num: int,
        avoid_edges: set[tuple[int, int, str]] | None = None,
    ) -> tuple[dict[str, Any], Any]:
        """Take 1 step in `direction`, refusing to step onto warp tiles, NPCs, or non-target borders."""
        cur = self.macros.ram.read_state()
        if not cur.game_loaded or cur.ui_state != "overworld":
            return {"steps_completed": 0, "stopped_reason": f"ui_changed:{cur.ui_state}"}, cur
        cx = int(cur.overworld.get("x", 0))
        cy = int(cur.overworld.get("y", 0))
        dx, dy = VALID_DIRECTIONS[direction]
        nxt = (cx + dx, cy + dy)
        if nxt in avoid_warps or nxt in npc_coords or (avoid_edges and (cx, cy, direction) in avoid_edges):
            return {"steps_completed": 0, "stopped_reason": "blocked"}, cur
        res = self.macros.move_steps(direction, count=1, run=True, turn_num=turn_num)
        after = self.macros.ram.read_state()
        return res, after

    def _cross_open_border(
        self,
        state: Any,
        border: dict[str, Any],
        max_steps: int,
        turn_num: int,
    ) -> dict[str, Any]:
        start_map = int(state.overworld["map_id"])
        px = int(state.overworld.get("x", 0))
        py = int(state.overworld.get("y", 0))
        direction = str(border["direction"])
        target_id = int(border["target_map_id"])
        target_name = str(border.get("target_map_name") or self.library.get_map_name(target_id))

        blocked, avoid_warps, npc_coords = self._blocked_and_warps(state, start_map, px, py)
        avoid_border_edges = self._other_border_edges(start_map, target_id)
        _ledge_dir_map = {">": "Right", "<": "Left", "^": "Up", "v": "Down"}
        for ledge in ((getattr(state, "terrain", None) or {}).get("ledge_tiles") or []):
            if len(ledge) >= 3:
                lx, ly = int(ledge[0]), int(ledge[1])
                jdir = _ledge_dir_map.get(str(ledge[2]), str(ledge[2]))
                for dname, (dx, dy) in VALID_DIRECTIONS.items():
                    if dname != jdir:
                        avoid_border_edges.add((lx - dx, ly - dy, dname))
                        avoid_border_edges.add((lx, ly, dname))
        x_lo, x_hi = int(border["x_range"][0]), int(border["x_range"][1])
        y_lo, y_hi = int(border["y_range"][0]), int(border["y_range"][1])

        candidates = [
            (bx, by)
            for bx in range(min(x_lo, x_hi), max(x_lo, x_hi) + 1)
            for by in range(min(y_lo, y_hi), max(y_lo, y_hi) + 1)
            if (bx, by) not in avoid_warps and (bx, by) not in blocked
        ]
        if not candidates:
            candidates = [((x_lo + x_hi) // 2, (y_lo + y_hi) // 2)]
        candidates.sort(key=lambda pos: abs(pos[0] - px) + abs(pos[1] - py))

        steps_taken = 0
        for bx, by in candidates[:3]:
            if steps_taken >= max_steps:
                break
            nav_budget = min(max_steps - steps_taken, 35)
            if avoid_border_edges:
                try:
                    nav = self.macros.navigate_to(
                        bx, by, max_steps=nav_budget, run=True, turn_num=turn_num,
                        extra_blocked_edges=avoid_border_edges,
                    )
                except TypeError:
                    nav = self.macros.navigate_to(bx, by, max_steps=nav_budget, run=True, turn_num=turn_num)
            else:
                nav = self.macros.navigate_to(bx, by, max_steps=nav_budget, run=True, turn_num=turn_num)
            steps_taken += int(nav.get("steps_taken", 0))
            cur = self.macros.ram.read_state()
            if not cur.game_loaded or cur.ui_state != "overworld":
                return {
                    "arrived": False,
                    "via": "open_border",
                    "from_map_id": start_map,
                    "target_map_id": target_id,
                    "target_map_name": target_name,
                    "steps_taken": steps_taken,
                    "reason": f"ui_changed:{cur.ui_state}",
                }
            cur_map = int(cur.overworld.get("map_id", start_map))
            if cur_map != start_map:
                return {
                    "arrived": cur_map == target_id,
                    "via": "open_border",
                    "from_map_id": start_map,
                    "to_map_id": cur_map,
                    "to_map_name": cur.overworld.get("map_name") or self.library.get_map_name(cur_map),
                    "steps_taken": steps_taken,
                    "reason": "crossed_border" if cur_map == target_id else f"crossed_into_other_map:{cur_map}",
                }
            if nav.get("arrived"):
                break

        # Push across the border in `direction`, sidestepping obstacles/doors until `map_id` changes in RAM.
        mid_x = (x_lo + x_hi) // 2
        mid_y = (y_lo + y_hi) // 2
        perp_dirs = ["Left", "Right"] if direction in ("Up", "Down") else ["Up", "Down"]
        perp_idx = 0

        while steps_taken < max_steps:
            cur = self.macros.ram.read_state()
            if not cur.game_loaded or cur.ui_state != "overworld":
                return {
                    "arrived": False,
                    "via": "open_border",
                    "from_map_id": start_map,
                    "target_map_id": target_id,
                    "target_map_name": target_name,
                    "steps_taken": steps_taken,
                    "reason": f"ui_changed:{cur.ui_state}",
                }
            cx = int(cur.overworld.get("x", 0))
            cy = int(cur.overworld.get("y", 0))
            if direction in ("Up", "Down"):
                perp_dirs = ["Left", "Right"] if cx > mid_x else ["Right", "Left"]
            else:
                perp_dirs = ["Up", "Down"] if cy > mid_y else ["Down", "Up"]

            res, after = self._safe_step(direction, avoid_warps, npc_coords, turn_num, avoid_edges=avoid_border_edges)
            steps_taken += int(res.get("steps_completed", 0))
            if not after.game_loaded or after.ui_state != "overworld":
                return {
                    "arrived": False,
                    "via": "open_border",
                    "from_map_id": start_map,
                    "target_map_id": target_id,
                    "target_map_name": target_name,
                    "steps_taken": steps_taken,
                    "reason": f"ui_changed:{after.ui_state}",
                }
            after_map = int(after.overworld.get("map_id", start_map))
            if after_map != start_map:
                return {
                    "arrived": after_map == target_id,
                    "via": "open_border",
                    "from_map_id": start_map,
                    "to_map_id": after_map,
                    "to_map_name": after.overworld.get("map_name") or self.library.get_map_name(after_map),
                    "steps_taken": steps_taken,
                    "reason": "crossed_border" if after_map == target_id else f"crossed_into_other_map:{after_map}",
                }

            if res.get("stopped_reason") == "blocked":
                escaped = False
                for attempt in range(2):
                    sdir = perp_dirs[(perp_idx + attempt) % 2]
                    for _ in range(min(10, max_steps - steps_taken)):
                        if steps_taken >= max_steps:
                            break
                        sres, safter = self._safe_step(sdir, avoid_warps, npc_coords, turn_num, avoid_edges=avoid_border_edges)
                        steps_taken += int(sres.get("steps_completed", 0))
                        if not safter.game_loaded or safter.ui_state != "overworld":
                            return {
                                "arrived": False,
                                "via": "open_border",
                                "from_map_id": start_map,
                                "target_map_id": target_id,
                                "target_map_name": target_name,
                                "steps_taken": steps_taken,
                                "reason": f"ui_changed:{safter.ui_state}",
                            }
                        smap = int(safter.overworld.get("map_id", start_map))
                        if smap != start_map:
                            return {
                                "arrived": smap == target_id,
                                "via": "open_border",
                                "from_map_id": start_map,
                                "to_map_id": smap,
                                "to_map_name": safter.overworld.get("map_name") or self.library.get_map_name(smap),
                                "steps_taken": steps_taken,
                                "reason": "crossed_border" if smap == target_id else f"crossed_into_other_map:{smap}",
                            }
                        if sres.get("stopped_reason") == "blocked":
                            break
                        pres, pafter = self._safe_step(direction, avoid_warps, npc_coords, turn_num, avoid_edges=avoid_border_edges)
                        steps_taken += int(pres.get("steps_completed", 0))
                        if not pafter.game_loaded or pafter.ui_state != "overworld":
                            return {
                                "arrived": False,
                                "via": "open_border",
                                "from_map_id": start_map,
                                "target_map_id": target_id,
                                "target_map_name": target_name,
                                "steps_taken": steps_taken,
                                "reason": f"ui_changed:{pafter.ui_state}",
                            }
                        pmap = int(pafter.overworld.get("map_id", start_map))
                        if pmap != start_map:
                            return {
                                "arrived": pmap == target_id,
                                "via": "open_border",
                                "from_map_id": start_map,
                                "to_map_id": pmap,
                                "to_map_name": pafter.overworld.get("map_name") or self.library.get_map_name(pmap),
                                "steps_taken": steps_taken,
                                "reason": "crossed_border" if pmap == target_id else f"crossed_into_other_map:{pmap}",
                            }
                        if pres.get("stopped_reason") == "completed":
                            perp_idx = (perp_idx + attempt) % 2
                            escaped = True
                            break
                    if escaped:
                        break
                if not escaped:
                    return {
                        "arrived": False,
                        "via": "open_border",
                        "from_map_id": start_map,
                        "target_map_id": target_id,
                        "target_map_name": target_name,
                        "steps_taken": steps_taken,
                        "reason": "blocked_before_border",
                    }

        return {
            "arrived": False,
            "via": "open_border",
            "from_map_id": start_map,
            "target_map_id": target_id,
            "target_map_name": target_name,
            "steps_taken": steps_taken,
            "reason": "max_steps_reached_without_border_crossing",
        }

    def go_to_connected_map(
        self,
        target_map_name: str,
        max_steps: int = 48,
        turn_num: int = 0,
    ) -> dict[str, Any]:
        """Navigate deterministically to a connected map via an open border or warp."""
        state = self.macros.ram.read_state()
        if not state.game_loaded or state.ui_state != "overworld":
            return {"arrived": False, "reason": f"not_in_overworld:{state.ui_state}"}

        cur_map = int(state.overworld["map_id"])
        open_borders = self.library.get_open_borders(cur_map)
        border = _match_by_name_or_id(
            target_map_name,
            open_borders,
            name_key="target_map_name",
            id_key="target_map_id",
        )
        if border is not None:
            return self._cross_open_border(state, border, max_steps=max_steps, turn_num=turn_num)

        warps = state.map_events.get("warps") or []
        matching_warps = _all_matching_warps(target_map_name, warps)
        if matching_warps:
            px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
            w = min(matching_warps, key=lambda item: abs(int(item["x"]) - px) + abs(int(item["y"]) - py))
            res = self.macros.enter_warp(int(w["x"]), int(w["y"]), max_steps=max_steps, turn_num=turn_num)
            return {
                "arrived": bool(res.get("warped")),
                "via": "warp",
                "from_map_id": cur_map,
                "to_map_id": res.get("to_map"),
                "to_map_name": res.get("to_map_name") or w.get("dest_map_name"),
                "reason": "warped" if res.get("warped") else res.get("reason", "warp_failed"),
            }

        return {
            "arrived": False,
            "reason": "not_connected",
            "requested_target": target_map_name,
            "available_open_borders": [b.get("target_map_name") for b in open_borders],
            "available_warps": [w.get("dest_map_name") for w in warps],
        }

    def enter_building(
        self,
        building_name: str,
        max_steps: int = 40,
        turn_num: int = 0,
    ) -> dict[str, Any]:
        """Enter a building door, cave, stairs, or exit warp matching `building_name`."""
        state = self.macros.ram.read_state()
        if not state.game_loaded or state.ui_state != "overworld":
            return {"entered": False, "reason": f"not_in_overworld:{state.ui_state}"}

        cur_map = int(state.overworld["map_id"])
        px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
        warps = state.map_events.get("warps") or []
        if not warps:
            return {"entered": False, "reason": "no_warps_on_map"}

        q = building_name.strip().lower()
        matches = _all_matching_warps(building_name, warps)
        if not matches and q in ("exit", "outside", "leave", "door"):
            matches = list(warps)
        if not matches:
            return {
                "entered": False,
                "reason": "building_not_found",
                "requested_building": building_name,
                "available_buildings": [w.get("dest_map_name") for w in warps],
            }

        target_warp = min(matches, key=lambda w: abs(int(w["x"]) - px) + abs(int(w["y"]) - py))
        res = self.macros.enter_warp(
            int(target_warp["x"]),
            int(target_warp["y"]),
            max_steps=max_steps,
            turn_num=turn_num,
        )
        warped = bool(res.get("warped"))
        to_map_id = res.get("to_map")
        to_map_name = res.get("to_map_name")
        if not warped and res.get("reason") == "ui_changed:cutscene_or_locked":
            after = self.macros.ram.read_state()
            after_map = after.overworld.get("map_id") if after.game_loaded else None
            if after.game_loaded and after_map is not None and int(after_map) != cur_map:
                warped = True
                to_map_id = int(after_map)
                to_map_name = after.overworld.get("map_name")
        return {
            "entered": warped,
            "building_name": target_warp.get("dest_map_name"),
            "from_map_id": cur_map,
            "to_map_id": to_map_id,
            "to_map_name": to_map_name,
            "reason": "entered" if warped else res.get("reason", "warp_failed"),
        }

    def interact_target(
        self,
        x: int,
        y: int,
        max_steps: int = 30,
        turn_num: int = 0,
        ram: Any | None = None,
    ) -> dict[str, Any]:
        """Walk adjacent to (x, y), face it, and press A to interact."""
        ram_reader = ram or self.macros.ram
        state = ram_reader.read_state()
        if not state.game_loaded or state.ui_state != "overworld":
            return {"interacted": False, "reason": f"not_in_overworld:{state.ui_state}"}

        cur_map = int(state.overworld["map_id"])
        px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
        tx, ty = int(x), int(y)
        blocked, avoid_warps, _ = self._blocked_and_warps(state, cur_map, px, py)

        opposite = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}
        adj: list[tuple[int, int, str]] = []
        for dname, (dx, dy) in VALID_DIRECTIONS.items():
            ax, ay = tx + dx, ty + dy
            if (ax, ay) == (px, py) or ((ax, ay) not in blocked and (ax, ay) not in avoid_warps):
                adj.append((ax, ay, opposite[dname]))
        if not adj:
            return {"interacted": False, "target": {"x": tx, "y": ty}, "reason": "no_adjacent_tile"}

        adj.sort(key=lambda item: abs(item[0] - px) + abs(item[1] - py))
        ax, ay, face_dir = adj[0]
        if (ax, ay) != (px, py):
            nav = self.macros.navigate_to(ax, ay, max_steps=max_steps, run=False, turn_num=turn_num)
            if not nav.get("arrived"):
                return {
                    "interacted": False,
                    "target": {"x": tx, "y": ty},
                    "reason": nav.get("reason", "nav_failed"),
                }

        self.macros.press_sequence([face_dir, "A"], hold_frames=4, delay_frames=6)
        after = ram_reader.read_state()
        return {
            "interacted": True,
            "target": {"x": tx, "y": ty},
            "facing": face_dir,
            "ui_state": after.ui_state,
            "dialogue_text": after.dialogue_text,
        }


def format_typed_exits(state: Any, library: Any, memory: Any) -> list[str]:
    """Format current map exits as two distinct lists: Open Road Exits vs Building Doors / Warps."""
    cur_map = state.overworld.get("map_id") if state.game_loaded else None
    if cur_map is None:
        return []
    cur_map_int = int(cur_map)
    visited_maps = memory.get_visited_maps() if hasattr(memory, "get_visited_maps") else set()

    lines: list[str] = []
    open_borders = library.get_open_borders(cur_map_int) if library is not None else []
    if open_borders:
        border_items = []
        for b in open_borders:
            tid = int(b["target_map_id"])
            tag = "visited" if tid in visited_maps else "unvisited"
            compass = b.get("compass") or b.get("direction") or "?"
            tname = b.get("target_map_name") or library.get_map_name(tid)
            border_items.append(f"{compass} -> {tname} (Map {tid}, {tag})")
        lines.append("Open Road Exits (use go_to_connected_map): " + " | ".join(border_items))
    else:
        lines.append("Open Road Exits (use go_to_connected_map): none (indoor/cave map)")

    warps = state.map_events.get("warps") or []
    if warps:
        warp_items = []
        for w in warps[:8]:
            tid = int(w["dest_map_id"])
            tag = "visited" if tid in visited_maps else "unvisited"
            wname = w.get("dest_map_name") or (library.get_map_name(tid) if library else f"Map {tid}")
            warp_items.append(f"{wname} (Map {tid}) @ ({w['x']},{w['y']}) [{tag}]")
        lines.append("Building Doors / Warps (use enter_building): " + " | ".join(warp_items))
    else:
        lines.append("Building Doors / Warps (use enter_building): none")

    return lines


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


def collect_exploration_grid(
    state: Any,
    memory: Any,
    map_id: int,
    px: int,
    py: int,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]], dict[str, Any]]:
    """Return `(visited, blocked, terrain)` for `(map_id, px, py)` with live terrain obstacles merged."""
    if hasattr(memory, "get_exploration_tiles"):
        visited, blk = memory.get_exploration_tiles(map_id, px, py, swarm=False)
        blocked = set(blk)
    else:
        visited = memory.get_visited_tiles(map_id)
        blocked = set(memory.get_blocked_tiles(map_id))
    terrain = getattr(state, "terrain", None) or {}
    blocked |= {
        (int(t[0]), int(t[1]))
        for t in ((terrain.get("blocked_tiles") or []) + (terrain.get("water_tiles") or []))
    }
    return visited, blocked, terrain


def recover_blocked_overworld_streak(
    macros: Any,
    memory: Any,
    map_id: int,
    px: int,
    py: int,
    blocked_streak: int,
) -> bool:
    """Press A/B and clear stale adjacent blocked-tile memory every 6 blocked overworld turns."""
    if blocked_streak < 6 or (blocked_streak % 6) != 0:
        return False
    seq = ["B", "B"] if (blocked_streak % 12) == 6 else ["A", "A"]
    macros.press_sequence(seq, hold_frames=4, delay_frames=6)
    if hasattr(memory, "unmark_blocked_tile"):
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            memory.unmark_blocked_tile(map_id, px + dx, py + dy)
    return True


def detect_map_pingpong(
    map_history: deque[int],
    map_id: int,
    turn: int,
    *,
    px: int = 0,
    py: int = 0,
    warps: list[dict[str, Any]] | None = None,
    banned_transition_until: dict[tuple[int, int], int],
) -> str | None:
    """Ban a border/warp after bouncing A<->B repeatedly (never ban the only exit of an indoor room)."""
    if map_history and map_history[-1] == map_id:
        return None
    map_history.append(map_id)
    hist = list(map_history)
    if len(hist) < 6:
        return None
    transitions = list(zip(hist, hist[1:]))
    prev_map = hist[-2]
    back = sum(1 for t in transitions if t == (prev_map, map_id))
    forth = sum(1 for t in transitions if t == (map_id, prev_map))
    if back >= 3 and forth >= 2:
        indoor_dead_end = (px < 64 and py < 64) and (not warps or len(warps) <= 1)
        if indoor_dead_end:
            banned_transition_until[(prev_map, map_id)] = turn + 150
            map_history.clear()
            map_history.append(map_id)
            return f"cycle_ban({prev_map}->{map_id})"
        banned_transition_until[(map_id, prev_map)] = turn + 150
        map_history.clear()
        map_history.append(map_id)
        return f"cycle_ban({map_id}->{prev_map})"
    return None


def select_warp_target(
    map_id: int,
    warps: list[dict[str, Any]],
    *,
    visited_maps: set[int],
    blocked: set[tuple[int, int]],
    failed_warps_until: dict[tuple[int, int, int], int],
    action_banned_fn: Any,
    warp_arrivals: dict[int, int],
    dest_visited_fn: Any,
    memory: Any,
    turn: int,
    turns_since_progress: int,
    last_warp_from_map: int | None,
    last_warp_turn: int,
    visited_count: int,
    allow_unvisited_warp: bool,
) -> tuple[tuple[int, int] | None, int | None]:
    """Select an unvisited warp or an anti-ping-pong indoor exit warp."""
    if allow_unvisited_warp:
        for w in warps:
            wpos = (int(w["x"]), int(w["y"]))
            cooldown = failed_warps_until.get((map_id, wpos[0], wpos[1]), 0)
            dest = int(w["dest_map_id"])
            warp_sig = f"warp({wpos[0]},{wpos[1]})->{w.get('dest_map_name') or ''}"
            if (
                not dest_visited_fn(warp_arrivals.get(dest, dest), visited_maps)
                and wpos not in blocked
                and turn >= cooldown
                and not action_banned_fn(map_id, "enter_warp", warp_sig, turn)
            ):
                return wpos, dest

    if turns_since_progress >= 8 and warps and visited_count < 100:
        candidates = [
            w
            for w in warps
            if (int(w["x"]), int(w["y"])) not in blocked
            and turn >= failed_warps_until.get((map_id, int(w["x"]), int(w["y"])), 0)
        ]
        if candidates:
            recent_back = (turn - last_warp_turn) < 20 and last_warp_from_map is not None
            hard_back_cooldown = (turn - last_warp_turn) < 12 and last_warp_from_map is not None
            non_back = [w for w in candidates if not (recent_back and int(w["dest_map_id"]) == last_warp_from_map)]
            pool = non_back if non_back else (
                candidates if (not hard_back_cooldown and (not recent_back or turns_since_progress >= 25)) else []
            )
            if pool:
                pool.sort(key=lambda w: len(memory.get_visited_tiles(int(w["dest_map_id"]))), reverse=True)
                chosen = pool[0]
                return (int(chosen["x"]), int(chosen["y"])), int(chosen["dest_map_id"])
    return None, None


def build_frontier_avoid_set(
    map_id: int,
    px: int,
    py: int,
    *,
    warps: list[dict[str, Any]],
    visited_maps: set[int],
    terrain: dict[str, Any],
    library: Any,
    avoid_nav_until: dict[tuple[int, int, int], int],
    turn: int,
    is_banned_fn: Any,
    crossing_targets: dict[tuple[int, int], set[tuple[int, int]]],
    oob_limits: dict[int, list[tuple[str, int, int]]],
) -> tuple[set[tuple[int, int]], set[tuple[int, int, str]]]:
    """Compute `(avoid_tiles, frontier_border_edges)` for local frontier BFS."""
    avoid_warps = {
        (int(w["x"]), int(w["y"]))
        for w in warps
        if int(w["dest_map_id"]) in visited_maps
    }
    for (amid, ax, ay), until_turn in list(avoid_nav_until.items()):
        if turn >= until_turn:
            del avoid_nav_until[(amid, ax, ay)]
        elif amid == map_id:
            avoid_warps.add((ax, ay))
    for ledge in (terrain.get("ledge_tiles") or []):
        if len(ledge) >= 2:
            avoid_warps.add((int(ledge[0]), int(ledge[1])))
    frontier_border_edges: set[tuple[int, int, str]] = set()
    if library is not None:
        cur_tier = map_tier(map_id)
        for ob in library.get_open_borders(map_id):
            tid = int(ob["target_map_id"])
            if map_tier(tid) < cur_tier or is_banned_fn(map_id, tid, turn):
                bdir = str(ob.get("direction") or "")
                x_lo, x_hi = int(ob["x_range"][0]), int(ob["x_range"][1])
                y_lo, y_hi = int(ob["y_range"][0]), int(ob["y_range"][1])
                for bx in range(min(x_lo, x_hi), max(x_lo, x_hi) + 1):
                    for by in range(min(y_lo, y_hi), max(y_lo, y_hi) + 1):
                        avoid_warps.add((bx, by))
                        if bdir:
                            frontier_border_edges.add((bx, by, bdir))
                if bdir == "Left":
                    for bx in range(min(x_lo, x_hi) - 20, min(x_lo, x_hi) + 1):
                        for by in range(min(y_lo, y_hi) - 12, max(y_lo, y_hi) + 13):
                            avoid_warps.add((bx, by))
                elif bdir == "Right":
                    for bx in range(max(x_lo, x_hi), max(x_lo, x_hi) + 21):
                        for by in range(min(y_lo, y_hi) - 12, max(y_lo, y_hi) + 13):
                            avoid_warps.add((bx, by))
                elif bdir == "Up":
                    for bx in range(min(x_lo, x_hi) - 12, max(x_lo, x_hi) + 13):
                        for by in range(min(y_lo, y_hi) - 20, min(y_lo, y_hi) + 1):
                            avoid_warps.add((bx, by))
                elif bdir == "Down":
                    for bx in range(min(x_lo, x_hi) - 12, max(x_lo, x_hi) + 13):
                        for by in range(max(y_lo, y_hi), max(y_lo, y_hi) + 21):
                            avoid_warps.add((bx, by))
    for (fmap, tmap), tiles in crossing_targets.items():
        if fmap == map_id and is_banned_fn(fmap, tmap, turn):
            for cx, cy in tiles:
                for ox in range(-2, 3):
                    for oy in range(-2, 3):
                        avoid_warps.add((cx + ox, cy + oy))
    for axis, sign, val in oob_limits.get(map_id, []):
        for ax_ in range(px - 40, px + 41):
            for ay_ in range(py - 40, py + 41):
                c = ax_ if axis == "x" else ay_
                if (c - val) * sign >= 0:
                    avoid_warps.add((ax_, ay_))
    return avoid_warps, frontier_border_edges


def record_border_transition(
    ram: Any,
    memory: Any,
    state: Any,
    reason: str,
    start_pos: tuple[int, int],
    *,
    target_pos: tuple[int, int] | None = None,
    direction: str | None = None,
    recorded_borders: set[tuple[int, int]],
) -> None:
    """Record seamless outdoor map_changed transitions into shared Knowledge Base."""
    try:
        parts = reason.split(":", 1)[1].split("->")
        from_id, to_id = int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return
    if (from_id, to_id) in recorded_borders:
        return
    recorded_borders.add((from_id, to_id))
    from_name = state.overworld.get("map_name") or f"Map#{from_id}"
    to_name = ram._resolve_map_name(to_id) if hasattr(ram, "_resolve_map_name") else f"Map#{to_id}"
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
    memory.add_knowledge(
        topic="map_border",
        fact=f"From {from_name} (Map {from_id}), heading {dir_hint} near ({start_pos[0]},{start_pos[1]}) leads to {to_name} (Map {to_id}).",
        map_id=from_id,
        source=f"worker:{memory.worker_id}",
    )


def record_overworld_warp_discoveries(
    state: Any,
    memory: Any,
    *,
    prev_stable_map_id: int | None,
    recorded_warps: set[tuple[int, int, int, int]],
) -> int | None:
    """Record stabilized overworld warp discoveries into shared MemoryStore; returns updated stable map_id."""
    if not state.game_loaded or state.ui_state != "overworld" or "map_id" not in state.overworld:
        return None
    map_id = int(state.overworld["map_id"])
    if map_id != prev_stable_map_id:
        return map_id
    px = state.overworld.get("x")
    py = state.overworld.get("y")
    map_name = state.overworld.get("map_name", f"Map#{map_id}")
    for w in state.map_events.get("warps") or []:
        dest_id = int(w["dest_map_id"])
        if dest_id == map_id:
            continue
        wx, wy = int(w["x"]), int(w["y"])
        if px is not None and py is not None and (abs(wx - int(px)) + abs(wy - int(py)) > 80):
            continue
        key = (map_id, wx, wy, dest_id)
        if key not in recorded_warps:
            recorded_warps.add(key)
            memory.add_knowledge(
                topic="warp",
                fact=f"In {map_name} (Map {map_id}), warp at ({wx},{wy}) leads to {w['dest_map_name']} (Map {dest_id}).",
                map_id=map_id,
                source=f"worker:{memory.worker_id}",
            )
    return map_id


def find_frontier_fallback(
    state: Any,
    memory: Any,
    *,
    max_radius: int = 30,
) -> dict[str, Any] | None:
    """Return a navigate_to tool call to the nearest unexplored tile, or None."""
    if not getattr(state, "game_loaded", False) or getattr(state, "ui_state", "") != "overworld":
        return None
    cur_mid = state.overworld.get("map_id")
    px, py = state.overworld.get("x"), state.overworld.get("y")
    if cur_mid is None or px is None or py is None:
        return None
    try:
        if hasattr(memory, "get_exploration_tiles"):
            vis_fb, blk_fb = memory.get_exploration_tiles(int(cur_mid), int(px), int(py), swarm=False)
        else:
            vis_fb = memory.get_visited_tiles(int(cur_mid))
            blk_fb = memory.get_blocked_tiles(int(cur_mid))
        frontier = _find_nearest_frontier((int(px), int(py)), vis_fb, blk_fb, max_radius=max_radius)
        if frontier is not None:
            return {
                "name": "navigate_to",
                "arguments": {"x": frontier[0], "y": frontier[1], "max_steps": 20, "run": True},
            }
    except Exception:
        pass
    return None


def resolve_overworld_stuck_call(
    tname: str,
    targs: dict[str, Any],
    *,
    state: Any,
    memory: Any,
    watchdog: Any,
    mcp: Any,
    turn: int,
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """Rewrite looping or invalid overworld calls into deterministic escape actions or ring rollback."""
    if not getattr(state, "game_loaded", False) or getattr(state, "ui_state", "") != "overworld":
        return tname, targs, None

    if tname in ("go_to_connected_map", "enter_building", "enter_warp", "navigate_to", "interact_target"):
        if tname == "go_to_connected_map":
            nav_key = str(targs.get("target_map_name") or "")
        elif tname == "enter_building":
            nav_key = str(targs.get("building_name") or "")
        else:
            nav_key = f"{targs.get('x')},{targs.get('y')}"
        blacklisted = hasattr(watchdog, "is_nav_blacklisted") and watchdog.is_nav_blacklisted(tname, nav_key, turn)
        if not blacklisted and tname == "interact_target":
            try:
                tx, ty = int(targs.get("x")), int(targs.get("y"))
                warps = state.map_events.get("warps") or []
                if any((int(w["x"]), int(w["y"])) == (tx, ty) for w in warps):
                    blacklisted = True
            except (TypeError, ValueError):
                pass
        if blacklisted:
            fb = find_frontier_fallback(state, memory, max_radius=24)
            if fb is not None:
                return fb["name"], fb["arguments"], None
            esc_dir = ("Left", "Up", "Right", "Down")[turn % 4]
            return "explore_direction", {"direction": esc_dir, "max_steps": 16, "run": True}, None

    if tname == "explore_direction":
        req_dir = str(targs.get("direction", "")).strip().capitalize()
        recent_dirs = [
            str((a.get("args") or {}).get("direction", "")).strip().capitalize()
            for a in memory.get_scratchpad().get("last_actions", [])[-4:]
            if a.get("action") == "explore_direction" and "blocked_all_sides" in str(a.get("outcome", ""))
        ]
        if req_dir in VALID_DIRECTIONS and req_dir in recent_dirs:
            perp = ("Left", "Right") if req_dir in ("Up", "Down") else ("Up", "Down")
            opp = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}[req_dir]
            choices = [d for d in (*perp, opp) if d not in recent_dirs] or [*perp, opp]
            cur_mid = state.overworld.get("map_id")
            if cur_mid is not None:
                facts = memory.get_relevant_knowledge(map_id=int(cur_mid), limit=8)
                recent_map_dirs = [
                    d for d in choices
                    if any(f.get("topic") == "map_border" and f"heading {d}" in str(f.get("fact", "")) for f in facts)
                ]
                choices = [d for d in (*perp, opp) if d not in recent_map_dirs] or [*perp, opp]
            targs["direction"] = choices[(turn // 2) % len(choices)]

    if watchdog.same_pos_streak >= 6:
        recent_acts = memory.get_scratchpad().get("last_actions", [])[-6:]
        hard_block_hits = sum(
            1
            for a in recent_acts
            if any(b in str(a.get("outcome", "")) for b in ("blocked_all_sides", "too_many_obstacles"))
        )
        if hard_block_hits >= 2:
            if watchdog.same_pos_streak >= (6 if hard_block_hits >= 4 else 10):
                sdir = getattr(watchdog, "savestate_dir", None)
                if sdir and Path(sdir).is_dir():
                    rings = sorted(Path(sdir).glob("ring_*.ml1"), key=lambda p: p.stat().st_mtime, reverse=True)
                    if rings:
                        try:
                            rb_res = mcp.call_tool("load_state", {"path": str(rings[0])})
                            if not rb_res.get("isError"):
                                watchdog.on_rollback()
                                return "load_state", {"path": str(rings[0])}, {"rollback": rings[0].name}
                        except Exception:
                            pass
            fb = find_frontier_fallback(state, memory, max_radius=24)
            last_act_name = recent_acts[-1].get("action") if recent_acts else None
            if fb is not None and last_act_name != "navigate_to":
                tname = fb["name"]
                targs = fb["arguments"]
            elif last_act_name != "press_sequence":
                tname = "press_sequence"
                targs = {"buttons": ["B", "B", "B"], "hold_frames": 4}
            else:
                esc_dir = ("Left", "Up", "Right", "Down")[turn % 4]
                tname = "explore_direction"
                targs = {"direction": esc_dir, "max_steps": 16, "run": True}

    if tname in ("enter_warp", "navigate_to"):
        recent_acts = memory.get_scratchpad().get("last_actions", [])[-6:]
        cutscene_lock_hits = sum(
            1
            for a in recent_acts
            if a.get("action") in ("enter_warp", "navigate_to")
            and "ui_changed:cutscene_or_locked" in str(a.get("outcome", ""))
        )
        same_target_fails = sum(
            1
            for a in recent_acts
            if a.get("action") == tname
            and (a.get("args") or {}).get("x") == targs.get("x")
            and (a.get("args") or {}).get("y") == targs.get("y")
            and any(
                bad in str(a.get("outcome", ""))
                for bad in ("\"warped\":false", "\"arrived\":false", "too_many_obstacles", "max_steps_reached")
            )
        )
        if cutscene_lock_hits >= 2 or (watchdog.turns_since_progress >= 8 and same_target_fails >= 2):
            esc_dir = ("Up", "Right", "Left", "Down")[(turn // 2) % 4]
            tname = "explore_direction"
            targs = {"direction": esc_dir, "max_steps": 16, "run": True}

    missing_coords = tname in ("navigate_to", "enter_warp") and (
        targs.get("x") is None or targs.get("y") is None
    )
    osc_streak = int(getattr(watchdog, "oscillation_streak", 0))
    talk_repeat = False
    if tname == "talk_npc":
        recent_talks = memory.get_scratchpad().get("last_actions", [])[-4:]
        talk_repeat = sum(
            1
            for a in recent_talks
            if a.get("action") == "talk_npc"
            and (a.get("args") or {}).get("npc_id") == targs.get("npc_id")
        ) >= 2
    if (
        tname in ("move_steps", "navigate_to", "enter_warp", "talk_npc")
        and (missing_coords or talk_repeat or watchdog.same_pos_streak >= 2 or osc_streak >= 4)
    ):
        try:
            cur_mid = int(state.overworld["map_id"])
            px, py = int(state.overworld["x"]), int(state.overworld["y"])
            should_escape = missing_coords or talk_repeat
            if not should_escape and tname == "move_steps":
                dname = _canonical_direction(str(targs.get("direction", "Down")))
                dx, dy = VALID_DIRECTIONS[dname]
                should_escape = (px + dx, py + dy) in memory.get_blocked_tiles(cur_mid)
            elif not should_escape and tname == "navigate_to":
                tx, ty = targs.get("x"), targs.get("y")
                if tx is None or ty is None or abs(int(tx) - px) + abs(int(ty) - py) > 80:
                    should_escape = True
                elif watchdog.same_pos_streak >= 4 or osc_streak >= 4:
                    should_escape = True
            elif not should_escape and tname == "enter_warp":
                if targs.get("x") is None or targs.get("y") is None:
                    should_escape = True
                elif watchdog.same_pos_streak >= 4:
                    should_escape = True
            if should_escape:
                visited_maps = memory.get_visited_maps()
                warps = state.map_events.get("warps") or []
                unvisited_warp = next((w for w in warps if int(w["dest_map_id"]) not in visited_maps), None)
                fb = find_frontier_fallback(state, memory, max_radius=30)
                if unvisited_warp is not None and (tname != "enter_warp" or missing_coords):
                    tname = "enter_warp"
                    targs = {"x": int(unvisited_warp["x"]), "y": int(unvisited_warp["y"]), "max_steps": 20}
                elif fb is not None:
                    tname = fb["name"]
                    targs = fb["arguments"]
                elif warps and (tname != "enter_warp" or missing_coords):
                    try:
                        home_id = get_profile(getattr(state, "profile_id", None) or "pearl_usa_rev5").home_town_map_id
                    except KeyError:
                        home_id = None
                    w0 = sorted(
                        warps,
                        key=lambda w: (
                            0 if (home_id is not None and int(w["dest_map_id"]) == int(home_id)) else 1,
                            -len(memory.get_visited_tiles(int(w["dest_map_id"]))),
                        ),
                    )[0]
                    tname = "enter_warp"
                    targs = {"x": int(w0["x"]), "y": int(w0["y"]), "max_steps": 20}
        except Exception:
            pass

    return tname, targs, None
