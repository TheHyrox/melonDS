#!/usr/bin/env python3
"""
Deterministic, game-agnostic overworld navigator for Gen 4 / Gen 5 Pokémon.

Separates seamless `open_borders` (walkable map edges) from `warps` (doors, stairs,
caves, gatehouses) and verifies every map transition directly against RAM.
"""

from __future__ import annotations

from typing import Any

from action_macros import VALID_DIRECTIONS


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

    def _safe_step(
        self,
        direction: str,
        avoid_warps: set[tuple[int, int]],
        npc_coords: set[tuple[int, int]],
        turn_num: int,
    ) -> tuple[dict[str, Any], Any]:
        """Take 1 step in `direction`, refusing to step onto warp tiles or NPCs."""
        cur = self.macros.ram.read_state()
        if not cur.game_loaded or cur.ui_state != "overworld":
            return {"steps_completed": 0, "stopped_reason": f"ui_changed:{cur.ui_state}"}, cur
        cx = int(cur.overworld.get("x", 0))
        cy = int(cur.overworld.get("y", 0))
        dx, dy = VALID_DIRECTIONS[direction]
        nxt = (cx + dx, cy + dy)
        if nxt in avoid_warps or nxt in npc_coords:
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

            res, after = self._safe_step(direction, avoid_warps, npc_coords, turn_num)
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
                        sres, safter = self._safe_step(sdir, avoid_warps, npc_coords, turn_num)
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
                        pres, pafter = self._safe_step(direction, avoid_warps, npc_coords, turn_num)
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
        return {
            "entered": bool(res.get("warped")),
            "building_name": target_warp.get("dest_map_name"),
            "from_map_id": cur_map,
            "to_map_id": res.get("to_map"),
            "to_map_name": res.get("to_map_name"),
            "reason": "entered" if res.get("warped") else res.get("reason", "warp_failed"),
        }

    def interact_target(
        self,
        x: int,
        y: int,
        max_steps: int = 30,
        turn_num: int = 0,
    ) -> dict[str, Any]:
        """Walk adjacent to (x, y), face it, and press A to interact."""
        state = self.macros.ram.read_state()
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
        after = self.macros.ram.read_state()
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
