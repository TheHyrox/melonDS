#!/usr/bin/env python3
"""
Searchable Gen 4 Game Library for Pokémon Pearl.

Provides fast local lookup and search across:
- Complete 17x17 Gen 4 Type Effectiveness Chart
- Complete 493-entry Gen 4 Pokédex
- Complete 467-entry Gen 4 Moves database
- Sinnoh Map IDs
- Agent's own persistent SQLite MemoryStore
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class GameLibrary:
    """Unified searchable library over Gen 4 game data and agent memory."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        memory_store: Any | None = None,
        map_file: str = "sinnoh_maps.json",
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.memory_store = memory_store

        type_data = json.loads((self.data_dir / "type_chart_gen4.json").read_text(encoding="utf-8"))
        self.types: list[str] = type_data["types"]
        self._type_canonical: dict[str, str] = {t.lower(): t for t in self.types}
        self.type_chart: dict[str, dict[str, float]] = type_data["chart"]

        raw_dex = json.loads((self.data_dir / "pokedex_gen4.json").read_text(encoding="utf-8"))
        self.pokedex_by_id: dict[int, dict[str, Any]] = {int(k): v for k, v in raw_dex.items()}
        self.pokedex_by_name: dict[str, dict[str, Any]] = {
            v["name"].lower(): v for v in self.pokedex_by_id.values()
        }

        raw_moves = json.loads((self.data_dir / "moves_gen4.json").read_text(encoding="utf-8"))
        self.moves_by_id: dict[int, dict[str, Any]] = {int(k): v for k, v in raw_moves.items()}
        self.moves_by_name: dict[str, dict[str, Any]] = {
            v["name"].lower(): v for v in self.moves_by_id.values()
        }

        map_path = self.data_dir / map_file
        if not map_path.is_file():
            map_path = self.data_dir / "sinnoh_maps.json"
        raw_maps_doc = json.loads(map_path.read_text(encoding="utf-8"))
        if isinstance(raw_maps_doc, dict) and "maps" in raw_maps_doc and isinstance(raw_maps_doc["maps"], dict):
            raw_maps = raw_maps_doc["maps"]
            raw_graph = raw_maps_doc.get("graph") or {}
        else:
            raw_maps = raw_maps_doc
            raw_graph = {}
        self.maps_by_id: dict[int, str] = {int(k): str(v) for k, v in raw_maps.items()}
        self.map_graph: dict[int, dict[str, Any]] = {
            int(k): dict(v) for k, v in raw_graph.items() if isinstance(v, dict)
        }

    def canonical_type(self, name: str) -> str | None:
        return self._type_canonical.get(name.strip().lower())

    def get_pokemon(self, id_or_name: int | str) -> dict[str, Any] | None:
        if isinstance(id_or_name, int) and not isinstance(id_or_name, bool):
            return self.pokedex_by_id.get(id_or_name)
        s = str(id_or_name).strip()
        if s.isdigit():
            return self.pokedex_by_id.get(int(s))
        return self.pokedex_by_name.get(s.lower())

    def get_move(self, id_or_name: int | str) -> dict[str, Any] | None:
        if isinstance(id_or_name, int) and not isinstance(id_or_name, bool):
            return self.moves_by_id.get(id_or_name)
        s = str(id_or_name).strip()
        if s.isdigit():
            return self.moves_by_id.get(int(s))
        return self.moves_by_name.get(s.lower())

    def get_map_name(self, map_id: int) -> str:
        return self.maps_by_id.get(map_id, f"Sinnoh Map #{map_id}")

    def get_map_node(self, map_id: int) -> dict[str, Any] | None:
        return self.map_graph.get(int(map_id))

    def get_open_borders(self, map_id: int) -> list[dict[str, Any]]:
        node = self.map_graph.get(int(map_id))
        if not node:
            return []
        return [dict(b) for b in (node.get("open_borders") or [])]

    def get_map_warps(self, map_id: int) -> list[dict[str, Any]]:
        node = self.map_graph.get(int(map_id))
        if not node:
            return []
        return [dict(w) for w in (node.get("warps") or [])]

    def find_map_id_by_name(self, name: str) -> int | None:
        q = name.strip().lower()
        if not q:
            return None
        if q.isdigit():
            mid = int(q)
            return mid if mid in self.maps_by_id else None
        for mid, mname in self.maps_by_id.items():
            if mname.lower() == q:
                return mid
        for mid, mname in self.maps_by_id.items():
            if q in mname.lower():
                return mid
        return None

    def find_map_path(self, start_map_id: int, target_map_id: int) -> list[dict[str, Any]] | None:
        """Find shortest map-level path via BFS over open_borders and warps."""
        start = int(start_map_id)
        goal = int(target_map_id)
        if start == goal:
            return []
        queue: deque[tuple[int, list[dict[str, Any]]]] = deque([(start, [])])
        visited: set[int] = {start}
        while queue:
            cur, path = queue.popleft()
            for border in self.get_open_borders(cur):
                nxt = int(border["target_map_id"])
                if nxt in visited:
                    continue
                step = {
                    "type": "open_border",
                    "from_map_id": cur,
                    "to_map_id": nxt,
                    "to_map_name": border.get("target_map_name") or self.get_map_name(nxt),
                    "direction": border.get("direction"),
                    "compass": border.get("compass"),
                }
                new_path = [*path, step]
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
            for warp in self.get_map_warps(cur):
                nxt = int(warp["target_map_id"])
                if nxt in visited:
                    continue
                step = {
                    "type": "warp",
                    "from_map_id": cur,
                    "to_map_id": nxt,
                    "to_map_name": warp.get("target_map_name") or self.get_map_name(nxt),
                    "kind": warp.get("kind", "door"),
                }
                new_path = [*path, step]
                if nxt == goal:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return None

    def type_effectiveness(
        self,
        attack_type: str,
        defender_types: list[str] | str,
    ) -> dict[str, Any]:
        atk = self.canonical_type(attack_type)
        if atk is None:
            raise ValueError(f"Unknown Gen 4 type: {attack_type!r}")

        def_list_raw = [defender_types] if isinstance(defender_types, str) else list(defender_types)
        def_list: list[str] = []
        for dt in def_list_raw:
            c = self.canonical_type(dt)
            if c is None:
                raise ValueError(f"Unknown Gen 4 type: {dt!r}")
            def_list.append(c)

        mult = 1.0
        breakdown: dict[str, float] = {}
        atk_row = self.type_chart.get(atk, {})
        for dt in def_list:
            m = float(atk_row.get(dt, 1.0))
            breakdown[dt] = m
            mult *= m

        if mult == 0.0:
            label = "no effect (0x)"
        elif mult >= 4.0:
            label = "doubly super effective (4x)"
        elif mult >= 2.0:
            label = "super effective (2x)"
        elif mult <= 0.25:
            label = "doubly resisted (0.25x)"
        elif mult < 1.0:
            label = "not very effective (0.5x)"
        else:
            label = "neutral (1x)"

        return {
            "attack_type": atk,
            "defender_types": def_list,
            "multiplier": mult,
            "label": label,
            "breakdown": breakdown,
        }

    def get_type_matchups(self, pokemon_or_types: str | int | list[str]) -> dict[str, Any]:
        """Return all Gen 4 weaknesses, resistances, and immunities for a Pokémon or type list."""
        resolved_name: str | None = None
        if isinstance(pokemon_or_types, list):
            def_types = [self.canonical_type(t) or t for t in pokemon_or_types]
        else:
            mon = self.get_pokemon(pokemon_or_types)
            if mon is not None:
                resolved_name = mon["name"]
                def_types = mon["types"]
            else:
                parts = [p.strip() for p in str(pokemon_or_types).replace("/", ",").split(",") if p.strip()]
                def_types = [self.canonical_type(p) or p for p in parts]

        weak_4x: list[str] = []
        weak_2x: list[str] = []
        resist_half: list[str] = []
        resist_quarter: list[str] = []
        immune: list[str] = []

        for atk in self.types:
            res = self.type_effectiveness(atk, def_types)
            m = res["multiplier"]
            if m == 0.0:
                immune.append(atk)
            elif m >= 4.0:
                weak_4x.append(atk)
            elif m >= 2.0:
                weak_2x.append(atk)
            elif m <= 0.25:
                resist_quarter.append(atk)
            elif m < 1.0:
                resist_half.append(atk)

        return {
            "target": resolved_name or "/".join(def_types),
            "types": def_types,
            "weak_4x": weak_4x,
            "weak_2x": weak_2x,
            "resist_0_5x": resist_half,
            "resist_0_25x": resist_quarter,
            "immune_0x": immune,
        }

    def search(
        self,
        query: str,
        category: str = "all",
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search across pokedex, type_chart, moves, maps, and agent memory."""
        q = query.strip().lower()
        cat = category.strip().lower()
        results: dict[str, Any] = {"query": query, "category": cat}

        if cat in ("all", "pokedex"):
            dex_hits: list[dict[str, Any]] = []
            exact = self.get_pokemon(q)
            if exact is not None:
                dex_hits.append(exact)
            for mon in self.pokedex_by_id.values():
                if exact is not None and mon["id"] == exact["id"]:
                    continue
                if q in mon["name"].lower() or any(q == t.lower() for t in mon["types"]):
                    dex_hits.append(mon)
                if len(dex_hits) >= limit:
                    break
            results["pokedex"] = dex_hits[:limit]

        if cat in ("all", "type_chart"):
            type_hits: list[dict[str, Any]] = []
            exact_t = self.canonical_type(q)
            if exact_t is not None:
                type_hits.append(self.get_type_matchups([exact_t]))
            else:
                mon = self.get_pokemon(q)
                if mon is not None:
                    type_hits.append(self.get_type_matchups(mon["types"]))
                else:
                    for t in self.types:
                        if q in t.lower():
                            type_hits.append(self.get_type_matchups([t]))
            results["type_chart"] = type_hits[:limit]

        if cat in ("all", "moves"):
            move_hits: list[dict[str, Any]] = []
            exact_m = self.get_move(q)
            if exact_m is not None:
                move_hits.append(exact_m)
            for mv in self.moves_by_id.values():
                if exact_m is not None and mv["id"] == exact_m["id"]:
                    continue
                if q in mv["name"].lower() or q == mv["type"].lower():
                    move_hits.append(mv)
                if len(move_hits) >= limit:
                    break
            results["moves"] = move_hits[:limit]

        if cat in ("all", "memory") and self.memory_store is not None:
            results["memory"] = self.memory_store.search_knowledge(query, limit=limit)

        return results
