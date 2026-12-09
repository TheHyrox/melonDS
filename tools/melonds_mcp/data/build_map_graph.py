#!/usr/bin/env python3
"""
Schema validator, normalizer, and reproducible patch builder for Gen 4/5 map graphs (`data/sinnoh_maps.json`).

Keeps the static warp/door/open-border graph reproducible via code instead of manual JSON edits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_MAP_GRAPH_PATH = Path(__file__).resolve().parent / "sinnoh_maps.json"
VALID_DIRECTIONS = frozenset({"Up", "Down", "Left", "Right"})
VALID_COMPASS = frozenset({"North", "South", "East", "West"})


def validate_map_graph(data: dict[str, Any]) -> list[str]:
    """Validate `maps` and `graph` schema; return a list of error strings (empty if valid)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Root JSON value must be an object"]

    maps = data.get("maps")
    graph = data.get("graph")
    if not isinstance(maps, dict) or not maps:
        errors.append("Missing or empty 'maps' object")
        return errors
    if not isinstance(graph, dict) or not graph:
        errors.append("Missing or empty 'graph' object")
        return errors

    for mid, name in maps.items():
        if not str(mid).isdigit():
            errors.append(f"maps key {mid!r} is not a numeric string")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"maps[{mid!r}] has invalid name {name!r}")

    for mid, node in graph.items():
        if mid not in maps:
            errors.append(f"graph key {mid!r} missing from 'maps'")
        if not isinstance(node, dict):
            errors.append(f"graph[{mid!r}] must be an object")
            continue
        if not isinstance(node.get("name"), str) or not str(node.get("name")).strip():
            errors.append(f"graph[{mid!r}] missing valid 'name'")

        open_borders = node.get("open_borders")
        if not isinstance(open_borders, list):
            errors.append(f"graph[{mid!r}].open_borders must be a list")
        else:
            for ob in open_borders:
                if not isinstance(ob, dict):
                    errors.append(f"graph[{mid!r}].open_borders entry must be an object")
                    continue
                if ob.get("direction") not in VALID_DIRECTIONS:
                    errors.append(f"graph[{mid!r}] invalid open_border direction: {ob.get('direction')!r}")
                if ob.get("compass") not in VALID_COMPASS:
                    errors.append(f"graph[{mid!r}] invalid open_border compass: {ob.get('compass')!r}")
                tid = ob.get("target_map_id")
                if not isinstance(tid, int) or str(tid) not in maps:
                    errors.append(f"graph[{mid!r}] invalid open_border target_map_id: {tid!r}")
                for rk in ("x_range", "y_range"):
                    rng = ob.get(rk)
                    if not (
                        isinstance(rng, list)
                        and len(rng) == 2
                        and all(isinstance(v, int) for v in rng)
                        and rng[0] <= rng[1]
                    ):
                        errors.append(f"graph[{mid!r}] invalid open_border {rk}: {rng!r}")

        warps = node.get("warps")
        if not isinstance(warps, list):
            errors.append(f"graph[{mid!r}].warps must be a list")
        else:
            for w in warps:
                if not isinstance(w, dict):
                    errors.append(f"graph[{mid!r}].warps entry must be an object")
                    continue
                tid = w.get("target_map_id")
                if not isinstance(tid, int) or str(tid) not in maps:
                    errors.append(f"graph[{mid!r}] invalid warp target_map_id: {tid!r}")
                coords = w.get("coords")
                if not (
                    isinstance(coords, list)
                    and len(coords) >= 1
                    and all(
                        isinstance(c, list) and len(c) == 2 and all(isinstance(v, int) for v in c)
                        for c in coords
                    )
                ):
                    errors.append(f"graph[{mid!r}] invalid warp coords: {coords!r}")

    return errors


def normalize_map_graph(data: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministically sorted, normalized copy of a map graph."""
    raw_maps = data.get("maps") or {}
    sorted_maps = {
        str(k): str(raw_maps[k])
        for k in sorted(raw_maps.keys(), key=lambda x: int(x) if str(x).isdigit() else 999999)
    }

    raw_graph = data.get("graph") or {}
    sorted_graph: dict[str, Any] = {}
    for k in sorted(raw_graph.keys(), key=lambda x: int(x) if str(x).isdigit() else 999999):
        node = raw_graph[k]
        obs = []
        for ob in node.get("open_borders") or []:
            tid = int(ob["target_map_id"])
            xr = sorted(int(v) for v in ob["x_range"])
            yr = sorted(int(v) for v in ob["y_range"])
            obs.append({
                "direction": ob["direction"],
                "compass": ob["compass"],
                "target_map_id": tid,
                "target_map_name": sorted_maps.get(str(tid), ob.get("target_map_name", f"Map {tid}")),
                "x_range": xr,
                "y_range": yr,
            })
        warps = []
        for w in node.get("warps") or []:
            tid = int(w["target_map_id"])
            uniq_coords = sorted({(int(c[0]), int(c[1])) for c in w.get("coords") or []})
            entry: dict[str, Any] = {
                "target_map_id": tid,
                "target_map_name": sorted_maps.get(str(tid), w.get("target_map_name", f"Map {tid}")),
                "kind": str(w.get("kind") or "door"),
                "coords": [[x, y] for x, y in uniq_coords],
            }
            warps.append(entry)
        sorted_graph[str(k)] = {
            "name": sorted_maps.get(str(k), str(node.get("name", ""))),
            "open_borders": obs,
            "warps": warps,
        }

    return {"maps": sorted_maps, "graph": sorted_graph}


def merge_patch(data: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Merge a declarative map/graph patch onto `data` and return the normalized result."""
    merged = {
        "maps": dict(data.get("maps") or {}),
        "graph": {k: dict(v) for k, v in (data.get("graph") or {}).items()},
    }
    for mid, name in (patch.get("maps") or {}).items():
        merged["maps"][str(mid)] = str(name)
    for mid, node_patch in (patch.get("graph") or {}).items():
        k = str(mid)
        cur = dict(merged["graph"].get(k) or {"name": merged["maps"].get(k, f"Map {k}"), "open_borders": [], "warps": []})
        if "name" in node_patch:
            cur["name"] = str(node_patch["name"])
        if "open_borders" in node_patch:
            cur["open_borders"] = list(node_patch["open_borders"])
        if "warps" in node_patch:
            cur["warps"] = list(node_patch["warps"])
        merged["graph"][k] = cur
    return normalize_map_graph(merged)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate, normalize, or patch Gen 4/5 map graph JSON.")
    parser.add_argument("--input", default=str(DEFAULT_MAP_GRAPH_PATH), help="Input map graph JSON path.")
    parser.add_argument("--output", help="Output JSON path (defaults to --input when --normalize or --patch is set).")
    parser.add_argument("--validate", action="store_true", help="Validate schema and exit non-zero on errors.")
    parser.add_argument("--normalize", action="store_true", help="Normalize key ordering and coordinate deduplication.")
    parser.add_argument("--patch", help="Optional JSON patch file to merge before normalizing.")
    args = parser.parse_args()

    in_path = Path(args.input)
    data = json.loads(in_path.read_text(encoding="utf-8"))

    if args.patch:
        patch_data = json.loads(Path(args.patch).read_text(encoding="utf-8"))
        data = merge_patch(data, patch_data)
    elif args.normalize:
        data = normalize_map_graph(data)

    errors = validate_map_graph(data)
    if errors:
        for err in errors[:25]:
            print(f"[ERROR] {err}", file=sys.stderr)
        print(f"Schema validation failed with {len(errors)} error(s).", file=sys.stderr)
        return 1

    if args.patch or args.normalize:
        out_path = Path(args.output) if args.output else in_path
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote normalized map graph ({len(data['maps'])} maps, {len(data['graph'])} graph nodes) -> {out_path}")
    else:
        print(f"Valid map graph: {len(data['maps'])} maps, {len(data['graph'])} graph nodes ({in_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
