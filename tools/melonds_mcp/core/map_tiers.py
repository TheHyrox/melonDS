"""Story-progression tiers for Sinnoh maps (higher = further into the game)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

# Ordered by story progression; index + 1 is the tier. Names are matched by prefix,
# so interiors ("Sandgem Town Pokémon Center 1F") inherit their town's tier.
STORY_ORDER: list[tuple[str, ...]] = [
    ("Twinleaf Town", "Twinleaf House", "Player's House", "Rival's House"),
    ("Route 201", "Lake Verity", "Verity Lakefront"),
    ("Sandgem Town", "Professor Rowan's Lab"),
    ("Route 202",),
    ("Jubilife City", "Jubilife TV", "Jubilife Condominiums", "Pokétch Co.", "Trainers' School"),
    ("Route 203",),
    ("Oreburgh Gate",),
    ("Oreburgh City", "Oreburgh Mine", "Oreburgh Mining Museum"),
    ("Route 204",),
    ("Ravaged Path",),
    ("Floaroma Town",),
    ("Route 205", "Valley Windworks", "Eterna Forest"),
    ("Eterna City", "Team Galactic Eterna Building"),
    ("Route 211", "Mt. Coronet"),
    ("Route 206", "Wayward Cave"),
    ("Route 207",),
    ("Hearthome City", "Route 208"),
    ("Route 209", "Solaceon Town"),
    ("Route 210", "Route 215", "Veilstone City"),
    ("Pastoria City", "Route 212", "Route 213"),
    ("Celestic Town", "Canalave City", "Route 218", "Iron Island"),
    ("Snowpoint City", "Route 216", "Route 217"),
    ("Sunyshore City", "Route 222"),
    ("Pokémon League", "Victory Road", "Route 223", "Route 224"),
]

TIER_POINTS = 300.0  # score per tier of the furthest map reached

MILESTONE_MAP_BONUSES: dict[str, float] = {
    "Sandgem Town": 400.0,
    "Route 202": 450.0,
    "Jubilife City": 600.0,
    "Trainers' School": 500.0,
    "Route 203": 500.0,
    "Oreburgh Gate": 550.0,
    "Oreburgh City": 750.0,
    "Oreburgh City Gym": 600.0,
    "Floaroma Town": 700.0,
    "Eterna City": 800.0,
    "Hearthome City": 900.0,
}

STORY_MILESTONE_BONUSES: dict[str, float] = {
    "parcel_delivered": 600.0,
    "poketch_obtained": 600.0,
    "badge_1_coal": 1000.0,
}


@lru_cache(maxsize=1)
def _names() -> dict[int, str]:
    p = Path(__file__).resolve().parent.parent / "data" / "sinnoh_maps.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        raw = data.get("maps", data) if isinstance(data, dict) else data
        return {int(k): str(v) for k, v in raw.items()}
    except Exception:
        return {}


def map_tier(map_id: int) -> int:
    name = _names().get(int(map_id), "")
    best = 0
    for i, prefixes in enumerate(STORY_ORDER, start=1):
        if any(name.startswith(pfx) for pfx in prefixes):
            best = i
    return best


def tier_bonus(map_ids) -> float:
    return TIER_POINTS * max((map_tier(m) for m in map_ids), default=0)


def progression_milestone_bonus(
    visited_maps: Iterable[int],
    state: Any = None,
    *,
    had_parcel: bool = False,
) -> tuple[float, set[str]]:
    """Compute one-time progression milestone bonuses from visited maps and RAM state."""
    names = _names()
    visited_list = [int(m) for m in visited_maps]
    visited_names = [names.get(m, "") for m in visited_list]

    total = 0.0
    achieved: set[str] = set()
    for pfx, bonus in MILESTONE_MAP_BONUSES.items():
        if any(n.startswith(pfx) for n in visited_names):
            total += bonus
            achieved.add(f"map:{pfx}")

    if state is not None and getattr(state, "game_loaded", False):
        bag = getattr(state, "bag", None) or {}
        key_items = {
            str(e.get("name") or "").strip().lower()
            for e in (bag.get("key_items") or [])
            if int(e.get("qty", 0)) > 0
        }
        ov = getattr(state, "overworld", None) or {}
        badges = list(ov.get("badges") or [])
        milestones_map = getattr(state, "story_milestones", None) or ov.get("story_milestones") or {}
        if not isinstance(milestones_map, dict):
            milestones_map = {}

        if (
            milestones_map.get("parcel_delivered")
            or "town map" in key_items
            or (
                had_parcel
                and "parcel" not in key_items
                and any(n.startswith(("Jubilife City", "Trainers' School")) for n in visited_names)
            )
        ):
            total += STORY_MILESTONE_BONUSES["parcel_delivered"]
            achieved.add("story:parcel_delivered")

        if (
            milestones_map.get("poketch_obtained")
            or ov.get("has_poketch")
            or any("pokétch" in ki or "poketch" in ki for ki in key_items)
            or any(n.startswith(("Route 203", "Oreburgh")) for n in visited_names)
        ):
            total += STORY_MILESTONE_BONUSES["poketch_obtained"]
            achieved.add("story:poketch_obtained")

        if len(badges) >= 1 or any(str(b).strip().lower() == "coal" for b in badges):
            total += STORY_MILESTONE_BONUSES["badge_1_coal"]
            achieved.add("story:badge_1_coal")

    return round(total, 2), achieved


def rank_open_borders(
    cur_map_id: int,
    open_borders: list[dict[str, Any]],
    visited_maps: set[int],
) -> list[dict[str, Any]]:
    """Rank open borders to prioritize forward story progression and unvisited maps."""
    cur_tier = map_tier(int(cur_map_id))

    def _key(border: dict[str, Any]) -> tuple[int, int, int, int]:
        target_id = int(border["target_map_id"])
        target_tier = map_tier(target_id)
        is_forward = 1 if target_tier > cur_tier else 0
        is_unvisited = 1 if target_id not in visited_maps else 0
        is_forward_unvisited = 1 if (is_forward and is_unvisited) else 0
        return (is_forward_unvisited, is_forward, target_tier - cur_tier, is_unvisited)

    return sorted(open_borders, key=_key, reverse=True)
