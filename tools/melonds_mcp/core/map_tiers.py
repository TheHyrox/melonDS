"""Story-progression tiers for Sinnoh maps (higher = further into the game)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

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
