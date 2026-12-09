#!/usr/bin/env python3
"""
Revision-aware GameProfile library for Gen 4 and Gen 5 Nintendo DS Pokémon games.

Each profile encodes:
- NDS cartridge header identity (`game_code` at 0x023FFE0C, `revision` at 0x023FFE1E)
- Generation-specific party struct size (236 bytes for Gen 4, 220 bytes for Gen 5)
- Badge names and touchscreen coordinates for battle menus / moves / party switching
- RAM base pointer & relative offsets (`verified=True` when calibrated on live ROM)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SINNOH_BADGES: tuple[str, ...] = (
    "Coal",
    "Forest",
    "Cobble",
    "Fen",
    "Relic",
    "Mine",
    "Icicle",
    "Beacon",
)

JOHTO_KANTO_BADGES: tuple[str, ...] = (
    "Zephyr",
    "Hive",
    "Plain",
    "Fog",
    "Storm",
    "Mineral",
    "Glacier",
    "Rising",
    "Boulder",
    "Cascade",
    "Thunder",
    "Rainbow",
    "Soul",
    "Marsh",
    "Volcano",
    "Earth",
)

UNOVA_BADGES: tuple[str, ...] = (
    "Trio",
    "Basic",
    "Insect",
    "Bolt",
    "Quake",
    "Jet",
    "Freeze",
    "Legend",
)

GEN4_BATTLE_MENU_COORDS: dict[str, dict[str, int]] = {
    "FIGHT": {"x": 128, "y": 96},
    "BAG": {"x": 45, "y": 160},
    "POKEMON": {"x": 128, "y": 165},
    "RUN": {"x": 210, "y": 160},
}

GEN5_BATTLE_MENU_COORDS: dict[str, dict[str, int]] = {
    "FIGHT": {"x": 128, "y": 92},
    "BAG": {"x": 46, "y": 162},
    "POKEMON": {"x": 128, "y": 164},
    "RUN": {"x": 210, "y": 162},
}

DEFAULT_MOVE_SLOT_COORDS: tuple[tuple[int, int], ...] = (
    (68, 66),
    (188, 66),
    (68, 128),
    (188, 128),
)

DEFAULT_PARTY_SWITCH_COORDS: tuple[tuple[int, int], ...] = (
    (64, 48),
    (192, 48),
    (64, 96),
    (192, 96),
    (64, 144),
    (192, 144),
)

DEFAULT_BATTLE_BAG_POCKET_COORDS: dict[str, tuple[int, int]] = {
    "medicine": (64, 56),
    "status": (192, 56),
    "battle_items": (64, 128),
    "pokeballs": (192, 128),
    "items": (64, 128),
}

DEFAULT_BATTLE_BAG_USE_COORDS: tuple[int, int] = (128, 168)

DEFAULT_BATTLE_BAG_ITEM_SLOT_COORDS: tuple[tuple[int, int], ...] = (
    (64, 48),
    (192, 48),
    (64, 96),
    (192, 96),
    (64, 144),
    (192, 144),
)

DEFAULT_BATTLE_BAG_NEXT_PAGE_COORDS: tuple[int, int] = (168, 168)

SINNOH_MILESTONES: tuple[tuple[int, tuple[str, ...], str, tuple[str, ...]], ...] = (
    (0, ("Twinleaf Town", "Twinleaf House", "Player's House", "Rival's House"),
     "Exit Twinleaf Town heading NORTH (Up) to Route 201.", ("south",)),
    (0, ("Route 201", "Lake Verity"),
     "Walk EAST (Right) on Route 201 to reach Sandgem Town (West is Lake Verity, a dead end after the starter).", ("west",)),
    (0, ("Sandgem Town", "Professor Rowan's Lab"),
     "Visit Professor Rowan's Lab / Poké Mart in Sandgem Town, then head NORTH (Up) onto Route 202.", ("south",)),
    (0, ("Route 202",),
     "Push NORTH (Up) through Route 202 to reach Jubilife City.", ("south",)),
    (0, ("Jubilife City", "Jubilife TV", "Trainers' School", "Pokétch Co."),
     "Get the Pokétch in Jubilife City, then head EAST (Right) to Route 203 -> Oreburgh Gate -> Oreburgh City.", ("west",)),
    (0, ("Route 203", "Oreburgh Gate"),
     "Head EAST (Right) through Route 203 and Oreburgh Gate to reach Oreburgh City (1st Gym).", ("west",)),
)

PEARL_MAP_FRONTIER_AVOID_Y_MIN: dict[int, int] = {342: 864}

PEARL_MAP_STUCK_HINTS: dict[int, tuple[dict[str, Any], ...]] = {
    342: (
        {
            "min_y": 857,
            "hint": "[HINT: You are in the southern entrance corridor of Route 201 (trees block East/West until y<=855). Push NORTH (Up) first until y<=855, then call go_to_connected_map(target_map_name=\"Sandgem Town\")!]",
        },
        {
            "hint": "[HINT: You are on Route 201 (Map 342). Call go_to_connected_map(target_map_name=\"Sandgem Town\") to head EAST!]",
        },
    ),
    411: (
        {
            "hint": "[HINT: All houses in Twinleaf Town are already visited. Do NOT re-enter house doors — call go_to_connected_map(target_map_name=\"Route 201\") to head NORTH!]",
        },
    ),
}


@dataclass
class GameProfile:
    """Revision-aware RAM & UI profile for a Gen 4 / Gen 5 DS Pokémon game."""

    profile_id: str = "pearl_usa_rev5"
    game_name: str = "Pokémon Pearl (USA)"
    generation: int = 4
    region: str = "USA"
    game_code: str = "APAE"
    revision: int = 5
    verified: bool = True
    notes: str = "Calibrated on Pokémon - Pearl Version (USA) (Rev 5)."

    party_struct_size: int = 236
    region_name: str = "Sinnoh"
    map_data_file: str = "sinnoh_maps.json"
    badge_names: tuple[str, ...] = SINNOH_BADGES
    battle_menu_coords: dict[str, dict[str, int]] = field(
        default_factory=lambda: {k: dict(v) for k, v in GEN4_BATTLE_MENU_COORDS.items()}
    )
    move_slot_coords: tuple[tuple[int, int], ...] = DEFAULT_MOVE_SLOT_COORDS
    party_switch_coords: tuple[tuple[int, int], ...] = DEFAULT_PARTY_SWITCH_COORDS
    battle_bag_pocket_coords: dict[str, tuple[int, int]] = field(
        default_factory=lambda: dict(DEFAULT_BATTLE_BAG_POCKET_COORDS)
    )
    battle_bag_use_coords: tuple[int, int] = DEFAULT_BATTLE_BAG_USE_COORDS
    battle_bag_item_slot_coords: tuple[tuple[int, int], ...] = DEFAULT_BATTLE_BAG_ITEM_SLOT_COORDS
    battle_bag_next_page_coords: tuple[int, int] = DEFAULT_BATTLE_BAG_NEXT_PAGE_COORDS
    story_milestones: tuple[tuple[int, tuple[str, ...], str, tuple[str, ...]], ...] = SINNOH_MILESTONES
    home_town_map_id: int | None = 411
    starter_indoor_map_ids: tuple[int, ...] = (412, 413, 414, 415, 416, 417)
    map_frontier_avoid_y_min: dict[int, int] = field(
        default_factory=lambda: dict(PEARL_MAP_FRONTIER_AVOID_Y_MIN)
    )
    map_stuck_hints: dict[int, tuple[dict[str, Any], ...]] = field(
        default_factory=lambda: dict(PEARL_MAP_STUCK_HINTS)
    )

    # RAM base pointer & relative offsets (defaults match pearl_usa_rev5)
    base_ptr_addr: int = 0x02106FC0
    map_id_offset: int = 0x144C
    x_offset: int = 0x1454
    y_offset: int = 0x1458
    facing_offset: int = 0x24A5C
    z_offset: int = 0x1460
    party_count_offset: int = 0x02A8
    party_data_offset: int = 0x02AC
    money_offset: int = 0x028C
    badges_offset: int = 0x0296
    event_flags_offset: int = 0x11F8
    event_flags_len: int = 356
    event_flags_raw_offset: int = 0x11F0
    story_flag_ids: dict[str, int] = field(
        default_factory=lambda: {
            "parcel_delivered": 0x0080,
            "poketch_obtained": 0x0083,
            "poketch_clown_1": 0x0084,
            "poketch_clown_2": 0x0085,
            "poketch_clown_3": 0x0086,
            "roark_left_mine": 0x0093,
        }
    )
    map_events_offset: int = 0x23CA0
    map_obj_mgr_ptr_offset: int | None = 0x22A00
    dialogue_ptr_offset: int = 0x29780
    task_lock_offset: int = 0x2949C
    dialogue_active_offset: int | None = None
    menu_active_offset: int | None = None
    battle_menu_state_offset: int | None = None
    in_battle_offset: int = 0x29C68
    overworld_overlay_addr: int | None = 0x021D74E0
    overworld_overlay_sig: int | None = 0x1C04B510
    enemy_pkm_ptr_offset: int = 0x29500
    enemy_pkm_struct_offset: int = 0x08

    # Optional Bag, Pokédex, and Map Collision Grid offsets (calibrated on pearl_usa_rev5)
    bag_items_offset: int | None = 0x0834
    bag_items_count: int = 165
    bag_key_items_offset: int | None = 0x0ACC
    bag_key_items_count: int = 50
    bag_tms_offset: int | None = 0x0B94
    bag_tms_count: int = 100
    bag_medicine_offset: int | None = 0x0D54
    bag_medicine_count: int = 40
    bag_berries_offset: int | None = 0x0DF4
    bag_berries_count: int = 64
    bag_pokeballs_offset: int | None = 0x0EF4
    bag_pokeballs_count: int = 15
    bag_battle_items_offset: int | None = 0x0F30
    bag_battle_items_count: int = 30
    pokedex_caught_offset: int | None = 0x14F4
    pokedex_seen_offset: int | None = 0x1534
    pokedex_len: int = 64
    collision_grid_addr: int | None = None
    land_data_mgr_ptr_offset: int | None = 0x229F0
    land_data_chunks_offset: int = 0x90

    @classmethod
    def from_json(cls, path: str | Path) -> GameProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        base_id = data.get("profile_id", "pearl_usa_rev5")
        base_kwargs = asdict(GAME_PROFILES.get(base_id, cls()))
        int_fields = {
            "generation",
            "revision",
            "party_struct_size",
            "base_ptr_addr",
            "map_id_offset",
            "x_offset",
            "y_offset",
            "facing_offset",
            "z_offset",
            "party_count_offset",
            "party_data_offset",
            "money_offset",
            "badges_offset",
            "event_flags_offset",
            "event_flags_len",
            "event_flags_raw_offset",
            "map_events_offset",
            "map_obj_mgr_ptr_offset",
            "dialogue_ptr_offset",
            "task_lock_offset",
            "dialogue_active_offset",
            "menu_active_offset",
            "battle_menu_state_offset",
            "in_battle_offset",
            "overworld_overlay_addr",
            "overworld_overlay_sig",
            "enemy_pkm_ptr_offset",
            "enemy_pkm_struct_offset",
            "bag_items_offset",
            "bag_items_count",
            "bag_key_items_offset",
            "bag_key_items_count",
            "bag_tms_offset",
            "bag_tms_count",
            "bag_medicine_offset",
            "bag_medicine_count",
            "bag_berries_offset",
            "bag_berries_count",
            "bag_pokeballs_offset",
            "bag_pokeballs_count",
            "bag_battle_items_offset",
            "bag_battle_items_count",
            "pokedex_caught_offset",
            "pokedex_seen_offset",
            "pokedex_len",
            "collision_grid_addr",
            "land_data_mgr_ptr_offset",
            "land_data_chunks_offset",
        }
        for k, v in data.items():
            if not hasattr(cls, k):
                continue
            if k in int_fields:
                base_kwargs[k] = None if v is None else (int(v, 0) if isinstance(v, str) else int(v))
            elif k == "badge_names":
                base_kwargs[k] = tuple(v)
            elif k in ("move_slot_coords", "party_switch_coords"):
                base_kwargs[k] = tuple((int(pair[0]), int(pair[1])) for pair in v)
            elif k == "battle_bag_use_coords":
                base_kwargs[k] = (int(v[0]), int(v[1]))
            elif k == "battle_bag_pocket_coords":
                base_kwargs[k] = {str(p): (int(pair[0]), int(pair[1])) for p, pair in v.items()}
            elif k == "battle_menu_coords":
                base_kwargs[k] = {
                    str(btn): {"x": int(coords["x"]), "y": int(coords["y"])}
                    for btn, coords in v.items()
                }
            else:
                base_kwargs[k] = v
        return cls(**base_kwargs)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


GAME_PROFILES: dict[str, GameProfile] = {
    "pearl_usa_rev5": GameProfile(
        profile_id="pearl_usa_rev5",
        game_name="Pokémon Pearl (USA)",
        generation=4,
        region="USA",
        game_code="APAE",
        revision=5,
        verified=True,
        notes="Calibrated on Pokémon - Pearl Version (USA) (Rev 5).",
    ),
    "pearl_usa_rev0": GameProfile(
        profile_id="pearl_usa_rev0",
        game_name="Pokémon Pearl (USA)",
        generation=4,
        region="USA",
        game_code="APAE",
        revision=0,
        verified=False,
        base_ptr_addr=0x02106FAC,
        notes="Unverified placeholder for Pearl USA Rev 0; calibrate offsets on live ROM before use.",
    ),
    "diamond_usa_rev5": GameProfile(
        profile_id="diamond_usa_rev5",
        game_name="Pokémon Diamond (USA)",
        generation=4,
        region="USA",
        game_code="ADAE",
        revision=5,
        verified=False,
        base_ptr_addr=0x02106FC0,
        notes="Unverified placeholder for Diamond USA Rev 5; shares DP engine layout.",
    ),
    "diamond_usa_rev0": GameProfile(
        profile_id="diamond_usa_rev0",
        game_name="Pokémon Diamond (USA)",
        generation=4,
        region="USA",
        game_code="ADAE",
        revision=0,
        verified=False,
        base_ptr_addr=0x02106FAC,
        notes="Unverified placeholder for Diamond USA Rev 0; calibrate offsets on live ROM.",
    ),
    "platinum_usa_rev0": GameProfile(
        profile_id="platinum_usa_rev0",
        game_name="Pokémon Platinum (USA)",
        generation=4,
        region="USA",
        game_code="CPUE",
        revision=0,
        verified=False,
        base_ptr_addr=0x02101D40,
        notes="Unverified placeholder for Platinum USA Rev 0; Platinum shifts save/field struct offsets.",
    ),
    "platinum_usa_rev1": GameProfile(
        profile_id="platinum_usa_rev1",
        game_name="Pokémon Platinum (USA)",
        generation=4,
        region="USA",
        game_code="CPUE",
        revision=1,
        verified=False,
        base_ptr_addr=0x02101D40,
        notes="Unverified placeholder for Platinum USA Rev 1; calibrate offsets on live ROM.",
    ),
    "heartgold_usa_rev0": GameProfile(
        profile_id="heartgold_usa_rev0",
        game_name="Pokémon HeartGold (USA)",
        generation=4,
        region="USA",
        game_code="IPKE",
        revision=0,
        verified=False,
        region_name="Johto/Kanto",
        map_data_file="johto_maps.json",
        badge_names=JOHTO_KANTO_BADGES,
        story_milestones=(),
        home_town_map_id=None,
        starter_indoor_map_ids=(),
        map_frontier_avoid_y_min={},
        map_stuck_hints={},
        base_ptr_addr=0x02111880,
        notes="Unverified placeholder for HeartGold USA Rev 0 (16 Johto/Kanto badges).",
    ),
    "soulsilver_usa_rev0": GameProfile(
        profile_id="soulsilver_usa_rev0",
        game_name="Pokémon SoulSilver (USA)",
        generation=4,
        region="USA",
        game_code="IPGE",
        revision=0,
        verified=False,
        region_name="Johto/Kanto",
        map_data_file="johto_maps.json",
        badge_names=JOHTO_KANTO_BADGES,
        story_milestones=(),
        home_town_map_id=None,
        starter_indoor_map_ids=(),
        map_frontier_avoid_y_min={},
        map_stuck_hints={},
        base_ptr_addr=0x02111880,
        notes="Unverified placeholder for SoulSilver USA Rev 0 (16 Johto/Kanto badges).",
    ),
    "black_usa_rev0": GameProfile(
        profile_id="black_usa_rev0",
        game_name="Pokémon Black (USA)",
        generation=5,
        region="USA",
        game_code="IRBO",
        revision=0,
        verified=False,
        region_name="Unova",
        map_data_file="unova_maps.json",
        party_struct_size=220,
        badge_names=UNOVA_BADGES,
        battle_menu_coords={k: dict(v) for k, v in GEN5_BATTLE_MENU_COORDS.items()},
        story_milestones=(),
        home_town_map_id=None,
        starter_indoor_map_ids=(),
        map_frontier_avoid_y_min={},
        map_stuck_hints={},
        base_ptr_addr=0x022349B4,
        notes="Unverified placeholder for Black USA Rev 0 (Gen 5, 220-byte party struct).",
    ),
    "white_usa_rev0": GameProfile(
        profile_id="white_usa_rev0",
        game_name="Pokémon White (USA)",
        generation=5,
        region="USA",
        game_code="IRAO",
        revision=0,
        verified=False,
        region_name="Unova",
        map_data_file="unova_maps.json",
        party_struct_size=220,
        badge_names=UNOVA_BADGES,
        battle_menu_coords={k: dict(v) for k, v in GEN5_BATTLE_MENU_COORDS.items()},
        story_milestones=(),
        home_town_map_id=None,
        starter_indoor_map_ids=(),
        map_frontier_avoid_y_min={},
        map_stuck_hints={},
        base_ptr_addr=0x022349D4,
        notes="Unverified placeholder for White USA Rev 0 (Gen 5, 220-byte party struct).",
    ),
    "black2_usa_rev0": GameProfile(
        profile_id="black2_usa_rev0",
        game_name="Pokémon Black 2 (USA)",
        generation=5,
        region="USA",
        game_code="IREO",
        revision=0,
        verified=False,
        region_name="Unova",
        map_data_file="unova_maps.json",
        party_struct_size=220,
        badge_names=UNOVA_BADGES,
        battle_menu_coords={k: dict(v) for k, v in GEN5_BATTLE_MENU_COORDS.items()},
        story_milestones=(),
        home_town_map_id=None,
        starter_indoor_map_ids=(),
        map_frontier_avoid_y_min={},
        map_stuck_hints={},
        base_ptr_addr=0x0221E3EC,
        notes="Unverified placeholder for Black 2 USA Rev 0 (Gen 5, 220-byte party struct).",
    ),
    "white2_usa_rev0": GameProfile(
        profile_id="white2_usa_rev0",
        game_name="Pokémon White 2 (USA)",
        generation=5,
        region="USA",
        game_code="IRDO",
        revision=0,
        verified=False,
        region_name="Unova",
        map_data_file="unova_maps.json",
        party_struct_size=220,
        badge_names=UNOVA_BADGES,
        battle_menu_coords={k: dict(v) for k, v in GEN5_BATTLE_MENU_COORDS.items()},
        story_milestones=(),
        home_town_map_id=None,
        starter_indoor_map_ids=(),
        map_frontier_avoid_y_min={},
        map_stuck_hints={},
        base_ptr_addr=0x0221E42C,
        notes="Unverified placeholder for White 2 USA Rev 0 (Gen 5, 220-byte party struct).",
    ),
}


def get_profile(profile_id_or_path: str) -> GameProfile:
    """Resolve a GameProfile from a JSON file path or a built-in profile ID."""
    p = Path(profile_id_or_path)
    if p.is_file():
        return GameProfile.from_json(p)
    key = profile_id_or_path.strip().lower()
    if key in GAME_PROFILES:
        return GAME_PROFILES[key]
    raise KeyError(
        f"Unknown game profile {profile_id_or_path!r}. "
        f"Available: {', '.join(sorted(GAME_PROFILES))}"
    )


def list_profiles(
    generation: int | None = None,
    verified_only: bool = False,
) -> list[GameProfile]:
    """Return built-in GameProfiles filtered by generation and/or verified status."""
    out: list[GameProfile] = []
    for prof in GAME_PROFILES.values():
        if generation is not None and prof.generation != generation:
            continue
        if verified_only and not prof.verified:
            continue
        out.append(prof)
    return out


def detect_profile_from_header(game_code: str, revision: int) -> tuple[GameProfile | None, bool]:
    """Match an NDS header (game_code, revision) against GAME_PROFILES.

    Returns (profile, exact_revision_match).
    """
    code = game_code.strip().upper()
    fallback: GameProfile | None = None
    for prof in GAME_PROFILES.values():
        if prof.game_code.upper() == code:
            if prof.revision == int(revision):
                return prof, True
            if fallback is None:
                fallback = prof
    return fallback, False


def _extract_mcp_text(res: dict[str, Any]) -> str:
    for item in res.get("content", []):
        if item.get("type") == "text":
            return str(item.get("text", ""))
    return ""


def detect_profile_from_ram(mcp_client: Any) -> tuple[GameProfile | None, dict[str, Any]]:
    """Read the NDS header mirror in Main RAM (0x023FFE0C game_code, 0x023FFE1E revision)."""
    code_res = mcp_client.call_tool(
        "read_memory",
        {"domain": "arm9", "address": "0x023FFE0C", "length": 4, "format": "hex"},
    )
    rev_res = mcp_client.call_tool(
        "read_memory",
        {"domain": "arm9", "address": "0x023FFE1E", "length": 1, "format": "hex"},
    )
    code_txt = _extract_mcp_text(code_res)
    rev_txt = _extract_mcp_text(rev_res)

    game_code = ""
    try:
        code_hex = json.loads(code_txt).get("hex", "")
        game_code = bytes.fromhex(code_hex).decode("ascii", errors="ignore").strip("\x00 ")[:4]
    except Exception:
        game_code = ""

    revision = 0
    try:
        rev_hex = json.loads(rev_txt).get("hex", "")
        if rev_hex:
            revision = int(rev_hex, 16)
    except Exception:
        revision = 0

    prof, exact = detect_profile_from_header(game_code, revision)
    meta = {
        "game_code": game_code,
        "revision": revision,
        "exact_revision_match": exact,
        "profile_id": prof.profile_id if prof else None,
        "verified": prof.verified if prof else False,
    }
    return prof, meta
