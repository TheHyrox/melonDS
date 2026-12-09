#!/usr/bin/env python3
"""
Pokémon Pearl (USA, APAE) RAM-to-JSON perception layer.

Reads DS RAM via the melonDS MCP `read_memory` tool, decrypts Gen 4 236-byte
party Pokémon structures, and produces both a compact JSON state and a
human-readable summary of overworld, party, battle, and UI state.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from game_profiles import GameProfile, SINNOH_BADGES, detect_profile_from_ram, get_profile

# Gen 4/5 block permutation table indexed by ((pid >> 13) & 0x1F) % 24.
# Each tuple maps physical block slot (0..3) -> logical block (0=A, 1=B, 2=C, 3=D).
_BLOCK_ORDERS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1),
    (1, 0, 2, 3), (1, 0, 3, 2), (1, 2, 0, 3), (1, 2, 3, 0), (1, 3, 0, 2), (1, 3, 2, 0),
    (2, 0, 1, 3), (2, 0, 3, 1), (2, 1, 0, 3), (2, 1, 3, 0), (2, 3, 0, 1), (2, 3, 1, 0),
    (3, 0, 1, 2), (3, 0, 2, 1), (3, 1, 0, 2), (3, 1, 2, 0), (3, 2, 0, 1), (3, 2, 1, 0),
)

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

FACING_DIRECTIONS: dict[int, str] = {
    0: "Up",
    1: "Down",
    2: "Left",
    3: "Right",
}

_LCG_MULT = 0x41C64E6D
_LCG_ADD = 0x00006073


def _lcg_next(seed: int) -> int:
    return (seed * _LCG_MULT + _LCG_ADD) & 0xFFFFFFFF


def _xor_crypt_words(data: bytes, seed: int) -> bytes:
    """Encrypt/decrypt a little-endian 16-bit word buffer using the Gen 4 LCG."""
    out = bytearray(len(data))
    state = seed & 0xFFFFFFFF
    for off in range(0, len(data), 2):
        state = _lcg_next(state)
        word = struct.unpack_from("<H", data, off)[0] ^ ((state >> 16) & 0xFFFF)
        struct.pack_into("<H", out, off, word)
    return bytes(out)


def decode_status_condition(status: int) -> str:
    """Decode Gen 4 32-bit status bitfield into a human-readable string."""
    if status == 0:
        return "OK"
    parts: list[str] = []
    sleep_turns = status & 0x07
    if sleep_turns:
        parts.append(f"SLP({sleep_turns})")
    if status & 0x08:
        parts.append("PSN")
    if status & 0x10:
        parts.append("BRN")
    if status & 0x20:
        parts.append("FRZ")
    if status & 0x40:
        parts.append("PAR")
    if status & 0x80:
        parts.append("TOX")
    return "/".join(parts) if parts else f"STATUS({status:#x})"


def _decrypt_pkm_blocks(
    raw: bytes,
    *,
    expected_size: int,
    max_species_id: int,
    resolve_species: Callable[[int], str] | None = None,
    resolve_move: Callable[[int], dict[str, Any] | None] | None = None,
) -> dict[str, Any] | None:
    """Decrypt and parse a Gen 4 (236-byte) or Gen 5 (220-byte) party Pokémon struct."""
    if len(raw) != expected_size:
        return None

    pid = struct.unpack_from("<I", raw, 0x00)[0]
    checksum = struct.unpack_from("<H", raw, 0x06)[0]
    if pid == 0 and checksum == 0:
        return None

    dec_core = _xor_crypt_words(raw[0x08:0x88], checksum)
    words_sum = sum(struct.unpack_from("<64H", dec_core, 0)) & 0xFFFF
    if words_sum != checksum:
        return None

    shift = ((pid >> 13) & 0x1F) % 24
    order = _BLOCK_ORDERS[shift]
    blocks: list[bytes] = [b"", b"", b"", b""]
    for phys_idx, logical_idx in enumerate(order):
        blocks[logical_idx] = dec_core[phys_idx * 32 : (phys_idx + 1) * 32]

    block_a, block_b = blocks[0], blocks[1]
    species_id = struct.unpack_from("<H", block_a, 0x00)[0]
    if not (1 <= species_id <= max_species_id):
        return None

    held_item = struct.unpack_from("<H", block_a, 0x02)[0]
    xp = struct.unpack_from("<I", block_a, 0x08)[0]

    move_ids = struct.unpack_from("<4H", block_b, 0x00)
    move_pps = struct.unpack_from("<4B", block_b, 0x08)

    moves: list[dict[str, Any]] = []
    for mid, pp in zip(move_ids, move_pps):
        if mid == 0:
            continue
        m_info = resolve_move(mid) if resolve_move else None
        moves.append({
            "id": mid,
            "name": m_info["name"] if m_info else f"Move#{mid}",
            "type": m_info["type"] if m_info else "Unknown",
            "pp": pp,
        })

    dec_battle = _xor_crypt_words(raw[0x88:expected_size], pid)
    status_raw = struct.unpack_from("<I", dec_battle, 0x00)[0]
    level = dec_battle[0x04]
    hp = struct.unpack_from("<H", dec_battle, 0x06)[0]
    max_hp = struct.unpack_from("<H", dec_battle, 0x08)[0]
    atk, defense, spe, spa, spd = struct.unpack_from("<5H", dec_battle, 0x0A)

    if not (1 <= level <= 100) or not (1 <= max_hp <= 999) or hp > max_hp:
        return None

    species_name = resolve_species(species_id) if resolve_species else f"Species#{species_id}"
    return {
        "species_id": species_id,
        "species": species_name,
        "level": level,
        "hp": hp,
        "max_hp": max_hp,
        "status": decode_status_condition(status_raw),
        "xp": xp,
        "held_item": held_item,
        "moves": moves,
        "stats": {"atk": atk, "def": defense, "spe": spe, "spa": spa, "spd": spd},
    }


def decrypt_gen4_pkm(
    raw: bytes,
    resolve_species: Callable[[int], str] | None = None,
    resolve_move: Callable[[int], dict[str, Any] | None] | None = None,
) -> dict[str, Any] | None:
    """Decrypt and parse a 236-byte Gen 4 party Pokémon structure.

    Returns None if the slot is empty, uninitialized, or fails checksum/sanity validation.
    """
    return _decrypt_pkm_blocks(
        raw,
        expected_size=236,
        max_species_id=493,
        resolve_species=resolve_species,
        resolve_move=resolve_move,
    )


def decrypt_gen5_pkm(
    raw: bytes,
    resolve_species: Callable[[int], str] | None = None,
    resolve_move: Callable[[int], dict[str, Any] | None] | None = None,
) -> dict[str, Any] | None:
    """Decrypt and parse a 220-byte Gen 5 party Pokémon structure.

    Returns None if the slot is empty, uninitialized, or fails checksum/sanity validation.
    """
    return _decrypt_pkm_blocks(
        raw,
        expected_size=220,
        max_species_id=649,
        resolve_species=resolve_species,
        resolve_move=resolve_move,
    )


def encrypt_gen4_pkm(
    *,
    pid: int,
    species_id: int,
    level: int,
    hp: int,
    max_hp: int,
    xp: int = 0,
    moves: list[tuple[int, int]] | None = None,
    status: int = 0,
    held_item: int = 0,
    stats: tuple[int, int, int, int, int] = (20, 20, 20, 20, 20),
) -> bytes:
    """Build and encrypt a valid 236-byte Gen 4 party Pokémon struct (used in tests)."""
    block_a = bytearray(32)
    struct.pack_into("<HH", block_a, 0x00, species_id, held_item)
    struct.pack_into("<I", block_a, 0x08, xp)

    block_b = bytearray(32)
    for idx, (mid, pp) in enumerate((moves or [])[:4]):
        struct.pack_into("<H", block_b, idx * 2, mid)
        block_b[0x08 + idx] = pp

    blocks = [bytes(block_a), bytes(block_b), bytes(32), bytes(32)]
    shift = ((pid >> 13) & 0x1F) % 24
    order = _BLOCK_ORDERS[shift]

    plain_core = b"".join(blocks[logical_idx] for logical_idx in order)
    checksum = sum(struct.unpack_from("<64H", plain_core, 0)) & 0xFFFF
    enc_core = _xor_crypt_words(plain_core, checksum)

    battle = bytearray(100)
    struct.pack_into("<I", battle, 0x00, status)
    battle[0x04] = level
    struct.pack_into("<HH", battle, 0x06, hp, max_hp)
    struct.pack_into("<5H", battle, 0x0A, *stats)
    enc_battle = _xor_crypt_words(bytes(battle), pid)

    header = bytearray(8)
    struct.pack_into("<I", header, 0x00, pid)
    struct.pack_into("<H", header, 0x06, checksum)
    return bytes(header) + enc_core + enc_battle


_COMMON_GEN4_ITEMS: dict[int, str] = {
    1: "Master Ball",
    2: "Ultra Ball",
    3: "Great Ball",
    4: "Poké Ball",
    5: "Safari Ball",
    6: "Net Ball",
    7: "Dive Ball",
    8: "Nest Ball",
    9: "Repeat Ball",
    10: "Timer Ball",
    11: "Luxury Ball",
    12: "Premier Ball",
    13: "Dusk Ball",
    14: "Heal Ball",
    15: "Quick Ball",
    17: "Potion",
    18: "Antidote",
    19: "Burn Heal",
    20: "Ice Heal",
    21: "Awakening",
    22: "Parlyz Heal",
    23: "Full Restore",
    24: "Max Potion",
    25: "Hyper Potion",
    26: "Super Potion",
    27: "Full Heal",
    28: "Revive",
    29: "Max Revive",
    76: "Super Repel",
    77: "Max Repel",
    78: "Escape Rope",
    79: "Repel",
    428: "Explorer Kit",
    433: "Journal",
    437: "Pal Pad",
    444: "Town Map",
    445: "Vs. Seeker",
    446: "Coin Case",
    447: "Old Rod",
    448: "Good Rod",
    449: "Super Rod",
    450: "Bicycle",
    458: "Red Chain",
    459: "Parcel",
    460: "Coupon 1",
    461: "Coupon 2",
    462: "Coupon 3",
}


def decode_badges(bitmask: int, badge_names: tuple[str, ...] = SINNOH_BADGES) -> list[str]:
    """Convert a badge bitmask into badge names."""
    return [name for idx, name in enumerate(badge_names) if bitmask & (1 << idx)]


@dataclass
class PearlMemoryProfile(GameProfile):
    """Backward-compatible alias for Pokémon Pearl (USA, APAE Rev 5) GameProfile."""


@dataclass
class PearlGameState:
    """Structured snapshot of Gen 4/5 DS Pokémon RAM state."""

    game_loaded: bool = False
    ui_state: str = "title_or_intro"
    profile_id: str = "pearl_usa_rev5"
    generation: int = 4
    overworld: dict[str, Any] = field(default_factory=dict)
    party: list[dict[str, Any]] = field(default_factory=list)
    battle: dict[str, Any] = field(default_factory=lambda: {"active": False})
    map_events: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"warps": [], "npcs": [], "interactables": []}
    )
    dialogue_text: str = ""
    can_move: bool = True
    story_flags_count: int = 0
    story_milestones: dict[str, Any] = field(default_factory=dict)
    bag: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    pokedex: dict[str, Any] = field(default_factory=dict)
    terrain: dict[str, list[list[int]]] = field(default_factory=dict)
    pc_box_has_space: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    def to_summary(self) -> str:
        if not self.game_loaded:
            return f"UI: {self.ui_state} (save/overworld not loaded yet; use A or touchscreen to advance)."

        ov = self.overworld
        loc = ov.get("map_name", f"Map#{ov.get('map_id', '?')}")
        badges = ov.get("badges", [])
        badge_str = ", ".join(badges) if badges else "None"
        lines = [
            f"UI: {self.ui_state} | Location: {loc} (Map {ov.get('map_id')}) "
            f"@ ({ov.get('x')}, {ov.get('y')}, z={ov.get('z')}) facing {ov.get('facing', '?')}",
            f"Badges ({len(badges)}): {badge_str} | Money: ${ov.get('money', 0)} | Story Flags: {self.story_flags_count}",
        ]
        if self.party:
            party_strs = []
            for p in self.party:
                m_str = ", ".join(f"{m['name']}({m['pp']})" for m in p.get("moves", []))
                party_strs.append(
                    f"{p['species']} Lv.{p['level']} {p['hp']}/{p['max_hp']}HP [{p['status']}] ({m_str})"
                )
            lines.append("Party: " + " | ".join(party_strs))
        else:
            lines.append("Party: empty")

        if self.battle.get("active"):
            opp = self.battle.get("opponent")
            if opp:
                lines.append(
                    f"Battle Opponent: {opp['species']} Lv.{opp['level']} "
                    f"{opp['hp']}/{opp['max_hp']}HP [{opp['status']}]"
                )
            else:
                lines.append("Battle: active (opponent data pending)")
            opts = self.battle.get("options") or {}
            if opts:
                lines.append(
                    "Battle Menu (touchscreen): "
                    + ", ".join(f"{k}=({v['x']},{v['y']})" for k, v in opts.items())
                )
            bmoves = self.battle.get("moves") or []
            if bmoves:
                m_strs = [
                    f"[{m['slot']}] {m['name']} ({m['type']}, PP={m['pp']}, {m.get('effectiveness', '1x')}) tap=({m['touch_x']},{m['touch_y']})"
                    for m in bmoves
                ]
                lines.append("Battle Moves (after FIGHT): " + " | ".join(m_strs))

        warps = self.map_events.get("warps") or []
        npcs = self.map_events.get("npcs") or []
        inter = self.map_events.get("interactables") or []
        if warps:
            w_str = ", ".join(f"({w['x']},{w['y']})->{w['dest_map_name']}" for w in warps[:8])
            lines.append(f"Warps/Stairs/Doors: {w_str}")
        if npcs:
            n_str = ", ".join(f"NPC#{n['id']}@({n['x']},{n['y']})" for n in npcs[:8])
            lines.append(f"NPCs: {n_str}")
        if inter:
            i_str = ", ".join(f"({it['x']},{it['y']})" for it in inter[:10])
            lines.append(f"Interactables: {i_str}")
        if self.bag:
            bag_parts: list[str] = []
            for pocket, entries in self.bag.items():
                if entries:
                    items_s = ", ".join(f"{e['name']} x{e['qty']}" for e in entries[:6])
                    bag_parts.append(f"{pocket}: [{items_s}]")
            if bag_parts:
                lines.append("Bag: " + " | ".join(bag_parts))
        if self.pokedex and (self.pokedex.get("seen_count", 0) > 0 or self.pokedex.get("caught_count", 0) > 0):
            caught_list = ", ".join(self.pokedex.get("caught_species", [])[:8])
            lines.append(
                f"Pokédex: Caught {self.pokedex.get('caught_count', 0)}"
                + (f" ({caught_list})" if caught_list else "")
                + f" | Seen {self.pokedex.get('seen_count', 0)}"
            )
        if self.dialogue_text:
            lines.append(f'Dialogue: "{self.dialogue_text}"')
        if not self.can_move:
            if self.battle.get("active"):
                lines.append("IN BATTLE: Use tap_screen(128,96) for FIGHT, then tap_screen(x,y) on a move above (or press A to advance battle text).")
            else:
                lines.append("CONTROL LOCKED (dialogue/cutscene/menu active): You CANNOT walk right now! Use press_sequence(['A']) or ['B'] to advance.")
        return "\n".join(lines)


def infer_dialogue_speaker(state: PearlGameState) -> str:
    """Infer the nearest NPC or interactable object for an active dialogue."""
    if not state.game_loaded:
        return "System/Intro"
    px = int(state.overworld.get("x", 0))
    py = int(state.overworld.get("y", 0))
    best_npc = None
    best_dist = 99
    for npc in state.map_events.get("npcs") or []:
        d = abs(int(npc["x"]) - px) + abs(int(npc["y"]) - py)
        if d <= 2 and d < best_dist:
            best_dist = d
            best_npc = npc
    if best_npc is not None:
        return f"NPC #{best_npc['id']} @ ({best_npc['x']},{best_npc['y']})"
    for it in state.map_events.get("interactables") or []:
        d = abs(int(it["x"]) - px) + abs(int(it["y"]) - py)
        if d <= 2:
            return f"Object/Sign @ ({it['x']},{it['y']})"
    return "System/Event"


def log_dialogue_if_present(state: PearlGameState, memory: Any, turn: int) -> None:
    """Persist active RAM dialogue text to MemoryStore attached to speaker and timeline."""
    if not state.dialogue_text:
        return
    ov = state.overworld if state.game_loaded else {}
    memory.record_dialogue(
        turn=turn,
        map_id=ov.get("map_id"),
        map_name=ov.get("map_name", "Title/Intro"),
        x=ov.get("x"),
        y=ov.get("y"),
        speaker=infer_dialogue_speaker(state),
        text=state.dialogue_text,
    )


def render_local_ascii_map(
    state: PearlGameState,
    visited_tiles: set[tuple[int, int]] | None = None,
    blocked_tiles: set[tuple[int, int]] | None = None,
    radius_x: int = 7,
    radius_y: int = 5,
) -> str:
    """Render a compact ASCII local grid centered on the player's (x, y)."""
    if not state.game_loaded:
        return "(no map loaded)"

    px = int(state.overworld.get("x", 0))
    py = int(state.overworld.get("y", 0))
    visited = visited_tiles or set()
    blocked = set(blocked_tiles or set())
    terrain = getattr(state, "terrain", None) or {}
    for bx, by in terrain.get("blocked_tiles") or []:
        blocked.add((int(bx), int(by)))
    grass_tiles = {(int(gx), int(gy)) for gx, gy in (terrain.get("grass_tiles") or [])}
    water_tiles = {(int(wx), int(wy)) for wx, wy in (terrain.get("water_tiles") or [])}
    ledge_tiles: dict[tuple[int, int], str] = {}
    for entry in terrain.get("ledge_tiles") or []:
        if len(entry) >= 3:
            ledge_tiles[(int(entry[0]), int(entry[1]))] = str(entry[2])
        else:
            ledge_tiles[(int(entry[0]), int(entry[1]))] = "_"

    warp_coords = {(int(w["x"]), int(w["y"])) for w in (state.map_events.get("warps") or [])}
    npc_coords = {(int(n["x"]), int(n["y"])) for n in (state.map_events.get("npcs") or [])}
    inter_coords = {(int(it["x"]), int(it["y"])) for it in (state.map_events.get("interactables") or [])}

    rows: list[str] = []
    for y in range(py - radius_y, py + radius_y + 1):
        cells: list[str] = []
        for x in range(px - radius_x, px + radius_x + 1):
            pos = (x, y)
            if pos == (px, py):
                ch = "@"
            elif pos in warp_coords:
                ch = "W"
            elif pos in npc_coords:
                ch = "N"
            elif pos in inter_coords:
                ch = "I"
            elif pos in blocked:
                ch = "#"
            elif pos in water_tiles:
                ch = "~"
            elif pos in ledge_tiles:
                ch = ledge_tiles[pos]
            elif pos in grass_tiles:
                ch = "g"
            elif pos in visited:
                ch = "."
            else:
                ch = "?"
            cells.append(ch)
        rows.append(f"y={y:>3}: " + " ".join(cells))
    legend = "Legend: @=You W=Warp/Stairs/Door N=NPC I=Interactable #=Blocked g=Grass ~=Water v/^/</>/ _=Ledge .=Visited ?=Unexplored"
    return "\n".join(rows + [legend])


_GEN4_PUNCT: dict[int, str] = {
    0x01AB: "!",
    0x01AC: "?",
    0x01AD: ".",
    0x01AE: "-",
    0x01AF: "...",
    0x01B0: "\"",
    0x01B1: "\"",
    0x01B2: "'",
    0x01B3: "'",
    0x01B4: "(M)",
    0x01B5: "(F)",
    0x01B6: "$",
    0x01B7: ",",
    0x01B8: "x",
    0x01B9: "/",
    0x01BA: "(",
    0x01BB: ")",
    0x01DE: " ",
    0xE000: "\n",
    0x25BC: "\n",
    0x25BD: "\n",
}


def decode_gen4_text(raw: bytes) -> str:
    """Decode Gen 4 16-bit character encoding into clean UTF-8 text."""
    chars: list[str] = []
    for off in range(0, len(raw) - 1, 2):
        code = struct.unpack_from("<H", raw, off)[0]
        if code == 0xFFFF:
            break
        if code == 0xFFFE:
            # Control/variable tag: skip tag
            continue
        if 0x0121 <= code <= 0x012A:
            chars.append(chr(ord("0") + (code - 0x0121)))
        elif 0x012B <= code <= 0x0144:
            chars.append(chr(ord("A") + (code - 0x012B)))
        elif 0x0145 <= code <= 0x015E:
            chars.append(chr(ord("a") + (code - 0x0145)))
        elif code in _GEN4_PUNCT:
            chars.append(_GEN4_PUNCT[code])
        elif code == 0x0000:
            continue
    return " ".join("".join(chars).split())


_BATTLE_MENU_COORDS: dict[str, dict[str, int]] = {
    "FIGHT": {"x": 128, "y": 96},
    "BAG": {"x": 45, "y": 160},
    "POKEMON": {"x": 128, "y": 165},
    "RUN": {"x": 210, "y": 160},
}

_MOVE_SLOT_COORDS: tuple[tuple[int, int], ...] = (
    (68, 66),
    (188, 66),
    (68, 128),
    (188, 128),
)


def _is_valid_ds_ram_ptr(ptr: int) -> bool:
    return 0x02000000 <= ptr < 0x02400000


class PokemonPearlRAMReader:
    """Reads Pokémon Pearl (USA) RAM via an MCP client's `read_memory` tool."""

    def __init__(
        self,
        mcp_client: Any,
        library: Any | None = None,
        profile: PearlMemoryProfile | None = None,
    ) -> None:
        self.mcp = mcp_client
        self.library = library
        self.profile = profile or PearlMemoryProfile()
        self._stale_battle_override: bool = False

    def probe_stale_battle(self) -> bool:
        """Probe whether the emulator is actually in the overworld despite a stale in_battle RAM flag."""
        before = self.read_state()
        if not before.game_loaded or before.ui_state != "battle":
            return False
        opp = (before.battle or {}).get("opponent")
        if opp is not None and int(opp.get("hp", 0)) > 0:
            return False
        pos_before = (
            before.overworld.get("map_id"),
            before.overworld.get("x"),
            before.overworld.get("y"),
        )
        for btn in ("Down", "Right"):
            handled = False
            try:
                res = self.mcp.call_tool(
                    "step_action",
                    {"buttons": [btn], "hold_frames": 14, "wait_frames": 16, "resume_after": True},
                )
                if not res.get("isError"):
                    for blk in res.get("content", []):
                        if blk.get("type") == "text":
                            data = json.loads(blk["text"])
                            if isinstance(data, dict) and data.get("ok") and "frames_stepped" in data:
                                handled = True
                                break
            except Exception:
                pass
            if not handled:
                try:
                    self.mcp.call_tool("inject_input", {"buttons": [btn], "mode": "press", "frames": 14})
                    self.mcp.call_tool("step_frames", {"count": 16})
                    self.mcp.call_tool("resume", {})
                except Exception:
                    pass
            after = self.read_state()
            if after.game_loaded:
                pos_after = (
                    after.overworld.get("map_id"),
                    after.overworld.get("x"),
                    after.overworld.get("y"),
                )
                if pos_after != pos_before:
                    self._stale_battle_override = True
                    return True
        return False

    def _read_bytes(self, address: int, length: int, domain: str = "arm9") -> bytes:
        res = self.mcp.call_tool(
            "read_memory",
            {"address": hex(address), "length": length, "domain": domain, "format": "hex"},
        )
        if res.get("isError"):
            raise RuntimeError(f"read_memory error at {hex(address)}")
        for block in res.get("content", []):
            if block.get("type") == "text":
                payload = json.loads(block["text"])
                return bytes.fromhex(payload["hex"])
        raise RuntimeError(f"No text payload from read_memory at {hex(address)}")

    def _read_bytes_batch(self, specs: list[tuple[int, int, str]]) -> list[bytes]:
        """Read multiple (address, length, domain) ranges in one RPC when supported, else fall back."""
        if not specs:
            return []
        try:
            res = self.mcp.call_tool(
                "read_memory_batch",
                {
                    "reads": [
                        {"address": hex(addr), "length": length, "domain": domain}
                        for addr, length, domain in specs
                    ]
                },
            )
            if not res.get("isError"):
                for block in res.get("content", []):
                    if block.get("type") == "text":
                        payload = json.loads(block["text"])
                        results = payload.get("results")
                        if isinstance(results, list) and len(results) == len(specs):
                            return [bytes.fromhex(item["hex"]) for item in results]
        except Exception:
            pass
        return [self._read_bytes(addr, length, domain) for addr, length, domain in specs]

    def _read_u8(self, address: int) -> int:
        return self._read_bytes(address, 1)[0]

    def _read_u16(self, address: int) -> int:
        return struct.unpack("<H", self._read_bytes(address, 2))[0]

    def _read_s16(self, address: int) -> int:
        return struct.unpack("<h", self._read_bytes(address, 2))[0]

    def _read_u32(self, address: int) -> int:
        return struct.unpack("<I", self._read_bytes(address, 4))[0]

    def _resolve_species(self, species_id: int) -> str:
        if self.library is not None:
            entry = self.library.get_pokemon(species_id)
            if entry:
                return entry["name"]
        return f"Species#{species_id}"

    def _resolve_move(self, move_id: int) -> dict[str, Any] | None:
        if self.library is not None:
            return self.library.get_move(move_id)
        return None

    def _resolve_map_name(self, map_id: int) -> str:
        if self.library is not None:
            return self.library.get_map_name(map_id)
        return f"Map#{map_id}"

    def _read_dialogue_text(self, ptr_addr: int) -> str:
        try:
            str_ptr = self._read_u32(ptr_addr)
            if not _is_valid_ds_ram_ptr(str_ptr):
                return ""
            hdr = self._read_bytes(str_ptr, 8)
            cap, length = struct.unpack_from("<HH", hdr, 0)
            if cap == 0 or cap > 2048 or length == 0 or length > cap:
                return ""
            raw = self._read_bytes(str_ptr + 8, min(length * 2, 1024))
            return decode_gen4_text(raw)
        except Exception:
            return ""

    def _read_active_map_objects(self, base: int) -> list[dict[str, Any]] | None:
        """Read live active NPCs from FieldSystem->mapObjMan, excluding hidden/player/border objects."""
        mgr_ptr_off = getattr(self.profile, "map_obj_mgr_ptr_offset", None)
        if mgr_ptr_off is None:
            return None
        try:
            mgr_ptr = self._read_u32(base + mgr_ptr_off)
            if not _is_valid_ds_ram_ptr(mgr_ptr):
                return None
            mgr_hdr = self._read_bytes(mgr_ptr, 0x128)
            max_objects = struct.unpack_from("<I", mgr_hdr, 0x04)[0]
            objects_ptr = struct.unpack_from("<I", mgr_hdr, 0x124)[0]
            if not (1 <= max_objects <= 64) or not _is_valid_ds_ram_ptr(objects_ptr):
                return None
            raw = self._read_bytes(objects_ptr, max_objects * 0x128)
        except Exception:
            return None

        npcs: list[dict[str, Any]] = []
        for i in range(max_objects):
            off = i * 0x128
            status = struct.unpack_from("<I", raw, off + 0x00)[0]
            # Bit 0 = active slot; Bit 9 (0x200) = hidden/invisible object.
            if (status & 0x1) == 0 or (status & 0x200) != 0:
                continue
            local_id = struct.unpack_from("<I", raw, off + 0x08)[0]
            if local_id == 0xFF:
                continue
            script = struct.unpack_from("<I", raw, off + 0x20)[0]
            if script == 0xFFFF:
                continue
            facing_raw = struct.unpack_from("<i", raw, off + 0x28)[0]
            cx = struct.unpack_from("<i", raw, off + 0x64)[0]
            cz = struct.unpack_from("<i", raw, off + 0x6C)[0]
            if 0 <= cx < 1024 and 0 <= cz < 1024:
                npcs.append({
                    "id": local_id,
                    "x": cx,
                    "y": cz,
                    "script": script,
                    "facing": FACING_DIRECTIONS.get(facing_raw, str(facing_raw)),
                })
        return npcs

    def _read_map_events(
        self,
        header_addr: int,
        hdr: bytes | None = None,
        active_npcs: list[dict[str, Any]] | None = None,
        flags_full: bytes | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        events: dict[str, list[dict[str, Any]]] = {"warps": [], "npcs": [], "interactables": []}
        try:
            if hdr is None:
                hdr = self._read_bytes(header_addr, 32)
            bg_n, obj_n, warp_n, _coord_n, bg_p, obj_p, warp_p, _coord_p = struct.unpack("<8I", hdr)
        except Exception:
            if active_npcs is not None:
                events["npcs"] = active_npcs
            return events

        if 1 <= warp_n <= 64 and _is_valid_ds_ram_ptr(warp_p):
            try:
                raw = self._read_bytes(warp_p, warp_n * 12)
                for i in range(warp_n):
                    wx, wy, dest_map, _dest_warp, _ = struct.unpack_from("<HHHHI", raw, i * 12)
                    if wx < 1024 and wy < 1024:
                        events["warps"].append({
                            "x": wx,
                            "y": wy,
                            "dest_map_id": dest_map,
                            "dest_map_name": self._resolve_map_name(dest_map),
                        })
            except Exception:
                pass

        if 1 <= bg_n <= 64 and _is_valid_ds_ram_ptr(bg_p):
            try:
                raw = self._read_bytes(bg_p, bg_n * 20)
                for i in range(bg_n):
                    script, btype, bx, by, _bz, _bdir = struct.unpack_from("<HHIIIH", raw, i * 20)
                    if bx < 1024 and by < 1024:
                        events["interactables"].append({
                            "x": bx,
                            "y": by,
                            "type": btype,
                            "script": script,
                        })
            except Exception:
                pass

        if active_npcs is not None:
            events["npcs"] = active_npcs
        elif 1 <= obj_n <= 64 and _is_valid_ds_ram_ptr(obj_p):
            try:
                raw = self._read_bytes(obj_p, obj_n * 32)
                for i in range(obj_n):
                    off = i * 32
                    local_id = struct.unpack_from("<H", raw, off)[0]
                    flag = struct.unpack_from("<H", raw, off + 0x08)[0]
                    script = struct.unpack_from("<H", raw, off + 0x0A)[0]
                    if script == 0xFFFF:
                        continue
                    if (
                        flag != 0
                        and flags_full is not None
                        and (flag >> 3) < len(flags_full)
                        and ((flags_full[flag >> 3] >> (flag & 7)) & 1) != 0
                    ):
                        continue
                    ox, oy = struct.unpack_from("<HH", raw, off + 0x18)
                    if ox < 1024 and oy < 1024:
                        events["npcs"].append({
                            "id": local_id,
                            "x": ox,
                            "y": oy,
                            "script": script,
                        })
            except Exception:
                pass

        return events

    def _read_bag(self, base: int) -> dict[str, list[dict[str, Any]]]:
        """Read non-empty Bag pockets from DS RAM."""
        p = self.profile
        pockets_spec = (
            ("items", getattr(p, "bag_items_offset", None), getattr(p, "bag_items_count", 0)),
            ("key_items", getattr(p, "bag_key_items_offset", None), getattr(p, "bag_key_items_count", 0)),
            ("medicine", getattr(p, "bag_medicine_offset", None), getattr(p, "bag_medicine_count", 0)),
            ("pokeballs", getattr(p, "bag_pokeballs_offset", None), getattr(p, "bag_pokeballs_count", 0)),
            ("tms_hms", getattr(p, "bag_tms_offset", None), getattr(p, "bag_tms_count", 0)),
            ("berries", getattr(p, "bag_berries_offset", None), getattr(p, "bag_berries_count", 0)),
            ("battle_items", getattr(p, "bag_battle_items_offset", None), getattr(p, "bag_battle_items_count", 0)),
        )
        bag: dict[str, list[dict[str, Any]]] = {}
        for pname, off, count in pockets_spec:
            if off is None or count <= 0:
                continue
            try:
                raw = self._read_bytes(base + off, count * 4)
            except Exception:
                continue
            entries: list[dict[str, Any]] = []
            for i in range(count):
                item_id, qty = struct.unpack_from("<HH", raw, i * 4)
                if item_id == 0 or qty == 0 or item_id > 700 or qty > 999:
                    continue
                entries.append({
                    "id": item_id,
                    "name": _COMMON_GEN4_ITEMS.get(item_id, f"Item#{item_id}"),
                    "qty": qty,
                })
            if entries:
                bag[pname] = entries
        return bag

    def _read_pokedex(self, base: int) -> dict[str, Any]:
        """Read Pokédex Caught & Seen species bitfields from DS RAM."""
        p = self.profile
        c_off = getattr(p, "pokedex_caught_offset", None)
        s_off = getattr(p, "pokedex_seen_offset", None)
        d_len = int(getattr(p, "pokedex_len", 64) or 64)
        if c_off is None and s_off is None:
            return {}
        out: dict[str, Any] = {"caught_count": 0, "seen_count": 0, "caught_species": [], "seen_species": []}
        max_species = min(493, d_len * 8)
        for key, off in (("caught_species", c_off), ("seen_species", s_off)):
            if off is None:
                continue
            try:
                raw = self._read_bytes(base + off, d_len)
            except Exception:
                continue
            species_list: list[str] = []
            for sid in range(1, max_species + 1):
                bit_idx = sid - 1
                if (raw[bit_idx >> 3] >> (bit_idx & 7)) & 1:
                    species_list.append(self._resolve_species(sid))
            out[key] = species_list
            out["caught_count" if key == "caught_species" else "seen_count"] = len(species_list)
        return out

    def _read_terrain_grid(
        self,
        px: int,
        py: int,
        base: int | None = None,
        radius_x: int = 28,
        radius_y: int = 28,
    ) -> dict[str, list[list[Any]]]:
        """Read live 2x2 Gen 4 u16 collision/terrain chunks from LandDataManager (or static fallback)."""
        chunk_map: dict[tuple[int, int], bytes] = {}
        ldm_off = getattr(self.profile, "land_data_mgr_ptr_offset", None)
        chunks_off = int(getattr(self.profile, "land_data_chunks_offset", 0x90))
        if base is not None and ldm_off is not None:
            try:
                ldm_ptr = self._read_u32(base + int(ldm_off))
                if _is_valid_ds_ram_ptr(ldm_ptr):
                    meta_chunks = self._read_bytes_batch([
                        (ldm_ptr + chunks_off, 16, "arm9"),
                        (ldm_ptr + chunks_off + 0x30, 8, "arm9"),
                    ])
                    slots = struct.unpack("<4I", meta_chunks[0])
                    matrix_w, matrix_h = struct.unpack("<2I", meta_chunks[1])
                    cx, cy = px // 32, py // 32
                    rx, ry = px % 32, py % 32
                    tl_cx = cx if rx >= 16 else cx - 1
                    tl_cy = cy if ry >= 16 else cy - 1
                    chunk_specs = [
                        (tl_cx + dx, tl_cy + dy, slots[dy * 2 + dx])
                        for dy in range(2)
                        for dx in range(2)
                    ]
                    valid_specs = [(ccx, ccy, ptr) for ccx, ccy, ptr in chunk_specs if _is_valid_ds_ram_ptr(ptr)]
                    if valid_specs:
                        raw_bufs = self._read_bytes_batch([(ptr, 2048, "arm9") for _, _, ptr in valid_specs])
                        for (ccx, ccy, _), buf in zip(valid_specs, raw_bufs):
                            chunk_map[(ccx, ccy)] = buf
                        # 1x1 interior maps may keep chunk (0, 0) in another slot (e.g. slots[3]) if px/py >= 16.
                        if matrix_w == 1 and matrix_h == 1:
                            c00 = chunk_map.get((0, 0))
                            if c00 is None or c00 == b"\xff" * 2048:
                                other_ptrs = [ptr for ptr in slots if _is_valid_ds_ram_ptr(ptr)]
                                if other_ptrs:
                                    for buf in self._read_bytes_batch([(ptr, 2048, "arm9") for ptr in other_ptrs]):
                                        if buf != b"\xff" * 2048:
                                            chunk_map[(0, 0)] = buf
                                            break
            except Exception:
                chunk_map = {}

        if not chunk_map:
            grid_addr = getattr(self.profile, "collision_grid_addr", None)
            if not grid_addr or not _is_valid_ds_ram_ptr(int(grid_addr)):
                return {}
            try:
                chunk_map[(px // 32, py // 32)] = self._read_bytes(int(grid_addr), 2048)
            except Exception:
                return {}

        blocked_tiles: list[list[int]] = []
        grass_tiles: list[list[int]] = []
        water_tiles: list[list[int]] = []
        ledge_tiles: list[list[Any]] = []
        for wy in range(py - radius_y, py + radius_y + 1):
            ccy = wy // 32
            ry = wy % 32
            for wx in range(px - radius_x, px + radius_x + 1):
                raw = chunk_map.get((wx // 32, ccy))
                if raw is None:
                    continue
                val = struct.unpack_from("<H", raw, (ry * 32 + (wx % 32)) * 2)[0]
                beh = val & 0xFF
                if 0x38 <= beh <= 0x3B:
                    ledge_char = {0x38: ">", 0x39: "<", 0x3A: "^", 0x3B: "v"}[beh]
                    ledge_tiles.append([wx, wy, ledge_char])
                elif 0x10 <= beh <= 0x17:
                    water_tiles.append([wx, wy])
                elif val & 0x8000:
                    blocked_tiles.append([wx, wy])
                elif beh == 0x02:
                    grass_tiles.append([wx, wy])
        return {
            "blocked_tiles": blocked_tiles,
            "grass_tiles": grass_tiles,
            "water_tiles": water_tiles,
            "ledge_tiles": ledge_tiles,
        }

    def read_state(self) -> PearlGameState:
        """Read current Pokémon Pearl state from DS RAM. Never raises on uninitialized RAM."""
        p = self.profile
        try:
            base = self._read_u32(p.base_ptr_addr)
        except Exception:
            return PearlGameState(game_loaded=False, ui_state="emulator_unavailable")

        if not _is_valid_ds_ram_ptr(base):
            return PearlGameState(game_loaded=False, ui_state="title_or_intro")

        try:
            badge_len = 2 if len(p.badge_names) > 8 else 1
            batch_specs: list[tuple[int, int, str]] = [
                (base + p.map_id_offset, 2, "arm9"),
                (base + p.x_offset, 2, "arm9"),
                (base + p.y_offset, 2, "arm9"),
                (base + p.z_offset, 2, "arm9"),
                (base + p.facing_offset, 1, "arm9"),
                (base + p.money_offset, 4, "arm9"),
                (base + p.badges_offset, badge_len, "arm9"),
                (base + p.event_flags_offset, p.event_flags_len, "arm9"),
                (base + p.party_count_offset, 1, "arm9"),
                (base + p.in_battle_offset, 1, "arm9"),
                (base + p.dialogue_ptr_offset, 4, "arm9"),
                (base + p.task_lock_offset, 4, "arm9"),
                (base + p.enemy_pkm_ptr_offset, 4, "arm9"),
                (base + p.map_events_offset, 32, "arm9"),
            ]
            if p.dialogue_active_offset is not None:
                batch_specs.append((base + p.dialogue_active_offset, 1, "arm9"))
            if p.menu_active_offset is not None:
                batch_specs.append((base + p.menu_active_offset, 1, "arm9"))
            bms_offset = getattr(p, "battle_menu_state_offset", None)
            if bms_offset is not None:
                batch_specs.append((base + bms_offset, 1, "arm9"))
            ov_addr = getattr(p, "overworld_overlay_addr", None)
            ov_sig = getattr(p, "overworld_overlay_sig", None)
            if ov_addr is not None and ov_sig is not None:
                batch_specs.append((ov_addr, 4, "arm9"))

            chunks = self._read_bytes_batch(batch_specs)
            map_id = struct.unpack("<H", chunks[0])[0]
            if map_id == 0 or map_id > 600:
                return PearlGameState(game_loaded=False, ui_state="title_or_intro")
            x = struct.unpack("<h", chunks[1])[0]
            y = struct.unpack("<h", chunks[2])[0]
            z = struct.unpack("<h", chunks[3])[0]
            facing_raw = chunks[4][0]
            facing = FACING_DIRECTIONS.get(facing_raw, f"Unknown({facing_raw})")

            money = struct.unpack("<I", chunks[5])[0]
            if money > 999999:
                money = 0
            badges_mask = struct.unpack("<H", chunks[6])[0] if badge_len == 2 else chunks[6][0]
            badges = decode_badges(badges_mask, p.badge_names)

            flags_raw = chunks[7]
            story_flags_count = sum(b.bit_count() for b in flags_raw)

            pkm_decoder = decrypt_gen5_pkm if p.generation == 5 else decrypt_gen4_pkm
            pkm_size = p.party_struct_size
            party_count = chunks[8][0]
            party: list[dict[str, Any]] = []
            if 1 <= party_count <= 6:
                raw_party = self._read_bytes(base + p.party_data_offset, party_count * pkm_size)
                for idx in range(party_count):
                    chunk = raw_party[idx * pkm_size : (idx + 1) * pkm_size]
                    mon = pkm_decoder(
                        chunk,
                        resolve_species=self._resolve_species,
                        resolve_move=self._resolve_move,
                    )
                    if mon is not None:
                        mon["slot"] = idx + 1
                        if self.library is not None:
                            sp_info = self.library.get_pokemon(mon["species_id"])
                            if sp_info:
                                mon["types"] = list(sp_info.get("types", []))
                        party.append(mon)

            in_battle_raw = chunks[9][0]
            in_battle_candidate = in_battle_raw in (1, 2, 3, 4)
            str_ptr = struct.unpack("<I", chunks[10])[0]
            dialogue_text = ""
            if _is_valid_ds_ram_ptr(str_ptr):
                try:
                    hdr = self._read_bytes(str_ptr, 8)
                    cap, length = struct.unpack_from("<HH", hdr, 0)
                    if 0 < cap <= 2048 and 0 < length <= cap:
                        raw = self._read_bytes(str_ptr + 8, min(length * 2, 1024))
                        dialogue_text = decode_gen4_text(raw)
                except Exception:
                    dialogue_text = ""

            extra_idx = 14
            dlg_flag = False
            if p.dialogue_active_offset is not None:
                dlg_flag = chunks[extra_idx][0] == 1
                extra_idx += 1
            dialogue_active = bool(dialogue_text) or dlg_flag
            menu_active = False
            if p.menu_active_offset is not None:
                menu_active = chunks[extra_idx][0] == 1
                extra_idx += 1
            battle_menu_state_raw: int | None = None
            if getattr(p, "battle_menu_state_offset", None) is not None:
                battle_menu_state_raw = chunks[extra_idx][0]
                extra_idx += 1
            overworld_overlay_active = False
            if ov_addr is not None and ov_sig is not None:
                overworld_overlay_active = struct.unpack("<I", chunks[extra_idx])[0] == ov_sig
            if overworld_overlay_active:
                in_battle_candidate = False

            task_lock_val = struct.unpack("<I", chunks[11])[0]
            opp_party_ptr = struct.unpack("<I", chunks[12])[0]
            map_events_hdr = chunks[13]

            opp = None
            if in_battle_candidate and _is_valid_ds_ram_ptr(opp_party_ptr):
                try:
                    opp_raw = self._read_bytes(opp_party_ptr + p.enemy_pkm_struct_offset, pkm_size)
                    opp = pkm_decoder(
                        opp_raw,
                        resolve_species=self._resolve_species,
                        resolve_move=self._resolve_move,
                    )
                    if opp is not None and self.library is not None:
                        opp_info = self.library.get_pokemon(opp["species_id"])
                        if opp_info:
                            opp["types"] = list(opp_info.get("types", []))
                except Exception:
                    pass

            # Note: value 4 has been observed in Twinleaf Town overworld (map 411) when no battle is active,
            # and in_battle_raw can remain non-zero with opp.hp == 0 after a battle ends.
            if opp is not None and int(opp.get("hp", 0)) > 0:
                self._stale_battle_override = False
            elif in_battle_raw == 0:
                self._stale_battle_override = False

            in_battle = (
                not overworld_overlay_active
                and not self._stale_battle_override
                and (
                    in_battle_raw in (1, 2, 3)
                    or (in_battle_raw == 4 and opp is not None and int(opp.get("max_hp", 0)) > 0)
                )
            )
            battle_info: dict[str, Any] = {"active": in_battle}
            if in_battle:
                battle_info["options"] = p.battle_menu_coords
                if battle_menu_state_raw is not None:
                    battle_info["menu_state_raw"] = battle_menu_state_raw
                    battle_info["menu_state"] = {
                        0: "main",
                        1: "fight",
                        2: "bag",
                        3: "party",
                        4: "dialogue",
                    }.get(battle_menu_state_raw, f"unknown_{battle_menu_state_raw}")
                if in_battle_raw == 1:
                    battle_info["is_wild"] = True
                    battle_info["battle_type"] = "wild"
                elif in_battle_raw == 2:
                    battle_info["is_wild"] = False
                    battle_info["battle_type"] = "trainer"
                else:
                    battle_info["is_wild"] = None
                    battle_info["battle_type"] = "unknown"
                if opp is not None:
                    battle_info["opponent"] = opp

                if party:
                    active_idx = next((i for i, mon in enumerate(party) if int(mon.get("hp", 0)) > 0), 0)
                    active_mon = party[active_idx]
                    battle_info["active_party_slot"] = int(active_mon.get("slot", active_idx + 1))
                    lead_moves: list[dict[str, Any]] = []
                    opp_mon = self.library.get_pokemon(opp["species_id"]) if (opp and self.library) else None
                    for idx, mv in enumerate(active_mon.get("moves", [])[:4]):
                        tx, ty = p.move_slot_coords[idx]
                        eff_label = "1x"
                        mult = 1.0
                        m_info = self.library.get_move(mv["id"]) if self.library else None
                        power = int(m_info.get("power", 0)) if m_info else 0
                        category = str(m_info.get("category", "Unknown")) if m_info else "Unknown"
                        if opp_mon and self.library and self.library.canonical_type(mv.get("type", "")):
                            eff = self.library.type_effectiveness(mv["type"], opp_mon["types"])
                            mult = eff["multiplier"]
                            eff_label = f"{mult}x"
                        lead_moves.append({
                            "slot": idx + 1,
                            "id": mv["id"],
                            "name": mv["name"],
                            "type": mv["type"],
                            "category": category,
                            "power": power,
                            "pp": mv["pp"],
                            "multiplier": mult,
                            "effectiveness": eff_label,
                            "touch_x": tx,
                            "touch_y": ty,
                        })
                    battle_info["moves"] = lead_moves

            if in_battle:
                ui_state = "battle"
                can_move = False
            elif dialogue_active:
                ui_state = "dialogue"
                can_move = False
            elif menu_active:
                ui_state = "menu"
                can_move = False
            elif task_lock_val != 0:
                ui_state = "cutscene_or_locked"
                can_move = False
            else:
                ui_state = "overworld"
                can_move = True

            active_npcs = self._read_active_map_objects(base)
            flags_full: bytes | None = None
            if active_npcs is None:
                raw_flags_off = getattr(p, "event_flags_raw_offset", None)
                if raw_flags_off is not None:
                    try:
                        flags_full = self._read_bytes(base + raw_flags_off, 364)
                    except Exception:
                        flags_full = None
            map_events = self._read_map_events(
                base + p.map_events_offset,
                hdr=map_events_hdr,
                active_npcs=active_npcs,
                flags_full=flags_full,
            )
            bag = self._read_bag(base)
            pokedex = self._read_pokedex(base)
            terrain = self._read_terrain_grid(x, y, base=base) if ui_state == "overworld" else {}

            flag_ids = getattr(p, "story_flag_ids", None) or {}
            raw_off = getattr(p, "event_flags_raw_offset", None)
            raw_delta = max(0, int(p.event_flags_offset) - int(raw_off if raw_off is not None else p.event_flags_offset))

            def _flag_bit(flag_id: int | None) -> bool:
                if flag_id is None:
                    return False
                bidx = (int(flag_id) // 8) - raw_delta
                if 0 <= bidx < len(flags_raw):
                    return bool(flags_raw[bidx] & (1 << (int(flag_id) % 8)))
                return False

            key_names = {
                str(e.get("name") or "").strip().lower()
                for e in (bag.get("key_items") or [])
                if int(e.get("qty", 0)) > 0
            }
            clown_flags = sum(
                1 for k in ("poketch_clown_1", "poketch_clown_2", "poketch_clown_3") if _flag_bit(flag_ids.get(k))
            )
            coupon_items = sum(1 for c in ("coupon 1", "coupon 2", "coupon 3") if c in key_names)
            poketch_clowns_found = min(3, max(clown_flags, coupon_items))
            parcel_delivered = _flag_bit(flag_ids.get("parcel_delivered")) or ("town map" in key_names)
            poketch_obtained = _flag_bit(flag_ids.get("poketch_obtained")) or any(
                "pok" in k and "tch" in k for k in key_names
            )
            coal_cleared = len(badges) >= 1 or any(str(b).lower() == "coal" for b in badges)
            roark_left_mine = _flag_bit(flag_ids.get("roark_left_mine")) or coal_cleared
            story_milestones = {
                "parcel_delivered": parcel_delivered,
                "poketch_clowns_found": poketch_clowns_found,
                "poketch_obtained": poketch_obtained,
                "roark_left_mine": roark_left_mine,
                "roark_in_mine": not roark_left_mine,
            }

            return PearlGameState(
                game_loaded=True,
                ui_state=ui_state,
                profile_id=p.profile_id,
                generation=p.generation,
                overworld={
                    "map_id": map_id,
                    "map_name": self._resolve_map_name(map_id),
                    "x": x,
                    "y": y,
                    "z": z,
                    "facing": facing,
                    "money": money,
                    "badges_mask": badges_mask,
                    "badges": badges,
                },
                party=party,
                battle=battle_info,
                map_events=map_events,
                dialogue_text=dialogue_text,
                can_move=can_move,
                story_flags_count=story_flags_count,
                story_milestones=story_milestones,
                bag=bag,
                pokedex=pokedex,
                terrain=terrain,
            )
        except Exception:
            return PearlGameState(game_loaded=False, ui_state="title_or_intro")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect live Pokémon Pearl RAM state via melonDS MCP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7878)
    parser.add_argument("--json", action="store_true", help="Print compact JSON instead of summary.")
    parser.add_argument("--profile", help="Optional JSON file overriding PearlMemoryProfile offsets.")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from library import GameLibrary
    from llm_client import MCPStdioClient

    mcp = MCPStdioClient(args.host, args.port)
    try:
        mcp.start()
        lib = GameLibrary()
        profile = get_profile(args.profile) if args.profile else PearlMemoryProfile()
        reader = PokemonPearlRAMReader(mcp, library=lib, profile=profile)
        state = reader.read_state()
        print(state.to_json() if args.json else state.to_summary())
        return 0
    finally:
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
