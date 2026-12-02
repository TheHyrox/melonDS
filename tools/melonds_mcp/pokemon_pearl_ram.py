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

# Gen 4 block permutation table indexed by ((pid >> 13) & 0x1F) % 24.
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


def decrypt_gen4_pkm(
    raw: bytes,
    resolve_species: Callable[[int], str] | None = None,
    resolve_move: Callable[[int], dict[str, Any] | None] | None = None,
) -> dict[str, Any] | None:
    """Decrypt and parse a 236-byte Gen 4 party Pokémon structure.

    Returns None if the slot is empty, uninitialized, or fails checksum/sanity validation.
    """
    if len(raw) != 236:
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
    if not (1 <= species_id <= 493):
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

    dec_battle = _xor_crypt_words(raw[0x88:0xEC], pid)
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


def decode_badges(bitmask: int) -> list[str]:
    """Convert an 8-bit Sinnoh badge bitmask into badge names."""
    return [name for idx, name in enumerate(SINNOH_BADGES) if bitmask & (1 << idx)]


@dataclass
class PearlMemoryProfile:
    """RAM addresses and relative offsets for Pokémon Pearl (USA, APAE Rev 5)."""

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
    event_flags_offset: int = 0x0FB0
    event_flags_len: int = 64
    map_events_offset: int = 0x23CA0
    dialogue_active_offset: int | None = None
    menu_active_offset: int | None = None
    in_battle_offset: int = 0x28588
    enemy_pkm_offset: int = 0x285B0

    @classmethod
    def from_json(cls, path: str | Path) -> PearlMemoryProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        kwargs = {}
        for k, v in data.items():
            if hasattr(cls, k):
                kwargs[k] = int(v, 0) if isinstance(v, str) else int(v)
        return cls(**kwargs)


@dataclass
class PearlGameState:
    """Structured snapshot of Pokémon Pearl RAM state."""

    game_loaded: bool = False
    ui_state: str = "title_or_intro"
    overworld: dict[str, Any] = field(default_factory=dict)
    party: list[dict[str, Any]] = field(default_factory=list)
    battle: dict[str, Any] = field(default_factory=lambda: {"active": False})
    map_events: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"warps": [], "npcs": [], "interactables": []}
    )
    story_flags_count: int = 0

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
        return "\n".join(lines)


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
    blocked = blocked_tiles or set()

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
            elif pos in visited:
                ch = "."
            else:
                ch = "?"
            cells.append(ch)
        rows.append(f"y={y:>3}: " + " ".join(cells))
    legend = "Legend: @=You W=Warp/Stairs/Door N=NPC I=Interactable #=Blocked .=Visited ?=Unexplored"
    return "\n".join(rows + [legend])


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

    def _read_map_events(self, header_addr: int) -> dict[str, list[dict[str, Any]]]:
        events: dict[str, list[dict[str, Any]]] = {"warps": [], "npcs": [], "interactables": []}
        try:
            hdr = self._read_bytes(header_addr, 32)
            bg_n, obj_n, warp_n, _coord_n, bg_p, obj_p, warp_p, _coord_p = struct.unpack("<8I", hdr)
        except Exception:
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

        if 1 <= obj_n <= 64 and _is_valid_ds_ram_ptr(obj_p):
            try:
                raw = self._read_bytes(obj_p, obj_n * 32)
                for i in range(obj_n):
                    off = i * 32
                    local_id = struct.unpack_from("<H", raw, off)[0]
                    script = struct.unpack_from("<H", raw, off + 0x0A)[0]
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
            map_id = self._read_u16(base + p.map_id_offset)
            if map_id == 0 or map_id > 600:
                return PearlGameState(game_loaded=False, ui_state="title_or_intro")
            x = self._read_s16(base + p.x_offset)
            y = self._read_s16(base + p.y_offset)
            z = self._read_s16(base + p.z_offset)
            facing_raw = self._read_u8(base + p.facing_offset)
            facing = FACING_DIRECTIONS.get(facing_raw, f"Unknown({facing_raw})")

            money = self._read_u32(base + p.money_offset)
            if money > 999999:
                money = 0
            badges_mask = self._read_u8(base + p.badges_offset)
            badges = decode_badges(badges_mask)

            flags_raw = self._read_bytes(base + p.event_flags_offset, p.event_flags_len)
            story_flags_count = sum(b.bit_count() for b in flags_raw)

            party_count = self._read_u8(base + p.party_count_offset)
            party: list[dict[str, Any]] = []
            if 1 <= party_count <= 6:
                raw_party = self._read_bytes(base + p.party_data_offset, party_count * 236)
                for idx in range(party_count):
                    chunk = raw_party[idx * 236 : (idx + 1) * 236]
                    mon = decrypt_gen4_pkm(
                        chunk,
                        resolve_species=self._resolve_species,
                        resolve_move=self._resolve_move,
                    )
                    if mon is not None:
                        mon["slot"] = idx + 1
                        party.append(mon)

            in_battle_raw = self._read_u8(base + p.in_battle_offset)
            in_battle = in_battle_raw in (1, 2, 3, 4)
            dialogue_active = (
                p.dialogue_active_offset is not None
                and self._read_u8(base + p.dialogue_active_offset) == 1
            )
            menu_active = (
                p.menu_active_offset is not None
                and self._read_u8(base + p.menu_active_offset) == 1
            )

            battle_info: dict[str, Any] = {"active": in_battle}
            if in_battle:
                try:
                    opp_raw = self._read_bytes(base + p.enemy_pkm_offset, 236)
                    opp = decrypt_gen4_pkm(
                        opp_raw,
                        resolve_species=self._resolve_species,
                        resolve_move=self._resolve_move,
                    )
                    if opp is not None:
                        battle_info["opponent"] = opp
                except Exception:
                    pass

            if in_battle:
                ui_state = "battle"
            elif dialogue_active:
                ui_state = "dialogue"
            elif menu_active:
                ui_state = "menu"
            else:
                ui_state = "overworld"

            map_events = self._read_map_events(base + p.map_events_offset)

            return PearlGameState(
                game_loaded=True,
                ui_state=ui_state,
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
                story_flags_count=story_flags_count,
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
    from ollama_agent import MCPStdioClient

    mcp = MCPStdioClient(args.host, args.port)
    try:
        mcp.start()
        lib = GameLibrary()
        profile = PearlMemoryProfile.from_json(args.profile) if args.profile else PearlMemoryProfile()
        reader = PokemonPearlRAMReader(mcp, library=lib, profile=profile)
        state = reader.read_state()
        print(state.to_json() if args.json else state.to_summary())
        return 0
    finally:
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
