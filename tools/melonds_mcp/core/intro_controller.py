#!/usr/bin/env python3
"""
Fresh-Boot Intro, Naming Keyboard & Starter Selection Controllers for Gen 4 DS Pokémon games.

Provides:
- `type_name`: Deterministic DS bottom-screen virtual keyboard typing + OK confirmation
- `choose_starter`: Select Turtwig, Chimchar, or Piplup from Prof. Rowan's briefcase
- `tap_rowan_pokeball`: Tap the Pokéball on Prof. Rowan's intro screen
"""

from __future__ import annotations

import re
from typing import Any

# Gen 4 DS Naming Screen bottom touchscreen keyboard layout (256x192)
_KEYBOARD_ROWS: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("row0", 60, ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")),
    ("row1", 84, ("K", "L", "M", "N", "O", "P", "Q", "R", "S", "T")),
    ("row2", 108, ("U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3")),
    ("row3", 132, ("4", "5", "6", "7", "8", "9")),
)


def _build_keyboard_coords() -> dict[str, tuple[int, int]]:
    coords: dict[str, tuple[int, int]] = {}
    for _, y, chars in _KEYBOARD_ROWS:
        for col, ch in enumerate(chars):
            x = 24 + col * 22
            coords[ch] = (x, y)
    return coords


GEN4_KEYBOARD_COORDS: dict[str, tuple[int, int]] = _build_keyboard_coords()
NAMING_OK_XY: tuple[int, int] = (216, 168)
NAMING_BACK_XY: tuple[int, int] = (184, 168)

STARTER_BRIEFCASE_COORDS: dict[str, tuple[int, int]] = {
    "turtwig": (64, 104),
    "chimchar": (128, 96),
    "piplup": (192, 104),
}


def type_name(macros: Any, name: str) -> dict[str, Any]:
    """Type a 1..7 character name on the Gen 4 DS naming screen and tap OK."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(name or "")).upper()[:7]
    if not cleaned:
        cleaned = "DAWN"

    tapped: list[str] = []
    for ch in cleaned:
        if ch in GEN4_KEYBOARD_COORDS:
            kx, ky = GEN4_KEYBOARD_COORDS[ch]
            macros.tap_screen(kx, ky, hold_frames=6)
            macros._sleep_frames(6)
            tapped.append(ch)

    macros.tap_screen(NAMING_OK_XY[0], NAMING_OK_XY[1], hold_frames=6)
    macros._sleep_frames(12)
    macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=8)
    return {"typed_name": "".join(tapped), "ok_tapped": NAMING_OK_XY}


def choose_starter(macros: Any, starter: str) -> dict[str, Any]:
    """Select a starter ('Turtwig', 'Chimchar', or 'Piplup') from Prof. Rowan's briefcase."""
    key = str(starter or "").strip().lower()
    if key not in STARTER_BRIEFCASE_COORDS:
        return {
            "chosen": False,
            "reason": f"invalid_starter:{starter} (expected Turtwig, Chimchar, or Piplup)",
        }
    sx, sy = STARTER_BRIEFCASE_COORDS[key]
    macros.tap_screen(sx, sy, hold_frames=6)
    macros._sleep_frames(15)
    macros.press_sequence(["A", "A", "A"], hold_frames=4, delay_frames=10)
    return {"chosen": True, "starter": key.capitalize(), "tapped": {"x": sx, "y": sy}}


def tap_rowan_pokeball(macros: Any) -> dict[str, Any]:
    """Tap the Pokéball on Prof. Rowan's New Game intro screen."""
    macros.tap_screen(128, 96, hold_frames=8)
    macros._sleep_frames(15)
    return {"tapped_pokeball": True, "x": 128, "y": 96}
