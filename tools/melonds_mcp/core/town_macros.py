#!/usr/bin/env python3
"""
Town Logistics & Field HM Macros for Gen 4 / Gen 5 DS Pokémon games.

Provides:
- `heal_at_pokemon_center`: Enter Pokémon Center if needed, talk to Nurse Joy, heal to full HP
- `buy_items_at_mart`: Navigate to Mart clerk, open Buy menu, purchase `quantity` of `item_index`
- `use_field_hm`: Face an HM obstacle (Cut/Rock Smash/Surf/Strength) and trigger it
"""

from __future__ import annotations

from typing import Any


def _party_hp_totals(state: Any) -> tuple[int, int]:
    party = getattr(state, "party", None) or []
    cur_hp = sum(int(m.get("hp", 0)) for m in party)
    max_hp = sum(int(m.get("max_hp", 0)) for m in party)
    return cur_hp, max_hp


def heal_at_pokemon_center(
    macros: Any,
    ram: Any,
    memory: Any | None = None,
    turn_num: int = 0,
) -> dict[str, Any]:
    """Heal the party at a Pokémon Center (entering the Center warp first if outside)."""
    state = ram.read_state()
    if not state.game_loaded:
        return {"healed": False, "reason": f"game_not_loaded:{state.ui_state}"}

    hp_before, max_hp_before = _party_hp_totals(state)
    map_name = str(state.overworld.get("map_name") or "").lower()
    warps = state.map_events.get("warps") or []

    # If outside and a Pokémon Center warp is visible on the current map, enter it first.
    if "pokémon center" not in map_name and "pokemon center" not in map_name:
        center_warp = next(
            (
                w for w in warps
                if "pokémon center" in str(w.get("dest_map_name") or "").lower()
                or "pokemon center" in str(w.get("dest_map_name") or "").lower()
            ),
            None,
        )
        if center_warp is None:
            return {"healed": False, "reason": "no_pokemon_center_warp_visible", "map_name": state.overworld.get("map_name")}
        wres = macros.enter_warp(int(center_warp["x"]), int(center_warp["y"]), max_steps=30, turn_num=turn_num)
        if not wres.get("warped"):
            return {"healed": False, "reason": f"enter_center_failed:{wres.get('reason')}"}
        state = ram.read_state()

    # Walk below Nurse Joy (first NPC or standard Sinnoh Center counter at (7, 5))
    npcs = state.map_events.get("npcs") or []
    if npcs:
        nurse = min(npcs, key=lambda n: int(n.get("y", 99)))
        target_x, target_y = int(nurse["x"]), int(nurse["y"]) + 1
    else:
        target_x, target_y = 7, 5

    px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
    if (px, py) != (target_x, target_y):
        nav = macros.navigate_to(target_x, target_y, max_steps=20, run=False, turn_num=turn_num)
        if not nav.get("arrived"):
            # Fallback: try direct counter (7, 5)
            if (target_x, target_y) != (7, 5):
                nav = macros.navigate_to(7, 5, max_steps=20, run=False, turn_num=turn_num)
            if not nav.get("arrived"):
                return {"healed": False, "reason": f"nav_to_nurse_failed:{nav.get('reason')}"}

    # Face Up toward Nurse Joy and advance healing dialogue
    macros.press_sequence(["Up", "A", "A", "A"], hold_frames=4, delay_frames=8)
    for _ in range(10):
        macros._sleep_frames(20)
        cur = ram.read_state()
        cur_hp, cur_max = _party_hp_totals(cur)
        if cur.game_loaded and cur_max > 0 and cur_hp == cur_max and cur.ui_state == "overworld":
            return {
                "healed": True,
                "party_hp_before": hp_before,
                "party_hp_after": cur_hp,
                "party_max_hp": cur_max,
            }
        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=8)

    final_state = ram.read_state()
    hp_after, max_hp_after = _party_hp_totals(final_state)
    return {
        "healed": max_hp_after > 0 and hp_after == max_hp_after,
        "party_hp_before": hp_before,
        "party_hp_after": hp_after,
        "party_max_hp": max_hp_after,
        "ui_state": final_state.ui_state,
    }


def buy_items_at_mart(
    macros: Any,
    ram: Any,
    item_index: int = 0,
    quantity: int = 1,
    turn_num: int = 0,
) -> dict[str, Any]:
    """Buy `quantity` of item at `item_index` from the Poké Mart clerk."""
    idx = max(0, int(item_index))
    qty = max(1, min(99, int(quantity)))
    state = ram.read_state()
    if not state.game_loaded:
        return {"bought": False, "reason": f"game_not_loaded:{state.ui_state}"}

    money_before = int(state.overworld.get("money", 0))
    npcs = state.map_events.get("npcs") or []
    face_dir = "Left"
    if npcs:
        px, py = int(state.overworld.get("x", 0)), int(state.overworld.get("y", 0))
        clerk = min(npcs, key=lambda n: abs(int(n["x"]) - px) + abs(int(n["y"]) - py))
        cx, cy = int(clerk["x"]), int(clerk["y"])
        # Stand to the right of the counter clerk (standard Sinnoh Poké Mart layout)
        tx, ty = cx + 1, cy
        if (px, py) != (tx, ty):
            macros.navigate_to(tx, ty, max_steps=15, run=False, turn_num=turn_num)
        face_dir = "Left"

    # Talk to clerk -> Buy menu -> scroll down `item_index` -> select -> increment quantity -> confirm -> exit
    macros.press_sequence([face_dir, "A", "A", "A"], hold_frames=4, delay_frames=10)
    macros._sleep_frames(15)
    if idx > 0:
        macros.press_sequence(["Down"] * min(idx, 15), hold_frames=4, delay_frames=6)
    macros.press_sequence(["A"], hold_frames=4, delay_frames=8)
    if qty > 1:
        macros.press_sequence(["Up"] * min(qty - 1, 20), hold_frames=4, delay_frames=5)
    macros.press_sequence(["A", "A", "A", "B", "B", "B"], hold_frames=4, delay_frames=8)

    after = ram.read_state()
    money_after = int(after.overworld.get("money", money_before)) if after.game_loaded else money_before
    return {
        "bought": money_after < money_before,
        "item_index": idx,
        "quantity": qty,
        "money_before": money_before,
        "money_after": money_after,
        "ui_state": after.ui_state,
    }


def use_field_hm(
    macros: Any,
    ram: Any,
    direction: str,
) -> dict[str, Any]:
    """Face an overworld HM obstacle (Cut tree, Rock Smash rock, Surf water, Strength boulder) and activate it."""
    dname = direction.strip().capitalize()
    if dname not in ("Up", "Down", "Left", "Right"):
        return {"activated": False, "reason": f"invalid_direction:{direction}"}
    macros.press_sequence([dname, "A", "A", "A", "A"], hold_frames=4, delay_frames=10)
    after = ram.read_state()
    return {
        "activated": True,
        "direction": dname,
        "ui_state": after.ui_state,
        "can_move": after.can_move,
    }
