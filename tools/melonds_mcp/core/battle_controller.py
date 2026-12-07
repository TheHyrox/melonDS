#!/usr/bin/env python3
"""
Deterministic Battle Sub-Menu Controller for Gen 4 / Gen 5 DS Pokémon games.

Handles:
- `battle_use_item`: Navigate Battle Bag pockets, pages, item slots, and party target
- `throw_pokeball`: Guard trainer battles, pick optimal ball, throw & verify capture
- `battle_switch`: Voluntary (`POKEMON` menu) and forced-faint party switches
- `decide_move_learn`: Accept/replace a move slot or decline learning a new move
"""

from __future__ import annotations

from typing import Any

from team_architect import TeamArchitect

# Gen 4 Battle Bag bottom-screen pocket coordinates
_POCKET_COORDS: dict[str, tuple[int, int]] = {
    "medicine": (64, 56),
    "status": (192, 56),
    "battle_items": (64, 128),
    "pokeballs": (192, 128),
    "items": (64, 128),
}

# 6 item slots per Bag page (2 columns x 3 rows)
_ITEM_SLOT_COORDS: tuple[tuple[int, int], ...] = (
    (64, 48),
    (192, 48),
    (64, 96),
    (192, 96),
    (64, 144),
    (192, 144),
)

_BAG_NEXT_PAGE_XY = (168, 168)
_BAG_USE_BUTTON_XY = (128, 168)
_DEFAULT_PARTY_COORDS: tuple[tuple[int, int], ...] = (
    (64, 48),
    (192, 48),
    (64, 96),
    (192, 96),
    (64, 144),
    (192, 144),
)
_DEFAULT_MOVE_COORDS: tuple[tuple[int, int], ...] = (
    (68, 66),
    (188, 66),
    (68, 128),
    (188, 128),
)


def _find_bag_item(
    bag: dict[str, list[dict[str, Any]]],
    item_name: str,
    preferred_pocket: str | None = None,
) -> tuple[str, int, dict[str, Any]] | None:
    query = item_name.strip().lower()
    pockets = [preferred_pocket] if preferred_pocket else ["medicine", "pokeballs", "battle_items", "items"]
    for pname in pockets:
        if not pname:
            continue
        entries = bag.get(pname) or []
        for idx, entry in enumerate(entries):
            if int(entry.get("qty", 0)) <= 0:
                continue
            ename = str(entry.get("name") or "").strip().lower()
            if ename == query:
                return pname, idx, entry
    for pname in pockets:
        if not pname:
            continue
        entries = bag.get(pname) or []
        for idx, entry in enumerate(entries):
            if int(entry.get("qty", 0)) <= 0:
                continue
            ename = str(entry.get("name") or "").strip().lower()
            if query in ename:
                return pname, idx, entry
    return None


def battle_use_item(
    macros: Any,
    ram: Any,
    item_name: str,
    target_slot: int | None = None,
    *,
    preferred_pocket: str | None = None,
) -> dict[str, Any]:
    """Use an item from the Battle Bag (medicine, pokéball, or battle item) deterministically."""
    state = ram.read_state()
    if not state.game_loaded or not (state.battle or {}).get("active"):
        return {"used": False, "reason": f"not_in_battle:{state.ui_state}"}

    found = _find_bag_item(state.bag or {}, item_name, preferred_pocket=preferred_pocket)
    if found is None:
        return {"used": False, "reason": f"item_not_in_bag:{item_name}"}

    pocket, item_idx, entry = found
    qty_before = int(entry.get("qty", 0))
    resolved_name = str(entry.get("name") or item_name)

    profile = getattr(ram, "profile", None)
    menu_coords = getattr(profile, "battle_menu_coords", None) or {}
    bag_xy = menu_coords.get("BAG", {"x": 45, "y": 160})
    pocket_xy = _POCKET_COORDS.get(pocket, (64, 56))
    page = item_idx // 6
    slot_in_page = item_idx % 6
    slot_xy = _ITEM_SLOT_COORDS[slot_in_page]

    # Back out to battle main menu, open BAG, select pocket, paginate, tap item, tap USE
    macros.press_sequence(["B", "B"], hold_frames=4, delay_frames=6)
    macros._sleep_frames(10)
    macros.tap_screen(int(bag_xy["x"]), int(bag_xy["y"]), hold_frames=6)
    macros._sleep_frames(22)
    macros.tap_screen(pocket_xy[0], pocket_xy[1], hold_frames=6)
    macros._sleep_frames(18)
    for _ in range(page):
        macros.tap_screen(_BAG_NEXT_PAGE_XY[0], _BAG_NEXT_PAGE_XY[1], hold_frames=6)
        macros._sleep_frames(12)
    macros.tap_screen(slot_xy[0], slot_xy[1], hold_frames=6)
    macros._sleep_frames(12)
    macros.tap_screen(_BAG_USE_BUTTON_XY[0], _BAG_USE_BUTTON_XY[1], hold_frames=6)
    macros._sleep_frames(18)

    if pocket == "medicine" or target_slot is not None:
        party = getattr(state, "party", None) or []
        tslot = int(target_slot) if target_slot is not None else int((state.battle or {}).get("active_party_slot", 1))
        tslot = max(1, min(max(1, len(party)), tslot))
        party_coords = getattr(profile, "party_switch_coords", None) or _DEFAULT_PARTY_COORDS
        px, py = party_coords[tslot - 1]
        macros.tap_screen(int(px), int(py), hold_frames=6)
        macros._sleep_frames(16)

    macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=10)
    after = ram.read_state()
    after_found = _find_bag_item(after.bag or {}, resolved_name, preferred_pocket=pocket)
    qty_after = int(after_found[2].get("qty", 0)) if after_found else 0

    return {
        "used": True,
        "item_name": resolved_name,
        "pocket": pocket,
        "target_slot": target_slot,
        "qty_before": qty_before,
        "qty_after": qty_after,
        "ui_state": after.ui_state,
    }


def throw_pokeball(
    macros: Any,
    ram: Any,
    ball_name: str | None = None,
    *,
    library: Any | None = None,
    turn_num: int = 1,
) -> dict[str, Any]:
    """Throw a Poké Ball in a wild battle, choosing the best ball automatically if omitted."""
    state = ram.read_state()
    battle = state.battle or {}
    if not state.game_loaded or not battle.get("active"):
        return {"threw": False, "caught": False, "reason": f"not_in_battle:{state.ui_state}"}
    if battle.get("is_wild") is False:
        return {"threw": False, "caught": False, "reason": "cannot_catch_trainer_pokemon"}

    opp = battle.get("opponent")
    if opp is None or int(opp.get("hp", 0)) <= 0:
        return {"threw": False, "caught": False, "reason": "no_active_wild_target"}

    chosen_ball = ball_name.strip() if ball_name else None
    if not chosen_ball:
        ev = TeamArchitect(library).evaluate_wild_catch_value(state, turn_num=turn_num)
        chosen_ball = ev.get("recommended_ball")
    if not chosen_ball:
        return {"threw": False, "caught": False, "reason": "no_pokeballs_in_bag"}

    caught_before = int((state.pokedex or {}).get("caught_count", 0))
    party_before = len(state.party or [])

    use_res = battle_use_item(macros, ram, chosen_ball, preferred_pocket="pokeballs")
    if not use_res.get("used"):
        return {"threw": False, "caught": False, "ball_name": chosen_ball, "reason": use_res.get("reason", "use_failed")}

    macros._sleep_frames(45)
    macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=10)
    after = ram.read_state()
    caught_after = int((after.pokedex or {}).get("caught_count", 0))
    party_after = len(after.party or [])
    caught = (
        after.ui_state != "battle"
        or caught_after > caught_before
        or party_after > party_before
    )
    return {
        "threw": True,
        "ball_name": use_res["item_name"],
        "caught": caught,
        "ui_state": after.ui_state,
        "party_count": party_after,
    }


def battle_switch(
    macros: Any,
    ram: Any,
    slot: int,
    forced_faint: bool | None = None,
) -> dict[str, Any]:
    """Switch to party slot (1..6), handling both voluntary and forced-faint switches."""
    s = int(slot)
    if not (1 <= s <= 6):
        return {"switched": False, "reason": f"invalid_slot:{slot}"}

    state = ram.read_state()
    party = getattr(state, "party", None) or []
    if state.game_loaded and s > len(party):
        return {"switched": False, "reason": f"slot_empty:{s}"}
    if state.game_loaded and party and int(party[s - 1].get("hp", 0)) <= 0:
        return {"switched": False, "reason": f"target_fainted:{s}"}

    if forced_faint is None and state.game_loaded and party:
        active_slot = int((state.battle or {}).get("active_party_slot", 1))
        active_mon = next((m for m in party if int(m.get("slot", 0)) == active_slot), party[0])
        forced_faint = int(active_mon.get("hp", 1)) <= 0

    if not forced_faint and s >= 2:
        return macros.switch_pokemon(s)

    profile = getattr(ram, "profile", None)
    party_coords = getattr(profile, "party_switch_coords", None) or _DEFAULT_PARTY_COORDS
    sx, sy = party_coords[s - 1]
    macros.tap_screen(int(sx), int(sy), hold_frames=6)
    macros._sleep_frames(15)
    macros.press_sequence(["A", "A"], hold_frames=6, delay_frames=10)
    return {
        "switched": True,
        "slot": s,
        "forced_faint": bool(forced_faint),
        "tapped_slot": {"x": int(sx), "y": int(sy)},
    }


def decide_move_learn(
    macros: Any,
    ram: Any,
    replace_slot: int | None = None,
) -> dict[str, Any]:
    """Accept replacing a move slot (1..4) or decline learning the new move (replace_slot=None)."""
    if replace_slot is None:
        macros.press_sequence(["B", "B", "A", "A"], hold_frames=4, delay_frames=8)
        return {"learned": False, "action": "declined"}

    slot = int(replace_slot)
    if not (1 <= slot <= 4):
        return {"learned": False, "reason": f"invalid_move_slot:{replace_slot}"}

    profile = getattr(ram, "profile", None)
    move_coords = getattr(profile, "move_slot_coords", None) or _DEFAULT_MOVE_COORDS
    mx, my = move_coords[slot - 1]

    macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=8)
    macros._sleep_frames(18)
    macros.tap_screen(int(mx), int(my), hold_frames=6)
    macros._sleep_frames(14)
    macros.press_sequence(["A", "A", "A"], hold_frames=4, delay_frames=8)
    return {"learned": True, "replaced_slot": slot, "tapped": {"x": int(mx), "y": int(my)}}
