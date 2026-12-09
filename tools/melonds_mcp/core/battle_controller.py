#!/usr/bin/env python3
"""
Deterministic, RAM-Verified Battle & Capture Controller for Gen 4 / Gen 5 DS Pokémon games.

Provides:
- Hard-filtering of illegal capture / run / blacklisted battle tools before prompting
- RAM-verified `battle_use_item`, `throw_pokeball`, `battle_move`, `battle_run`,
  `battle_switch`, and `decide_move_learn`
- Structured error codes (`NO_POKEBALLS`, `TRAINER_BATTLE`, `BOX_FULL`, `MENU_DESYNC`,
  `CANNOT_ESCAPE`, `NO_PP`, etc.) for watchdog loop-breaking
"""

from __future__ import annotations

from typing import Any

from battle_engine import BattleAnalyzer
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

_BATTLE_TOOL_NAMES: frozenset[str] = frozenset({
    "throw_pokeball",
    "capture",
    "battle_use_item",
    "battle_move",
    "battle_run",
    "switch_pokemon",
    "decide_move_learn",
})


def count_pokeballs(state: Any) -> int:
    """Return total number of Poké Balls in the player's Bag."""
    bag = getattr(state, "bag", None) or {}
    balls = bag.get("pokeballs") or []
    return sum(max(0, int(e.get("qty", 0))) for e in balls)


def has_capture_storage_space(state: Any) -> bool:
    """Return True if party has < 6 Pokémon or PC storage has space."""
    party = getattr(state, "party", None) or []
    if len(party) < 6:
        return True
    if not bool(getattr(state, "pc_box_has_space", True)):
        return False
    storage = getattr(state, "storage", None)
    if isinstance(storage, dict) and "has_space" in storage:
        return bool(storage["has_space"])
    return True


def can_capture_pokemon(state: Any) -> tuple[bool, str | None, str | None]:
    """Check all RAM preconditions required before allowing a Poké Ball throw.

    Returns `(allowed, error_code, reason)`.
    """
    if not getattr(state, "game_loaded", False):
        return False, "NOT_IN_BATTLE", f"not_in_battle:{getattr(state, 'ui_state', 'unknown')}"
    battle = getattr(state, "battle", None) or {}
    if not battle.get("active"):
        return False, "NOT_IN_BATTLE", f"not_in_battle:{getattr(state, 'ui_state', 'unknown')}"
    is_wild = battle.get("is_wild")
    if is_wild is False:
        return False, "TRAINER_BATTLE", "cannot_catch_trainer_pokemon"
    if is_wild is not True:
        return False, "UNKNOWN_BATTLE_TYPE", "battle_type_not_confirmed_wild"
    opp = battle.get("opponent")
    if opp is None or int(opp.get("hp", 0)) <= 0:
        return False, "NO_WILD_TARGET", "no_active_wild_target"
    if count_pokeballs(state) <= 0:
        return False, "NO_POKEBALLS", "no_pokeballs_in_bag"
    if not has_capture_storage_space(state):
        return False, "BOX_FULL", "party_and_pc_boxes_full"
    return True, None, None


_RAW_AND_OVERWORLD_IN_BATTLE: frozenset[str] = frozenset({
    "tap_screen",
    "press_sequence",
    "go_to_connected_map",
    "enter_building",
    "enter_warp",
    "navigate_to",
    "move_steps",
    "explore_direction",
    "talk_npc",
    "interact_target",
    "heal_at_pokecenter",
})


def filter_battle_tools(
    tools: list[dict[str, Any]],
    state: Any,
    watchdog: Any | None = None,
    turn: int = 0,
) -> list[dict[str, Any]]:
    """Hard-filter illegal or watchdog-blacklisted battle tools before prompting the LLM."""
    capture_ok, _, _ = can_capture_pokemon(state)
    battle = getattr(state, "battle", None) or {}
    in_battle = bool(getattr(state, "game_loaded", False)) and bool(battle.get("active"))
    in_trainer_battle = in_battle and battle.get("is_wild") is False

    filtered: list[dict[str, Any]] = []
    battle_move_tool: dict[str, Any] | None = None
    for tool in tools:
        name = str(tool.get("name", ""))
        if name == "battle_move":
            battle_move_tool = tool
        if in_battle and name in _RAW_AND_OVERWORLD_IN_BATTLE:
            continue
        if name in ("throw_pokeball", "capture") and not capture_ok:
            continue
        if name == "battle_run" and in_trainer_battle:
            continue
        if (
            watchdog is not None
            and name in _BATTLE_TOOL_NAMES
            and hasattr(watchdog, "is_battle_action_blacklisted")
            and watchdog.is_battle_action_blacklisted(name, turn)
        ):
            continue
        filtered.append(tool)

    if in_battle and battle_move_tool is not None and not any(t.get("name") in _BATTLE_TOOL_NAMES for t in filtered):
        filtered.append(battle_move_tool)
    return filtered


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


def _clear_battle_dialogue(
    macros: Any,
    ram: Any,
    *,
    max_presses: int = 8,
    step_frames: int = 6,
    cancel_prompts: bool = False,
) -> tuple[list[str], Any]:
    """Advance/clear active dialogue boxes cleanly, using ActionMacros helper if present."""
    if getattr(macros, "ram", None) is ram and hasattr(macros, "clear_dialogue_text"):
        return macros.clear_dialogue_text(
            max_presses=max_presses,
            step_frames=step_frames,
            cancel_prompts=cancel_prompts,
        )
    messages: list[str] = []
    state = ram.read_state()
    for _ in range(max(1, int(max_presses))):
        if not getattr(state, "game_loaded", False):
            break
        dlg = str(getattr(state, "dialogue_text", "") or "").strip()
        if not dlg and getattr(state, "ui_state", "") != "dialogue":
            break
        if dlg:
            snippet = dlg[:140]
            if not messages or messages[-1] != snippet:
                messages.append(snippet)
        dlg_lower = dlg.lower()
        btn = "A"
        if cancel_prompts and any(
            cue in dlg_lower for cue in ("nickname", "give a nickname", "yes", "no")
        ):
            btn = "B"
        macros.press_sequence([btn], hold_frames=4, delay_frames=step_frames)
        state = ram.read_state()
    return messages, state


def _classify_battle_dialogue(messages: list[str]) -> str | None:
    """Classify unexpected or outcome-determining battle dialogue into structured codes."""
    if not messages:
        return None
    joined = " | ".join(messages).lower()
    if any(
        cue in joined
        for cue in (
            "can't catch",
            "trainer's pok",
            "trainer blocked",
            "don't be a thief",
            "no running from a trainer",
        )
    ):
        return "TRAINER_BATTLE"
    if any(cue in joined for cue in ("no poké balls", "no poke balls", "out of poké balls")):
        return "NO_POKEBALLS"
    if any(cue in joined for cue in ("gotcha", "was caught")):
        return "CAUGHT"
    if any(cue in joined for cue in ("broke free", "almost had it", "so close", "appeared to be caught")):
        return "ESCAPED_BALL"
    if any(cue in joined for cue in ("can't escape", "couldn't get away")):
        return "CANNOT_ESCAPE"
    if any(cue in joined for cue in ("no pp left", "out of pp")):
        return "NO_PP"
    return None


def _wait_for_menu_state(
    macros: Any,
    ram: Any,
    expected_states: set[str],
    *,
    max_polls: int = 6,
    step_frames: int = 4,
    fallback_frames: int | None = None,
) -> tuple[bool, Any]:
    """Verify battle menu transition in RAM when `battle['menu_state']` is available."""
    state = ram.read_state()
    battle = getattr(state, "battle", None) or {}
    if battle.get("menu_state") is None:
        macros._sleep_frames(fallback_frames if fallback_frames is not None else step_frames)
        return True, ram.read_state()

    for _ in range(max(1, int(max_polls))):
        b = getattr(state, "battle", None) or {}
        if not b.get("active") or getattr(state, "ui_state", "") != "battle":
            return True, state
        if b.get("menu_state") in expected_states:
            return True, state
        macros._sleep_frames(step_frames)
        state = ram.read_state()
    b = getattr(state, "battle", None) or {}
    return (not b.get("active") or b.get("menu_state") in expected_states), state


def _party_hp_snapshot(state: Any) -> list[tuple[int, str]]:
    party = getattr(state, "party", None) or []
    return [(int(m.get("hp", 0)), str(m.get("status", "OK"))) for m in party]


def battle_use_item(
    macros: Any,
    ram: Any,
    item_name: str,
    target_slot: int | None = None,
    *,
    preferred_pocket: str | None = None,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Use an item from the Battle Bag with RAM state verification and retry."""
    state = ram.read_state()
    if not getattr(state, "game_loaded", False) or not (getattr(state, "battle", None) or {}).get("active"):
        return {
            "used": False,
            "error_code": "NOT_IN_BATTLE",
            "reason": f"not_in_battle:{getattr(state, 'ui_state', 'unknown')}",
        }

    found = _find_bag_item(state.bag or {}, item_name, preferred_pocket=preferred_pocket)
    if found is None:
        err_code = "NO_POKEBALLS" if preferred_pocket == "pokeballs" else "ITEM_NOT_IN_BAG"
        return {
            "used": False,
            "error_code": err_code,
            "reason": f"item_not_in_bag:{item_name}",
        }

    pocket, item_idx, entry = found
    qty_before = int(entry.get("qty", 0))
    resolved_name = str(entry.get("name") or item_name)
    caught_before = int((getattr(state, "pokedex", None) or {}).get("caught_count", 0))
    party_snap_before = _party_hp_snapshot(state)

    profile = getattr(ram, "profile", None)
    menu_coords = getattr(profile, "battle_menu_coords", None) or {}
    bag_xy = menu_coords.get("BAG", {"x": 45, "y": 160})
    pocket_coords = getattr(profile, "battle_bag_pocket_coords", None) or _POCKET_COORDS
    use_xy = getattr(profile, "battle_bag_use_coords", None) or _BAG_USE_BUTTON_XY
    pocket_xy = pocket_coords.get(pocket, (64, 56))
    page = item_idx // 6
    slot_in_page = item_idx % 6
    slot_xy = _ITEM_SLOT_COORDS[slot_in_page]

    all_msgs: list[str] = []
    after = state

    for attempt in range(max(1, int(max_attempts))):
        pre_msgs, cur = _clear_battle_dialogue(macros, ram, max_presses=6, step_frames=4)
        all_msgs.extend(pre_msgs)
        if not (getattr(cur, "battle", None) or {}).get("active"):
            after = cur
            break

        cur_menu = (getattr(cur, "battle", None) or {}).get("menu_state")
        if cur_menu not in (None, "main") or attempt > 0:
            macros.press_sequence(["B", "B"], hold_frames=4, delay_frames=6)
            _wait_for_menu_state(macros, ram, {"main"}, max_polls=4, step_frames=4)

        macros.tap_screen(int(bag_xy["x"]), int(bag_xy["y"]), hold_frames=6)
        _wait_for_menu_state(macros, ram, {"bag"}, max_polls=6, step_frames=4)

        macros.tap_screen(pocket_xy[0], pocket_xy[1], hold_frames=6)
        macros._sleep_frames(8)
        for _ in range(page):
            macros.tap_screen(_BAG_NEXT_PAGE_XY[0], _BAG_NEXT_PAGE_XY[1], hold_frames=6)
            macros._sleep_frames(8)
        macros.tap_screen(slot_xy[0], slot_xy[1], hold_frames=6)
        macros._sleep_frames(8)
        macros.tap_screen(int(use_xy[0]), int(use_xy[1]), hold_frames=6)
        macros._sleep_frames(8)

        if pocket == "medicine" or target_slot is not None:
            party = getattr(cur, "party", None) or []
            tslot = int(target_slot) if target_slot is not None else int((cur.battle or {}).get("active_party_slot", 1))
            tslot = max(1, min(max(1, len(party)), tslot))
            party_coords = getattr(profile, "party_switch_coords", None) or _DEFAULT_PARTY_COORDS
            px, py = party_coords[tslot - 1]
            macros.tap_screen(int(px), int(py), hold_frames=6)
            macros._sleep_frames(8)

        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=8)
        post_msgs, after = _clear_battle_dialogue(
            macros,
            ram,
            max_presses=8,
            step_frames=6,
            cancel_prompts=(pocket == "pokeballs"),
        )
        all_msgs.extend(post_msgs)

        diag_code = _classify_battle_dialogue(all_msgs)
        if diag_code in ("TRAINER_BATTLE", "NO_POKEBALLS"):
            macros.press_sequence(["B", "B"], hold_frames=4, delay_frames=4)
            return {
                "used": False,
                "item_name": resolved_name,
                "pocket": pocket,
                "target_slot": target_slot,
                "qty_before": qty_before,
                "qty_after": qty_before,
                "error_code": diag_code,
                "reason": "cannot_catch_trainer_pokemon" if diag_code == "TRAINER_BATTLE" else "no_pokeballs_in_bag",
                "ui_state": after.ui_state,
                "battle_messages": all_msgs[-4:],
            }

        after_found = _find_bag_item(after.bag or {}, resolved_name, preferred_pocket=pocket)
        qty_after = int(after_found[2].get("qty", 0)) if after_found else 0
        caught_after = int((getattr(after, "pokedex", None) or {}).get("caught_count", 0))
        party_snap_after = _party_hp_snapshot(after)
        medicine_effect = pocket == "medicine" and party_snap_after != party_snap_before
        battle_ended = (not getattr(after, "game_loaded", False)) or (
            not (getattr(after, "battle", None) or {}).get("active")
        ) or after.ui_state != "battle"

        if (
            qty_after < qty_before
            or battle_ended
            or caught_after > caught_before
            or medicine_effect
            or diag_code in ("CAUGHT", "ESCAPED_BALL")
        ):
            return {
                "used": True,
                "item_name": resolved_name,
                "pocket": pocket,
                "target_slot": target_slot,
                "qty_before": qty_before,
                "qty_after": qty_after,
                "ui_state": after.ui_state,
                "battle_messages": all_msgs[-4:],
            }

    # Menu desynced: back out cleanly to main battle menu
    macros.press_sequence(["B", "B"], hold_frames=4, delay_frames=4)
    after_found = _find_bag_item(after.bag or {}, resolved_name, preferred_pocket=pocket)
    qty_after = int(after_found[2].get("qty", 0)) if after_found else 0
    return {
        "used": False,
        "item_name": resolved_name,
        "pocket": pocket,
        "target_slot": target_slot,
        "qty_before": qty_before,
        "qty_after": qty_after,
        "error_code": "MENU_DESYNC",
        "reason": "menu_desync_item_not_consumed",
        "ui_state": after.ui_state,
        "battle_messages": all_msgs[-4:],
    }


def throw_pokeball(
    macros: Any,
    ram: Any,
    ball_name: str | None = None,
    *,
    library: Any | None = None,
    turn_num: int = 1,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Throw a Poké Ball in a wild battle with RAM precondition checks & dialogue recovery."""
    state = ram.read_state()
    allowed, err_code, reason = can_capture_pokemon(state)
    if not allowed:
        return {
            "threw": False,
            "caught": False,
            "error_code": err_code,
            "reason": reason,
        }

    chosen_ball = ball_name.strip() if ball_name else None
    if not chosen_ball:
        ev = TeamArchitect(library).evaluate_wild_catch_value(state, turn_num=turn_num)
        chosen_ball = ev.get("recommended_ball")
    if not chosen_ball:
        balls = (state.bag or {}).get("pokeballs") or []
        first_ball = next((b for b in balls if int(b.get("qty", 0)) > 0), None)
        chosen_ball = str(first_ball.get("name")) if first_ball else None
    if not chosen_ball:
        return {
            "threw": False,
            "caught": False,
            "error_code": "NO_POKEBALLS",
            "reason": "no_pokeballs_in_bag",
        }

    caught_before = int((state.pokedex or {}).get("caught_count", 0))
    party_before = len(state.party or [])

    use_res = battle_use_item(
        macros,
        ram,
        chosen_ball,
        preferred_pocket="pokeballs",
        max_attempts=max_attempts,
    )
    if not use_res.get("used"):
        return {
            "threw": False,
            "caught": False,
            "ball_name": chosen_ball,
            "error_code": use_res.get("error_code", "MENU_DESYNC"),
            "reason": use_res.get("reason", "use_failed"),
            "battle_messages": use_res.get("battle_messages", []),
        }

    msgs: list[str] = list(use_res.get("battle_messages") or [])
    after = ram.read_state()
    for _ in range(10):
        caught_now = int((after.pokedex or {}).get("caught_count", 0))
        party_now = len(after.party or [])
        dlg = str(getattr(after, "dialogue_text", "") or "").strip()
        if dlg and (not msgs or msgs[-1] != dlg[:140]):
            msgs.append(dlg[:140])
        if (
            after.ui_state != "battle"
            or not (after.battle or {}).get("active")
            or caught_now > caught_before
            or party_now > party_before
        ):
            break
        if dlg or after.ui_state == "dialogue":
            step_msgs, after = _clear_battle_dialogue(
                macros,
                ram,
                max_presses=6,
                step_frames=6,
                cancel_prompts=True,
            )
            for m in step_msgs:
                if not msgs or msgs[-1] != m:
                    msgs.append(m)
            continue
        menu_state = (after.battle or {}).get("menu_state")
        if menu_state == "main" and msgs:
            break
        macros._sleep_frames(8)
        after = ram.read_state()

    diag_code = _classify_battle_dialogue(msgs)
    if diag_code == "TRAINER_BATTLE":
        return {
            "threw": False,
            "caught": False,
            "ball_name": use_res["item_name"],
            "error_code": "TRAINER_BATTLE",
            "reason": "cannot_catch_trainer_pokemon",
            "ui_state": after.ui_state,
            "battle_messages": msgs[-4:],
        }
    if diag_code == "NO_POKEBALLS":
        return {
            "threw": False,
            "caught": False,
            "ball_name": use_res["item_name"],
            "error_code": "NO_POKEBALLS",
            "reason": "no_pokeballs_in_bag",
            "ui_state": after.ui_state,
            "battle_messages": msgs[-4:],
        }

    caught_after = int((after.pokedex or {}).get("caught_count", 0))
    party_after = len(after.party or [])
    caught = (
        after.ui_state != "battle"
        or not (after.battle or {}).get("active")
        or caught_after > caught_before
        or party_after > party_before
        or diag_code == "CAUGHT"
    )
    return {
        "threw": True,
        "ball_name": use_res["item_name"],
        "caught": caught,
        "escaped": not caught,
        "ui_state": after.ui_state,
        "party_count": party_after,
        "pokeballs_remaining": count_pokeballs(after),
        "battle_messages": msgs[-4:],
    }


def battle_move(
    macros: Any,
    ram: Any,
    slot: int,
    *,
    state: Any | None = None,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Execute a battle move in slot 1..4 with RAM state verification and dialogue clearing."""
    cur_state = state if state is not None else ram.read_state()
    if not getattr(cur_state, "game_loaded", False) or not (getattr(cur_state, "battle", None) or {}).get("active"):
        return {
            "used": False,
            "used_move_slot": int(slot),
            "error_code": "NOT_IN_BATTLE",
            "reason": f"not_in_battle:{getattr(cur_state, 'ui_state', 'unknown')}",
        }

    mslot = max(1, min(4, int(slot)))
    bmoves = (cur_state.battle or {}).get("moves") or []
    tx, ty = _DEFAULT_MOVE_COORDS[mslot - 1]
    prev_pp: int | None = None
    for mv in bmoves:
        if int(mv.get("slot", 0)) == mslot:
            tx = int(mv.get("touch_x", tx))
            ty = int(mv.get("touch_y", ty))
            if "pp" in mv:
                prev_pp = int(mv["pp"])
                if prev_pp <= 0:
                    return {
                        "used": False,
                        "used_move_slot": mslot,
                        "error_code": "NO_PP",
                        "reason": f"move_slot_{mslot}_no_pp",
                    }
            break

    opp_before = (cur_state.battle or {}).get("opponent") if cur_state.battle else None
    prev_opp_hp = int(opp_before["hp"]) if (opp_before and "hp" in opp_before) else None
    party_before = getattr(cur_state, "party", None) or []
    prev_own_hp = int(party_before[0]["hp"]) if (party_before and "hp" in party_before[0]) else None
    fight_xy = ((cur_state.battle or {}).get("options") or {}).get("FIGHT") or {"x": 128, "y": 96}

    battle_messages: list[str] = []
    after = cur_state

    for attempt in range(max(1, int(max_attempts))):
        pre_msgs, live_state = _clear_battle_dialogue(macros, ram, max_presses=6, step_frames=4)
        for m in pre_msgs:
            if not battle_messages or battle_messages[-1] != m:
                battle_messages.append(m)
        if not (getattr(live_state, "battle", None) or {}).get("active"):
            after = live_state
            break

        cur_menu = (getattr(live_state, "battle", None) or {}).get("menu_state")
        if cur_menu is None or cur_menu != "main" or attempt > 0:
            macros.press_sequence(["B", "B", "A", "A"], hold_frames=4, delay_frames=6)
            _wait_for_menu_state(macros, ram, {"main"}, max_polls=4, step_frames=4, fallback_frames=15)

        macros.tap_screen(int(fight_xy.get("x", 128)), int(fight_xy.get("y", 96)), hold_frames=6)
        _wait_for_menu_state(macros, ram, {"fight"}, max_polls=6, step_frames=4, fallback_frames=28)

        macros.tap_screen(tx, ty, hold_frames=6)
        macros._sleep_frames(20)
        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=10)

        after = ram.read_state()
        quiet_polls = 0
        for poll_idx in range(10):
            dlg = str(getattr(after, "dialogue_text", "") or "").strip()
            if dlg and (not battle_messages or battle_messages[-1] != dlg[:140]):
                battle_messages.append(dlg[:140])
            opp_after = (after.battle or {}).get("opponent") if after.battle else None
            cur_opp_hp = int(opp_after["hp"]) if (opp_after and "hp" in opp_after) else None
            party_after = getattr(after, "party", None) or []
            cur_own_hp = int(party_after[0]["hp"]) if (party_after and "hp" in party_after[0]) else None
            if after.ui_state != "battle" or not (after.battle or {}).get("active") or cur_opp_hp == 0:
                break
            hp_changed = (cur_opp_hp != prev_opp_hp) or (cur_own_hp != prev_own_hp)
            if hp_changed and not dlg:
                quiet_polls += 1
                if quiet_polls >= 2:
                    break
            else:
                quiet_polls = 0
            if dlg or after.ui_state == "dialogue":
                macros.press_sequence(["A"], hold_frames=4, delay_frames=8)
            elif after.ui_state == "battle" and not hp_changed and poll_idx % 2 == 1:
                macros.press_sequence(["A"], hold_frames=4, delay_frames=8)
            else:
                macros._sleep_frames(20)
            after = ram.read_state()

        diag_code = _classify_battle_dialogue(battle_messages)
        if diag_code == "NO_PP":
            return {
                "used": False,
                "used_move_slot": mslot,
                "error_code": "NO_PP",
                "reason": "no_pp_left_for_move",
                "ui_state": after.ui_state,
                "battle_messages": battle_messages[-4:],
            }

        opp_after = (after.battle or {}).get("opponent") if after.battle else None
        cur_opp_hp = int(opp_after["hp"]) if (opp_after and "hp" in opp_after) else None
        party_after = getattr(after, "party", None) or []
        cur_own_hp = int(party_after[0]["hp"]) if (party_after and "hp" in party_after[0]) else None
        cur_pp: int | None = None
        for mv in ((after.battle or {}).get("moves") or []):
            if int(mv.get("slot", 0)) == mslot and "pp" in mv:
                cur_pp = int(mv["pp"])
                break

        state_advanced = (
            after.ui_state != "battle"
            or not (after.battle or {}).get("active")
            or cur_opp_hp != prev_opp_hp
            or cur_own_hp != prev_own_hp
            or (prev_pp is not None and cur_pp is not None and cur_pp < prev_pp)
            or bool(battle_messages)
        )
        if state_advanced:
            return {
                "used": True,
                "used_move_slot": mslot,
                "ui_state": after.ui_state,
                "can_move": after.can_move,
                "opp_hp": cur_opp_hp,
                "damage_dealt": (prev_opp_hp - cur_opp_hp) if (prev_opp_hp is not None and cur_opp_hp is not None) else None,
                "own_hp": cur_own_hp,
                "own_hp_lost": (prev_own_hp - cur_own_hp) if (prev_own_hp is not None and cur_own_hp is not None) else None,
                "battle_messages": battle_messages[-4:],
            }

    macros.press_sequence(["B", "B"], hold_frames=4, delay_frames=4)
    opp_after = (after.battle or {}).get("opponent") if after.battle else None
    cur_opp_hp = int(opp_after["hp"]) if (opp_after and "hp" in opp_after) else None
    party_after = getattr(after, "party", None) or []
    cur_own_hp = int(party_after[0]["hp"]) if (party_after and "hp" in party_after[0]) else None
    return {
        "used": False,
        "used_move_slot": mslot,
        "error_code": "MENU_DESYNC",
        "reason": "battle_turn_did_not_advance",
        "ui_state": after.ui_state,
        "can_move": after.can_move,
        "opp_hp": cur_opp_hp,
        "damage_dealt": (prev_opp_hp - cur_opp_hp) if (prev_opp_hp is not None and cur_opp_hp is not None) else None,
        "own_hp": cur_own_hp,
        "own_hp_lost": (prev_own_hp - cur_own_hp) if (prev_own_hp is not None and cur_own_hp is not None) else None,
        "battle_messages": battle_messages[-4:],
    }


def battle_run(
    macros: Any,
    ram: Any,
    *,
    state: Any | None = None,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Attempt to flee from a wild battle with RAM verification and dialogue handling."""
    cur_state = state if state is not None else ram.read_state()
    battle = getattr(cur_state, "battle", None) or {}
    if not getattr(cur_state, "game_loaded", False) or not battle.get("active"):
        return {
            "attempted_run": False,
            "escaped": False,
            "error_code": "NOT_IN_BATTLE",
            "reason": f"not_in_battle:{getattr(cur_state, 'ui_state', 'unknown')}",
        }
    if battle.get("is_wild") is False:
        return {
            "attempted_run": False,
            "escaped": False,
            "error_code": "TRAINER_BATTLE",
            "reason": "cannot_run_from_trainer",
        }

    run_xy = (battle.get("options") or {}).get("RUN") or {"x": 210, "y": 160}
    all_msgs: list[str] = []
    after = cur_state

    for attempt in range(max(1, int(max_attempts))):
        pre_msgs, live_state = _clear_battle_dialogue(macros, ram, max_presses=6, step_frames=4)
        all_msgs.extend(pre_msgs)
        if not (getattr(live_state, "battle", None) or {}).get("active") or live_state.ui_state != "battle":
            return {
                "attempted_run": True,
                "escaped": True,
                "ui_state": live_state.ui_state,
                "battle_messages": all_msgs[-4:],
            }

        cur_menu = (getattr(live_state, "battle", None) or {}).get("menu_state")
        if cur_menu is None or cur_menu != "main" or attempt > 0:
            macros.press_sequence(["B", "B", "A", "A"], hold_frames=4, delay_frames=6)
            _wait_for_menu_state(macros, ram, {"main"}, max_polls=4, step_frames=4, fallback_frames=15)

        macros.tap_screen(int(run_xy.get("x", 210)), int(run_xy.get("y", 160)), hold_frames=6)
        macros._sleep_frames(20)
        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=8)

        post_msgs, after = _clear_battle_dialogue(macros, ram, max_presses=6, step_frames=6)
        all_msgs.extend(post_msgs)
        for _ in range(6):
            if not (getattr(after, "battle", None) or {}).get("active") or after.ui_state != "battle":
                break
            diag_now = _classify_battle_dialogue(all_msgs)
            if diag_now in ("TRAINER_BATTLE", "CANNOT_ESCAPE"):
                break
            macros._sleep_frames(18)
            dlg_now = str(getattr(after, "dialogue_text", "") or "").strip()
            if dlg_now and (not all_msgs or all_msgs[-1] != dlg_now[:140]):
                all_msgs.append(dlg_now[:140])
            macros.press_sequence(["A"], hold_frames=4, delay_frames=6)
            after = ram.read_state()

        if not (getattr(after, "battle", None) or {}).get("active") or after.ui_state != "battle":
            return {
                "attempted_run": True,
                "escaped": True,
                "ui_state": after.ui_state,
                "battle_messages": all_msgs[-4:],
            }

        diag_code = _classify_battle_dialogue(all_msgs)
        if diag_code == "TRAINER_BATTLE":
            return {
                "attempted_run": False,
                "escaped": False,
                "error_code": "TRAINER_BATTLE",
                "reason": "cannot_run_from_trainer",
                "ui_state": after.ui_state,
                "battle_messages": all_msgs[-4:],
            }
        if diag_code == "CANNOT_ESCAPE":
            return {
                "attempted_run": True,
                "escaped": False,
                "error_code": "CANNOT_ESCAPE",
                "reason": "could_not_escape",
                "ui_state": after.ui_state,
                "battle_messages": all_msgs[-4:],
            }

    return {
        "attempted_run": True,
        "escaped": False,
        "error_code": "MENU_DESYNC",
        "reason": "run_did_not_advance",
        "ui_state": after.ui_state,
        "battle_messages": all_msgs[-4:],
    }


def battle_switch(
    macros: Any,
    ram: Any,
    slot: int,
    forced_faint: bool | None = None,
    *,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Switch to party slot (1..6), handling both voluntary and forced-faint switches."""
    s = int(slot)
    if not (1 <= s <= 6):
        return {"switched": False, "error_code": "INVALID_SLOT", "reason": f"invalid_slot:{slot}"}

    state = ram.read_state()
    if getattr(state, "game_loaded", False) and not (getattr(state, "battle", None) or {}).get("active"):
        return {
            "switched": False,
            "error_code": "NOT_IN_BATTLE",
            "reason": f"not_in_battle:{getattr(state, 'ui_state', 'unknown')}",
        }

    party = getattr(state, "party", None) or []
    if state.game_loaded and s > len(party):
        return {"switched": False, "error_code": "SLOT_EMPTY", "reason": f"slot_empty:{s}"}
    if state.game_loaded and party and int(party[s - 1].get("hp", 0)) <= 0:
        return {"switched": False, "error_code": "TARGET_FAINTED", "reason": f"target_fainted:{s}"}

    if forced_faint is None and state.game_loaded and party:
        active_slot = int((state.battle or {}).get("active_party_slot", 1))
        active_mon = next((m for m in party if int(m.get("slot", 0)) == active_slot), party[0])
        forced_faint = int(active_mon.get("hp", 1)) <= 0

    if not forced_faint and s >= 2:
        return macros.switch_pokemon(s)

    profile = getattr(ram, "profile", None)
    party_coords = getattr(profile, "party_switch_coords", None) or _DEFAULT_PARTY_COORDS
    sx, sy = party_coords[s - 1]
    all_msgs: list[str] = []
    after = state

    for _ in range(max(1, int(max_attempts))):
        pre_msgs, cur = _clear_battle_dialogue(macros, ram, max_presses=4, step_frames=4)
        all_msgs.extend(pre_msgs)
        macros.tap_screen(int(sx), int(sy), hold_frames=6)
        macros._sleep_frames(10)
        macros.press_sequence(["A", "A"], hold_frames=6, delay_frames=8)
        post_msgs, after = _clear_battle_dialogue(macros, ram, max_presses=6, step_frames=4)
        all_msgs.extend(post_msgs)
        after_battle = getattr(after, "battle", None) or {}
        if (
            not getattr(after, "game_loaded", False)
            or not after_battle.get("active")
            or int(after_battle.get("active_party_slot", -1)) == s
        ):
            return {
                "switched": True,
                "slot": s,
                "forced_faint": bool(forced_faint),
                "tapped_slot": {"x": int(sx), "y": int(sy)},
                "ui_state": after.ui_state,
                "battle_messages": all_msgs[-4:],
            }

    return {
        "switched": False,
        "slot": s,
        "forced_faint": bool(forced_faint),
        "error_code": "MENU_DESYNC",
        "reason": "forced_switch_not_confirmed_in_ram",
        "tapped_slot": {"x": int(sx), "y": int(sy)},
        "ui_state": after.ui_state,
        "battle_messages": all_msgs[-4:],
    }


def decide_move_learn(
    macros: Any,
    ram: Any,
    replace_slot: int | None = None,
) -> dict[str, Any]:
    """Accept replacing a move slot (1..4) or decline learning the new move (replace_slot=None)."""
    if replace_slot is None:
        macros.press_sequence(["B", "B", "A", "A"], hold_frames=4, delay_frames=8)
        msgs, after = _clear_battle_dialogue(macros, ram, max_presses=6, step_frames=4, cancel_prompts=True)
        return {
            "learned": False,
            "action": "declined",
            "ui_state": getattr(after, "ui_state", "unknown"),
            "battle_messages": msgs[-4:],
        }

    slot = int(replace_slot)
    if not (1 <= slot <= 4):
        return {
            "learned": False,
            "error_code": "INVALID_MOVE_SLOT",
            "reason": f"invalid_move_slot:{replace_slot}",
        }

    profile = getattr(ram, "profile", None)
    move_coords = getattr(profile, "move_slot_coords", None) or _DEFAULT_MOVE_COORDS
    mx, my = move_coords[slot - 1]

    macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=8)
    macros._sleep_frames(18)
    macros.tap_screen(int(mx), int(my), hold_frames=6)
    macros._sleep_frames(14)
    macros.press_sequence(["A", "A", "A"], hold_frames=4, delay_frames=8)
    msgs, after = _clear_battle_dialogue(macros, ram, max_presses=6, step_frames=4)
    return {
        "learned": True,
        "replaced_slot": slot,
        "tapped": {"x": int(mx), "y": int(my)},
        "ui_state": getattr(after, "ui_state", "unknown"),
        "battle_messages": msgs[-4:],
    }


def probe_stale_battle(
    mcp: Any,
    macros: Any,
    ram: Any,
    state: Any,
    last_pos: tuple[int, int, int] | None,
    battle_turns: int,
    stagnant_turns: int,
) -> tuple[bool, tuple[int, int, int] | None]:
    """Detect whether `in_battle` RAM flag is stale while the player is actually in the overworld."""
    if not getattr(state, "game_loaded", False):
        return False, last_pos
    ov = getattr(state, "overworld", None) or {}
    if "map_id" not in ov or "x" not in ov or "y" not in ov:
        return False, last_pos
    cur_pos = (int(ov["map_id"]), int(ov["x"]), int(ov["y"]))
    if last_pos is None:
        last_pos = cur_pos
    if cur_pos != last_pos and battle_turns >= 2:
        ram._stale_battle_override = True
        return True, cur_pos
    if stagnant_turns >= 12 and (stagnant_turns % 6) == 0:
        try:
            mcp.call_tool("inject_input", {"buttons": ["Down"], "mode": "press", "frames": 16})
            macros._sleep_frames(20)
            probed = ram.read_state()
            if getattr(probed, "game_loaded", False) and "map_id" in probed.overworld:
                probed_pos = (
                    int(probed.overworld["map_id"]),
                    int(probed.overworld["x"]),
                    int(probed.overworld["y"]),
                )
                if probed_pos != cur_pos:
                    ram._stale_battle_override = True
                    return True, probed_pos
        except Exception:
            pass
    return False, last_pos


def advance_battle_dialogue_step(macros: Any, battle_turns: int, stagnant_turns: int) -> str:
    """Advance battle intro/victory dialogue or break out of move-learn / sub-menu loops."""
    if stagnant_turns >= 10:
        phase = (battle_turns // 3) % 4
        if phase == 0:
            macros.tap_screen(236, 172, hold_frames=6)
            macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=6)
        elif phase == 1:
            macros.press_sequence(["Down", "A", "A"], hold_frames=4, delay_frames=6)
        elif phase == 2:
            macros.press_sequence(["Up", "A", "A"], hold_frames=4, delay_frames=6)
        else:
            macros.press_sequence(["B", "B", "A"], hold_frames=4, delay_frames=6)
    elif stagnant_turns >= 6 and (battle_turns % 4) == 0:
        macros.tap_screen(236, 172, hold_frames=6)
        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=6)
    elif stagnant_turns >= 3:
        macros.press_sequence(["A", "A"], hold_frames=4, delay_frames=6)
    else:
        macros.press_sequence(["A", "A", "B"], hold_frames=4, delay_frames=6)
    return f"battle_advance_text(t={battle_turns})"


def execute_heuristic_battle_turn(
    macros: Any,
    ram: Any,
    library: Any,
    state: Any,
    *,
    battle_turns: int,
    run_attempts: int,
    switch_attempts: int,
    memory: Any | None = None,
    worker_id: str = "fast",
    recorded_matchups: set[tuple[str, str]] | None = None,
) -> tuple[str, int, int]:
    """Execute one deterministic heuristic battle turn via BattleAnalyzer + battle_switch/move/run."""
    battle = getattr(state, "battle", None) or {}
    opp = battle.get("opponent")
    bmoves = battle.get("moves") or []
    analysis = BattleAnalyzer(library).analyze_battle(state)
    rec = analysis.get("recommendation") or {}

    if rec.get("action") == "switch" and switch_attempts < 1 and rec.get("best_switch_slot"):
        switch_attempts += 1
        sw_res = battle_switch(macros, ram, int(rec["best_switch_slot"]), forced_faint=False, max_attempts=1)
        if sw_res.get("switched"):
            return f"battle_switch:slot={rec['best_switch_slot']}", run_attempts, switch_attempts

    best_mv = None
    best_slot = rec.get("best_move_slot")
    if best_slot is not None:
        for mv in bmoves:
            if int(mv.get("slot", 0)) == int(best_slot) and int(mv.get("pp", 0)) > 0:
                best_mv = mv
                break
    if best_mv is None:
        best_score = 0.0
        for mv in bmoves:
            if mv.get("pp", 0) <= 0 or mv.get("category") == "Status":
                continue
            power = int(mv.get("power", 0))
            eff_power = power if power > 0 else 30
            score = eff_power * float(mv.get("multiplier", 1.0))
            if score > best_score:
                best_score = score
                best_mv = mv

    party = getattr(state, "party", None) or []
    low_hp = bool(
        party
        and int(party[0].get("max_hp", 0)) > 0
        and int(party[0].get("hp", 0)) * 10 < int(party[0].get("max_hp", 1)) * 4
    )
    run_turn_threshold = 4 if low_hp else 10
    can_run = battle.get("is_wild") is not False

    if best_mv is None or (can_run and battle_turns > run_turn_threshold and run_attempts < 3):
        if best_mv is None:
            macros.press_sequence(["A", "A", "A"], hold_frames=4, delay_frames=6)
            return f"battle_struggle_or_advance(t={battle_turns})", run_attempts, switch_attempts
        run_attempts += 1
        battle_run(macros, ram, state=state, max_attempts=1)
        return f"battle_run(t={battle_turns},attempt={run_attempts})", run_attempts, switch_attempts

    if opp and float(best_mv.get("multiplier", 1.0)) != 1.0 and memory is not None:
        key = (best_mv["type"], opp["species"])
        if recorded_matchups is None or key not in recorded_matchups:
            if recorded_matchups is not None:
                recorded_matchups.add(key)
            memory.add_knowledge(
                topic="battle",
                fact=f"{best_mv['type']} moves deal {best_mv['multiplier']}x to {opp['species']}.",
                source=f"worker:{worker_id}",
            )

    battle_move(macros, ram, int(best_mv.get("slot") or 1), state=state, max_attempts=1)
    return f"battle_move:{best_mv['name']}({best_mv.get('effectiveness', '1x')})", run_attempts, switch_attempts
