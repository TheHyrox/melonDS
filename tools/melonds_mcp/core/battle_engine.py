#!/usr/bin/env python3
"""
Gen 4 / Gen 5 Battle Damage & Switch Analyzer for RAM-only Pokémon DS agents.

Computes expected min/max damage %, OHKO/2HKO thresholds, speed order,
and optimal switch-in candidates using decrypted RAM stats + GameLibrary data.
"""

from __future__ import annotations

from typing import Any


_HEAL_ITEMS: dict[str, int] = {
    "full restore": 9999,
    "max potion": 9999,
    "hyper potion": 200,
    "super potion": 50,
    "soda pop": 60,
    "lemonade": 80,
    "moomoo milk": 100,
    "fresh water": 50,
    "potion": 20,
    "berry juice": 20,
    "oran berry": 10,
    "sitrus berry": 30,
}

_SLEEP_MOVES = frozenset({"sleep powder", "spore", "hypnosis", "yawn", "lovely kiss", "sing", "grasswhistle", "dark void"})
_PARA_MOVES = frozenset({"thunder wave", "glare", "stun spore"})
_SETUP_MOVES = frozenset({"swords dance", "nasty plot", "calm mind", "dragon dance", "bulk up", "tail glow", "agility", "rock polish"})
_RECOVERY_MOVES = frozenset({"roost", "recover", "softboiled", "synthesis", "moonlight", "morning sun", "milk drink", "slack off"})
_HAZARD_MOVES = frozenset({"stealth rock", "spikes", "toxic spikes"})


def _stage_mult(stage: int) -> float:
    s = max(-6, min(6, int(stage)))
    return (2.0 + s) / 2.0 if s >= 0 else 2.0 / (2.0 - s)


class BattleAnalyzer:
    """Tactical Gen 4/5 battle damage and switch evaluator."""

    def __init__(self, library: Any | None = None) -> None:
        self.library = library

    def _resolve_types(self, mon: dict[str, Any]) -> list[str]:
        raw_types = mon.get("types")
        if raw_types:
            return [str(t) for t in raw_types if t]
        if self.library is not None:
            sp_id = mon.get("species_id") or mon.get("species")
            if sp_id is not None:
                info = self.library.get_pokemon(sp_id)
                if info and info.get("types"):
                    return [str(t) for t in info["types"]]
        return []

    def _resolve_stat(self, mon: dict[str, Any], stat_key: str) -> int:
        stats = mon.get("stats") or {}
        if stat_key in stats and int(stats[stat_key]) > 0:
            val = int(stats[stat_key])
        else:
            level = max(1, int(mon.get("level", 5)))
            base = 50
            if self.library is not None:
                sp_id = mon.get("species_id") or mon.get("species")
                if sp_id is not None:
                    info = self.library.get_pokemon(sp_id)
                    if info and isinstance(info.get("base_stats"), dict):
                        base = int(info["base_stats"].get(stat_key, 50))
            val = max(1, ((2 * base * level) // 100) + 5)
        stages = mon.get("stages") or {}
        if stat_key in stages:
            val = max(1, int(val * _stage_mult(int(stages[stat_key]))))
        return val

    def _resolve_move_meta(self, move: dict[str, Any]) -> tuple[str, str, int]:
        mtype = str(move.get("type", "Normal"))
        category = str(move.get("category", ""))
        power = int(move.get("power", 0) or 0)
        if (not category or category == "Unknown" or power == 0) and self.library is not None:
            mid = move.get("id") or move.get("name")
            if mid is not None:
                info = self.library.get_move(mid)
                if info:
                    mtype = str(info.get("type", mtype))
                    category = str(info.get("category", category or "Physical"))
                    power = int(info.get("power", power) or 0)
        if not category or category == "Unknown":
            category = "Status" if power == 0 else "Physical"
        return mtype, category, power

    def _type_multiplier(self, atk_type: str, def_types: list[str]) -> float:
        if not def_types or self.library is None:
            return 1.0
        if not self.library.canonical_type(atk_type):
            return 1.0
        try:
            return float(self.library.type_effectiveness(atk_type, def_types)["multiplier"])
        except Exception:
            return 1.0

    def estimate_damage(
        self,
        attacker: dict[str, Any],
        defender: dict[str, Any],
        move: dict[str, Any],
    ) -> dict[str, Any]:
        """Estimate Gen 4/5 min/max damage and % HP for `attacker` using `move` vs `defender`."""
        mtype, category, power = self._resolve_move_meta(move)
        def_types = self._resolve_types(defender)
        atk_types = self._resolve_types(attacker)
        mult = self._type_multiplier(mtype, def_types)
        def_ability = str(defender.get("ability") or "").strip().lower()
        if def_ability == "levitate" and mtype == "Ground":
            mult = 0.0
        elif def_ability == "flash fire" and mtype == "Fire":
            mult = 0.0
        elif def_ability == "water absorb" and mtype == "Water":
            mult = 0.0
        elif def_ability == "volt absorb" and mtype == "Electric":
            mult = 0.0
        elif def_ability == "wonder guard" and mult < 2.0:
            mult = 0.0
        elif def_ability == "thick fat" and mtype in ("Fire", "Ice"):
            mult *= 0.5
        stab = mtype in atk_types if (mtype and atk_types) else False

        def_hp = max(1, int(defender.get("hp", 0) or defender.get("max_hp", 1) or 1))
        def_max_hp = max(1, int(defender.get("max_hp", def_hp) or def_hp))

        if category == "Status" or power <= 0 or mult == 0.0:
            return {
                "move_id": move.get("id"),
                "name": move.get("name", "?"),
                "type": mtype,
                "category": category,
                "power": power,
                "multiplier": mult,
                "stab": stab,
                "min_dmg": 0,
                "max_dmg": 0,
                "min_pct": 0.0,
                "max_pct": 0.0,
                "guaranteed_ohko": False,
                "possible_ohko": False,
                "guaranteed_2hko": False,
            }

        level = max(1, int(attacker.get("level", 1)))
        if category == "Special":
            atk_stat = self._resolve_stat(attacker, "spa")
            def_stat = self._resolve_stat(defender, "spd")
        else:
            atk_stat = self._resolve_stat(attacker, "atk")
            def_stat = self._resolve_stat(defender, "def")

        base = (((2 * level // 5 + 2) * power * atk_stat // max(1, def_stat)) // 50) + 2
        dmg = float(base)
        if stab:
            dmg *= 1.5
        dmg *= mult
        if category == "Physical" and "BRN" in str(attacker.get("status", "")):
            dmg *= 0.5

        max_dmg = max(1, int(dmg))
        min_dmg = max(1, int(dmg * 0.85))
        min_pct = round(min(100.0, (min_dmg * 100.0) / def_max_hp), 1)
        max_pct = round(min(100.0, (max_dmg * 100.0) / def_max_hp), 1)

        return {
            "move_id": move.get("id"),
            "name": move.get("name", "?"),
            "type": mtype,
            "category": category,
            "power": power,
            "multiplier": mult,
            "stab": stab,
            "min_dmg": min_dmg,
            "max_dmg": max_dmg,
            "min_pct": min_pct,
            "max_pct": max_pct,
            "guaranteed_ohko": min_dmg >= def_hp,
            "possible_ohko": max_dmg >= def_hp,
            "guaranteed_2hko": (min_dmg * 2) >= def_hp,
        }

    def estimate_opponent_threat(self, lead: dict[str, Any], opponent: dict[str, Any]) -> float:
        """Estimate opponent's worst-case STAB move % damage against our active lead."""
        opp_types = self._resolve_types(opponent) or ["Normal"]
        lead_max_hp = max(1, int(lead.get("max_hp", 1) or 1))
        opp_moves = opponent.get("moves") or []
        worst_pct = 0.0
        if opp_moves:
            for mv in opp_moves:
                est = self.estimate_damage(opponent, lead, mv)
                pct = (est["max_dmg"] * 100.0) / lead_max_hp
                worst_pct = max(worst_pct, pct)
            return round(min(100.0, worst_pct), 1)
        # Fallback: assume STAB base-65 Physical & Special moves when opponent moves aren't known
        for otype in opp_types:
            for cat in ("Physical", "Special"):
                est = self.estimate_damage(opponent, lead, {"name": f"{otype}STAB", "type": otype, "category": cat, "power": 65})
                pct = (est["max_dmg"] * 100.0) / lead_max_hp
                worst_pct = max(worst_pct, pct)
        return round(min(100.0, worst_pct), 1)

    def evaluate_status_move(
        self,
        move: dict[str, Any],
        lead: dict[str, Any],
        opp: dict[str, Any],
        lead_hp_pct: float,
        opp_threat_pct: float,
    ) -> float:
        """Score a non-damaging move (0..100) based on tactical battle context."""
        name = str(move.get("name") or "").strip().lower()
        opp_status = str(opp.get("status") or "OK").upper()
        opp_hp_pct = (int(opp.get("hp", 0)) * 100.0) / max(1, int(opp.get("max_hp", 1)))
        if name in _RECOVERY_MOVES:
            return 85.0 if (lead_hp_pct < 45.0 and opp_threat_pct < 60.0) else 5.0
        if name in _SLEEP_MOVES and opp_status == "OK" and opp_hp_pct > 25.0:
            return 78.0
        if name in _PARA_MOVES and opp_status == "OK" and opp_hp_pct > 30.0:
            return 65.0
        if name in _SETUP_MOVES and lead_hp_pct >= 65.0 and opp_threat_pct <= 35.0:
            return 70.0
        if name in _HAZARD_MOVES and opp_hp_pct >= 80.0:
            return 45.0
        return 0.0

    def _best_healing_item(self, state: Any, missing_hp: int) -> dict[str, Any] | None:
        bag = getattr(state, "bag", None) or {}
        meds = bag.get("medicine") or []
        candidates: list[tuple[int, int, str]] = []
        for entry in meds:
            qty = int(entry.get("qty", 0))
            if qty <= 0:
                continue
            name = str(entry.get("name") or "")
            heal_amt = _HEAL_ITEMS.get(name.lower())
            if heal_amt is not None:
                # Prefer smallest potion that covers missing_hp, or largest available if none does
                waste = heal_amt - missing_hp if heal_amt >= missing_hp else 10000 - heal_amt
                candidates.append((waste, qty, name))
        if not candidates:
            return None
        candidates.sort(key=lambda c: c[0])
        _, qty, name = candidates[0]
        return {"name": name, "qty": qty, "heal_amount": _HEAL_ITEMS[name.lower()]}

    def evaluate_switches(
        self,
        party: list[dict[str, Any]],
        opponent: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Rank healthy bench Pokémon (slot >= 2) as switch-in candidates."""
        opp_types = self._resolve_types(opponent)
        opp_spe = self._resolve_stat(opponent, "spe")
        candidates: list[dict[str, Any]] = []

        for idx, mon in enumerate(party):
            slot = int(mon.get("slot", idx + 1))
            if slot < 2:
                continue
            hp = int(mon.get("hp", 0))
            max_hp = max(1, int(mon.get("max_hp", 1)))
            if hp <= 0:
                continue

            mon_types = self._resolve_types(mon)
            best_move_name = "None"
            best_max_pct = 0.0
            best_mult = 0.0
            for mv in mon.get("moves", []):
                if int(mv.get("pp", 0)) <= 0:
                    continue
                est = self.estimate_damage(mon, opponent, mv)
                if est["max_pct"] > best_max_pct:
                    best_max_pct = est["max_pct"]
                    best_move_name = est["name"]
                    best_mult = est["multiplier"]

            worst_risk = 1.0
            for otype in opp_types:
                worst_risk = max(worst_risk, self._type_multiplier(otype, mon_types))

            mon_spe = self._resolve_stat(mon, "spe")
            faster = mon_spe > opp_spe
            hp_pct = round((hp * 100.0) / max_hp, 1)

            # Composite score: reward offensive output, HP reserve, and speed; penalize type weakness
            score = best_max_pct + (hp_pct * 0.35) + (12.0 if faster else 0.0) - ((worst_risk - 1.0) * 25.0)
            candidates.append({
                "slot": slot,
                "species": mon.get("species", f"Slot#{slot}"),
                "level": int(mon.get("level", 1)),
                "hp_pct": hp_pct,
                "types": mon_types,
                "best_move": best_move_name,
                "best_max_pct": best_max_pct,
                "best_multiplier": best_mult,
                "defensive_risk": worst_risk,
                "faster": faster,
                "switch_score": round(score, 1),
            })

        candidates.sort(key=lambda c: c["switch_score"], reverse=True)
        return candidates

    def analyze_battle(self, state: Any) -> dict[str, Any]:
        """Produce a complete tactical analysis and recommendation for the current battle."""
        battle = getattr(state, "battle", None) or {}
        if not battle.get("active"):
            return {"active": False, "recommendation": {"action": "none", "reason": "No active battle."}}

        party = getattr(state, "party", None) or []
        opp = battle.get("opponent")
        if not party or not opp:
            return {
                "active": True,
                "opponent": opp,
                "speed_order": "unknown",
                "moves": [],
                "switch_candidates": [],
                "recommendation": {
                    "action": "advance_text",
                    "reason": "Battle active but opponent/party RAM pending; advance battle text.",
                    "best_move_slot": None,
                    "best_switch_slot": None,
                },
            }

        active_slot = battle.get("active_party_slot")
        lead = None
        if active_slot is not None:
            lead = next((m for m in party if int(m.get("slot", 0)) == int(active_slot)), None)
        if lead is None:
            lead = next((m for m in party if int(m.get("hp", 0)) > 0), party[0])
        lead_slot = int(lead.get("slot", 1))
        lead_hp = int(lead.get("hp", 0))
        lead_max_hp = max(1, int(lead.get("max_hp", 1)))
        lead_hp_pct = round((lead_hp * 100.0) / lead_max_hp, 1)

        lead_spe = self._resolve_stat(lead, "spe")
        opp_spe = self._resolve_stat(opp, "spe")
        if lead_spe > opp_spe:
            speed_order = "faster"
        elif lead_spe < opp_spe:
            speed_order = "slower"
        else:
            speed_order = "tie"

        opp_threat_pct = self.estimate_opponent_threat(lead, opp)

        raw_moves = battle.get("moves") or lead.get("moves") or []
        evaluated_moves: list[dict[str, Any]] = []
        for idx, mv in enumerate(raw_moves[:4]):
            est = self.estimate_damage(lead, opp, mv)
            est["slot"] = int(mv.get("slot", idx + 1))
            est["pp"] = int(mv.get("pp", 0))
            est["touch_x"] = mv.get("touch_x")
            est["touch_y"] = mv.get("touch_y")
            est["tactical_score"] = (
                self.evaluate_status_move(mv, lead, opp, lead_hp_pct, opp_threat_pct)
                if est["category"] == "Status" and est["pp"] > 0
                else 0.0
            )
            evaluated_moves.append(est)

        usable_moves = [m for m in evaluated_moves if m["pp"] > 0]
        usable_damaging = [m for m in usable_moves if m["max_dmg"] > 0]
        evaluated_moves.sort(key=lambda m: (m["pp"] > 0, m["max_pct"], m["tactical_score"], m["power"]), reverse=True)

        switch_candidates = [
            c for c in self.evaluate_switches(party, opp) if int(c["slot"]) != lead_slot
        ]
        best_move = usable_damaging[0] if usable_damaging else (usable_moves[0] if usable_moves else None)
        if usable_damaging:
            best_move = max(usable_damaging, key=lambda m: (m["guaranteed_ohko"], m["max_pct"], m["min_pct"]))
        best_status = max(
            (m for m in usable_moves if m.get("tactical_score", 0.0) > 0.0),
            key=lambda m: m["tactical_score"],
            default=None,
        )

        best_switch = switch_candidates[0] if switch_candidates else None
        lead_best_pct = best_move["max_pct"] if best_move else 0.0
        best_heal = self._best_healing_item(state, max(1, lead_max_hp - lead_hp))

        action = "attack"
        reason = "Use highest expected damage move."
        best_move_slot = best_move["slot"] if best_move else None
        best_switch_slot = best_switch["slot"] if best_switch else None
        best_item_name = best_heal["name"] if best_heal else None

        faster_ohko = bool(best_move and best_move["guaranteed_ohko"] and speed_order == "faster")

        if int(opp.get("hp", 0)) <= 0:
            action = "advance_text"
            reason = "Opponent has 0 HP; advance victory/EXP dialogue."
        elif lead_hp <= 0 and best_switch is not None:
            action = "switch"
            reason = f"Lead fainted; switch to slot {best_switch['slot']} ({best_switch['species']})."
        elif not usable_moves:
            action = "struggle"
            reason = "No moves with PP remaining."
        elif best_heal is not None and not faster_ohko and (lead_hp_pct < 35.0 or (opp_threat_pct >= lead_hp_pct and lead_hp_pct < 65.0)):
            action = "use_item"
            reason = f"Use {best_heal['name']} on slot {lead_slot} ({lead_hp_pct}% HP vs ~{opp_threat_pct}% opp threat)."
        elif best_switch is not None and best_switch["hp_pct"] > 50.0:
            no_effective_moves = (not usable_damaging) or lead_best_pct < 10.0
            low_hp_slower = lead_hp_pct < 30.0 and speed_order == "slower" and not (best_move and best_move["guaranteed_ohko"])
            clearly_superior_bench = best_switch["best_max_pct"] > max(25.0, lead_best_pct * 1.5)
            if (no_effective_moves and clearly_superior_bench) or (low_hp_slower and clearly_superior_bench):
                action = "switch"
                reason = (
                    f"Switch to slot {best_switch['slot']} ({best_switch['species']}, "
                    f"{best_switch['best_move']} ~{best_switch['best_max_pct']}% dmg, {best_switch['hp_pct']}% HP)"
                )
        if action == "attack" and best_status is not None and not faster_ohko and best_status["tactical_score"] >= 75.0 and lead_best_pct < 65.0:
            best_move = best_status
            best_move_slot = best_status["slot"]
            reason = f"Use [{best_status['slot']}] {best_status['name']} (tactical status/recovery score {best_status['tactical_score']:.0f})"

        if action == "attack" and best_move is not None and best_move.get("max_dmg", 0) > 0:
            ohko_tag = " [GUARANTEED OHKO]" if best_move["guaranteed_ohko"] else (" [POSSIBLE OHKO]" if best_move["possible_ohko"] else "")
            reason = (
                f"Use [{best_move['slot']}] {best_move['name']} "
                f"({best_move['min_pct']}-{best_move['max_pct']}% dmg, {best_move['multiplier']}x){ohko_tag}"
            )

        return {
            "active": True,
            "lead": {
                "slot": lead_slot,
                "species": lead.get("species"),
                "level": lead.get("level"),
                "hp": lead_hp,
                "max_hp": lead_max_hp,
                "hp_pct": lead_hp_pct,
                "types": self._resolve_types(lead),
                "spe": lead_spe,
            },
            "opponent": {
                "species": opp.get("species"),
                "level": opp.get("level"),
                "hp": opp.get("hp"),
                "max_hp": opp.get("max_hp"),
                "types": self._resolve_types(opp),
                "spe": opp_spe,
                "threat_pct": opp_threat_pct,
            },
            "speed_order": speed_order,
            "opp_threat_pct": opp_threat_pct,
            "moves": evaluated_moves,
            "switch_candidates": switch_candidates,
            "best_heal_item": best_heal,
            "recommendation": {
                "action": action,
                "reason": reason,
                "best_move_slot": best_move_slot,
                "best_switch_slot": best_switch_slot,
                "best_item_name": best_item_name,
            },
        }

    def format_prompt_block(self, analysis: dict[str, Any]) -> str:
        """Format a compact tactical summary for RAM-only LLM turn prompts."""
        if not analysis.get("active"):
            return ""
        rec = analysis.get("recommendation") or {}
        if not analysis.get("moves") and not analysis.get("opponent"):
            return f"## Battle Analysis\n- Recommendation: {rec.get('action')} ({rec.get('reason')})"

        lead = analysis.get("lead") or {}
        opp = analysis.get("opponent") or {}
        lines = [
            "## Battle Analysis (Gen 4/5 Damage & Switch Engine)",
            f"- Matchup: {lead.get('species', '?')} ({'/'.join(lead.get('types', [])) or '?'}) "
            f"{lead.get('hp', '?')}/{lead.get('max_hp', '?')}HP ({lead.get('hp_pct', '?')}%) "
            f"vs {opp.get('species', '?')} ({'/'.join(opp.get('types', [])) or '?'}) "
            f"{opp.get('hp', '?')}/{opp.get('max_hp', '?')}HP | Speed: {analysis.get('speed_order', 'unknown')} | Opp Threat: ~{analysis.get('opp_threat_pct', 0)}%",
        ]
        moves = analysis.get("moves") or []
        if moves:
            m_parts = []
            for m in moves:
                ko = " OHKO!" if m["guaranteed_ohko"] else (" ~OHKO" if m["possible_ohko"] else (" 2HKO" if m["guaranteed_2hko"] else ""))
                stab = " STAB" if m["stab"] else ""
                m_parts.append(
                    f"[{m['slot']}] {m['name']} ({m['type']}/{m['category']}, PP={m['pp']}): "
                    f"{m['min_pct']}-{m['max_pct']}% ({m['multiplier']}x{stab}{ko})"
                )
            lines.append("- Moves: " + " | ".join(m_parts))
        switches = analysis.get("switch_candidates") or []
        if switches:
            s_parts = [
                f"Slot {s['slot']} {s['species']} ({s['hp_pct']}%HP, {s['best_move']} ~{s['best_max_pct']}%, risk={s['defensive_risk']}x)"
                for s in switches[:3]
            ]
            lines.append("- Switch Options: " + " | ".join(s_parts))
        lines.append(f"- Recommendation: [{rec.get('action', 'attack').upper()}] {rec.get('reason', '')}")
        return "\n".join(lines)
