#!/usr/bin/env python3
"""
Smart Pokémon Catching & Team-Building Engine for Gen 4 / Gen 5 DS Pokémon games.

Provides:
- Exact Gen 4/5 capture probability math per Poké Ball in Bag
- Optimal Poké Ball selection (Quick, Dusk, Net, Repeat, Timer, Nest, Ultra, Great, Poké Ball)
- Pillar-vs-Useless wild Pokémon evaluation using final-evolution BST, Sinnoh boss coverage,
  duplicate-type penalties, party vacancy, and HM utility
"""

from __future__ import annotations

import math
from typing import Any

# Common Gen 4 / Sinnoh base catch rates (1..255). Fallback uses BST heuristic.
SPECIES_CATCH_RATES: dict[str, int] = {
    "turtwig": 45, "grotle": 45, "torterra": 45,
    "chimchar": 45, "monferno": 45, "infernape": 45,
    "piplup": 45, "prinplup": 45, "empoleon": 45,
    "starly": 255, "staravia": 120, "staraptor": 45,
    "bidoof": 255, "bibarel": 127,
    "kricketot": 255, "kricketune": 45,
    "shinx": 235, "luxio": 120, "luxray": 45,
    "abra": 200, "kadabra": 100, "alakazam": 50,
    "magikarp": 255, "gyarados": 45,
    "budew": 255, "roselia": 150, "roserade": 75,
    "zubat": 255, "golbat": 90, "crobat": 90,
    "geodude": 255, "graveler": 120, "golem": 45,
    "onix": 45, "steelix": 25,
    "cranidos": 45, "shieldon": 45,
    "machop": 180, "machoke": 90, "machamp": 45,
    "psyduck": 190, "golduck": 75,
    "burmy": 120, "wurmple": 255, "silcoon": 120, "cascoon": 120,
    "combee": 120, "pachirisu": 200,
    "buizel": 190, "floatzel": 75,
    "cherubi": 190, "shellos": 190, "gastrodon": 75,
    "heracross": 45, "aipom": 45,
    "drifloon": 125, "buneary": 190,
    "gastly": 190, "haunter": 90, "gengar": 45,
    "misdreavus": 45, "murkrow": 30,
    "goldeen": 225, "barboach": 190,
    "chingling": 120, "stunky": 225, "glameow": 190,
    "bronzor": 255, "bronzong": 90,
    "ponyta": 190, "rapidash": 60,
    "bonsly": 255, "mime jr.": 145, "happiny": 130,
    "chatot": 30, "spiritomb": 100,
    "gible": 45, "gabite": 45, "garchomp": 45,
    "munchlax": 50, "riolu": 75, "lucario": 45,
    "hippopotas": 140, "skorupi": 120, "croagunk": 140,
    "carnivine": 200, "finneon": 190, "mantyke": 25,
    "snover": 120, "abomasnow": 60,
    "sneasel": 60, "meditite": 180, "medicham": 90,
    "wingull": 190, "tentacool": 190, "marill": 190,
    "wooper": 255, "quagsire": 90,
    "magnemite": 190, "elekid": 45, "magby": 45,
    "rhyhorn": 120, "gligar": 60, "swinub": 225,
    "uxie": 3, "mesprit": 3, "azelf": 3,
    "dialga": 30, "palkia": 30, "giratina": 3, "heatran": 3, "cresselia": 3,
}

# Maps early/mid-stage species to their final evolution for BST & type evaluation.
FINAL_EVOLUTIONS: dict[str, str] = {
    "turtwig": "Torterra", "grotle": "Torterra",
    "chimchar": "Infernape", "monferno": "Infernape",
    "piplup": "Empoleon", "prinplup": "Empoleon",
    "starly": "Staraptor", "staravia": "Staraptor",
    "bidoof": "Bibarel",
    "kricketot": "Kricketune",
    "shinx": "Luxray", "luxio": "Luxray",
    "abra": "Alakazam", "kadabra": "Alakazam",
    "magikarp": "Gyarados",
    "budew": "Roserade", "roselia": "Roserade",
    "zubat": "Crobat", "golbat": "Crobat",
    "geodude": "Golem", "graveler": "Golem",
    "onix": "Steelix",
    "machop": "Machamp", "machoke": "Machamp",
    "psyduck": "Golduck",
    "wurmple": "Beautifly", "silcoon": "Beautifly", "cascoon": "Dustox",
    "buizel": "Floatzel",
    "shellos": "Gastrodon",
    "buneary": "Lopunny",
    "gastly": "Gengar", "haunter": "Gengar",
    "misdreavus": "Mismagius", "murkrow": "Honchkrow",
    "stunky": "Skuntank", "glameow": "Purugly",
    "bronzor": "Bronzong",
    "ponyta": "Rapidash",
    "gible": "Garchomp", "gabite": "Garchomp",
    "munchlax": "Snorlax", "riolu": "Lucario",
    "hippopotas": "Hippowdon", "skorupi": "Drapion", "croagunk": "Toxicroak",
    "snover": "Abomasnow", "sneasel": "Weavile",
    "meditite": "Medicham", "wooper": "Quagsire",
    "magnemite": "Magnezone", "rhyhorn": "Rhyperior", "swinub": "Mamoswine",
}

HM_UTILITY_SPECIES: frozenset[str] = frozenset({
    "bidoof", "bibarel", "buizel", "floatzel", "starly", "staravia", "staraptor",
    "geodude", "graveler", "golem", "machop", "machoke", "machamp", "gyarados", "tropius",
})

# Key Sinnoh Gym & Champion target types ordered by badge count (0..8).
SINNOH_BOSS_TYPES: tuple[list[str], ...] = (
    ["Rock", "Ground"],       # 0 badges: Roark
    ["Grass", "Poison"],      # 1 badge: Gardenia
    ["Fighting"],             # 2 badges: Maylene
    ["Water", "Ground"],      # 3 badges: Crasher Wake
    ["Ghost"],                # 4 badges: Fantina
    ["Steel", "Rock"],        # 5 badges: Byron
    ["Ice"],                  # 6 badges: Candice
    ["Electric"],             # 7 badges: Volkner
    ["Dragon", "Ground", "Water", "Ghost", "Fighting"],  # 8 badges: Cynthia / Elite Four
)

_BALL_BASE_COST_ORDER: dict[str, int] = {
    "poké ball": 1,
    "poke ball": 1,
    "premier ball": 1,
    "luxury ball": 2,
    "heal ball": 2,
    "nest ball": 3,
    "great ball": 4,
    "net ball": 5,
    "repeat ball": 5,
    "timer ball": 6,
    "dusk ball": 6,
    "quick ball": 7,
    "ultra ball": 8,
    "master ball": 999,
}


def _status_catch_multiplier(status: str) -> float:
    st = (status or "OK").upper()
    if "SLP" in st or "FRZ" in st:
        return 2.0
    if any(code in st for code in ("PAR", "PSN", "BRN", "TOX")):
        return 1.5
    return 1.0


def get_ball_multiplier(
    ball_name: str,
    *,
    opp_types: list[str] | None = None,
    opp_level: int = 5,
    turn_num: int = 1,
    in_cave: bool = False,
    is_night: bool = False,
    already_caught: bool = False,
) -> float:
    """Return Gen 4/5 Poké Ball catch multiplier for the given battle context."""
    b = ball_name.strip().lower()
    types_low = {t.lower() for t in (opp_types or [])}
    if "master" in b:
        return 255.0
    if "quick" in b:
        return 4.0 if turn_num <= 1 else 1.0
    if "dusk" in b:
        return 3.5 if (in_cave or is_night) else 1.0
    if "net" in b:
        return 3.0 if ("water" in types_low or "bug" in types_low) else 1.0
    if "repeat" in b:
        return 3.0 if already_caught else 1.0
    if "timer" in b:
        return min(4.0, 1.0 + max(0, turn_num - 1) * 0.3)
    if "nest" in b:
        return max(1.0, (40.0 - max(1, opp_level)) / 10.0)
    if "ultra" in b:
        return 2.0
    if "great" in b:
        return 1.5
    return 1.0


def estimate_species_catch_rate(species_name: str, bst: int = 300) -> int:
    rate = SPECIES_CATCH_RATES.get(species_name.strip().lower())
    if rate is not None:
        return rate
    if bst <= 280:
        return 255
    if bst <= 360:
        return 190
    if bst <= 460:
        return 90
    return 45


def calculate_catch_probability(
    *,
    hp: int,
    max_hp: int,
    catch_rate: int,
    ball_mult: float = 1.0,
    status: str = "OK",
) -> float:
    """Compute exact Gen 4 capture probability in [0.0, 1.0]."""
    if ball_mult >= 255.0:
        return 1.0
    mhp = max(1, int(max_hp))
    chp = max(1, min(mhp, int(hp)))
    status_mult = _status_catch_multiplier(status)

    a = int((((3 * mhp - 2 * chp) * max(1, int(catch_rate)) * ball_mult) / (3 * mhp)) * status_mult)
    if a >= 255:
        return 1.0
    a = max(1, a)
    b = int(1048560 / max(1, int(math.sqrt(max(1, int(math.sqrt(16711680 / a)))))))
    prob = (b / 65536.0) ** 4
    return round(min(1.0, max(0.0, prob)), 4)


def recommend_pokeball(
    opponent: dict[str, Any],
    bag: dict[str, list[dict[str, Any]]],
    *,
    turn_num: int = 1,
    in_cave: bool = False,
    is_night: bool = False,
    already_caught: bool = False,
    bst: int = 300,
) -> dict[str, Any]:
    """Evaluate all Poké Balls in Bag and pick the most cost-effective ball."""
    balls = [b for b in (bag.get("pokeballs") or []) if int(b.get("qty", 0)) > 0]
    if not balls:
        return {"best_ball": None, "best_prob_pct": 0.0, "options": []}

    opp_hp = int(opponent.get("hp", 1) or 1)
    opp_max_hp = max(1, int(opponent.get("max_hp", opp_hp) or opp_hp))
    opp_lvl = int(opponent.get("level", 5) or 5)
    opp_types = list(opponent.get("types") or [])
    opp_status = str(opponent.get("status") or "OK")
    species = str(opponent.get("species") or "")
    catch_rate = estimate_species_catch_rate(species, bst=bst)

    options: list[dict[str, Any]] = []
    for entry in balls:
        bname = str(entry.get("name") or "")
        qty = int(entry.get("qty", 0))
        mult = get_ball_multiplier(
            bname,
            opp_types=opp_types,
            opp_level=opp_lvl,
            turn_num=turn_num,
            in_cave=in_cave,
            is_night=is_night,
            already_caught=already_caught,
        )
        prob = calculate_catch_probability(
            hp=opp_hp,
            max_hp=opp_max_hp,
            catch_rate=catch_rate,
            ball_mult=mult,
            status=opp_status,
        )
        options.append({
            "ball_name": bname,
            "qty": qty,
            "multiplier": mult,
            "catch_prob_pct": round(prob * 100.0, 1),
            "cost_rank": _BALL_BASE_COST_ORDER.get(bname.lower(), 10),
        })

    # Never auto-recommend Master Ball unless it is the only ball or catch_rate <= 5 (box/roaming legendary)
    non_master = [o for o in options if "master" not in o["ball_name"].lower()]
    pool = non_master if (non_master and catch_rate > 5) else options

    # If a cheap ball already gives >= 75% chance, prefer the cheapest one that achieves >= 75%
    high_odds = [o for o in pool if o["catch_prob_pct"] >= 75.0]
    if high_odds:
        high_odds.sort(key=lambda o: (o["cost_rank"], -o["catch_prob_pct"]))
        best = high_odds[0]
    else:
        pool_sorted = sorted(pool, key=lambda o: (-o["catch_prob_pct"], o["cost_rank"]))
        best = pool_sorted[0]

    options.sort(key=lambda o: (-o["catch_prob_pct"], o["cost_rank"]))
    return {
        "best_ball": best["ball_name"],
        "best_prob_pct": best["catch_prob_pct"],
        "catch_rate": catch_rate,
        "options": options,
    }


class TeamArchitect:
    """Evaluates wild Pokémon catch value (Pillar vs HM Utility vs Skip) & team gaps."""

    def __init__(self, library: Any | None = None) -> None:
        self.library = library

    def _species_info(self, name_or_id: str | int) -> dict[str, Any] | None:
        if self.library is None:
            return None
        return self.library.get_pokemon(name_or_id)

    def _bst(self, info: dict[str, Any] | None) -> int:
        if not info or not isinstance(info.get("base_stats"), dict):
            return 300
        return sum(int(v) for v in info["base_stats"].values())

    def evaluate_wild_catch_value(self, state: Any, turn_num: int = 1) -> dict[str, Any]:
        """Evaluate whether the active wild opponent should be caught as a team pillar, HM utility, or skipped."""
        battle = getattr(state, "battle", None) or {}
        opp = battle.get("opponent")
        if not battle.get("active") or not opp:
            return {"active": False, "verdict": "NONE"}

        species = str(opp.get("species") or f"Species#{opp.get('species_id', '?')}")
        sp_info = self._species_info(opp.get("species_id") or species)
        base_bst = self._bst(sp_info)

        final_name = FINAL_EVOLUTIONS.get(species.lower(), species)
        final_info = self._species_info(final_name) or sp_info
        final_bst = self._bst(final_info)
        final_types = list((final_info or {}).get("types") or opp.get("types") or [])

        pokedex = getattr(state, "pokedex", None) or {}
        caught_species = {str(s).lower() for s in (pokedex.get("caught_species") or [])}
        already_caught = species.lower() in caught_species or final_name.lower() in caught_species

        party = getattr(state, "party", None) or []
        party_types: set[str] = set()
        for mon in party:
            for t in (mon.get("types") or []):
                party_types.add(str(t))

        badges = len((getattr(state, "overworld", None) or {}).get("badges") or [])
        upcoming_bosses = SINNOH_BOSS_TYPES[min(badges, len(SINNOH_BOSS_TYPES) - 1) : min(badges + 3, len(SINNOH_BOSS_TYPES))]

        # Check how many upcoming bosses our final evolution threatens offensively
        boss_coverage_hits = 0
        if self.library is not None and final_types:
            for btypes in upcoming_bosses:
                for atk_t in final_types:
                    try:
                        if self.library.type_effectiveness(atk_t, btypes)["multiplier"] >= 2.0:
                            boss_coverage_hits += 1
                            break
                    except Exception:
                        pass

        is_hm_util = species.lower() in HM_UTILITY_SPECIES or final_name.lower() in HM_UTILITY_SPECIES
        new_types = [t for t in final_types if t not in party_types]
        dup_penalty = 15 if (final_types and not new_types) else 0
        vacancy_bonus = 20 if len(party) < 6 else 0

        score = 0.0
        if final_bst >= 520:
            score += 50.0
        elif final_bst >= 470:
            score += 40.0
        elif final_bst >= 410:
            score += 25.0
        else:
            score += 10.0

        score += min(25.0, boss_coverage_hits * 12.5)
        score += 12.0 if new_types else 0.0
        score += vacancy_bonus
        score -= dup_penalty
        if already_caught:
            score -= 35.0
        if is_hm_util and len(party) < 6 and not already_caught:
            score = max(score, 62.0)

        score = round(max(0.0, min(100.0, score)), 1)
        if already_caught and final_bst < 520:
            verdict = "SKIP"
        elif final_bst >= 470 and score >= 65.0:
            verdict = "PILLAR"
        elif is_hm_util and len(party) < 6 and not already_caught:
            verdict = "HM_UTILITY"
        elif len(party) < 6 and score >= 50.0:
            verdict = "FILLER"
        else:
            verdict = "SKIP"

        map_name = str((getattr(state, "overworld", None) or {}).get("map_name") or "").lower()
        in_cave = any(k in map_name for k in ("gate", "mine", "cave", "path", "coronet", "tunnel", "ironworks"))
        bag = getattr(state, "bag", None) or {}
        ball_rec = recommend_pokeball(
            opp,
            bag,
            turn_num=turn_num,
            in_cave=in_cave,
            already_caught=already_caught,
            bst=base_bst,
        )

        opp_hp = int(opp.get("hp", 1) or 1)
        opp_max_hp = max(1, int(opp.get("max_hp", opp_hp) or opp_hp))
        opp_hp_pct = round((opp_hp * 100.0) / opp_max_hp, 1)
        weaken_first = bool(opp_hp_pct > 55.0 and ball_rec["best_prob_pct"] < 55.0)

        reasons: list[str] = [f"Final={final_name} (BST {final_bst})"]
        if new_types:
            reasons.append(f"adds {'/'.join(new_types)} type")
        if boss_coverage_hits > 0:
            reasons.append(f"hits {boss_coverage_hits} upcoming boss(es) SE")
        if is_hm_util:
            reasons.append("strong HM utility")
        if already_caught:
            reasons.append("species already caught")

        return {
            "active": True,
            "species": species,
            "final_evolution": final_name,
            "final_bst": final_bst,
            "final_types": final_types,
            "already_caught": already_caught,
            "verdict": verdict,
            "score": score,
            "recommended_ball": ball_rec["best_ball"],
            "best_catch_prob_pct": ball_rec["best_prob_pct"],
            "ball_options": ball_rec["options"],
            "weaken_first": weaken_first,
            "rationale": ", ".join(reasons),
        }

    def format_catch_prompt_block(self, state: Any, turn_num: int = 1) -> str:
        ev = self.evaluate_wild_catch_value(state, turn_num=turn_num)
        if not ev.get("active"):
            return ""
        ball_s = (
            f"{ev['recommended_ball']} ({ev['best_catch_prob_pct']}% chance)"
            if ev.get("recommended_ball")
            else "No Poké Balls in Bag"
        )
        advice = (
            "Weaken HP / apply status first, then throw_pokeball"
            if ev["weaken_first"] and ev["verdict"] != "SKIP"
            else ("Call throw_pokeball now" if ev["verdict"] != "SKIP" and ev.get("recommended_ball") else "Defeat or Flee (skip catching)")
        )
        return (
            "## Wild Catch & Team Value\n"
            f"- Species: {ev['species']} -> {ev['final_evolution']} (BST {ev['final_bst']}, {'/'.join(ev['final_types']) or '?'}) | "
            f"Verdict: **{ev['verdict']}** (score {ev['score']}/100)\n"
            f"- Why: {ev['rationale']}\n"
            f"- Best Ball: {ball_s} | Advice: {advice}"
        )
