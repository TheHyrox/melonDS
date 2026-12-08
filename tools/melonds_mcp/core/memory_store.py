#!/usr/bin/env python3
"""
Persistent SQLite + Markdown memory store for the autonomous Pokémon Pearl agent.

Stores:
- Short-term scratchpad (current goal, sub-goal, last 10 actions)
- Long-term knowledge base (discovered facts, map notes, type/strategy lessons)
- Episodic reflections (Reflexion loop summaries)
- Visited & blocked tiles (for progress scoring and A* navigation)
- Turn trajectory log (reviewed during periodic/blackout reflections)
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _is_generic_platitude(lesson: str) -> bool:
    """Return True if a reflection lesson is a vague platitude without concrete coords/actions."""
    low = lesson.lower()
    platitudes = (
        "route planning is unreliable",
        "warp triggers are highly inconsistent",
        "warp triggers are highly sensitive",
        "warp triggering requires precise positioning",
        "warp trigger frequency",
        "visual confirmation is crucial",
        "assessing the environment is crucial",
        "detailed environment analysis is crucial",
        "persistence doesn't always translate",
        "persistent movement isn't always effective",
        "persistent movement commands require",
        "persistent blocking obstacles necessitate",
        "persistent failure with a single movement",
        "simple movement commands",
        "fine-tune navigation parameters",
        "the goal update process",
        "prioritize landmark recognition",
        "initial navigation is proving difficult",
        "explore npc interactions",
        "the game's navigation logic prioritizes",
        "strategic movement: don't just move",
        "utilizing the pokémon center",
        "movement commands can fail due to",
    )
    if any(p in low for p in platitudes):
        return True
    # Reject vague navigation/warp/movement advice that lacks any concrete coordinate, map, NPC, or tool anchor.
    vague_nav_terms = (
        "navigation", "movement", "route", "warp", "obstacle", "environment",
        "visual", "landmark", "persistence", "persistent", "strategic", "parameter",
    )
    has_concrete_anchor = bool(
        re.search(r"\(\s*\d+\s*,\s*\d+\s*\)", lesson)
        or re.search(r"\bmap\s*#?\d+\b", low)
        or re.search(r"\bnpc\s*#\d+\b", low)
        or re.search(r"\b(?:enter_warp|navigate_to|tap_screen|press_sequence)\s*\(", low)
    )
    if any(t in low for t in vague_nav_terms) and not has_concrete_anchor:
        return True
    return False


GLOBAL_COORD_MIN = 64  # Indoor maps use small local coords; outdoor maps use world-matrix coords (>= 64).


def is_global_coord(x: Any, y: Any) -> bool:
    try:
        return int(x) >= GLOBAL_COORD_MIN or int(y) >= GLOBAL_COORD_MIN
    except (TypeError, ValueError):
        return False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    """SQLite-backed persistent memory with Markdown knowledge-base export."""

    def __init__(
        self,
        db_path: str | Path,
        markdown_export_path: str | Path | None = None,
        worker_id: str = "default",
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.worker_id = worker_id.strip() or "default"
        self.markdown_export_path = (
            Path(markdown_export_path)
            if markdown_export_path is not None
            else self.db_path.with_name("knowledge_base.md")
        )
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=15000")
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            pass
        self._init_schema()

    def _table_has_column(self, table: str, col: str) -> bool:
        cols = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}
        return col in cols

    def _init_schema(self) -> None:
        # Migrate legacy single-worker tables if present
        for tbl in ("scratchpad", "visited_tiles", "turns"):
            exists = self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
            ).fetchone()
            if exists and not self._table_has_column(tbl, "worker_id"):
                self.conn.execute(f"DROP TABLE {tbl}")

        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS scratchpad (
                worker_id TEXT PRIMARY KEY,
                current_goal TEXT NOT NULL,
                sub_goal TEXT NOT NULL,
                last_actions_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                fact TEXT NOT NULL,
                map_id INTEGER,
                source TEXT NOT NULL DEFAULT 'agent',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reflections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                turn INTEGER NOT NULL,
                trigger TEXT NOT NULL,
                summary TEXT NOT NULL,
                lessons_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS visited_tiles (
                worker_id TEXT NOT NULL,
                map_id INTEGER NOT NULL,
                x INTEGER NOT NULL,
                y INTEGER NOT NULL,
                first_seen_turn INTEGER NOT NULL,
                visit_count INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (worker_id, map_id, x, y)
            );

            CREATE TABLE IF NOT EXISTS blocked_tiles (
                map_id INTEGER NOT NULL,
                x INTEGER NOT NULL,
                y INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (map_id, x, y)
            );

            CREATE TABLE IF NOT EXISTS blocked_edges (
                map_id INTEGER NOT NULL,
                x INTEGER NOT NULL,
                y INTEGER NOT NULL,
                direction TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (map_id, x, y, direction)
            );

            CREATE TABLE IF NOT EXISTS turns (
                worker_id TEXT NOT NULL,
                turn INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                map_id INTEGER,
                x INTEGER,
                y INTEGER,
                ui_state TEXT NOT NULL,
                progress_score REAL NOT NULL,
                action_name TEXT NOT NULL,
                action_args_json TEXT NOT NULL,
                outcome TEXT NOT NULL,
                PRIMARY KEY (worker_id, turn)
            );

            CREATE TABLE IF NOT EXISTS dialogues (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                worker_id TEXT NOT NULL,
                turn INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                created_at TEXT NOT NULL,
                map_id INTEGER,
                map_name TEXT NOT NULL,
                x INTEGER,
                y INTEGER,
                speaker TEXT NOT NULL,
                text TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS failed_actions (
                worker_id TEXT NOT NULL,
                action_name TEXT NOT NULL,
                target_key TEXT NOT NULL,
                reason TEXT NOT NULL,
                expires_turn INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (worker_id, action_name, target_key)
            );
            """
        )
        now = _utc_now()
        self.conn.execute(
            """
            INSERT OR IGNORE INTO scratchpad (worker_id, current_goal, sub_goal, last_actions_json, updated_at)
            VALUES (?, ?, ?, '[]', ?)
            """,
            (self.worker_id, "Progress through Pokémon Pearl", "Explore current area and advance story", now),
        )
        turn_migrations = (
            ("prompt_text", "TEXT NOT NULL DEFAULT ''"),
            ("assistant_thought", "TEXT NOT NULL DEFAULT ''"),
            ("tool_calls_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("score_delta", "REAL NOT NULL DEFAULT 0.0"),
            ("model_name", "TEXT NOT NULL DEFAULT ''"),
            ("profile_id", "TEXT NOT NULL DEFAULT ''"),
        )
        for col_name, col_def in turn_migrations:
            if not self._table_has_column("turns", col_name):
                self.conn.execute(f"ALTER TABLE turns ADD COLUMN {col_name} {col_def}")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # --- Short-Term Scratchpad ---

    def get_scratchpad(self) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT current_goal, sub_goal, last_actions_json, updated_at FROM scratchpad WHERE worker_id = ?",
            (self.worker_id,),
        ).fetchone()
        return {
            "worker_id": self.worker_id,
            "current_goal": row["current_goal"],
            "sub_goal": row["sub_goal"],
            "last_actions": json.loads(row["last_actions_json"]),
            "updated_at": row["updated_at"],
        }

    def update_goal(self, current_goal: str | None = None, sub_goal: str | None = None) -> dict[str, Any]:
        cur = self.get_scratchpad()
        new_goal = current_goal.strip() if current_goal else cur["current_goal"]
        new_sub = sub_goal.strip() if sub_goal else cur["sub_goal"]
        self.conn.execute(
            "UPDATE scratchpad SET current_goal = ?, sub_goal = ?, updated_at = ? WHERE worker_id = ?",
            (new_goal, new_sub, _utc_now(), self.worker_id),
        )
        self.conn.commit()
        return self.get_scratchpad()

    def record_action(self, turn: int, action: str, args: dict[str, Any], outcome: str) -> None:
        cur = self.get_scratchpad()
        actions: list[dict[str, Any]] = cur["last_actions"]
        actions.append({
            "turn": turn,
            "action": action,
            "args": args,
            "outcome": outcome[:200],
        })
        actions = actions[-10:]
        self.conn.execute(
            "UPDATE scratchpad SET last_actions_json = ?, updated_at = ? WHERE worker_id = ?",
            (json.dumps(actions, separators=(",", ":")), _utc_now(), self.worker_id),
        )
        self.conn.commit()

    def record_failed_action(
        self,
        action_name: str,
        target_key: str,
        reason: str,
        expires_turn: int,
    ) -> None:
        """Persist a temporary failed-action blacklist entry in SQLite."""
        self.conn.execute(
            """
            INSERT OR REPLACE INTO failed_actions
                (worker_id, action_name, target_key, reason, expires_turn, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                self.worker_id,
                str(action_name).strip(),
                str(target_key).strip().lower(),
                str(reason)[:200],
                int(expires_turn),
                _utc_now(),
            ),
        )
        self.conn.commit()

    def get_active_failed_actions(self, current_turn: int) -> list[dict[str, Any]]:
        """Prune expired blacklists and return active failed-action entries for this worker."""
        self.conn.execute(
            "DELETE FROM failed_actions WHERE worker_id = ? AND expires_turn <= ?",
            (self.worker_id, int(current_turn)),
        )
        self.conn.commit()
        rows = self.conn.execute(
            """
            SELECT action_name, target_key, reason, expires_turn
            FROM failed_actions
            WHERE worker_id = ?
            ORDER BY expires_turn DESC
            """,
            (self.worker_id,),
        ).fetchall()
        return [
            {
                "action_name": str(r["action_name"]),
                "target_key": str(r["target_key"]),
                "reason": str(r["reason"]),
                "expires_turn": int(r["expires_turn"]),
            }
            for r in rows
        ]

    def clear_failed_action(self, action_name: str, target_key: str | None = None) -> None:
        """Clear a persisted failed-action blacklist entry."""
        if target_key is None:
            self.conn.execute(
                "DELETE FROM failed_actions WHERE worker_id = ? AND action_name = ?",
                (self.worker_id, str(action_name).strip()),
            )
        else:
            self.conn.execute(
                "DELETE FROM failed_actions WHERE worker_id = ? AND action_name = ? AND target_key = ?",
                (self.worker_id, str(action_name).strip(), str(target_key).strip().lower()),
            )
        self.conn.commit()

    def add_verified_fact(
        self,
        topic: str,
        fact: str,
        map_id: int | None = None,
        source: str = "verified",
    ) -> int:
        """Persist a verified world fact, rejecting platitudes or noisy chat snippets."""
        fact_clean = fact.strip()
        if not fact_clean or len(fact_clean) > 280:
            return 0
        if _is_generic_platitude(fact_clean):
            return 0
        return self.add_knowledge(topic=topic, fact=fact_clean, map_id=map_id, source=source)

    # --- Long-Term Knowledge Base ---

    def add_knowledge(
        self,
        topic: str,
        fact: str,
        map_id: int | None = None,
        source: str = "agent",
    ) -> int:
        topic_clean = topic.strip() or "general"
        fact_clean = fact.strip()
        if not fact_clean:
            raise ValueError("Knowledge fact cannot be empty")
        if topic_clean.lower() == "reflection" and _is_generic_platitude(fact_clean):
            return 0
        now = _utc_now()
        existing = self.conn.execute(
            "SELECT id FROM knowledge WHERE LOWER(topic) = LOWER(?) AND LOWER(fact) = LOWER(?)",
            (topic_clean, fact_clean),
        ).fetchone()
        if existing:
            self.conn.execute(
                "UPDATE knowledge SET map_id = COALESCE(?, map_id), source = ?, updated_at = ? WHERE id = ?",
                (map_id, source, now, existing["id"]),
            )
            self.conn.commit()
            return int(existing["id"])

        cur = self.conn.execute(
            """
            INSERT INTO knowledge (topic, fact, map_id, source, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (topic_clean, fact_clean, map_id, source, now, now),
        )
        # Cap reflection entries per map_id to the 3 most recent so generic lessons don't crowd out warp/story facts.
        if topic_clean.lower() == "reflection":
            if map_id is not None:
                self.conn.execute(
                    """
                    DELETE FROM knowledge
                    WHERE LOWER(topic) = 'reflection' AND map_id = ?
                      AND id NOT IN (
                          SELECT id FROM knowledge
                          WHERE LOWER(topic) = 'reflection' AND map_id = ?
                          ORDER BY id DESC LIMIT 3
                      )
                    """,
                    (map_id, map_id),
                )
            else:
                self.conn.execute(
                    """
                    DELETE FROM knowledge
                    WHERE LOWER(topic) = 'reflection' AND map_id IS NULL
                      AND id NOT IN (
                          SELECT id FROM knowledge
                          WHERE LOWER(topic) = 'reflection' AND map_id IS NULL
                          ORDER BY id DESC LIMIT 3
                      )
                    """
                )
        self.conn.commit()
        return int(cur.lastrowid)

    def search_knowledge(
        self,
        query: str,
        map_id: int | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        tokens = [t.lower() for t in query.strip().split() if t]
        rows = self.conn.execute(
            "SELECT id, topic, fact, map_id, source, updated_at FROM knowledge ORDER BY id DESC"
        ).fetchall()
        scored: list[tuple[int, dict[str, Any]]] = []
        for r in rows:
            haystack = f"{r['topic']} {r['fact']}".lower()
            score = 0
            if not tokens:
                score = 1
            else:
                for tok in tokens:
                    if tok in haystack:
                        score += 2
                    if tok in r["topic"].lower():
                        score += 1
            if score == 0:
                continue
            if map_id is not None and r["map_id"] == map_id:
                score += 2
            scored.append((score, dict(r)))
        scored.sort(key=lambda item: (-item[0], -item[1]["id"]))
        return [item[1] for item in scored[:limit]]

    def get_relevant_knowledge(self, map_id: int | None = None, limit: int = 8) -> list[dict[str, Any]]:
        fetch_limit = max(limit * 3, limit + 10)
        if map_id is not None:
            rows = self.conn.execute(
                """
                SELECT id, topic, fact, map_id, source, updated_at
                FROM knowledge
                ORDER BY
                    CASE WHEN topic IN ('warp', 'story', 'battle') THEN 0 ELSE 1 END,
                    CASE WHEN map_id = ? THEN 0 ELSE 1 END,
                    id DESC
                LIMIT ?
                """,
                (map_id, fetch_limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT id, topic, fact, map_id, source, updated_at
                FROM knowledge
                ORDER BY CASE WHEN topic IN ('warp', 'story', 'battle') THEN 0 ELSE 1 END, id DESC
                LIMIT ?
                """,
                (fetch_limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if str(d.get("topic", "")).lower() == "reflection" and _is_generic_platitude(str(d.get("fact", ""))):
                continue
            out.append(d)
            if len(out) >= limit:
                break
        return out

    # --- Episodic Reflections ---

    def add_reflection(self, turn: int, trigger: str, summary: str, lessons: list[str]) -> int:
        clean_lessons = [l.strip() for l in lessons if l and l.strip()]
        cur = self.conn.execute(
            """
            INSERT INTO reflections (turn, trigger, summary, lessons_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (turn, trigger, summary.strip(), json.dumps(clean_lessons), _utc_now()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def get_recent_reflections(self, limit: int = 3, actionable_only: bool = False) -> list[dict[str, Any]]:
        fetch_limit = limit * 5 if actionable_only else limit
        rows = self.conn.execute(
            "SELECT id, turn, trigger, summary, lessons_json, created_at FROM reflections ORDER BY id DESC LIMIT ?",
            (fetch_limit,),
        ).fetchall()
        out = []
        for r in rows:
            lessons = json.loads(r["lessons_json"])
            if actionable_only:
                lessons = [l for l in lessons if not _is_generic_platitude(l)]
                if not lessons:
                    continue
            out.append({
                "id": r["id"],
                "turn": r["turn"],
                "trigger": r["trigger"],
                "summary": r["summary"],
                "lessons": lessons,
                "created_at": r["created_at"],
            })
            if len(out) >= limit:
                break
        return out

    # --- Spatial & Turn Trajectory Tracking ---

    def record_visited_tile(self, map_id: int, x: int, y: int, turn: int) -> bool:
        """Record a visited tile. Returns True if this is the first time visiting it."""
        existing = self.conn.execute(
            "SELECT visit_count FROM visited_tiles WHERE worker_id = ? AND map_id = ? AND x = ? AND y = ?",
            (self.worker_id, map_id, x, y),
        ).fetchone()
        if existing:
            self.conn.execute(
                "UPDATE visited_tiles SET visit_count = visit_count + 1 WHERE worker_id = ? AND map_id = ? AND x = ? AND y = ?",
                (self.worker_id, map_id, x, y),
            )
            self.conn.commit()
            return False
        self.conn.execute(
            "INSERT INTO visited_tiles (worker_id, map_id, x, y, first_seen_turn, visit_count) VALUES (?, ?, ?, ?, ?, 1)",
            (self.worker_id, map_id, x, y, turn),
        )
        self.conn.commit()
        return True

    def get_visited_stats(self) -> dict[str, int]:
        row = self.conn.execute(
            "SELECT COUNT(*) AS tiles, COUNT(DISTINCT map_id) AS maps FROM visited_tiles WHERE worker_id = ?",
            (self.worker_id,),
        ).fetchone()
        return {"unique_tiles": int(row["tiles"]), "unique_maps": int(row["maps"])}

    def get_visited_tiles_per_map(self) -> dict[int, int]:
        rows = self.conn.execute(
            "SELECT map_id, COUNT(*) AS cnt FROM visited_tiles WHERE worker_id = ? GROUP BY map_id",
            (self.worker_id,),
        ).fetchall()
        return {int(r["map_id"]): int(r["cnt"]) for r in rows}

    def get_visited_tiles(self, map_id: int) -> set[tuple[int, int]]:
        rows = self.conn.execute(
            "SELECT x, y FROM visited_tiles WHERE worker_id = ? AND map_id = ?",
            (self.worker_id, map_id),
        ).fetchall()
        return {(int(r["x"]), int(r["y"])) for r in rows}

    def get_swarm_visited_tiles(self, map_id: int) -> set[tuple[int, int]]:
        """Return union of visited tiles on `map_id` across all workers in the shared DB."""
        rows = self.conn.execute(
            "SELECT DISTINCT x, y FROM visited_tiles WHERE map_id = ?",
            (map_id,),
        ).fetchall()
        return {(int(r["x"]), int(r["y"])) for r in rows}

    def get_visited_maps(self) -> set[int]:
        rows = self.conn.execute(
            "SELECT DISTINCT map_id FROM visited_tiles WHERE worker_id = ?",
            (self.worker_id,),
        ).fetchall()
        return {int(r["map_id"]) for r in rows}

    def mark_blocked_tile(self, map_id: int, x: int, y: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO blocked_tiles (map_id, x, y, updated_at) VALUES (?, ?, ?, ?)",
            (map_id, x, y, _utc_now()),
        )
        self.conn.commit()

    def unmark_blocked_tile(self, map_id: int, x: int, y: int) -> None:
        if is_global_coord(x, y):
            # Outdoor maps share one world coordinate space: a walkable tile is walkable under every map id.
            self.conn.execute("DELETE FROM blocked_tiles WHERE x = ? AND y = ?", (x, y))
        else:
            self.conn.execute(
                "DELETE FROM blocked_tiles WHERE map_id = ? AND x = ? AND y = ?",
                (map_id, x, y),
            )
        self.conn.commit()

    def get_blocked_tiles(self, map_id: int) -> set[tuple[int, int]]:
        rows = self.conn.execute(
            "SELECT x, y FROM blocked_tiles WHERE map_id = ?",
            (map_id,),
        ).fetchall()
        return {(int(r["x"]), int(r["y"])) for r in rows}

    def mark_blocked_edge(self, map_id: int, x: int, y: int, direction: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO blocked_edges (map_id, x, y, direction, updated_at) VALUES (?, ?, ?, ?, ?)",
            (map_id, x, y, direction, _utc_now()),
        )
        self.conn.commit()

    def unmark_blocked_edge(self, map_id: int, x: int, y: int, direction: str) -> None:
        if is_global_coord(x, y):
            self.conn.execute(
                "DELETE FROM blocked_edges WHERE x = ? AND y = ? AND direction = ?",
                (x, y, direction),
            )
        else:
            self.conn.execute(
                "DELETE FROM blocked_edges WHERE map_id = ? AND x = ? AND y = ? AND direction = ?",
                (map_id, x, y, direction),
            )
        self.conn.commit()

    def get_blocked_edges(self, map_id: int, x: int | None = None, y: int | None = None) -> set[tuple[int, int, str]]:
        if x is not None and y is not None and is_global_coord(x, y):
            rows = self.conn.execute(
                f"SELECT DISTINCT x, y, direction FROM blocked_edges WHERE (x >= {GLOBAL_COORD_MIN} OR y >= {GLOBAL_COORD_MIN})"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT x, y, direction FROM blocked_edges WHERE map_id = ?",
                (map_id,),
            ).fetchall()
        return {(int(r["x"]), int(r["y"]), str(r["direction"])) for r in rows}

    # --- Outdoor (seamless overworld) helpers -------------------------------------------------
    # Sinnoh outdoor maps (towns/routes) report world-matrix coordinates (e.g. Route 201 ~ (100, 850)),
    # and walking across an invisible border just changes map_id while x/y stay continuous. Tiles must
    # therefore be pooled across outdoor map ids, otherwise a tile visited under Lake Verity (334) looks
    # unexplored from Route 201 (342) and explorers ping-pong across the border forever.

    def get_outdoor_visited_tiles(self, swarm: bool = True) -> set[tuple[int, int]]:
        """Visited tiles with world coordinates, pooled across all outdoor map ids."""
        sql = f"SELECT DISTINCT x, y FROM visited_tiles WHERE (x >= {GLOBAL_COORD_MIN} OR y >= {GLOBAL_COORD_MIN})"
        params: tuple[Any, ...] = ()
        if not swarm:
            sql += " AND worker_id = ?"
            params = (self.worker_id,)
        return {(int(r["x"]), int(r["y"])) for r in self.conn.execute(sql, params).fetchall()}

    def get_outdoor_blocked_tiles(self) -> set[tuple[int, int]]:
        rows = self.conn.execute(
            f"SELECT DISTINCT x, y FROM blocked_tiles WHERE (x >= {GLOBAL_COORD_MIN} OR y >= {GLOBAL_COORD_MIN})"
        ).fetchall()
        return {(int(r["x"]), int(r["y"])) for r in rows}

    def get_exploration_tiles(
        self, map_id: int, x: int, y: int, swarm: bool = False
    ) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        """Return (visited, blocked) for frontier search, pooling outdoor maps when at world coordinates."""
        if swarm:
            visited = self.get_swarm_visited_tiles(map_id)
        else:
            visited = self.get_visited_tiles(map_id)
        blocked = self.get_blocked_tiles(map_id)
        if is_global_coord(x, y):
            visited |= self.get_outdoor_visited_tiles(swarm=swarm)
            blocked |= self.get_outdoor_blocked_tiles()
        return visited, blocked

    def record_turn(
        self,
        turn: int,
        map_id: int | None,
        x: int | None,
        y: int | None,
        ui_state: str,
        progress_score: float,
        action_name: str,
        action_args: dict[str, Any],
        outcome: str,
        *,
        prompt_text: str = "",
        assistant_thought: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        score_delta: float = 0.0,
        model_name: str = "",
        profile_id: str = "",
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO turns
            (worker_id, turn, timestamp, map_id, x, y, ui_state, progress_score, action_name, action_args_json, outcome,
             prompt_text, assistant_thought, tool_calls_json, score_delta, model_name, profile_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.worker_id,
                turn,
                time.time(),
                map_id,
                x,
                y,
                ui_state,
                progress_score,
                action_name,
                json.dumps(action_args, separators=(",", ":")),
                outcome[:400],
                prompt_text,
                assistant_thought[:1500],
                json.dumps(tool_calls or [], separators=(",", ":")),
                float(score_delta),
                model_name,
                profile_id,
            ),
        )
        self.conn.commit()

    def get_recent_turns(self, limit: int = 25) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT turn, map_id, x, y, ui_state, progress_score, action_name, action_args_json, outcome
            FROM turns WHERE worker_id = ? ORDER BY turn DESC LIMIT ?
            """,
            (self.worker_id, limit),
        ).fetchall()
        out = [dict(r) for r in reversed(rows)]
        for row in out:
            row["action_args"] = json.loads(row.pop("action_args_json"))
        return out

    # --- Dialogue Timeline & NPC Log ---

    def record_dialogue(
        self,
        *,
        turn: int,
        map_id: int | None,
        map_name: str,
        x: int | None,
        y: int | None,
        speaker: str,
        text: str,
    ) -> int | None:
        clean = text.strip()
        if not clean:
            return None
        last = self.conn.execute(
            "SELECT id, text FROM dialogues WHERE worker_id = ? ORDER BY id DESC LIMIT 1",
            (self.worker_id,),
        ).fetchone()
        if last and last["text"] == clean:
            return int(last["id"])
        cur = self.conn.execute(
            """
            INSERT INTO dialogues (worker_id, turn, timestamp, created_at, map_id, map_name, x, y, speaker, text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (self.worker_id, turn, time.time(), _utc_now(), map_id, map_name, x, y, speaker, clean),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def get_dialogues(self, limit: int = 100, worker_only: bool = False) -> list[dict[str, Any]]:
        if worker_only:
            rows = self.conn.execute(
                "SELECT * FROM dialogues WHERE worker_id = ? ORDER BY id DESC LIMIT ?",
                (self.worker_id, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM dialogues ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dialogue_count(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM dialogues WHERE worker_id = ?",
            (self.worker_id,),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    # --- Markdown Snapshot ---

    def export_markdown(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.markdown_export_path
        target.parent.mkdir(parents=True, exist_ok=True)

        pad = self.get_scratchpad()
        stats = self.get_visited_stats()
        facts = self.conn.execute(
            "SELECT id, topic, fact, map_id, source FROM knowledge ORDER BY id DESC LIMIT 100"
        ).fetchall()
        reflections = self.get_recent_reflections(limit=10)

        lines = [
            "# Pokémon Pearl Agent Knowledge Base",
            "",
            f"- **Current Goal:** {pad['current_goal']}",
            f"- **Immediate Sub-Goal:** {pad['sub_goal']}",
            f"- **Exploration:** {stats['unique_tiles']} unique tiles across {stats['unique_maps']} maps",
            "",
            "## Long-Term Knowledge",
        ]
        if facts:
            for f in facts:
                map_tag = f" (Map {f['map_id']})" if f["map_id"] is not None else ""
                lines.append(f"- **[{f['topic']}]**{map_tag}: {f['fact']}")
        else:
            lines.append("- _(none yet)_")

        lines.extend(["", "## Recent Reflections"])
        if reflections:
            for r in reflections:
                lines.append(f"### Turn {r['turn']} ({r['trigger']})")
                lines.append(r["summary"])
                for lesson in r["lessons"]:
                    lines.append(f"- {lesson}")
                lines.append("")
        else:
            lines.append("- _(none yet)_")

        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target
