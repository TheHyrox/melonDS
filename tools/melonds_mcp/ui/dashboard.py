#!/usr/bin/env python3
"""
Recapitulative HTML Dashboard for the Pokémon Pearl Autonomous Agent & Swarm.

Reads the shared SQLite MemoryStore (`agent_memory.sqlite`) and generates a
self-contained HTML report with:
- Global & per-worker statistics (goals, scores, turns, explored maps/tiles)
- SVG Progress Score chart over turns per worker
- Per-map spatial SVG grids (visited tiles per worker + learned blocked walls + map facts)
- Long-term Knowledge Base, Episodic Reflections, and Journey Timeline
"""

from __future__ import annotations

import argparse
import html
import json
import signal
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from library import GameLibrary

WORKER_COLORS = (
    "#38bdf8",  # sky
    "#4ade80",  # green
    "#fb923c",  # orange
    "#c084fc",  # purple
    "#f472b6",  # pink
    "#facc15",  # yellow
)


def _fetch_dashboard_data(db_path: Path, lib: GameLibrary) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        scratchpads = [dict(r) for r in conn.execute("SELECT * FROM scratchpad ORDER BY worker_id").fetchall()]
        knowledge = [dict(r) for r in conn.execute("SELECT * FROM knowledge ORDER BY id DESC").fetchall()]
        reflections = [dict(r) for r in conn.execute("SELECT * FROM reflections ORDER BY id DESC").fetchall()]

        visited_rows = conn.execute(
            "SELECT worker_id, map_id, x, y, visit_count FROM visited_tiles"
        ).fetchall()
        blocked_rows = conn.execute(
            "SELECT map_id, x, y FROM blocked_tiles"
        ).fetchall()
        turn_rows = conn.execute(
            "SELECT worker_id, turn, timestamp, map_id, x, y, ui_state, progress_score, action_name, outcome "
            "FROM turns ORDER BY timestamp DESC, turn DESC"
        ).fetchall()
        has_dialogues = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='dialogues'"
        ).fetchone()
        dialogue_rows = (
            [dict(r) for r in conn.execute("SELECT * FROM dialogues ORDER BY id DESC LIMIT 100").fetchall()]
            if has_dialogues
            else []
        )
    finally:
        conn.close()

    # Aggregate per-worker stats
    worker_ids = sorted(
        {r["worker_id"] for r in scratchpads}
        | {r["worker_id"] for r in visited_rows}
        | {r["worker_id"] for r in turn_rows}
    )
    worker_color = {wid: WORKER_COLORS[i % len(WORKER_COLORS)] for i, wid in enumerate(worker_ids)}

    visited_by_worker_map: dict[str, dict[int, set[tuple[int, int]]]] = defaultdict(lambda: defaultdict(set))
    visited_by_map_all: dict[int, dict[tuple[int, int], list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in visited_rows:
        wid = r["worker_id"]
        mid = int(r["map_id"])
        pos = (int(r["x"]), int(r["y"]))
        visited_by_worker_map[wid][mid].add(pos)
        visited_by_map_all[mid][pos].append(wid)

    blocked_by_map: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for r in blocked_rows:
        blocked_by_map[int(r["map_id"])].add((int(r["x"]), int(r["y"])))

    turns_by_worker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in turn_rows:
        turns_by_worker[r["worker_id"]].append(dict(r))

    pad_by_worker = {r["worker_id"]: r for r in scratchpads}

    worker_stats: list[dict[str, Any]] = []
    for wid in worker_ids:
        wturns = turns_by_worker.get(wid, [])
        scores = [float(t["progress_score"]) for t in wturns]
        latest = wturns[0] if wturns else None
        pad = pad_by_worker.get(wid, {})
        wmaps = visited_by_worker_map.get(wid, {})
        wtiles = sum(len(s) for s in wmaps.values())
        last_loc = "-"
        if latest and latest.get("map_id") is not None:
            mid = int(latest["map_id"])
            last_loc = f"{lib.get_map_name(mid)} ({mid}) @ ({latest['x']},{latest['y']})"
        worker_stats.append({
            "worker_id": wid,
            "color": worker_color[wid],
            "current_goal": pad.get("current_goal", "-"),
            "sub_goal": pad.get("sub_goal", "-"),
            "turns": len(wturns),
            "best_score": max(scores) if scores else 0.0,
            "latest_score": scores[0] if scores else 0.0,
            "unique_maps": len(wmaps),
            "unique_tiles": wtiles,
            "last_loc": last_loc,
            "last_ui": latest["ui_state"] if latest else "-",
            "last_action": f"{latest['action_name']}: {latest['outcome'][:70]}" if latest else "-",
        })

    all_map_ids = sorted(
        set(visited_by_map_all.keys())
        | set(blocked_by_map.keys())
        | {int(k["map_id"]) for k in knowledge if k.get("map_id") is not None}
    )

    return {
        "worker_ids": worker_ids,
        "worker_color": worker_color,
        "worker_stats": worker_stats,
        "all_map_ids": all_map_ids,
        "visited_by_map_all": visited_by_map_all,
        "blocked_by_map": blocked_by_map,
        "turns_by_worker": turns_by_worker,
        "recent_turns": [dict(r) for r in turn_rows[:60]],
        "dialogues": dialogue_rows,
        "knowledge": knowledge,
        "reflections": [
            {
                "id": r["id"],
                "turn": r["turn"],
                "trigger": r["trigger"],
                "summary": r["summary"],
                "lessons": json.loads(r["lessons_json"]),
                "created_at": r["created_at"],
            }
            for r in reflections
        ],
    }


def _render_score_chart_svg(turns_by_worker: dict[str, list[dict[str, Any]]], worker_color: dict[str, str]) -> str:
    w, h, pad = 680, 210, 32
    series: list[tuple[str, list[tuple[int, float]]]] = []
    max_turn = 1
    max_score = 10.0

    for wid, rows in turns_by_worker.items():
        pts = [(int(r["turn"]), float(r["progress_score"])) for r in reversed(rows)]
        if not pts:
            continue
        series.append((wid, pts))
        max_turn = max(max_turn, max(p[0] for p in pts))
        max_score = max(max_score, max(p[1] for p in pts))

    if not series:
        return '<div class="muted">No turn history recorded yet.</div>'

    lines: list[str] = [
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#334155" stroke-width="1"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#334155" stroke-width="1"/>',
        f'<text x="{pad}" y="18" fill="#94a3b8" font-size="11">Max Score: {max_score:.1f}</text>',
        f'<text x="{w-pad}" y="{h-10}" text-anchor="end" fill="#94a3b8" font-size="11">Turn {max_turn}</text>',
    ]
    plot_w = max(1, w - 2 * pad)
    plot_h = max(1, h - 2 * pad)

    for wid, pts in series:
        col = worker_color.get(wid, "#38bdf8")
        coords = []
        for t, sc in pts:
            x = pad + (t / max_turn) * plot_w
            y = (h - pad) - (sc / max_score) * plot_h
            coords.append(f"{x:.1f},{y:.1f}")
        lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(coords)}"/>'
        )
    return f'<svg viewBox="0 0 {w} {h}" style="width:100%;max-width:{w}px;background:#0f172a;border-radius:6px;">{"".join(lines)}</svg>'


def _render_map_card(
    map_id: int,
    lib: GameLibrary,
    visited_tiles: dict[tuple[int, int], list[str]],
    blocked_tiles: set[tuple[int, int]],
    map_facts: list[dict[str, Any]],
    worker_color: dict[str, str],
) -> str:
    map_name = html.escape(lib.get_map_name(map_id))
    all_pts = set(visited_tiles.keys()) | blocked_tiles

    if all_pts:
        min_x = min(p[0] for p in all_pts) - 1
        max_x = max(p[0] for p in all_pts) + 1
        min_y = min(p[1] for p in all_pts) - 1
        max_y = max(p[1] for p in all_pts) + 1
        cols = min(60, max(1, max_x - min_x + 1))
        rows = min(60, max(1, max_y - min_y + 1))
        cell = max(6, min(18, 260 // max(cols, rows)))
        svg_w, svg_h = cols * cell, rows * cell

        rects: list[str] = []
        for (x, y), wids in visited_tiles.items():
            if not (min_x <= x < min_x + cols and min_y <= y < min_y + rows):
                continue
            sx, sy = (x - min_x) * cell, (y - min_y) * cell
            col = worker_color.get(wids[0], "#38bdf8")
            rects.append(
                f'<rect x="{sx}" y="{sy}" width="{cell}" height="{cell}" fill="{col}" fill-opacity="0.55" '
                f'stroke="#0f172a" stroke-width="0.5"><title>Visited ({x},{y}) by {", ".join(sorted(set(wids)))}</title></rect>'
            )
        for (x, y) in blocked_tiles:
            if not (min_x <= x < min_x + cols and min_y <= y < min_y + rows):
                continue
            sx, sy = (x - min_x) * cell, (y - min_y) * cell
            rects.append(
                f'<rect x="{sx}" y="{sy}" width="{cell}" height="{cell}" fill="#ef4444" fill-opacity="0.7" '
                f'stroke="#0f172a" stroke-width="0.5"><title>Blocked ({x},{y})</title></rect>'
            )
        map_svg = (
            f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" '
            f'style="background:#0f172a;border:1px solid #334155;border-radius:6px;">{"".join(rects)}</svg>'
        )
    else:
        map_svg = '<div class="muted">No spatial tiles recorded yet.</div>'

    facts_html = "".join(
        f'<li><span class="badge">{html.escape(f["topic"])}</span> {html.escape(f["fact"])}</li>'
        for f in map_facts[:12]
    ) or '<li class="muted">No map-specific facts yet.</li>'

    return f"""
    <div class="card map-card">
      <div class="map-head">
        <strong>{map_name}</strong> <span class="muted">(Map {map_id})</span>
      </div>
      <div class="muted" style="font-size:12px;margin-bottom:8px;">
        Visited: {len(visited_tiles)} tiles | Blocked: {len(blocked_tiles)} walls | Facts: {len(map_facts)}
      </div>
      {map_svg}
      <ul class="fact-list">{facts_html}</ul>
    </div>
    """


def render_dashboard_html(
    db_path: str | Path,
    auto_refresh_sec: int = 0,
) -> str:
    """Render the full recapitulative HTML dashboard from a SQLite MemoryStore."""
    lib = GameLibrary()
    data = _fetch_dashboard_data(Path(db_path), lib)

    total_workers = len(data["worker_stats"])
    best_overall = max((w["best_score"] for w in data["worker_stats"]), default=0.0)
    total_unique_tiles = sum(len(v) for v in data["visited_by_map_all"].values())
    total_blocked = sum(len(v) for v in data["blocked_by_map"].values())
    total_facts = len(data["knowledge"])
    total_reflections = len(data["reflections"])

    worker_rows_html = "".join(
        f"""<tr>
          <td><span class="dot" style="background:{w['color']}"></span><strong>{html.escape(w['worker_id'])}</strong></td>
          <td>{w['turns']}</td>
          <td><strong>{w['best_score']:.1f}</strong> <span class="muted">(now {w['latest_score']:.1f})</span></td>
          <td>{w['unique_maps']} maps / {w['unique_tiles']} tiles</td>
          <td>{html.escape(w['last_ui'])}</td>
          <td>{html.escape(w['last_loc'])}</td>
          <td>{html.escape(w['current_goal'])}<div class="muted" style="font-size:11px">{html.escape(w['sub_goal'])}</div></td>
          <td class="muted" style="font-size:11px">{html.escape(w['last_action'])}</td>
        </tr>"""
        for w in data["worker_stats"]
    ) or '<tr><td colspan="8" class="muted">No worker activity yet.</td></tr>'

    facts_by_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for k in data["knowledge"]:
        if k.get("map_id") is not None:
            facts_by_map[int(k["map_id"])].append(k)

    map_cards_html = "".join(
        _render_map_card(
            mid,
            lib,
            data["visited_by_map_all"].get(mid, {}),
            data["blocked_by_map"].get(mid, set()),
            facts_by_map.get(mid, []),
            data["worker_color"],
        )
        for mid in data["all_map_ids"]
    ) or '<div class="muted">No maps explored yet.</div>'

    knowledge_html = "".join(
        f'<li><span class="badge">{html.escape(k["topic"])}</span> '
        + (f'<span class="muted">[{html.escape(lib.get_map_name(int(k["map_id"])))}]</span> ' if k.get("map_id") is not None else "")
        + f'{html.escape(k["fact"])} <span class="muted" style="font-size:11px">({html.escape(k["source"])})</span></li>'
        for k in data["knowledge"][:80]
    ) or '<li class="muted">No long-term facts saved yet.</li>'

    reflections_html = "".join(
        f"""<div class="refl">
          <div><strong>Turn {r['turn']}</strong> <span class="badge">{html.escape(r['trigger'])}</span></div>
          <p>{html.escape(r['summary'])}</p>
          <ul>{"".join(f"<li>{html.escape(l)}</li>" for l in r['lessons'])}</ul>
        </div>"""
        for r in data["reflections"][:20]
    ) or '<div class="muted">No episodic reflections yet.</div>'

    journey_rows_html = "".join(
        f"""<tr>
          <td>{t['turn']}</td>
          <td><span class="dot" style="background:{data['worker_color'].get(t['worker_id'], '#38bdf8')}"></span>{html.escape(t['worker_id'])}</td>
          <td>{html.escape(t['ui_state'])}</td>
          <td>{html.escape(lib.get_map_name(int(t['map_id']))) if t['map_id'] is not None else '-'} ({t['x']},{t['y']})</td>
          <td>{float(t['progress_score']):.1f}</td>
          <td>{html.escape(t['action_name'])}</td>
          <td class="muted" style="font-size:11px">{html.escape(t['outcome'][:90])}</td>
        </tr>"""
        for t in data["recent_turns"]
    ) or '<tr><td colspan="7" class="muted">No turns recorded yet.</td></tr>'

    dialogue_rows_html = "".join(
        f"""<tr>
          <td class="muted" style="font-size:11px">{html.escape(d.get('created_at', ''))}</td>
          <td><span class="dot" style="background:{data['worker_color'].get(d['worker_id'], '#38bdf8')}"></span>{html.escape(d['worker_id'])} (T{d['turn']})</td>
          <td>{html.escape(d['map_name'])} ({d['x']},{d['y']})</td>
          <td><span class="badge">{html.escape(d['speaker'])}</span></td>
          <td>{html.escape(d['text'])}</td>
        </tr>"""
        for d in data["dialogues"]
    ) or '<tr><td colspan="5" class="muted">No dialogues captured yet.</td></tr>'

    chart_svg = _render_score_chart_svg(data["turns_by_worker"], data["worker_color"])
    refresh_tag = f'<meta http-equiv="refresh" content="{auto_refresh_sec}">' if auto_refresh_sec > 0 else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
{refresh_tag}
<title>Pokémon Pearl Autonomous Swarm Dashboard</title>
<style>
  body {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background:#0b1120; color:#e2e8f0; margin:24px; }}
  h1, h2, h3 {{ margin-top:0; }}
  .grid-kpi {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:14px; margin-bottom:22px; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:14px; }}
  .kpi .val {{ font-size:24px; font-weight:bold; color:#38bdf8; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:16px; margin-bottom:20px; }}
  .maps-grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(320px, 1fr)); gap:16px; }}
  .map-card {{ margin-bottom:0; }}
  .map-head {{ font-size:15px; margin-bottom:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ text-align:left; padding:8px; border-bottom:1px solid #334155; vertical-align:top; }}
  th {{ color:#94a3b8; }}
  .muted {{ color:#94a3b8; }}
  .badge {{ background:#0f172a; border:1px solid #475569; border-radius:4px; padding:1px 6px; font-size:11px; color:#7dd3fc; }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }}
  .fact-list {{ padding-left:18px; font-size:12px; margin:10px 0 0 0; }}
  .fact-list li {{ margin-bottom:4px; }}
  .refl {{ border-left:3px solid #38bdf8; padding-left:12px; margin-bottom:14px; font-size:12px; }}
  .two-col {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(420px, 1fr)); gap:18px; }}
</style>
</head>
<body>
  <h1>Pokémon Pearl — Autonomous Swarm & Knowledge Dashboard</h1>
  <div class="muted" style="margin-bottom:18px;">Source DB: {html.escape(str(db_path))}</div>

  <div class="grid-kpi">
    <div class="kpi"><div class="muted">Workers</div><div class="val">{total_workers}</div></div>
    <div class="kpi"><div class="muted">Best Score</div><div class="val">{best_overall:.1f}</div></div>
    <div class="kpi"><div class="muted">Maps Explored</div><div class="val">{len(data['all_map_ids'])}</div></div>
    <div class="kpi"><div class="muted">Unique Tiles</div><div class="val">{total_unique_tiles}</div></div>
    <div class="kpi"><div class="muted">Blocked Walls</div><div class="val">{total_blocked}</div></div>
    <div class="kpi"><div class="muted">Knowledge Facts</div><div class="val">{total_facts}</div></div>
    <div class="kpi"><div class="muted">Reflections</div><div class="val">{total_reflections}</div></div>
  </div>

  <div class="card">
    <h2>Worker Statistics & Goals</h2>
    <table>
      <thead><tr><th>Worker</th><th>Turns</th><th>Score</th><th>Coverage</th><th>UI</th><th>Last Location</th><th>Goal / Sub-Goal</th><th>Last Action</th></tr></thead>
      <tbody>{worker_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Progress Score Trajectory</h2>
    {chart_svg}
  </div>

  <div class="card">
    <h2>Map Knowledge & Spatial Exploration</h2>
    <div class="muted" style="font-size:12px;margin-bottom:12px;">Colored squares = visited tiles per worker; Red squares = learned blocked walls (#).</div>
    <div class="maps-grid">{map_cards_html}</div>
  </div>

  <div class="two-col">
    <div class="card">
      <h2>Long-Term Knowledge Base</h2>
      <ul class="fact-list">{knowledge_html}</ul>
    </div>
    <div class="card">
      <h2>Episodic Reflections</h2>
      {reflections_html}
    </div>
  </div>

  <div class="card">
    <h2>Dialogue Timeline &amp; NPC Log</h2>
    <table>
      <thead><tr><th>Time</th><th>Worker</th><th>Location</th><th>Speaker</th><th>Dialogue Text</th></tr></thead>
      <tbody>{dialogue_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Recent Journey Log (Last 60 Turns)</h2>
    <table>
      <thead><tr><th>Turn</th><th>Worker</th><th>UI</th><th>Location</th><th>Score</th><th>Action</th><th>Outcome</th></tr></thead>
      <tbody>{journey_rows_html}</tbody>
    </table>
  </div>
</body>
</html>
"""


def write_dashboard_html(
    db_path: str | Path,
    out_path: str | Path,
    auto_refresh_sec: int = 0,
) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    html_str = render_dashboard_html(db_path, auto_refresh_sec=auto_refresh_sec)
    tmp = target.with_suffix(".html.tmp")
    tmp.write_text(html_str, encoding="utf-8")
    tmp.replace(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a recapitulative HTML dashboard from agent_memory.sqlite.")
    parser.add_argument("--memory-db", default="reports/pearl_swarm/agent_memory.sqlite")
    parser.add_argument("--out", default="reports/pearl_swarm/dashboard.html")
    parser.add_argument("--watch", action="store_true", help="Refresh dashboard every 2 seconds.")
    args = parser.parse_args()

    stop = False

    def _sig(_s: int, _f: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    while not stop:
        out = write_dashboard_html(args.memory_db, args.out, auto_refresh_sec=2 if args.watch else 0)
        print(f"[dashboard] Wrote {out}")
        if not args.watch:
            break
        time.sleep(2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
