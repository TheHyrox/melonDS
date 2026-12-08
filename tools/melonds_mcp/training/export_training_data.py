#!/usr/bin/env python3
"""
Export high-quality gameplay trajectories from `agent_memory.sqlite` to JSONL
for Google Colab QLoRA fine-tuning (e.g., Qwen3-14B -> GGUF Q4_K_M for RTX 3080 10GB).

Supports ChatML (`messages`) and ShareGPT (`conversations`) formats, filters out
error/stagnant turns, deduplicates identical (prompt, tool_calls) pairs, and can
optionally emit a ready-to-run Colab Unsloth/TRL training script + Ollama Modelfile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

_MCP_ROOT = Path(__file__).resolve().parents[1]
for _p in (_MCP_ROOT, _MCP_ROOT / "core", _MCP_ROOT / "agents", _MCP_ROOT / "ui"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from play_agent import AGENT_TOOLS, BASE_SYSTEM_PROMPT, RAM_ONLY_SYSTEM_PROMPT
from llm_client import mcp_tools_to_ollama

BAD_OUTCOME_SUBSTRINGS: tuple[str, ...] = (
    "no_tool_call",
    "error:",
    "too_many_obstacles",
    "no_path_found",
    "target_out_of_map_range",
    "wait:emulator_unavailable",
)

GOOD_ZERO_DELTA_ACTIONS: frozenset[str] = frozenset({
    "press_sequence",
    "tap_screen",
    "move_steps",
    "explore_direction",
    "navigate_to",
    "enter_warp",
    "talk_npc",
    "switch_pokemon",
    "analyze_battle",
    "battle_step",
    "save_knowledge",
    "update_goal",
})

COLAB_TRAIN_SCRIPT = '''#!/usr/bin/env python3
"""
Google Colab A100/L4 QLoRA Fine-Tuning Script for Qwen3-14B (RAM-only Pokémon DS Agent).
Exports merged Q4_K_M GGUF for local inference on RTX 3080 10GB via Ollama.
"""

from datasets import load_dataset
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "Qwen/Qwen3-14B"
DATASET_PATH = "pokemon_ds_train.jsonl"
OUTPUT_DIR = "outputs_qwen3_14b_pokemon"
GGUF_DIR = "gguf_qwen3_14b_pokemon"
TOOLS = __TOOLS_JSON__

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=4096,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

def format_chat(example):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}

dataset = dataset.map(format_chat)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        warmup_steps=20,
        num_train_epochs=2,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        save_steps=200,
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n",
)

trainer.train()
model.save_pretrained_gguf(GGUF_DIR, tokenizer, quantization_method="q4_k_m")
print(f"Exported GGUF Q4_K_M to {GGUF_DIR}/")
'''

OLLAMA_MODELFILE = '''FROM ./gguf_qwen3_14b_pokemon/unsloth.Q4_K_M.gguf

PARAMETER temperature 0.2
PARAMETER num_ctx 8192
PARAMETER num_predict 1024
'''


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _is_bad_outcome(outcome: str) -> bool:
    low = outcome.lower()
    return any(bad in low for bad in BAD_OUTCOME_SUBSTRINGS)


def _format_tool_calls_text(tool_calls: list[dict[str, Any]], thought: str) -> str:
    blocks = [
        f"<tool_call>{json.dumps(tc, separators=(',', ':'))}</tool_call>"
        for tc in tool_calls
    ]
    if thought.strip():
        return f"{thought.strip()}\n" + "\n".join(blocks)
    return "\n".join(blocks)


def _is_pure_press_a(tool_calls: list[dict[str, Any]]) -> bool:
    if len(tool_calls) != 1:
        return False
    tc = tool_calls[0]
    if tc.get("name") != "press_sequence":
        return False
    btns = (tc.get("arguments") or {}).get("buttons") or []
    return list(btns) == ["A"]


def check_milestone1_readiness(
    db_paths: list[str | Path],
    checkpoint_paths: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Verify Milestone 1 (Parcel delivered + Gym 1 Coal Badge) before fine-tuning export."""
    parcel_delivered = False
    gym1_cleared = False

    candidates: list[Path] = []
    for cp in (checkpoint_paths or []):
        candidates.append(Path(cp))
    for db_p in db_paths:
        p = Path(db_p)
        candidates.append(p.with_name("best_checkpoint.json"))
        candidates.append(p.parent / "saves" / "best_checkpoint.json")

    for meta_path in candidates:
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        milestones = {str(m).strip().lower() for m in (meta.get("milestones") or [])}
        if "story:parcel_delivered" in milestones:
            parcel_delivered = True
        if "story:badge_1_coal" in milestones or int(meta.get("badges", 0)) >= 1:
            gym1_cleared = True

    if not (parcel_delivered and gym1_cleared):
        for db_p in db_paths:
            p = Path(db_p)
            if not p.is_file():
                continue
            conn = sqlite3.connect(str(p))
            try:
                has_k = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='knowledge'"
                ).fetchone()
                if has_k:
                    rows = conn.execute("SELECT topic, fact FROM knowledge").fetchall()
                    for topic, fact in rows:
                        low = f"{topic} {fact}".lower()
                        if "parcel" in low and "deliver" in low:
                            parcel_delivered = True
                        if "coal badge" in low or ("roark" in low and "beat" in low):
                            gym1_cleared = True
            except Exception:
                pass
            finally:
                conn.close()

    missing: list[str] = []
    if not parcel_delivered:
        missing.append("parcel_delivered")
    if not gym1_cleared:
        missing.append("gym1_coal_badge")

    ready = parcel_delivered and gym1_cleared
    return {
        "ready": ready,
        "parcel_delivered": parcel_delivered,
        "gym1_cleared": gym1_cleared,
        "missing": missing,
        "reason": "milestone1_cleared" if ready else f"milestone1_incomplete:{','.join(missing)}",
    }


def export_trajectories(
    *,
    db_paths: list[str | Path],
    output_path: str | Path,
    fmt: str = "chatml",
    min_score_delta: float = 0.0,
    include_zero_delta_good: bool = True,
    require_prompt: bool = False,
    system_prompt_mode: str = "ram_only",
    lookahead_k: int = 5,
    max_press_a_ratio: float = 0.05,
    require_milestone1: bool = False,
    checkpoint_paths: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Read turns from one or more SQLite DBs, filter, deduplicate, and write JSONL."""
    if fmt not in ("chatml", "sharegpt"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'chatml' or 'sharegpt'.")

    if require_milestone1:
        readiness = check_milestone1_readiness(db_paths, checkpoint_paths=checkpoint_paths)
        if not readiness["ready"]:
            return {
                "total_rows": 0,
                "exported": 0,
                "blocked_by_milestone1": True,
                "milestone1": readiness,
            }

    sys_prompt = RAM_ONLY_SYSTEM_PROMPT if system_prompt_mode == "ram_only" else BASE_SYSTEM_PROMPT
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    stats = {
        "total_rows": 0,
        "exported": 0,
        "skipped_no_prompt": 0,
        "skipped_bad_outcome": 0,
        "skipped_empty_action": 0,
        "skipped_low_delta": 0,
        "skipped_stuck_stretch": 0,
        "skipped_press_a_cap": 0,
        "skipped_duplicate": 0,
    }

    records_with_flag: list[tuple[bool, dict[str, Any]]] = []
    for db_p in db_paths:
        conn = sqlite3.connect(str(db_p))
        conn.row_factory = sqlite3.Row
        try:
            cols = _table_columns(conn, "turns")
            has_extended = "prompt_text" in cols and "tool_calls_json" in cols
            select_cols = (
                "worker_id, turn, map_id, x, y, ui_state, progress_score, action_name, action_args_json, outcome"
                + (", prompt_text, assistant_thought, tool_calls_json, score_delta" if has_extended else "")
            )
            rows = conn.execute(f"SELECT {select_cols} FROM turns ORDER BY worker_id, turn").fetchall()
        finally:
            conn.close()

        # Precompute lookahead future score gain & stuck stretches per worker.
        n_rows = len(rows)
        max_future_gain: list[float] = [0.0] * n_rows
        in_stuck_stretch: list[bool] = [False] * n_rows
        streak_start = 0
        for idx, row in enumerate(rows):
            cur_wid = row["worker_id"]
            cur_score = float(row["progress_score"] or 0.0)
            best_future = 0.0
            for j in range(idx + 1, min(n_rows, idx + 1 + max(0, lookahead_k))):
                if rows[j]["worker_id"] != cur_wid:
                    break
                gain = float(rows[j]["progress_score"] or 0.0) - cur_score
                if gain > best_future:
                    best_future = gain
            max_future_gain[idx] = best_future

            if idx > 0:
                prev = rows[idx - 1]
                same_pos_act = (
                    prev["worker_id"] == cur_wid
                    and prev["map_id"] == row["map_id"]
                    and prev["x"] == row["x"]
                    and prev["y"] == row["y"]
                    and prev["action_name"] == row["action_name"]
                )
                if not same_pos_act:
                    streak_start = idx
            if (idx - streak_start + 1) >= 3:
                for k in range(streak_start, idx + 1):
                    sd_k = float(rows[k]["score_delta"]) if has_extended else 0.0
                    if sd_k <= 0.0 and max_future_gain[k] <= 0.0:
                        in_stuck_stretch[k] = True

        for idx, row in enumerate(rows):
            stats["total_rows"] += 1
            action_name = str(row["action_name"] or "")
            outcome = str(row["outcome"] or "")

            if _is_bad_outcome(outcome):
                stats["skipped_bad_outcome"] += 1
                continue

            tool_calls: list[dict[str, Any]] = []
            if has_extended and row["tool_calls_json"]:
                try:
                    parsed_tc = json.loads(row["tool_calls_json"])
                    if isinstance(parsed_tc, list):
                        tool_calls = [tc for tc in parsed_tc if isinstance(tc, dict) and tc.get("name")]
                except json.JSONDecodeError:
                    tool_calls = []

            if not tool_calls and action_name not in ("", "none", "auto_advance"):
                try:
                    args_obj = json.loads(row["action_args_json"] or "{}")
                except json.JSONDecodeError:
                    args_obj = {}
                tool_calls = [{"name": action_name, "arguments": args_obj if isinstance(args_obj, dict) else {}}]

            if not tool_calls or action_name in ("", "none", "auto_advance"):
                stats["skipped_empty_action"] += 1
                continue

            score_delta = float(row["score_delta"]) if has_extended else 0.0
            future_gain = max_future_gain[idx]
            effective_delta = max(score_delta, future_gain)
            if in_stuck_stretch[idx] and effective_delta <= 0.0:
                stats["skipped_stuck_stretch"] += 1
                continue
            if effective_delta < min_score_delta:
                stats["skipped_low_delta"] += 1
                continue
            if effective_delta == 0.0 and not (include_zero_delta_good and action_name in GOOD_ZERO_DELTA_ACTIONS):
                stats["skipped_low_delta"] += 1
                continue

            prompt_text = str(row["prompt_text"] or "") if has_extended else ""
            if not prompt_text:
                if require_prompt:
                    stats["skipped_no_prompt"] += 1
                    continue
                prompt_text = (
                    f"=== TURN {row['turn']} | UI: {row['ui_state']} | "
                    f"Map {row['map_id']} @ ({row['x']},{row['y']}) | Score: {row['progress_score']} ==="
                )

            thought = str(row["assistant_thought"] or "") if has_extended else ""
            canonical_tc = json.dumps(tool_calls, sort_keys=True, separators=(",", ":"))
            dedup_key = hashlib.sha256(f"{prompt_text}\n{canonical_tc}".encode("utf-8")).hexdigest()
            if dedup_key in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(dedup_key)

            is_press_a = _is_pure_press_a(tool_calls)
            if fmt == "chatml":
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": thought,
                    "tool_calls": [
                        {"type": "function", "function": {"name": tc["name"], "arguments": tc.get("arguments", {})}}
                        for tc in tool_calls
                    ],
                }
                rec = {
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": prompt_text},
                        assistant_msg,
                    ]
                }
            else:
                rec = {
                    "conversations": [
                        {"from": "system", "value": sys_prompt},
                        {"from": "human", "value": prompt_text},
                        {"from": "gpt", "value": _format_tool_calls_text(tool_calls, thought)},
                    ]
                }
            records_with_flag.append((is_press_a, rec))

    # Cap pure press_sequence(['A']) samples to a small share of the exported dataset.
    non_a = [rec for is_a, rec in records_with_flag if not is_a]
    only_a = [rec for is_a, rec in records_with_flag if is_a]
    if max_press_a_ratio >= 0.0 and len(only_a) > 0:
        max_allowed = max(1, int(len(non_a) * max_press_a_ratio)) if non_a else len(only_a)
        if len(only_a) > max_allowed:
            stats["skipped_press_a_cap"] = len(only_a) - max_allowed
            only_a = only_a[:max_allowed]

    kept_a_set = set(id(r) for r in only_a)
    records = [rec for is_a, rec in records_with_flag if not is_a or id(rec) in kept_a_set]
    stats["exported"] = len(records)

    with out_file.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return stats


def emit_colab_bundle(target_dir: str | Path) -> tuple[Path, Path]:
    """Write a ready-to-run Colab QLoRA script and Ollama Modelfile for RTX 3080 10GB."""
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train_qwen14b_qlora.py"
    modelfile_path = out / "Modelfile"
    tools_json = json.dumps(mcp_tools_to_ollama(AGENT_TOOLS), indent=2)
    train_path.write_text(COLAB_TRAIN_SCRIPT.replace("__TOOLS_JSON__", tools_json), encoding="utf-8")
    modelfile_path.write_text(OLLAMA_MODELFILE, encoding="utf-8")
    return train_path, modelfile_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export agent_memory.sqlite trajectories to JSONL for Colab QLoRA.")
    parser.add_argument("--db", nargs="+", required=True, help="Path(s) to agent_memory.sqlite.")
    parser.add_argument("--output", required=True, help="Output .jsonl path.")
    parser.add_argument("--format", choices=["chatml", "sharegpt"], default="chatml")
    parser.add_argument("--min-score-delta", type=float, default=0.0)
    parser.add_argument("--no-zero-delta-good", action="store_true", help="Only keep turns with strictly positive score_delta.")
    parser.add_argument("--strict-progress", action="store_true", help="Alias for --no-zero-delta-good (filter out zero-progress turns).")
    parser.add_argument("--require-prompt", action="store_true", help="Skip legacy rows missing full prompt_text.")
    parser.add_argument("--system-prompt-mode", choices=["ram_only", "default"], default="ram_only")
    parser.add_argument("--emit-colab-config", help="Optional directory to write train_qwen14b_qlora.py + Modelfile.")
    parser.add_argument(
        "--force-export",
        action="store_true",
        help="Bypass the Milestone 1 gate (Parcel delivered + Gym 1 Coal Badge).",
    )
    args = parser.parse_args()

    stats = export_trajectories(
        db_paths=args.db,
        output_path=args.output,
        fmt=args.format,
        min_score_delta=args.min_score_delta,
        include_zero_delta_good=not (args.no_zero_delta_good or args.strict_progress),
        require_prompt=args.require_prompt,
        system_prompt_mode=args.system_prompt_mode,
        require_milestone1=not args.force_export,
    )
    print(json.dumps({"output": args.output, **stats}, indent=2))
    if stats.get("blocked_by_milestone1"):
        return 2
    if args.emit_colab_config:
        tp, mp = emit_colab_bundle(args.emit_colab_config)
        print(f"Wrote Colab training bundle: {tp}, {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
