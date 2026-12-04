#!/usr/bin/env python3
"""
Autonomous Pokemon Pearl Bug-Hunting & Exploitation Agent.

Connects a local Ollama VLM (default `qwen3-vl:8b`) to melonDS via the MCP
stdio bridge (`tools/melonds_mcp/server.py`), observes live DS screenshots,
plays & roams Pokemon Pearl, probes memory/inputs/collision/warps for bugs,
exploits any discovered glitches, and generates structured bug reports.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from ollama_agent import (
    MCPStdioClient,
    OllamaClient,
    build_prompt_tool_system,
    mcp_tools_to_ollama,
    parse_prompt_tool_calls,
)

ACTIVE_MCP_TOOLS = {
    "inject_input",
    "clear_input",
    "read_memory",
    "write_memory",
    "search_memory",
    "get_registers",
    "save_state",
    "load_state",
}

LOCAL_META_TOOLS: list[dict[str, Any]] = [
    {
        "name": "wait_seconds",
        "description": "Wait 0.2 to 5.0 seconds for cutscenes, dialogues, or walking to progress.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seconds": {"type": "number", "description": "Seconds to wait (0.2 to 5.0)."},
            },
            "required": ["seconds"],
        },
    },
    {
        "name": "record_finding",
        "description": (
            "Record a discovered bug, glitch, crash, softlock, collision/warp anomaly, or memory exploit. "
            "Automatically captures an evidence screenshot, savestate, and ARM9/ARM7 registers, and updates report.md."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short descriptive title of the bug or exploit."},
                "category": {
                    "type": "string",
                    "description": "Category: 'collision', 'warp', 'softlock', 'crash', 'graphics', 'memory_exploit', 'sequence_break', or 'other'.",
                },
                "severity": {
                    "type": "string",
                    "description": "Severity: 'critical', 'high', 'medium', 'low', or 'info'.",
                },
                "summary": {"type": "string", "description": "What happened and what you observed."},
                "reproduction_steps": {"type": "string", "description": "Step-by-step actions/inputs/addresses to reproduce."},
                "exploit_analysis": {"type": "string", "description": "How this bug can be exploited or what state/memory it affects."},
                "memory_notes": {"type": "string", "description": "Relevant RAM addresses, hex values, or register observations."},
            },
            "required": ["title", "category", "severity", "summary", "reproduction_steps"],
        },
    },
    {
        "name": "write_bug_report",
        "description": "Write or update the Markdown bug report (report.md) with an executive summary and notes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "executive_summary": {"type": "string", "description": "High-level summary of gameplay, roaming coverage, and findings."},
                "notes": {"type": "string", "description": "Additional observations or next areas to investigate."},
            },
            "required": ["executive_summary"],
        },
    },
]

VISION_PROMPT = """You are the Vision Observer for a Nintendo DS emulator running "Pokemon - Pearl Version (USA)".
You receive a 256x384 stacked screenshot:
- Top half (y=0..191): DS Top Screen
- Bottom half (y=192..383): DS Bottom Touchscreen (maps to touch_x=0..255, touch_y=0..191)

Describe ONLY what is visibly on screen right now in 4 short lines:
State: <title_screen | main_menu | intro_dialogue | naming_screen | overworld | battle | menu | transition | visual_glitch>
TopScreen: <exact visible text, dialogue, or scene description>
BottomScreen: <exact visible buttons/Pokeball/keyboard and approximate touch_x, touch_y in 0..255, 0..191, or 'blank/poketch'>
Anomalies: <none, or any visual glitch, garbled sprites, out-of-bounds, or freeze>"""

SYSTEM_PROMPT = """You are the Strategist & Player AI for "Pokemon - Pearl Version (USA)" on Nintendo DS via melonDS MCP tools.
You receive a structured Vision report from the Vision Observer plus live emulator/RAM telemetry (frame_count, arm9_pc, screen_changed, same_streak).

Your mission (Adventure + Bug Hunting from a fresh save):
1. CONTEXT-AWARE CONTROLS (CRITICAL):
   - `title_screen` / `main_menu` / `intro_dialogue`: Press `A` or `Start` (`frames=6`) to advance; tap Pokéball (`touch_x=128, touch_y=96`) ONLY during Prof. Rowan's intro when asked to touch it.
   - `naming_screen`: Tap `START` or press `Start` (`frames=6`) to confirm a name.
   - `overworld` (NO dialogue box on TopScreen): DO NOT spam `A`! Pressing `A` in empty space does nothing. You MUST WALK using `Up`, `Down`, `Left`, `Right` (`frames=20..35`)!
     * In your bedroom: walk toward the stairs (top-right) to go downstairs, talk to Mom (`A`), then exit the house (`Down` through the door mat), meet your rival, and explore Twinleaf Town / Route 201 / Lake Verity.
     * Note: The Pokéball on the bottom screen in the overworld is just the idle DS bottom screen—do NOT tap it repeatedly.
   - `menu` / `battle`: Use `Up`/`Down`/`Left`/`Right` + `A`/`B` (`frames=6`), or tap bottom screen buttons.
   - ONLY pass `touch_x` and `touch_y` (0..255, 0..191) when actually tapping a bottom touchscreen button.
   - Use `wait_seconds` (1.0 - 2.0s) during fades or transitions.
2. ROAM & PROBE FOR BUGS:
   - Probe wall corners, doors, stairs, NPCs, menus (`X`), diagonal/rapid D-pad inputs (`["Up","Right"]`), and map transitions for collision glitches, out-of-bounds, softlocks, graphic corruption, or sequence breaks.
   - Use `save_state(slot=1)` before risky tests and `load_state(slot=1)` if stuck.
3. INSPECT & EXPLOIT MEMORY:
   - Use `search_memory` / `read_memory` / `write_memory` (Main RAM `0x02000000`..`0x023FFFFF`) and `get_registers` to investigate anomalies, coordinates, or state flags.
4. REPORT REAL BUGS:
   - Whenever you observe a real bug, glitch, crash, softlock, or exploit, call `record_finding` with reproduction steps, exploit analysis, and memory notes.

Output 2 short lines, then ONE tool call:
Goal: <current adventure or bug-hunting objective>
BugCheck: <none, or anomaly observed>"""


class BugHunter:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.report_dir = Path(args.report_dir).resolve()
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.findings_path = self.report_dir / "findings.json"
        self.report_path = self.report_dir / "report.md"
        self.log_path = self.report_dir / "session.log"
        self.think_log_path = self.report_dir / "session_think.log"
        self.latest_png = self.report_dir / "latest.png"

        self.findings: list[dict[str, Any]] = self._load_findings()
        self.action_log: list[str] = []
        self.executive_summary = "Autonomous roaming and bug-hunting session in progress."
        self.report_notes = ""
        self.turn = 0
        self.stop_requested = False

        self.ollama = OllamaClient(args.ollama_url, timeout=300.0)
        self.mcp = MCPStdioClient(args.mcp_host, args.mcp_port)
        self.all_tools: list[dict[str, Any]] = []
        self.native_tools = False
        self.think_param: bool | None = None

        self._prev_frame: int | None = None
        self._stalled_turns = 0
        self._rom_name = ""
        self._last_action_summary = "Session started (no action yet)"
        self._prev_shot_hash: str | None = None
        self._same_screen_streak = 0

    def _load_findings(self) -> list[dict[str, Any]]:
        if self.findings_path.is_file():
            try:
                data = json.loads(self.findings_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []

    def log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] {msg}"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.args.verbose:
            sys.stderr.write(line + "\n")
            sys.stderr.flush()

    def log_think(
        self,
        turn: int,
        step: int,
        obs_text: str,
        content: str,
        thinking: str,
        tool_calls: list[dict[str, Any]],
        done_reason: str | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        block = [
            f"=== [{ts}] Turn {turn} Step {step} (done_reason={done_reason}) ===",
            f"OBS: {obs_text}",
            f"REFLECTION: {content.strip() if content.strip() else '(empty)'}",
        ]
        if thinking and thinking.strip():
            block.append(f"THINKING: {thinking.strip()}")
        block.append(f"TOOL_CALLS: {json.dumps(tool_calls, ensure_ascii=False)}")
        block.append("")
        with self.think_log_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(block) + "\n")

    def _mcp_json(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        res = self.mcp.call_tool(tool_name, arguments or {})
        if res.get("isError"):
            text = "\n".join(b.get("text", "") for b in res.get("content", []) if b.get("type") == "text")
            raise RuntimeError(text or f"Tool {tool_name} failed")
        for b in res.get("content", []):
            if b.get("type") == "text":
                return json.loads(b["text"])
        return {}

    def _capture_screenshot(self, out_path: Path | None = None) -> tuple[str, dict[str, Any]]:
        res = self.mcp.call_tool(
            "take_screenshot",
            {
                "screen": "both",
                "max_width": self.args.screenshot_max_width,
                **({"save_path": str(out_path)} if out_path else {}),
            },
        )
        if res.get("isError"):
            text = "\n".join(b.get("text", "") for b in res.get("content", []) if b.get("type") == "text")
            raise RuntimeError(text or "take_screenshot failed")
        b64 = ""
        meta: dict[str, Any] = {}
        for b in res.get("content", []):
            if b.get("type") == "image":
                b64 = b.get("data", "")
            elif b.get("type") == "text":
                meta = json.loads(b.get("text", "{}"))
        return b64, meta

    def regenerate_report(self) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        lines = [
            "# Pokémon Pearl — Autonomous Bug & Exploit Report",
            "",
            f"- **Last Updated**: {now}",
            f"- **Vision Model**: `{self.args.vision_model or self.args.model}`",
            f"- **Brain/Player Model**: `{self.args.brain_model or self.args.model}`",
            f"- **ROM**: `{self._rom_name or 'Pokemon - Pearl Version (USA) (Rev 5).nds'}`",
            f"- **Turns Completed**: {self.turn}",
            f"- **Total Findings**: {len(self.findings)}",
            "",
            "## Executive Summary",
            self.executive_summary,
            "",
        ]
        if self.report_notes:
            lines.extend(["## Notes", self.report_notes, ""])

        lines.append("## Findings")
        if not self.findings:
            lines.append("_No confirmed bugs/exploits recorded yet. Roaming and probing in progress._")
        else:
            for idx, f in enumerate(self.findings, 1):
                lines.extend([
                    f"### {idx}. [{f.get('severity', 'info').upper()}] {f.get('title', 'Untitled')}",
                    f"- **Category**: `{f.get('category', 'other')}`",
                    f"- **Timestamp**: {f.get('timestamp', '')}",
                    f"- **Frame**: {f.get('frame_count', 'N/A')}",
                ])
                if f.get("screenshot"):
                    lines.append(f"- **Screenshot**: [{f['screenshot']}](file://{self.report_dir / f['screenshot']})")
                if f.get("savestate"):
                    lines.append(f"- **Savestate**: `{f['savestate']}`")
                if f.get("registers_file"):
                    lines.append(f"- **Registers**: [{f['registers_file']}](file://{self.report_dir / f['registers_file']})")
                lines.extend([
                    "",
                    "**Summary**",
                    f.get("summary", ""),
                    "",
                    "**Reproduction Steps**",
                    f.get("reproduction_steps", ""),
                    "",
                ])
                if f.get("exploit_analysis"):
                    lines.extend(["**Exploit Analysis**", f["exploit_analysis"], ""])
                if f.get("memory_notes"):
                    lines.extend(["**Memory / Register Notes**", f["memory_notes"], ""])

        if self.action_log:
            lines.extend(["## Recent Activity Log (Last 30)", "```text"])
            lines.extend(self.action_log[-30:])
            lines.extend(["```", ""])

        self.report_path.write_text("\n".join(lines), encoding="utf-8")

    def _handle_local_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "wait_seconds":
            sec = max(0.2, min(5.0, float(args.get("seconds", 1.0))))
            time.sleep(sec)
            return {"content": [{"type": "text", "text": json.dumps({"waited_seconds": sec})}], "isError": False}

        if name == "record_finding":
            idx = len(self.findings) + 1
            shot_name = f"finding_{idx}.png"
            state_name = f"finding_{idx}.ml0"
            regs_name = f"finding_{idx}_regs.json"

            frame_count = None
            try:
                status = self._mcp_json("get_status")
                frame_count = status.get("frame_count")
            except Exception:
                pass
            try:
                self._capture_screenshot(self.report_dir / shot_name)
            except Exception as exc:
                self.log(f"Warning: finding screenshot failed: {exc}")
                shot_name = ""
            try:
                self._mcp_json("save_state", {"path": str(self.report_dir / state_name)})
            except Exception as exc:
                self.log(f"Warning: finding savestate failed: {exc}")
                state_name = ""
            try:
                regs = self._mcp_json("get_registers", {"cpu": "both"})
                (self.report_dir / regs_name).write_text(json.dumps(regs, indent=2), encoding="utf-8")
            except Exception as exc:
                self.log(f"Warning: finding registers failed: {exc}")
                regs_name = ""

            entry = {
                "id": idx,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "turn": self.turn,
                "frame_count": frame_count,
                "title": str(args.get("title", f"Finding {idx}")),
                "category": str(args.get("category", "other")),
                "severity": str(args.get("severity", "medium")),
                "summary": str(args.get("summary", "")),
                "reproduction_steps": str(args.get("reproduction_steps", "")),
                "exploit_analysis": str(args.get("exploit_analysis", "")),
                "memory_notes": str(args.get("memory_notes", "")),
                "screenshot": shot_name,
                "savestate": state_name,
                "registers_file": regs_name,
            }
            self.findings.append(entry)
            self.findings_path.write_text(json.dumps(self.findings, indent=2), encoding="utf-8")
            self.regenerate_report()
            self.log(f"RECORDED FINDING #{idx}: [{entry['severity']}] {entry['title']}")
            return {
                "content": [{"type": "text", "text": json.dumps({"recorded": True, "finding_id": idx, "report": str(self.report_path)})}],
                "isError": False,
            }

        if name == "write_bug_report":
            self.executive_summary = str(args.get("executive_summary", self.executive_summary))
            if "notes" in args:
                self.report_notes = str(args["notes"])
            self.regenerate_report()
            return {
                "content": [{"type": "text", "text": json.dumps({"report_updated": True, "path": str(self.report_path)})}],
                "isError": False,
            }

        return {"content": [{"type": "text", "text": f"Unknown local tool: {name}"}], "isError": True}

    def _prune_history(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(messages) > 11:
            messages = [messages[0]] + messages[-10:]

        # Keep base64 images on the 2 most recent image-bearing messages (before/after comparison)
        img_indices = [i for i, m in enumerate(messages) if m.get("images")]
        for idx in img_indices[:-2]:
            cleaned = dict(messages[idx])
            cleaned.pop("images", None)
            messages[idx] = cleaned
        return messages

    def _observe_screen(self, vision_model: str, shot_b64: str, context_hint: str) -> str:
        """Task 1 (See): Dedicated multimodal pass to describe the live DS screen."""
        if not shot_b64:
            return "State: unknown\nTopScreen: (no screenshot)\nBottomScreen: (no screenshot)\nAnomalies: none"
        try:
            resp = self.ollama.chat(
                model=vision_model,
                messages=[
                    {"role": "system", "content": VISION_PROMPT},
                    {
                        "role": "user",
                        "content": f"Inspect this Nintendo DS screenshot.\nContext: {context_hint}",
                        "images": [shot_b64],
                    },
                ],
                think=False if "thinking" in self.ollama.get_capabilities(vision_model) else None,
                num_ctx=4096,
                num_predict=220,
            )
            text = (resp.get("message", {}).get("content", "") or "").strip()
            return text or "State: unknown\nTopScreen: (empty vision response)\nBottomScreen: unknown\nAnomalies: none"
        except Exception as exc:
            return f"State: unknown\nTopScreen: (vision error: {exc})\nBottomScreen: unknown\nAnomalies: none"

    @staticmethod
    def _sanitize_tool_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Task 3 guardrail: sanitize tool arguments before sending to melonDS."""
        cleaned = dict(args)
        if name == "inject_input":
            mode = str(cleaned.get("mode", "press")).lower()
            cleaned["mode"] = mode if mode in {"press", "hold", "release"} else "press"
            try:
                frames = int(cleaned.get("frames", 6))
            except (TypeError, ValueError):
                frames = 6
            cleaned["frames"] = max(1, min(120, frames))
            # Never accidentally close the DS lid unless explicitly set to True by a dedicated test
            cleaned["lid_closed"] = False
            # Avoid sending (0, 0) touchscreen taps when only pressing buttons
            has_buttons = bool(cleaned.get("buttons"))
            if has_buttons and cleaned.get("touch_x") == 0 and cleaned.get("touch_y") == 0:
                cleaned.pop("touch_x", None)
                cleaned.pop("touch_y", None)
                cleaned.pop("touch_release", None)
        return cleaned

    def run(self) -> int:
        mcp_tools = [t for t in self.mcp.start() if t["name"] in ACTIVE_MCP_TOOLS]
        self.all_tools = mcp_tools + LOCAL_META_TOOLS

        vision_model = self.args.vision_model or self.args.model
        brain_model = self.args.brain_model or self.args.model

        caps = self.ollama.get_capabilities(brain_model)
        self.native_tools = "tools" in caps
        self.think_param = (True if self.args.think else False) if "thinking" in caps else None
        self.log(
            f"Started BugHunter (3-task split): vision={vision_model} brain={brain_model} "
            f"native_tools={self.native_tools} think={self.think_param} tools={len(self.all_tools)}"
        )

        # Ensure any leftover lid_closed / held buttons from a prior session are cleared
        try:
            self._mcp_json("clear_input")
        except Exception:
            pass

        if self.args.rom:
            status = self._mcp_json("get_status")
            if not status.get("active"):
                self.log(f"Booting ROM: {self.args.rom}")
                self._mcp_json("load_rom", {"path": self.args.rom, "boot": True})
                time.sleep(1.5)

        self.regenerate_report()

        sys_content = SYSTEM_PROMPT if self.native_tools else build_prompt_tool_system(self.all_tools) + "\n\n" + SYSTEM_PROMPT
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_content}]
        ollama_tools = mcp_tools_to_ollama(self.all_tools) if self.native_tools else None

        local_names = {t["name"] for t in LOCAL_META_TOOLS}

        while not self.stop_requested:
            if self.args.max_turns > 0 and self.turn >= self.args.max_turns:
                break
            self.turn += 1

            try:
                status = self._mcp_json("get_status")
            except Exception as exc:
                self.log(f"Turn {self.turn}: get_status failed: {exc}")
                time.sleep(1.0)
                continue

            self._rom_name = status.get("rom_name") or self._rom_name
            frame = int(status.get("frame_count", 0))
            running = bool(status.get("running", False))
            watchdog_notes: list[str] = []

            if running and self._prev_frame is not None and frame == self._prev_frame:
                self._stalled_turns += 1
                if self._stalled_turns >= 3:
                    watchdog_notes.append(f"WATCHDOG: frame_count stalled at {frame} for {self._stalled_turns} turns while unpaused (possible softlock/freeze!).")
            else:
                self._stalled_turns = 0
            self._prev_frame = frame

            arm9_pc = "unknown"
            try:
                regs = self._mcp_json("get_registers", {"cpu": "arm9"})
                arm9_pc = regs.get("arm9", {}).get("pc", "unknown")
                if arm9_pc in ("0x00000000", "0x00000004", "0x0000000C", "0x00000010", "0xFFFF000C", "0xFFFF0010"):
                    watchdog_notes.append(f"WATCHDOG: ARM9 PC at potential exception vector {arm9_pc}!")
            except Exception:
                pass

            shot_b64 = ""
            screen_changed = True
            try:
                shot_b64, _ = self._capture_screenshot(self.latest_png)
                if shot_b64:
                    shot_hash = hashlib.sha256(base64.b64decode(shot_b64)).hexdigest()
                    if self._prev_shot_hash is not None and shot_hash == self._prev_shot_hash:
                        screen_changed = False
                        self._same_screen_streak += 1
                    else:
                        self._same_screen_streak = 0
                    self._prev_shot_hash = shot_hash
            except Exception as exc:
                watchdog_notes.append(f"Screenshot unavailable: {exc}")

            if self._same_screen_streak >= 2:
                watchdog_notes.append(
                    f"STUCK ALERT: Screenshot has NOT changed for {self._same_screen_streak} turns after '{self._last_action_summary}'! "
                    "DO NOT repeat that action. If in overworld, WALK in a new direction (`Up`/`Down`/`Left`/`Right` with `frames=25`). "
                    "Otherwise try `B`, `Start`, `X`, or tap a visible bottom-screen button."
                )
            if self._same_screen_streak >= 3:
                # Reset repetitive turn history so the model breaks out of self-imitation
                messages = [messages[0]]

            vision_report = self._observe_screen(
                vision_model,
                shot_b64,
                f"Turn {self.turn}, screen_changed={screen_changed}, same_streak={self._same_screen_streak}, last={self._last_action_summary}",
            )
            self.log(f"T{self.turn} [Vision]: {vision_report.replace(chr(10), ' | ')}")

            obs_text = (
                f"Turn {self.turn} | active={status.get('active')} running={running} frame={frame} "
                f"fps={status.get('fps'):.1f} arm9_pc={arm9_pc} screen_changed={screen_changed} "
                f"same_streak={self._same_screen_streak} findings={len(self.findings)}\n"
                f"Last Done: {self._last_action_summary}\n"
                f"--- Vision Observer ---\n{vision_report}"
            )
            if watchdog_notes:
                obs_text += "\n" + "\n".join(watchdog_notes)

            # Brain/Player operates on structured Vision + RAM telemetry (no raw image bloat)
            user_msg: dict[str, Any] = {"role": "user", "content": obs_text}
            messages.append(user_msg)
            messages = self._prune_history(messages)

            turn_actions: list[str] = []
            content = ""
            try:
                try:
                    resp = self.ollama.chat(
                        model=brain_model,
                        messages=messages,
                        tools=ollama_tools,
                        think=self.think_param,
                        num_ctx=self.args.num_ctx,
                        num_predict=512,
                    )
                except Exception as exc:
                    self.log(f"Turn {self.turn}: Ollama error: {exc}")
                    time.sleep(2.0)
                    continue

                assistant_msg = resp.get("message", {})
                content = assistant_msg.get("content", "") or ""
                raw_calls = assistant_msg.get("tool_calls") or []

                parsed_calls: list[dict[str, Any]] = []
                if self.native_tools and raw_calls:
                    for tc in raw_calls:
                        fn = tc.get("function", {})
                        targs = fn.get("arguments") or {}
                        if isinstance(targs, str):
                            try:
                                targs = json.loads(targs)
                            except json.JSONDecodeError:
                                targs = {}
                        parsed_calls.append({"name": fn.get("name", ""), "arguments": targs})
                elif not self.native_tools:
                    parsed_calls = parse_prompt_tool_calls(content)

                messages.append(assistant_msg)
                self.log_think(
                    turn=self.turn,
                    step=1,
                    obs_text=obs_text,
                    content=content,
                    thinking=str(assistant_msg.get("thinking") or ""),
                    tool_calls=parsed_calls,
                    done_reason=resp.get("done_reason"),
                )

                if not parsed_calls:
                    if content.strip():
                        self.log(f"Turn {self.turn}: model note: {content.strip()[:240]}")
                    elif assistant_msg.get("thinking"):
                        self.log(f"Turn {self.turn}: thinking truncated (done_reason={resp.get('done_reason')}): {str(assistant_msg.get('thinking'))[:180]}")
                else:
                    pending_imgs: list[str] = []
                    used_wait = False
                    max_inject_frames = 0
                    for call in parsed_calls:
                        tname = call["name"]
                        targs = self._sanitize_tool_args(tname, call["arguments"])
                        if tname == "take_screenshot" and "max_width" not in targs:
                            targs["max_width"] = self.args.screenshot_max_width
                        if tname == "wait_seconds":
                            used_wait = True
                        if tname == "inject_input":
                            max_inject_frames = max(max_inject_frames, int(targs.get("frames", 6)))

                        try:
                            if tname in local_names:
                                tool_res = self._handle_local_tool(tname, targs)
                            else:
                                tool_res = self.mcp.call_tool(tname, targs)
                        except Exception as exc:
                            tool_res = {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True}

                        text_parts = [b.get("text", "") for b in tool_res.get("content", []) if b.get("type") == "text"]
                        for b in tool_res.get("content", []):
                            if b.get("type") == "image" and b.get("data"):
                                pending_imgs.append(b["data"])

                        tool_text = "\n".join(text_parts) if text_parts else json.dumps(tool_res)
                        summary_line = f"T{self.turn}: {tname}({json.dumps(targs, separators=(',', ':'))[:120]}) -> {tool_text[:140]}"
                        turn_actions.append(f"{tname}({json.dumps(targs, separators=(',', ':'))})")
                        self.action_log.append(summary_line)
                        self.log(summary_line)

                        if self.native_tools:
                            messages.append({"role": "tool", "tool_name": tname, "content": tool_text})
                        else:
                            messages.append({"role": "user", "content": f"Tool `{tname}` result:\n{tool_text}"})

                    if pending_imgs:
                        messages.append({
                            "role": "user",
                            "content": "Fresh screenshot from take_screenshot:",
                            "images": pending_imgs,
                        })
                    messages = self._prune_history(messages)

                    if max_inject_frames > 0 and not used_wait:
                        settle_sec = max(0.35, max_inject_frames / 60.0 + 0.25)
                        time.sleep(settle_sec)
            except Exception as exc:
                self.log(f"Turn {self.turn}: unexpected error: {exc}")

            if turn_actions:
                self._last_action_summary = "; ".join(turn_actions)
            elif content.strip():
                self._last_action_summary = content.strip()[:160]

            if self.turn % 10 == 0:
                self.regenerate_report()

        self.regenerate_report()
        self.log(f"BugHunter stopped cleanly after {self.turn} turns. Report: {self.report_path}")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous Pokemon Pearl bug-hunting agent via Ollama + melonDS MCP.")
    parser.add_argument("--rom", help="Optional path to NDS ROM to load if emulator is not active.")
    parser.add_argument("--model", default="gemma3:4b", help="Default model for both Vision and Brain if not overridden.")
    parser.add_argument("--vision-model", default="", help="Multimodal model for Task 1 (See the game), e.g. gemma3:4b.")
    parser.add_argument("--brain-model", default="", help="Model for Task 2/3 (Decide, Bug-hunt, Play), e.g. gemma3:12b or gemma3:4b.")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--mcp-host", default="127.0.0.1")
    parser.add_argument("--mcp-port", type=int, default=7878)
    parser.add_argument("--report-dir", default="reports/pokemon_pearl_bugs")
    parser.add_argument("--max-turns", type=int, default=0, help="0 = roam continuously until stopped.")
    parser.add_argument("--screenshot-max-width", type=int, default=256)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    hunter = BugHunter(args)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        hunter.stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        return hunter.run()
    finally:
        hunter.mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
