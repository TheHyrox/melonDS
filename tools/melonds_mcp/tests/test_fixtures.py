#!/usr/bin/env python3
"""Shared test fixtures, sys.path setup, and mock clients for melonds_mcp tests."""

from __future__ import annotations

import base64
import json
import struct
import sys
from pathlib import Path
from typing import Any

_MCP_ROOT = Path(__file__).resolve().parents[1]
for _p in (_MCP_ROOT, _MCP_ROOT / "core", _MCP_ROOT / "agents", _MCP_ROOT / "training", _MCP_ROOT / "ui", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class FakeMCPClient:
    """In-memory mock MCP client supporting read_memory, inject_input, save_state, pause, resume, take_screenshot."""

    def __init__(self) -> None:
        self.ram: bytearray = bytearray(0x400000)  # 4 MB DS Main RAM (0x02000000..0x023FFFFF)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.on_inject: Any = None
        self._png_1x1 = base64.b64encode(
            base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
            )
        ).decode("ascii")

    def write_ram(self, addr: int, data: bytes) -> None:
        off = addr - 0x02000000
        assert 0 <= off and off + len(data) <= len(self.ram), f"Out of range write: {hex(addr)}"
        self.ram[off : off + len(data)] = data

    def write_u32(self, addr: int, val: int) -> None:
        self.write_ram(addr, struct.pack("<I", val))

    def write_u16(self, addr: int, val: int) -> None:
        self.write_ram(addr, struct.pack("<H", val))

    def write_s16(self, addr: int, val: int) -> None:
        self.write_ram(addr, struct.pack("<h", val))

    def write_u8(self, addr: int, val: int) -> None:
        self.write_ram(addr, bytes([val & 0xFF]))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        self.calls.append((name, args))

        if name == "read_memory":
            addr = int(str(args["address"]), 0)
            length = int(args["length"])
            off = addr - 0x02000000
            if off < 0 or off + length > len(self.ram):
                return {"isError": True, "content": [{"type": "text", "text": "Out of range"}]}
            raw = bytes(self.ram[off : off + length])
            return {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps({"hex": raw.hex().upper()})}],
            }

        if name == "inject_input":
            if self.on_inject is not None:
                self.on_inject(args)
            return {"isError": False, "content": [{"type": "text", "text": json.dumps({"ok": True})}]}

        if name == "save_state":
            p = Path(args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"MOCK_ML1")
            return {"isError": False, "content": [{"type": "text", "text": json.dumps({"ok": True, "path": str(p)})}]}

        if name == "take_screenshot":
            return {
                "isError": False,
                "content": [
                    {"type": "image", "data": self._png_1x1, "mimeType": "image/png"},
                    {"type": "text", "text": json.dumps({"width": 256, "height": 384})},
                ],
            }

        return {"isError": False, "content": [{"type": "text", "text": json.dumps({"ok": True})}]}


class FakeOllamaClient:
    """Mock Ollama client returning scripted tool calls or reflection JSON."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.requests: list[list[dict[str, Any]]] = []

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
        think: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.requests.append(messages)
        if not self.responses:
            return {"message": {"content": '<tool_call>{"name": "wait_seconds", "arguments": {"seconds": 0.5}}</tool_call>'}}
        return {"message": self.responses.pop(0)}
