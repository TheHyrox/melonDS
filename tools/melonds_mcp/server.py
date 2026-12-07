#!/usr/bin/env python3
"""
melonDS MCP Server (Stdio transport, zero external dependencies).

Bridges Model Context Protocol (MCP) JSON-RPC 2.0 over stdin/stdout to the
in-emulator TCP JSON-RPC 2.0 control server (`McpControlServer`).
Compatible with agy CLI, Gemini CLI, Claude Code, and Claude Desktop.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SERVER_NAME = "melonds-mcp"
SERVER_VERSION = "1.0.0"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)

DEFAULT_HOST = os.environ.get("MELONDS_MCP_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("MELONDS_MCP_PORT", "7878"))
DEFAULT_TIMEOUT = float(os.environ.get("MELONDS_MCP_TIMEOUT", "15.0"))

REPO_ROOT = Path(__file__).resolve().parents[2]


def log_stderr(msg: str) -> None:
    sys.stderr.write(f"[melonds-mcp] {msg}\n")
    sys.stderr.flush()


class EmulatorClient:
    """Thread-safe/auto-reconnecting newline-delimited JSON-RPC 2.0 TCP client."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._buf = b""
        self._next_id = 1

    def configure(self, host: str | None = None, port: int | None = None) -> None:
        new_host = host or self.host
        new_port = port if port is not None else self.port
        if new_host != self.host or new_port != self.port:
            self.close()
            self.host = new_host
            self.port = new_port

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._buf = b""

    def _ensure_connected(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        self._sock = sock
        self._buf = b""
        return sock

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload = json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }, separators=(",", ":")).encode("utf-8") + b"\n"

        last_err: Exception | None = None
        for attempt in range(2):
            try:
                sock = self._ensure_connected()
                sock.sendall(payload)
                return self._read_response(sock, req_id)
            except (OSError, ConnectionError, TimeoutError, ValueError) as exc:
                last_err = exc
                self.close()
                if attempt == 0:
                    continue
        raise RuntimeError(
            f"Failed to communicate with melonDS at {self.host}:{self.port}: {last_err}"
        )

    def _read_response(self, sock: socket.socket, expected_id: int) -> dict[str, Any]:
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                line = self._buf[:nl].strip()
                self._buf = self._buf[nl + 1:]
                if not line:
                    continue
                msg = json.loads(line.decode("utf-8"))
                if msg.get("id") != expected_id and msg.get("id") is not None:
                    continue
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    raise RuntimeError(f"Emulator error ({err.get('code')}): {err.get('message')}")
                return msg.get("result", {})

            chunk = sock.recv(65536)
            if not chunk:
                raise ConnectionError("Connection closed by melonDS")
            self._buf += chunk


def parse_address(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        addr = value
    elif isinstance(value, str):
        addr = int(value.strip(), 0)
    else:
        raise ValueError(f"Invalid address: {value!r}")
    if addr < 0 or addr > 0xFFFFFFFF:
        raise ValueError(f"Address out of 32-bit range: {addr:#x}")
    return addr


_TYPE_FORMATS: dict[str, tuple[str, int]] = {
    "u8": ("<B", 1),
    "s8": ("<b", 1),
    "u16": ("<H", 2),
    "s16": ("<h", 2),
    "u32": ("<I", 4),
    "s32": ("<i", 4),
}


def decode_memory_bytes(raw: bytes, fmt: str) -> Any:
    fmt = fmt.lower()
    if fmt == "hex":
        return raw.hex().upper()
    if fmt == "ascii":
        return "".join(chr(b) if 32 <= b < 127 else "." for b in raw)
    if fmt in _TYPE_FORMATS:
        struct_fmt, size = _TYPE_FORMATS[fmt]
        if len(raw) < size:
            raise ValueError(f"Need at least {size} bytes to decode {fmt}, got {len(raw)}")
        values = [struct.unpack_from(struct_fmt, raw, off)[0] for off in range(0, len(raw) - (len(raw) % size), size)]
        return values[0] if len(values) == 1 else values
    raise ValueError(f"Unsupported format: {fmt}")


def encode_typed_value(value: Any, val_type: str) -> str:
    val_type = val_type.lower()
    if val_type not in _TYPE_FORMATS:
        raise ValueError(f"Unsupported value type: {val_type}")
    struct_fmt, _ = _TYPE_FORMATS[val_type]
    if isinstance(value, str):
        int_val = int(value.strip(), 0)
    elif isinstance(value, int) and not isinstance(value, bool):
        int_val = value
    else:
        raise ValueError(f"Invalid integer value: {value!r}")
    return struct.pack(struct_fmt, int_val).hex().upper()


def find_melonds_binary() -> str | None:
    env_bin = os.environ.get("MELONDS_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    candidates = [
        REPO_ROOT / "build" / "melonDS.app" / "Contents" / "MacOS" / "melonDS",
        REPO_ROOT / "build" / "melonDS",
        REPO_ROOT / "build" / "melonDS.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)

    return shutil.which("melonDS")


def _prop(ptype: str, description: str, **extra: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"type": ptype, "description": description}
    d.update(extra)
    return d


TOOLS: list[dict[str, Any]] = [
    {
        "name": "connect",
        "description": "Connect (or reconnect) to a running melonDS instance's MCP control server and return its status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": _prop("string", "Control server host (default 127.0.0.1)."),
                "port": _prop("integer", "Control server TCP port (default 7878)."),
            },
        },
    },
    {
        "name": "launch_emulator",
        "description": "Launch melonDS in the background with the MCP control server enabled, optionally loading a ROM, and wait until connected.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rom_path": _prop("string", "Optional path to an NDS or GBA ROM file to boot."),
                "port": _prop("integer", "TCP port for the MCP control server (default: current configured port)."),
                "boot": _prop("string", "Firmware boot mode: 'auto', 'always', or 'never'."),
                "extra_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional extra CLI arguments passed to melonDS.",
                },
                "timeout_seconds": _prop("number", "Seconds to wait for the control server to accept connections (default 10)."),
            },
        },
    },
    {
        "name": "get_status",
        "description": "Get emulator status: running/paused state, frame count, FPS, ROM name, console type, lid state, and active MCP inputs.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "load_rom",
        "description": "Load and optionally boot an NDS ROM file (or archive) in the running emulator.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": _prop("string", "Absolute or relative path to the NDS ROM file."),
                "boot": _prop("boolean", "Whether to boot immediately (default true)."),
            },
            "required": ["path"],
        },
    },
    {
        "name": "pause",
        "description": "Pause emulation.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "resume",
        "description": "Resume emulation.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "reset",
        "description": "Reset the currently running DS/DSi system.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "step_frames",
        "description": "Advance emulation deterministically by N frames (1..600) while paused.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "count": _prop("integer", "Number of frames to step (default 1, max 600)."),
            },
        },
    },
    {
        "name": "step_action",
        "description": "Deterministically inject buttons/touch and step hold_frames + wait_frames synchronously while paused.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "buttons": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["A", "B", "Select", "Start", "Right", "Left", "Up", "Down", "R", "L", "X", "Y"],
                    },
                    "description": "DS buttons to hold during hold_frames.",
                },
                "touch_x": _prop("integer", "Touchscreen X coordinate (0..255)."),
                "touch_y": _prop("integer", "Touchscreen Y coordinate (0..191)."),
                "touch_release": _prop("boolean", "Set true to release touchscreen."),
                "hold_frames": _prop("integer", "Frames to hold input (0..600)."),
                "wait_frames": _prop("integer", "Additional frames to advance after releasing input (0..600)."),
                "resume_after": _prop("boolean", "Resume emulation after stepping (default false)."),
            },
        },
    },
    {
        "name": "set_speed",
        "description": "Toggle fast-forward or frame-rate limiting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fast_forward": _prop("boolean", "Enable or disable fast-forward."),
                "limit_fps": _prop("boolean", "Enable or disable FPS limiting."),
            },
        },
    },
    {
        "name": "read_memory",
        "description": "Read bytes from DS memory (ARM9, ARM7, Main RAM, DTCM, or ITCM). Supports hex or typed integer/ASCII decoding.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "address": _prop("string", "32-bit address as hex string (e.g. '0x02000000') or integer string."),
                "length": _prop("integer", "Number of bytes to read (1..65536)."),
                "domain": _prop(
                    "string",
                    "Memory domain: 'arm9' (default), 'arm7', 'main_ram', 'dtcm', or 'itcm'.",
                    enum=["arm9", "arm7", "main_ram", "dtcm", "itcm"],
                ),
                "format": _prop(
                    "string",
                    "Output decode format: 'hex' (default), 'u8', 'u16', 'u32', 's8', 's16', 's32', or 'ascii'.",
                    enum=["hex", "u8", "u16", "u32", "s8", "s16", "s32", "ascii"],
                ),
            },
            "required": ["address", "length"],
        },
    },
    {
        "name": "read_memory_batch",
        "description": "Read multiple memory ranges in a single emulator thread lock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reads": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "address": _prop("string", "32-bit address."),
                            "length": _prop("integer", "Byte length (1..65536)."),
                            "domain": _prop("string", "Memory domain (default 'arm9')."),
                        },
                        "required": ["address", "length"],
                    },
                    "description": "List of 1..64 memory read descriptors.",
                },
            },
            "required": ["reads"],
        },
    },
    {
        "name": "write_memory",
        "description": "Write bytes or a typed integer value to DS memory (invalidates JIT cache automatically).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "address": _prop("string", "32-bit address as hex string (e.g. '0x02000000') or integer string."),
                "hex": _prop("string", "Hex string of bytes to write (e.g. 'AABBCCDD'). Provide either 'hex' or 'value'+'type'."),
                "value": _prop("integer", "Integer value to write (used with 'type')."),
                "type": _prop(
                    "string",
                    "Integer type for 'value': 'u8', 'u16', 'u32', 's8', 's16', or 's32' (little-endian).",
                    enum=["u8", "u16", "u32", "s8", "s16", "s32"],
                ),
                "domain": _prop(
                    "string",
                    "Memory domain: 'arm9' (default), 'arm7', 'main_ram', 'dtcm', or 'itcm'.",
                    enum=["arm9", "arm7", "main_ram", "dtcm", "itcm"],
                ),
            },
            "required": ["address"],
        },
    },
    {
        "name": "search_memory",
        "description": "Search DS Main RAM for a byte pattern, ASCII string, or typed integer value.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "hex": _prop("string", "Hex byte pattern to search for (1..256 bytes)."),
                "ascii": _prop("string", "ASCII string to search for."),
                "value": _prop("integer", "Integer value to search for (used with 'type')."),
                "type": _prop(
                    "string",
                    "Integer type for 'value': 'u8', 'u16', 'u32', 's8', 's16', or 's32'.",
                    enum=["u8", "u16", "u32", "s8", "s16", "s32"],
                ),
                "start_address": _prop("string", "Start address in Main RAM (default '0x02000000')."),
                "end_address": _prop("string", "End address in Main RAM (default end of Main RAM)."),
                "max_results": _prop("integer", "Maximum matches to return (default 100, max 1000)."),
            },
        },
    },
    {
        "name": "get_registers",
        "description": "Read ARM9 and/or ARM7 CPU registers (R0-R15, SP, LR, PC, CPSR).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cpu": _prop("string", "CPU to inspect: 'both' (default), 'arm9', or 'arm7'.", enum=["both", "arm9", "arm7"]),
            },
        },
    },
    {
        "name": "save_state",
        "description": "Save emulator state to a numbered slot (1..9) or a file path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slot": _prop("integer", "Savestate slot number (1..9)."),
                "path": _prop("string", "Custom file path for the savestate."),
            },
        },
    },
    {
        "name": "load_state",
        "description": "Load emulator state from a numbered slot (1..9) or a file path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slot": _prop("integer", "Savestate slot number (1..9)."),
                "path": _prop("string", "Custom file path for the savestate."),
            },
        },
    },
    {
        "name": "undo_state_load",
        "description": "Undo the most recent savestate load.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "inject_input",
        "description": "Inject DS button presses, touchscreen taps, or lid open/close state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "buttons": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["A", "B", "Select", "Start", "Right", "Left", "Up", "Down", "R", "L", "X", "Y"],
                    },
                    "description": "DS buttons to press, hold, or release.",
                },
                "mode": _prop(
                    "string",
                    "Input mode: 'press' (auto-release after 'frames', default), 'hold' (until released), or 'release'.",
                    enum=["press", "hold", "release"],
                ),
                "frames": _prop("integer", "Duration in frames for 'press' mode (default 6, max 600)."),
                "touch_x": _prop("integer", "Touchscreen X coordinate (0..255)."),
                "touch_y": _prop("integer", "Touchscreen Y coordinate (0..191)."),
                "touch_release": _prop("boolean", "Set true to release touchscreen."),
                "lid_closed": _prop("boolean", "Set true to close DS lid, false to open."),
            },
        },
    },
    {
        "name": "clear_input",
        "description": "Release all MCP-injected buttons and touchscreen input.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "take_screenshot",
        "description": "Capture a PNG screenshot of the DS top, bottom, or both screens. Returns an image content block and optionally saves to disk.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "screen": _prop("string", "Which screen to capture: 'both' (default), 'top', or 'bottom'.", enum=["both", "top", "bottom"]),
                "max_width": _prop("integer", "Optional maximum width in pixels to downscale the PNG (useful for local VLMs)."),
                "save_path": _prop("string", "Optional file path to save the PNG image."),
            },
        },
    },
]


class MelonMcpServer:
    def __init__(self) -> None:
        self.client = EmulatorClient()
        self.initialized = False
        self._launched_procs: list[subprocess.Popen[Any]] = []

    def handle_tool_call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            content = self._dispatch_tool(name, args)
            return {"content": content, "isError": False}
        except Exception as exc:
            return {
                "content": [{"type": "text", "text": f"Error: {exc}"}],
                "isError": True,
            }

    def _text(self, data: Any) -> list[dict[str, Any]]:
        if isinstance(data, str):
            text = data
        else:
            text = json.dumps(data, indent=2)
        return [{"type": "text", "text": text}]

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
        if name == "connect":
            self.client.configure(host=args.get("host"), port=args.get("port"))
            self.client.close()
            status = self.client.call("get_status")
            return self._text({"connected": True, "host": self.client.host, "port": self.client.port, "status": status})

        if name == "launch_emulator":
            bin_path = find_melonds_binary()
            if not bin_path:
                raise RuntimeError("Could not locate melonDS executable. Set MELONDS_BIN or build melonDS first.")
            port = int(args.get("port", self.client.port))
            self.client.configure(port=port)
            cmd = [bin_path, "--mcp-port", str(port)]
            if "boot" in args and args["boot"]:
                cmd.extend(["--boot", str(args["boot"])])
            if args.get("extra_args"):
                cmd.extend(str(a) for a in args["extra_args"])
            if args.get("rom_path"):
                cmd.append(str(args["rom_path"]))

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self._launched_procs.append(proc)

            deadline = time.monotonic() + float(args.get("timeout_seconds", 10.0))
            last_err: Exception | None = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"melonDS exited early with code {proc.returncode}")
                try:
                    status = self.client.call("get_status")
                    return self._text({"launched": True, "pid": proc.pid, "port": port, "status": status})
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.2)
            raise RuntimeError(f"Timed out waiting for melonDS on port {port}: {last_err}")

        if name == "get_status":
            return self._text(self.client.call("get_status"))

        if name == "load_rom":
            params: dict[str, Any] = {"path": args["path"]}
            if "boot" in args:
                params["boot"] = bool(args["boot"])
            return self._text(self.client.call("load_rom", params))

        if name in ("pause", "resume", "reset", "undo_state_load", "clear_input"):
            return self._text(self.client.call(name))

        if name == "step_frames":
            params = {}
            if "count" in args:
                params["count"] = int(args["count"])
            return self._text(self.client.call("step_frames", params))

        if name == "step_action":
            params = {}
            if "buttons" in args and args["buttons"] is not None:
                btns = args["buttons"]
                if isinstance(btns, str):
                    params["buttons"] = [b.strip() for b in btns.split(",") if b.strip()]
                else:
                    params["buttons"] = [str(b) for b in btns]
            if args.get("touch_release"):
                params["touch"] = {"release": True}
            elif "touch_x" in args and "touch_y" in args:
                params["touch"] = {"x": int(args["touch_x"]), "y": int(args["touch_y"])}
            elif isinstance(args.get("touch"), dict):
                t = args["touch"]
                if t.get("release"):
                    params["touch"] = {"release": True}
                elif "x" in t and "y" in t:
                    params["touch"] = {"x": int(t["x"]), "y": int(t["y"])}
            if "hold_frames" in args and args["hold_frames"] is not None:
                params["hold_frames"] = int(args["hold_frames"])
            if "wait_frames" in args and args["wait_frames"] is not None:
                params["wait_frames"] = int(args["wait_frames"])
            if "resume_after" in args:
                params["resume_after"] = bool(args["resume_after"])
            return self._text(self.client.call("step_action", params))

        if name == "set_speed":
            params = {}
            if "fast_forward" in args:
                params["fast_forward"] = bool(args["fast_forward"])
            if "limit_fps" in args:
                params["limit_fps"] = bool(args["limit_fps"])
            return self._text(self.client.call("set_speed", params))

        if name == "read_memory":
            addr = parse_address(args["address"])
            length = int(args["length"])
            domain = args.get("domain", "arm9")
            fmt = args.get("format", "hex")
            res = self.client.call("read_memory", {"address": addr, "length": length, "domain": domain})
            raw = bytes.fromhex(res["hex"])
            if fmt != "hex":
                res["value"] = decode_memory_bytes(raw, fmt)
                res["format"] = fmt
            return self._text(res)

        if name == "read_memory_batch":
            reads_in = args.get("reads") or []
            reads_out = []
            for r in reads_in:
                reads_out.append({
                    "address": parse_address(r["address"]),
                    "length": int(r["length"]),
                    "domain": str(r.get("domain", "arm9")),
                })
            return self._text(self.client.call("read_memory_batch", {"reads": reads_out}))

        if name == "write_memory":
            addr = parse_address(args["address"])
            domain = args.get("domain", "arm9")
            if "hex" in args and args["hex"]:
                hex_str = str(args["hex"])
            elif "value" in args and "type" in args:
                hex_str = encode_typed_value(args["value"], args["type"])
            else:
                raise ValueError("Provide either 'hex' or both 'value' and 'type'")
            return self._text(self.client.call("write_memory", {"address": addr, "hex": hex_str, "domain": domain}))

        if name == "search_memory":
            if "hex" in args and args["hex"]:
                hex_pat = str(args["hex"])
            elif "ascii" in args and args["ascii"] is not None:
                hex_pat = args["ascii"].encode("utf-8").hex().upper()
            elif "value" in args and "type" in args:
                hex_pat = encode_typed_value(args["value"], args["type"])
            else:
                raise ValueError("Provide 'hex', 'ascii', or both 'value' and 'type'")

            params = {"hex": hex_pat}
            if "start_address" in args:
                params["start_address"] = parse_address(args["start_address"])
            if "end_address" in args:
                params["end_address"] = parse_address(args["end_address"])
            if "max_results" in args:
                params["max_results"] = int(args["max_results"])
            return self._text(self.client.call("search_memory", params))

        if name == "get_registers":
            params = {}
            if "cpu" in args:
                params["cpu"] = args["cpu"]
            return self._text(self.client.call("get_registers", params))

        if name in ("save_state", "load_state"):
            params = {}
            if "slot" in args and args["slot"] is not None:
                params["slot"] = int(args["slot"])
            elif "path" in args and args["path"]:
                params["path"] = str(args["path"])
            else:
                raise ValueError("Provide either 'slot' (1..9) or 'path'")
            return self._text(self.client.call(name, params))

        if name == "inject_input":
            params = {}
            if "buttons" in args and args["buttons"] is not None:
                btns = args["buttons"]
                if isinstance(btns, str):
                    params["buttons"] = [b.strip() for b in btns.split(",") if b.strip()]
                else:
                    params["buttons"] = [str(b) for b in btns]
            if "mode" in args and args["mode"]:
                params["mode"] = str(args["mode"])
            if "frames" in args and args["frames"] is not None:
                params["frames"] = int(args["frames"])
            if args.get("touch_release"):
                params["touch"] = {"release": True}
            elif "touch_x" in args and "touch_y" in args:
                params["touch"] = {"x": int(args["touch_x"]), "y": int(args["touch_y"])}
            elif isinstance(args.get("touch"), dict):
                t = args["touch"]
                if t.get("release"):
                    params["touch"] = {"release": True}
                elif "x" in t and "y" in t:
                    params["touch"] = {"x": int(t["x"]), "y": int(t["y"])}
            if "lid_closed" in args:
                params["lid"] = bool(args["lid_closed"])
            return self._text(self.client.call("inject_input", params))

        if name == "take_screenshot":
            params: dict[str, Any] = {"screen": args.get("screen", "both")}
            if "max_width" in args and args["max_width"] is not None:
                params["max_width"] = int(args["max_width"])
            res = self.client.call("take_screenshot", params)
            b64 = res["data_base64"]
            saved_path = None
            if args.get("save_path"):
                out_path = Path(args["save_path"]).expanduser()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(base64.b64decode(b64))
                saved_path = str(out_path)

            summary = {
                "width": res["width"],
                "height": res["height"],
                "screen": res["screen"],
            }
            if saved_path:
                summary["saved_path"] = saved_path

            return [
                {"type": "image", "data": b64, "mimeType": res.get("mime_type", "image/png")},
                {"type": "text", "text": json.dumps(summary)},
            ]

        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            client_version = params.get("protocolVersion", SUPPORTED_PROTOCOL_VERSIONS[0])
            proto_version = (
                client_version
                if client_version in SUPPORTED_PROTOCOL_VERSIONS
                else SUPPORTED_PROTOCOL_VERSIONS[0]
            )
            self.initialized = True
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto_version,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            }

        if method in ("notifications/initialized", "notifications/cancelled"):
            return None

        if req_id is None:
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            result = self.handle_tool_call(tool_name, tool_args)
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}

        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def run_stdio() -> int:
    server = MelonMcpServer()
    for raw_line in sys.stdin.buffer:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line.decode("utf-8"))
        except Exception as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.buffer.write(json.dumps(err, separators=(",", ":")).encode("utf-8") + b"\n")
            sys.stdout.buffer.flush()
            continue

        resp = server.handle_request(msg)
        if resp is not None:
            sys.stdout.buffer.write(json.dumps(resp, separators=(",", ":")).encode("utf-8") + b"\n")
            sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stdio())
