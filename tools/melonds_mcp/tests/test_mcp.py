#!/usr/bin/env python3
"""
Automated test suite for the melonDS MCP connector:
1. Stdio MCP protocol handshake, ping, and Gemini/Claude schema validation.
2. Mock TCP control server end-to-end tool tests (memory, registers, savestates, input, screenshot).
3. Live integration test against the built melonDS binary on an ephemeral port.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"
MELONDS_BIN = REPO_ROOT / "build" / "melonDS.app" / "Contents" / "MacOS" / "melonDS"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class McpSubprocessClient:
    def __init__(self, env_extra: dict[str, str] | None = None) -> None:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        self.proc = subprocess.Popen(
            [sys.executable, str(SERVER_PY)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self._id = 0

    def send(self, method: str, params: dict[str, Any] | None = None, notify: bool = False) -> dict[str, Any] | None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self._id += 1
            msg["id"] = self._id
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(msg).encode("utf-8") + b"\n")
        self.proc.stdin.flush()
        if notify:
            return None
        line = self.proc.stdout.readline()
        assert line, f"EOF from server; stderr={self.proc.stderr.read().decode() if self.proc.stderr else ''}"
        return json.loads(line.decode("utf-8"))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.send("tools/call", {"name": name, "arguments": arguments or {}})
        assert resp is not None and "result" in resp, f"Unexpected response: {resp}"
        return resp["result"]

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=5)


def check_no_forbidden_schema_keys(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in ("oneOf", "anyOf", "allOf"), f"Forbidden schema key {k!r} at {path}"
            check_no_forbidden_schema_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            check_no_forbidden_schema_keys(item, f"{path}[{idx}]")


class MockEmulatorServer:
    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.port = int(self.sock.getsockname()[1])
        self._stop = False
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self.sock.settimeout(0.2)
        while not self._stop:
            try:
                conn, _ = self.sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            buf = b""
            while not self._stop:
                data = conn.recv(65536)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    req = json.loads(line.decode("utf-8"))
                    method = req["method"]
                    params = req.get("params", {})
                    self.calls.append((method, params))
                    res = self._dispatch(method, params)
                    resp = {"jsonrpc": "2.0", "id": req["id"], "result": res}
                    conn.sendall(json.dumps(resp).encode("utf-8") + b"\n")

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "get_status":
            return {"version": "1.2", "active": True, "running": True, "paused": False, "frame_count": 120}
        if method == "read_memory":
            return {"address": "0x02000000", "domain": params.get("domain", "arm9"), "length": 4, "hex": "78563412"}
        if method == "write_memory":
            return {"ok": True, "address": "0x02000000", "domain": params.get("domain", "arm9"), "bytes_written": len(params["hex"]) // 2}
        if method == "search_memory":
            return {"matches": ["0x02001000"], "count": 1}
        if method == "get_registers":
            return {"arm9": {"pc": "0x02000100", "cpsr": "0x0000001F"}}
        if method in ("save_state", "load_state"):
            return {"ok": True, "path": f"/tmp/slot{params.get('slot', 1)}.ml1"}
        if method == "step_frames":
            return {"ok": True, "frames_stepped": params.get("count", 1), "frame_count": 125}
        if method == "inject_input":
            return {"ok": True, "buttons": params.get("buttons", []), "touch_active": "touch" in params}
        if method == "clear_input":
            return {"ok": True}
        if method == "take_screenshot":
            # Minimal 1x1 valid PNG
            png_1x1 = base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
            )
            return {
                "width": 256,
                "height": 384,
                "screen": params.get("screen", "both"),
                "mime_type": "image/png",
                "data_base64": base64.b64encode(png_1x1).decode("ascii"),
            }
        return {"ok": True}

    def close(self) -> None:
        self._stop = True
        self.sock.close()


def test_stdio_and_mock() -> None:
    mock = MockEmulatorServer()
    client = McpSubprocessClient({"MELONDS_MCP_PORT": str(mock.port)})
    try:
        init = client.send("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test-client", "version": "1.0"},
        })
        assert init is not None and init["result"]["protocolVersion"] == "2025-03-26"
        client.send("notifications/initialized", notify=True)

        ping = client.send("ping")
        assert ping is not None and ping["result"] == {}

        tools_resp = client.send("tools/list")
        assert tools_resp is not None
        tools = tools_resp["result"]["tools"]
        assert len(tools) == 21, f"Expected 21 tools, got {len(tools)}"
        for t in tools:
            check_no_forbidden_schema_keys(t["inputSchema"], t["name"])

        # Test tool calls
        st = client.call_tool("get_status")
        assert not st["isError"]
        assert json.loads(st["content"][0]["text"])["frame_count"] == 120

        rm = client.call_tool("read_memory", {"address": "0x02000000", "length": 4, "format": "u32"})
        assert not rm["isError"]
        assert json.loads(rm["content"][0]["text"])["value"] == 0x12345678

        wm = client.call_tool("write_memory", {"address": "0x02000000", "value": 4660, "type": "u16"})
        assert not wm["isError"]
        assert mock.calls[-1][1]["hex"] == "3412"

        sm = client.call_tool("search_memory", {"ascii": "NDS"})
        assert not sm["isError"]
        assert mock.calls[-1][1]["hex"] == "4E4453"

        regs = client.call_tool("get_registers", {"cpu": "arm9"})
        assert not regs["isError"]
        assert json.loads(regs["content"][0]["text"])["arm9"]["pc"] == "0x02000100"

        ss = client.call_tool("save_state", {"slot": 2})
        assert not ss["isError"]
        ls = client.call_tool("load_state", {"slot": 2})
        assert not ls["isError"]

        inp = client.call_tool("inject_input", {"buttons": ["A", "Start"], "touch_x": 100, "touch_y": 80, "frames": 10})
        assert not inp["isError"]
        assert json.loads(inp["content"][0]["text"])["buttons"] == ["A", "Start"]

        # Forgiving argument coercion for local VLMs
        inp2 = client.call_tool("inject_input", {"buttons": "Start", "touch": {"x": 10, "y": 20}})
        assert not inp2["isError"]
        assert mock.calls[-1][1]["buttons"] == ["Start"]
        assert mock.calls[-1][1]["touch"] == {"x": 10, "y": 20}

        sf = client.call_tool("step_frames", {"count": 5})
        assert not sf["isError"]

        ci = client.call_tool("clear_input")
        assert not ci["isError"]

        with tempfile.TemporaryDirectory() as td:
            shot_path = Path(td) / "shot.png"
            sc = client.call_tool("take_screenshot", {"screen": "both", "save_path": str(shot_path)})
            assert not sc["isError"]
            assert sc["content"][0]["type"] == "image"
            assert sc["content"][0]["mimeType"] == "image/png"
            assert shot_path.is_file() and shot_path.stat().st_size > 0
    finally:
        client.close()
        mock.close()
    print("[PASS] Stdio MCP protocol + schema validation + mock emulator tool tests")


def test_live_melonds() -> None:
    if not MELONDS_BIN.is_file():
        print(f"[SKIP] Live melonDS binary not found at {MELONDS_BIN}")
        return

    port = find_free_port()
    env = os.environ.copy()

    emu_proc = subprocess.Popen(
        [str(MELONDS_BIN), "--mcp-port", str(port), "--boot", "never"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    mcp = McpSubprocessClient({"MELONDS_MCP_PORT": str(port)})
    try:
        mcp.send("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "live-test", "version": "1.0"}})
        mcp.send("notifications/initialized", notify=True)

        deadline = time.monotonic() + 10.0
        connected_res = None
        while time.monotonic() < deadline:
            if emu_proc.poll() is not None:
                raise AssertionError(f"melonDS exited unexpectedly with code {emu_proc.returncode}")
            res = mcp.call_tool("connect", {"host": "127.0.0.1", "port": port})
            if not res["isError"]:
                connected_res = json.loads(res["content"][0]["text"])
                break
            time.sleep(0.2)

        assert connected_res is not None, "Timed out connecting to live melonDS McpControlServer"
        assert connected_res["connected"] is True
        assert connected_res["status"]["active"] is False

        st = mcp.call_tool("get_status")
        assert not st["isError"]
        assert json.loads(st["content"][0]["text"])["console_type"] in ("DS", "DSi")
        print(f"[PASS] Live melonDS McpControlServer integration test (port {port}, version {connected_res['status']['version']})")
    finally:
        mcp.close()
        emu_proc.terminate()
        try:
            emu_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            emu_proc.kill()
            emu_proc.wait(timeout=5)


def test_ollama_agent_helpers() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
    import ollama_agent
    import server

    ollama_tools = ollama_agent.mcp_tools_to_ollama(server.TOOLS)
    assert len(ollama_tools) == len(server.TOOLS)
    assert ollama_tools[0]["type"] == "function"
    assert "name" in ollama_tools[0]["function"]

    parsed = ollama_agent.parse_prompt_tool_calls(
        'Let me check.\n<tool_call>{"name": "get_status", "arguments": {}}</tool_call>'
    )
    assert parsed == [{"name": "get_status", "arguments": {}}]

    parsed_fenced = ollama_agent.parse_prompt_tool_calls(
        '```json\n{"name": "take_screenshot", "arguments": {"screen": "top"}}\n```'
    )
    assert parsed_fenced == [{"name": "take_screenshot", "arguments": {"screen": "top"}}]
    print("[PASS] Ollama agent helper tests (tool schema conversion + <tool_call> parser)")


def main() -> int:
    test_ollama_agent_helpers()
    test_stdio_and_mock()
    test_live_melonds()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
