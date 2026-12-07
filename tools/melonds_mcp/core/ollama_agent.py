#!/usr/bin/env python3
"""
Ollama <-> melonDS MCP Bridge Agent (zero external dependencies).

Spawns `tools/melonds_mcp/server.py` over MCP stdio, connects to a local
Ollama server (e.g. `qwen2.5vl:7b`), and runs an interactive or one-shot
tool-calling + vision loop.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"

TOOL_CALL_TAG_RE = re.compile(r"(?:<|```)?tool_call>\s*(\{.*?\})\s*(?:</tool_call>|```)?", re.DOTALL)
FENCED_JSON_RE = re.compile(r"```(?:json|tool_call>?)?\s*(\{.*?\})\s*```", re.DOTALL)


class MCPStdioClient:
    """Minimal MCP stdio client speaking JSON-RPC 2.0 to server.py."""

    def __init__(self, host: str, port: int, server_path: Path = SERVER_PY) -> None:
        env = os.environ.copy()
        env["MELONDS_MCP_HOST"] = host
        env["MELONDS_MCP_PORT"] = str(port)
        self.proc = subprocess.Popen(
            [sys.executable, str(server_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self._next_id = 1
        self.tools: list[dict[str, Any]] = []

    def _rpc(self, method: str, params: dict[str, Any] | None = None, notify: bool = False) -> Any:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            msg["id"] = self._next_id
            self._next_id += 1
        self.proc.stdin.write(json.dumps(msg, separators=(",", ":")).encode("utf-8") + b"\n")
        self.proc.stdin.flush()
        if notify:
            return None
        line = self.proc.stdout.readline()
        if not line:
            stderr = self.proc.stderr.read().decode(errors="replace") if self.proc.stderr else ""
            raise RuntimeError(f"MCP server closed unexpectedly: {stderr}")
        resp = json.loads(line.decode("utf-8"))
        if "error" in resp and resp["error"] is not None:
            raise RuntimeError(f"MCP error: {resp['error']}")
        return resp.get("result")

    def start(self) -> list[dict[str, Any]]:
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "melonds-ollama-agent", "version": "1.0.0"},
            },
        )
        self._rpc("notifications/initialized", notify=True)
        res = self._rpc("tools/list")
        self.tools = res.get("tools", [])
        return self.tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._rpc("tools/call", {"name": name, "arguments": arguments or {}})

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=3)


class DirectEmulatorMCPAdapter:
    """Direct TCP adapter to melonDS McpControlServer without spawning a server.py subprocess."""

    def __init__(self, host: str, port: int) -> None:
        mcp_root = str(SERVER_PY.parent)
        if mcp_root not in sys.path:
            sys.path.insert(0, mcp_root)
        from server import MelonMcpServer, TOOLS

        self._server = MelonMcpServer()
        self._server.client.configure(host=host, port=port)
        self.tools: list[dict[str, Any]] = list(TOOLS)

    def start(self) -> list[dict[str, Any]]:
        self._server.client.call("get_status")
        return self.tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._server.handle_tool_call(name, arguments or {})

    def close(self) -> None:
        self._server.client.close()


def mcp_tools_to_ollama(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for t in tools:
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
                },
            }
        )
    return converted


def _extract_balanced_json_after_marker(text: str) -> list[str]:
    """Extract balanced JSON objects following tool_call> markers even if closing tags are missing."""
    out: list[str] = []
    for m in re.finditer(r"(?:<|```)?tool_call>\s*\{", text):
        start = text.find("{", m.start())
        if start < 0:
            continue
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        out.append(text[start : idx + 1])
                        break
    return out


def parse_prompt_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract tool calls from <tool_call>{...}</tool_call>, ```tool_call>{...}, or fenced JSON blocks."""
    calls: list[dict[str, Any]] = []
    matches = _extract_balanced_json_after_marker(text)
    if not matches:
        matches = TOOL_CALL_TAG_RE.findall(text)
    if not matches:
        # Only fall back to fenced JSON if it looks like a tool call object
        for block in FENCED_JSON_RE.findall(text):
            if '"name"' in block:
                matches.append(block)

    for raw in matches:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append({"name": obj["name"], "arguments": args})
    return calls


def build_prompt_tool_system(tools: list[dict[str, Any]]) -> str:
    lines = [
        "You are an AI assistant controlling the melonDS Nintendo DS/DSi emulator via MCP tools.",
        "To call a tool, output ONLY a <tool_call> block with valid JSON containing \"name\" and \"arguments\":",
        "<tool_call>{\"name\": \"get_status\", \"arguments\": {}}</tool_call>",
        "You may emit one or more <tool_call> blocks, then wait for tool results before answering the user.",
        "Available tools:",
    ]
    for t in tools:
        schema = t.get("inputSchema", {})
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        param_desc = ", ".join(
            f"{k}{'*' if k in required else ''} ({v.get('type', 'any')})"
            for k, v in props.items()
        )
        lines.append(f"- {t['name']}({param_desc}): {t.get('description', '')}")
    return "\n".join(lines)


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code} on {path}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc

    def show_model(self, model: str) -> dict[str, Any]:
        return self._post("/api/show", {"model": model})

    def get_capabilities(self, model: str) -> set[str]:
        try:
            info = self.show_model(model)
            caps = info.get("capabilities", [])
            return set(caps) if isinstance(caps, list) else set()
        except Exception:
            return set()

    def supports_native_tools(self, model: str) -> bool:
        return "tools" in self.get_capabilities(model)

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        think: bool | None = None,
        num_ctx: int = 8192,
        num_predict: int = 512,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": num_ctx, "num_predict": num_predict},
        }
        if tools:
            payload["tools"] = tools
        if think is not None:
            payload["think"] = think
        return self._post("/api/chat", payload)


def run_agent_turn(
    ollama: OllamaClient,
    mcp: MCPStdioClient,
    model: str,
    messages: list[dict[str, Any]],
    native_tools: bool,
    screenshot_max_width: int,
    max_steps: int,
    verbose: bool,
    think: bool | None = None,
) -> str:
    ollama_tools = mcp_tools_to_ollama(mcp.tools) if native_tools else None

    for step in range(max_steps):
        resp = ollama.chat(model=model, messages=messages, tools=ollama_tools, think=think)
        assistant_msg = resp.get("message", {})
        content = assistant_msg.get("content", "") or ""
        raw_tool_calls = assistant_msg.get("tool_calls") or []

        parsed_calls: list[dict[str, Any]] = []
        if native_tools and raw_tool_calls:
            for tc in raw_tool_calls:
                fn = tc.get("function", {})
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                parsed_calls.append({"name": fn.get("name", ""), "arguments": args})
        elif not native_tools:
            parsed_calls = parse_prompt_tool_calls(content)

        messages.append(assistant_msg)

        if not parsed_calls:
            return content

        if verbose:
            sys.stderr.write(f"[step {step + 1}] tool calls: {json.dumps(parsed_calls)}\n")

        pending_images: list[str] = []
        for call in parsed_calls:
            tname = call["name"]
            targs = dict(call["arguments"])
            if tname == "take_screenshot" and screenshot_max_width > 0 and "max_width" not in targs:
                targs["max_width"] = screenshot_max_width

            mcp_res = mcp.call_tool(tname, targs)
            text_parts: list[str] = []
            for block in mcp_res.get("content", []):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif block.get("type") == "image" and block.get("data"):
                    pending_images.append(block["data"])

            tool_text = "\n".join(text_parts) if text_parts else json.dumps(mcp_res)
            if verbose:
                sys.stderr.write(f"[tool {tname}] -> {tool_text[:300]}\n")

            if native_tools:
                messages.append({"role": "tool", "tool_name": tname, "content": tool_text})
            else:
                messages.append({"role": "user", "content": f"Tool `{tname}` result:\n{tool_text}"})

        if pending_images:
            messages.append(
                {
                    "role": "user",
                    "content": "Here is the captured DS screenshot from take_screenshot. Inspect it and continue.",
                    "images": pending_images,
                }
            )

    return "(Reached max_steps without a final response)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Connect an Ollama VLM (e.g. gemma3:12b, gemma3:4b) to melonDS MCP.")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "gemma3:12b"))
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    parser.add_argument("--mcp-host", default=os.environ.get("MELONDS_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--mcp-port", type=int, default=int(os.environ.get("MELONDS_MCP_PORT", "7878")))
    parser.add_argument("--tool-mode", choices=["auto", "native", "prompt"], default="auto")
    parser.add_argument("--screenshot-max-width", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--think", action="store_true", help="Enable extended thinking mode for reasoning models (slower).")
    parser.add_argument("--prompt", help="Run a single prompt and exit.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    ollama = OllamaClient(args.ollama_url)
    mcp = MCPStdioClient(args.mcp_host, args.mcp_port)
    try:
        tools = mcp.start()
        caps = ollama.get_capabilities(args.model)
        if args.tool_mode == "auto":
            native_tools = "tools" in caps
        else:
            native_tools = args.tool_mode == "native"
        think_param: bool | None = (True if args.think else False) if "thinking" in caps else None

        if args.verbose:
            sys.stderr.write(
                f"[ollama-agent] model={args.model} native_tools={native_tools} think={think_param} mcp_tools={len(tools)}\n"
            )

        sys_prompt = (
            "You are an AI assistant controlling the melonDS Nintendo DS/DSi emulator via tools. "
            "Use tools to inspect emulator status, memory, registers, savestates, inputs, and screenshots."
            if native_tools
            else build_prompt_tool_system(tools)
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

        if args.prompt:
            messages.append({"role": "user", "content": args.prompt})
            answer = run_agent_turn(
                ollama=ollama,
                mcp=mcp,
                model=args.model,
                messages=messages,
                native_tools=native_tools,
                screenshot_max_width=args.screenshot_max_width,
                max_steps=args.max_steps,
                verbose=args.verbose,
                think=think_param,
            )
            print(answer)
            return 0

        print(f"Connected {args.model} to melonDS MCP ({args.mcp_host}:{args.mcp_port}). Type 'exit' to quit.")
        while True:
            try:
                user_input = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break
            messages.append({"role": "user", "content": user_input})
            answer = run_agent_turn(
                ollama=ollama,
                mcp=mcp,
                model=args.model,
                messages=messages,
                native_tools=native_tools,
                screenshot_max_width=args.screenshot_max_width,
                max_steps=args.max_steps,
                verbose=args.verbose,
                think=think_param,
            )
            print(f"\n{answer}")
        return 0
    finally:
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
