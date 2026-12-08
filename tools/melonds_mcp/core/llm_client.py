#!/usr/bin/env python3
"""
Unified Provider-Agnostic LLM & MCP Client for melonDS Agents (zero pip dependencies).

Supports:
- Local or remote Ollama (`OllamaClient`, `RemoteOllamaClient`)
- OpenAI-compatible `/v1/chat/completions` (`OpenAICompatClient`: vLLM, llama.cpp, OpenAI, OpenRouter)
- Google Gemini REST API (`GeminiClient`: `gemini-2.5-flash`, `gemini-2.5-pro`, etc.)
- MCP transport (`MCPStdioClient`, `DirectEmulatorMCPAdapter`) and unified tool-call parsing/schema helpers

All LLM clients expose the same `.chat(...)`, `.get_capabilities(model)`, and
`.supports_native_tools(model)` interface.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"

TOOL_CALL_TAG_RE = re.compile(r"(?:<|```)?tool_call>\s*(\{.*?\})\s*(?:</tool_call>|```)?", re.DOTALL)
FENCED_JSON_RE = re.compile(r"```(?:json|tool_call>?)?\s*(\{.*?\})\s*```", re.DOTALL)


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach {url}: {exc}") from exc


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
                "clientInfo": {"name": "melonds-llm-agent", "version": "1.0.0"},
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


def mcp_tools_to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert MCP tool definitions to OpenAI/Ollama function-calling tool schemas."""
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


mcp_tools_to_ollama = mcp_tools_to_openai_tools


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


def extract_tool_calls(resp: dict[str, Any], native_tools: bool) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Normalize tool calls from any provider response (`OllamaClient`, `OpenAICompatClient`, `GeminiClient`)."""
    amsg = resp.get("message", {})
    cnt = amsg.get("content", "") or ""
    raw_tc = amsg.get("tool_calls") or []
    calls: list[dict[str, Any]] = []
    if native_tools and raw_tc:
        for tc in raw_tc:
            fn = tc.get("function", {})
            fn_args = fn.get("arguments") or {}
            if isinstance(fn_args, str):
                try:
                    fn_args = json.loads(fn_args)
                except json.JSONDecodeError:
                    fn_args = {}
            if not isinstance(fn_args, dict):
                fn_args = {}
            calls.append({"name": fn.get("name", ""), "arguments": fn_args})
    else:
        calls = parse_prompt_tool_calls(cnt)
    return calls, amsg, cnt


def build_prompt_tool_system(tools: list[dict[str, Any]]) -> str:
    """Build a prompt-based tool-calling system prompt for models without native tool support."""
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
    """Local or remote Ollama `/api/chat` client matching the unified LLM interface."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 300.0,
        api_key: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key.strip()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        return _http_post_json(f"{self.base_url}{path}", payload, headers=headers, timeout=self.timeout)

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
        temperature: float | None = None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {"num_ctx": int(num_ctx), "num_predict": int(num_predict)}
        if temperature is not None:
            options["temperature"] = float(temperature)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if tools:
            payload["tools"] = tools
        if think is not None:
            payload["think"] = think
        return self._post("/api/chat", payload)


class RemoteOllamaClient(OllamaClient):
    """Backwards-compatible alias for OllamaClient with Bearer auth support."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        api_key: str = "",
        timeout: float = 300.0,
    ) -> None:
        super().__init__(base_url=base_url, timeout=timeout, api_key=api_key)


class OpenAICompatClient:
    """OpenAI-compatible `/v1/chat/completions` client (vLLM, llama.cpp server, OpenAI, OpenRouter)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "",
        timeout: float = 300.0,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if cleaned.endswith("/chat/completions"):
            cleaned = cleaned[: -len("/chat/completions")]
        if not cleaned.endswith("/v1"):
            cleaned = f"{cleaned}/v1"
        self.base_url = cleaned
        self.api_key = api_key.strip()
        self.timeout = timeout

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        return _http_post_json(url, payload, headers=headers, timeout=self.timeout)

    def get_capabilities(self, model: str) -> set[str]:
        return {"tools"}

    def supports_native_tools(self, model: str) -> bool:
        return True

    @staticmethod
    def _convert_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            images = msg.get("images") or []
            if images and role == "user":
                parts: list[dict[str, Any]] = [{"type": "text", "text": str(content)}]
                for b64 in images:
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    })
                out.append({"role": role, "content": parts})
            else:
                out.append({"role": role, "content": str(content)})
        return out

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        think: bool | None = None,
        num_ctx: int = 8192,
        num_predict: int = 512,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._convert_messages(messages),
            "max_tokens": int(num_predict),
            "temperature": float(temperature),
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        raw = self._post_json(f"{self.base_url}/chat/completions", payload, headers)
        choices = raw.get("choices") or [{}]
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason") or "stop"

        norm_calls: list[dict[str, Any]] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            fn_args = fn.get("arguments") or {}
            if isinstance(fn_args, str):
                try:
                    fn_args = json.loads(fn_args)
                except json.JSONDecodeError:
                    fn_args = {}
            if not isinstance(fn_args, dict):
                fn_args = {}
            norm_calls.append({"function": {"name": fn.get("name", ""), "arguments": fn_args}})

        return {
            "message": {
                "role": "assistant",
                "content": msg.get("content") or "",
                "tool_calls": norm_calls,
                "thinking": msg.get("reasoning_content") or msg.get("thinking") or "",
            },
            "done_reason": "length" if finish_reason == "length" else "stop",
        }


def _clean_gemini_schema(schema: Any) -> Any:
    """Strip JSON-schema keys that Gemini functionDeclarations reject."""
    if isinstance(schema, dict):
        return {
            k: _clean_gemini_schema(v)
            for k, v in schema.items()
            if k not in ("additionalProperties", "$schema", "default")
        }
    if isinstance(schema, list):
        return [_clean_gemini_schema(item) for item in schema]
    return schema


class GeminiClient:
    """Google Gemini REST API client (`generateContent`) matching the unified LLM interface."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 300.0,
        min_interval_sec: float | None = None,
    ) -> None:
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        self.base_url = base_url.strip().rstrip("/")
        self.timeout = timeout
        if min_interval_sec is not None:
            self.min_interval_sec = float(min_interval_sec)
        else:
            self.min_interval_sec = float(os.environ.get("GEMINI_MIN_INTERVAL_SEC", "4.2"))
        self._last_request_ts: float = 0.0

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        return _http_post_json(url, payload, headers=headers, timeout=self.timeout)

    def get_capabilities(self, model: str) -> set[str]:
        return {"tools", "thinking"}

    def supports_native_tools(self, model: str) -> bool:
        return True

    @staticmethod
    def _build_payload(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        num_predict: int,
        *,
        model: str = "",
        think: bool | None = None,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            text = str(msg.get("content", ""))
            if role == "system":
                if text:
                    system_parts.append({"text": text})
                continue
            gem_role = "model" if role == "assistant" else "user"
            parts: list[dict[str, Any]] = []
            if text:
                parts.append({"text": text})
            for b64 in msg.get("images") or []:
                parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
            if parts:
                contents.append({"role": gem_role, "parts": parts})

        gen_cfg: dict[str, Any] = {
            "maxOutputTokens": int(num_predict),
            "temperature": float(temperature),
        }
        if think is not False:
            low_m = model.lower()
            if "gemini-3" in low_m or "gemini-4" in low_m:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "low", "includeThoughts": True}
            elif "gemini-2.5" in low_m or think is True:
                gen_cfg["thinkingConfig"] = {"includeThoughts": True}

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        if tools:
            decls: list[dict[str, Any]] = []
            for t in tools:
                fn = t.get("function") or {}
                decls.append({
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "parameters": _clean_gemini_schema(fn.get("parameters") or {"type": "object", "properties": {}}),
                })
            payload["tools"] = [{"functionDeclarations": decls}]

        return payload

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        think: bool | None = None,
        num_ctx: int = 8192,
        num_predict: int = 512,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        payload = self._build_payload(
            messages, tools, num_predict, model=model, think=think, temperature=temperature
        )
        url = f"{self.base_url}/models/{urllib.parse.quote(model, safe='')}:generateContent"
        if self.api_key:
            url = f"{url}?key={urllib.parse.quote(self.api_key, safe='')}"

        for attempt in range(3):
            if self.min_interval_sec > 0 and self._last_request_ts > 0.0:
                elapsed = time.monotonic() - self._last_request_ts
                if elapsed < self.min_interval_sec:
                    time.sleep(self.min_interval_sec - elapsed)
            self._last_request_ts = time.monotonic()
            try:
                raw = self._post_json(url, payload, headers={})
                break
            except RuntimeError as exc:
                msg = str(exc)
                is_transient = any(
                    code in msg for code in ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")
                )
                if is_transient and attempt < 2:
                    time.sleep(8.0 * (attempt + 1))
                    continue
                raise
        candidates = raw.get("candidates") or [{}]
        cand = candidates[0] if candidates else {}
        finish_reason = str(cand.get("finishReason") or "STOP").upper()
        parts = (cand.get("content") or {}).get("parts") or []

        text_chunks: list[str] = []
        thought_chunks: list[str] = []
        norm_calls: list[dict[str, Any]] = []
        for part in parts:
            if "text" in part:
                if part.get("thought"):
                    thought_chunks.append(str(part["text"]))
                else:
                    text_chunks.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"] or {}
                fn_args = fc.get("args") or {}
                if not isinstance(fn_args, dict):
                    fn_args = {}
                norm_calls.append({"function": {"name": fc.get("name", ""), "arguments": fn_args}})

        return {
            "message": {
                "role": "assistant",
                "content": "\n".join(text_chunks),
                "tool_calls": norm_calls,
                "thinking": "\n".join(thought_chunks),
            },
            "done_reason": "length" if finish_reason == "MAX_TOKENS" else "stop",
        }


def create_llm_client(
    *,
    provider: str = "auto",
    model: str = "",
    base_url: str = "",
    api_key: str = "",
    timeout: float = 300.0,
) -> OllamaClient | OpenAICompatClient | GeminiClient:
    """Instantiate the appropriate LLM client for Ollama, OpenAI/vLLM, or Gemini."""
    prov = (provider or "auto").strip().lower()
    url = (base_url or "").strip()
    mdl = (model or "").strip().lower()
    key = (api_key or os.environ.get("LLM_API_KEY", "")).strip()

    if prov == "auto":
        if mdl.startswith("gemini") or "generativelanguage.googleapis.com" in url:
            prov = "gemini"
        elif url.rstrip("/").endswith("/v1") or "openai.com" in url or "openrouter.ai" in url:
            prov = "openai"
        else:
            prov = "ollama"

    if prov == "gemini":
        gemini_url = url if (url and "11434" not in url) else "https://generativelanguage.googleapis.com/v1beta"
        return GeminiClient(
            api_key=key or os.environ.get("GEMINI_API_KEY", ""),
            base_url=gemini_url,
            timeout=timeout,
        )
    if prov == "openai":
        return OpenAICompatClient(
            base_url=url or os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
            api_key=key or os.environ.get("OPENAI_API_KEY", ""),
            timeout=timeout,
        )
    return RemoteOllamaClient(
        base_url=url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        api_key=key,
        timeout=timeout,
    )
