#!/usr/bin/env python3
"""
Unified Multi-Provider LLM Connector for melonDS MCP Agents (zero pip dependencies).

Supports:
- Local or remote Ollama (`RemoteOllamaClient`, optional Bearer token for Colab tunnels)
- OpenAI-compatible `/v1/chat/completions` (`OpenAICompatClient`: vLLM on Colab, llama.cpp, OpenAI, OpenRouter)
- Google Gemini REST API (`GeminiClient`: `gemini-2.5-flash`, `gemini-2.5-pro`, etc.)

All clients expose the same `.chat(...)`, `.get_capabilities(model)`, and
`.supports_native_tools(model)` interface expected by `play_agent.py`.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ollama_agent import OllamaClient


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


class RemoteOllamaClient(OllamaClient):
    """OllamaClient with optional Bearer auth header for tunneled Colab/remote Ollama servers."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        api_key: str = "",
        timeout: float = 300.0,
    ) -> None:
        super().__init__(base_url=base_url, timeout=timeout)
        self.api_key = api_key.strip()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        return _http_post_json(f"{self.base_url}{path}", payload, headers=headers, timeout=self.timeout)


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
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._convert_messages(messages),
            "max_tokens": int(num_predict),
            "temperature": 0.2,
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
    """Google Gemini REST API client (`generateContent`) matching OllamaClient's interface."""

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
) -> RemoteOllamaClient | OpenAICompatClient | GeminiClient:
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
