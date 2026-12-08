#!/usr/bin/env python3
"""
Backwards-compatible Ollama <-> melonDS MCP Bridge shim.

All client, MCP transport, and tool-parsing logic now lives in `core/llm_client.py`.
This module re-exports the public symbols and preserves the standalone CLI entrypoint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

_CORE_DIR = Path(__file__).resolve().parent
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from llm_client import (  # noqa: E402, F401
    FENCED_JSON_RE,
    SERVER_PY,
    TOOL_CALL_TAG_RE,
    DirectEmulatorMCPAdapter,
    MCPStdioClient,
    OllamaClient,
    build_prompt_tool_system,
    create_llm_client,
    extract_tool_calls,
    mcp_tools_to_ollama,
    mcp_tools_to_openai_tools,
    parse_prompt_tool_calls,
)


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
        parsed_calls, assistant_msg, content = extract_tool_calls(resp, native_tools)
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
