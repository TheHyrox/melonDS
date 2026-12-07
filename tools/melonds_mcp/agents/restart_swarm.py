#!/usr/bin/env python3
"""Stop any running melonDS swarm_runner and restart it in the background."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SWARM_SCRIPT = Path(__file__).resolve().parent / "swarm_runner.py"
LOG_PATH = REPO_ROOT / "reports" / "pearl_swarm" / "swarm_runner.log"

DEFAULT_WORKERS = 2
DEFAULT_BASE_PORT = 7878
DEFAULT_MODEL = os.environ.get("LLM_MODEL", os.environ.get("OLLAMA_MODEL", "qwen3:14b"))
DEFAULT_REFLECT_EVERY = 50
DEFAULT_SAVESTATE = "bootAfterStarterAndCaptureTutorialSaveState.mln"


def _pkill(pattern: str, sig: str = "TERM") -> None:
    subprocess.run(
        ["pkill", f"-{sig}", "-f", pattern],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) == 0


def stop_swarm(base_port: int, workers: int, timeout: float = 10.0) -> None:
    """Gracefully terminate swarm_runner.py and any lingering worker processes."""
    _pkill("swarm_runner.py", "TERM")
    deadline = time.monotonic() + timeout
    ports = [base_port + i for i in range(workers)]

    while time.monotonic() < deadline:
        if not any(_port_in_use("127.0.0.1", p) for p in ports):
            return
        time.sleep(0.3)

    # Clean up any orphaned child processes if swarm_runner did not exit in time.
    for pat in ("play_agent.py", "fast_explorer.py", "--mcp-port"):
        _pkill(pat, "TERM")
    time.sleep(1.5)
    for pat in ("swarm_runner.py", "play_agent.py", "fast_explorer.py", "--mcp-port"):
        _pkill(pat, "KILL")
    time.sleep(0.5)


def start_swarm(
    workers: int,
    base_port: int,
    model: str,
    reflect_every: int,
    savestate: str,
    provider: str = "auto",
    api_url: str = "",
    api_key: str = "",
    num_ctx: int = 8192,
) -> int:
    """Launch swarm_runner.py detached and return its PID."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        str(SWARM_SCRIPT),
        "--workers", str(workers),
        "--base-port", str(base_port),
        "--model", model,
        "--provider", provider,
        "--num-ctx", str(num_ctx),
        "--reflect-every", str(reflect_every),
        "--savestate", savestate,
    ]
    if api_url:
        cmd.extend(["--api-url", api_url])
    if api_key:
        cmd.extend(["--api-key", api_key])
    with LOG_PATH.open("ab") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    time.sleep(2.0)
    if proc.poll() is not None:
        raise RuntimeError(f"swarm_runner.py exited immediately with code {proc.returncode}; check {LOG_PATH}")
    return proc.pid


def main() -> int:
    parser = argparse.ArgumentParser(description="Restart the melonDS pearl swarm_runner.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--base-port", type=int, default=DEFAULT_BASE_PORT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", choices=["auto", "ollama", "openai", "gemini"], default=os.environ.get("LLM_PROVIDER", "auto"))
    parser.add_argument("--api-url", default=os.environ.get("LLM_API_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--reflect-every", type=int, default=DEFAULT_REFLECT_EVERY)
    parser.add_argument("--savestate", default=DEFAULT_SAVESTATE)
    args = parser.parse_args()

    stop_swarm(args.base_port, args.workers)
    pid = start_swarm(
        args.workers,
        args.base_port,
        args.model,
        args.reflect_every,
        args.savestate,
        provider=args.provider,
        api_url=args.api_url,
        api_key=args.api_key,
        num_ctx=args.num_ctx,
    )
    print(f"Restarted swarm_runner.py (pid={pid}), logging to {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
