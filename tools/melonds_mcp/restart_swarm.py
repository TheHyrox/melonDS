#!/usr/bin/env python3
"""Stop any running melonDS swarm_runner and restart it in the background."""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SWARM_SCRIPT = REPO_ROOT / "tools" / "melonds_mcp" / "swarm_runner.py"
LOG_PATH = REPO_ROOT / "reports" / "pearl_swarm" / "swarm_runner.log"

DEFAULT_WORKERS = 2
DEFAULT_BASE_PORT = 7878
DEFAULT_MODEL = "qwen3-vl:8b"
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
    _pkill("tools/melonds_mcp/swarm_runner.py", "TERM")
    deadline = time.monotonic() + timeout
    ports = [base_port + i for i in range(workers)]

    while time.monotonic() < deadline:
        if not any(_port_in_use("127.0.0.1", p) for p in ports):
            return
        time.sleep(0.3)

    # Clean up any orphaned child processes if swarm_runner did not exit in time.
    for pat in ("tools/melonds_mcp/play_agent.py", "tools/melonds_mcp/fast_explorer.py", "--mcp-port"):
        _pkill(pat, "TERM")
    time.sleep(1.5)
    for pat in ("tools/melonds_mcp/swarm_runner.py", "tools/melonds_mcp/play_agent.py", "tools/melonds_mcp/fast_explorer.py", "--mcp-port"):
        _pkill(pat, "KILL")
    time.sleep(0.5)


def start_swarm(
    workers: int,
    base_port: int,
    model: str,
    reflect_every: int,
    savestate: str,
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
        "--reflect-every", str(reflect_every),
        "--savestate", savestate,
    ]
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
    parser.add_argument("--reflect-every", type=int, default=DEFAULT_REFLECT_EVERY)
    parser.add_argument("--savestate", default=DEFAULT_SAVESTATE)
    args = parser.parse_args()

    stop_swarm(args.base_port, args.workers)
    pid = start_swarm(args.workers, args.base_port, args.model, args.reflect_every, args.savestate)
    print(f"Restarted swarm_runner.py (pid={pid}), logging to {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
