#!/usr/bin/env python3
"""
Hybrid Multi-Instance Swarm Launcher for Pokémon Pearl.

Spawns N headless melonDS instances on consecutive MCP ports (isolated per-worker
ROM symlink + .sav copy), launches 1 VLM brain (`play_agent.py`) and N-1 fast
non-LLM explorer workers (`fast_explorer.py`) sharing one SQLite Knowledge Base.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
MCP_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
DEFAULT_ROM = REPO_ROOT / "games" / "Pokemon - Pearl Version (USA) (Rev 5).nds"
DEFAULT_STATE_DIR = REPO_ROOT / "reports" / "pearl_swarm"


def _find_melonds_bin() -> str:
    env_bin = os.environ.get("MELONDS_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for candidate in (
        REPO_ROOT / "build" / "melonDS",
        REPO_ROOT / "build" / "melonDS.app" / "Contents" / "MacOS" / "melonDS",
        REPO_ROOT / "build" / "melonDS.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("melonDS")
    if found:
        return found
    raise FileNotFoundError("Could not locate melonDS binary; set MELONDS_BIN or build melonDS first.")


def _prepare_worker_rom(rom_path: Path, worker_dir: Path) -> Path:
    worker_dir.mkdir(parents=True, exist_ok=True)
    dst_rom = worker_dir / rom_path.name
    if not dst_rom.exists():
        try:
            os.symlink(rom_path.resolve(), dst_rom)
        except OSError:
            shutil.copy2(rom_path.resolve(), dst_rom)
    src_sav = rom_path.with_suffix(".sav")
    dst_sav = dst_rom.with_suffix(".sav")
    if src_sav.is_file():
        if not dst_sav.exists() or src_sav.stat().st_mtime > dst_sav.stat().st_mtime:
            shutil.copy2(src_sav, dst_sav)
    return dst_rom


def _wait_for_port(host: str, port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"Timed out waiting for melonDS MCP port {host}:{port}")


def read_swarm_progress(state_dir: Path) -> dict[str, Any]:
    """Read shared best_checkpoint.json milestone progress for swarm monitoring."""
    meta_path = Path(state_dir) / "best_checkpoint.json"
    if not meta_path.is_file():
        return {"best_score": 0.0, "max_tier": 0, "map_id": None, "milestones": [], "maps": []}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "best_score": float(meta.get("best_score", 0.0)),
            "max_tier": int(meta.get("max_tier", 0)),
            "map_id": meta.get("map_id"),
            "milestones": list(meta.get("milestones", [])),
            "maps": list(meta.get("maps", [])),
        }
    except Exception:
        return {"best_score": 0.0, "max_tier": 0, "map_id": None, "milestones": [], "maps": []}


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch 1 VLM brain + N-1 fast explorer workers on headless melonDS.")
    parser.add_argument("--workers", type=int, default=2, help="Total melonDS instances (1 VLM + N-1 fast explorers).")
    parser.add_argument("--base-port", type=int, default=7878)
    parser.add_argument("--rom", default=str(DEFAULT_ROM))
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", os.environ.get("OLLAMA_MODEL", "qwen3:14b")))
    parser.add_argument("--provider", choices=["auto", "ollama", "openai", "gemini"], default=os.environ.get("LLM_PROVIDER", "auto"))
    parser.add_argument("--api-url", default=os.environ.get("LLM_API_URL", os.environ.get("OPENAI_BASE_URL", os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--headless", action="store_true", default=True, help="Run melonDS with QT_QPA_PLATFORM=offscreen.")
    parser.add_argument("--gui", action="store_true", help="Disable offscreen mode and show melonDS windows.")
    parser.add_argument("--no-screenshot", "--ram-only", dest="no_screenshot", action="store_true", help="Run VLM in RAM-only mode.")
    parser.add_argument("--think", dest="think", action="store_true", default=True, help="Enable thinking mode for reasoning models (default on).")
    parser.add_argument("--no-think", dest="think", action="store_false", help="Disable thinking mode.")
    parser.add_argument("--profile", help="GameProfile ID (e.g. pearl_usa_rev5, auto) or JSON path.")
    parser.add_argument("--reflect-every", type=int, default=50, help="Run VLM reflection every N turns.")
    parser.add_argument("--escalate-model", default=os.environ.get("ESCALATE_MODEL", ""), help="Stronger model to call when VLM is stuck.")
    parser.add_argument("--branch-n", type=int, default=1, help="Best-of-N savestate branching on stuck/decision turns.")
    parser.add_argument("--savestate", help="Optional .ml1/.mln savestate to load into every worker on startup.")
    parser.add_argument("--fresh-savestate", action="store_true", help="Ignore best_checkpoint.ml1 and load --savestate directly.")
    args = parser.parse_args()

    rom_path = Path(args.rom).resolve()
    if not rom_path.is_file():
        raise FileNotFoundError(f"ROM not found: {rom_path}")

    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    shared_db = state_dir / "agent_memory.sqlite"
    melonds_bin = _find_melonds_bin()

    procs: list[subprocess.Popen[Any]] = []
    stop_requested = False

    def _handle_sig(_s: int, _f: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        emu_env = os.environ.copy()
        if args.headless and not args.gui and sys.platform != "darwin":
            emu_env.setdefault("QT_QPA_PLATFORM", "offscreen")

        # 1. Spawn N melonDS instances
        checkpoint_path = state_dir / "best_checkpoint.ml1"
        if not args.fresh_savestate and checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0:
            savestate_path = str(checkpoint_path.resolve())
            print(f"[swarm] Resuming from checkpoint: {savestate_path}")
        else:
            savestate_path = str(Path(args.savestate).resolve()) if args.savestate else None
        if savestate_path and not Path(savestate_path).is_file():
            raise FileNotFoundError(f"Savestate not found: {savestate_path}")

        sys.path.insert(0, str(MCP_ROOT))
        from server import EmulatorClient

        emu_procs: dict[int, tuple[subprocess.Popen[Any], list[str], Path, Path]] = {}
        for idx in range(args.workers):
            port = args.base_port + idx
            wdir = state_dir / f"worker_{idx}"
            wrom = _prepare_worker_rom(rom_path, wdir)
            err_log = (wdir / "melonds_stderr.log").open("wb")
            emu_cmd = [melonds_bin, "--mcp-port", str(port), str(wrom)]
            proc = subprocess.Popen(
                emu_cmd,
                stdout=subprocess.DEVNULL,
                stderr=err_log,
                env=emu_env,
            )
            procs.append(proc)
            emu_procs[idx] = (proc, emu_cmd, wdir, wdir / "savestates")
            _wait_for_port("127.0.0.1", port)
            if savestate_path:
                time.sleep(0.3)
                EmulatorClient("127.0.0.1", port).call("load_state", {"path": savestate_path})
                print(f"[swarm] melonDS worker_{idx} listening on 127.0.0.1:{port} (loaded {Path(savestate_path).name})")
            else:
                print(f"[swarm] melonDS worker_{idx} listening on 127.0.0.1:{port} (pid={proc.pid})")

        # 2. Spawn VLM brain on worker_0
        worker_specs: list[tuple[str, list[str]]] = []
        vlm_cmd = [
            sys.executable,
            str(TOOLS_DIR / "play_agent.py"),
            "--model", args.model,
            "--provider", args.provider,
            "--api-url", args.api_url,
            "--num-ctx", str(args.num_ctx),
            "--mcp-port", str(args.base_port),
            "--worker-id", "vlm-0",
            "--memory-db", str(shared_db),
            "--savestate-dir", str(state_dir / "worker_0" / "savestates"),
            "--vis-html", str(state_dir / "map_view.html"),
            "--reflect-every", str(args.reflect_every),
            "--fast-forward",
            "--verbose",
        ]
        if args.no_screenshot:
            vlm_cmd.append("--no-screenshot")
        if args.think:
            vlm_cmd.append("--think")
        if args.profile:
            vlm_cmd.extend(["--profile", args.profile])
        if args.api_key:
            vlm_cmd.extend(["--api-key", args.api_key])
        if args.escalate_model:
            vlm_cmd.extend(["--escalate-model", args.escalate_model])
        if args.branch_n > 1:
            vlm_cmd.extend(["--branch-n", str(args.branch_n)])
        worker_specs.append(("vlm-0", vlm_cmd))
        worker_procs: dict[str, subprocess.Popen[Any]] = {}
        worker_restarts: dict[str, int] = {}
        p_vlm = subprocess.Popen(vlm_cmd)
        procs.append(p_vlm)
        worker_procs["vlm-0"] = p_vlm
        worker_restarts["vlm-0"] = 0
        print(f"[swarm] VLM brain (vlm-0) started on port {args.base_port}")

        # 3. Spawn N-1 FastExplorerWorkers
        for idx in range(1, args.workers):
            port = args.base_port + idx
            wid = f"fast-{idx}"
            fast_cmd = [
                sys.executable,
                str(TOOLS_DIR / "fast_explorer.py"),
                "--mcp-port", str(port),
                "--worker-id", wid,
                "--memory-db", str(shared_db),
                "--savestate-dir", str(state_dir / f"worker_{idx}" / "savestates"),
            ]
            if args.profile:
                fast_cmd.extend(["--profile", args.profile])
            worker_specs.append((wid, fast_cmd))
            p_fast = subprocess.Popen(fast_cmd)
            procs.append(p_fast)
            worker_procs[wid] = p_fast
            worker_restarts[wid] = 0
            print(f"[swarm] FastExplorer ({wid}) started on port {port}")

        print(f"[swarm] Running {args.workers} workers sharing {shared_db}. Press Ctrl+C to stop.")
        last_max_tier = -1
        last_milestones: tuple[str, ...] = ()
        while not stop_requested:
            for idx, (eproc, emu_cmd, wdir, sdir) in list(emu_procs.items()):
                if eproc.poll() is not None and not stop_requested:
                    port = args.base_port + idx
                    print(f"[swarm] melonDS worker_{idx} (port {port}) exited (code={eproc.returncode}); relaunching...")
                    err_log = (wdir / "melonds_stderr.log").open("ab")
                    new_eproc = subprocess.Popen(emu_cmd, stdout=subprocess.DEVNULL, stderr=err_log, env=emu_env)
                    procs.append(new_eproc)
                    emu_procs[idx] = (new_eproc, emu_cmd, wdir, sdir)
                    try:
                        _wait_for_port("127.0.0.1", port)
                        rings = sorted(sdir.glob("ring_*.ml1"), key=lambda p: p.stat().st_mtime, reverse=True) if sdir.is_dir() else []
                        ckpt = state_dir / "best_checkpoint.ml1"
                        restore_path = str(rings[0]) if rings else (str(ckpt) if ckpt.is_file() else savestate_path)
                        if restore_path:
                            time.sleep(0.3)
                            EmulatorClient("127.0.0.1", port).call("load_state", {"path": restore_path})
                            print(f"[swarm] melonDS worker_{idx} restored from {Path(restore_path).name}")
                    except Exception as exc:
                        print(f"[swarm] Failed to restore melonDS worker_{idx}: {exc}")

            for wid, cmd in worker_specs:
                proc = worker_procs[wid]
                rc = proc.poll()
                if rc is not None and not stop_requested:
                    if worker_restarts[wid] < 5:
                        worker_restarts[wid] += 1
                        print(f"[swarm] Worker {wid} exited (code={rc}); restarting ({worker_restarts[wid]}/5)...")
                        time.sleep(2.0)
                        new_proc = subprocess.Popen(cmd)
                        procs.append(new_proc)
                        worker_procs[wid] = new_proc
                    elif worker_restarts[wid] == 5:
                        print(f"[swarm] Worker {wid} exited (code={rc}); max restarts reached.")
                        worker_restarts[wid] = 6  # log once
            prog = read_swarm_progress(state_dir)
            cur_milestones = tuple(prog.get("milestones") or ())
            cur_tier = int(prog.get("max_tier", 0))
            if cur_tier > last_max_tier or cur_milestones != last_milestones:
                last_max_tier = cur_tier
                last_milestones = cur_milestones
                print(
                    f"[swarm] Milestone update: tier={cur_tier} map={prog.get('map_id')} "
                    f"score={prog.get('best_score')} milestones={list(cur_milestones)}"
                )
            time.sleep(1.0)
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
