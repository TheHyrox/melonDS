# AGENTS.md — Engineering Guidelines for `melonds_mcp`

Read this file completely before modifying any code in `melonds_mcp/`. These rules exist to prevent regressions, architectural bloat, and AI-agent loops.

---

## 1. Project Mission
Build an AI system capable of beating mainline Nintendo DS Pokémon games (Gen 4: DP/Pt/HGSS, Gen 5: BW/B2W2) from start to end, starting with **Pokémon Pearl (USA Rev.5)**.

The AI must reason about:
- **Progression & World:** Where to go next, story objectives, healing, shopping.
- **Battle & Team:** Matchups, catching, switching, item usage, team composition.

---

## 2. The Golden Rule: LLM = Strategist, Python = Hands & Eyes
- **NEVER** make the LLM output raw D-pad button sequences (`UP, UP, LEFT, A`) to navigate the overworld.
- **NEVER** let the LLM micromanage DS touch-screen coordinates or blind battle menus.
- **ALWAYS** handle pathfinding (A*/BFS), border crossing, collision avoidance, menu navigation, and damage math deterministically in Python.
- **ALWAYS** keep the LLM focused on high-level strategic choices: *which map/building to go to, which NPC to talk to, whether to fight/catch/switch/heal/run*.

---

## 3. Architecture & Module Boundaries
Do not dump new logic into `agents/play_agent.py`. Respect these strict boundaries:

- **Game-Specific Layer (Swappable per ROM/Gen):**
  - RAM reading & offsets (`core/pokemon_pearl_ram.py` -> game adapters via `core/game_profiles.py`)
  - Static game data (`data/*.json`: Pokédex, moves, type chart, map graphs)
  - Gen-specific UI/touch coordinates (`core/action_macros.py`)
- **Game-Agnostic Layer (Shared across all Gen 4 & Gen 5 games):**
  - Normalized `GameState` representation
  - Overworld pathfinder & border-crossing navigator
  - Battle math (`core/battle_engine.py`) & team planning (`core/team_architect.py`)
  - Unified LLM client (`core/llm_client.py`)
  - Loop detection & recovery (`core/watchdog.py`)

If you find yourself hardcoding a Pokémon Pearl memory address or map ID inside a shared planner or battle module, **STOP** and move it into `game_profiles.py` or `data/`.

---

## 4. Navigation & Map Graph Rules
- **Always distinguish `open_borders` from `warps`.** Seamless route/town transitions (e.g., Sandgem Town → Route 202) are walkable map edges, NOT door warps. Never present them in the same undifferentiated list to the LLM.
- **Verify transitions via RAM.** A map transition is only complete when `current_map_id` changes in RAM—not after an arbitrary number of steps.
- **Detect and break loops in code.** If the agent visits the same warp or fails the same navigation goal twice in a row, `watchdog.py` must inject an explicit failure reason and temporarily blacklist that action.

---

## 5. Battle & Macro Safety Rules
- **Hard-filter invalid actions before prompting.** If `pokeballs == 0` or `is_trainer_battle == True`, do not offer `capture` as a tool/action. Never rely on the prompt alone to stop an LLM from taking an illegal action.
- **No blind `sleep()` macros.** Every multi-step macro in `action_macros.py` or `battle_controller.py` must verify the resulting RAM state (menu phase, battle state, or dialogue state) and fail fast with a structured error code if desynced.

---

## 6. LLM Client & Context Rules
- **Single LLM Client:** All model backends (Ollama, Gemini, vLLM, etc.) must go through one unified client interface. Do not create separate agent loops per model provider.
- **High-Signal, Compact State:** Never dump raw RAM tables or unbounded chat logs into the prompt. Provide:
  1. Current map, coordinates, and typed exits (`Open Borders` vs `Warps`)
  2. Active story objective & key RAM event flags
  3. Compact party/battle matchup summary & essential bag counts
  4. Last 3 actions and their structured outcomes
- **Memory Store (`core/memory_store.py`):** Persist verified world facts and failure blacklists—not repetitive conversational transcripts that reinforce loops.

---

## 7. Swarm & Training Rules
- **Reward progression, not grinding loops.** Swarm workers (`fast_explorer.py`, `swarm_runner.py`) must prioritize new `map_id` discovery and RAM story/badge milestones over unbounded tile/XP farming on a single route.
- **Garbage in, garbage out.** Never export stalled or looping runs via `training/export_training_data.py` for fine-tuning.

---

## 8. Code Hygiene & Anti-Overwork Rules
- **Stay strictly in scope.** Only edit files directly required by the current task/phase. Do not perform unrequested rewrites of unrelated modules.
- **Keep files modular.** No single Python file should grow into a multi-thousand-line monolith.
- **Run tests before finishing.** Always verify changes against `tests/test_mcp.py` and `tests/test_agent_suite.py` (and add a targeted test for any bug you fix).
- **No bytecode in Git.** Never commit `__pycache__/` or `*.pyc` files.