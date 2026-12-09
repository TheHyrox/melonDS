#!/usr/bin/env python3
"""Unified test suite runner delegating to focused test modules."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_fixtures import FakeMCPClient, FakeOllamaClient  # noqa: F401
import test_battle
import test_explorer
import test_navigator
import test_state_builder


def main() -> int:
    test_navigator.main()
    test_battle.main()
    test_state_builder.main()
    test_explorer.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
