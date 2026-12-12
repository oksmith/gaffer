"""Starts the dashboard with `marimo run`, so `uv run dashboard` replaces the full command."""

import os
import sys
from collections.abc import Callable
from pathlib import Path

DASHBOARD = Path(__file__).with_name("dashboard.py")


def main(argv: list[str] | None = None, *, exec_program: Callable[[str, list[str]], object] = os.execv) -> None:
    """Replace this process with `marimo run` on the dashboard, passing on any extra arguments (e.g. `--port`)."""
    extra = sys.argv[1:] if argv is None else argv
    # Replacing the process, rather than starting a child, leaves marimo to handle Ctrl-C itself.
    exec_program(sys.executable, [sys.executable, "-m", "marimo", "run", str(DASHBOARD), *extra])
