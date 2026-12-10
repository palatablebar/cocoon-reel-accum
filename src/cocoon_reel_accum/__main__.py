"""Module execution entry point for `python3 -m cocoon_reel_accum`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    """Provide default demo subcommand when invoked without CLI arguments."""
    if argv is None:
        raw = list(sys.argv[1:])
    else:
        raw = list(argv)
    if not raw:
        default_cmd = os.environ.get("REEL_DEFAULT_COMMAND", "demo").strip() or "demo"
        return [default_cmd]
    return raw


def run_module_main(argv: Sequence[str] | None = None) -> int:
    """Delegate package module execution to the CLI runner."""
    normalized = _normalize_argv(argv)
    return main(normalized)


if __name__ == "__main__":
    raise SystemExit(run_module_main())
