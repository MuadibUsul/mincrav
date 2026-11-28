#!/usr/bin/env python3
"""Universal Agent CLI Entrypoint (`python studio.py ...`).

Standardized command-line interface shared identically across OpenAI Codex, Claude Code,
Google Antigravity, Cursor, and CI/CD automation. Defaults to `--json` structured output
when `--json` is passed (or `STUDIO_JSON=1`).
"""

from __future__ import annotations

import os
import sys

from backend.cli.vas import run_cli

if __name__ == "__main__":
    argv = list(sys.argv[1:])
    if os.environ.get("STUDIO_JSON") == "1" and "--json" not in argv:
        argv.insert(0, "--json")
    raise SystemExit(run_cli(argv))
