"""Structured Non-Fatal Engine Diagnostics Buffer (`backend/diagnostics.py`).

Pure Python stdlib only — safe in both host Python and Blender 5.3's isolated sandbox.
Captures recoverable fallback warnings instead of swallowing them in silent `except Exception: pass`
blocks so SceneInspector and QA reports stay observable.
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

_MAX_WARNINGS = 100
_LOCK = threading.Lock()
_WARNINGS: List[Dict[str, str]] = []


def record_engine_warning(
    subsystem: str,
    code: str,
    message: str,
    exc: Optional[BaseException] = None,
) -> None:
    """Append a bounded structured warning record for downstream inspection logs."""
    entry: Dict[str, str] = {
        "subsystem": str(subsystem),
        "code": str(code),
        "message": str(message),
    }
    if exc is not None:
        entry["exception"] = f"{type(exc).__name__}: {exc}"
    with _LOCK:
        if len(_WARNINGS) < _MAX_WARNINGS:
            _WARNINGS.append(entry)


def drain_engine_warnings() -> List[Dict[str, str]]:
    """Return and clear all buffered warnings recorded since the last drain."""
    with _LOCK:
        out = list(_WARNINGS)
        _WARNINGS.clear()
        return out
