"""Data-Driven Stance & Clearance Registry (`stance_registry.py`).

Pure Python stdlib SSOT resolving clip stance (`grounded` / `seated` / `airborne`), pelvis seating
height, and minimum static-environment horizontal clearance from `assets/motions/procedural_profiles.json`
with deterministic fallback defaults.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict

_DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "motions" / "procedural_profiles.json"

_BUILTIN_STANCE_DEFAULTS: Dict[str, tuple[str, float, float]] = {
    # (mode, pelvis_offset_z_m, min_env_clearance_m)
    "sit": ("seated", -0.21, 0.66),
    "sit_cabin_floor": ("seated", -0.21, 0.66),
    "sit_edge": ("seated", -0.21, 0.66),
    "meditate_sit": ("seated", -0.21, 0.66),
    "kneel": ("seated", -0.21, 0.66),
    "crouch_idle": ("seated", -0.21, 0.66),
    "ominous_levitate": ("airborne", 0.0, 0.66),
    "levitate": ("airborne", 0.0, 0.66),
    "fly_hover": ("airborne", 0.0, 0.66),
    "chop_tree_loop": ("grounded", 0.0, 0.78),
    "plunge_absorb_glitch": ("grounded", 0.0, 0.70),
    "pick_up": ("grounded", 0.0, 0.70),
}


@dataclass(frozen=True)
class StanceSpec:
    mode: str  # "grounded" | "seated" | "airborne"
    pelvis_offset_z_m: float = 0.0
    min_env_clearance_m: float = 0.66


@lru_cache(maxsize=4)
def _load_profile_stances(profiles_path: Path) -> Dict[str, StanceSpec]:
    specs: Dict[str, StanceSpec] = {
        k: StanceSpec(mode=m, pelvis_offset_z_m=pz, min_env_clearance_m=mc)
        for k, (m, pz, mc) in _BUILTIN_STANCE_DEFAULTS.items()
    }
    if not profiles_path.is_file():
        return specs
    try:
        raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return specs
    clips = raw.get("clips")
    if not isinstance(clips, dict):
        return specs
    for clip_id, cfg in clips.items():
        if not isinstance(cfg, dict):
            continue
        base = specs.get(clip_id, StanceSpec(mode="grounded"))
        mode = str(cfg.get("stance", base.mode))
        if mode not in ("grounded", "seated", "airborne"):
            mode = base.mode
        pelvis_z = float(cfg.get("pelvis_offset_z_m", -0.21 if mode == "seated" else base.pelvis_offset_z_m))
        min_clear = float(cfg.get("min_env_clearance_m", base.min_env_clearance_m))
        specs[str(clip_id)] = StanceSpec(
            mode=mode,
            pelvis_offset_z_m=pelvis_z,
            min_env_clearance_m=min_clear,
        )
    return specs


def resolve_clip_stance(clip_id: str, profiles_path: Path = _DEFAULT_PROFILES_PATH) -> StanceSpec:
    """Resolve stance mode, seated pelvis drop, and horizontal obstacle clearance for `clip_id`."""
    table = _load_profile_stances(profiles_path.resolve())
    return table.get(str(clip_id or "idle"), StanceSpec(mode="grounded"))
