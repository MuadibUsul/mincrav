"""Impact Material Acoustics & Fracture Rules (`impact_materials.py`).

Replaces the hard-coded `sword_clash_sparks.wav` on every collision with a material-pair table, and
decides when fragile props (glass bottles, lanterns) shatter instead of bouncing.

Pure Python stdlib — safe inside FastAPI/SceneCompiler and isolated Blender 5.3.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from backend.physics.affordance_db import resolve_actor_poise

# Glass bottles survive gentle tosses/drops but break when striking armor or stone at throwing speed.
SHATTER_SPEED_M_S = 3.0

_BLADE_CATEGORIES = {"heavy_2h", "balanced_1h", "light_tool"}
_HARD_SURFACES = {"shield", "plate", "colossal", "stone_floor"}


def should_shatter(fragile: bool, impact_speed_m_s: float) -> bool:
    """Fragile props shatter at or above `SHATTER_SPEED_M_S`; below it they bounce intact."""
    return bool(fragile) and float(impact_speed_m_s) >= SHATTER_SPEED_M_S


def defender_surface(defender: Optional[Mapping[str, Any]]) -> str:
    """Classify the struck surface: a carried shield dominates, else the actor's armor tier."""
    if not defender:
        return "stone_floor"
    for eq in defender.get("equipped_props") or ():
        if "shield" in str(eq.get("asset_id") or eq.get("asset") or "").lower():
            return "shield"
    tier = resolve_actor_poise(str(defender.get("asset_id") or defender.get("asset") or "")).armor_tier
    return {"plate": "plate", "colossal": "colossal", "mail": "mail", "leather": "leather"}.get(tier, "cloth")


def resolve_impact_sfx(striker_category: str, target_surface: str, shattered: bool = False) -> Dict[str, Any]:
    """Return `{"target": wav_name, "params": {...}}` for an impact between two material classes."""
    if shattered:
        return {"target": "glass_shatter.wav", "params": {"volume": 0.66}}

    hard = target_surface in _HARD_SURFACES
    if striker_category == "projectile_sharp":
        if target_surface == "shield":
            return {"target": "arrow_thunk_wood.wav", "params": {"volume": 0.80}}
        if hard:
            return {"target": "armor_plate_clink.wav", "params": {"volume": 0.72}}
        return {"target": "arrow_thunk_wood.wav", "params": {"volume": 0.58, "pitch_semitones": -3.0}}

    if striker_category in _BLADE_CATEGORIES:
        if hard or target_surface == "mail":
            return {"target": "sword_clash_sparks.wav", "params": {"volume": 0.92}}
        return {"target": "shield_brace_thud.wav", "params": {"volume": 0.80}}

    # Blunt / nuisance objects (unbroken bottle, pebble, book, key)
    if hard:
        return {"target": "armor_plate_clink.wav", "params": {"volume": 0.42, "pitch_semitones": 3.0}}
    return {"target": "shield_brace_thud.wav", "params": {"volume": 0.45, "pitch_semitones": 4.0}}
