"""Cinema Montage Close-Up Shot Generators (`backend/compiler/montage_templates.py`).

Solves the anatomical short-limb limitation of Minecraft `voxel_humanoid_v2` characters
during tactile close-up beats (eye-gouging awakening, crushing shader shards, refining 32K
artifacts) by generating crisp 3–4 beat Eisenteinian close-up montage shot specs!
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def build_eye_gouge_awakening_montage_keyframes(
    local_len: int = 72,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return synchronized `(character_keyframes, camera_keyframes)` for the eye-gouge awakening beat."""
    f_wind = max(4, int(round(local_len * 0.25)))
    f_strike = max(f_wind + 6, int(round(local_len * 0.52)))
    f_rip = max(f_strike + 5, int(round(local_len * 0.72)))

    char_kfs = [
        {"frame": 0, "bone": "arm_r", "rot_deg": [58.0, 0.0, 12.0], "interp": "bezier"},
        {"frame": 0, "bone": "forearm_r", "rot_deg": [52.0, 0.0, 0.0], "interp": "bezier"},
        {"frame": f_wind, "bone": "arm_r", "rot_deg": [112.0, 0.0, 18.0], "interp": "anticipation"},
        {"frame": f_wind, "bone": "arm_l", "rot_deg": [108.0, 0.0, -18.0], "interp": "anticipation"},
        {"frame": f_strike, "bone": "head", "rot_deg": [18.0, 0.0, 0.0], "interp": "stepped"},
        {"frame": f_rip, "bone": "arm_r", "rot_deg": [64.0, 0.0, -34.0], "interp": "overshoot"},
        {"frame": f_rip, "bone": "arm_l", "rot_deg": [64.0, 0.0, 34.0], "interp": "overshoot"},
        {"frame": f_rip, "bone": "head", "rot_deg": [-4.0, 0.0, 0.0], "interp": "overshoot"},
    ]
    return {"character_keyframes": char_kfs}


def estimate_shot_optical_scale(
    cam_pos: Tuple[float, float, float],
    look_at: Tuple[float, float, float],
    focal_mm: float,
) -> str:
    """Classify a shot into `'WIDE' | 'MEDIUM' | 'CLOSE'` from 36mm-sensor vertical field height at target."""
    import math

    dist = max(0.35, math.dist(cam_pos, look_at))
    # 36mm horizontal 16:9 sensor -> 20.25mm vertical height: `H_m = dist * (20.25 / focal_mm)`
    vert_span_m = dist * (20.25 / max(12.0, float(focal_mm)))
    if vert_span_m >= 3.1:
        return "WIDE"
    if vert_span_m >= 1.28:
        return "MEDIUM"
    return "CLOSE"
