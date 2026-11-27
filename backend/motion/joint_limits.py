"""Human Joint Range-of-Motion (ROM) Soft Limits for Voxel Humanoid Rigs.

Final safety net applied right before baking F-curves: any upstream layering bug (e.g. absolute
pose targets accidentally summed onto clip curves) gets smoothly saturated instead of producing
hyper-extended, self-intersecting limbs. Uses a tanh soft-knee so motion near a limit eases in
rather than hitting a hard wall (no visible kinks).

Limits are intentionally generous so every legitimate authored clip passes untouched
(e.g. `heavy_overhead_strike` arm pitch 142 deg, `cheer` 144 deg sit well below the 155 deg knee).

Pure Python stdlib — safe inside isolated Blender 5.3.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

KNEE_MARGIN_DEG = 15.0

# (bone, euler_axis) -> (min_deg, max_deg)
JOINT_ROM_LIMITS_DEG: Dict[Tuple[str, int], Tuple[float, float]] = {
    ("arm_l", 0): (-80.0, 170.0),
    ("arm_r", 0): (-80.0, 170.0),
    ("forearm_l", 0): (-15.0, 155.0),
    ("forearm_r", 0): (-15.0, 155.0),
    ("neck", 0): (-45.0, 45.0),
    ("head", 0): (-55.0, 55.0),
    ("head", 1): (-85.0, 85.0),
    ("torso", 0): (-65.0, 65.0),
    ("torso", 1): (-75.0, 75.0),
}


def soft_limit(value: float, lo: float, hi: float, knee: float = KNEE_MARGIN_DEG) -> float:
    """Identity inside `[lo + knee, hi - knee]`; tanh-saturates toward `lo`/`hi` beyond the knee."""
    k = max(1e-3, min(knee, (hi - lo) * 0.5))
    upper_knee = hi - k
    lower_knee = lo + k
    if value > upper_knee:
        return upper_knee + k * math.tanh((value - upper_knee) / k)
    if value < lower_knee:
        return lower_knee - k * math.tanh((lower_knee - value) / k)
    return value


def apply_joint_limits(bone_rot: Dict[str, Dict[int, List[float]]]) -> Dict[str, Dict[str, float]]:
    """Soft-clamp limited channels in-place and return per-channel raw-extreme statistics.

    Returned stats (`"arm_l.0": {"raw_max", "raw_min", "over_frames", "limit_max", "limit_min"}`) let the
    inspector & visual critic flag upstream pose bugs even though the render itself stays anatomical.
    """
    stats: Dict[str, Dict[str, float]] = {}
    for (bone, ax), (lo, hi) in JOINT_ROM_LIMITS_DEG.items():
        vals = (bone_rot.get(bone) or {}).get(ax)
        if not vals:
            continue
        raw_max = max(vals)
        raw_min = min(vals)
        over = sum(1 for v in vals if v > hi or v < lo)
        bone_rot[bone][ax] = [round(soft_limit(float(v), lo, hi), 4) for v in vals]
        stats[f"{bone}.{ax}"] = {
            "raw_max": round(raw_max, 3),
            "raw_min": round(raw_min, 3),
            "over_frames": int(over),
            "limit_max": hi,
            "limit_min": lo,
        }
    return stats
