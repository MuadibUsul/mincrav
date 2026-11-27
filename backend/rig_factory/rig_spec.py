"""Single Source of Truth (SSOT) Geometry & Color Contracts for `voxel_humanoid_v2` Rigs.

Pure Python stdlib only — safe in both host Python and Blender 5.3's ADR-010 sandbox.
Shared by `recessed_face_v2.py`, `skin_to_rig.py`, and `inertial_mixer.py` so rest-pose joint
clearances and FK keepout envelopes can never drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple


@dataclass(frozen=True)
class VoxelHumanoidV2Spec:
    """Canonical pixel-unit (`1 block = 16 px = 1.0 m`, humanoid height `1.80 m / 32 px`) joint & mesh contract."""

    px: float = 1.80 / 32.0

    # Upper limbs (flush Minecraft proportions matching `build_voxel_humanoid_v1`)
    arm_x_px: float = 6.0
    shoulder_z_px: float = 23.5
    elbow_z_px: float = 18.0
    wrist_z_px: float = 12.0
    arm_bottom_px: float = 12.6
    arm_top_px: float = 24.0
    arm_width_px: float = 3.95
    sleeve_width_px: float = 4.30
    palm_z_px: float = 11.95
    fingers_z_px: float = 10.90
    thumb_x_px: float = 4.18
    thumb_z_px: float = 11.48
    cuff_z_px: float = 14.80

    # Lower limbs (flush waist seam at `Z = 12.0 px`)
    leg_x_px: float = 2.0
    knee_z_px: float = 6.0
    leg_top_px: float = 12.0
    leg_width_px: float = 3.94
    boot_cuff_width_px: float = 4.10

    # Torso & analytical FK self-clearance keepout boxes `(half_x, half_y, z0, z1)` in px
    torso_center_z_px: float = 18.0
    torso_size_px: Tuple[float, float, float] = (8.0, 4.0, 12.0)
    torso_keepout_px: Tuple[float, float, float, float] = (5.45, 3.65, 12.0, 23.6)
    head_keepout_px: Tuple[float, float, float, float] = (5.15, 5.15, 24.0, 33.0)


DEFAULT_V2_RIG_SPEC = VoxelHumanoidV2Spec()


def srgb_channel_to_linear(c: float) -> float:
    """Convert a single sRGB channel `[0, 1]` to scene-linear using the IEC 61966-2-1 transfer curve."""
    c_clamped = max(0.0, min(1.0, float(c)))
    if c_clamped <= 0.04045:
        return c_clamped / 12.92
    return ((c_clamped + 0.055) / 1.055) ** 2.4


def rgba_srgb_to_linear(rgba: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert an sRGB RGBA tuple to scene-linear RGBA preserving alpha."""
    r = srgb_channel_to_linear(rgba[0])
    g = srgb_channel_to_linear(rgba[1])
    b = srgb_channel_to_linear(rgba[2])
    a = float(rgba[3]) if len(rgba) >= 4 else 1.0
    return (r, g, b, a)
