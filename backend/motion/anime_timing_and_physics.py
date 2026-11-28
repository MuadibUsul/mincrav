"""Universal Anime Timing (On-Twos / Sakuga Adaptive / Hit-Stop) & Secondary Physics Engine.

100% pure Python stdlib (safe inside isolated Blender 5.3 AND Host Python!).
Designed to be completely character-agnostic: works identically on 3D Voxel, 3D VRM Anime,
NPR Biped, and 2D/2.5D Layered Cutout rigs.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.motion.spring_secondary import SPRING_PROFILES, SpringBoneProfile, simulate_spring_overlay_1d

# Reusable anatomical leg-length catalog for proportion-agnostic BVH/Mocap retargeting
RIG_PROPORTION_PROFILES: Dict[str, float] = {
    "voxel_humanoid_v1": 0.675,
    "vrm_anime_v1": 0.90,
    "vrm_anime_tall_v1": 0.98,
    "npr_biped_v1": 0.72,
    "layered_2d_puppet_v1": 0.84,
    "moho_character_2d": 0.84,
    "chibi_2d_v1": 0.48,
}

# Universal secondary bone-chain auto-discovery patterns (matches VRM J_Sec_*, custom hair, capes, skirts, ribbons)
_SECONDARY_CHAIN_PATTERNS: Tuple[Tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"(?:^|_)(?:hair|bangs|ahoge|ponytail|twintail|sidelock)", re.I), "long_hair", 1.0),
    (re.compile(r"(?:^|_)(?:cape|cloak|mantle)", re.I), "hero_cape", -1.0),
    (re.compile(r"(?:^|_)(?:skirt|dress|hakama|coat_tail|coattail)", re.I), "anime_skirt", -0.85),
    (re.compile(r"(?:^|_)(?:scarf|ribbon|tie|sash|belt_tail|tassel)", re.I), "scarf_ribbon", -0.95),
    (re.compile(r"(?:^|_)(?:tail_?\d|fox_tail|cat_tail)", re.I), "cat_tail", 0.90),
    (re.compile(r"(?:^|_)(?:ear_[lr]|cat_ear|kemonomimi)", re.I), "cat_ear", 0.65),
)

_CHAIN_DEPTH_RE = re.compile(r"(\d+)$")


def resolve_rig_leg_length(rig_profile: str = "voxel_humanoid_v1", override_m: Optional[float] = None) -> float:
    """Resolve physical leg length (meters) for proportion-agnostic BVH retargeting."""
    if override_m is not None and float(override_m) > 0.15:
        return float(override_m)
    key = (rig_profile or "voxel_humanoid_v1").strip().lower()
    if key in RIG_PROPORTION_PROFILES:
        return RIG_PROPORTION_PROFILES[key]
    if "vrm" in key or "anime" in key:
        return RIG_PROPORTION_PROFILES["vrm_anime_v1"]
    if "2d" in key or "moho" in key or "puppet" in key:
        return RIG_PROPORTION_PROFILES["layered_2d_puppet_v1"]
    return RIG_PROPORTION_PROFILES["voxel_humanoid_v1"]


def _compute_max_frame_delta(bone_rot: Dict[str, Dict[int, List[float]]], frame_idx: int) -> float:
    """Measure peak single-frame angular velocity across all character bones (deg/frame)."""
    if frame_idx <= 0:
        return 0.0
    max_d = 0.0
    for axes in bone_rot.values():
        for vals in axes.values():
            if frame_idx < len(vals):
                d = abs(float(vals[frame_idx]) - float(vals[frame_idx - 1]))
                if d > max_d:
                    max_d = d
    return max_d


def build_anime_timing_map(
    frame_count: int,
    *,
    mode: str = "on_twos",
    bone_rot: Optional[Dict[str, Dict[int, List[float]]]] = None,
    hit_stop_frames: Sequence[int] = (),
    hit_stop_hold: int = 3,
    adaptive_speed_threshold_deg: float = 12.0,
) -> List[int]:
    """Return a per-frame source-index remap implementing authentic Japanese anime stepped cadence.

    Modes:
    - `on_ones`: Smooth 24fps (identity map; camera always stays on_ones!)
    - `on_twos`: Standard Japanese anime 12fps stepped hold (holds every 2 frames)
    - `on_threes`: Stylized 8fps dramatic hold
    - `sakuga_adaptive`: On-Twos during calm/dialogue/walk, automatically drops to On-Ones (24fps)
      on explosive high-velocity combat frames (`max_delta >= adaptive_speed_threshold_deg`), AND
      freezes for `hit_stop_hold` frames on explicit `hit_stop_frames` impact moments!
    """
    n = max(0, int(frame_count))
    if n <= 0:
        return []
    m = (mode or "on_ones").strip().lower()
    if m in ("on_ones", "smooth", "24fps", "none"):
        remap = list(range(n))
    elif m in ("on_twos", "twos", "12fps", "anime_2s"):
        remap = [(i // 2) * 2 for i in range(n)]
    elif m in ("on_threes", "threes", "8fps", "anime_3s"):
        remap = [(i // 3) * 3 for i in range(n)]
    elif m in ("sakuga_adaptive", "adaptive", "sakuga"):
        remap = []
        last_src = 0
        for i in range(n):
            vel = _compute_max_frame_delta(bone_rot, i) if bone_rot else 0.0
            if vel >= adaptive_speed_threshold_deg:
                # High-energy combat burst -> crisp 24fps (On-Ones)!
                last_src = i
            elif i % 2 == 0:
                last_src = i
            remap.append(last_src)
    else:
        remap = list(range(n))

    # Apply explicit Impact Hit-Stop holds (e.g. sword clash / punch freeze for 2–4 frames)
    hold = max(1, min(8, int(hit_stop_hold)))
    for hf in hit_stop_frames or ():
        idx = int(hf)
        if 0 <= idx < n:
            frozen_src = remap[idx]
            for k in range(idx, min(n, idx + hold)):
                remap[k] = frozen_src
    return remap


def apply_anime_stepped_timing(
    bone_rot: Dict[str, Dict[int, List[float]]],
    root_positions: Optional[Sequence[Sequence[float]]] = None,
    *,
    mode: str = "on_twos",
    hit_stop_frames: Sequence[int] = (),
    hit_stop_hold: int = 3,
    adaptive_speed_threshold_deg: float = 12.0,
) -> Tuple[Dict[str, Dict[int, List[float]]], Optional[List[Tuple[float, float, float]]]]:
    """Quantize ANY character's bone & root curves into anime stepped timing (leaving camera 24fps!)."""
    # Infer frame count from curves
    n = len(root_positions) if root_positions is not None else 0
    if n <= 0:
        for axes in bone_rot.values():
            for vals in axes.values():
                if len(vals) > n:
                    n = len(vals)
    if n <= 1:
        pos_out = [(float(p[0]), float(p[1]), float(p[2])) for p in root_positions] if root_positions is not None else None
        return ({b: {ax: list(vals) for ax, vals in axes.items()} for b, axes in bone_rot.items()}, pos_out)

    remap = build_anime_timing_map(
        n,
        mode=mode,
        bone_rot=bone_rot,
        hit_stop_frames=hit_stop_frames,
        hit_stop_hold=hit_stop_hold,
        adaptive_speed_threshold_deg=adaptive_speed_threshold_deg,
    )

    quant_bones: Dict[str, Dict[int, List[float]]] = {}
    for b, axes in bone_rot.items():
        q_ax: Dict[int, List[float]] = {}
        for ax, vals in axes.items():
            if len(vals) == n:
                q_ax[ax] = [float(vals[src_i]) for src_i in remap]
            else:
                q_ax[ax] = [float(v) for v in vals]
        quant_bones[b] = q_ax

    quant_pos: Optional[List[Tuple[float, float, float]]] = None
    if root_positions is not None:
        quant_pos = [
            (float(root_positions[src_i][0]), float(root_positions[src_i][1]), float(root_positions[src_i][2]))
            for src_i in remap
        ]
    return quant_bones, quant_pos


def discover_secondary_spring_bones(bone_names: Iterable[str]) -> List[Tuple[str, str, int, float]]:
    """Auto-discover hair/cape/skirt/scarf/ribbon/tail secondary bones on ANY rig by naming convention.

    Returns list of `(bone_name, profile_key, chain_depth_0based, drape_sign)`.
    """
    discovered: List[Tuple[str, str, int, float]] = []
    for raw_name in bone_names:
        name = str(raw_name).strip()
        if not name:
            continue
        for pat, prof_key, drape_sign in _SECONDARY_CHAIN_PATTERNS:
            if pat.search(name):
                m_num = _CHAIN_DEPTH_RE.search(name)
                depth = max(0, int(m_num.group(1)) - 1) if m_num else 0
                discovered.append((name, prof_key, min(5, depth), drape_sign))
                break
    return discovered


def apply_universal_secondary_springs(
    bone_rot: Dict[str, Dict[int, List[float]]],
    root_positions: Sequence[Sequence[float]],
    *,
    available_bones: Optional[Iterable[str]] = None,
    fps: int = 24,
    wind_strength: float = 1.0,
) -> List[str]:
    """Inject multi-segment spring-damper + wind-wave follow-through onto ANY rig's hair/cloth/cape bones.

    Returns the list of secondary bones animated. Completely character-agnostic!
    """
    n = len(root_positions)
    if n < 4:
        return []

    candidate_names = list(available_bones) if available_bones is not None else list(bone_rot.keys())
    chains = discover_secondary_spring_bones(candidate_names)
    if not chains:
        return []

    dt_f = 1.0 / float(max(12, fps))
    horiz_speed = [0.0] * n
    vert_accel = [0.0] * n
    for i in range(1, n):
        dx = float(root_positions[i][0]) - float(root_positions[i - 1][0])
        dy = float(root_positions[i][1]) - float(root_positions[i - 1][1])
        horiz_speed[i] = min(9.0, math.sqrt(dx * dx + dy * dy) / dt_f)
    for i in range(2, n):
        vz1 = (float(root_positions[i][2]) - float(root_positions[i - 1][2])) / dt_f
        vz0 = (float(root_positions[i - 1][2]) - float(root_positions[i - 2][2])) / dt_f
        vert_accel[i] = max(-22.0, min(22.0, (vz1 - vz0) / dt_f)) * -12.0

    head_pitch = (bone_rot.get("head") or {}).get(0, [0.0] * n)
    head_yaw = (bone_rot.get("head") or {}).get(1, [0.0] * n)
    torso_pitch = (bone_rot.get("torso") or {}).get(0, [0.0] * n)
    torso_yaw = (bone_rot.get("torso") or {}).get(1, [0.0] * n)

    animated: List[str] = []
    # Cache spring response per profile so multi-segment chains stay fast and phase-coherent
    spring_cache: Dict[str, Tuple[List[float], List[float]]] = {}

    for b_name, prof_key, depth, drape_sign in chains:
        prof: SpringBoneProfile = SPRING_PROFILES.get(prof_key, SPRING_PROFILES["long_hair"])
        is_head_attached = prof_key in ("long_hair", "hair_strand", "cat_ear")
        drv_p = head_pitch if is_head_attached else torso_pitch
        drv_y = head_yaw if is_head_attached else torso_yaw

        if prof_key not in spring_cache:
            sx = simulate_spring_overlay_1d(drv_p, fps=fps, profile=prof, root_accel_driver=vert_accel)
            sy = simulate_spring_overlay_1d(drv_y, fps=fps, profile=prof)
            spring_cache[prof_key] = (sx, sy)
        sx, sy = spring_cache[prof_key]

        lag = depth * 2
        amp = 0.55 + 0.30 * depth
        b_dict = bone_rot.setdefault(b_name, {})
        ax0 = list(b_dict.get(0, [0.0] * n))
        ax2 = list(b_dict.get(2, [0.0] * n))
        if len(ax0) != n:
            ax0 = [0.0] * n
        if len(ax2) != n:
            ax2 = [0.0] * n

        w_gain = max(0.0, min(3.0, float(wind_strength)))
        for i in range(n):
            i_lag = max(0, i - lag)
            t_s = i / float(max(12, fps))
            spd = horiz_speed[i_lag]
            wave_x = w_gain * (2.6 + 1.8 * depth) * math.sin(t_s * 3.6 - depth * 0.85)
            wave_z = w_gain * (2.2 + 1.4 * depth) * math.cos(t_s * 2.9 - depth * 0.75)
            drag = drape_sign * min(32.0, spd * 6.5) * amp
            ax0[i] = round(ax0[i] + sx[i_lag] * 0.50 * amp + drag + wave_x * drape_sign, 3)
            ax2[i] = round(ax2[i] + sy[i_lag] * 0.42 * amp + wave_z, 3)

        b_dict[0] = ax0
        b_dict[2] = ax2
        animated.append(b_name)

    return animated
