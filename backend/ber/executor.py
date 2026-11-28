"""Isolated Blender Execution Runtime (BER) Shot Executor — Squared Media Cinema Edition.

Security & Determinism Guarantees (ADR-010):
- Consumes ONLY a pre-validated JSON `ShotBuildManifest` (zero eval/exec of arbitrary code).
- Enforces read-only asset path confinement within `<project-root>/assets`.
- Supports seamless Dual-Quaternion skinned limbs, 3D articulated eyebrows/pupils/blinks,
  3D mouth lip-sync envelopes, Three-Point Actor Follow Lighting, Raycast Camera Occlusion Solver,
  animated continuous rain streaks, volumetric spotlights, and Compositor `FOG_GLOW` Bloom.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FALLBACK))

from backend.ber.environment_and_weather import (
    load_obj_into_scene as _load_obj_into_scene,
    setup_compositor_bloom as _setup_compositor_bloom,
    setup_universal_weather as _setup_universal_weather_impl,
)
from backend.ber.scene_inspector import (
    inspect_blender_scene as _inspect_scene,
    smooth_occlusion_trajectory as _smooth_occlusion_trajectory,
    solve_camera_occlusion_pull_ratio as _solve_camera_occlusion_pull_ratio,
)
from backend.combat.projectile_solver import animate_deforming_bow_and_spawn_projectiles
from backend.ber.cel_vfx_builder import execute_cel_vfx_events
from backend.ber.manifest_contract import assert_valid_shot_manifest
from backend.ber.world_fx_builder import bake_prop_keyframes, execute_world_fx_events
from backend.combat.voxel_vfx_builder import spawn_shot_voxel_vfx
from backend.diagnostics import record_engine_warning
from backend.lighting import (
    apply_cinematography_lighting_director,
    attach_anime_lineart_rig,
    attach_camera_relative_hero_lights,
    configure_npr_color_management,
    setup_anime_cinema_lighting,
    setup_anime_compositor,
    setup_ghibli_stage_lighting,
    upgrade_scene_raytracing_and_ao_shaders,
)
from backend.lighting.director_rig import configure_cycles_gpu_raytracing
from backend.lighting.wind_and_atmosphere import (
    apply_global_shader_wind_sway,
    spawn_fluttering_fortress_banners,
)
from backend.motion.collision_solver import resolve_character_environment_clearance
from backend.motion.inertial_mixer import bake_unified_organic_character_action
from backend.motion.prop_ergonomics import (
    bake_world_stabilized_prop_physics,
    classify_handheld_prop,
    compute_grip_aligned_socket_offset,
)
from backend.rig_factory.uv_face_atlas import bake_uv_face_atlas_animation
from backend.rig_factory.vrm_anime_importer import bake_vrm_blendshape_expressions
from backend.world.horizon_builder import (
    ensure_360_horizon_vista,
    spawn_instanced_background_crowd,
)
from backend.physics.camera_rig_solver import (
    SENSOR_WIDTH_MM,
    SecondOrderDamper3D,
    evaluate_catmull_rom_vec3,
    sample_handheld_noise,
)
from backend.physics.rigidbody_and_weather import WEATHER_PROFILES, solve_hinged_door_curve

UPPER_BONES: Set[str] = {
    "torso",
    "neck",
    "head",
    "arm_l",
    "forearm_l",
    "arm_r",
    "forearm_r",
    "brow_l",
    "brow_r",
    "eye_l",
    "eye_r",
    "mouth",
}
LOWER_BONES: Set[str] = {"root", "pelvis", "leg_l", "shin_l", "leg_r", "shin_r"}


def _safe_asset_path(project_root: Path, rel_path: str) -> Path:
    assets_root = (project_root / "assets").resolve()
    candidate = (project_root / rel_path).resolve()
    try:
        candidate.relative_to(assets_root)
    except ValueError as exc:
        raise PermissionError(f"Blocked asset path outside assets/ sandbox: {rel_path!r}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Approved asset file missing: {candidate}")
    return candidate


def _eval_easing(t: float, mode: str) -> float:
    t = max(0.0, min(1.0, t))
    if mode == "ease_in":
        return t * t
    if mode == "ease_out":
        return 1.0 - (1.0 - t) * (1.0 - t)
    if mode == "ease_in_out":
        return 3.0 * t * t - 2.0 * t * t * t
    return t


def _new_fcurve(action: Any, data_path: str, index: int = 0) -> Any:
    """Create an F-Curve compatible with both Blender 4.x and Blender 5.x Slotted Actions."""
    if hasattr(action, "fcurves"):
        return action.fcurves.new(data_path=data_path, index=index)
    slot = action.slots[0] if len(action.slots) > 0 else action.slots.new(id_type="OBJECT", name="Object")
    layer = action.layers[0] if len(action.layers) > 0 else action.layers.new("Layer")
    strip = layer.strips[0] if len(layer.strips) > 0 else layer.strips.new(type="KEYFRAME")
    bag = strip.channelbag(slot, ensure=True)
    return bag.fcurves.new(data_path=data_path, index=index)


def _bind_object_action(obj: Any, action: Any) -> None:
    """Bind a populated Action (and its Blender 5.x ActionSlot) to an Object AFTER F-Curves exist."""
    if obj.animation_data is None:
        obj.animation_data_create()
    obj.animation_data.action = action
    if hasattr(obj.animation_data, "action_slot") and getattr(action, "slots", None) and len(action.slots) > 0:
        obj.animation_data.action_slot = action.slots[0]


def _build_motion_action(bpy_mod: Any, arm_obj: Any, clip_name: str, body_mask: str = "full") -> Any:
    """Build deterministic Squared-Media `voxel_humanoid_v1` Action across all 30 clips + 3D facial acting.

    Bone Axis Conventions (locked via `align_roll` in `build_p0_assets.py`):
    - Upright spine/head (`root`, `pelvis`, `torso`, `neck`, `head`):
      * `axis 0` (+X): pitch (`-deg` leans/nods forward, `+deg` tilts up/back)
      * `axis 1` (+Z): yaw (`+deg` turns left `-X`, `-deg` turns right `+X`)
      * `axis 2` (-Y): roll (inquisitive sideways head tilt)
    - Downward limbs (`arm_l/r`, `forearm_l/r`, `leg_l/r`, `shin_l/r`):
      * `axis 0` (+X): `+deg` swings arm/elbow/thigh FORWARD (`+Y`); `-deg` bends knee (`shin`) BACKWARD (`-Y`)
      * `axis 2` (+Y): `+deg` moves tip `-X` (spreads `arm_l` out), `-deg` moves tip `+X` (spreads `arm_r` out)
    - Facial rig (`brow_l`, `brow_r`, `eye_l`, `eye_r`, `mouth`):
      * `location[0]` (+X): horizontal pupil/brow shift; `location[2]` (+Z): vertical brow raise
      * `rotation_euler[1]` (+Y): brow furrow/arch tilt; `scale[2]` (+Z): eye blink / mouth open
    """
    act_name = f"BER_v3_{clip_name}_{body_mask}"
    existing = bpy_mod.data.actions.get(act_name)
    if existing is not None:
        return existing

    action = bpy_mod.data.actions.new(name=act_name)

    def _allowed(bname: str) -> bool:
        if bname not in arm_obj.pose.bones:
            return False
        if body_mask == "upper" and bname not in UPPER_BONES:
            return False
        if body_mask == "lower" and bname not in LOWER_BONES:
            return False
        return True

    def key_bone(bname: str, axis: int, pts: List[Tuple[int, float]]) -> None:
        if not _allowed(bname):
            return
        fc = _new_fcurve(action, f'pose.bones["{bname}"].rotation_euler', axis)
        for frame_i, deg in pts:
            kp = fc.keyframe_points.insert(frame_i, math.radians(deg))
            kp.interpolation = "BEZIER"

    def key_loc(bname: str, axis: int, pts: List[Tuple[int, float]]) -> None:
        if not _allowed(bname):
            return
        fc = _new_fcurve(action, f'pose.bones["{bname}"].location', axis)
        for frame_i, meters in pts:
            kp = fc.keyframe_points.insert(frame_i, meters)
            kp.interpolation = "BEZIER"

    def key_scale(bname: str, axis: int, pts: List[Tuple[int, float]]) -> None:
        if not _allowed(bname):
            return
        fc = _new_fcurve(action, f'pose.bones["{bname}"].scale', axis)
        for frame_i, val in pts:
            kp = fc.keyframe_points.insert(frame_i, val)
            kp.interpolation = "LINEAR"

    def add_blink(blink_frame: int) -> None:
        for eb in ("eye_l", "eye_r"):
            key_scale(eb, 2, [(max(1, blink_frame - 2), 1.0), (blink_frame, 0.12), (blink_frame + 2, 1.0)])

    # Quadruped Mount Rig (`voxel_quadruped_v1`, e.g. `warhorse_mount_001`)
    if "leg_fl" in arm_obj.pose.bones:
        if clip_name in ("run", "walk", "walk_slow"):
            end_f = 17 if clip_name == "run" else 25
            q1, q2, q3 = max(2, end_f // 4), max(4, end_f // 2), max(6, (3 * end_f) // 4)
            amp = 42 if clip_name == "run" else 26
            key_bone("leg_fl", 0, [(1, 0), (q1, amp), (q2, 0), (q3, -amp * 0.8), (end_f, 0)])
            key_bone("shin_fl", 0, [(1, -10), (q1, -6), (q2, -36), (q3, -14), (end_f, -10)])
            key_bone("leg_br", 0, [(1, 0), (q1, amp * 0.9), (q2, 0), (q3, -amp * 0.75), (end_f, 0)])
            key_bone("shin_br", 0, [(1, -8), (q1, -4), (q2, -32), (q3, -12), (end_f, -8)])
            key_bone("leg_fr", 0, [(1, 0), (q1, -amp * 0.8), (q2, 0), (q3, amp), (end_f, 0)])
            key_bone("shin_fr", 0, [(1, -36), (q1, -14), (q2, -10), (q3, -6), (end_f, -36)])
            key_bone("leg_bl", 0, [(1, 0), (q1, -amp * 0.75), (q2, 0), (q3, amp * 0.9), (end_f, 0)])
            key_bone("shin_bl", 0, [(1, -32), (q1, -12), (q2, -8), (q3, -4), (end_f, -32)])
            key_bone("neck", 0, [(1, -4), (q1, 6), (q2, -4), (q3, 6), (end_f, -4)])
            key_bone("tail", 0, [(1, 14), (q2, 28), (end_f, 14)])
            key_loc("pelvis", 2, [(1, 0.0), (q1, 0.045), (q2, -0.015), (q3, 0.045), (end_f, 0.0)])
        else:
            key_bone("neck", 0, [(1, -2), (18, 4), (36, -2)])
            key_bone("head", 0, [(1, 0), (18, -5), (36, 0)])
            key_bone("tail", 2, [(1, -8), (18, 8), (36, -8)])
        return action

    if clip_name in ("walk", "walk_slow"):
        end_f = 37 if clip_name == "walk_slow" else 25
        q1, q2, q3 = max(2, end_f // 4), max(4, end_f // 2), max(6, (3 * end_f) // 4)
        amp = 25 if clip_name == "walk_slow" else 34
        key_bone("leg_l", 0, [(1, 0), (q1, amp), (q2, 0), (q3, -amp * 0.85), (end_f, 0)])
        key_bone("shin_l", 0, [(1, -6), (q1, -4), (q2, -amp * 0.95), (q3, -12), (end_f, -6)])
        key_bone("leg_r", 0, [(1, 0), (q1, -amp * 0.85), (q2, 0), (q3, amp), (end_f, 0)])
        key_bone("shin_r", 0, [(1, -amp * 0.95), (q1, -12), (q2, -6), (q3, -4), (end_f, -amp * 0.95)])
        key_loc("pelvis", 2, [(1, 0.0), (q1, 0.022), (q2, 0.0), (q3, 0.022), (end_f, 0.0)])
        key_bone("arm_l", 0, [(1, 0), (q1, -amp * 0.72), (q2, 0), (q3, amp * 0.72), (end_f, 0)])
        key_bone("arm_l", 2, [(1, 4), (q2, 5), (end_f, 4)])
        key_bone("forearm_l", 0, [(1, 16), (q1, 10), (q2, 16), (q3, 30), (end_f, 16)])
        key_bone("arm_r", 0, [(1, 0), (q1, amp * 0.72), (q2, 0), (q3, -amp * 0.72), (end_f, 0)])
        key_bone("arm_r", 2, [(1, -4), (q2, -5), (end_f, -4)])
        key_bone("forearm_r", 0, [(1, 16), (q1, 30), (q2, 16), (q3, 10), (end_f, 16)])
        key_bone("torso", 0, [(1, -4), (q1, -6), (q2, -4), (q3, -6), (end_f, -4)])
        key_bone("torso", 1, [(1, 0), (q1, -5), (q2, 0), (q3, 5), (end_f, 0)])
        key_bone("head", 1, [(1, 0), (q1, 3), (q2, 0), (q3, -3), (end_f, 0)])
        add_blink(q2 + 2)
    elif clip_name == "run":
        key_bone("leg_l", 0, [(1, 0), (5, 52), (9, 0), (13, -46), (17, 0)])
        key_bone("shin_l", 0, [(1, -18), (5, -10), (9, -58), (13, -22), (17, -18)])
        key_bone("leg_r", 0, [(1, 0), (5, -46), (9, 0), (13, 52), (17, 0)])
        key_bone("shin_r", 0, [(1, -58), (5, -22), (9, -18), (13, -10), (17, -58)])
        key_loc("pelvis", 2, [(1, 0.0), (5, 0.042), (9, -0.01), (13, 0.042), (17, 0.0)])
        key_bone("arm_l", 0, [(1, 0), (5, -48), (9, 0), (13, 48), (17, 0)])
        key_bone("arm_r", 0, [(1, 0), (5, 48), (9, 0), (13, -48), (17, 0)])
        key_bone("forearm_l", 0, [(1, 55), (9, 65), (17, 55)])
        key_bone("forearm_r", 0, [(1, 55), (9, 65), (17, 55)])
        key_bone("torso", 0, [(1, -14), (9, -18), (17, -14)])
    elif clip_name in ("turn", "look_back"):
        yaw_h = 26 if clip_name == "look_back" else 22
        end_f = 30 if clip_name == "look_back" else 20
        mid = end_f // 2
        key_bone("pelvis", 1, [(1, 0), (mid, 8), (end_f, 0)])
        key_bone("torso", 1, [(1, 0), (mid, 14), (end_f, 0)])
        key_bone("head", 1, [(1, 0), (mid - 2, yaw_h), (mid + 5, yaw_h * 0.90), (end_f, 0)])
        key_bone("head", 0, [(1, 0), (mid, 3), (end_f, 0)])
        key_bone("arm_l", 2, [(1, 4), (mid, 10), (end_f, 4)])
        key_bone("arm_r", 2, [(1, -4), (mid, -10), (end_f, -4)])
        # Expressive cautious gaze + raised alert brows!
        key_loc("eye_l", 0, [(1, 0.0), (mid - 2, -0.015), (mid + 5, -0.015), (end_f, 0.0)])
        key_loc("eye_r", 0, [(1, 0.0), (mid - 2, -0.015), (mid + 5, -0.015), (end_f, 0.0)])
        key_loc("brow_l", 2, [(1, 0.0), (mid, 0.014), (end_f, 0.0)])
        key_loc("brow_r", 2, [(1, 0.0), (mid, 0.014), (end_f, 0.0)])
        add_blink(6)
    elif clip_name == "step_back":
        key_bone("torso", 0, [(1, 0), (10, 8), (24, -2)])
        key_bone("leg_l", 0, [(1, 0), (8, -24), (16, 0), (24, 0)])
        key_bone("leg_r", 0, [(1, 0), (8, 12), (16, -24), (24, 0)])
        key_bone("arm_l", 0, [(1, 4), (10, 28), (24, 6)])
        key_bone("arm_r", 0, [(1, 4), (10, 28), (24, 6)])
    elif clip_name in ("crouch_idle", "crouch_walk"):
        key_bone("torso", 0, [(1, -22), (16, -25), (32, -22)])
        key_bone("leg_l", 0, [(1, 32), (16, 44 if clip_name == "crouch_walk" else 34), (32, 32)])
        key_bone("shin_l", 0, [(1, -48), (16, -54), (32, -48)])
        key_bone("leg_r", 0, [(1, 32), (16, 20 if clip_name == "crouch_walk" else 34), (32, 32)])
        key_bone("shin_r", 0, [(1, -48), (16, -42), (32, -48)])
        key_bone("head", 0, [(1, 16), (16, 14), (32, 16)])
    elif clip_name == "jump_hop":
        key_bone("torso", 0, [(1, -14), (6, 6), (14, -10), (20, 0)])
        key_bone("leg_l", 0, [(1, 28), (6, -18), (14, 24), (20, 0)])
        key_bone("leg_r", 0, [(1, 28), (6, -18), (14, 24), (20, 0)])
        key_bone("arm_l", 0, [(1, -18), (8, 65), (20, 4)])
        key_bone("arm_r", 0, [(1, -18), (8, 65), (20, 4)])
    elif clip_name == "look_at":
        key_bone("neck", 0, [(1, 0), (10, -4), (24, -3)])
        key_bone("head", 0, [(1, 0), (10, -6), (24, -4)])
        key_bone("head", 1, [(1, 0), (10, -14), (18, 8), (24, -4)])
        key_bone("head", 2, [(1, 0), (12, 4), (24, 0)])
        key_bone("arm_l", 0, [(1, 4), (12, 10), (24, 6)])
        key_bone("arm_l", 2, [(1, 5), (24, 5)])
        key_bone("forearm_l", 0, [(1, 14), (12, 22), (24, 18)])
        key_bone("arm_r", 2, [(1, -5), (24, -5)])
        key_loc("eye_l", 0, [(1, 0.0), (10, 0.012), (18, -0.008), (24, 0.006)])
        key_loc("eye_r", 0, [(1, 0.0), (10, 0.012), (18, -0.008), (24, 0.006)])
        key_loc("brow_l", 2, [(1, 0.0), (12, 0.010), (24, 0.006)])
        key_loc("brow_r", 2, [(1, 0.0), (12, 0.010), (24, 0.006)])
        add_blink(14)
    elif clip_name == "hesitate":
        key_bone("torso", 0, [(1, -3), (16, 4), (32, -5), (48, -4)])
        key_bone("torso", 1, [(1, 0), (18, -6), (34, 4), (48, -4)])
        key_bone("head", 1, [(1, -4), (14, -14), (30, 8), (48, -6)])
        key_bone("head", 0, [(1, -4), (20, -8), (48, -4)])
        key_bone("arm_r", 0, [(1, 8), (18, 46), (32, 24), (48, 36)])
        key_bone("arm_r", 2, [(1, -4), (18, 2), (48, 0)])
        key_bone("forearm_r", 0, [(1, 18), (18, 46), (32, 34), (48, 28)])
        key_bone("arm_l", 0, [(1, 6), (24, 14), (48, 8)])
        key_bone("arm_l", 2, [(1, 5), (48, 5)])
        # Worried arched inner brows!
        key_bone("brow_l", 1, [(1, 0), (18, -12), (36, -8), (48, -6)])
        key_bone("brow_r", 1, [(1, 0), (18, 12), (36, 8), (48, 6)])
        key_loc("brow_l", 2, [(1, 0.005), (18, 0.015), (48, 0.008)])
        key_loc("brow_r", 2, [(1, 0.005), (18, 0.015), (48, 0.008)])
        add_blink(26)
    elif clip_name in ("reach", "use_key", "pull_lever"):
        key_bone("torso", 0, [(1, -4), (12, -8), (24, -10)])
        key_bone("torso", 1, [(1, -4), (12, 8), (24, 10)])
        key_bone("head", 0, [(1, -4), (12, -6), (24, -5)])
        key_bone("head", 1, [(1, -6), (12, -8), (24, -8)])
        key_bone("arm_r", 0, [(1, 36), (10, 58), (18, 70), (24, 66 if clip_name == "pull_lever" else 72)])
        key_bone("arm_r", 2, [(1, 0), (14, 5), (24, 6)])
        key_bone("forearm_r", 0, [(1, 28), (10, 36), (18, 24), (24, 18)])
        key_bone("arm_l", 0, [(1, 8), (24, -6)])
        key_bone("arm_l", 2, [(1, 5), (24, 6)])
        # Determined focused brows + gaze onto handle!
        key_bone("brow_l", 1, [(1, -6), (14, 8), (24, 10)])
        key_bone("brow_r", 1, [(1, 6), (14, -8), (24, -10)])
        key_loc("eye_l", 0, [(1, 0.0), (14, 0.010), (24, 0.010)])
        key_loc("eye_r", 0, [(1, 0.0), (14, 0.010), (24, 0.010)])
    elif clip_name in ("open_door", "close_door"):
        sign = 1.0 if clip_name == "open_door" else -0.7
        key_bone("torso", 0, [(1, -10), (14, -15 * sign), (28, -6), (36, -2)])
        key_bone("torso", 1, [(1, 10), (16, -8 * sign), (36, 0)])
        key_bone("arm_r", 0, [(1, 72), (14, 86), (26, 44), (36, 12)])
        key_bone("arm_r", 2, [(1, 6), (14, 2), (36, -5)])
        key_bone("forearm_r", 0, [(1, 18), (14, 30), (26, 24), (36, 14)])
        key_bone("arm_l", 0, [(1, -6), (18, 14), (36, 6)])
        key_bone("arm_l", 2, [(1, 6), (36, 5)])
        key_bone("head", 0, [(1, -5), (18, 4), (36, 2)])
        key_loc("brow_l", 2, [(1, 0.0), (18, 0.016), (36, 0.012)])
        key_loc("brow_r", 2, [(1, 0.0), (18, 0.016), (36, 0.012)])
        add_blink(22)
    elif clip_name in ("pick_up", "place_down", "inspect_ground"):
        key_bone("torso", 0, [(1, 0), (14, -36), (28, -4)])
        key_bone("leg_l", 0, [(1, 0), (14, 28), (28, 0)])
        key_bone("shin_l", 0, [(1, -6), (14, -42), (28, -6)])
        key_bone("leg_r", 0, [(1, 0), (14, 28), (28, 0)])
        key_bone("shin_r", 0, [(1, -6), (14, -42), (28, -6)])
        key_bone("arm_r", 0, [(1, 4), (14, 64), (28, 18)])
        key_bone("head", 0, [(1, 0), (14, -20), (28, -4)])
    elif clip_name == "hold_lantern":
        key_bone("arm_r", 0, [(1, 68), (18, 72), (36, 68)])
        key_bone("forearm_r", 0, [(1, 24), (18, 28), (36, 24)])
        key_bone("torso", 1, [(1, -4), (18, 4), (36, -4)])
    elif clip_name == "nod":
        key_bone("head", 0, [(1, 0), (6, -16), (12, 4), (16, -12), (20, 0)])
    elif clip_name == "shake_head":
        key_bone("head", 1, [(1, 0), (6, -22), (12, 22), (18, -16), (24, 0)])
    elif clip_name == "startle":
        key_bone("torso", 0, [(1, 0), (6, 14), (14, -6), (22, -2)])
        key_bone("arm_l", 0, [(1, 4), (6, 56), (22, 12)])
        key_bone("arm_r", 0, [(1, 4), (6, 56), (22, 12)])
        key_bone("head", 0, [(1, 0), (6, 12), (22, -4)])
        key_loc("brow_l", 2, [(1, 0.0), (6, 0.018), (22, 0.005)])
        key_loc("brow_r", 2, [(1, 0.0), (6, 0.018), (22, 0.005)])
    elif clip_name == "sigh":
        key_bone("torso", 0, [(1, 0), (10, 6), (24, -12), (32, -4)])
        key_bone("head", 0, [(1, 0), (10, 6), (24, -16), (32, -6)])
        add_blink(18)
    elif clip_name in ("cheer", "wave"):
        key_bone("arm_r", 0, [(1, 10), (8, 145), (16, 130), (24, 148), (30, 14)])
        key_bone("forearm_r", 2, [(1, 0), (8, -20), (16, 20), (24, -20), (30, 0)])
        if clip_name == "cheer":
            key_bone("arm_l", 0, [(1, 10), (8, 145), (24, 145), (30, 14)])
    elif clip_name in ("talk_gesture", "point_forward", "brace_wind"):
        arm_p = 84 if clip_name == "point_forward" else 42
        key_bone("torso", 0, [(1, -4), (14, -10), (28, -4)])
        key_bone("arm_r", 0, [(1, 18), (14, arm_p), (28, 22)])
        key_bone("forearm_r", 0, [(1, 24), (14, 10 if clip_name == "point_forward" else 38), (28, 24)])
        key_bone("head", 0, [(1, -2), (14, -6), (28, -2)])
        add_blink(15)
    elif clip_name == "sword_slash_combo":
        key_bone("torso", 0, [(1, -6), (8, 8), (14, -18), (22, -12), (28, -6)])
        key_bone("torso", 1, [(1, 0), (8, -28), (14, 34), (22, -22), (28, 0)])
        key_bone("arm_r", 0, [(1, 24), (8, 128), (14, 52), (21, 110), (28, 30)])
        key_bone("arm_r", 2, [(1, -8), (8, -32), (14, 24), (21, -26), (28, -10)])
        key_bone("forearm_r", 0, [(1, 28), (8, 48), (14, 14), (21, 32), (28, 24)])
        key_bone("arm_l", 0, [(1, 22), (14, 48), (28, 26)])
        key_bone("leg_l", 0, [(1, 14), (14, 34), (28, 16)])
        key_bone("shin_l", 0, [(1, -18), (14, -36), (28, -20)])
        key_bone("leg_r", 0, [(1, -12), (14, -26), (28, -14)])
    elif clip_name == "heavy_overhead_strike":
        key_bone("torso", 0, [(1, -4), (11, 16), (18, -28), (26, -24), (34, -6)])
        key_bone("arm_r", 0, [(1, 28), (11, 156), (18, 36), (26, 32), (34, 26)])
        key_bone("forearm_r", 0, [(1, 26), (11, 44), (18, 12), (34, 24)])
        key_bone("arm_l", 0, [(1, 24), (11, 138), (18, 42), (34, 22)])
        key_bone("leg_l", 0, [(1, 10), (11, -8), (18, 40), (34, 16)])
        key_bone("shin_l", 0, [(1, -14), (18, -44), (34, -18)])
    elif clip_name == "shield_block_impact":
        key_bone("torso", 0, [(1, -8), (10, -16), (14, 8), (24, -10)])
        key_bone("torso", 1, [(1, -12), (10, -20), (24, -12)])
        key_bone("arm_l", 0, [(1, 56), (10, 78), (14, 72), (24, 62)])
        key_bone("arm_l", 2, [(1, -12), (10, -24), (24, -16)])
        key_bone("forearm_l", 0, [(1, 34), (10, 52), (24, 38)])
        key_bone("arm_r", 0, [(1, 22), (10, 36), (24, 24)])
        key_bone("leg_l", 0, [(1, 22), (10, 32), (24, 22)])
        key_bone("shin_l", 0, [(1, -28), (10, -40), (24, -28)])
        key_bone("leg_r", 0, [(1, -18), (10, -28), (24, -18)])
    elif clip_name == "draw_bow_aim":
        key_bone("torso", 1, [(1, -18), (14, -36), (28, -36)])
        key_bone("head", 1, [(1, 12), (14, 28), (28, 28)])
        key_bone("arm_l", 0, [(1, 30), (14, 88), (28, 88)])
        key_bone("forearm_l", 0, [(1, 14), (14, 6), (28, 6)])
        key_bone("arm_r", 0, [(1, 30), (14, 92), (28, 94)])
        key_bone("arm_r", 2, [(1, -6), (14, -22), (28, -24)])
        key_bone("forearm_r", 0, [(1, 24), (14, 96), (28, 102)])
    elif clip_name == "shoot_arrow":
        key_bone("torso", 1, [(1, -36), (6, -30), (18, -18)])
        key_bone("head", 1, [(1, 28), (6, 24), (18, 12)])
        key_bone("arm_l", 0, [(1, 88), (5, 92), (18, 48)])
        key_bone("arm_r", 0, [(1, 94), (4, 76), (18, 28)])
        key_bone("forearm_r", 0, [(1, 102), (4, 36), (18, 22)])
    elif clip_name == "cast_arcane_spell":
        key_bone("torso", 0, [(1, -4), (10, 10), (18, -14), (30, -6)])
        key_bone("arm_l", 0, [(1, 20), (10, 120), (18, 88), (30, 78)])
        key_bone("arm_l", 2, [(1, 8), (10, 24), (18, 14), (30, 12)])
        key_bone("arm_r", 0, [(1, 20), (10, 120), (18, 88), (30, 78)])
        key_bone("arm_r", 2, [(1, -8), (10, -24), (18, -14), (30, -12)])
        key_bone("head", 0, [(1, 0), (10, 12), (18, -4), (30, 0)])
    elif clip_name == "ride_mount_gallop":
        key_bone("torso", 0, [(1, -12), (5, -18), (9, -8), (13, -18), (17, -12)])
        key_bone("head", 0, [(1, 8), (9, 4), (17, 8)])
        key_bone("leg_l", 0, [(1, 54), (9, 58), (17, 54)])
        key_bone("leg_l", 2, [(1, 22), (17, 22)])
        key_bone("shin_l", 0, [(1, -64), (9, -68), (17, -64)])
        key_bone("leg_r", 0, [(1, 54), (9, 58), (17, 54)])
        key_bone("leg_r", 2, [(1, -22), (17, -22)])
        key_bone("shin_r", 0, [(1, -64), (9, -68), (17, -64)])
        key_bone("arm_l", 0, [(1, 46), (9, 54), (17, 46)])
        key_bone("forearm_l", 0, [(1, 36), (9, 44), (17, 36)])
        key_bone("arm_r", 0, [(1, 38), (9, 48), (17, 38)])
        key_bone("forearm_r", 0, [(1, 28), (9, 34), (17, 28)])
    else:  # idle (alive breathing + gentle blink!)
        key_bone("torso", 0, [(1, -1), (18, -4), (36, -1)])
        key_bone("head", 0, [(1, 1), (18, -2), (36, 1)])
        key_bone("head", 1, [(1, -3), (18, 3), (36, -3)])
        key_bone("arm_l", 0, [(1, 4), (18, 8), (36, 4)])
        key_bone("arm_l", 2, [(1, 5), (18, 6), (36, 5)])
        key_bone("forearm_l", 0, [(1, 14), (18, 20), (36, 14)])
        key_bone("arm_r", 0, [(1, 2), (18, 6), (36, 2)])
        key_bone("arm_r", 2, [(1, -5), (18, -6), (36, -5)])
        key_bone("forearm_r", 0, [(1, 12), (18, 18), (36, 12)])
        add_blink(20)

    return action


def _apply_bone_kframes_and_polish(
    bpy_mod: Any,
    arm_obj: Any,
    inst_id: str,
    kframes: List[Dict[str, Any]],
    polish: Dict[str, Any],
    frame_end: int,
) -> None:
    """Apply explicit Pose-to-Pose K-Frames + Disney 12-Principles Overlap, Anticipation, Overshoot & Alive Layer."""
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()

    overlap_base = int(polish.get("overlap_frames", 2))
    overshoot_fac = float(polish.get("overshoot_factor", 0.14))
    breath_int = float(polish.get("breathing_intensity", 0.35))

    # Cascade lag multiplier along kinematic chains (`pelvis -> torso -> neck -> head`, `arm -> forearm`)
    chain_lag = {
        "pelvis": 0,
        "torso": overlap_base,
        "neck": int(round(overlap_base * 1.5)),
        "head": overlap_base * 2,
        "arm_l": overlap_base // 2,
        "arm_r": overlap_base // 2,
        "forearm_l": int(round(overlap_base * 1.5)),
        "forearm_r": int(round(overlap_base * 1.5)),
        "brow_l": overlap_base * 2,
        "brow_r": overlap_base * 2,
        "eye_l": max(0, overlap_base - 1),  # Eyes lead head turns!
        "eye_r": max(0, overlap_base - 1),
    }

    # 1. Explicit Pose K-Frames Layer (Anticipation / Overshoot / Stepped / Bezier)
    if kframes:
        kf_act = bpy_mod.data.actions.new(name=f"BER_KFrames_{inst_id}")
        # Group keyframes per (bone, channel, axis) sorted by time
        channels: Dict[Tuple[str, str, int], List[Tuple[int, float, str]]] = {}
        for kf in kframes:
            bname = str(kf["bone"])
            if bname not in arm_obj.pose.bones:
                continue
            lag = chain_lag.get(bname, 0)
            f_loc = max(1, min(frame_end, int(kf["local_frame"]) + lag))
            interp = str(kf.get("interp", "bezier"))
            if kf.get("rot_deg") is not None:
                for ax in range(3):
                    val = math.radians(float(kf["rot_deg"][ax]))
                    channels.setdefault((bname, "rotation_euler", ax), []).append((f_loc, val, interp))
            if kf.get("loc") is not None:
                for ax in range(3):
                    val = float(kf["loc"][ax])
                    channels.setdefault((bname, "location", ax), []).append((f_loc, val, interp))
            if kf.get("scale") is not None:
                for ax in range(3):
                    val = float(kf["scale"][ax])
                    channels.setdefault((bname, "scale", ax), []).append((f_loc, val, interp))

        for (bname, prop, ax), raw_pts in channels.items():
            pts = sorted(raw_pts, key=lambda x: x[0])
            fc = _new_fcurve(kf_act, f'pose.bones["{bname}"].{prop}', ax)
            expanded: List[Tuple[int, float, str]] = []
            for i, (fr, val, mode) in enumerate(pts):
                prev_val = pts[i - 1][1] if i > 0 else (1.0 if prop == "scale" else 0.0)
                delta = val - prev_val
                if mode == "anticipation" and fr > 6 and abs(delta) > 1e-4:
                    expanded.append((max(1, fr - 5), prev_val - delta * 0.18, "bezier"))
                expanded.append((fr, val, mode))
                if mode == "overshoot" and overshoot_fac > 0.0 and fr + 9 <= frame_end and abs(delta) > 1e-4:
                    expanded.append((fr + 4, val + delta * overshoot_fac, "bezier"))
                    expanded.append((fr + 9, val, "bezier"))

            for fr, val, mode in expanded:
                kp = fc.keyframe_points.insert(fr, val)
                if mode == "stepped":
                    kp.interpolation = "CONSTANT"
                elif mode == "linear":
                    kp.interpolation = "LINEAR"
                else:
                    kp.interpolation = "BEZIER"

        track = arm_obj.animation_data.nla_tracks.new()
        track.name = f"VSDL_PoseKFrames_{inst_id}"
        strip = track.strips.new(name="pose_kframes", start=1, action=kf_act)
        if hasattr(strip, "action_slot") and getattr(kf_act, "slots", None) and len(kf_act.slots) > 0:
            strip.action_slot = kf_act.slots[0]
        strip.frame_end = float(frame_end)
        strip.blend_type = "ADD"
        strip.extrapolation = "HOLD_FORWARD"

    # 2. Secondary Micro-Life Layer (Breathing + Subtle Eye Saccades so character NEVER freezes!)
    if breath_int > 0.01 and frame_end >= 12:
        alive_act = bpy_mod.data.actions.new(name=f"BER_Alive_{inst_id}")
        if "torso" in arm_obj.pose.bones:
            fc_b = _new_fcurve(alive_act, 'pose.bones["torso"].rotation_euler', 0)
            for f in range(1, frame_end + 1, 18):
                phase = math.sin((f / 36.0) * 2.0 * math.pi)
                kp = fc_b.keyframe_points.insert(f, math.radians(-1.35 * breath_int * phase))
                kp.interpolation = "BEZIER"
        if "eye_l" in arm_obj.pose.bones and "eye_r" in arm_obj.pose.bones:
            for eb in ("eye_l", "eye_r"):
                fc_e = _new_fcurve(alive_act, f'pose.bones["{eb}"].location', 0)
                for f in range(1, frame_end + 1, 28):
                    saccade = 0.0035 * breath_int * math.sin(f * 0.73)
                    kp = fc_e.keyframe_points.insert(f, saccade)
                    kp.interpolation = "CONSTANT"
        a_track = arm_obj.animation_data.nla_tracks.new()
        a_track.name = f"VSDL_AliveMicro_{inst_id}"
        a_strip = a_track.strips.new(name="alive_micro", start=1, action=alive_act)
        if hasattr(a_strip, "action_slot") and getattr(alive_act, "slots", None) and len(alive_act.slots) > 0:
            a_strip.action_slot = alive_act.slots[0]
        a_strip.frame_end = float(frame_end)
        a_strip.blend_type = "ADD"


def _apply_lip_sync_action(bpy_mod: Any, arm_obj: Any, inst_id: str, amps: List[float], frame_end: int) -> None:
    """Keyframe 3D `mouth` bone scale from spoken dialogue RMS envelope (`lip_sync_frames`)."""
    if not amps or "mouth" not in arm_obj.pose.bones:
        return
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()

    act = bpy_mod.data.actions.new(name=f"BER_LipSync_{inst_id}")
    fc_z = _new_fcurve(act, 'pose.bones["mouth"].scale', 2)
    fc_x = _new_fcurve(act, 'pose.bones["mouth"].scale', 0)

    # Dialogue begins 6 frames into the shot (matching `_composite_film` delay!)
    lead_frames = 6
    for f in range(1, frame_end + 1):
        idx = f - 1 - lead_frames
        amp = float(amps[idx]) if 0 <= idx < len(amps) else 0.0
        kp_z = fc_z.keyframe_points.insert(f, 0.72 + 2.95 * amp)
        kp_z.interpolation = "LINEAR"
        kp_x = fc_x.keyframe_points.insert(f, 1.0 - 0.16 * amp)
        kp_x.interpolation = "LINEAR"

    track = arm_obj.animation_data.nla_tracks.new()
    track.name = f"VSDL_LipSync_{inst_id}"
    strip = track.strips.new(name="lip_sync", start=1, action=act)
    if hasattr(strip, "action_slot") and getattr(act, "slots", None) and len(act.slots) > 0:
        strip.action_slot = act.slots[0]
    strip.frame_end = float(frame_end)
    strip.blend_type = "REPLACE"


def _attach_actor_cinema_rig_lights(bpy_mod: Any, scene: Any, root: Any, inst_id: str) -> None:
    """Attach Squared-Media Three-Point Key + Rim Follow Lights to actor root so faces/eyes always shine."""
    key_ld = bpy_mod.data.lights.new(f"{inst_id}_CinemaKey", type="POINT")
    key_ld.energy = 24.0
    key_ld.color = (1.0, 0.90, 0.78)
    key_ld.shadow_soft_size = 0.45
    key_obj = bpy_mod.data.objects.new(f"{inst_id}_CinemaKey", key_ld)
    key_obj.location = (0.85, 1.35, 1.72)  # Local +Y is straight in front of the character's face!
    key_obj.parent = root
    scene.collection.objects.link(key_obj)

    rim_ld = bpy_mod.data.lights.new(f"{inst_id}_CinemaRim", type="POINT")
    rim_ld.energy = 30.0
    rim_ld.color = (0.46, 0.72, 1.0)
    rim_ld.shadow_soft_size = 0.35
    rim_obj = bpy_mod.data.objects.new(f"{inst_id}_CinemaRim", rim_ld)
    rim_obj.location = (-0.90, -1.05, 1.95)
    rim_obj.parent = root
    scene.collection.objects.link(rim_obj)


def _setup_universal_weather(bpy_mod: Any, scene: Any, weather: str, fps: int, frame_end: int) -> None:
    _setup_universal_weather_impl(bpy_mod, scene, weather, fps, frame_end, _new_fcurve, _bind_object_action)


def _apply_locomotion_physics_action(
    bpy_mod: Any,
    root_obj: Any,
    arm_obj: Any,
    inst_id: str,
    loco: Dict[str, Any],
    frame_end: int,
) -> None:
    """Apply exact arc-length phase-locked gait & friction-governed root trajectory (zero foot slip!)."""
    r_act = bpy_mod.data.actions.new(name=f"BER_RootPhysics_{inst_id}")
    for ax in range(3):
        fc_r = _new_fcurve(r_act, "location", ax)
        for row in loco.get("root_positions", []):
            kp = fc_r.keyframe_points.insert(int(row[0]), float(row[ax + 1]))
            kp.interpolation = "LINEAR"
    if loco.get("yaw_curve"):
        fc_yaw = _new_fcurve(r_act, "rotation_euler", 2)
        for f_y, y_deg in loco["yaw_curve"]:
            kp_y = fc_yaw.keyframe_points.insert(int(f_y), math.radians(float(y_deg)))
            kp_y.interpolation = "LINEAR"
    _bind_object_action(root_obj, r_act)

    if arm_obj is None:
        return
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()

    g_act = bpy_mod.data.actions.new(name=f"BER_GaitPhysics_{inst_id}")
    is_quadruped = "leg_fl" in arm_obj.pose.bones
    quad_bone_map = {
        "leg_l": ("leg_fl", "leg_br"),
        "shin_l": ("shin_fl", "shin_br"),
        "leg_r": ("leg_fr", "leg_bl"),
        "shin_r": ("shin_fr", "shin_bl"),
    }
    for bname, axes_dict in (loco.get("bone_rot_curves") or {}).items():
        targets = quad_bone_map.get(bname, (bname,)) if is_quadruped else (bname,)
        for tb in targets:
            if tb not in arm_obj.pose.bones:
                continue
            for ax_str, pts in axes_dict.items():
                fc_b = _new_fcurve(g_act, f'pose.bones["{tb}"].rotation_euler', int(ax_str))
                for f_i, deg_v in pts:
                    kp = fc_b.keyframe_points.insert(int(f_i), math.radians(float(deg_v)))
                    kp.interpolation = "LINEAR"

    for bname, axes_dict in (loco.get("bone_loc_curves") or {}).items():
        if bname not in arm_obj.pose.bones:
            continue
        for ax_str, pts in axes_dict.items():
            fc_l = _new_fcurve(g_act, f'pose.bones["{bname}"].location', int(ax_str))
            for f_i, m_v in pts:
                kp = fc_l.keyframe_points.insert(int(f_i), float(m_v))
                kp.interpolation = "LINEAR"

    track = arm_obj.animation_data.nla_tracks.new()
    track.name = f"VSDL_L0_BiomechanicalGait_{inst_id}"
    strip = track.strips.new(name=loco.get("clip_id", "walk"), start=1, action=g_act)
    if hasattr(strip, "action_slot") and getattr(g_act, "slots", None) and len(g_act.slots) > 0:
        strip.action_slot = g_act.slots[0]
    strip.frame_end = float(frame_end)
    strip.extrapolation = "HOLD_FORWARD"


def _push_nla_clip(arm_obj: Any, action: Any, act_cfg: Dict[str, Any]) -> None:
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    loc_s, loc_e = int(act_cfg["local_range"][0]), int(act_cfg["local_range"][1])
    track = arm_obj.animation_data.nla_tracks.new()
    track.name = f"VSDL_L{act_cfg.get('layer', 0)}_{act_cfg['clip']}_{loc_s}"
    strip = track.strips.new(name=act_cfg["clip"], start=loc_s, action=action)
    if hasattr(strip, "action_slot") and getattr(action, "slots", None) and len(action.slots) > 0:
        strip.action_slot = action.slots[0]

    span = max(1.0, float(loc_e - loc_s + 1))
    cycle = max(1.0, float(act_cfg.get("cycle_frames", 24)))
    act_range = getattr(action, "frame_range", (1.0, cycle + 1.0))
    raw_act_len = max(1.0, float(act_range[1] - act_range[0]))
    if act_cfg.get("loop", False):
        strip.scale = cycle / raw_act_len
        strip.repeat = max(0.25, span / cycle)
    else:
        strip.scale = span / raw_act_len
    strip.blend_in = min(float(act_cfg.get("blend_in", 4)), span * 0.4)
    strip.blend_out = min(float(act_cfg.get("blend_out", 4)), span * 0.4)
    strip.influence = float(act_cfg.get("weight", 1.0))
    strip.extrapolation = "HOLD_FORWARD"
    if int(act_cfg.get("layer", 0)) > 0:
        strip.blend_type = "REPLACE"


def execute_shot_manifest(
    manifest_path: Path,
    project_root: Path,
    blend_out: Path,
    frames_dir: Path,
    inspection_out: Path,
    only_frame: int | None = None,
) -> None:
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    project_root = project_root.resolve()
    manifest_path = manifest_path.resolve()
    manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    shot_id = str(manifest["shot_id"])
    assert_valid_shot_manifest(manifest)
    t_stage_start = time.monotonic()
    fps = int(manifest["fps"])
    width, height = int(manifest["resolution"][0]), int(manifest["resolution"][1])
    frame_end = int(manifest["local_frame_end"])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.frame_start = 1
    scene.frame_end = frame_end

    if manifest.get("render_engine") == "cycles":
        configure_cycles_gpu_raytracing(bpy, scene, is_final=manifest.get("render_mode") == "final")
    else:
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except (AttributeError, RuntimeError, TypeError):
            try:
                scene.render.engine = "BLENDER_EEVEE"
            except (AttributeError, RuntimeError, TypeError) as exc:
                record_engine_warning("executor", "EEVEE_ENGINE_SET", "Failed selecting EEVEE render engine", exc)
        if hasattr(scene, "eevee"):
            taa_samples = (
                8
                if manifest.get("render_mode") == "preview"
                else (16 if (width * height <= 1280 * 720 or int(manifest.get("global_frame_range", [0, 240])[1]) >= 1200) else 32)
            )
            for attr, val in (
                ("taa_render_samples", taa_samples),
                ("use_raytracing", True),
                ("use_volumetric_shadows", True),
            ):
                if hasattr(scene.eevee, attr):
                    try:
                        setattr(scene.eevee, attr, val)
                    except (AttributeError, RuntimeError, TypeError) as exc:
                        record_engine_warning("executor", "EEVEE_ATTR_WARN", f"Could not set eevee.{attr}={val}", exc)

    base_exposure = float(manifest["lighting"].get("exposure", 0.0))
    style_profile = str(manifest.get("style_profile") or "voxel_cinema")
    outline_thickness_px = float(manifest.get("outline_thickness_px", 2.2))
    anime_step_mode = str(manifest.get("anime_step_mode") or "smooth_24")
    is_npr_style = style_profile in ("ghibli_cel_2d", "anime_modern_cel", "hybrid_25d_storybook")
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
        scene.view_settings.exposure = base_exposure
    except (AttributeError, RuntimeError, TypeError) as exc:
        record_engine_warning("executor", "AGX_COLOR_MGMT", "AgX color transform setup incomplete", exc)

    photo_preset = str(manifest.get("photography_preset") or "")
    if is_npr_style:
        configure_npr_color_management(bpy, scene, style_profile=style_profile, exposure=base_exposure)
        if style_profile == "anime_modern_cel" or photo_preset:
            setup_anime_compositor(bpy, scene, style_profile=style_profile, photography_preset=photo_preset)
    elif photo_preset:
        setup_anime_compositor(bpy, scene, style_profile="anime_modern_cel", photography_preset=photo_preset)
    else:
        _setup_compositor_bloom(bpy, scene)

    # 1. Load Environment Asset (.blend or normalized .obj, confined strictly to assets/)
    env_cfg = manifest["environment"]
    env_file = _safe_asset_path(project_root, env_cfg["blend_path"])
    if env_file.suffix.lower() == ".obj":
        _load_obj_into_scene(bpy, scene, env_file, f"Env_{env_cfg['asset_id']}", env_cfg["asset_id"], "environment")
        sun = bpy.data.lights.new("ImportedEnv_Sun", type="SUN")
        sun.energy = 2.0
        sun_obj = bpy.data.objects.new("ImportedEnv_Sun", sun)
        sun_obj.rotation_euler = (math.radians(50), math.radians(-20), math.radians(30))
        scene.collection.objects.link(sun_obj)
    else:
        with bpy.data.libraries.load(str(env_file), link=False) as (data_from, data_to):
            data_to.collections = list(data_from.collections)
            data_to.worlds = list(data_from.worlds)
        for col in data_to.collections:
            if col is not None:
                scene.collection.children.link(col)
                for obj in col.all_objects:
                    if (
                        obj.type == "MESH"
                        and not obj.get("semantic_role")
                        and not any(tok in obj.name for tok in ("Sky", "Mist", "Horizon", "prop_front_door"))
                    ):
                        obj["semantic_role"] = "environment"
        for w in data_to.worlds:
            if w is not None:
                scene.world = w
                break

    # Dedicated Cinematography Lighting Director, Volumetric God-Rays & Practical Light Harvester!
    is_stage_25d = any(o.get("semantic_role") == "stage_25d_plane" for o in scene.objects)
    weather = manifest["lighting"].get("weather", "clear")
    preset_id = str(manifest["lighting"].get("preset", "night_rain"))
    cam_init_pos = tuple(float(x) for x in manifest["camera"]["position"])
    cam_init_look = tuple(float(x) for x in manifest["camera"]["look_at"])
    if is_npr_style and is_stage_25d:
        setup_ghibli_stage_lighting(
            bpy,
            scene,
            preset_id=preset_id,
            cam_pos=cam_init_pos,  # type: ignore[arg-type]
            look_at=cam_init_look,  # type: ignore[arg-type]
        )
        if weather != "clear":
            _setup_universal_weather(bpy, scene, weather, fps, frame_end)
    elif style_profile == "anime_modern_cel":
        setup_anime_cinema_lighting(
            bpy,
            scene,
            preset_id=preset_id,
            cam_pos=cam_init_pos,  # type: ignore[arg-type]
            look_at=cam_init_look,  # type: ignore[arg-type]
        )
        if weather != "clear":
            _setup_universal_weather(bpy, scene, weather, fps, frame_end)
    else:
        apply_cinematography_lighting_director(
            bpy,
            scene,
            preset_id=preset_id,
            weather=weather,
            cam_pos=cam_init_pos,  # type: ignore[arg-type]
            look_at=cam_init_look,  # type: ignore[arg-type]
            frame_end=frame_end,
        )
        _setup_universal_weather(bpy, scene, weather, fps, frame_end)

        # 1b. 360° Horizon Vista Ring, Fluttering Fortress War Banners & Instanced Background Crowd!
        if manifest.get("horizon_vista") is not False:
            ensure_360_horizon_vista(bpy, scene, env_cfg["asset_id"], preset_id=preset_id, weather=weather)
        spawn_fluttering_fortress_banners(
            bpy, scene, env_cfg["asset_id"], weather, fps, frame_end, _bind_object_action, _new_fcurve
        )
    if manifest.get("background_crowd"):
        spawn_instanced_background_crowd(
            bpy, scene, manifest["background_crowd"], fps, frame_end, _bind_object_action, _new_fcurve
        )

    # 2. Load Props (both `.blend` and `.obj` supported + `prop_roots` tracked for VSDL v0.2 keyframes & dissolve!)
    prop_roots: Dict[str, Any] = {}
    for pr in manifest.get("props", []):
        pr_file = _safe_asset_path(project_root, pr["file_path"])
        rx_d, ry_d, rz_d = (float(v) for v in (pr.get("rot_deg") or [0.0, 0.0, 0.0]))
        rz_total = rz_d + float(pr.get("yaw_deg", 0.0))
        if pr_file.suffix.lower() == ".obj":
            p_obj = _load_obj_into_scene(bpy, scene, pr_file, pr["instance_id"], pr["asset_id"], "prop")
            p_obj.location = tuple(float(x) for x in pr["position"])
            p_obj.rotation_euler = (math.radians(rx_d), math.radians(ry_d), math.radians(rz_total))
            s = float(pr.get("scale", 1.0))
            p_obj.scale = (s, s, s)
            prop_roots[str(pr["instance_id"])] = p_obj
        else:
            p_root = bpy.data.objects.new(pr["instance_id"], None)
            p_root.location = tuple(float(x) for x in pr["position"])
            p_root.rotation_euler = (math.radians(rx_d), math.radians(ry_d), math.radians(rz_total))
            s = float(pr.get("scale", 1.0))
            p_root.scale = (s, s, s)
            scene.collection.objects.link(p_root)
            with bpy.data.libraries.load(str(pr_file), link=False) as (d_f, d_t):
                d_t.objects = list(d_f.objects)
            for po in d_t.objects:
                if po is not None:
                    po.name = f"{pr['instance_id']}_{po.name}"
                    scene.collection.objects.link(po)
                    if po.parent is None:
                        po.parent = p_root
            prop_roots[str(pr["instance_id"])] = p_root
    bake_prop_keyframes(bpy, prop_roots, manifest.get("props", []), frame_end, _new_fcurve, _bind_object_action)

    # 2b. Universal Character-Environment De-Penetration & Grounding Solver (before baking actions/IK!)
    resolve_character_environment_clearance(bpy, scene, manifest.get("characters", []), fps=fps)

    # 3. Load Character Assets, Motions, Lip-Sync & Three-Point Cinema Follow Lights
    char_roots: Dict[str, Any] = {}
    char_arms: Dict[str, Any] = {}
    prop_stabilize_jobs: List[Dict[str, Any]] = []
    for ch in manifest.get("characters", []):
        ch_blend = _safe_asset_path(project_root, ch["blend_path"])
        with bpy.data.libraries.load(str(ch_blend), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)

        inst_id = str(ch["instance_id"])
        root = bpy.data.objects.new(f"Instance_{inst_id}", None)
        root["vsdl_instance_id"] = inst_id
        root["asset_id"] = ch["asset_id"]
        root["semantic_role"] = "character_root"
        scene.collection.objects.link(root)
        char_roots[inst_id] = root

        arm_obj = None
        for obj in data_to.objects:
            if obj is None:
                continue
            obj.name = f"{inst_id}_{obj.name}"
            obj["vsdl_instance_id"] = inst_id
            obj["asset_id"] = ch["asset_id"]
            scene.collection.objects.link(obj)
            if obj.parent is None:
                obj.parent = root
            if obj.type == "ARMATURE" and arm_obj is None:
                arm_obj = obj
        if arm_obj is not None:
            char_arms[inst_id] = arm_obj

        pos = tuple(float(x) for x in ch["position"])
        yaw_rad = math.radians(float(ch.get("yaw_deg", 0.0)))
        root.location = pos
        root.rotation_euler = (0.0, 0.0, yaw_rad)

        if not is_npr_style:
            attach_camera_relative_hero_lights(
                bpy,
                scene,
                root,
                inst_id,
                cam_pos=cam_init_pos,  # type: ignore[arg-type]
                preset_id=preset_id,
            )

        # Scale NPR silhouette outline thickness per VSDL `outline_thickness_px`
        for ch_child in data_to.objects:
            if ch_child is not None and ch_child.type == "MESH":
                out_mod = ch_child.modifiers.get("NPR_SilhouetteOutline")
                if out_mod is not None:
                    if outline_thickness_px <= 0.0:
                        out_mod.show_render = False
                        out_mod.show_viewport = False
                    else:
                        base_t = float(ch_child.get("npr_outline_base_thickness") or abs(out_mod.thickness) or 0.0085)
                        out_mod.thickness = -base_t * (outline_thickness_px / 2.2)

        # Attach Bone-Socketed Weapons, Shields & Lanterns (`equipped_props`)!
        if arm_obj is not None and ch.get("equipped_props"):
            has_vrm_hands = "hand_r" in arm_obj.data.bones
            socket_bone_map = {
                "hand_r": "hand_r" if has_vrm_hands else "forearm_r",
                "hand_l": "hand_l" if "hand_l" in arm_obj.data.bones else "forearm_l",
                "back": "torso",
                "head": "head",
            }
            for eq_i, eq in enumerate(ch["equipped_props"]):
                b_target = socket_bone_map.get(str(eq.get("socket", "hand_r")), "forearm_r")
                if b_target not in arm_obj.data.bones:
                    continue
                eq_file = _safe_asset_path(project_root, eq["file_path"])
                sock_holder = bpy.data.objects.new(f"{inst_id}_Socket_{eq_i}", None)
                scene.collection.objects.link(sock_holder)

                # Position `sock_holder` right at the moving Hand Fist (`forearm` tail) while normalizing
                # socket local axes to intuitive Character Space (`+X Right`, `+Y Forward`, `+Z Up`)!
                from_sock = eq.get("from_socket")
                sw_frame = int(eq.get("switch_at_frame") or 0)
                raw_off = eq.get("offset") or [0.0, 0.0, 0.0]
                raw_rot = eq.get("rot_deg") or [0.0, 0.0, 0.0]
                sc_v = float(eq.get("scale", 1.0))

                ergo = classify_handheld_prop(
                    str(eq.get("asset_id", "")),
                    str(eq.get("file_path", "")),
                    str(eq.get("socket", "hand_r")),
                    explicit_archetype=eq.get("archetype"),
                )
                eff_rot = (
                    float(raw_rot[0]) + ergo.local_rot_deg[0],
                    float(raw_rot[1]) + ergo.local_rot_deg[1],
                    float(raw_rot[2]) + ergo.local_rot_deg[2],
                )
                eff_off = compute_grip_aligned_socket_offset(
                    profile=ergo,
                    eff_rot_deg=eff_rot,
                    grip_anchor=eq.get("grip_anchor"),
                    scale=sc_v,
                    user_offset=raw_off,
                )

                if from_sock and sw_frame > 1 and socket_bone_map.get(str(from_sock)) in arm_obj.data.bones:
                    # Dynamic Scabbard-to-Hand Socket Switching (`from_socket -> socket` at `sw_frame`)!
                    b_from = socket_bone_map[str(from_sock)]
                    anc_from = bpy.data.objects.new(f"{inst_id}_SockAncFrom_{eq_i}", None)
                    anc_to = bpy.data.objects.new(f"{inst_id}_SockAncTo_{eq_i}", None)
                    scene.collection.objects.link(anc_from)
                    scene.collection.objects.link(anc_to)

                    for anc_o, bn_nm, is_back in ((anc_from, b_from, from_sock == "back"), (anc_to, b_target, eq.get("socket") == "back")):
                        b_ref = arm_obj.data.bones[bn_nm]
                        anc_o.parent = arm_obj
                        anc_o.parent_type = "BONE"
                        anc_o.parent_bone = bn_nm
                        anc_o.matrix_parent_inverse = b_ref.matrix_local.to_3x3().inverted().to_4x4()
                        if is_back:
                            # Diagonal scabbard position across back (`hilt clearing blocky head over right shoulder`)
                            back_ergo = classify_handheld_prop(str(eq.get("asset_id", "")), str(eq.get("file_path", "")), "back")
                            anc_o.location = back_ergo.local_offset
                            anc_o.rotation_euler = (
                                math.radians(back_ergo.local_rot_deg[0]),
                                math.radians(back_ergo.local_rot_deg[1]),
                                math.radians(back_ergo.local_rot_deg[2]),
                            )
                        else:
                            anc_o.location = eff_off
                            anc_o.rotation_euler = (
                                math.radians(eff_rot[0]),
                                math.radians(eff_rot[1]),
                                math.radians(eff_rot[2]),
                            )

                    sock_holder.scale = (sc_v, sc_v, sc_v)
                    c_from = sock_holder.constraints.new("COPY_TRANSFORMS")
                    c_from.target = anc_from
                    c_to = sock_holder.constraints.new("COPY_TRANSFORMS")
                    c_to.target = anc_to

                    for fr_s, inf_from, inf_to in ((1, 1.0, 0.0), (max(1, sw_frame - 1), 1.0, 0.0), (sw_frame, 0.0, 1.0)):
                        c_from.influence = inf_from
                        c_from.keyframe_insert(data_path="influence", frame=fr_s)
                        c_to.influence = inf_to
                        c_to.keyframe_insert(data_path="influence", frame=fr_s)
                elif ergo.world_stabilize:
                    # World-Stabilized Physical Prop (Shields stay upright & facing threat; Bows aim level; Lanterns hang plumb!)
                    sock_holder.scale = (sc_v, sc_v, sc_v)
                    prop_stabilize_jobs.append(
                        {
                            "holder": sock_holder,
                            "arm_obj": arm_obj,
                            "root_obj": root,
                            "bone_name": b_target,
                            "profile": ergo,
                            "grip_anchor": eq.get("grip_anchor"),
                            "scale": sc_v,
                            "user_offset": (float(raw_off[0]), float(raw_off[1]), float(raw_off[2])),
                            "actions": ch.get("actions") or [],
                            "incoming_threats": (
                                ch.get("incoming_threats")
                                or (ch.get("continuous_pose_slice") or {}).get("incoming_threats")
                                or []
                            ),
                        }
                    )
                else:
                    bone_ref = arm_obj.data.bones[b_target]
                    sock_holder.parent = arm_obj
                    sock_holder.parent_type = "BONE"
                    sock_holder.parent_bone = b_target
                    sock_holder.matrix_parent_inverse = bone_ref.matrix_local.to_3x3().inverted().to_4x4()
                    sock_holder.location = eff_off
                    sock_holder.rotation_euler = (
                        math.radians(eff_rot[0]),
                        math.radians(eff_rot[1]),
                        math.radians(eff_rot[2]),
                    )
                    sock_holder.scale = (sc_v, sc_v, sc_v)

                if eq_file.suffix.lower() == ".obj":
                    eo = _load_obj_into_scene(bpy, scene, eq_file, f"{inst_id}_Eq_{eq_i}", eq["asset_id"], "equipped_prop")
                    eo["owner_instance_id"] = str(inst_id)
                    eo["holder_socket"] = str(eq.get("socket", "hand_r"))
                    eo["from_socket"] = str(eq.get("from_socket") or "")
                    eo["switch_at_frame"] = int(sw_frame)
                    eo["two_handed"] = bool(eq.get("two_handed", False))
                    eo.parent = sock_holder
                else:
                    with bpy.data.libraries.load(str(eq_file), link=False) as (ef_from, ef_to):
                        ef_to.objects = list(ef_from.objects)
                    for eo in ef_to.objects:
                        if eo is not None:
                            eo.name = f"{inst_id}_Eq_{eq_i}_{eo.name}"
                            eo["semantic_role"] = "equipped_prop"
                            eo["owner_instance_id"] = str(inst_id)
                            eo["holder_socket"] = str(eq.get("socket", "hand_r"))
                            eo["from_socket"] = str(eq.get("from_socket") or "")
                            eo["switch_at_frame"] = int(sw_frame)
                            eo["two_handed"] = bool(eq.get("two_handed", False))
                            scene.collection.objects.link(eo)
                            if eo.parent is None:
                                eo.parent = sock_holder

        if arm_obj is not None:
            # 5-Layer Organic Motion Engine v2 (Mocap/Synth + Closed-Form Foot IK & 3D CoM Contrapposto
            # + Kinetic Whip Phase-Cascade + 2nd-Order Spring Inertia + C2 Inertialization Blending!)
            bake_unified_organic_character_action(
                bpy_mod=bpy,
                root_obj=root,
                arm_obj=arm_obj,
                ch_manifest=ch,
                fps=fps,
                frame_end=frame_end,
                new_fcurve_fn=_new_fcurve,
                bind_object_action_fn=_bind_object_action,
                project_root=project_root,
                anime_step_mode=anime_step_mode,
            )
            bake_uv_face_atlas_animation(
                bpy_mod=bpy,
                arm_obj=arm_obj,
                inst_id=inst_id,
                expression_keyframes=ch.get("expression_keyframes") or [],
                lip_sync_frames=ch.get("lip_sync_frames") or [],
                frame_end=frame_end,
                fps=fps,
            )
            bake_vrm_blendshape_expressions(
                bpy_mod=bpy,
                arm_obj=arm_obj,
                inst_id=inst_id,
                expression_keyframes=ch.get("expression_keyframes") or [],
                lip_sync_frames=ch.get("lip_sync_frames") or [],
                frame_end=frame_end,
                fps=fps,
                performance_track=ch.get("performance_track"),
            )

    # 3b. Bind Mounted Riders (`mounted_on`) onto Mount Saddle Socket & Spawn 3D Voxel Combat VFX!
    for ch in manifest.get("characters", []):
        mount_id = ch.get("mounted_on")
        rider_root = char_roots.get(str(ch["instance_id"]))
        mount_arm = char_arms.get(str(mount_id)) if mount_id else None
        if rider_root is not None and mount_arm is not None and "saddle" in mount_arm.data.bones:
            saddle_b = mount_arm.data.bones["saddle"]
            if rider_root.animation_data is not None:
                rider_root.animation_data_clear()
            rider_root.parent = mount_arm
            rider_root.parent_type = "BONE"
            rider_root.parent_bone = "saddle"
            rider_root.matrix_parent_inverse = saddle_b.matrix_local.to_3x3().inverted().to_4x4()
            # Seat rider pelvis (`z=0.675m` above feet) squarely onto saddle cushion (`-0.56m` root offset)
            rider_root.location = (0.0, -0.04, -0.56)
            rider_root.rotation_euler = (0.0, 0.0, 0.0)

    # 3c. Bake World-Stabilized Prop Ergonomics (Upright Forward-Facing Shields, Sightline Bows & Gravity Lanterns!)
    t_prop_bake_0 = time.monotonic()
    if prop_stabilize_jobs:
        bake_world_stabilized_prop_physics(
            bpy_mod=bpy,
            scene=scene,
            StabilizeJobs=prop_stabilize_jobs,
            fps=fps,
            frame_end=frame_end,
            bind_action_fn=_bind_object_action,
            new_fcurve_fn=_new_fcurve,
        )

    if manifest.get("vfx_events"):
        spawn_shot_voxel_vfx(
            bpy,
            scene,
            manifest["vfx_events"],
            fps=fps,
            frame_end=frame_end,
            bind_action_fn=_bind_object_action,
            new_fcurve_fn=_new_fcurve,
        )

    animate_deforming_bow_and_spawn_projectiles(
        bpy,
        scene,
        project_root,
        manifest.get("characters", []),
        manifest.get("projectiles", []),
        frame_end=frame_end,
        bind_action_fn=_bind_object_action,
        new_fcurve_fn=_new_fcurve,
    )
    apply_global_shader_wind_sway(bpy, scene, weather=weather, fps=fps, frame_end=frame_end)
    prop_bake_sec = round(time.monotonic() - t_prop_bake_0, 4)

    # 4. Execute Synchronized Environment Events (Door Hinge + Interior Crimson Glow + Fade Out)
    fade_ranges: List[Tuple[int, int, float]] = []
    for ev in manifest.get("events", []):
        kind = ev["kind"]
        loc_s, loc_e = int(ev["local_range"][0]), int(ev["local_range"][1])
        anchor = ev.get("anchor_data") or {}
        if kind == "door_open":
            hinge_name = anchor.get("hinge_object", "prop_front_door")
            door_obj = bpy.data.objects.get(hinge_name)
            if door_obj is not None:
                angle_deg = float(ev.get("params", {}).get("angle_deg", 78.0))
                curve_pts = ev.get("hinge_physics_curve") or solve_hinged_door_curve(
                    loc_s, max(loc_s + 2, loc_e), angle_deg
                )
                d_act = bpy.data.actions.new(name=f"BER_DoorPhysics_{shot_id}")
                fc_d = _new_fcurve(d_act, "rotation_euler", 2)
                for f_d, ang_d in curve_pts:
                    kp_d = fc_d.keyframe_points.insert(int(f_d), math.radians(float(ang_d)))
                    kp_d.interpolation = "LINEAR"
                _bind_object_action(door_obj, d_act)
        elif kind == "light_intensity":
            light_name = anchor.get("light_object", "Door_RedGlow_Light")
            l_obj = bpy.data.objects.get(light_name)
            if l_obj is not None and l_obj.type == "LIGHT":
                e0 = float(ev.get("params", {}).get("from_energy", 180.0))
                e1 = float(ev.get("params", {}).get("to_energy", 850.0))
                l_obj.data.energy = e0
                l_obj.data.keyframe_insert(data_path="energy", frame=loc_s)
                l_obj.data.energy = e1
                l_obj.data.keyframe_insert(data_path="energy", frame=max(loc_s + 1, loc_e))
        elif kind == "fade_out":
            to_exp = float(ev.get("params", {}).get("to_exposure", -9.0))
            fade_ranges.append((loc_s, max(loc_s + 1, loc_e), to_exp))

    # 5. Deterministic Camera Director + Raycast Occlusion Solver
    bpy.context.view_layer.update()
    solid_env_objs = [
        o
        for o in scene.objects
        if o.type == "MESH" and o.get("semantic_role") in ("environment", "prop")
    ]

    cam_cfg = manifest["camera"]
    solved_rig = cam_cfg.get("solved_rig_track")
    cam_data = bpy.data.cameras.new(name=f"Cam_{shot_id}")
    cam_data.type = "ORTHO" if cam_cfg.get("projection") == "orthographic" else "PERSP"
    if cam_data.type == "PERSP":
        # Standardize 36mm Full-Frame HORIZONTAL cinema optics across both rig & manual shots!
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.sensor_width = float(SENSOR_WIDTH_MM)
    cam_data.lens = float(cam_cfg.get("focal_length_mm", 35.0))
    cam_obj = bpy.data.objects.new(name=f"Cam_{shot_id}", object_data=cam_data)
    cam_obj["semantic_role"] = "shot_camera"
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    p0 = Vector(tuple(float(x) for x in cam_cfg["position"]))
    l0 = Vector(tuple(float(x) for x in cam_cfg["look_at"]))
    base_lens = float(cam_cfg.get("focal_length_mm", 35.0))
    base_roll = float(cam_cfg.get("roll_deg", 0.0))
    base_fstop = float(cam_cfg.get("dof_fstop") or 2.8)
    sway_amt = float(cam_cfg.get("handheld_sway", 0.18))
    mov = cam_cfg.get("movement") or {"type": "static", "easing": "linear"}
    mtype = mov.get("type", "static")
    p1 = Vector(tuple(float(x) for x in mov["to"])) if mov.get("to") else p0
    l1 = Vector(tuple(float(x) for x in mov["look_at_to"])) if mov.get("look_at_to") else l0
    orbit_deg = float(mov.get("orbit_deg") or 35.0)
    easing = str(mov.get("easing", "ease_in_out"))
    cam_kfs = sorted(cam_cfg.get("keyframes") or [], key=lambda k: int(k.get("local_frame", k.get("frame", 1))))

    if cam_cfg.get("dof_fstop") or solved_rig or any(k.get("dof_fstop") for k in cam_kfs):
        cam_data.dof.use_dof = True
        cam_data.dof.aperture_fstop = base_fstop

    def _eval_cam_kframes(f_idx: int) -> Tuple[Any, Any, float, float, float]:
        if len(cam_kfs) < 2:
            raw_t = (f_idx - 1) / float(max(1, frame_end - 1))
            alpha = _eval_easing(raw_t, easing)
            cur_l_v = l0.lerp(l1, alpha)
            if mtype == "orbit":
                rel = p0 - l0
                ang = math.radians(orbit_deg * alpha)
                cos_a, sin_a = math.cos(ang), math.sin(ang)
                cur_p_v = cur_l_v + Vector((rel.x * cos_a - rel.y * sin_a, rel.x * sin_a + rel.y * cos_a, rel.z))
            else:
                cur_p_v = p0.lerp(p1, alpha)
            return cur_p_v, cur_l_v, base_lens, base_roll, base_fstop

        # Smooth C1 Centripetal Catmull-Rom Spline when >=3 non-stepped K-frames exist!
        has_stepped = any(str(k.get("interp", "")) == "stepped" for k in cam_kfs)
        if len(cam_kfs) >= 3 and not has_stepped:
            f_first = int(cam_kfs[0].get("local_frame", 1))
            f_last = max(f_first + 1, int(cam_kfs[-1].get("local_frame", frame_end)))
            u_sp = max(0.0, min(1.0, (f_idx - f_first) / float(f_last - f_first)))
            p_pts = [tuple(float(x) for x in k["position"]) for k in cam_kfs]
            l_pts = [tuple(float(x) for x in k["look_at"]) for k in cam_kfs]
            sp_p = evaluate_catmull_rom_vec3(p_pts, u_sp)
            sp_l = evaluate_catmull_rom_vec3(l_pts, u_sp)
            # Scalar lens/roll/fstop interpolated across active segment
            cur_f_mm, cur_r_d, cur_fs = base_lens, base_roll, base_fstop
            for idx_k in range(len(cam_kfs) - 1):
                ka, kb = cam_kfs[idx_k], cam_kfs[idx_k + 1]
                fa = int(ka.get("local_frame", 1))
                fb = max(fa + 1, int(kb.get("local_frame", frame_end)))
                if f_idx <= fb or idx_k == len(cam_kfs) - 2:
                    st = _eval_easing(max(0.0, min(1.0, (f_idx - fa) / float(fb - fa))), "ease_in_out")
                    fa_m = float(ka.get("focal_length_mm") or base_lens)
                    fb_m = float(kb.get("focal_length_mm") or fa_m)
                    ra_d = float(ka.get("roll_deg", base_roll))
                    rb_d = float(kb.get("roll_deg", ra_d))
                    da_f = float(ka.get("dof_fstop") or base_fstop)
                    db_f = float(kb.get("dof_fstop") or da_f)
                    cur_f_mm = fa_m + (fb_m - fa_m) * st
                    cur_r_d = ra_d + (rb_d - ra_d) * st
                    cur_fs = da_f + (db_f - da_f) * st
                    break
            return Vector(sp_p), Vector(sp_l), cur_f_mm, cur_r_d, cur_fs

        # Segment-wise interpolation (supports Stepped Cuts & 2-point Dolly-Zoom!)
        if f_idx <= int(cam_kfs[0].get("local_frame", 1)):
            k = cam_kfs[0]
            return (
                Vector(tuple(float(x) for x in k["position"])),
                Vector(tuple(float(x) for x in k["look_at"])),
                float(k.get("focal_length_mm") or base_lens),
                float(k.get("roll_deg", base_roll)),
                float(k.get("dof_fstop") or base_fstop),
            )
        for idx_k in range(len(cam_kfs) - 1):
            ka, kb = cam_kfs[idx_k], cam_kfs[idx_k + 1]
            fa = int(ka.get("local_frame", 1))
            fb = max(fa + 1, int(kb.get("local_frame", frame_end)))
            if f_idx <= fb or idx_k == len(cam_kfs) - 2:
                seg_t = max(0.0, min(1.0, (f_idx - fa) / float(fb - fa)))
                mode_k = str(kb.get("interp", "ease_in_out"))
                if mode_k == "stepped":
                    a_k = 0.0 if f_idx < fb else 1.0
                elif mode_k == "overshoot":
                    a_k = _eval_easing(seg_t, "ease_out") + 0.12 * math.sin(seg_t * math.pi)
                else:
                    a_k = _eval_easing(seg_t, mode_k if mode_k != "bezier" else "ease_in_out")
                pa = Vector(tuple(float(x) for x in ka["position"]))
                pb = Vector(tuple(float(x) for x in kb["position"]))
                la = Vector(tuple(float(x) for x in ka["look_at"]))
                lb = Vector(tuple(float(x) for x in kb["look_at"]))
                f_a = float(ka.get("focal_length_mm") or base_lens)
                f_b = float(kb.get("focal_length_mm") or f_a)
                r_a = float(ka.get("roll_deg", base_roll))
                r_b = float(kb.get("roll_deg", r_a))
                d_a = float(ka.get("dof_fstop") or base_fstop)
                d_b = float(kb.get("dof_fstop") or d_a)
                return (
                    pa + (pb - pa) * a_k,
                    la + (lb - la) * a_k,
                    f_a + (f_b - f_a) * a_k,
                    r_a + (r_b - r_a) * a_k,
                    d_a + (d_b - d_a) * a_k,
                )
        kl = cam_kfs[-1]
        return (
            Vector(tuple(float(x) for x in kl["position"])),
            Vector(tuple(float(x) for x in kl["look_at"])),
            float(kl.get("focal_length_mm") or base_lens),
            float(kl.get("roll_deg", base_roll)),
            float(kl.get("dof_fstop") or base_fstop),
        )

    raw_cam_positions: List[Any] = []
    raw_cam_looks: List[Any] = []
    frame_lenses: List[float] = []
    frame_rolls: List[float] = []
    frame_fstops: List[float] = []
    frame_focus_dists: List[float] = []

    if solved_rig and len(solved_rig) >= frame_end:
        for idx_f in range(frame_end):
            row = solved_rig[idx_f]
            cp = Vector(tuple(float(x) for x in row["position"]))
            cl = Vector(tuple(float(x) for x in row["look_at"]))
            raw_cam_positions.append(cp)
            raw_cam_looks.append(cl)
            frame_lenses.append(float(row["focal_length_mm"]))
            frame_rolls.append(float(row["roll_deg"]))
            frame_fstops.append(float(row["dof_fstop"]))
            frame_focus_dists.append(float(row["focus_distance_m"]))
    else:
        dt_cam = 1.0 / float(max(12, fps))
        init_p, init_l, _, _, _ = _eval_cam_kframes(1)
        has_stepped = any(str(k.get("interp", "")) == "stepped" for k in cam_kfs)
        p_damper = SecondOrderDamper3D((init_p.x, init_p.y, init_p.z), 0.03 if has_stepped else 0.20)
        l_damper = SecondOrderDamper3D((init_l.x, init_l.y, init_l.z), 0.03 if has_stepped else 0.16)
        for f in range(1, frame_end + 1):
            cur_p, cur_l, cur_lens, cur_roll, cur_fstop = _eval_cam_kframes(f)
            dp = p_damper.step((cur_p.x, cur_p.y, cur_p.z), dt_cam)
            dl = l_damper.step((cur_l.x, cur_l.y, cur_l.z), dt_cam)
            cur_p = Vector(dp)
            cur_l = Vector(dl)
            if mtype == "shake":
                pos_n, (_, _, roll_n) = sample_handheld_noise((f - 1) * dt_cam, "combat_kinetic", 1.15, seed=9001)
                cur_p = cur_p + Vector(pos_n)
                cur_roll += roll_n
            elif sway_amt > 0.01:
                pos_n, (_, _, roll_n) = sample_handheld_noise(
                    (f - 1) * dt_cam, "steadicam", sway_amt / 0.22, seed=7919
                )
                cur_p = cur_p + Vector(pos_n)
                cur_roll += roll_n
            raw_cam_positions.append(cur_p)
            raw_cam_looks.append(cur_l)
            frame_lenses.append(cur_lens)
            frame_rolls.append(cur_roll)
            frame_fstops.append(cur_fstop)
            frame_focus_dists.append(max(0.4, float((cur_l - cur_p).length)))

    # P0 Combat Impact Camera Shake & P4 Whip-Pan Entry Transition!
    for shk in manifest.get("camera_shake") or []:
        sf = int(shk.get("local_frame", 1))
        sdur = max(2, int(shk.get("decay_frames", shk.get("duration", 8))))
        samp = float(shk.get("amplitude_m", shk.get("amp_m", 0.08)))
        sroll = float(shk.get("roll_deg", 1.8))
        for k_sh in range(sdur):
            idx_s = sf - 1 + k_sh
            if 0 <= idx_s < len(raw_cam_positions):
                dec = math.exp(-k_sh * 0.48)
                sgn = 1.0 if k_sh % 2 == 0 else -1.0
                raw_cam_positions[idx_s] = raw_cam_positions[idx_s] + Vector((samp * 0.65 * dec * sgn, 0.0, samp * dec * sgn))
                frame_rolls[idx_s] += sroll * dec * sgn

    if manifest.get("transition_in") == "whip_pan" and len(raw_cam_positions) >= 5:
        try:
            scene.render.use_motion_blur = True
            scene.render.motion_blur_shutter = 0.65
        except (AttributeError, RuntimeError, TypeError) as exc:
            record_engine_warning("executor", "WHIP_PAN_BLUR", "Could not enable whip_pan motion blur", exc)
        for idx_w in range(min(5, len(raw_cam_positions))):
            w_decay = ((5 - idx_w) / 5.0) ** 2
            raw_cam_positions[idx_w] = raw_cam_positions[idx_w] + Vector((0.88 * w_decay, 0.0, 0.0))
            raw_cam_looks[idx_w] = raw_cam_looks[idx_w] + Vector((0.65 * w_decay, 0.0, 0.0))
            frame_rolls[idx_w] += -5.5 * w_decay

    smooth_cam_positions = _smooth_occlusion_trajectory(solid_env_objs, raw_cam_positions, raw_cam_looks)

    for idx_f in range(frame_end):
        f = idx_f + 1
        cur_p = smooth_cam_positions[idx_f]
        cur_l = raw_cam_looks[idx_f]
        cur_lens = frame_lenses[idx_f]
        cur_roll = frame_rolls[idx_f]
        cur_fstop = frame_fstops[idx_f]
        cur_focus_d = frame_focus_dists[idx_f]

        cam_obj.location = cur_p
        vec = cur_l - cur_p
        track_quat = vec.to_track_quat("-Z", "Y")
        if abs(cur_roll) > 1e-3:
            from mathutils import Quaternion  # type: ignore[import-not-found]

            roll_quat = Quaternion(vec.normalized(), math.radians(cur_roll))
            track_quat = roll_quat @ track_quat
        cam_obj.rotation_euler = track_quat.to_euler()
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)

        cam_data.lens = max(10.0, cur_lens)
        cam_data.keyframe_insert(data_path="lens", frame=f)
        if cam_data.dof.use_dof:
            cam_data.dof.aperture_fstop = cur_fstop
            cam_data.dof.focus_distance = max(0.35, cur_focus_d)
            cam_data.dof.keyframe_insert(data_path="aperture_fstop", frame=f)
            cam_data.dof.keyframe_insert(data_path="focus_distance", frame=f)

    # 6. Upgrade Raytracing (Horizon GI + Volumetric Shadows) & Shader-Level AO Crevice Sculpting!
    if not is_npr_style:
        upgrade_scene_raytracing_and_ao_shaders(
            bpy,
            scene,
            render_mode=str(manifest.get("render_mode", "preview")),
            render_engine=str(manifest.get("render_engine", "eevee")),
        )
    elif style_profile == "anime_modern_cel" and outline_thickness_px > 0.0:
        # Attach Blender 5.3 Grease Pencil v3 LineArt for crisp inner+outer hand-inked anime lines!
        # Exclude VRM `Face` meshes with BlendShapes (their alpha eyelash/brow/mouth cards already carry
        # crisp 2K painted anime linework and would otherwise draw contour boxes around transparent quads).
        la_targets = [
            o
            for o in scene.objects
            if o.type == "MESH"
            and (
                o.get("anime_lineart_target")
                or o.get("semantic_role") in ("character_mesh", "equipped_prop")
            )
            and o.modifiers.get("NPR_SilhouetteOutline") is None
            and not ("face" in o.name.lower() and getattr(o.data, "shape_keys", None) is not None)
        ]
        if la_targets:
            attach_anime_lineart_rig(
                bpy,
                scene,
                target_objects=la_targets,
                cam_obj=cam_obj,
                ink_rgba=(0.05, 0.04, 0.08, 1.0),
                line_radius=max(0.0018, 0.0020 * outline_thickness_px),
                crease_deg=135.0,
            )

    # 6b. Execute VSDL v0.2 Dynamic World & 3D Diegetic Code VFX + 2D Cel VFX!
    execute_world_fx_events(
        bpy_mod=bpy,
        scene=scene,
        events=manifest.get("events", []),
        fps=fps,
        frame_end=frame_end,
        char_roots=char_roots,
        prop_roots=prop_roots,
        cam_obj=cam_obj,
        work_dir=blend_out.parent / "_wfx_cache",
        new_fcurve_fn=_new_fcurve,
        bind_action_fn=_bind_object_action,
    )
    execute_cel_vfx_events(
        bpy_mod=bpy,
        scene=scene,
        events=manifest.get("events", []),
        fps=fps,
        frame_end=frame_end,
        char_roots=char_roots,
        char_arms=char_arms,
        cam_obj=cam_obj,
        new_fcurve_fn=_new_fcurve,
        bind_action_fn=_bind_object_action,
    )

    # 7. Run SceneInspector (with Capsule Interpenetration QA + Stage Timing) & Save Editable `.blend`
    t_build_elapsed = round(time.monotonic() - t_stage_start, 4)
    mounted_pairs = [
        (str(c["instance_id"]), str(c["mounted_on"]))
        for c in manifest.get("characters", [])
        if c.get("mounted_on")
    ]
    stage_timings = {
        "scene_build_sec": round(max(0.0, t_build_elapsed - prop_bake_sec), 4),
        "prop_bake_sec": prop_bake_sec,
        "render_frames_sec": 0.0,
    }
    inspection = _inspect_scene(bpy, scene, shot_id, mounted_pairs=mounted_pairs, stage_timings_sec=stage_timings)
    inspection_out.parent.mkdir(parents=True, exist_ok=True)
    inspection_out.write_text(json.dumps(inspection, indent=2), encoding="utf-8")

    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out.resolve()))

    # 8. Render Resumable PNG Frame Sequence (`8-bit RGB + lossless compression=65` cuts disk ~45%!)
    frames_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 65

    render_frames = [max(1, min(frame_end, only_frame))] if only_frame is not None else list(range(1, frame_end + 1))
    frame_durations: List[float] = []
    resumed_count = 0
    for f in render_frames:
        frame_file = frames_dir / f"frame_{f:04d}.png"
        if only_frame is None and frame_file.is_file() and frame_file.stat().st_size > 256:
            resumed_count += 1
            print(f"PROGRESS: {f}/{frame_end} (resumed)", flush=True)
            continue
        t_f0 = time.monotonic()
        scene.frame_set(f)
        if fade_ranges:
            exp_val = base_exposure
            for fs, fe, target_exp in fade_ranges:
                if f >= fs:
                    ft = min(1.0, (f - fs) / float(max(1, fe - fs)))
                    exp_val = base_exposure + (target_exp - base_exposure) * ft
            try:
                scene.view_settings.exposure = exp_val
            except (AttributeError, RuntimeError, TypeError) as exc:
                record_engine_warning("executor", "FADE_EXPOSURE", "Could not update fade exposure", exc)
        scene.render.filepath = str(frame_file.resolve())
        bpy.ops.render.render(write_still=True)
        frame_durations.append(round(time.monotonic() - t_f0, 4))
        print(f"PROGRESS: {f}/{frame_end}", flush=True)

    inspection["stage_timings_sec"]["render_frames_sec"] = round(sum(frame_durations), 4)
    inspection_out.write_text(json.dumps(inspection, indent=2), encoding="utf-8")
    print(f"SHOT_COMPLETE: {shot_id}", flush=True)
    return frame_durations, resumed_count


def _serve_daemon_loop(port: int, auth_token: str) -> int:
    """Resident Blender 5.3 TCP Loopback JSON-RPC Worker (`127.0.0.1` only + secret token auth)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(8)
        while True:
            conn, _addr = srv.accept()
            with conn:
                buf = bytearray()
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if b"\n" in chunk:
                        break
                raw_line = buf.decode("utf-8", errors="replace").strip()
                if not raw_line:
                    continue
                try:
                    req = json.loads(raw_line)
                except Exception as exc:
                    conn.sendall((json.dumps({"status": "error", "error": f"bad_json: {exc}"}) + "\n").encode("utf-8"))
                    continue

                if req.get("auth_token") != auth_token:
                    conn.sendall((json.dumps({"status": "error", "error": "unauthorized"}) + "\n").encode("utf-8"))
                    continue

                cmd = req.get("cmd")
                if cmd == "ping":
                    conn.sendall((json.dumps({"status": "pong", "pid": os.getpid()}) + "\n").encode("utf-8"))
                elif cmd == "shutdown":
                    conn.sendall((json.dumps({"status": "shutting_down"}) + "\n").encode("utf-8"))
                    return 0
                elif cmd == "render_shot":
                    try:
                        ftimes, resumed_n = execute_shot_manifest(
                            manifest_path=Path(req["manifest_path"]),
                            project_root=Path(req["project_root"]),
                            blend_out=Path(req["blend_out"]),
                            frames_dir=Path(req["frames_dir"]),
                            inspection_out=Path(req["inspection_out"]),
                            only_frame=req.get("only_frame"),
                        )
                        conn.sendall(
                            (
                                json.dumps(
                                    {
                                        "status": "ok",
                                        "frame_durations": ftimes,
                                        "resumed_count": resumed_n,
                                    }
                                )
                                + "\n"
                            ).encode("utf-8")
                        )
                    except Exception as exc:
                        conn.sendall((json.dumps({"status": "error", "error": str(exc)}) + "\n").encode("utf-8"))
                else:
                    conn.sendall((json.dumps({"status": "error", "error": f"unknown_cmd: {cmd}"}) + "\n").encode("utf-8"))


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--daemon-port", type=int, default=None)
    parser.add_argument("--auth-token", type=str, default="")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--project-root", default="")
    parser.add_argument("--blend-out", default="")
    parser.add_argument("--frames-dir", default="")
    parser.add_argument("--inspection-out", default="")
    parser.add_argument("--only-frame", type=int, default=None)
    args = parser.parse_args(argv)

    if args.daemon_port is not None:
        return _serve_daemon_loop(int(args.daemon_port), str(args.auth_token))

    if not args.manifest or not args.project_root:
        raise ValueError("--manifest and --project-root are required unless --daemon-port is set")

    execute_shot_manifest(
        manifest_path=Path(args.manifest),
        project_root=Path(args.project_root),
        blend_out=Path(args.blend_out),
        frames_dir=Path(args.frames_dir),
        inspection_out=Path(args.inspection_out),
        only_frame=args.only_frame,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
