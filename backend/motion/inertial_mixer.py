"""Layer 5: Unified C2-Continuous Inertial Pose Mixer, Foot-IK Baker & Blink/Saccade Director.

Combines all 5 layers of Organic Motion v2 into ONE clean, conflict-free 24fps Blender Action:
1. Evaluates multi-clip action timelines (`actions[]`) with **C2 Minimum-Jerk Inertialization Blending**
   across clip boundaries (zero angular velocity snaps when transitioning `walk -> idle` or `aim -> shoot`!).
2. Integrates exact world-space **Two-Bone Foot IK & 3D Pelvis CoM Contrapposto** (`biped_ik_and_com.py`)
   both for stationary/combat/turn clips AND for walking/running locomotion!
3. Layers user/director explicit Pose K-Frames (`keyframes[]`) with smooth C2 bell/ramp envelopes
   (preserving intentional `stepped` Hit-Stop freezes during sword clashes!).
4. Runs **2nd-Order Spring-Damper Secondary Physics** (`spring_secondary.py`) on forearms, weapons,
   shields, head/neck, and mount tails!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from backend.motion.biped_ik_and_com import (
    apply_grounded_biped_ik,
    build_standing_and_lunge_foot_targets,
    min_jerk,
    solve_ik_locomotion_gait,
)
from backend.motion.joint_limits import apply_joint_limits

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
from backend.motion.organic_synthesizer import synthesize_organic_clip_curves
from backend.motion.spring_secondary import apply_character_secondary_springs
from backend.motion.stance_registry import resolve_clip_stance
from backend.motion.weapon_grip_ik import (
    apply_articulated_hand_finger_curl,
    apply_two_handed_weapon_grip_ik,
)
from backend.physics.affordance_db import resolve_character_tool_effort
from backend.rig_factory.rig_spec import DEFAULT_V2_RIG_SPEC

UPPER_MASK_BONES = {
    "torso", "neck", "head", "arm_l", "forearm_l", "arm_r", "forearm_r",
    "fingers_l", "thumb_l", "fingers_r", "thumb_r",
    "brow_l", "brow_outer_l", "brow_r", "brow_outer_r",
    "eyelid_upper_l", "eyelid_lower_l", "eyelid_upper_r", "eyelid_lower_r",
    "eye_l", "eye_r", "mouth", "ear_l", "ear_r", "cape_01", "cape_02", "cape_03",
}


def _rot_xyz_local(rx_deg: float, ry_deg: float, rz_deg: float, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Rotate local vector by Blender XYZ Euler `Rz(rz) @ Ry(ry) @ Rx(rx)`."""
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    x, y, z = v
    y1, z1 = y * cx - z * sx, y * sx + z * cx
    x2, z2 = x * cy + z1 * sy, -x * sy + z1 * cy
    x3, y3 = x2 * cz - y1 * sz, x2 * sz + y1 * cz
    return (x3, y3, z2)


def _eval_arm_fk(
    sh: Tuple[float, float, float],
    a0: float,
    a1: float,
    a2: float,
    f0: float,
    px: float,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute exact Blender-rest-matrix `(elbow, mid_forearm, hand)` world-torso positions."""
    u_loc = _rot_xyz_local(a0, a1, a2, (0.0, 5.5 * px, 0.0))
    u_w = (u_loc[0], u_loc[2], -u_loc[1])
    elbow = (sh[0] + u_w[0], sh[1] + u_w[1], sh[2] + u_w[2])

    f_child = _rot_xyz_local(f0, 0.0, 0.0, (0.0, 7.2 * px, 0.0))
    f_loc = _rot_xyz_local(a0, a1, a2, f_child)
    f_w = (f_loc[0], f_loc[2], -f_loc[1])
    hand = (elbow[0] + f_w[0], elbow[1] + f_w[1], elbow[2] + f_w[2])
    mid = ((elbow[0] + hand[0]) * 0.5, (elbow[1] + hand[1]) * 0.5, (elbow[2] + hand[2]) * 0.5)
    return elbow, mid, hand


def _arm_keepout_margin(pts: Tuple[Tuple[float, float, float], ...], px: float) -> float:
    """Return signed outside clearance (`< 0` means penetration inside expanded Torso or Head AABB)."""
    tk_x, tk_y, tk_z0, tk_z1 = DEFAULT_V2_RIG_SPEC.torso_keepout_px
    hk_x, hk_y, hk_z0, hk_z1 = DEFAULT_V2_RIG_SPEC.head_keepout_px
    tx, ty, tz0, tz1 = tk_x * px, tk_y * px, tk_z0 * px, tk_z1 * px
    hx, hy, hz0, hz1 = hk_x * px, hk_y * px, hk_z0 * px, hk_z1 * px
    worst = 1e9
    for pt in pts:
        # Torso signed distance (negative inside box)
        dx_t = abs(pt[0]) - tx
        dy_t = abs(pt[1]) - ty
        dz_t = max(tz0 - pt[2], pt[2] - tz1)
        sd_t = max(dx_t, dy_t, dz_t)
        # Head signed distance
        dx_h = abs(pt[0]) - hx
        dy_h = abs(pt[1]) - hy
        dz_h = max(hz0 - pt[2], pt[2] - hz1)
        sd_h = max(dx_h, dy_h, dz_h)
        worst = min(worst, sd_t, sd_h)
    return worst


def enforce_upper_limb_self_clearance(bone_rot: Dict[str, Dict[int, List[float]]], frame_end: int) -> None:
    """Analytically keep upper arms, forearms & fists outside expanded Torso/Head volumes via exact bone FK."""
    px = DEFAULT_V2_RIG_SPEC.px
    for _side_lbl, b_arm, b_fore, sgn in (("L", "arm_l", "forearm_l", -1.0), ("R", "arm_r", "forearm_r", 1.0)):
        arm_d = bone_rot.setdefault(b_arm, {})
        fore_d = bone_rot.setdefault(b_fore, {})
        ax0 = arm_d.setdefault(0, [0.0] * frame_end)
        ax1 = arm_d.setdefault(1, [0.0] * frame_end)
        ax2 = arm_d.setdefault(2, [0.0] * frame_end)
        fx0 = fore_d.setdefault(0, [0.0] * frame_end)
        sh = (DEFAULT_V2_RIG_SPEC.arm_x_px * sgn * px, 0.0, DEFAULT_V2_RIG_SPEC.shoulder_z_px * px)

        delta_a0 = [0.0] * frame_end
        delta_a2 = [0.0] * frame_end
        delta_fx = [0.0] * frame_end
        for i in range(frame_end):
            a0, a1, a2, f0 = ax0[i], ax1[i], ax2[i], fx0[i]
            da0, da2, df0 = 0.0, 0.0, 0.0
            for _it in range(12):
                cur_pts = _eval_arm_fk(sh, a0 + da0, a1, a2 + da2, f0 + df0, px)
                cur_m = _arm_keepout_margin(cur_pts, px)
                if cur_m >= 0.005:
                    break
                best_step = (0.0, 0.0, 0.0)
                best_m = cur_m
                for c_da0, c_da2, c_df0 in (
                    (0.0, -6.0, 0.0),
                    (0.0, +6.0, 0.0),
                    (0.0, -6.0, -5.0),
                    (0.0, +6.0, -5.0),
                    (-6.0, 0.0, 0.0),
                    (+6.0, 0.0, 0.0),
                    (0.0, 0.0, -6.0),
                ):
                    if (f0 + df0 + c_df0) < 0.0 and c_df0 < 0.0:
                        continue
                    pts_c = _eval_arm_fk(sh, a0 + da0 + c_da0, a1, a2 + da2 + c_da2, f0 + df0 + c_df0, px)
                    mc = _arm_keepout_margin(pts_c, px)
                    if mc > best_m + 1e-4:
                        best_m = mc
                        best_step = (c_da0, c_da2, c_df0)
                if best_step == (0.0, 0.0, 0.0):
                    break
                da0 += best_step[0]
                da2 += best_step[1]
                df0 += best_step[2]
            delta_a0[i] = da0
            delta_a2[i] = da2
            delta_fx[i] = df0

        # Smooth adjustment with 3-frame box filter so arms glide without snapping
        for i in range(frame_end):
            ax0[i] += sum(delta_a0[max(0, min(frame_end - 1, k))] for k in (i - 1, i, i + 1)) / 3.0
            ax2[i] += sum(delta_a2[max(0, min(frame_end - 1, k))] for k in (i - 1, i, i + 1)) / 3.0
            fx0[i] += sum(delta_fx[max(0, min(frame_end - 1, k))] for k in (i - 1, i, i + 1)) / 3.0


def _inertial_blend_series(
    base_arr: List[float],
    clip_arr: Sequence[float],
    start_idx: int,
    end_idx: int,
    blend_in_frames: int,
    blend_out_frames: int,
    weight: float = 1.0,
) -> None:
    """Blend `clip_arr` onto `base_arr[start_idx..end_idx]` using C2 Minimum-Jerk crossfade envelopes."""
    n = len(base_arr)
    span = end_idx - start_idx + 1
    if span <= 0:
        return
    bi = max(1, min(span // 2, int(blend_in_frames)))
    bo = max(1, min(span // 2, int(blend_out_frames)))
    for k in range(span):
        idx = start_idx + k
        if idx < 0 or idx >= n:
            continue
        k_clamped = min(len(clip_arr) - 1, k)
        w = float(weight)
        if k < bi and start_idx > 0:
            w *= min_jerk((k + 1) / float(bi + 1))
        if (span - 1 - k) < bo and end_idx < n - 1:
            w *= min_jerk((span - k) / float(bo + 1))
        base_arr[idx] = base_arr[idx] * (1.0 - w) + float(clip_arr[k_clamped]) * w


def _build_explicit_kframe_additive(
    kframes: Sequence[Dict[str, Any]],
    frame_end: int,
    overlap_base: int = 2,
    overshoot_fac: float = 0.14,
) -> Tuple[Dict[str, Dict[int, List[float]]], Dict[str, Dict[int, List[float]]], Dict[str, Dict[int, List[float]]]]:
    """Evaluate VSDL `character.keyframes[]` into smooth C2 curves while honoring `stepped` Hit-Stops."""
    rot_add: Dict[str, Dict[int, List[float]]] = {}
    loc_add: Dict[str, Dict[int, List[float]]] = {}
    scl_mul: Dict[str, Dict[int, List[float]]] = {}
    if not kframes:
        return rot_add, loc_add, scl_mul

    chain_lag = {
        "pelvis": 0,
        "torso": overlap_base,
        "neck": int(round(overlap_base * 1.5)),
        "head": overlap_base * 2,
        "arm_l": max(0, overlap_base // 2),
        "arm_r": max(0, overlap_base // 2),
        "forearm_l": int(round(overlap_base * 1.5)),
        "forearm_r": int(round(overlap_base * 1.5)),
    }

    channels: Dict[Tuple[str, str, int], List[Tuple[int, float, str]]] = {}
    for kf in kframes:
        bname = str(kf["bone"])
        interp = str(kf.get("interp", "bezier"))
        # Do NOT lag `stepped` Hit-Stop frames so paired clash freeze locks simultaneously at impact!
        lag = 0 if interp == "stepped" else chain_lag.get(bname, 0)
        f_loc = max(1, min(frame_end, int(kf["local_frame"]) + lag))
        if kf.get("rot_deg") is not None:
            for ax in range(3):
                channels.setdefault((bname, "rot", ax), []).append((f_loc, float(kf["rot_deg"][ax]), interp))
        if kf.get("loc") is not None:
            for ax in range(3):
                channels.setdefault((bname, "loc", ax), []).append((f_loc, float(kf["loc"][ax]), interp))
        if kf.get("scale") is not None:
            for ax in range(3):
                channels.setdefault((bname, "scl", ax), []).append((f_loc, float(kf["scale"][ax]), interp))

    for (bname, kind, ax), raw_pts in channels.items():
        default_v = 1.0 if kind == "scl" else 0.0
        pts = sorted(raw_pts, key=lambda x: x[0])
        expanded: List[Tuple[int, float, str]] = []
        if pts[0][0] > 1:
            expanded.append((1, default_v, "bezier"))
        for i_p, (fr, val, mode) in enumerate(pts):
            prev_v = expanded[-1][1] if expanded else default_v
            delta = val - prev_v
            if mode == "anticipation" and fr > 6 and abs(delta) > 1e-4:
                expanded.append((max(1, fr - 5), prev_v - delta * 0.20, "bezier"))
            expanded.append((fr, val, mode))
            if mode == "overshoot" and overshoot_fac > 0.0 and fr + 8 <= frame_end and abs(delta) > 1e-4:
                expanded.append((fr + 4, val + delta * overshoot_fac, "bezier"))
                expanded.append((fr + 9, val, "bezier"))
        if expanded[-1][0] < frame_end:
            expanded.append((frame_end, expanded[-1][1], "bezier"))

        # Deduplicate monotonic frames keeping latest
        dedup: List[Tuple[int, float, str]] = []
        for item in expanded:
            if dedup and item[0] <= dedup[-1][0]:
                dedup[-1] = item
            else:
                dedup.append(item)

        arr = [default_v] * frame_end
        for seg_i in range(len(dedup) - 1):
            fa, va, ma = dedup[seg_i]
            fb, vb, mb = dedup[seg_i + 1]
            span = max(1, fb - fa)
            for f in range(fa, fb + 1):
                if ma == "stepped":
                    arr[f - 1] = va if f < fb else vb
                else:
                    u = min_jerk((f - fa) / float(span))
                    arr[f - 1] = va + (vb - va) * u

        target_map = rot_add if kind == "rot" else (loc_add if kind == "loc" else scl_mul)
        target_map.setdefault(bname, {})[ax] = arr

    return rot_add, loc_add, scl_mul


def _build_absolute_kframe_overrides(
    kframes: Sequence[Dict[str, Any]],
    frame_end: int,
    ramp_frames: int = 6,
) -> Dict[str, Dict[int, Tuple[List[float], List[float]]]]:
    """Evaluate `blend: "absolute"` rotation K-frames into `(target_deg[], weight[])` per bone axis.

    Inside the keyed span the pose is REPLACED by the target (weight 1.0); it eases in/out of the
    underlying clip over `ramp_frames` with a C2 minimum-jerk envelope. `stepped` keys hold their value
    until the next key (hit-stop freezes stay frozen).
    """
    channels: Dict[Tuple[str, int], List[Tuple[int, float, str]]] = {}
    for kf in kframes:
        if kf.get("rot_deg") is None:
            continue
        bname = str(kf["bone"])
        f_loc = max(1, min(frame_end, int(kf["local_frame"])))
        interp = str(kf.get("interp", "bezier"))
        for ax in range(3):
            channels.setdefault((bname, ax), []).append((f_loc, float(kf["rot_deg"][ax]), interp))

    out: Dict[str, Dict[int, Tuple[List[float], List[float]]]] = {}
    for (bname, ax), raw_pts in channels.items():
        pts_sorted = sorted(raw_pts, key=lambda x: x[0])
        pts: List[Tuple[int, float, str]] = []
        for item in pts_sorted:
            if pts and item[0] == pts[-1][0]:
                pts[-1] = item
            else:
                pts.append(item)
        f_first, f_last = pts[0][0], pts[-1][0]
        target = [0.0] * frame_end
        weight = [0.0] * frame_end
        seg = 0
        for f in range(1, frame_end + 1):
            if f <= f_first:
                tv = pts[0][1]
            elif f >= f_last:
                tv = pts[-1][1]
            else:
                while seg < len(pts) - 2 and f > pts[seg + 1][0]:
                    seg += 1
                fa, va, ma = pts[seg]
                fb, vb, _mb = pts[seg + 1]
                if ma == "stepped":
                    tv = va if f < fb else vb
                else:
                    tv = va + (vb - va) * min_jerk((f - fa) / float(max(1, fb - fa)))
            if f_first <= f <= f_last:
                w = 1.0
            elif f < f_first:
                d = f_first - f
                w = min_jerk(1.0 - d / float(ramp_frames + 1)) if d <= ramp_frames else 0.0
            else:
                d = f - f_last
                w = min_jerk(1.0 - d / float(ramp_frames + 1)) if d <= ramp_frames else 0.0
            target[f - 1] = tv
            weight[f - 1] = w
        out.setdefault(bname, {})[ax] = (target, weight)
    return out


def layer_explicit_kframes(
    bone_rot: Dict[str, Dict[int, List[float]]],
    bone_loc: Dict[str, Dict[int, List[float]]],
    bone_scl: Dict[str, Dict[int, List[float]]],
    kframes: Sequence[Dict[str, Any]],
    frame_end: int,
    polish: Optional[Dict[str, Any]] = None,
) -> None:
    """Layer explicit K-frames in-place: classic additive offsets PLUS absolute pose overrides.

    - Default (`blend` absent / `"additive"`): rotation, location & scale offsets are SUMMED onto the
      clip curves (unchanged legacy behaviour, so existing shot hashes & renders are preserved).
    - `blend: "absolute"`: rotations REPLACE the underlying clip pose inside the keyed span. Location
      and scale components of such keys stay additive (they encode offsets like a knee-sink, and
      replacing pelvis location would erase the grounded CoM/foot-IK curves).
    """
    pol = polish or {}
    add_kfs: List[Dict[str, Any]] = []
    abs_kfs: List[Dict[str, Any]] = []
    for kf in kframes or ():
        if kf.get("blend") == "absolute":
            abs_kfs.append(kf)
            if kf.get("loc") is not None or kf.get("scale") is not None:
                add_kfs.append({**kf, "rot_deg": None})
        else:
            add_kfs.append(kf)

    kf_rot, kf_loc, kf_scl = _build_explicit_kframe_additive(
        add_kfs,
        frame_end=frame_end,
        overlap_base=int(pol.get("overlap_frames", 2)),
        overshoot_fac=float(pol.get("overshoot_factor", 0.14)),
    )
    for bname, axes in kf_rot.items():
        dst_b = bone_rot.setdefault(bname, {})
        for ax, vals in axes.items():
            cur = dst_b.setdefault(ax, [0.0] * frame_end)
            dst_b[ax] = [cur[i] + vals[i] for i in range(frame_end)]
    for bname, axes in kf_loc.items():
        dst_l = bone_loc.setdefault(bname, {})
        for ax, vals in axes.items():
            cur = dst_l.setdefault(ax, [0.0] * frame_end)
            dst_l[ax] = [cur[i] + vals[i] for i in range(frame_end)]
    for bname, axes in kf_scl.items():
        dst_s = bone_scl.setdefault(bname, {})
        for ax, vals in axes.items():
            cur = dst_s.setdefault(ax, [1.0] * frame_end)
            dst_s[ax] = [cur[i] * vals[i] for i in range(frame_end)]

    for bname, axes in _build_absolute_kframe_overrides(abs_kfs, frame_end).items():
        dst_b = bone_rot.setdefault(bname, {})
        for ax, (tgt, wgt) in axes.items():
            cur = dst_b.setdefault(ax, [0.0] * frame_end)
            dst_b[ax] = [cur[i] * (1.0 - wgt[i]) + tgt[i] * wgt[i] for i in range(frame_end)]


def _bake_25d_puppet_action(
    bpy_mod: Any,
    arm_obj: Any,
    ch_manifest: Dict[str, Any],
    root_positions: Sequence[Tuple[float, float, float]],
    fps: int,
    frame_end: int,
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_object_action_fn: Callable[[Any, Any], None],
) -> None:
    """In-plane XZ deformable 2.5D puppet synthesizer (`rig_25d_deform_v1`) with curved limbs,
    S-wave 3-bone tail, emotion ears, squash-and-stretch, and 2nd-order spring bounce."""
    from backend.motion.spring_secondary import SPRING_PROFILES, simulate_spring_overlay_1d

    inst_id = str(ch_manifest["instance_id"])
    ordered_actions = sorted(
        ch_manifest.get("actions") or [],
        key=lambda a: (int(a.get("layer", 0)), int(a["local_range"][0])),
    )
    bone_rot_z: Dict[str, List[float]] = {b: [0.0] * frame_end for b in arm_obj.pose.bones.keys()}
    bone_loc_z: Dict[str, List[float]] = {"pelvis": [0.0] * frame_end}
    bone_scl: Dict[str, Dict[int, List[float]]] = {
        "torso": {0: [1.0] * frame_end, 1: [1.0] * frame_end},
        "head": {0: [1.0] * frame_end, 1: [1.0] * frame_end},
    }

    # Base idle breathing + lazy S-wave tail
    for i in range(frame_end):
        t_s = i / float(max(12, fps))
        breath = math.sin(t_s * 2.4)
        bone_scl["torso"][1][i] = 1.0 + 0.022 * breath
        bone_scl["torso"][0][i] = 1.0 - 0.014 * breath
        bone_rot_z["torso"][i] = 1.6 * math.sin(t_s * 1.3)
        bone_rot_z["head"][i] = -2.0 * math.sin(t_s * 1.3 - 0.4)
        bone_rot_z["arm_r"][i] = 3.0 * math.sin(t_s * 1.8)
        bone_rot_z["forearm_r"][i] = 6.0 + 4.0 * math.sin(t_s * 1.8 - 0.5)
        bone_rot_z["arm_l"][i] = -3.0 * math.sin(t_s * 1.8)
        bone_rot_z["forearm_l"][i] = -6.0 - 4.0 * math.sin(t_s * 1.8 - 0.5)
        for t_idx, tb in enumerate(("tail_1", "tail_2", "tail_3")):
            if tb in bone_rot_z:
                bone_rot_z[tb][i] = (14.0, 12.0, 10.0)[t_idx] + (5.5 + 2.5 * t_idx) * math.sin(t_s * 2.6 - t_idx * 0.75)

    # Blend VSDL action clips in-plane with C2 inertial crossfades
    for act_cfg in ordered_actions:
        clip = str(act_cfg["clip"])
        loc_s = max(1, int(act_cfg["local_range"][0]))
        loc_e = min(frame_end, int(act_cfg["local_range"][1]))
        span = max(2, loc_e - loc_s + 1)
        b_in = max(3, int(act_cfg.get("blend_in", 5)))
        b_out = max(3, int(act_cfg.get("blend_out", 5)))
        w_act = float(act_cfg.get("weight", 1.0))

        clip_z: Dict[str, List[float]] = {}
        clip_pz = [0.0] * span
        for k in range(span):
            t = k / float(max(12, fps))
            u = k / float(max(1, span - 1))
            if clip == "talk_gesture":
                sway = math.sin(t * 4.2)
                clip_z.setdefault("torso", []).append(3.2 * sway)
                clip_z.setdefault("head", []).append(-4.5 * sway)
                # Expressive curved right-paw bragging gesture (`-32..-55 deg` out, `+28 deg` forearm bend)
                clip_z.setdefault("arm_r", []).append(-28.0 - 16.0 * math.sin(t * 5.2))
                clip_z.setdefault("forearm_r", []).append(26.0 + 18.0 * math.sin(t * 5.2 - 0.7))
                clip_z.setdefault("arm_l", []).append(-6.0 + 4.0 * sway)
                clip_z.setdefault("forearm_l", []).append(-10.0 - 5.0 * sway)
                clip_pz[k] = 0.012 * abs(math.sin(t * 4.2))
            elif clip in ("sword_slash_combo", "heavy_overhead_strike"):
                # Aggressive 2-beat curved boss claw swipes (`arm_r` + `forearm_r` arc!)
                cycle = (t * 1.45) % 1.0
                if cycle < 0.28:
                    # Wind-up back
                    p = min_jerk(cycle / 0.28)
                    ar = 12.0 * p
                    fr = 28.0 * p
                    tor = -6.0 * p
                elif cycle < 0.56:
                    # Explosive slash out & across
                    p = min_jerk((cycle - 0.28) / 0.28)
                    ar = 12.0 - 102.0 * p
                    fr = 28.0 + 14.0 * p
                    tor = -6.0 + 16.0 * p
                else:
                    # Recoil & guard hold
                    p = min_jerk((cycle - 0.56) / 0.44)
                    ar = -90.0 + 52.0 * p
                    fr = 42.0 - 18.0 * p
                    tor = 10.0 - 10.0 * p
                clip_z.setdefault("arm_r", []).append(ar)
                clip_z.setdefault("forearm_r", []).append(fr)
                clip_z.setdefault("arm_l", []).append(18.0 + 8.0 * math.sin(t * 8.0))
                clip_z.setdefault("forearm_l", []).append(-24.0)
                clip_z.setdefault("torso", []).append(tor)
                clip_z.setdefault("head", []).append(-tor * 0.45)
                clip_pz[k] = 0.025 * math.sin(cycle * math.pi)
            elif clip == "startle":
                hop = math.sin(min(1.0, u * 1.4) * math.pi)
                clip_z.setdefault("torso", []).append(4.0 * math.sin(u * math.pi * 2.0))
                clip_z.setdefault("head", []).append(-6.0 * hop)
                clip_z.setdefault("arm_r", []).append(-34.0 * hop)
                clip_z.setdefault("forearm_r", []).append(32.0 * hop)
                clip_z.setdefault("arm_l", []).append(34.0 * hop)
                clip_z.setdefault("forearm_l", []).append(-32.0 * hop)
                clip_pz[k] = 0.065 * hop
            elif clip == "cheer":
                # Adorable belly-tucked happy food-compromise wiggle (never blocks face!)
                wag = math.sin(t * 6.5)
                clip_z.setdefault("torso", []).append(4.5 * wag)
                clip_z.setdefault("head", []).append(6.5 * math.sin(t * 6.5 - 0.4))
                clip_z.setdefault("arm_r", []).append(22.0 + 6.0 * wag)
                clip_z.setdefault("forearm_r", []).append(34.0 + 8.0 * math.sin(t * 6.5 - 0.5))
                clip_z.setdefault("arm_l", []).append(-22.0 + 6.0 * wag)
                clip_z.setdefault("forearm_l", []).append(-34.0 + 8.0 * math.sin(t * 6.5 - 0.5))
                clip_pz[k] = 0.028 * abs(wag)
            elif clip in ("walk", "walk_slow", "run"):
                spd = 7.2 if clip == "walk" else (11.0 if clip == "run" else 4.8)
                st = math.sin(t * spd)
                ct = math.cos(t * spd)
                clip_z.setdefault("leg_r", []).append(16.0 * st)
                clip_z.setdefault("shin_r", []).append(-14.0 * max(0.0, ct))
                clip_z.setdefault("leg_l", []).append(-16.0 * st)
                clip_z.setdefault("shin_l", []).append(14.0 * max(0.0, -ct))
                clip_z.setdefault("torso", []).append(3.5 * ct)
                clip_z.setdefault("head", []).append(-2.5 * ct)
                clip_z.setdefault("arm_r", []).append(-12.0 * st - 6.0)
                clip_z.setdefault("forearm_r", []).append(16.0 + 8.0 * ct)
                clip_z.setdefault("arm_l", []).append(-12.0 * st + 6.0)
                clip_z.setdefault("forearm_l", []).append(-16.0 + 8.0 * ct)
                clip_pz[k] = 0.032 * abs(st)

        for bname, arr in clip_z.items():
            if bname in bone_rot_z:
                _inertial_blend_series(bone_rot_z[bname], arr, loc_s - 1, loc_e - 1, b_in, b_out, w_act)
        _inertial_blend_series(bone_loc_z["pelvis"], clip_pz, loc_s - 1, loc_e - 1, b_in, b_out, w_act)

    # Lip-sync micro head bounce when speaking
    amps = ch_manifest.get("lip_sync_frames") or []
    for i in range(frame_end):
        a_idx = i - 6
        if 0 <= a_idx < len(amps):
            amp = max(0.0, min(1.0, float(amps[a_idx])))
            bone_scl["head"][1][i] += 0.035 * amp
            bone_scl["head"][0][i] -= 0.018 * amp

    # Emotion-matched ears & dynamic 3-bone S-wave tail
    expr_kfs = sorted(
        [(max(1, int(item[0])), str(item[1]).strip().lower()) for item in (ch_manifest.get("expression_keyframes") or []) if len(item) >= 2],
        key=lambda kv: kv[0],
    )
    for i in range(frame_end):
        t_s = i / float(max(12, fps))
        f_cur = i + 1
        expr_now = "glare"
        for kf_f, kf_e in expr_kfs:
            if f_cur >= kf_f:
                expr_now = kf_e
        if expr_now in ("roar", "roar_fangs", "angry", "furious"):
            ear_delta, tail_amp, tail_spd = 36.0, 22.0, 9.5
        elif expr_now in ("food_love", "happy", "joy", "love"):
            ear_delta, tail_amp, tail_spd = -14.0, 16.0, 6.2
        elif expr_now in ("shock", "surprised", "startle"):
            ear_delta, tail_amp, tail_spd = -20.0, 6.0, 14.0
        else:
            ear_delta, tail_amp, tail_spd = 4.0, 7.0, 2.8
        if "ear_r" in bone_rot_z:
            bone_rot_z["ear_r"][i] += ear_delta
        if "ear_l" in bone_rot_z:
            bone_rot_z["ear_l"][i] -= ear_delta
        for t_idx, tb in enumerate(("tail_1", "tail_2", "tail_3")):
            if tb in bone_rot_z:
                bone_rot_z[tb][i] += tail_amp * (0.55, 0.9, 1.2)[t_idx] * math.sin(t_s * tail_spd - t_idx * 0.72)

    # Layer explicit K-frames (`keyframes[]`) if supplied
    for kf in ch_manifest.get("keyframes") or []:
        bname = str(kf["bone"])
        f_k = max(1, min(frame_end, int(kf["local_frame"]))) - 1
        if kf.get("rot_deg") is not None and bname in bone_rot_z:
            bone_rot_z[bname][f_k] += float(kf["rot_deg"][2])

    # 2nd-Order spring follow-through on forearms, ears & curved tail
    for b_dst, b_drv, prof_name, sc in (
        ("forearm_r", "arm_r", "light_limb", 0.55),
        ("forearm_l", "arm_l", "light_limb", 0.55),
        ("ear_r", "head", "cat_ear", 0.45),
        ("ear_l", "head", "cat_ear", 0.45),
        ("tail_2", "tail_1", "cat_tail", 0.55),
        ("tail_3", "tail_2", "cat_tail", 0.70),
    ):
        if b_dst in bone_rot_z and b_drv in bone_rot_z:
            ov = simulate_spring_overlay_1d(bone_rot_z[b_drv], fps=fps, profile=SPRING_PROFILES[prof_name])
            bone_rot_z[b_dst] = [round(bone_rot_z[b_dst][k] + ov[k] * sc, 4) for k in range(frame_end)]

    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    act = bpy_mod.data.actions.new(name=f"VAS_25DPuppet_{inst_id}")
    for bname, vals in bone_rot_z.items():
        if bname not in arm_obj.pose.bones or not any(abs(v) > 1e-4 for v in vals):
            continue
        fc = new_fcurve_fn(act, f'pose.bones["{bname}"].rotation_euler', 2)
        for f_i, deg in enumerate(vals):
            fc.keyframe_points.insert(float(f_i + 1), math.radians(deg)).interpolation = "LINEAR"

    if any(abs(v) > 1e-5 for v in bone_loc_z["pelvis"]):
        fc_pz = new_fcurve_fn(act, 'pose.bones["pelvis"].location', 1)
        for f_i, mv in enumerate(bone_loc_z["pelvis"]):
            fc_pz.keyframe_points.insert(float(f_i + 1), mv).interpolation = "LINEAR"

    for bname, axes in bone_scl.items():
        if bname not in arm_obj.pose.bones:
            continue
        for ax, vals in axes.items():
            if not any(abs(v - 1.0) > 1e-4 for v in vals):
                continue
            fc_s = new_fcurve_fn(act, f'pose.bones["{bname}"].scale', ax)
            for f_i, sv in enumerate(vals):
                fc_s.keyframe_points.insert(float(f_i + 1), sv).interpolation = "LINEAR"

    bind_object_action_fn(arm_obj, act)


def bake_unified_organic_character_action(
    bpy_mod: Any,
    root_obj: Any,
    arm_obj: Any,
    ch_manifest: Dict[str, Any],
    fps: int,
    frame_end: int,
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_object_action_fn: Callable[[Any, Any], None],
    project_root: Path = PROJECT_ROOT,
    anime_step_mode: str = "smooth_24",
) -> None:
    """Bake 5-Layer Organic Motion (`Mocap/Synth + Foot IK/CoM + Whip Cascade + Spring + Inertial Blend`)."""
    inst_id = str(ch_manifest["instance_id"])
    is_quadruped = "leg_fl" in arm_obj.pose.bones
    is_mounted = bool(ch_manifest.get("mounted_on"))
    loco = ch_manifest.get("locomotion_physics")
    recoil_pts = ch_manifest.get("combat_recoil_root")

    # 1. Build continuous per-frame Root World Trajectory `(x, y, z)` & `yaw_deg`
    cont_slice = ch_manifest.get("continuous_pose_slice")
    base_pos = tuple(float(x) for x in ch_manifest["position"])
    base_yaw = float(ch_manifest.get("yaw_deg", 0.0))
    root_positions: List[Tuple[float, float, float]] = [base_pos] * frame_end
    root_yaws: List[float] = [base_yaw] * frame_end

    if cont_slice and cont_slice.get("root_positions"):
        for idx, rp in enumerate(cont_slice["root_positions"][:frame_end]):
            root_positions[idx] = (float(rp[0]), float(rp[1]), float(rp[2]))
        for idx, ry in enumerate(cont_slice.get("root_yaws", [])[:frame_end]):
            root_yaws[idx] = float(ry)
    elif loco and loco.get("root_positions"):
        for row in loco["root_positions"]:
            idx = max(0, min(frame_end - 1, int(row[0]) - 1))
            root_positions[idx] = (float(row[1]), float(row[2]), float(row[3]))
        if loco.get("yaw_curve"):
            for fy, ydeg in loco["yaw_curve"]:
                idx = max(0, min(frame_end - 1, int(fy) - 1))
                root_yaws[idx] = float(ydeg)
    elif recoil_pts:
        for row in recoil_pts:
            idx = max(0, min(frame_end - 1, int(row[0]) - 1))
            root_positions[idx] = (float(row[1]), float(row[2]), float(row[3]))
    elif ch_manifest.get("move_to") is not None and not is_mounted:
        end_p = tuple(float(x) for x in ch_manifest["move_to"])
        move_end = frame_end
        for act in ch_manifest.get("actions") or []:
            if act["clip"] in ("walk", "walk_slow", "run", "crouch_walk", "step_back"):
                move_end = max(2, int(act["local_range"][1]))
                break
        for f_i in range(frame_end):
            u = min_jerk(min(1.0, f_i / float(max(1, move_end - 1))))
            root_positions[f_i] = (
                base_pos[0] + (end_p[0] - base_pos[0]) * u,
                base_pos[1] + (end_p[1] - base_pos[1]) * u,
                base_pos[2] + (end_p[2] - base_pos[2]) * u,
            )

    if not is_mounted:
        r_act = bpy_mod.data.actions.new(name=f"VAS_OrganicRoot_{inst_id}")
        for ax in range(3):
            fc = new_fcurve_fn(r_act, "location", ax)
            for f_i in range(frame_end):
                kp = fc.keyframe_points.insert(float(f_i + 1), root_positions[f_i][ax])
                kp.interpolation = "LINEAR"
        fc_yaw = new_fcurve_fn(r_act, "rotation_euler", 2)
        for f_i in range(frame_end):
            kp_y = fc_yaw.keyframe_points.insert(float(f_i + 1), math.radians(root_yaws[f_i]))
            kp_y.interpolation = "LINEAR"
        bind_object_action_fn(root_obj, r_act)

    # 1b. Dedicated 2.5D Deformable Hand-Drawn Puppet Path (`rig_25d_deform_v1`)
    if arm_obj.get("rig_profile") == "rig_25d_deform_v1" or ch_manifest.get("rig_profile") == "rig_25d_deform_v1":
        _bake_25d_puppet_action(
            bpy_mod=bpy_mod,
            arm_obj=arm_obj,
            ch_manifest=ch_manifest,
            root_positions=root_positions,
            fps=fps,
            frame_end=frame_end,
            new_fcurve_fn=new_fcurve_fn,
            bind_object_action_fn=bind_object_action_fn,
        )
        return

    # 2. Quadruped Mount Path (`warhorse_mount_001`): smooth 4-leg gallop + spine/head/tail spring!
    if is_quadruped:
        q_rot: Dict[str, Dict[int, List[float]]] = {}
        q_loc: Dict[str, Dict[int, List[float]]] = {"pelvis": {2: [0.0] * frame_end}}
        primary_c = (ch_manifest.get("actions") or [{"clip": "idle"}])[0]["clip"]
        for i in range(frame_end):
            t_s = i / float(max(12, fps))
            if loco and loco.get("bone_rot_curves"):
                # Phase-shifted 4-beat canter/gallop (`FL`, `BR` lead by 3 frames from each other -> genuine horse gait!)
                l_src = loco["bone_rot_curves"].get("leg_l", {}).get("0", [])
                s_src = loco["bone_rot_curves"].get("shin_l", {}).get("0", [])
                r_src = loco["bone_rot_curves"].get("leg_r", {}).get("0", [])
                sr_src = loco["bone_rot_curves"].get("shin_r", {}).get("0", [])

                def _at(arr: List[List[float]], idx_q: int) -> float:
                    if not arr:
                        return 0.0
                    c_i = max(0, min(len(arr) - 1, idx_q))
                    return float(arr[c_i][1])

                q_rot.setdefault("leg_fl", {0: [0.0] * frame_end})[0][i] = _at(l_src, i) * 0.92
                q_rot.setdefault("shin_fl", {0: [0.0] * frame_end})[0][i] = _at(s_src, i) * 0.72
                q_rot.setdefault("leg_br", {0: [0.0] * frame_end})[0][i] = _at(l_src, max(0, i - 2)) * 0.88
                q_rot.setdefault("shin_br", {0: [0.0] * frame_end})[0][i] = _at(s_src, max(0, i - 2)) * 0.68
                q_rot.setdefault("leg_fr", {0: [0.0] * frame_end})[0][i] = _at(r_src, max(0, i - 1)) * 0.92
                q_rot.setdefault("shin_fr", {0: [0.0] * frame_end})[0][i] = _at(sr_src, max(0, i - 1)) * 0.72
                q_rot.setdefault("leg_bl", {0: [0.0] * frame_end})[0][i] = _at(r_src, max(0, i - 3)) * 0.88
                q_rot.setdefault("shin_bl", {0: [0.0] * frame_end})[0][i] = _at(sr_src, max(0, i - 3)) * 0.68
                # Natural equine bascule (neck rocks rhythmically once per gallop stride!)
                q_rot.setdefault("pelvis", {0: [0.0] * frame_end})[0][i] = 4.2 * math.sin(t_s * 9.2)
                q_rot.setdefault("neck", {0: [0.0] * frame_end})[0][i] = -6.0 + 8.5 * math.sin(t_s * 9.2 - 0.65)
                q_rot.setdefault("head", {0: [0.0] * frame_end})[0][i] = 4.0 + 5.5 * math.sin(t_s * 9.2 - 1.1)
                q_rot.setdefault("tail", {0: [0.0] * frame_end, 2: [0.0] * frame_end})[0][i] = 22.0 + 12.0 * math.sin(t_s * 9.2 - 1.4)
                q_rot["tail"][2][i] = 6.0 * math.sin(t_s * 4.6)
                p_z_src = loco.get("bone_loc_curves", {}).get("pelvis", {}).get("2", [])
                q_loc["pelvis"][2][i] = _at(p_z_src, i)
            else:
                amp = 36.0 if primary_c == "run" else 0.0
                ph = t_s * 9.0
                q_rot.setdefault("neck", {0: [0.0] * frame_end})[0][i] = -3.0 + 5.0 * math.sin(t_s * 2.2)
                q_rot.setdefault("head", {0: [0.0] * frame_end})[0][i] = 2.0 - 4.0 * math.sin(t_s * 2.2 - 0.5)
                q_rot.setdefault("tail", {0: [0.0] * frame_end, 2: [0.0] * frame_end})[0][i] = 14.0 + (10.0 * math.sin(ph) if amp > 0 else 0.0)
                q_rot["tail"][2][i] = 7.5 * math.sin(t_s * 2.1)

        apply_character_secondary_springs(q_rot, root_positions, fps=fps)
        q_act = bpy_mod.data.actions.new(name=f"VAS_QuadOrganic_{inst_id}")
        for bname, axes in q_rot.items():
            if bname not in arm_obj.pose.bones:
                continue
            for ax, vals in axes.items():
                fc = new_fcurve_fn(q_act, f'pose.bones["{bname}"].rotation_euler', ax)
                for f_i, deg in enumerate(vals):
                    fc.keyframe_points.insert(float(f_i + 1), math.radians(deg)).interpolation = "BEZIER"
        for bname, axes in q_loc.items():
            if bname not in arm_obj.pose.bones:
                continue
            for ax, vals in axes.items():
                fc = new_fcurve_fn(q_act, f'pose.bones["{bname}"].location', ax)
                for f_i, m_v in enumerate(vals):
                    fc.keyframe_points.insert(float(f_i + 1), m_v).interpolation = "BEZIER"
        bind_object_action_fn(arm_obj, q_act)
        return

    # 3. Humanoid / Boss 5-Layer Unified Synthesis (or Continuous `Match-on-Action` Bout Slice!)
    seed_off = (sum(ord(c) for c in inst_id) % 17) * 0.37  # Desynchronize multiple actors so crowds never move in unison!
    bone_loc: Dict[str, Dict[int, List[float]]] = {
        "pelvis": {0: [0.0] * frame_end, 1: [0.0] * frame_end, 2: [0.0] * frame_end},
        "eye_l": {0: [0.0] * frame_end},
        "eye_r": {0: [0.0] * frame_end},
        "brow_l": {2: [0.0] * frame_end},
        "brow_r": {2: [0.0] * frame_end},
        "eyelid_upper_l": {2: [0.0] * frame_end},
        "eyelid_upper_r": {2: [0.0] * frame_end},
        "eyelid_lower_l": {2: [0.0] * frame_end},
        "eyelid_lower_r": {2: [0.0] * frame_end},
    }
    bone_scl: Dict[str, Dict[int, List[float]]] = {
        "eye_l": {2: [1.0] * frame_end},
        "eye_r": {2: [1.0] * frame_end},
        "mouth": {0: [1.0] * frame_end, 2: [1.0] * frame_end},
    }

    ordered_actions = sorted(
        ch_manifest.get("actions") or [],
        key=lambda a: (int(a.get("layer", 0)), int(a["local_range"][0])),
    )
    primary_clip = ordered_actions[0]["clip"] if ordered_actions else "idle"
    eq_list = ch_manifest.get("equipped_props") or []
    eff_load, r_mass_kg, l_mass_kg = resolve_character_tool_effort(eq_list)
    pelvis_load_sink_m = -0.028 * max(0.0, eff_load - 0.55)

    if cont_slice and cont_slice.get("bone_rot"):
        bone_rot = {
            bname: {int(ax): list(vals[:frame_end]) + [vals[-1]] * max(0, frame_end - len(vals)) for ax, vals in axes.items()}
            for bname, axes in cont_slice["bone_rot"].items()
        }
        for bname, axes in (cont_slice.get("bone_loc") or {}).items():
            dst_l = bone_loc.setdefault(bname, {})
            for ax, vals in axes.items():
                dst_l[int(ax)] = list(vals[:frame_end]) + [vals[-1]] * max(0, frame_end - len(vals))
    else:
        bone_rot = synthesize_organic_clip_curves(
            "idle", frame_end, fps=fps, loop=True, project_root=project_root, seed_offset=seed_off, effort_load=eff_load
        )

        # Blend all non-locomotion clips across `1..frame_end` with C2 Minimum-Jerk Inertialization!
        for act_cfg in ordered_actions:
            cname = str(act_cfg["clip"])
            if loco and int(act_cfg.get("layer", 0)) == 0 and cname == loco.get("clip_id"):
                continue
            loc_s = max(1, int(act_cfg["local_range"][0]))
            loc_e = min(frame_end, int(act_cfg["local_range"][1]))
            span = max(2, loc_e - loc_s + 1)
            mask = str(act_cfg.get("body_mask", "full"))
            c_curves = synthesize_organic_clip_curves(
                cname,
                span,
                fps=fps,
                loop=bool(act_cfg.get("loop", False)),
                cycle_frames=int(act_cfg.get("cycle_frames", 24)),
                project_root=project_root,
                seed_offset=seed_off,
                effort_load=eff_load,
            )
            b_in = max(5, int(act_cfg.get("blend_in", 6)))
            b_out = max(5, int(act_cfg.get("blend_out", 6)))
            w_act = float(act_cfg.get("weight", 1.0))
            for bname, axes in c_curves.items():
                if mask == "upper" and bname not in UPPER_MASK_BONES:
                    continue
                dst_b = bone_rot.setdefault(bname, {})
                for ax, arr in axes.items():
                    dst_arr = dst_b.setdefault(ax, [0.0] * frame_end)
                    _inertial_blend_series(dst_arr, arr, loc_s - 1, loc_e - 1, b_in, b_out, w_act)

        # 4. Apply Locomotion Biomechanics + Contrapposto OR Grounded Two-Bone Foot IK!
        if loco and not is_mounted:
            solve_ik_locomotion_gait(
                bone_rot=bone_rot,
                bone_loc=bone_loc,
                root_positions=root_positions,
                stride_cycle_m=float(loco.get("stride_cycle_m", 1.38)),
                arrival_frame=int(loco.get("arrival_frame", frame_end)),
                clip_id=str(loco.get("clip_id", "walk")),
                fps=fps,
            )
            # Re-blend any explicit Upper-Body overlay clips (`layer > 0`, e.g. `hold_lantern`, `talk_gesture` while walking!)
            for act_cfg in ordered_actions:
                if int(act_cfg.get("layer", 0)) > 0 or str(act_cfg.get("body_mask", "")) == "upper":
                    loc_s = max(1, int(act_cfg["local_range"][0]))
                    loc_e = min(frame_end, int(act_cfg["local_range"][1]))
                    u_curves = synthesize_organic_clip_curves(
                        str(act_cfg["clip"]),
                        max(2, loc_e - loc_s + 1),
                        fps=fps,
                        loop=bool(act_cfg.get("loop", False)),
                        project_root=project_root,
                        seed_offset=seed_off,
                        effort_load=eff_load,
                    )
                    for bname, axes in u_curves.items():
                        if bname not in UPPER_MASK_BONES:
                            continue
                        dst_b = bone_rot.setdefault(bname, {})
                        for ax, arr in axes.items():
                            dst_arr = dst_b.setdefault(ax, [0.0] * frame_end)
                            _inertial_blend_series(
                                dst_arr,
                                arr,
                                loc_s - 1,
                                loc_e - 1,
                                int(act_cfg.get("blend_in", 6)),
                                int(act_cfg.get("blend_out", 6)),
                                float(act_cfg.get("weight", 1.0)),
                            )

        elif is_mounted:
            # Rider straddling warhorse saddle!
            bone_rot.setdefault("leg_l", {})[0] = [54.0 + 3.5 * math.sin((i / 16.0) * 2.0 * math.pi) for i in range(frame_end)]
            bone_rot["leg_l"][2] = [22.0] * frame_end
            bone_rot.setdefault("shin_l", {})[0] = [-64.0 - 4.0 * math.sin((i / 16.0) * 2.0 * math.pi) for i in range(frame_end)]
            bone_rot.setdefault("leg_r", {})[0] = [54.0 + 3.5 * math.sin((i / 16.0) * 2.0 * math.pi) for i in range(frame_end)]
            bone_rot["leg_r"][2] = [-22.0] * frame_end
            bone_rot.setdefault("shin_r", {})[0] = [-64.0 - 4.0 * math.sin((i / 16.0) * 2.0 * math.pi) for i in range(frame_end)]

        elif (stance := resolve_clip_stance(primary_clip)).mode == "seated":
            # Drop pelvis smoothly to floor-seated height & keep thighs/shins clear of floor
            bone_loc["pelvis"][1] = [stance.pelvis_offset_z_m] * frame_end

        elif stance.mode == "airborne":
            # Gentle levitation knee relaxation without snapping feet to ground
            bone_rot.setdefault("leg_l", {})[0] = [12.0] * frame_end
            bone_rot.setdefault("shin_l", {})[0] = [-20.0] * frame_end
            bone_rot.setdefault("leg_r", {})[0] = [8.0] * frame_end
            bone_rot.setdefault("shin_r", {})[0] = [-16.0] * frame_end

        else:
            # Stationary / Combat / Bow / Dialogue / Turn -> True World-Space Grounded Foot IK + 3D CoM + Tool Load Sink!
            fl_w, fr_w, cx, cy, cz = build_standing_and_lunge_foot_targets(
                root_positions=root_positions,
                root_yaws_deg=root_yaws,
                primary_clip=primary_clip,
                fps=fps,
            )
            bone_loc["pelvis"][0] = cx
            bone_loc["pelvis"][1] = [v + pelvis_load_sink_m for v in cz]
            bone_loc["pelvis"][2] = [-v for v in cy]
            apply_grounded_biped_ik(
                bone_rot=bone_rot,
                bone_loc=bone_loc,
                root_positions=root_positions,
                root_yaws_deg=root_yaws,
                foot_targets_l_world=fl_w,
                foot_targets_r_world=fr_w,
            )

    # 5. Layer Explicit Pose K-Frames (additive offsets + absolute causal pose overrides; `stepped` Hit-Stops preserved!)
    layer_explicit_kframes(
        bone_rot,
        bone_loc,
        bone_scl,
        ch_manifest.get("keyframes") or [],
        frame_end=frame_end,
        polish=ch_manifest.get("polish") or {},
    )

    # 5b. NPR Character Emotion Ear & Tail Pose Layer (flattened airplane ears on roar, happy wag on food_love!)
    if "ear_l" in arm_obj.pose.bones or "tail_1" in arm_obj.pose.bones:
        expr_kfs = sorted(
            [(max(1, int(item[0])), str(item[1]).strip().lower()) for item in (ch_manifest.get("expression_keyframes") or []) if len(item) >= 2],
            key=lambda kv: kv[0],
        )
        for i in range(frame_end):
            f_cur = i + 1
            t_s = i / float(max(12, fps))
            expr_now = "glare"
            for kf_f, kf_e in expr_kfs:
                if f_cur >= kf_f:
                    expr_now = kf_e
            if expr_now in ("roar", "roar_fangs", "angry", "furious"):
                ear_x, ear_out_z, tail_x, tail_z = -12.0, 26.0, 14.0, 22.0 * math.sin(t_s * 9.5)
            elif expr_now in ("food_love", "happy", "joy", "love"):
                ear_x, ear_out_z, tail_x, tail_z = 8.0, -4.0, 16.0, 16.0 * math.sin(t_s * 5.2)
            elif expr_now in ("shock", "surprised", "startle"):
                ear_x, ear_out_z, tail_x, tail_z = 14.0, -8.0, 26.0, 3.0 * math.sin(t_s * 12.0)
            else:
                ear_x, ear_out_z, tail_x, tail_z = -3.0, 8.0, 4.0, 7.0 * math.sin(t_s * 2.2)

            for e_b, sgn in (("ear_l", -1.0), ("ear_r", 1.0)):
                if e_b in arm_obj.pose.bones:
                    bone_rot.setdefault(e_b, {}).setdefault(0, [0.0] * frame_end)[i] += ear_x
                    bone_rot.setdefault(e_b, {}).setdefault(2, [0.0] * frame_end)[i] += sgn * ear_out_z
            for t_idx, t_b in enumerate(("tail_1", "tail_2", "tail_3")):
                if t_b in arm_obj.pose.bones:
                    w_t = (0.6, 0.9, 1.15)[t_idx]
                    bone_rot.setdefault(t_b, {}).setdefault(0, [0.0] * frame_end)[i] += tail_x * w_t * 0.5
                    bone_rot.setdefault(t_b, {}).setdefault(2, [0.0] * frame_end)[i] += tail_z * w_t

    # 6. Two-Handed Weapon Hilt IK, Articulated Finger Curl & Mass-Driven 2nd-Order Spring Inertia!
    if not cont_slice:
        two_h_on = apply_two_handed_weapon_grip_ik(bone_rot, frame_end, eq_list, primary_clip=primary_clip)
        apply_articulated_hand_finger_curl(bone_rot, frame_end, eq_list, ordered_actions, two_handed_active=two_h_on)
        has_heavy_r = any(e.get("socket", "hand_r") == "hand_r" for e in eq_list)
        has_shield_l = any("shield" in str(e.get("asset_id", "")).lower() or e.get("socket") == "hand_l" for e in eq_list)
        apply_character_secondary_springs(
            bone_rot=bone_rot,
            root_positions=root_positions,
            fps=fps,
            has_heavy_right_weapon=has_heavy_r,
            has_left_shield=has_shield_l,
            right_tool_mass_kg=r_mass_kg,
            left_tool_mass_kg=l_mass_kg,
        )

    # 7. Organic Blinks (`v1` eye scale + `v2` Eyelid Shutters), Micro-Saccades & Viseme BlendShapes!
    has_v2_eyelids = "eyelid_upper_l" in arm_obj.pose.bones
    blink_period = 68 + (sum(ord(c) for c in inst_id) % 23)
    for b_center in range(22 + (sum(ord(c) for c in inst_id) % 15), frame_end - 2, blink_period):
        for off, s_val, lid_drop in ((-2, 0.85, -0.008), (-1, 0.25, -0.042), (0, 0.08, -0.056), (1, 0.45, -0.028), (2, 0.92, -0.005)):
            idx_b = b_center + off
            if 0 <= idx_b < frame_end:
                if has_v2_eyelids:
                    # `eyelid_upper` bone (`roll_z=(0,0,1)`, forward `+Y`) -> `location[2]` is `+Z` world up/down!
                    bone_loc["eyelid_upper_l"][2][idx_b] = min(bone_loc["eyelid_upper_l"][2][idx_b], lid_drop)
                    bone_loc["eyelid_upper_r"][2][idx_b] = min(bone_loc["eyelid_upper_r"][2][idx_b], lid_drop)
                else:
                    bone_scl["eye_l"][2][idx_b] = min(bone_scl["eye_l"][2][idx_b], s_val)
                    bone_scl["eye_r"][2][idx_b] = min(bone_scl["eye_r"][2][idx_b], s_val)

    prosody_acting: Dict[str, Any] = ch_manifest.get("prosody_acting") or {}
    pupil_tremor_arr: List[float] = prosody_acting.get("pupil_tremor") or []
    torso_breath_arr: List[float] = prosody_acting.get("torso_breath_deg") or []

    for i in range(frame_end):
        t_s = i / float(max(12, fps))
        h_yaw = bone_rot.get("head", {}).get(1, [0.0] * frame_end)[i]
        gaze_x = max(-0.016, min(0.016, -h_yaw * 0.00045 + 0.003 * math.sin(t_s * 1.9 + seed_off)))
        trem_w = float(pupil_tremor_arr[i]) if i < len(pupil_tremor_arr) else 0.0
        trem_x = (0.0022 * trem_w * math.sin(2.0 * math.pi * 11.5 * t_s)) if trem_w > 0.12 else 0.0
        trem_z = (0.0016 * trem_w * math.cos(2.0 * math.pi * 13.0 * t_s)) if trem_w > 0.12 else 0.0
        bone_loc["eye_l"][0][i] += gaze_x + trem_x
        bone_loc["eye_r"][0][i] += gaze_x + trem_x
        if trem_w > 0.12:
            bone_loc.setdefault("eye_l", {}).setdefault(2, [0.0] * frame_end)[i] += trem_z
            bone_loc.setdefault("eye_r", {}).setdefault(2, [0.0] * frame_end)[i] += trem_z
        if i < len(torso_breath_arr) and abs(float(torso_breath_arr[i])) > 0.05 and "torso" in bone_rot:
            bone_rot["torso"][0][i] += float(torso_breath_arr[i])

    amps = ch_manifest.get("lip_sync_frames") or []
    viseme_curves: Dict[str, List[float]] = ch_manifest.get("viseme_curves") or {}
    if amps:
        lead_frames = 6
        for i in range(frame_end):
            idx_a = i - lead_frames
            amp = max(0.0, min(1.0, float(amps[idx_a]))) if 0 <= idx_a < len(amps) else 0.0
            if not has_v2_eyelids:
                # Legacy `v1` flat decal mouth scaling
                bone_scl["mouth"][2][i] = 0.72 + 2.95 * amp
                bone_scl["mouth"][0][i] = 1.0 - 0.16 * amp
            else:
                # `v2` recessed 3D oral cavity (`TeethLower` at Z=25.02px, chin bottom face at Z=24.00px):
                # Never scale `mouth` (`TeethLower`) vertically, and cap downward drop to <= 7.5mm (`0.13px`)
                # so lower teeth remain 100% inside the recessed mouth cavity and NEVER pierce below the chin!
                bone_loc.setdefault("mouth", {}).setdefault(2, [0.0] * frame_end)[i] = -0.0075 * amp
            if "head" in bone_rot and 0 in bone_rot["head"]:
                bone_rot["head"][0][i] -= 3.2 * amp

    # Animate `voxel_humanoid_v2` 12-ShapeKey Lip Rim (`{inst_id}_*_FaceLips`) + 2-Segment Expressive Brows!
    lips_obj = next(
        (o for o in arm_obj.children if o.type == "MESH" and (o.get("vas_face_lips") or o.name.endswith("_FaceLips"))),
        None,
    )
    if lips_obj is not None and getattr(lips_obj.data, "shape_keys", None) is not None:
        sk_data = lips_obj.data.shape_keys
        kblocks = sk_data.key_blocks
        # If `viseme_curves` wasn't pre-populated (e.g. combat grit / standalone test), derive subtle combat/amp curves!
        if not viseme_curves:
            if amps:
                viseme_curves = {
                    "viseme_AA": [round(min(1.0, float(amps[i - 6]) * 0.85), 3) if 6 <= i < len(amps) + 6 else 0.0 for i in range(frame_end)],
                    "viseme_OH": [round(min(1.0, float(amps[i - 6]) * 0.35), 3) if 6 <= i < len(amps) + 6 else 0.0 for i in range(frame_end)],
                }
            elif primary_clip in ("sword_slash_combo", "heavy_overhead_strike", "shield_block_impact", "parry_riposte"):
                viseme_curves = {"expr_grit": [0.72] * frame_end}

        # Couple causal threat reactions (`glance_only` stoic smirk, `startle_duck` shock, `high_roof_block` grit) to v2 Face!
        inc_th = ch_manifest.get("incoming_threats") or (cont_slice or {}).get("incoming_threats") or []
        for th_e in inc_th:
            fh_t = max(1, min(frame_end, int(th_e.get("impact_frame", 1))))
            zn_t = str(th_e.get("defense_zone", ""))
            if zn_t == "glance_only":
                arr_sm = viseme_curves.setdefault("expr_smirk_asym", [0.0] * frame_end)
                for idx_t in range(max(0, fh_t), min(frame_end, fh_t + 18)):
                    arr_sm[idx_t] = max(arr_sm[idx_t], 0.55)
            elif zn_t == "startle_duck":
                arr_sh = viseme_curves.setdefault("expr_shock", [0.0] * frame_end)
                for idx_t in range(max(0, fh_t - 1), min(frame_end, fh_t + 10)):
                    arr_sh[idx_t] = max(arr_sh[idx_t], 0.78)
            elif zn_t in ("high_roof_block", "guard_break_stagger"):
                arr_gr = viseme_curves.setdefault("expr_grit", [0.0] * frame_end)
                for idx_t in range(max(0, fh_t - 3), min(frame_end, fh_t + 10)):
                    arr_gr[idx_t] = max(arr_gr[idx_t], 0.86)

        # Couple emotional ShapeKeys to 2-segment brows & lower-eyelid squint (`Songs of War` close-up magic!)
        smirk_arr = viseme_curves.get("expr_smirk_asym")
        angry_arr = viseme_curves.get("expr_angry_snarl") or viseme_curves.get("expr_grit")
        if smirk_arr and "brow_outer_r" in arm_obj.pose.bones:
            bo_r = bone_loc.setdefault("brow_outer_r", {}).setdefault(2, [0.0] * frame_end)
            el_l = bone_loc["eyelid_lower_r"][2]
            for i in range(min(frame_end, len(smirk_arr))):
                bo_r[i] += 0.014 * float(smirk_arr[i])
                el_l[i] += 0.009 * float(smirk_arr[i])
        if angry_arr and "brow_l" in arm_obj.pose.bones:
            bi_l = bone_loc["brow_l"][2]
            bi_r = bone_loc["brow_r"][2]
            eu_l = bone_loc["eyelid_upper_l"][2]
            eu_r = bone_loc["eyelid_upper_r"][2]
            for i in range(min(frame_end, len(angry_arr))):
                w_ag = float(angry_arr[i])
                bi_l[i] -= 0.014 * w_ag
                bi_r[i] -= 0.014 * w_ag
                eu_l[i] = min(eu_l[i], -0.012 * w_ag)
                eu_r[i] = min(eu_r[i], -0.012 * w_ag)

        for sk_name, vals in viseme_curves.items():
            if sk_name not in kblocks or not any(abs(v) > 1e-4 for v in vals):
                continue
            kb = kblocks[sk_name]
            for f_i, w_v in enumerate(vals[:frame_end]):
                kb.value = max(0.0, min(1.0, float(w_v)))
                kb.keyframe_insert(data_path="value", frame=f_i + 1)

    # 8. Analytical Upper-Limb Self-Clearance Clamp + Anatomical ROM soft-limits + inspector telemetry!
    is_vrm_humanoid = str(arm_obj.get("rig_source") or "") == "vrm_humanoid"
    if not is_mounted and not is_vrm_humanoid:
        enforce_upper_limb_self_clearance(bone_rot, frame_end)
    pose_stats = apply_joint_limits(bone_rot)
    try:
        arm_obj["vas_pose_stats"] = json.dumps(pose_stats)
    except Exception:
        pass

    # 8b. VRM T-Pose Rest Arm Relaxation + Shonen Swordsman Sakuga Pose Library!
    # VRM glTF arms extend along +-X; bone local Y is World +Z and local Z is World -Y.
    if is_vrm_humanoid:
        is_slash = primary_clip in ("sword_slash_combo", "heavy_overhead_strike", "parry_riposte")
        is_stance = primary_clip in ("brace_wind", "combat_guard_stance", "ready_stance")

        def _set_curve(bname: str, ax: int, fn: Callable[[int, float], float]) -> None:
            if bname not in arm_obj.pose.bones:
                return
            arr = bone_rot.setdefault(bname, {}).setdefault(ax, [0.0] * frame_end)
            for i in range(frame_end):
                arr[i] = fn(i, i / float(max(1, frame_end - 1)))

        if is_slash:
            # Explosive 3-beat Iaido Katana Slash:
            # 0.00..0.28: Coiled low anticipation wind-up (katana cocked behind right shoulder)
            # 0.28..0.46: Lightning diagonal slash across chest -> left hip (with 2-frame impact burst!)
            # 0.46..1.00: Dramatic wide follow-through hold with breathing settle!
            def _ease(u: float) -> float:
                u = max(0.0, min(1.0, u))
                return u * u * (3.0 - 2.0 * u)

            def _slash_phase(u: float, p0: float, p1: float, p2: float) -> float:
                if u < 0.28:
                    return p0 + (p1 - p0) * _ease(u / 0.28)
                if u < 0.46:
                    return p1 + (p2 - p1) * _ease((u - 0.28) / 0.18)
                return p2 + 2.5 * math.sin((u - 0.46) * 8.0)

            _set_curve("torso", 1, lambda i, u: _slash_phase(u, -16.0, -34.0, 32.0))
            _set_curve("torso", 0, lambda i, u: _slash_phase(u, 8.0, 16.0, 10.0))
            _set_curve("head", 1, lambda i, u: _slash_phase(u, 14.0, 28.0, -24.0))
            _set_curve("head", 0, lambda i, u: _slash_phase(u, -8.0, -12.0, -6.0))
            # Right sword arm: raised high-back -> snaps diagonally down-left across body!
            _set_curve("arm_r", 2, lambda i, u: _slash_phase(u, -42.0, 36.0, -58.0))
            _set_curve("arm_r", 1, lambda i, u: _slash_phase(u, -12.0, -45.0, 56.0))
            _set_curve("arm_r", 0, lambda i, u: _slash_phase(u, 10.0, 28.0, -24.0))
            _set_curve("forearm_r", 0, lambda i, u: _slash_phase(u, 24.0, 55.0, 16.0))
            _set_curve("forearm_r", 1, lambda i, u: _slash_phase(u, 10.0, 25.0, -18.0))
            # Left balance arm swept back dynamically
            _set_curve("arm_l", 2, lambda i, u: _slash_phase(u, 58.0, 48.0, 62.0))
            _set_curve("arm_l", 1, lambda i, u: _slash_phase(u, 18.0, 34.0, -30.0))
            _set_curve("arm_l", 0, lambda i, u: _slash_phase(u, 12.0, 22.0, -10.0))
            _set_curve("forearm_l", 0, lambda i, u: _slash_phase(u, 28.0, 42.0, 22.0))
            # Wide heroic lunge legs
            _set_curve("leg_l", 0, lambda i, u: _slash_phase(u, -14.0, -22.0, -28.0))
            _set_curve("shin_l", 0, lambda i, u: _slash_phase(u, 20.0, 32.0, 34.0))
            _set_curve("leg_r", 0, lambda i, u: _slash_phase(u, 12.0, 18.0, 24.0))
            _set_curve("shin_r", 0, lambda i, u: _slash_phase(u, 12.0, 20.0, 18.0))
        elif is_stance:
            # Iconic Shonen Swordsman Ready Stance (3/4 heroic poise, katana angled cleanly at right hip/side!)
            _set_curve("torso", 1, lambda i, u: -14.0 + 1.8 * math.sin(u * math.tau))
            _set_curve("torso", 0, lambda i, u: 5.5 + 1.2 * math.sin(u * math.tau))
            _set_curve("head", 1, lambda i, u: 12.0 - 1.2 * math.sin(u * math.tau))
            _set_curve("head", 0, lambda i, u: -5.0 + 0.8 * math.cos(u * math.tau))
            _set_curve("arm_r", 2, lambda i, u: -60.0 + 1.8 * math.sin(u * math.tau))
            _set_curve("arm_r", 1, lambda i, u: -18.0 + 1.5 * math.sin(u * math.tau))
            _set_curve("arm_r", 0, lambda i, u: 12.0)
            _set_curve("forearm_r", 0, lambda i, u: 26.0 + 2.0 * math.sin(u * math.tau))
            _set_curve("forearm_r", 1, lambda i, u: -12.0)
            _set_curve("arm_l", 2, lambda i, u: 64.0 - 1.4 * math.sin(u * math.tau))
            _set_curve("arm_l", 1, lambda i, u: 20.0)
            _set_curve("arm_l", 0, lambda i, u: 14.0)
            _set_curve("forearm_l", 0, lambda i, u: 38.0 + 1.5 * math.sin(u * math.tau))
            _set_curve("leg_l", 2, lambda i, u: 6.0)
            _set_curve("leg_r", 2, lambda i, u: -6.0)
            _set_curve("leg_l", 0, lambda i, u: -8.0)
            _set_curve("shin_l", 0, lambda i, u: 12.0)
            _set_curve("leg_r", 0, lambda i, u: 8.0)
            _set_curve("shin_r", 0, lambda i, u: 8.0)
        else:
            # Calm Shonen Aftermath / Hero Idle (natural lowered arms, subtle katana poise, gentle breathing)
            _set_curve("torso", 1, lambda i, u: -10.0 + 1.2 * math.sin(u * math.tau))
            _set_curve("head", 1, lambda i, u: 9.0)
            _set_curve("head", 0, lambda i, u: -3.5 + 0.8 * math.sin(u * math.tau))
            _set_curve("arm_r", 2, lambda i, u: -68.0 + 1.2 * math.sin(u * math.tau))
            _set_curve("arm_r", 1, lambda i, u: -10.0)
            _set_curve("arm_r", 0, lambda i, u: 8.0)
            _set_curve("forearm_r", 0, lambda i, u: 18.0)
            _set_curve("arm_l", 2, lambda i, u: 70.0 - 1.2 * math.sin(u * math.tau))
            _set_curve("arm_l", 1, lambda i, u: 6.0)
            _set_curve("forearm_l", 0, lambda i, u: 16.0)

        # Curl right-hand VRM finger bones around the katana hilt so fingers genuinely grip the blade!
        for f_bname in ("J_Bip_R_Index1", "J_Bip_R_Index2", "J_Bip_R_Middle1", "J_Bip_R_Middle2", "J_Bip_R_Ring1", "J_Bip_R_Ring2", "J_Bip_R_Little1", "J_Bip_R_Little2"):
            if f_bname in arm_obj.pose.bones:
                bone_rot.setdefault(f_bname, {})[2] = [62.0] * frame_end
        for th_bname in ("J_Bip_R_Thumb1", "J_Bip_R_Thumb2"):
            if th_bname in arm_obj.pose.bones:
                bone_rot.setdefault(th_bname, {})[0] = [38.0] * frame_end

        # Keep VRM pelvis grounded cleanly without excessive voxel hip sway/drop
        if "pelvis" in bone_loc and 2 in bone_loc["pelvis"]:
            bone_loc["pelvis"][2] = [(-0.08 if is_slash else -0.02) for _ in range(frame_end)]
        if "pelvis" in bone_loc and 0 in bone_loc["pelvis"]:
            bone_loc["pelvis"][0] = [0.0] * frame_end
        if "pelvis" in bone_loc and 1 in bone_loc["pelvis"]:
            bone_loc["pelvis"][1] = [0.0] * frame_end

    # 8c. Anime Sakuga Timing (`on_2s` / `dynamic_sakuga` stepped character animation while camera glides at 24fps!)
    if anime_step_mode in ("on_2s", "dynamic_sakuga") and frame_end >= 4:
        def _quantize_series(arr: List[float]) -> List[float]:
            out = list(arr)
            for i in range(1, len(out)):
                if anime_step_mode == "on_2s":
                    if i % 2 == 1:
                        out[i] = out[i - 1]
                else:
                    # `dynamic_sakuga`: hold on 2s during slow poses, switch to fluid 1s during high-velocity strikes!
                    vel = abs(arr[i] - arr[i - 1])
                    if i % 2 == 1 and vel < 6.5:
                        out[i] = out[i - 1]
            return out

        for _bn, axes in bone_rot.items():
            for _ax in list(axes.keys()):
                axes[_ax] = _quantize_series(axes[_ax])
        for _bn, axes in bone_loc.items():
            for _ax in list(axes.keys()):
                axes[_ax] = _quantize_series(axes[_ax])

    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    kp_interp = "CONSTANT" if anime_step_mode == "on_2s" else "LINEAR"
    act = bpy_mod.data.actions.new(name=f"VAS_OrganicBody_{inst_id}")
    for bname, axes in bone_rot.items():
        if bname not in arm_obj.pose.bones:
            continue
        for ax, vals in axes.items():
            fc = new_fcurve_fn(act, f'pose.bones["{bname}"].rotation_euler', ax)
            for f_i, deg in enumerate(vals):
                kp = fc.keyframe_points.insert(float(f_i + 1), math.radians(deg))
                kp.interpolation = kp_interp

    for bname, axes in bone_loc.items():
        if bname not in arm_obj.pose.bones:
            continue
        for ax, vals in axes.items():
            if not any(abs(v) > 1e-6 for v in vals):
                continue
            fc = new_fcurve_fn(act, f'pose.bones["{bname}"].location', ax)
            for f_i, m_val in enumerate(vals):
                kp = fc.keyframe_points.insert(float(f_i + 1), m_val)
                kp.interpolation = kp_interp

    for bname, axes in bone_scl.items():
        if bname not in arm_obj.pose.bones:
            continue
        for ax, vals in axes.items():
            if not any(abs(v - 1.0) > 1e-4 for v in vals):
                continue
            fc = new_fcurve_fn(act, f'pose.bones["{bname}"].scale', ax)
            for f_i, s_val in enumerate(vals):
                kp = fc.keyframe_points.insert(float(f_i + 1), s_val)
                kp.interpolation = "LINEAR"

    bind_object_action_fn(arm_obj, act)
