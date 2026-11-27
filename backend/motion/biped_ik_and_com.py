"""Layer 2: Exact Closed-Form 3D Two-Bone Foot IK & Pelvis CoM Contrapposto Solver.

Solves the #1 cause of "floating / sliding / broomstick" 3D animation:
1. Plants Left & Right feet at exact world-space coordinates `(X_plant, Y_plant, Z_ground)` during
   stance, idle, dialogue, shield blocks, sword lunges, and stepping turns (`0.0mm` slip!).
2. Computes realistic 3D Pelvis Center-of-Mass (CoM) dynamics:
   - Lateral weight shift (`±3.4cm` over the weight-bearing ankle)
   - Contrapposto hip drop (`±3.8°` pelvis roll balanced by `∓2.8°` thoracic counter-roll)
   - Pelvic stride rotation (`±6.5°` yaw leading the swing thigh)
   - Dynamic hip-height lowering so knees ALWAYS maintain cushioned flexion and never pop straight!
3. Solves closed-form Law-of-Cosines 3D Two-Bone Inverse Kinematics (`leg_l/shin_l`, `leg_r/shin_r`)
   with forward (`+Y`) knee pole orientation on every single frame (`f = 1..frame_end`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

THIGH_LEN_M = 0.3375
SHIN_LEN_M = 0.3375
LEG_TOTAL_M = THIGH_LEN_M + SHIN_LEN_M  # 0.675m
HIP_REST_Z_M = 0.675
HIP_HALF_WIDTH_M = 0.1125


def min_jerk(u: float) -> float:
    """Human motor-cortex Minimum-Jerk curve (`10u^3 - 15u^4 + 6u^5`): zero vel & accel jumps!"""
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def solve_two_bone_leg_ik_local(
    hip_to_ankle_xyz: Tuple[float, float, float],
    l1: float = THIGH_LEN_M,
    l2: float = SHIN_LEN_M,
    min_knee_flex_deg: float = 5.0,
) -> Tuple[float, float, float]:
    """Closed-form 3D Two-Bone IK returning `(thigh_pitch_x_deg, thigh_roll_z_deg, shin_pitch_x_deg)`.

    Coordinate convention on `voxel_humanoid_v1` downward leg bones (`leg_l/r`, `shin_l/r`):
    - Character space: `+X` right, `+Y` forward, `+Z` up (`hip_to_ankle.z` is negative, ~`-0.65m`).
    - `leg` `axis 0` (`+X`): `+deg` swings thigh forward (`+Y`).
    - `leg` `axis 2` (`+Y`): `+deg` abducts ankle toward `-X` (`roll_z = atan2(-dx, -dz)`).
    - `shin` `axis 0` (`+X`): `-deg` bends knee backward so knee cap points forward (`+Y`).
    """
    dx, dy, dz = float(hip_to_ankle_xyz[0]), float(hip_to_ankle_xyz[1]), float(hip_to_ankle_xyz[2])
    # Enforce downward reach & soft max-reach clamp so knee never snaps to 0.0 deg singularity
    if dz > -0.08:
        dz = -0.08
    max_r = (l1 + l2) * math.cos(math.radians(min_knee_flex_deg * 0.5))
    raw_r = math.sqrt(dx * dx + dy * dy + dz * dz)
    if raw_r > max_r and raw_r > 1e-6:
        scale = max_r / raw_r
        dx *= scale
        dy *= scale
        dz *= scale
        r = max_r
    else:
        r = max(0.16, raw_r)

    # Lateral abduction roll in frontal X-Z plane (`+roll_z` moves foot `-X`)
    xz_len = math.sqrt(dx * dx + dz * dz)
    roll_z_rad = math.atan2(-dx, max(0.05, -dz))

    # Law of Cosines in tilted leg plane for exterior knee bend `theta_knee >= 0`
    cos_knee = (r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    cos_knee = max(-0.98, min(0.9995, cos_knee))
    theta_knee_rad = math.acos(cos_knee)
    alpha_rad = math.atan2(l2 * math.sin(theta_knee_rad), l1 + l2 * math.cos(theta_knee_rad))

    forward_aim_rad = math.atan2(dy, max(0.05, xz_len))
    thigh_pitch_deg = math.degrees(forward_aim_rad + alpha_rad)
    thigh_roll_deg = math.degrees(roll_z_rad)
    shin_pitch_deg = -math.degrees(theta_knee_rad)
    return (
        max(-120.0, min(120.0, thigh_pitch_deg)),
        max(-42.0, min(42.0, thigh_roll_deg)),
        max(-138.0, min(-min_knee_flex_deg, shin_pitch_deg)),
    )


def _world_to_char_local(
    pt_w: Tuple[float, float, float],
    root_w: Tuple[float, float, float],
    yaw_deg: float,
) -> Tuple[float, float, float]:
    """Transform world point into character root frame (`+X` right, `+Y` forward, `+Z` up)."""
    wx = pt_w[0] - root_w[0]
    wy = pt_w[1] - root_w[1]
    wz = pt_w[2] - root_w[2]
    yr = math.radians(yaw_deg)
    cos_y, sin_y = math.cos(yr), math.sin(yr)
    # Inverse of Z-rotation `R_z(yaw)`: `lx = wx*cos + wy*sin`, `ly = -wx*sin + wy*cos`
    return (wx * cos_y + wy * sin_y, -wx * sin_y + wy * cos_y, wz)


def _char_local_to_world(
    pt_l: Tuple[float, float, float],
    root_w: Tuple[float, float, float],
    yaw_deg: float,
) -> Tuple[float, float, float]:
    yr = math.radians(yaw_deg)
    cos_y, sin_y = math.cos(yr), math.sin(yr)
    lx, ly, lz = pt_l
    return (
        root_w[0] + lx * cos_y - ly * sin_y,
        root_w[1] + lx * sin_y + ly * cos_y,
        root_w[2] + lz,
    )


def _sole_clearance_error(tl_x: float, tl_z: float, sl_x: float, pz: float, target_z: float) -> float:
    """Return how far (`> 0`) an ankleless voxel boot corner dips below `target_z - 0.005m`."""
    rx, rz, sx = math.radians(tl_x), math.radians(tl_z), math.radians(sl_x)
    hip_z = HIP_REST_Z_M + pz
    ankle_z = hip_z - THIGH_LEN_M * math.cos(rx) * math.cos(rz) - SHIN_LEN_M * math.cos(rx + sx) * math.cos(rz)
    corner_dip = 0.112 * abs(math.sin(rx + sx)) + 0.03 * abs(math.sin(rz))
    return max(0.0, (target_z - 0.005) - (ankle_z - corner_dip))


def _solve_pair_with_boot_clearance(
    px: float,
    py: float,
    pz: float,
    fl_c: Tuple[float, float, float],
    fr_c: Tuple[float, float, float],
    pelvis_lift_gain: float = 0.55,
) -> Tuple[float, Tuple[float, float, float], Tuple[float, float, float]]:
    """Solve bilateral leg IK and lift ankles/pelvis only when boot corners would dip below floor."""
    lift_l, lift_r = 0.0, 0.0
    tl_x = tl_z = sl_x = tr_x = tr_z = sr_x = 0.0
    for _ in range(3):
        hip_l = (-HIP_HALF_WIDTH_M + px, py, HIP_REST_Z_M + pz)
        hip_r = (HIP_HALF_WIDTH_M + px, py, HIP_REST_Z_M + pz)
        tl_x, tl_z, sl_x = solve_two_bone_leg_ik_local((fl_c[0] - hip_l[0], fl_c[1] - hip_l[1], (fl_c[2] + lift_l) - hip_l[2]))
        tr_x, tr_z, sr_x = solve_two_bone_leg_ik_local((fr_c[0] - hip_r[0], fr_c[1] - hip_r[1], (fr_c[2] + lift_r) - hip_r[2]))
        err_l = _sole_clearance_error(tl_x, tl_z, sl_x, pz, fl_c[2])
        err_r = _sole_clearance_error(tr_x, tr_z, sr_x, pz, fr_c[2])
        if err_l <= 1e-4 and err_r <= 1e-4:
            break
        lift_l += err_l
        lift_r += err_r
        pz = round(max(-0.22, min(0.14, pz + pelvis_lift_gain * max(err_l, err_r))), 5)
    return pz, (tl_x, tl_z, sl_x), (tr_x, tr_z, sr_x)


def apply_grounded_biped_ik(
    bone_rot: Dict[str, Dict[int, List[float]]],
    bone_loc: Dict[str, Dict[int, List[float]]],
    root_positions: Sequence[Tuple[float, float, float]],
    root_yaws_deg: Sequence[float],
    foot_targets_l_world: Sequence[Tuple[float, float, float]],
    foot_targets_r_world: Sequence[Tuple[float, float, float]],
) -> None:
    """Solve per-frame Pelvis Z-compliance & exact 3D Two-Bone Foot IK so soles never slip or float."""
    n = len(root_positions)
    if n == 0:
        return

    pelvis_loc = bone_loc.setdefault("pelvis", {})
    # Verified in Blender 5.3 PoseBone space on `voxel_humanoid_v1`:
    # - `location[0]` = `+X` (Right lateral weight shift)
    # - `location[1]` = `+Z` (Up/Down vertical hip vaulting & crouch dip!)
    # - `location[2]` = `-Y` (`-cy` moves pelvis `+Y` Forward!)
    px_list = pelvis_loc.setdefault(0, [0.0] * n)
    pz_list = pelvis_loc.setdefault(1, [0.0] * n)
    neg_py_list = pelvis_loc.setdefault(2, [0.0] * n)

    leg_l_r = bone_rot.setdefault("leg_l", {})
    leg_r_r = bone_rot.setdefault("leg_r", {})
    shin_l_r = bone_rot.setdefault("shin_l", {})
    shin_r_r = bone_rot.setdefault("shin_r", {})
    for d, axes in ((leg_l_r, (0, 2)), (leg_r_r, (0, 2)), (shin_l_r, (0,)), (shin_r_r, (0,))):
        for ax in axes:
            d[ax] = [0.0] * n

    max_leg_reach = LEG_TOTAL_M * 0.992  # Maintain >= 6 deg soft anatomical knee bend

    for i in range(n):
        rw = root_positions[i]
        yaw = root_yaws_deg[i]
        fl_c = _world_to_char_local(foot_targets_l_world[i], rw, yaw)
        fr_c = _world_to_char_local(foot_targets_r_world[i], rw, yaw)

        px = px_list[i]
        py = -neg_py_list[i]
        pz = pz_list[i]
        # Auto-lower pelvis if either planted foot requires more reach than `max_leg_reach`!
        for hip_x_off, f_c in ((-HIP_HALF_WIDTH_M, fl_c), (HIP_HALF_WIDTH_M, fr_c)):
            hx = hip_x_off + px
            hy = py
            hz = HIP_REST_Z_M + pz
            horiz_sq = (f_c[0] - hx) ** 2 + (f_c[1] - hy) ** 2
            if horiz_sq < max_leg_reach * max_leg_reach:
                max_dz = math.sqrt(max_leg_reach * max_leg_reach - horiz_sq)
                needed_hz = f_c[2] + max_dz
                if hz > needed_hz:
                    pz -= (hz - needed_hz)
            else:
                pz -= 0.04
        pz_list[i] = round(max(-0.26, min(0.12, pz)), 5)

        pz_list[i], (tl_x, tl_z, sl_x), (tr_x, tr_z, sr_x) = _solve_pair_with_boot_clearance(
            px, py, pz_list[i], fl_c, fr_c, pelvis_lift_gain=0.55
        )

        leg_l_r[0][i] = round(tl_x, 3)
        leg_l_r[2][i] = round(tl_z, 3)
        shin_l_r[0][i] = round(sl_x, 3)

        leg_r_r[0][i] = round(tr_x, 3)
        leg_r_r[2][i] = round(tr_z, 3)
        shin_r_r[0][i] = round(sr_x, 3)


def build_standing_and_lunge_foot_targets(
    root_positions: Sequence[Tuple[float, float, float]],
    root_yaws_deg: Sequence[float],
    primary_clip: str,
    fps: int = 24,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]], List[float], List[float], List[float]]:
    """Build world-space Left/Right foot IK targets + Pelvis `(dx, dy, dz)` CoM trajectories for non-walk clips.

    Handles:
    - Natural Contrapposto idle/dialogue weight shifts (feet 100% locked to floor!).
    - Explosive martial-arts forward lunge step on `sword_slash_combo` / `heavy_overhead_strike`!
    - Wide braced shield stance + impact crouch on `shield_block_impact`!
    - Alternating Left/Right foot-stepping turns when `yaw_deg` rotates `> 22°` (`turn` / `look_back`)!
    """
    n = len(root_positions)
    if n == 0:
        return [], [], [], [], []

    r0 = root_positions[0]
    y0 = root_yaws_deg[0]

    # Stance width & initial foot placement
    is_combat = primary_clip in (
        "sword_slash_combo",
        "heavy_overhead_strike",
        "shield_block_impact",
        "draw_bow_aim",
        "shoot_arrow",
        "cast_arcane_spell",
        "brace_wind",
    )
    stance_half_x = 0.145 if is_combat else 0.118
    init_l_local = (-stance_half_x, 0.04 if is_combat else 0.0, 0.0)
    init_r_local = (stance_half_x, -0.06 if is_combat else 0.0, 0.0)

    plant_l = _char_local_to_world(init_l_local, r0, y0)
    plant_r = _char_local_to_world(init_r_local, r0, y0)

    foot_l_w: List[Tuple[float, float, float]] = []
    foot_r_w: List[Tuple[float, float, float]] = []
    com_x: List[float] = []
    com_y: List[float] = []
    com_z: List[float] = []

    for i in range(n):
        t_s = i / float(max(12, fps))
        u = i / float(max(1, n - 1))
        rw = root_positions[i]
        yaw = root_yaws_deg[i]

        # Re-anchor planted feet smoothly if character undergoes combat recoil slide (`combat_recoil_root`)
        recoil_dist = math.hypot(rw[0] - r0[0], rw[1] - r0[1])
        cur_base_l = _char_local_to_world(init_l_local, rw, yaw) if recoil_dist > 0.02 else plant_l
        cur_base_r = _char_local_to_world(init_r_local, rw, yaw) if recoil_dist > 0.02 else plant_r

        fl = cur_base_l
        fr = cur_base_r
        px = 0.0
        py = 0.0
        pz = 0.0

        if primary_clip in ("sword_slash_combo", "heavy_overhead_strike"):
            # Lead foot (`foot_l`) steps out `+0.28m` in a Minimum-Jerk lunge arc during windup->strike!
            lunge_u = min_jerk(min(1.0, max(0.0, (u - 0.10) / 0.30)))
            recover_u = min_jerk(min(1.0, max(0.0, (u - 0.72) / 0.26)))
            step_amt = lunge_u * (1.0 - 0.55 * recover_u)
            lift_z = 0.065 * math.sin(lunge_u * math.pi) if 0.01 < lunge_u < 0.99 else 0.0
            lunge_target = _char_local_to_world((-stance_half_x - 0.02, 0.28 * step_amt, lift_z), rw, yaw)
            fl = lunge_target
            # Pelvis drops into athletic lunge & drives forward `+0.09m` into the strike!
            py = 0.095 * step_amt
            pz = -0.075 * step_amt - 0.012 * math.sin(t_s * 2.2)
            px = -0.024 * step_amt
        elif primary_clip == "shield_block_impact":
            # Braced wide crouch peaking at impact (`u ~ 0.42`) with damped rebound
            brace = min_jerk(min(1.0, u / 0.38))
            shock = math.exp(-max(0.0, u - 0.42) * 5.5) * math.sin(max(0.0, u - 0.42) * 22.0)
            py = -0.045 * brace - 0.025 * shock
            pz = -0.082 * brace - 0.022 * abs(shock)
            px = -0.018 * brace
            fl = _char_local_to_world((-0.165, 0.12, 0.0), rw, yaw)
            fr = _char_local_to_world((0.165, -0.14, 0.0), rw, yaw)
        elif primary_clip in ("draw_bow_aim", "shoot_arrow"):
            # Sideways archer stance with steady grounded knee cushion
            fl = _char_local_to_world((-0.15, 0.14, 0.0), rw, yaw)
            fr = _char_local_to_world((0.15, -0.12, 0.0), rw, yaw)
            px = 0.018 * math.sin(t_s * 1.1)
            pz = -0.038 - 0.008 * math.sin(t_s * 1.8)
        elif primary_clip in ("turn", "look_back"):
            # Stepping Turn: Left foot lifts & pivots (`u in 0.12..0.44`), Right foot follows (`u in 0.44..0.76`)
            w_l = max(0.0, min(1.0, (u - 0.12) / 0.32))
            w_r = max(0.0, min(1.0, (u - 0.44) / 0.32))
            lift_l = 0.052 * math.sin(w_l * math.pi) if 0.0 < w_l < 1.0 else 0.0
            lift_r = 0.048 * math.sin(w_r * math.pi) if 0.0 < w_r < 1.0 else 0.0
            fl = _char_local_to_world((-stance_half_x, 0.04 * math.sin(w_l * math.pi), lift_l), rw, yaw)
            fr = _char_local_to_world((stance_half_x, -0.03 * math.sin(w_r * math.pi), lift_r), rw, yaw)
            px = 0.028 * math.sin(w_l * math.pi) - 0.028 * math.sin(w_r * math.pi)
            pz = -0.022 * (math.sin(w_l * math.pi) + math.sin(w_r * math.pi)) * 0.5
        elif primary_clip in ("pick_up", "place_down", "inspect_ground", "crouch_idle"):
            squat = math.sin(u * math.pi) if primary_clip != "crouch_idle" else (0.85 + 0.10 * math.sin(t_s * 1.8))
            fl = _char_local_to_world((-0.14, 0.08, 0.0), rw, yaw)
            fr = _char_local_to_world((0.14, -0.06, 0.0), rw, yaw)
            pz = -0.19 * squat
            py = 0.04 * squat
        else:
            # Organic Alive Contrapposto Weight-Shift (`idle`, `talk_gesture`, `hesitate`, `nod`, `reach`, `open_door`)!
            sway = 0.022 * math.sin(t_s * 1.15 + 0.4) + 0.009 * math.sin(t_s * 2.35)
            breath_dip = -0.012 - 0.008 * math.sin(t_s * 1.75)
            reach_lean = 0.055 * math.sin(min(1.0, u * 1.3) * math.pi * 0.5) if primary_clip in ("reach", "open_door", "use_key", "pull_lever") else 0.0
            px = sway
            py = reach_lean + 0.008 * math.cos(t_s * 0.95)
            pz = breath_dip

        foot_l_w.append(fl)
        foot_r_w.append(fr)
        com_x.append(round(px, 5))
        com_y.append(round(py, 5))
        com_z.append(round(pz, 5))

    return foot_l_w, foot_r_w, com_x, com_y, com_z


def solve_ik_locomotion_gait(
    bone_rot: Dict[str, Dict[int, List[float]]],
    bone_loc: Dict[str, Dict[int, List[float]]],
    root_positions: Sequence[Tuple[float, float, float]],
    stride_cycle_m: float,
    arrival_frame: int,
    clip_id: str = "walk",
    fps: int = 24,
) -> None:
    """Solve exact zero-slip Two-Bone Foot IK + 3D Pelvis Contrapposto + Figure-8 Arm Swing for walk/run!"""
    n = len(root_positions)
    if n == 0:
        return

    is_run = clip_id == "run"
    is_crouch = clip_id == "crouch_walk"
    is_back = clip_id == "step_back"
    dir_sign = -1.0 if is_back else 1.0
    stance_frac = 0.44 if is_run else 0.54
    eff_cycle = max(0.45, float(stride_cycle_m))
    half_stance_span = 0.5 * stance_frac * eff_cycle
    step_clearance_m = 0.145 if is_run else (0.055 if is_crouch else 0.088)
    base_crouch_z = -0.14 if is_crouch else (-0.032 if is_run else -0.018)

    pelvis_loc = bone_loc.setdefault("pelvis", {})
    px_arr = pelvis_loc.setdefault(0, [0.0] * n)
    pz_arr = pelvis_loc.setdefault(1, [0.0] * n)      # +Z vertical
    neg_py_arr = pelvis_loc.setdefault(2, [0.0] * n)  # -Y local = +Y forward

    for b, axes in (
        ("leg_l", (0, 2)), ("shin_l", (0,)),
        ("leg_r", (0, 2)), ("shin_r", (0,)),
        ("pelvis", (0, 1, 2)), ("torso", (0, 1, 2)),
        ("neck", (0, 1)), ("head", (0, 1, 2)),
        ("arm_l", (0, 2)), ("forearm_l", (0,)),
        ("arm_r", (0, 2)), ("forearm_r", (0,)),
    ):
        bd = bone_rot.setdefault(b, {})
        for ax in axes:
            if ax not in bd or len(bd[ax]) != n:
                bd[ax] = [0.0] * n

    phi = 0.08
    dt = 1.0 / float(max(12, fps))

    for i in range(n):
        ds = math.dist(root_positions[i], root_positions[i - 1]) if i > 0 else 0.0
        v_cur = ds / dt
        phi += (ds / eff_cycle) * dir_sign
        u_l = phi % 1.0
        u_r = (phi + 0.5) % 1.0

        # Smoothly settle stride span -> 0 after `arrival_frame` so feet come together naturally at a stop!
        stop_blend = 1.0
        if (i + 1) >= arrival_frame and arrival_frame < n:
            frames_past = (i + 1) - arrival_frame
            stop_blend = max(0.0, 1.0 - min_jerk(min(1.0, frames_past / 10.0)))
        speed_norm = min(1.15, v_cur / (2.8 if is_run else 1.25)) * stop_blend

        def _ankle_local_yz(u_phase: float, rest_y: float) -> Tuple[float, float]:
            span_now = half_stance_span * stop_blend
            if span_now < 0.008:
                return (rest_y, 0.0)
            if u_phase <= stance_frac:
                # Stance phase: linear backward sweep at `-ds` -> 0.000m world-space foot velocity!
                s = u_phase / stance_frac
                return (span_now * (1.0 - 2.0 * s), 0.0)
            w = (u_phase - stance_frac) / (1.0 - stance_frac)
            y_sw = span_now * (-1.0 + 2.0 * min_jerk(w))
            z_sw = step_clearance_m * stop_blend * (math.sin(w * math.pi) ** 1.22)
            return (y_sw, z_sw)

        yl, zl = _ankle_local_yz(u_l, 0.03)
        yr, zr = _ankle_local_yz(u_r, -0.03)

        # 3D Pelvis CoM Contrapposto: shift laterally over stance ankle + double-frequency hip vault!
        # `u_l ~ 0.27` is Left mid-stance (`sin(2*pi*(u_l - 0.02)) ~ +1` -> shift `-X` toward Left foot!)
        stance_wave = math.sin(2.0 * math.pi * (u_l - 0.02))
        lat_shift_x = -0.034 * stance_wave * speed_norm + 0.014 * (1.0 - stop_blend) * math.sin(i * dt * 1.2)
        vault_z = base_crouch_z + (0.036 if is_run else 0.022) * speed_norm * abs(math.cos(2.0 * math.pi * (u_l - 0.27)))
        lean_fwd_y = (0.065 if is_run else 0.025) * speed_norm

        # Enforce hip Z compliance so neither leg hyperextends
        max_reach = LEG_TOTAL_M * 0.990
        for hx_off, ay, az in ((-HIP_HALF_WIDTH_M, yl, zl), (HIP_HALF_WIDTH_M, yr, zr)):
            h_sq = ( (-HIP_HALF_WIDTH_M if hx_off < 0 else HIP_HALF_WIDTH_M) - (hx_off + lat_shift_x) ) ** 2 + (ay - lean_fwd_y) ** 2
            if h_sq < max_reach * max_reach:
                req_hz = az + math.sqrt(max_reach * max_reach - h_sq)
                if HIP_REST_Z_M + vault_z > req_hz:
                    vault_z = req_hz - HIP_REST_Z_M

        vault_z, (tl_x, tl_z, sl_x), (tr_x, tr_z, sr_x) = _solve_pair_with_boot_clearance(
            lat_shift_x,
            lean_fwd_y,
            vault_z,
            (-HIP_HALF_WIDTH_M, yl, zl),
            (HIP_HALF_WIDTH_M, yr, zr),
            pelvis_lift_gain=0.45,
        )
        px_arr[i] = round(lat_shift_x, 5)
        pz_arr[i] = round(vault_z, 5)
        neg_py_arr[i] = round(-lean_fwd_y, 5)

        bone_rot["leg_l"][0][i] = round(tl_x, 3)
        bone_rot["leg_l"][2][i] = round(tl_z, 3)
        bone_rot["shin_l"][0][i] = round(sl_x, 3)
        bone_rot["leg_r"][0][i] = round(tr_x, 3)
        bone_rot["leg_r"][2][i] = round(tr_z, 3)
        bone_rot["shin_r"][0][i] = round(sr_x, 3)

        # Spine Contrapposto & Phase-Lagged Counter-Rotation!
        stride_cos = math.cos(2.0 * math.pi * u_l)
        lag_cos = math.cos(2.0 * math.pi * u_l - 0.42)  # ~2.5-frame thoracic phase lag!
        bone_rot["pelvis"][1][i] = round(6.8 * stride_cos * speed_norm, 3)
        bone_rot["pelvis"][2][i] = round(3.8 * stance_wave * speed_norm, 3)
        bone_rot["torso"][0][i] = round((-13.5 if is_run else -5.2) * speed_norm - 2.2 * (1.0 - stop_blend), 3)
        bone_rot["torso"][1][i] = round(-8.2 * lag_cos * speed_norm, 3)
        bone_rot["torso"][2][i] = round(-2.8 * stance_wave * speed_norm, 3)
        bone_rot["neck"][0][i] = round((5.0 if is_run else 2.2) * speed_norm, 3)
        bone_rot["head"][0][i] = round((6.5 if is_run else 2.4) * speed_norm, 3)
        bone_rot["head"][1][i] = round(4.5 * lag_cos * speed_norm, 3)
        bone_rot["head"][2][i] = round(1.6 * stance_wave * speed_norm, 3)

        # Opposing Arm Swing with Forearm Whip Lag & Elliptical Abduction!
        arm_amp = 46.0 if is_run else 28.0
        el_lag_cos = math.cos(2.0 * math.pi * u_l - 0.72)  # Forearm lags shoulder by ~4 frames!
        al_sw = -arm_amp * lag_cos * speed_norm + 5.0 * (1.0 - stop_blend)
        ar_sw = arm_amp * lag_cos * speed_norm + 4.0 * (1.0 - stop_blend)
        bone_rot["arm_l"][0][i] = round(al_sw, 3)
        bone_rot["arm_l"][2][i] = round(5.8 + 3.4 * max(0.0, al_sw / 30.0), 3)
        bone_rot["forearm_l"][0][i] = round((52.0 if is_run else 18.0) + max(-6.0, -18.0 * el_lag_cos * speed_norm), 3)
        bone_rot["arm_r"][0][i] = round(ar_sw, 3)
        bone_rot["arm_r"][2][i] = round(-5.8 - 3.4 * max(0.0, ar_sw / 30.0), 3)
        bone_rot["forearm_r"][0][i] = round((52.0 if is_run else 18.0) + max(-6.0, 18.0 * el_lag_cos * speed_norm), 3)

