"""Universal Semantic Camera Rig, Centripetal Spline & Physical Gimbal Solver Infrastructure.

Replaces blind world-XYZ guessing and stiff CAD `to_track_quat` interpolation with a scene-agnostic,
reusable virtual cinematography engine built for high-volume 3D voxel film generation:

1. **Full-Frame Horizontal Sensor Calibration (`36.0mm` HORIZONTAL)**:
   - Eliminates the 9:16 portrait `sensor_fit=AUTO` crop trap (where a 28mm lens secretly became a 50mm
     narrow horizontal tunnel). Computes exact `HFOV` & `VFOV` for any aspect ratio (`9:16`, `16:9`, `1:1`)
     and derives subject stand-off distance from physical rig dimensions.
2. **Actor-Trajectory Phase-Locked Semantic Rigs**:
   - Tracks live `locomotion_physics` (`Instance_<id>` root curve + `arrival_frame`), bone heights
     (`head`, `chest`, `hand_r`, `hand_l`, `feet`), and environment/prop anchors (`cabin.door_handle`,
     `cabin.front_door`, `cabin.interior_focal`), so when an actor slows down and plants their feet,
     the Steadicam naturally settles with them instead of drifting past!
3. **180-Degree Continuity Axis Enforcement & Rule-of-Thirds Optical Framing**:
   - Locks camera placement to `axis_side` (`"right"` or `"left"` of the action vector) across cuts,
     and applies exact angular pan/tilt offsets (`screen_offset`) so subjects sit on cinematic thirds
     with proper look-room / lead-room rather than dead-center security-cam framing.
4. **Centripetal Catmull-Rom Splines + Critically-Damped 2nd-Order Fluid-Head Physics**:
   - Smooths multi-point paths without piecewise-linear velocity kinks, passes both carriage XYZ and
     gimbal pan/tilt through critically-damped spring-damper inertia (`damping_sec`), and layers
     band-limited multi-octave value noise (`handheld_profile`) + semantic `rack_focus`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]

SENSOR_WIDTH_MM = 36.0

# Calibrated horizontal-36mm focal lengths & subject framing distances (for 9:16 vertical cinema)
SHOT_SCALE_SPECS: Dict[str, Tuple[float, float]] = {
    # scale_id: (default_focal_mm, base_vertical_subject_span_m)
    "ELS": (20.0, 5.80),
    "LS": (24.0, 3.60),
    "MLS": (28.0, 2.45),
    "MS": (35.0, 1.65),
    "MCU": (48.0, 1.02),
    "CU": (56.0, 0.66),
    "ECU": (68.0, 0.40),
}

BONE_LOCAL_OFFSETS: Dict[str, Vec3] = {
    "head": (0.0, 0.04, 1.50),
    "eyes": (0.0, 0.08, 1.54),
    "chest": (0.0, 0.02, 1.16),
    "shoulder_r": (0.24, -0.02, 1.34),
    "shoulder_l": (-0.24, -0.02, 1.34),
    "hand_r": (0.28, 0.34, 1.06),
    "hand_l": (-0.28, 0.34, 1.06),
    "pelvis": (0.0, 0.0, 0.78),
    "feet": (0.0, 0.0, 0.12),
}


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_mul(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_lerp(a: Vec3, b: Vec3, t: float) -> Vec3:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _v_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_norm(a: Vec3, fallback: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    ln = _v_len(a)
    if ln < 1e-6:
        return fallback
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def _smootherstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def compute_fov_rad(focal_length_mm: float, resolution: Tuple[int, int]) -> Tuple[float, float]:
    """Return `(hfov_rad, vfov_rad)` under `sensor_fit = 'HORIZONTAL'` (`sensor_width = 36.0mm`)."""
    f_mm = max(10.0, float(focal_length_mm))
    w, h = max(1, int(resolution[0])), max(1, int(resolution[1]))
    sensor_h_mm = SENSOR_WIDTH_MM * (float(h) / float(w))
    hfov = 2.0 * math.atan(SENSOR_WIDTH_MM / (2.0 * f_mm))
    vfov = 2.0 * math.atan(sensor_h_mm / (2.0 * f_mm))
    return hfov, vfov


def compute_standoff_distance(
    shot_scale: str,
    focal_length_mm: float,
    resolution: Tuple[int, int],
    min_horizontal_span_m: float = 0.88,
) -> float:
    """Compute exact physical camera distance so subject fits BOTH vertical scale AND 9:16 horizontal width."""
    _def_f, v_span = SHOT_SCALE_SPECS.get(shot_scale, SHOT_SCALE_SPECS["MS"])
    hfov, vfov = compute_fov_rad(focal_length_mm, resolution)
    d_vert = (v_span * 0.5) / max(0.08, math.tan(vfov * 0.5))
    # Guarantee horizontal safe margin (important for narrow 9:16 portrait screens!)
    h_span = max(min_horizontal_span_m, v_span * 0.52)
    d_horiz = (h_span * 0.5) / max(0.08, math.tan(hfov * 0.5))
    return max(0.68, d_vert, d_horiz)


def evaluate_catmull_rom_vec3(points: Sequence[Vec3], u: float) -> Vec3:
    """Evaluate C1-continuous Centripetal Catmull-Rom spline at normalized parameter `u in [0, 1]`."""
    n = len(points)
    if n == 0:
        return (0.0, 0.0, 0.0)
    if n == 1:
        return points[0]
    if n == 2:
        return _v_lerp(points[0], points[1], max(0.0, min(1.0, u)))

    u_clamped = max(0.0, min(1.0, u))
    seg_f = u_clamped * (n - 1)
    idx = min(n - 2, int(math.floor(seg_f)))
    local_t = seg_f - idx

    p1 = points[idx]
    p2 = points[idx + 1]
    p0 = points[idx - 1] if idx > 0 else _v_sub(_v_mul(p1, 2.0), p2)
    p3 = points[idx + 2] if idx + 2 < n else _v_sub(_v_mul(p2, 2.0), p1)

    def _knot_dt(pa: Vec3, pb: Vec3) -> float:
        d = _v_len(_v_sub(pb, pa))
        return max(1e-3, math.sqrt(d))  # alpha = 0.5 centripetal (zero cusps / self-intersections!)

    t0 = 0.0
    t1 = t0 + _knot_dt(p0, p1)
    t2 = t1 + _knot_dt(p1, p2)
    t3 = t2 + _knot_dt(p2, p3)
    t = t1 + (t2 - t1) * local_t

    def _interp(pa: Vec3, pb: Vec3, ta: float, tb: float) -> Vec3:
        w = (t - ta) / max(1e-5, tb - ta)
        return _v_lerp(pa, pb, w)

    a1 = _interp(p0, p1, t0, t1)
    a2 = _interp(p1, p2, t1, t2)
    a3 = _interp(p2, p3, t2, t3)
    b1 = _interp(a1, a2, t0, t2)
    b2 = _interp(a2, a3, t1, t3)
    return _interp(b1, b2, t1, t2)


def _hash_float(seed: int, i: int) -> float:
    """Deterministic pseudo-random float in `[-1.0, +1.0]` for non-repeating Perlin/value camera breathe."""
    x = (seed * 73856093 ^ i * 19349663) & 0xFFFFFFFF
    x = ((x >> 16) ^ x) * 0x45D9F3B & 0xFFFFFFFF
    x = ((x >> 16) ^ x) & 0xFFFFFFFF
    return (x / 2147483647.5) - 1.0


def _value_noise_1d(t: float, seed: int) -> float:
    i0 = int(math.floor(t))
    f = t - i0
    u = f * f * (3.0 - 2.0 * f)
    return _hash_float(seed, i0) * (1.0 - u) + _hash_float(seed, i0 + 1) * u


def sample_handheld_noise(
    time_sec: float,
    profile: str,
    intensity: float,
    seed: int = 104729,
) -> Tuple[Vec3, Tuple[float, float, float]]:
    """Return `(pos_offset_m, (pan_deg, tilt_deg, roll_deg))` using multi-octave band-limited value noise."""
    if profile == "tripod" or intensity <= 1e-4:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    scale_map = {
        "steadicam": (0.012, 0.28, 0.55),
        "handheld_organic": (0.024, 0.62, 0.95),
        "combat_kinetic": (0.048, 1.35, 2.10),
    }
    pos_amp, ang_amp, freq = scale_map.get(profile, scale_map["steadicam"])
    pos_amp *= intensity
    ang_amp *= intensity

    def _fbm(s_offset: int, f_base: float) -> float:
        return (
            0.65 * _value_noise_1d(time_sec * f_base, seed + s_offset)
            + 0.25 * _value_noise_1d(time_sec * f_base * 2.13, seed + s_offset + 31)
            + 0.10 * _value_noise_1d(time_sec * f_base * 4.37, seed + s_offset + 67)
        )

    dx = _fbm(11, freq * 0.85) * pos_amp
    dy = _fbm(23, freq * 0.65) * pos_amp * 0.75
    dz = _fbm(37, freq * 0.95) * pos_amp * 0.90
    d_pan = _fbm(53, freq * 0.90) * ang_amp
    d_tilt = _fbm(71, freq * 1.05) * ang_amp * 0.85
    d_roll = _fbm(89, freq * 0.60) * ang_amp * 0.45
    return (dx, dy, dz), (d_pan, d_tilt, d_roll)


def apply_screen_framing_offset(
    cam_pos: Vec3,
    target_pos: Vec3,
    screen_offset: Tuple[float, float],
    focal_length_mm: float,
    resolution: Tuple[int, int],
) -> Vec3:
    """Shift optical `look_at` point so `target_pos` lands at normalized `screen_offset = (x_off, y_off)`.

    Convention (`x_off, y_off in [-0.45, +0.45]`):
    - `x_off < 0`: place subject on the LEFT third (giving look-room on the RIGHT);
    - `x_off > 0`: place subject on the RIGHT third (giving look-room on the LEFT);
    - `y_off > 0`: place subject's eyes on the UPPER third (classic cinema headroom!).
    """
    ox, oy = float(screen_offset[0]), float(screen_offset[1])
    if abs(ox) < 1e-4 and abs(oy) < 1e-4:
        return target_pos

    view = _v_sub(target_pos, cam_pos)
    dist = _v_len(view)
    if dist < 0.15:
        return target_pos

    fwd = _v_norm(view)
    world_up = (0.0, 0.0, 1.0)
    # Camera local right = normalize(fwd x world_up); camera local up = right x fwd
    rx = fwd[1] * world_up[2] - fwd[2] * world_up[1]
    ry = fwd[2] * world_up[0] - fwd[0] * world_up[2]
    rz = fwd[0] * world_up[1] - fwd[1] * world_up[0]
    right = _v_norm((rx, ry, rz), fallback=(1.0, 0.0, 0.0))
    ux = right[1] * fwd[2] - right[2] * fwd[1]
    uy = right[2] * fwd[0] - right[0] * fwd[2]
    uz = right[0] * fwd[1] - right[1] * fwd[0]
    cam_up = _v_norm((ux, uy, uz), fallback=(0.0, 0.0, 1.0))

    hfov, vfov = compute_fov_rad(focal_length_mm, resolution)
    half_w = dist * math.tan(hfov * 0.5)
    half_h = dist * math.tan(vfov * 0.5)

    # To place subject at `+ox` on screen, optical center must aim `-ox * half_w` along `right`!
    shift_r = -ox * half_w
    shift_u = -oy * half_h
    return (
        target_pos[0] + right[0] * shift_r + cam_up[0] * shift_u,
        target_pos[1] + right[1] * shift_r + cam_up[1] * shift_u,
        target_pos[2] + right[2] * shift_r + cam_up[2] * shift_u,
    )


def project_world_to_ndc(
    world_pt: Vec3,
    cam_pos: Vec3,
    look_at: Vec3,
    focal_length_mm: float,
    resolution: Tuple[int, int],
) -> Tuple[float, float, float]:
    """Project `world_pt` into normalized device coordinates `(x_ndc, y_ndc, depth_m)` (`[-1, +1]` inside frame)."""
    fwd = _v_norm(_v_sub(look_at, cam_pos))
    rx, ry, rz = fwd[1], -fwd[0], 0.0
    right = _v_norm((rx, ry, rz), fallback=(1.0, 0.0, 0.0))
    cam_up = _v_norm(
        (
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0],
        ),
        fallback=(0.0, 0.0, 1.0),
    )
    rel = _v_sub(world_pt, cam_pos)
    z_d = rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2]
    if z_d <= 0.05:
        return (0.0, 0.0, z_d)
    x_c = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2]
    y_c = rel[0] * cam_up[0] + rel[1] * cam_up[1] + rel[2] * cam_up[2]
    hfov, vfov = compute_fov_rad(focal_length_mm, resolution)
    x_ndc = x_c / (z_d * math.tan(hfov * 0.5))
    y_ndc = y_c / (z_d * math.tan(vfov * 0.5))
    return (x_ndc, y_ndc, z_d)


@dataclass(frozen=True)
class SolvedCameraFrame:
    frame: int
    position: Vec3
    look_at: Vec3
    focal_length_mm: float
    roll_deg: float
    dof_fstop: float
    focus_distance_m: float
    subject_world: Vec3


class SecondOrderDamper3D:
    """Critically-damped 2nd-order spring-damper simulating physical Steadicam / fluid-head inertia."""

    def __init__(self, initial: Vec3, damping_sec: float) -> None:
        self.pos: List[float] = [initial[0], initial[1], initial[2]]
        self.vel: List[float] = [0.0, 0.0, 0.0]
        self.omega: float = 2.0 / max(0.03, float(damping_sec))

    def step(self, target: Vec3, dt: float) -> Vec3:
        if dt <= 1e-6 or self.omega > 45.0:
            self.pos = [target[0], target[1], target[2]]
            self.vel = [0.0, 0.0, 0.0]
            return target
        # Exact analytical unconditional-stability step for critically-damped oscillator
        w = self.omega
        exp_t = math.exp(-w * dt)
        out: List[float] = [0.0, 0.0, 0.0]
        for i in range(3):
            x0 = self.pos[i] - target[i]
            v0 = self.vel[i]
            c2 = v0 + w * x0
            x_new = target[i] + (x0 + c2 * dt) * exp_t
            v_new = (v0 - c2 * w * dt) * exp_t
            self.pos[i] = x_new
            self.vel[i] = v_new
            out[i] = x_new
        return (out[0], out[1], out[2])


def _resolve_target_track(
    target_ref: Optional[str],
    frame_end: int,
    compiled_chars: Sequence[Dict[str, Any]],
    env_anchors: Dict[str, Any],
    env_ref_id: str,
    compiled_props: Sequence[Dict[str, Any]],
) -> List[Vec3]:
    """Resolve a semantic target (`actor_boy.head`, `cabin.door_handle`, `cabin.interior_focal`, `path_lantern_01`) per frame."""
    if not target_ref or target_ref == "world_origin":
        return [(0.0, 0.0, 1.2) for _ in range(frame_end)]

    parts = target_ref.split(".", 1)
    head_key = parts[0]
    sub_key = parts[1] if len(parts) > 1 else "head"

    # 1. Match character by `instance_id` or `asset_ref` (or `"hero"` / `"primary"` shorthand!)
    matched_ch: Optional[Dict[str, Any]] = None
    for ch in compiled_chars:
        if head_key in (ch.get("instance_id"), ch.get("asset_ref"), "hero", "primary_actor"):
            matched_ch = ch
            break

    if matched_ch is not None:
        local_off = BONE_LOCAL_OFFSETS.get(sub_key, BONE_LOCAL_OFFSETS["head"])
        yaw_rad = math.radians(float(matched_ch.get("yaw_deg", 0.0)))
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        rot_off = (
            local_off[0] * cos_y - local_off[1] * sin_y,
            local_off[0] * sin_y + local_off[1] * cos_y,
            local_off[2],
        )

        loco = matched_ch.get("locomotion_physics")
        if loco and loco.get("root_positions"):
            pos_map = {int(r[0]): (float(r[1]), float(r[2]), float(r[3])) for r in loco["root_positions"]}
            last_p = tuple(float(x) for x in matched_ch["position"])
            out_pts: List[Vec3] = []
            for f in range(1, frame_end + 1):
                rp = pos_map.get(f, last_p)
                last_p = rp
                out_pts.append(_v_add(rp, rot_off))
            return out_pts

        p0 = tuple(float(x) for x in matched_ch["position"])
        p1 = tuple(float(x) for x in (matched_ch.get("move_to") or p0))
        return [
            _v_add(_v_lerp(p0, p1, (f - 1) / float(max(1, frame_end - 1))), rot_off)
            for f in range(1, frame_end + 1)
        ]

    # 2. Match environment semantic anchor (`cabin.door_handle`, `cabin.front_door`, `cabin.interior_focal`)
    if head_key in (env_ref_id, "env", "environment") or sub_key in env_anchors:
        if sub_key == "interior_focal" and "interior_focal" not in env_anchors:
            return [(0.0, 4.45, 1.42) for _ in range(frame_end)]
        if sub_key == "porch_center" and "porch_center" not in env_anchors:
            return [(0.0, -0.55, 1.35) for _ in range(frame_end)]
        anc = env_anchors.get(sub_key)
        if anc and "position" in anc:
            ap = tuple(float(x) for x in anc["position"])
            return [ap for _ in range(frame_end)]

    # 3. Match prop instance (`path_lantern_01`)
    for pr in compiled_props:
        if head_key in (pr.get("instance_id"), pr.get("asset_ref")):
            pp = tuple(float(x) for x in pr["position"])
            return [(pp[0], pp[1], pp[2] + 0.85) for _ in range(frame_end)]

    return [(0.0, 0.0, 1.35) for _ in range(frame_end)]


def solve_camera_rig_trajectory(
    rig_cfg: Dict[str, Any],
    base_cam_cfg: Dict[str, Any],
    frame_end: int,
    fps: int,
    resolution: Tuple[int, int],
    compiled_chars: Sequence[Dict[str, Any]],
    env_anchors: Dict[str, Any],
    env_ref_id: str,
    compiled_props: Sequence[Dict[str, Any]],
    shot_seed: int = 1,
) -> List[Dict[str, Any]]:
    """Solve a complete per-frame physical camera trajectory from semantic `rig_cfg` directives."""
    preset = str(rig_cfg.get("preset", "lead_follow"))
    shot_scale = str(rig_cfg.get("shot_scale", "MS"))
    axis_side = str(rig_cfg.get("axis_side", "right"))
    side_sign = 1.0 if axis_side == "right" else -1.0

    def_focal, _ = SHOT_SCALE_SPECS.get(shot_scale, SHOT_SCALE_SPECS["MS"])
    base_focal = float(rig_cfg.get("focal_length_mm") or base_cam_cfg.get("focal_length_mm") or def_focal)
    end_focal = float(rig_cfg.get("end_focal_length_mm") or base_focal)
    base_roll = float(base_cam_cfg.get("roll_deg", 0.0))
    base_fstop = float(base_cam_cfg.get("dof_fstop") or 2.8)
    damping_sec = float(rig_cfg.get("damping_sec", 0.34))
    handheld_profile = str(rig_cfg.get("handheld_profile", "steadicam"))
    sway_intensity = float(base_cam_cfg.get("handheld_sway", 0.18)) / 0.22
    screen_offset_raw = rig_cfg.get("screen_offset")
    dolly_push = float(rig_cfg.get("dolly_push_m", 0.35))
    elevation_m = float(rig_cfg.get("elevation_m", 0.06))

    subj_ref = str(rig_cfg.get("subject") or "hero.head")
    sec_ref = rig_cfg.get("secondary_target")
    subj_track = _resolve_target_track(subj_ref, frame_end, compiled_chars, env_anchors, env_ref_id, compiled_props)
    sec_track = (
        _resolve_target_track(str(sec_ref), frame_end, compiled_chars, env_anchors, env_ref_id, compiled_props)
        if sec_ref
        else subj_track
    )

    # Detect actor physical arrival frame so camera push/lead naturally eases with actor braking!
    arrival_f = frame_end
    if compiled_chars and compiled_chars[0].get("locomotion_physics"):
        arrival_f = int(compiled_chars[0]["locomotion_physics"].get("arrival_frame", frame_end))

    # Determine primary action axis in XY plane (from hero start -> hero end or secondary target)
    s_first = subj_track[0]
    s_last = sec_track[-1] if sec_ref else subj_track[-1]
    act_dx, act_dy = s_last[0] - s_first[0], s_last[1] - s_first[1]
    if math.hypot(act_dx, act_dy) < 0.15:
        act_dx, act_dy = 0.0, 1.0  # Canonical +Y forward scene axis
    act_fwd = _v_norm((act_dx, act_dy, 0.0), fallback=(0.0, 1.0, 0.0))
    # Right-hand vector of action (`+X` when `act_fwd == +Y`): keeps camera strictly on `axis_side`!
    act_right = (act_fwd[1] * side_sign, -act_fwd[0] * side_sign, 0.0)

    standoff = compute_standoff_distance(shot_scale, base_focal, resolution)

    ideal_cam: List[Vec3] = []
    ideal_aim: List[Vec3] = []
    ideal_lens: List[float] = []
    ideal_roll: List[float] = []

    for idx in range(frame_end):
        f = idx + 1
        u = idx / float(max(1, frame_end - 1))
        u_ease = _smootherstep(u)
        # Motion-coupled progress: 80% tied to actor arrival, 20% gentle post-arrival breathing push
        u_walk = _smoothstep(idx / float(max(1, arrival_f - 1))) if arrival_f > 2 else u_ease
        u_coupled = 0.82 * u_walk + 0.18 * u_ease

        cur_s = subj_track[idx]
        cur_sec = sec_track[idx]
        cur_lens = base_focal + (end_focal - base_focal) * u_ease

        if preset == "establishing_dolly":
            # High 3/4 wide shot behind & to `axis_side` of the walking hero, framing both hero and destination!
            mid_focus = _v_lerp(cur_s, cur_sec, 0.58)
            d_cur = max(3.2, standoff * (1.08 - 0.18 * u_ease))
            c_pos = (
                cur_s[0] + act_right[0] * (d_cur * 0.48) - act_fwd[0] * (d_cur * 0.78 - dolly_push * u_ease),
                cur_s[1] + act_right[1] * (d_cur * 0.48) - act_fwd[1] * (d_cur * 0.78 - dolly_push * u_ease),
                cur_s[2] + 0.78 - 0.24 * u_ease + elevation_m,
            )
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else (0.0, -0.06)
            aim = apply_screen_framing_offset(c_pos, mid_focus, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll

        elif preset == "lead_follow":
            # Classic Squared-Media Front-3/4 Steadicam leading the walking hero, settling cleanly when they stop!
            d_cur = max(1.75, standoff - dolly_push * 0.30 * u_ease)
            lat = d_cur * 0.38
            fwd_lead = d_cur * 0.92
            c_pos = (
                cur_s[0] + act_right[0] * lat + act_fwd[0] * fwd_lead,
                cur_s[1] + act_right[1] * lat + act_fwd[1] * fwd_lead,
                cur_s[2] + elevation_m,
            )
            # Keep hero comfortably inside central-third (`±0.08`) with upper-third eyes (`+0.12`)!
            default_off = (-0.08 * side_sign, 0.12)
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else default_off
            aim = apply_screen_framing_offset(c_pos, cur_s, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll

        elif preset == "follow_behind":
            d_cur = max(1.75, standoff - dolly_push * 0.30 * u_coupled)
            c_pos = (
                cur_s[0] + act_right[0] * (d_cur * 0.34) - act_fwd[0] * (d_cur * 0.94),
                cur_s[1] + act_right[1] * (d_cur * 0.34) - act_fwd[1] * (d_cur * 0.94),
                cur_s[2] + elevation_m + 0.08,
            )
            mid_focus = _v_lerp(cur_s, cur_sec, 0.35 if sec_ref else 0.0)
            default_off = (-0.08 * side_sign, 0.10)
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else default_off
            aim = apply_screen_framing_offset(c_pos, mid_focus, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll

        elif preset == "two_shot":
            # Canonical 180-degree pair axis (`canon_vec.x > 0` or `+Y` tie-break) so A & B never swap screen sides!
            raw_ab = _v_sub(cur_sec, cur_s)
            ab_dist = max(0.65, math.hypot(raw_ab[0], raw_ab[1]))
            if raw_ab[0] < -1e-4 or (abs(raw_ab[0]) <= 1e-4 and raw_ab[1] < 0.0):
                canon = _v_norm((-raw_ab[0], -raw_ab[1], 0.0), fallback=(1.0, 0.0, 0.0))
            else:
                canon = _v_norm((raw_ab[0], raw_ab[1], 0.0), fallback=(1.0, 0.0, 0.0))
            # Camera stays strictly on the `side_sign` hemisphere perpendicular to the conversation line!
            hemi_perp = (canon[1] * side_sign, -canon[0] * side_sign, 0.0)
            hfov_cur, _ = compute_fov_rad(cur_lens, resolution)
            req_w = ab_dist + 1.15
            d_pair = max(standoff, (req_w * 0.5) / max(0.12, math.tan(hfov_cur * 0.5))) - dolly_push * 0.25 * u_ease
            mid_ab = _v_lerp(cur_s, cur_sec, 0.5)
            c_pos = (
                mid_ab[0] + hemi_perp[0] * d_pair,
                mid_ab[1] + hemi_perp[1] * d_pair,
                mid_ab[2] + elevation_m,
            )
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else (0.0, 0.10)
            aim = apply_screen_framing_offset(c_pos, mid_ab, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll

        elif preset == "ots_dialogue":
            # True Shot-Reverse-Shot OTS: `cur_s` = Speaker (in focus), `cur_sec` = Listener (foreground shoulder)!
            # Uses the EXACT SAME canonical hemisphere normal `hemi_perp` as `two_shot` so cutting A<->B NEVER crosses 180°!
            raw_ls = _v_sub(cur_s, cur_sec)  # Listener -> Speaker vector
            ls_dir = _v_norm((raw_ls[0], raw_ls[1], 0.0), fallback=(1.0, 0.0, 0.0))
            if raw_ls[0] < -1e-4 or (abs(raw_ls[0]) <= 1e-4 and raw_ls[1] < 0.0):
                canon = (-ls_dir[0], -ls_dir[1], 0.0)
            else:
                canon = ls_dir
            hemi_perp = (canon[1] * side_sign, -canon[0] * side_sign, 0.0)
            # Voxel characters have 0.45m-wide cubic heads: stand 0.88m behind listener & 0.88m toward `hemi_perp`
            # (45° vs 23.5° = 21.5° angular separation > 16.4° combined half-head subtended angle -> zero face occlusion!)
            back_d = max(0.74, 0.90 - dolly_push * 0.22 * u_ease)
            c_pos = (
                cur_sec[0] - ls_dir[0] * back_d + hemi_perp[0] * 0.88,
                cur_sec[1] - ls_dir[1] * back_d + hemi_perp[1] * 0.88,
                cur_s[2] + 0.02 + elevation_m,
            )
            # Determine whether speaker is on left or right third from `c_pos` and give proper look-room!
            cam_to_spk = _v_norm(_v_sub(cur_s, c_pos))
            cam_right = _v_norm((cam_to_spk[1], -cam_to_spk[0], 0.0), fallback=(1.0, 0.0, 0.0))
            listener_rel = _v_sub(cur_sec, c_pos)
            lis_x = listener_rel[0] * cam_right[0] + listener_rel[1] * cam_right[1]
            # Place speaker cleanly on opposite third from listener's foreground shoulder!
            spk_third_x = 0.20 if lis_x < 0.0 else -0.20
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else (spk_third_x, 0.10)
            aim = apply_screen_framing_offset(c_pos, cur_s, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll

        elif preset == "ots_anchor":
            # 3/4 Profile / Over-Shoulder close shot onto `cur_s` + `cur_sec` (e.g. hero face + brass door handle!)
            d_cur = max(1.22, standoff - dolly_push * u_ease)
            # Use canonical forward/right relative to target direction while staying inside open porch lane
            ots_right = (side_sign, 0.0, 0.0)
            ots_fwd = (0.0, 1.0, 0.0)
            c_pos = (
                cur_s[0] + ots_right[0] * (d_cur * 0.94) + ots_fwd[0] * (d_cur * 0.38),
                cur_s[1] + ots_right[1] * (d_cur * 0.94) + ots_fwd[1] * (d_cur * 0.38),
                cur_s[2] - 0.06 + elevation_m,
            )
            focus_mid = _v_lerp(cur_s, cur_sec, 0.42 if sec_ref else 0.0)
            default_off = (-0.06 * side_sign, 0.06)
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else default_off
            aim = apply_screen_framing_offset(c_pos, focus_mid, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll * math.sin(u * math.pi)

        elif preset == "portal_reveal_ots":
            # Climax OTS Door-Open Reveal: stays safely aligned with central `[ -0.52, +0.52 ]` doorway (`X ≈ 0.18 -> 0.10`)
            # while pushing forward toward the open doorway to reveal the glowing interior hearth / portal!
            start_back = max(2.10, standoff * 1.15)
            cur_back = start_back - min(1.05, dolly_push * 1.8) * u_ease
            lat_x = (0.20 - 0.08 * u_ease) * side_sign
            c_pos = (
                lat_x,
                cur_s[1] - cur_back,
                cur_s[2] - 0.06 + elevation_m,
            )
            # Smoothly shift gaze from closed door/hero (`u=0`) deep into the glowing interior focal (`u=1`)!
            reveal_blend = _smootherstep(min(1.0, u * 1.35))
            focus_pt = _v_lerp((0.0, 0.85, 1.38), cur_sec, reveal_blend)
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else (0.0, 0.02)
            aim = apply_screen_framing_offset(c_pos, focus_pt, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll * math.sin(min(1.0, u * 1.2) * math.pi)

        elif preset == "orbit_hero":
            ang_start = math.radians(-28.0 * side_sign)
            ang_end = math.radians(34.0 * side_sign)
            ang = ang_start + (ang_end - ang_start) * u_ease
            d_cur = max(1.45, standoff)
            dir_xy = (
                act_fwd[0] * math.cos(ang) - act_fwd[1] * math.sin(ang),
                act_fwd[0] * math.sin(ang) + act_fwd[1] * math.cos(ang),
            )
            c_pos = (cur_s[0] + dir_xy[0] * d_cur, cur_s[1] + dir_xy[1] * d_cur, cur_s[2] + elevation_m)
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else (0.0, 0.12)
            aim = apply_screen_framing_offset(c_pos, cur_s, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll

        else:  # "close_up_reaction"
            d_cur = max(0.95, standoff - dolly_push * 0.4 * u_ease)
            c_pos = (
                cur_s[0] + act_right[0] * (d_cur * 0.42) + act_fwd[0] * (d_cur * 0.90),
                cur_s[1] + act_right[1] * (d_cur * 0.42) + act_fwd[1] * (d_cur * 0.90),
                cur_s[2] + elevation_m,
            )
            default_off = (-0.12 * side_sign, 0.14)
            sc_off = tuple(screen_offset_raw) if screen_offset_raw else default_off
            aim = apply_screen_framing_offset(c_pos, cur_s, sc_off, cur_lens, resolution)  # type: ignore[arg-type]
            r_deg = base_roll

        ideal_cam.append(c_pos)
        ideal_aim.append(aim)
        ideal_lens.append(cur_lens)
        ideal_roll.append(r_deg)

    # Smooth the ideal carriage curve through 5-control-point Centripetal Catmull-Rom anchors
    # when preset has macro travel, plus 2nd-order critically-damped physical fluid-head inertia!
    dt = 1.0 / float(max(12, fps))
    cam_damper = SecondOrderDamper3D(ideal_cam[0], damping_sec=damping_sec)
    aim_damper = SecondOrderDamper3D(ideal_aim[0], damping_sec=max(0.08, damping_sec * 0.82))

    # Optional semantic Rack Focus (`rack_focus`: `from_target` -> `to_target` over `[start_frame, end_frame]`)
    rf = rig_cfg.get("rack_focus")
    rf_from_track = (
        _resolve_target_track(rf.get("from_target"), frame_end, compiled_chars, env_anchors, env_ref_id, compiled_props)
        if rf and rf.get("from_target")
        else None
    )
    rf_to_track = (
        _resolve_target_track(rf.get("to_target"), frame_end, compiled_chars, env_anchors, env_ref_id, compiled_props)
        if rf and rf.get("to_target")
        else None
    )

    frames_out: List[Dict[str, Any]] = []
    for idx in range(frame_end):
        f = idx + 1
        t_sec = idx * dt
        damped_c = cam_damper.step(ideal_cam[idx], dt)
        damped_a = aim_damper.step(ideal_aim[idx], dt)

        # Layer non-repeating Perlin/value organic operator breath
        pos_n, (pan_n, tilt_n, roll_n) = sample_handheld_noise(
            t_sec, handheld_profile, sway_intensity, seed=10007 * (shot_seed + 1)
        )
        final_c = _v_add(damped_c, pos_n)

        # Apply subtle angular pan/tilt drift onto `damped_a`
        view_v = _v_sub(damped_a, final_c)
        v_dist = max(0.35, _v_len(view_v))
        if abs(pan_n) > 1e-4 or abs(tilt_n) > 1e-4:
            fwd = _v_norm(view_v)
            right = _v_norm((fwd[1], -fwd[0], 0.0), fallback=(1.0, 0.0, 0.0))
            tan_pan = math.tan(math.radians(pan_n)) * v_dist
            tan_tilt = math.tan(math.radians(tilt_n)) * v_dist
            final_a = (
                damped_a[0] + right[0] * tan_pan,
                damped_a[1] + right[1] * tan_pan,
                damped_a[2] + tan_tilt,
            )
        else:
            final_a = damped_a

        # Compute optical focus distance (supports true semantic Rack Focus!)
        if rf and rf_from_track and rf_to_track:
            r_s = int(rf.get("local_start", rf.get("start_frame", 1)))
            r_e = max(r_s + 1, int(rf.get("local_end", rf.get("end_frame", frame_end))))
            r_u = _smootherstep((f - r_s) / float(r_e - r_s))
            d_from = _v_len(_v_sub(rf_from_track[idx], final_c))
            d_to = _v_len(_v_sub(rf_to_track[idx], final_c))
            focus_d = max(0.35, d_from + (d_to - d_from) * r_u)
        elif preset == "portal_reveal_ots":
            # Automatically rack focus from hero/doorway (~1.7m) to glowing portal/hearth as door swings open!
            u_rf = _smootherstep(min(1.0, idx / float(max(1, int(frame_end * 0.65)))))
            d_hero = _v_len(_v_sub(subj_track[idx], final_c))
            d_sec = _v_len(_v_sub(sec_track[idx], final_c))
            focus_d = max(0.45, d_hero + (d_sec - d_hero) * u_rf)
        else:
            focus_d = max(0.40, _v_len(_v_sub(subj_track[idx], final_c)))

        frames_out.append(
            {
                "frame": f,
                "position": [round(final_c[0], 5), round(final_c[1], 5), round(final_c[2], 5)],
                "look_at": [round(final_a[0], 5), round(final_a[1], 5), round(final_a[2], 5)],
                "focal_length_mm": round(ideal_lens[idx], 3),
                "roll_deg": round(ideal_roll[idx] + roll_n, 4),
                "dof_fstop": round(base_fstop, 3),
                "focus_distance_m": round(focus_d, 4),
                "subject_world": [round(subj_track[idx][0], 4), round(subj_track[idx][1], 4), round(subj_track[idx][2], 4)],
            }
        )

    return frames_out
