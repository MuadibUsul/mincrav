"""Universal Biomechanical Locomotion, Static Friction & Exact Heel-Strike Solver.

Eliminates foot-skating, slow-motion moonwalking, and desynchronized footstep audio across all
generated projects by coupling root translation, surface friction braking, and arc-length gait phase:
1. Enforces physiological speed bounds (`walk_slow` ~1.05 m/s, `walk` ~1.38 m/s, `run` ~3.15 m/s).
   If a shot provides a long duration for a short walk, the character walks at natural human speed,
   brakes according to ground friction `mu_s`, plants both feet, and holds alive idle for the remainder.
2. Integrates instantaneous speed `v(f)` into exact arc-length gait phase `phi(f) = s(f) / S_cycle`,
   where `S_cycle = 4 * L_leg * sin(theta_max)` (`L_leg = 0.675m` for `voxel_humanoid_v1`).
3. Uses asymmetric LINEAR stance sweeps (zero world-space foot velocity while planted) + arched
   swing clearance + weight-acceptance knee flex + Newton-inertia braking torso pitch.
4. Emits frame-exact Left/Right heel-strike contact events for automatic surface-matched foley.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

VOXEL_LEG_LENGTH_M = 12.0 * (1.80 / 32.0)  # 0.675m hip-to-sole height


@dataclass(frozen=True)
class GaitProfile:
    clip_id: str
    natural_speed_m_s: float
    min_speed_m_s: float
    max_speed_m_s: float
    thigh_deg: float
    swing_knee_deg: float
    stance_knee_cushion_deg: float
    arm_swing_ratio: float
    torso_lean_deg: float
    pelvis_bounce_m: float
    direction_sign: float = 1.0  # +1 forward, -1 backward (`step_back`)


@dataclass(frozen=True)
class SurfaceProfile:
    surface_id: str
    mu_static: float
    accel_m_s2: float
    brake_decel_m_s2: float
    brake_slide_m: float
    footstep_sfx: str
    base_volume: float


GAIT_PROFILES: Dict[str, GaitProfile] = {
    "walk_slow": GaitProfile(
        clip_id="walk_slow",
        natural_speed_m_s=1.04,
        min_speed_m_s=0.82,
        max_speed_m_s=1.22,
        thigh_deg=24.0,
        swing_knee_deg=34.0,
        stance_knee_cushion_deg=12.0,
        arm_swing_ratio=0.68,
        torso_lean_deg=-3.5,
        pelvis_bounce_m=0.018,
    ),
    "walk": GaitProfile(
        clip_id="walk",
        natural_speed_m_s=1.38,
        min_speed_m_s=1.08,
        max_speed_m_s=1.72,
        thigh_deg=31.0,
        swing_knee_deg=42.0,
        stance_knee_cushion_deg=15.0,
        arm_swing_ratio=0.75,
        torso_lean_deg=-5.0,
        pelvis_bounce_m=0.024,
    ),
    "run": GaitProfile(
        clip_id="run",
        natural_speed_m_s=3.15,
        min_speed_m_s=2.30,
        max_speed_m_s=4.40,
        thigh_deg=49.0,
        swing_knee_deg=64.0,
        stance_knee_cushion_deg=22.0,
        arm_swing_ratio=0.92,
        torso_lean_deg=-14.0,
        pelvis_bounce_m=0.044,
    ),
    "crouch_walk": GaitProfile(
        clip_id="crouch_walk",
        natural_speed_m_s=0.74,
        min_speed_m_s=0.52,
        max_speed_m_s=0.95,
        thigh_deg=20.0,
        swing_knee_deg=52.0,
        stance_knee_cushion_deg=46.0,
        arm_swing_ratio=0.45,
        torso_lean_deg=-22.0,
        pelvis_bounce_m=0.012,
    ),
    "step_back": GaitProfile(
        clip_id="step_back",
        natural_speed_m_s=0.78,
        min_speed_m_s=0.55,
        max_speed_m_s=1.05,
        thigh_deg=20.0,
        swing_knee_deg=28.0,
        stance_knee_cushion_deg=10.0,
        arm_swing_ratio=0.50,
        torso_lean_deg=4.0,
        pelvis_bounce_m=0.012,
        direction_sign=-1.0,
    ),
}

SURFACE_PROFILES: Dict[str, SurfaceProfile] = {
    "wet_stone": SurfaceProfile(
        surface_id="wet_stone",
        mu_static=0.62,
        accel_m_s2=2.6,
        brake_decel_m_s2=2.45,
        brake_slide_m=0.016,
        footstep_sfx="footstep_stone_wet.wav",
        base_volume=0.62,
    ),
    "snow": SurfaceProfile(
        surface_id="snow",
        mu_static=0.42,
        accel_m_s2=2.0,
        brake_decel_m_s2=1.75,
        brake_slide_m=0.042,
        footstep_sfx="footstep_snow.wav",
        base_volume=0.66,
    ),
    "wood": SurfaceProfile(
        surface_id="wood",
        mu_static=0.80,
        accel_m_s2=3.1,
        brake_decel_m_s2=3.20,
        brake_slide_m=0.005,
        footstep_sfx="footstep_wood.wav",
        base_volume=0.60,
    ),
    "grass": SurfaceProfile(
        surface_id="grass",
        mu_static=0.72,
        accel_m_s2=2.8,
        brake_decel_m_s2=2.85,
        brake_slide_m=0.010,
        footstep_sfx="footstep_grass.wav",
        base_volume=0.55,
    ),
    "stone": SurfaceProfile(
        surface_id="stone",
        mu_static=0.84,
        accel_m_s2=3.2,
        brake_decel_m_s2=3.40,
        brake_slide_m=0.004,
        footstep_sfx="footstep_stone.wav",
        base_volume=0.64,
    ),
}


@dataclass
class ContactStepEvent:
    local_frame: int
    foot: str  # "L" | "R"
    sfx_target: str
    volume: float
    surface: str


@dataclass
class LocomotionSolution:
    clip_id: str
    surface: str
    distance_m: float
    cruise_speed_m_s: float
    stride_cycle_m: float
    start_frame: int
    arrival_frame: int
    end_frame: int
    root_positions: List[Tuple[int, float, float, float]]  # (local_frame, x, y, z)
    bone_rot_curves: Dict[str, Dict[int, List[Tuple[int, float]]]]  # bone -> axis -> [(f, deg)]
    bone_loc_curves: Dict[str, Dict[int, List[Tuple[int, float]]]]  # bone -> axis -> [(f, meters)]
    contact_events: List[ContactStepEvent] = field(default_factory=list)
    yaw_curve: List[Tuple[int, float]] = field(default_factory=list)

    def to_manifest_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "clip_id": self.clip_id,
            "surface": self.surface,
            "distance_m": round(self.distance_m, 4),
            "cruise_speed_m_s": round(self.cruise_speed_m_s, 4),
            "stride_cycle_m": round(self.stride_cycle_m, 4),
            "start_frame": self.start_frame,
            "arrival_frame": self.arrival_frame,
            "end_frame": self.end_frame,
            "root_positions": [[f, round(x, 5), round(y, 5), round(z, 5)] for f, x, y, z in self.root_positions],
            "bone_rot_curves": {
                b: {str(ax): [[f, round(val, 3)] for f, val in pts] for ax, pts in axes.items()}
                for b, axes in self.bone_rot_curves.items()
            },
            "bone_loc_curves": {
                b: {str(ax): [[f, round(val, 5)] for f, val in pts] for ax, pts in axes.items()}
                for b, axes in self.bone_loc_curves.items()
            },
            "contact_events": [asdict(ev) for ev in self.contact_events],
        }
        if self.yaw_curve:
            out["yaw_curve"] = [[f, round(y, 3)] for f, y in self.yaw_curve]
        return out


def infer_surface_type(env_asset_id: str, env_tags: List[str], weather: str) -> str:
    low_id = env_asset_id.lower()
    tag_set = {t.lower() for t in env_tags}
    if weather == "snow" or "snow" in low_id or "snow" in tag_set or "winter" in tag_set:
        return "snow"
    if any(k in low_id for k in ("library", "bridge", "harbor", "dock")):
        return "wood"
    if "forest_clearing" in low_id:
        return "grass"
    if weather == "rain":
        return "wet_stone"
    return "stone"


def _eval_leg_at_phase(
    u: float,
    thigh_amp: float,
    swing_knee: float,
    stance_cushion: float,
    speed_ratio: float,
    crouch_base_knee: float = 0.0,
) -> Tuple[float, float]:
    """Compute `(thigh_deg, shin_deg)` for normalized cycle phase `u in [0, 1)`.

    - `u in [0.00, 0.54]`: STANCE PHASE (foot planted on ground with static friction!).
      Thigh sweeps LINEARLY from `+thigh_amp` (heel strike) to `-0.88 * thigh_amp` (toe-off),
      matching constant body forward speed so world-space foot velocity is 0!
      Knee absorbs impact (`stance_cushion`) right after heel strike (`u ~ 0.14`).
    - `u in (0.54, 1.00)`: SWING PHASE (foot lifted clear of ground).
      Thigh swings smoothly back to `+thigh_amp`, while knee bends up (`swing_knee`) at `u ~ 0.76`.
    """
    stance_frac = 0.54
    eff_thigh = thigh_amp * speed_ratio
    if eff_thigh < 0.4:
        return (0.0, -max(4.0, crouch_base_knee))

    if u <= stance_frac:
        s = u / stance_frac  # 0.0 (heel strike) -> 1.0 (toe off)
        thigh = eff_thigh * (1.0 - 1.88 * s)
        # Weight-acceptance knee cushion bump peaking at s=0.25
        cushion = stance_cushion * speed_ratio * math.sin(min(1.0, s / 0.65) * math.pi) if s < 0.65 else 0.0
        shin = -max(4.0, crouch_base_knee + 4.0 + cushion)
    else:
        w = (u - stance_frac) / (1.0 - stance_frac)  # 0.0 (toe off) -> 1.0 (next heel strike)
        # Smooth cosine swing recovery
        swing_s = 0.5 - 0.5 * math.cos(w * math.pi)
        thigh = eff_thigh * (-0.88 + 1.88 * swing_s)
        lift = swing_knee * speed_ratio * (math.sin(w * math.pi) ** 0.85)
        shin = -max(4.0, crouch_base_knee + 4.0 + lift)
    return (thigh, shin)


def _sample_polyline_3d(
    pts: List[Tuple[float, float, float]],
    seg_cum: List[float],
    dist_s: float,
) -> Tuple[float, float, float, float]:
    """Sample `(x, y, z, yaw_deg)` at arc-length `dist_s` along 3D waypoint polyline (`+Y` forward)."""
    total = seg_cum[-1]
    if total <= 1e-6 or len(pts) < 2:
        return pts[0][0], pts[0][1], pts[0][2], 0.0
    s_clamped = max(0.0, min(total, dist_s))
    for i in range(len(pts) - 1):
        s0, s1 = seg_cum[i], seg_cum[i + 1]
        if s_clamped <= s1 or i == len(pts) - 2:
            span = max(1e-6, s1 - s0)
            t = max(0.0, min(1.0, (s_clamped - s0) / span))
            ax, ay, az = pts[i]
            bx, by, bz = pts[i + 1]
            sdx, sdy = bx - ax, by - ay
            yaw = math.degrees(math.atan2(-sdx, sdy)) if math.hypot(sdx, sdy) > 1e-4 else 0.0
            return ax + sdx * t, ay + sdy * t, az + (bz - az) * t, yaw
    return pts[-1][0], pts[-1][1], pts[-1][2], 0.0


def solve_locomotion_trajectory(
    start_pos: Tuple[float, float, float],
    end_pos: Optional[Tuple[float, float, float]],
    local_start: int,
    local_end: int,
    shot_frame_end: int,
    fps: int = 24,
    clip_id: str = "walk",
    surface: str = "wet_stone",
    leg_length_m: float = VOXEL_LEG_LENGTH_M,
    nav_waypoints: Optional[List[Tuple[float, float, float]]] = None,
) -> Optional[LocomotionSolution]:
    """Solve physically synchronized root curve, anti-slip leg curves, braking friction & contact frames."""
    if end_pos is None or clip_id not in GAIT_PROFILES:
        return None

    use_polyline = bool(nav_waypoints and len(nav_waypoints) >= 2)
    poly_pts: List[Tuple[float, float, float]] = []
    poly_cum: List[float] = [0.0]
    if use_polyline and nav_waypoints is not None:
        poly_pts = [(float(p[0]), float(p[1]), float(p[2])) for p in nav_waypoints]
        acc_d = 0.0
        for idx_p in range(len(poly_pts) - 1):
            acc_d += math.dist(poly_pts[idx_p], poly_pts[idx_p + 1])
            poly_cum.append(acc_d)
        total_dist = acc_d
    else:
        dx = float(end_pos[0] - start_pos[0])
        dy = float(end_pos[1] - start_pos[1])
        dz = float(end_pos[2] - start_pos[2])
        total_dist = math.sqrt(dx * dx + dy * dy + dz * dz)

    dx = float(end_pos[0] - start_pos[0])
    dy = float(end_pos[1] - start_pos[1])
    dz = float(end_pos[2] - start_pos[2])
    if total_dist < 0.03 or local_end <= local_start:
        return None

    gait = GAIT_PROFILES[clip_id]
    surf = SURFACE_PROFILES.get(surface, SURFACE_PROFILES["stone"])
    dt = 1.0 / float(max(12, fps))

    # Exact 2-step cycle stride distance `4 * L * sin(theta)` so planted foot never slips!
    stride_cycle_m = max(0.35, 4.0 * leg_length_m * math.sin(math.radians(gait.thigh_deg)))

    avail_frames = max(2, local_end - local_start)
    avail_sec = avail_frames * dt
    raw_speed = total_dist / avail_sec

    # Clamp to human physiological gait speed: if shot gives 6s for a 1.6m walk, walk naturally & arrive early!
    target_cruise = max(gait.min_speed_m_s, min(gait.max_speed_m_s, raw_speed))
    if raw_speed < gait.min_speed_m_s:
        target_cruise = gait.natural_speed_m_s

    t_accel = target_cruise / surf.accel_m_s2
    t_brake = target_cruise / surf.brake_decel_m_s2
    d_ramp = 0.5 * target_cruise * (t_accel + t_brake)

    if d_ramp >= total_dist:
        # Short step: triangular velocity profile peaking below `target_cruise`
        scale_v = math.sqrt(total_dist / max(1e-4, d_ramp))
        v_peak = target_cruise * scale_v
        t_accel = v_peak / surf.accel_m_s2
        t_brake = v_peak / surf.brake_decel_m_s2
        t_cruise = 0.0
    else:
        v_peak = target_cruise
        t_cruise = (total_dist - d_ramp) / v_peak

    total_move_sec = min(avail_sec, t_accel + t_cruise + t_brake)
    move_frames = max(4, min(avail_frames, int(round(total_move_sec * fps))))
    arrival_frame = local_start + move_frames

    # Sample instantaneous velocity `v[k]` across `local_start .. arrival_frame`, then normalize exact integral = `total_dist`
    raw_v: List[float] = []
    phase_tags: List[str] = []  # "accel" | "cruise" | "brake" | "stopped"
    for f in range(1, shot_frame_end + 1):
        if f < local_start or f >= arrival_frame:
            raw_v.append(0.0)
            phase_tags.append("stopped")
            continue
        t_rel = (f - local_start) * dt
        t_total = move_frames * dt
        ta = min(t_accel, t_total * 0.42)
        tb = min(t_brake, t_total * 0.48)
        tc = max(0.0, t_total - ta - tb)
        if t_rel < ta and ta > 1e-4:
            # Smooth ease-in acceleration
            r = t_rel / ta
            raw_v.append(v_peak * (r * (2.0 - r)))
            phase_tags.append("accel")
        elif t_rel < ta + tc:
            raw_v.append(v_peak)
            phase_tags.append("cruise")
        else:
            # Friction-governed braking decay
            rem = max(0.0, (t_total - t_rel) / max(1e-4, tb))
            raw_v.append(v_peak * (rem ** 1.15))
            phase_tags.append("brake")

    raw_sum = sum(raw_v) * dt
    norm_factor = (total_dist / raw_sum) if raw_sum > 1e-6 else 0.0
    vels = [v * norm_factor for v in raw_v]
    actual_cruise = max(vels) if vels else v_peak

    # Integrate exact arc-length `s(f)` and gait phase `phi(f)`
    root_positions: List[Tuple[int, float, float, float]] = []
    rot_curves: Dict[str, Dict[int, List[Tuple[int, float]]]] = {
        "leg_l": {0: []},
        "shin_l": {0: []},
        "leg_r": {0: []},
        "shin_r": {0: []},
        "arm_l": {0: [], 2: []},
        "forearm_l": {0: []},
        "arm_r": {0: [], 2: []},
        "forearm_r": {0: []},
        "torso": {0: [], 1: []},
        "pelvis": {1: []},
        "head": {0: [], 1: []},
    }
    loc_curves: Dict[str, Dict[int, List[Tuple[int, float]]]] = {"pelvis": {1: [], 2: []}}
    contacts: List[ContactStepEvent] = []

    cum_s = 0.0
    phi = 0.08  # Start slightly into left-leg lead so Frame 1 immediately initiates natural step
    prev_u_l = phi % 1.0
    prev_u_r = (phi + 0.5) % 1.0
    crouch_knee = 38.0 if clip_id == "crouch_walk" else 0.0
    yaw_curve: List[Tuple[int, float]] = []
    prev_rz = float(poly_pts[0][2] if use_polyline else start_pos[2])
    smoothed_yaw: Optional[float] = None

    for idx_f, f in enumerate(range(1, shot_frame_end + 1)):
        v_cur = vels[idx_f]
        ds = v_cur * dt
        cum_s = min(total_dist, cum_s + ds)
        progress = cum_s / total_dist

        if use_polyline:
            rx, ry, rz, cur_yaw = _sample_polyline_3d(poly_pts, poly_cum, cum_s)
            if smoothed_yaw is None:
                smoothed_yaw = cur_yaw
            else:
                # Shortest-angle smooth yaw follow during obstacle turns
                diff_y = ((cur_yaw - smoothed_yaw + 180.0) % 360.0) - 180.0
                smoothed_yaw = smoothed_yaw + diff_y * 0.28
            yaw_curve.append((f, smoothed_yaw))
        else:
            rx = float(start_pos[0]) + dx * progress
            ry = float(start_pos[1]) + dy * progress
            rz = float(start_pos[2]) + dz * progress
        dz_frame = rz - prev_rz
        prev_rz = rz
        root_positions.append((f, rx, ry, rz))

        # Advance gait phase strictly by physical distance `ds / stride_cycle_m`
        phi += (ds / stride_cycle_m) * gait.direction_sign
        u_l = phi % 1.0
        u_r = (phi + 0.5) % 1.0

        speed_ratio = min(1.20, (v_cur / max(0.35, gait.natural_speed_m_s)) ** 0.72) if v_cur > 0.02 else 0.0

        # Detect exact Left / Right Heel-Strike contact frames (`u` wrapping across 0.0!)
        if v_cur > 0.18 and f > local_start + 1:
            if gait.direction_sign > 0 and u_l < prev_u_l:
                vol = round(min(0.92, surf.base_volume * (0.85 + 0.25 * speed_ratio)), 3)
                contacts.append(ContactStepEvent(f, "L", surf.footstep_sfx, vol, surf.surface_id))
            if gait.direction_sign > 0 and u_r < prev_u_r:
                vol = round(min(0.92, surf.base_volume * (0.80 + 0.25 * speed_ratio)), 3)
                contacts.append(ContactStepEvent(f, "R", surf.footstep_sfx, vol, surf.surface_id))
        prev_u_l, prev_u_r = u_l, u_r

        stair_climb_boost = min(22.0, max(0.0, dz_frame / 0.035) * 20.0) if use_polyline and dz_frame > 0.004 else 0.0
        leg_l_deg, shin_l_deg = _eval_leg_at_phase(
            u_l, gait.thigh_deg + stair_climb_boost * 0.45, gait.swing_knee_deg + stair_climb_boost, gait.stance_knee_cushion_deg, speed_ratio, crouch_knee
        )
        leg_r_deg, shin_r_deg = _eval_leg_at_phase(
            u_r, gait.thigh_deg + stair_climb_boost * 0.45, gait.swing_knee_deg + stair_climb_boost, gait.stance_knee_cushion_deg, speed_ratio, crouch_knee
        )

        # Braking inertia & surface friction micro-slide settle right around `arrival_frame`
        brake_settle_pitch = 0.0
        brake_pelvis_dip = 0.0
        brake_slide_y = 0.0
        frames_since_stop = f - arrival_frame
        if phase_tags[idx_f] == "brake":
            brake_settle_pitch = -4.2 * (1.0 - speed_ratio)
            brake_pelvis_dip = -0.014 * (1.0 - speed_ratio)
        elif 0 <= frames_since_stop <= 10 and arrival_frame < shot_frame_end:
            # Post-stop static friction settle: slight forward hip cushion & recovery
            decay = math.exp(-frames_since_stop * 0.35) * math.sin((frames_since_stop / 10.0) * math.pi)
            brake_settle_pitch = -3.5 * decay
            brake_pelvis_dip = -0.018 * decay
            brake_slide_y = surf.brake_slide_m * (1.0 - math.exp(-frames_since_stop * 0.5))

        # Double-frequency vertical hip vaulting (peaks twice per stride cycle at mid-stance!)
        vault_z = gait.pelvis_bounce_m * speed_ratio * abs(math.sin(phi * 2.0 * math.pi)) + brake_pelvis_dip
        arm_l_swing = -leg_l_deg * gait.arm_swing_ratio
        arm_r_swing = -leg_r_deg * gait.arm_swing_ratio

        rot_curves["leg_l"][0].append((f, leg_l_deg))
        rot_curves["shin_l"][0].append((f, shin_l_deg))
        rot_curves["leg_r"][0].append((f, leg_r_deg))
        rot_curves["shin_r"][0].append((f, shin_r_deg))

        rot_curves["arm_l"][0].append((f, arm_l_swing))
        rot_curves["arm_l"][2].append((f, 4.5))
        rot_curves["forearm_l"][0].append((f, 14.0 + max(0.0, arm_l_swing * 0.48)))
        rot_curves["arm_r"][0].append((f, arm_r_swing))
        rot_curves["arm_r"][2].append((f, -4.5))
        rot_curves["forearm_r"][0].append((f, 14.0 + max(0.0, arm_r_swing * 0.48)))

        chest_yaw = -5.5 * speed_ratio * math.sin(phi * 2.0 * math.pi)
        rot_curves["pelvis"][1].append((f, -chest_yaw * 0.65))
        rot_curves["torso"][0].append((f, gait.torso_lean_deg * speed_ratio + brake_settle_pitch))
        rot_curves["torso"][1].append((f, chest_yaw))
        rot_curves["head"][0].append((f, -gait.torso_lean_deg * 0.45 * speed_ratio))
        rot_curves["head"][1].append((f, -chest_yaw * 0.55))

        loc_curves["pelvis"][1].append((f, brake_slide_y))
        loc_curves["pelvis"][2].append((f, vault_z))

    # Add final planting footstep right at `arrival_frame` if character came to a stop mid-shot
    if arrival_frame < shot_frame_end and (not contacts or abs(contacts[-1].local_frame - arrival_frame) >= 5):
        contacts.append(
            ContactStepEvent(
                local_frame=arrival_frame,
                foot="R" if len(contacts) % 2 == 1 else "L",
                sfx_target=surf.footstep_sfx,
                volume=round(surf.base_volume * 0.78, 3),
                surface=surf.surface_id,
            )
        )

    return LocomotionSolution(
        clip_id=clip_id,
        surface=surf.surface_id,
        distance_m=total_dist,
        cruise_speed_m_s=actual_cruise,
        stride_cycle_m=stride_cycle_m,
        start_frame=local_start,
        arrival_frame=arrival_frame,
        end_frame=shot_frame_end,
        root_positions=root_positions,
        bone_rot_curves=rot_curves,
        bone_loc_curves=loc_curves,
        contact_events=contacts,
        yaw_curve=yaw_curve,
    )
