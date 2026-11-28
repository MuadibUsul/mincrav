"""Layer 4: 2nd-Order Spring-Damper Secondary Physics (`F = -k*x - c*v`) for Voxel Rigs.

Injects genuine physical mass, momentum lag, and organic micro-settle onto wrists, heavy weapons,
shields, head/neck stabilization, and quadruped tails/manes using unconditionally stable
sub-stepped semi-implicit Euler integration at `96 Hz` (`4` sub-steps per `24fps` frame).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class SpringBoneProfile:
    freq_hz: float       # Natural oscillation frequency (lower = heavier inertia)
    zeta: float          # Damping ratio (<1.0 = under-damped overshoot & settle; 1.0 = critical)
    inertia_gain: float  # Coupling gain from parent/self angular velocity change
    max_deg: float       # Anatomical clamp to prevent extreme twisting


SPRING_PROFILES: Dict[str, SpringBoneProfile] = {
    "light_limb": SpringBoneProfile(freq_hz=3.4, zeta=0.58, inertia_gain=0.22, max_deg=18.0),
    "heavy_weapon": SpringBoneProfile(freq_hz=2.35, zeta=0.44, inertia_gain=0.36, max_deg=26.0),
    "heavy_shield": SpringBoneProfile(freq_hz=2.8, zeta=0.50, inertia_gain=0.28, max_deg=20.0),
    "head_stabilize": SpringBoneProfile(freq_hz=3.1, zeta=0.65, inertia_gain=0.18, max_deg=12.0),
    "torso_armor": SpringBoneProfile(freq_hz=3.8, zeta=0.62, inertia_gain=0.14, max_deg=10.0),
    "mount_tail": SpringBoneProfile(freq_hz=2.1, zeta=0.36, inertia_gain=0.48, max_deg=34.0),
    "hero_cape": SpringBoneProfile(freq_hz=1.85, zeta=0.42, inertia_gain=0.42, max_deg=48.0),
    "cat_ear": SpringBoneProfile(freq_hz=4.2, zeta=0.38, inertia_gain=0.32, max_deg=22.0),
    "cat_tail": SpringBoneProfile(freq_hz=2.0, zeta=0.32, inertia_gain=0.52, max_deg=38.0),
    "hair_strand": SpringBoneProfile(freq_hz=3.6, zeta=0.36, inertia_gain=0.34, max_deg=28.0),
    "long_hair": SpringBoneProfile(freq_hz=2.25, zeta=0.34, inertia_gain=0.44, max_deg=36.0),
    "anime_skirt": SpringBoneProfile(freq_hz=2.55, zeta=0.46, inertia_gain=0.36, max_deg=30.0),
    "scarf_ribbon": SpringBoneProfile(freq_hz=1.95, zeta=0.30, inertia_gain=0.50, max_deg=45.0),
    "coat_tail": SpringBoneProfile(freq_hz=2.10, zeta=0.40, inertia_gain=0.40, max_deg=38.0),
}


def build_mass_spring_profile(mass_kg: float, is_shield: bool = False) -> SpringBoneProfile:
    """Compute continuous 2nd-order SpringBoneProfile from held tool/weapon physical mass (kg).

    - Featherweight (`0.22kg` bottle/key): `freq_hz = 4.18 Hz` (`zeta = 0.66`, crisp finger/wrist control)
    - Balanced 1H (`1.45kg` sword): `freq_hz = 3.12 Hz` (`zeta = 0.52`, responsive blade snap)
    - Heavy 2H (`4.40kg` greatsword): `freq_hz = 2.24 Hz` (`zeta = 0.40`, weighty momentum follow-through!)
    - Tower Shield (`7.80kg`): `freq_hz = 1.82 Hz` (`zeta = 0.54`, planted heavy inertia)
    """
    m = max(0.0, float(mass_kg))
    freq = max(1.55, min(4.55, 4.55 * ((1.0 + m) ** -0.42)))
    if is_shield:
        zeta = max(0.46, min(0.68, 0.64 - 0.015 * m))
        gain = max(0.18, min(0.38, 0.18 + 0.022 * m))
        max_d = 20.0
    else:
        zeta = max(0.36, min(0.68, 0.68 - 0.062 * min(4.5, m)))
        gain = max(0.15, min(0.46, 0.15 + 0.055 * min(5.5, m)))
        max_d = max(14.0, min(30.0, 15.0 + 2.5 * min(6.0, m)))
    return SpringBoneProfile(
        freq_hz=round(freq, 3),
        zeta=round(zeta, 3),
        inertia_gain=round(gain, 3),
        max_deg=round(max_d, 2),
    )


def simulate_spring_overlay_1d(
    driver_deg: Sequence[float],
    fps: int = 24,
    profile: SpringBoneProfile = SPRING_PROFILES["light_limb"],
    root_accel_driver: Sequence[float] | None = None,
) -> List[float]:
    """Compute additive secondary spring-damper rotation offset (deg) from a primary motion curve.

    Uses a 2nd-order harmonic oscillator driven by angular impulse (`-inertia_gain * d2_theta/dt2`)
    so sudden starts lag smoothly behind and sudden stops/impacts overshoot and settle organically!
    """
    n = len(driver_deg)
    if n < 3:
        return [0.0] * n

    dt_frame = 1.0 / float(max(12, fps))
    substeps = 4
    dt = dt_frame / float(substeps)
    omega = 2.0 * 3.141592653589793 * profile.freq_hz
    k = omega * omega
    c = 2.0 * profile.zeta * omega

    # Compute finite-difference angular velocity & clamped angular acceleration impulse
    vel_driver = [0.0] * n
    for i in range(1, n):
        vel_driver[i] = (float(driver_deg[i]) - float(driver_deg[i - 1])) / dt_frame

    acc_driver = [0.0] * n
    for i in range(1, n):
        raw_acc = (vel_driver[i] - vel_driver[i - 1]) / dt_frame
        # Clamp extreme single-frame stepped cuts so spring rings realistically without exploding
        acc_driver[i] = max(-2400.0, min(2400.0, raw_acc))

    x = 0.0
    v = 0.0
    out: List[float] = []
    for i in range(n):
        ext_force = -profile.inertia_gain * acc_driver[i]
        if root_accel_driver is not None and i < len(root_accel_driver):
            ext_force += float(root_accel_driver[i])
        for _ in range(substeps):
            a = ext_force - k * x - c * v
            v += a * dt
            x += v * dt
        x_clamped = max(-profile.max_deg, min(profile.max_deg, x))
        out.append(round(x_clamped, 4))
    return out


def apply_character_secondary_springs(
    bone_rot: Dict[str, Dict[int, List[float]]],
    root_positions: Sequence[Sequence[float]],
    fps: int = 24,
    has_heavy_right_weapon: bool = False,
    has_left_shield: bool = False,
    right_tool_mass_kg: float | None = None,
    left_tool_mass_kg: float | None = None,
) -> None:
    """In-place layer 2nd-order spring inertia onto forearms, head, neck, torso & mount tail."""
    n = len(root_positions)
    if n < 4:
        return

    dt_f = 1.0 / float(max(12, fps))
    # Forward/vertical root linear acceleration impulse -> pitches head/torso/arms on sudden starts & stops!
    lin_pitch_impulse = [0.0] * n
    for i in range(2, n):
        vy1 = (float(root_positions[i][2]) - float(root_positions[i - 1][2])) / dt_f
        vy0 = (float(root_positions[i - 1][2]) - float(root_positions[i - 2][2])) / dt_f
        ay = max(-18.0, min(18.0, (vy1 - vy0) / dt_f))
        lin_pitch_impulse[i] = -ay * 14.0

    if right_tool_mass_kg is not None and right_tool_mass_kg > 0.0:
        r_prof = build_mass_spring_profile(right_tool_mass_kg, is_shield=False)
    else:
        r_prof = SPRING_PROFILES["heavy_weapon"] if has_heavy_right_weapon else SPRING_PROFILES["light_limb"]

    if left_tool_mass_kg is not None and left_tool_mass_kg > 0.0:
        l_prof = build_mass_spring_profile(left_tool_mass_kg, is_shield=has_left_shield)
    else:
        l_prof = SPRING_PROFILES["heavy_shield"] if has_left_shield else SPRING_PROFILES["light_limb"]

    targets = [
        ("forearm_r", 0, "arm_r", 0, r_prof, 1.0),
        ("arm_r", 2, "arm_r", 0, r_prof, 0.35),
        ("forearm_l", 0, "arm_l", 0, l_prof, 1.0),
        ("head", 0, "torso", 0, SPRING_PROFILES["head_stabilize"], 0.85),
        ("head", 1, "torso", 1, SPRING_PROFILES["head_stabilize"], 0.75),
        ("neck", 0, "torso", 0, SPRING_PROFILES["torso_armor"], 0.65),
        ("tail", 0, "pelvis", 0, SPRING_PROFILES["mount_tail"], 1.25),
    ]

    for target_bone, target_ax, driver_bone, driver_ax, prof, scale in targets:
        drv = (bone_rot.get(driver_bone) or {}).get(driver_ax)
        if not drv or len(drv) != n:
            drv = (bone_rot.get(target_bone) or {}).get(target_ax)
        if not drv or len(drv) != n:
            continue
        use_lin = lin_pitch_impulse if target_ax == 0 and target_bone in ("head", "neck", "forearm_r", "tail") else None
        delta = simulate_spring_overlay_1d(drv, fps=fps, profile=prof, root_accel_driver=use_lin)
        dst_axes = bone_rot.setdefault(target_bone, {})
        if target_ax not in dst_axes or len(dst_axes[target_ax]) != n:
            dst_axes[target_ax] = [0.0] * n
        dst_axes[target_ax] = [round(dst_axes[target_ax][i] + delta[i] * scale, 4) for i in range(n)]

    # 3-Bone Heroic Spring Cloak (`cape_01 -> cape_02 -> cape_03`):
    # Note: on `cape_01..03` (`roll_z=(0,1,0)`, downward `-Z`), `-X` rotation (`negative deg` on axis 0)
    # swings the cloak BACKWARD (`-Y`) away from the hero's heels so it never clips into the legs!
    horiz_speed = [0.0] * n
    for i in range(1, n):
        dx = float(root_positions[i][0]) - float(root_positions[i - 1][0])
        dy = float(root_positions[i][1]) - float(root_positions[i - 1][1])
        horiz_speed[i] = min(8.0, ((dx * dx + dy * dy) ** 0.5) / dt_f)

    torso_pitch = (bone_rot.get("torso") or {}).get(0, [0.0] * n)
    torso_yaw = (bone_rot.get("torso") or {}).get(1, [0.0] * n)
    cape_spring = simulate_spring_overlay_1d(torso_pitch, fps=fps, profile=SPRING_PROFILES["hero_cape"])

    import math
    for c_idx, c_bone in enumerate(("cape_01", "cape_02", "cape_03")):
        lag = c_idx * 2
        amp_scale = (0.55, 0.85, 1.15)[c_idx]
        c_rot = bone_rot.setdefault(c_bone, {})
        cx_arr = [0.0] * n
        cz_arr = [0.0] * n
        for i in range(n):
            i_lag = max(0, i - lag)
            t_s = i / float(max(12, fps))
            spd = horiz_speed[i_lag]
            # Base backward rest drape (`-8..-14 deg`) + aerodynamic sprint billow (`up to -42 deg`) + travelling wind wave!
            wind_wave = (3.8 + 2.2 * c_idx) * math.sin(t_s * 3.4 - c_idx * 0.85)
            drag_billow = -min(38.0, spd * 9.5) * amp_scale
            spring_term = cape_spring[i_lag] * 0.45 * amp_scale
            # Clamp strictly `<= -4.0 deg` so cloak ALWAYS stays behind back (`-Y`) and never penetrates legs!
            cx_arr[i] = round(min(-4.0, -9.0 * amp_scale + drag_billow - abs(wind_wave) + spring_term), 3)
            yaw_whip = (torso_yaw[i_lag] if i_lag < len(torso_yaw) else 0.0) * 0.28 * amp_scale
            cz_arr[i] = round(yaw_whip + 3.2 * amp_scale * math.cos(t_s * 2.7 - c_idx * 0.7), 3)
        c_rot[0] = cx_arr
        c_rot[2] = cz_arr

    # NPR Cat Ears (`ear_l`, `ear_r`) & 3-Segment Flexible Tail (`tail_1 -> tail_2 -> tail_3`)
    head_pitch = (bone_rot.get("head") or {}).get(0, [0.0] * n)
    head_yaw = (bone_rot.get("head") or {}).get(1, [0.0] * n)
    ear_spring_x = simulate_spring_overlay_1d(head_pitch, fps=fps, profile=SPRING_PROFILES["cat_ear"], root_accel_driver=lin_pitch_impulse)
    ear_spring_y = simulate_spring_overlay_1d(head_yaw, fps=fps, profile=SPRING_PROFILES["cat_ear"])
    for e_bone, e_sgn in (("ear_l", -1.0), ("ear_r", 1.0)):
        e_rot = bone_rot.setdefault(e_bone, {})
        ex_arr = e_rot.setdefault(0, [0.0] * n)
        ez_arr = e_rot.setdefault(2, [0.0] * n)
        for i in range(n):
            ex_arr[i] = round(ex_arr[i] + ear_spring_x[i] * 0.55, 3)
            ez_arr[i] = round(ez_arr[i] + e_sgn * ear_spring_y[i] * 0.30, 3)

    pelvis_yaw = (bone_rot.get("pelvis") or {}).get(1, [0.0] * n)
    tail_spring_x = simulate_spring_overlay_1d(torso_pitch, fps=fps, profile=SPRING_PROFILES["cat_tail"], root_accel_driver=lin_pitch_impulse)
    tail_spring_z = simulate_spring_overlay_1d(pelvis_yaw, fps=fps, profile=SPRING_PROFILES["cat_tail"])
    for t_idx, t_bone in enumerate(("tail_1", "tail_2", "tail_3")):
        lag = t_idx * 2
        amp_scale = (0.55, 0.90, 1.25)[t_idx]
        t_rot = bone_rot.setdefault(t_bone, {})
        tx_arr = t_rot.setdefault(0, [0.0] * n)
        tz_arr = t_rot.setdefault(2, [0.0] * n)
        for i in range(n):
            i_lag = max(0, i - lag)
            t_s = i / float(max(12, fps))
            spd = horiz_speed[i_lag]
            idle_sway_x = (3.5 + 2.0 * t_idx) * math.sin(t_s * 2.8 - t_idx * 0.7)
            idle_sway_z = (5.0 + 3.0 * t_idx) * math.cos(t_s * 2.1 - t_idx * 0.8)
            tx_arr[i] = round(tx_arr[i] + idle_sway_x + tail_spring_x[i_lag] * 0.55 * amp_scale - min(18.0, spd * 4.5) * amp_scale, 3)
            tz_arr[i] = round(tz_arr[i] + idle_sway_z + tail_spring_z[i_lag] * 0.65 * amp_scale, 3)
