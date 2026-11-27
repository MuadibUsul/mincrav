"""Universal Terminal-Velocity Weather Physics & Hinged Rigid-Body Stiction/Damping Solver.

Designed as reusable infrastructure for ALL environments (built-in `.blend` sets and imported
Minecraft `.mca` / Mineways worlds):
1. Weather (`rain`, `snow`, `embers`) uses true terminal velocities (`8.8 m/s` rain, `1.28 m/s` snow,
   `+0.92 m/s` rising embers) with `LINEAR` F-curves + Blender `CYCLES` repeat modifiers so speed is
   100% constant (zero Bezier start/stop braking!) across arbitrary shot durations (1s to 60s+).
2. Hinged interactions (`door_open`, `close_door`) follow a 3-stage physical torque & damping law:
   Latch Stiction Hold -> Hand Impulse Acceleration -> Hinge Friction Exponential Coast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class WeatherPhysicsSpec:
    weather_id: str
    velocity_xyz_m_s: Tuple[float, float, float]
    tile_height_m: float
    particle_count: int
    particle_scale_xyz: Tuple[float, float, float]
    slant_deg_y: float
    albedo_rgba: Tuple[float, float, float, float]
    emission_rgba: Tuple[float, float, float, float]
    emission_strength: float
    swirl_amp_m: float
    motion_blur_shutter: float
    ambience_sfx: str
    ambience_volume: float


WEATHER_PROFILES: Dict[str, WeatherPhysicsSpec] = {
    "rain": WeatherPhysicsSpec(
        weather_id="rain",
        velocity_xyz_m_s=(1.15, 0.0, -8.80),  # Real heavy raindrop terminal velocity ~8.8 m/s!
        tile_height_m=7.2,
        particle_count=165,
        particle_scale_xyz=(0.005, 0.005, 0.32),
        slant_deg_y=7.5,
        albedo_rgba=(0.55, 0.72, 0.96, 1.0),
        emission_rgba=(0.45, 0.62, 0.90, 1.0),
        emission_strength=0.42,
        swirl_amp_m=0.0,
        motion_blur_shutter=0.40,
        ambience_sfx="rain_ambience.wav",
        ambience_volume=0.24,
    ),
    "snow": WeatherPhysicsSpec(
        weather_id="snow",
        velocity_xyz_m_s=(0.32, 0.12, -1.28),  # Natural snowflake terminal drift ~1.28 m/s!
        tile_height_m=6.4,
        particle_count=210,
        particle_scale_xyz=(0.032, 0.032, 0.032),
        slant_deg_y=0.0,
        albedo_rgba=(0.94, 0.97, 1.0, 1.0),
        emission_rgba=(0.82, 0.90, 1.0, 1.0),
        emission_strength=0.65,
        swirl_amp_m=0.26,
        motion_blur_shutter=0.18,
        ambience_sfx="snow_wind_ambience.wav",
        ambience_volume=0.22,
    ),
    "embers": WeatherPhysicsSpec(
        weather_id="embers",
        velocity_xyz_m_s=(0.14, -0.10, 0.92),  # Buoyant rising sparks +0.92 m/s!
        tile_height_m=5.6,
        particle_count=95,
        particle_scale_xyz=(0.022, 0.022, 0.028),
        slant_deg_y=0.0,
        albedo_rgba=(1.0, 0.36, 0.12, 1.0),
        emission_rgba=(1.0, 0.28, 0.08, 1.0),
        emission_strength=4.8,
        swirl_amp_m=0.20,
        motion_blur_shutter=0.28,
        ambience_sfx="",
        ambience_volume=0.0,
    ),
}


def solve_hinged_door_curve(
    local_start: int,
    local_end: int,
    target_angle_deg: float,
    damping_gamma: float = 3.4,
    door_mass_kg: float = 42.0,
) -> List[Tuple[int, float]]:
    """Generate `(frame, angle_deg)` samples modeling latch stiction, arm impulse & hinge friction decay.

    Scales static-friction stiction & push impulse duration continuously by `door_mass_kg`:
    - Light wooden cabin door (`28kg`): `11%` stiction hold -> brisk swing.
    - Heavy iron-bound keep/citadel gate (`240kg`): `30%` stiction lean -> high-inertia slow push!
    """
    span = max(4, local_end - local_start)
    pts: List[Tuple[int, float]] = []
    mass_delta = max(-0.5, min(1.0, (float(door_mass_kg) - 42.0) / 198.0))
    stic_ratio = max(0.06, min(0.32, 0.12 + 0.18 * mass_delta))
    imp_ratio = max(0.32, min(0.68, 0.46 + 0.20 * mass_delta))
    f_stic = local_start + max(2, int(round(span * stic_ratio)))
    f_imp = local_start + max(4, max(f_stic - local_start + 2, int(round(span * imp_ratio))))

    for f in range(local_start, local_end + 1):
        if f <= f_stic:
            r = (f - local_start) / float(max(1, f_stic - local_start))
            frac = 0.025 * (r * r)
        elif f <= f_imp:
            r = (f - f_stic) / float(max(1, f_imp - f_stic))
            # Smooth cubic impulse acceleration
            s = 3.0 * r * r - 2.0 * r * r * r
            frac = 0.025 + 0.695 * s
        else:
            r = (f - f_imp) / float(max(1, local_end - f_imp))
            eff_gamma = damping_gamma if abs(mass_delta) < 1e-4 else max(1.6, damping_gamma * (1.0 - 0.35 * max(0.0, mass_delta)))
            norm_exp = (1.0 - math.exp(-eff_gamma * r)) / (1.0 - math.exp(-eff_gamma))
            frac = 0.720 + 0.280 * norm_exp
        pts.append((f, round(target_angle_deg * frac, 4)))
    return pts
