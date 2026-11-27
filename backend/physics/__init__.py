"""Reusable Biomechanical, Surface Friction, Rigid-Body, Weather & Cinematography Infrastructure.

Provides scene-agnostic, physically grounded solvers shared by the VSDL Compiler, Agent Pipeline,
and Blender Execution Runtime (BER) for scalable mass production:
- `locomotion_solver`: Stride-matched anti-slip gait, acceleration/braking envelopes, surface friction
  (`wet_stone`, `snow`, `wood`, `grass`, `stone`), and exact foot-contact foley frame emission.
- `rigidbody_and_weather`: Terminal-velocity precipitation (`rain` 8.8 m/s, `snow` 1.3 m/s + 3D wind
  turbulence, `embers` rising convection) and damped hinged-door stiction/impulse/decay curves.
- `camera_rig_solver`: Full-frame 36mm horizontal sensor calibration, actor-trajectory phase-locked
  semantic camera rigs, 180-degree continuity axis enforcement, rule-of-thirds optical framing,
  Catmull-Rom splines, critically-damped 2nd-order fluid-head physics, Perlin handheld breathe, and Rack Focus.
"""

from backend.physics.affordance_db import (
    ActorPoiseProfile,
    PropPhysicsProfile,
    compute_effective_stability_ns,
    resolve_actor_poise,
    resolve_character_tool_effort,
    resolve_door_mass_kg,
    resolve_prop_physics,
)
from backend.physics.camera_rig_solver import (
    SENSOR_WIDTH_MM,
    SHOT_SCALE_SPECS,
    SecondOrderDamper3D,
    apply_screen_framing_offset,
    compute_fov_rad,
    compute_standoff_distance,
    evaluate_catmull_rom_vec3,
    project_world_to_ndc,
    sample_handheld_noise,
    solve_camera_rig_trajectory,
)
from backend.physics.locomotion_solver import (
    GAIT_PROFILES,
    SURFACE_PROFILES,
    ContactStepEvent,
    GaitProfile,
    LocomotionSolution,
    SurfaceProfile,
    infer_surface_type,
    solve_locomotion_trajectory,
)
from backend.physics.rigidbody_and_weather import (
    WEATHER_PROFILES,
    WeatherPhysicsSpec,
    solve_hinged_door_curve,
)
from backend.physics.terrain_nav import BUILTIN_ENV_NAV_ZONES, TerrainNavGrid

__all__ = [
    "ActorPoiseProfile",
    "BUILTIN_ENV_NAV_ZONES",
    "GAIT_PROFILES",
    "PropPhysicsProfile",
    "SENSOR_WIDTH_MM",
    "SHOT_SCALE_SPECS",
    "SURFACE_PROFILES",
    "TerrainNavGrid",
    "WEATHER_PROFILES",
    "ContactStepEvent",
    "GaitProfile",
    "LocomotionSolution",
    "SecondOrderDamper3D",
    "SurfaceProfile",
    "WeatherPhysicsSpec",
    "apply_screen_framing_offset",
    "compute_effective_stability_ns",
    "compute_fov_rad",
    "compute_standoff_distance",
    "evaluate_catmull_rom_vec3",
    "infer_surface_type",
    "project_world_to_ndc",
    "resolve_actor_poise",
    "resolve_character_tool_effort",
    "resolve_door_mass_kg",
    "resolve_prop_physics",
    "sample_handheld_noise",
    "solve_camera_rig_trajectory",
    "solve_hinged_door_curve",
    "solve_locomotion_trajectory",
]
