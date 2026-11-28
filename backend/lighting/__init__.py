"""Dedicated Cinematography Lighting, Volumetric God-Rays, Practical Light Harvester & Raytracing Engine."""

from backend.lighting.director_rig import (
    LIGHTING_PRESETS,
    LightingPresetSpec,
    apply_cinematography_lighting_director,
    attach_camera_relative_hero_lights,
    harvest_and_rig_practical_lights,
    spawn_3d_voxel_clouds,
    upgrade_scene_raytracing_and_ao_shaders,
)
from backend.lighting.npr_cel_shader import (
    apply_anime_cel_v2_material,
    apply_anime_face_normal_transfer,
    apply_ghibli_cel_shader,
    attach_anime_lineart_rig,
    attach_silhouette_ink_outline,
    configure_npr_color_management,
    setup_anime_cinema_lighting,
    setup_anime_compositor,
    setup_ghibli_stage_lighting,
)

__all__ = [
    "LIGHTING_PRESETS",
    "LightingPresetSpec",
    "apply_anime_cel_v2_material",
    "apply_anime_face_normal_transfer",
    "apply_cinematography_lighting_director",
    "apply_ghibli_cel_shader",
    "attach_anime_lineart_rig",
    "attach_camera_relative_hero_lights",
    "attach_silhouette_ink_outline",
    "configure_npr_color_management",
    "harvest_and_rig_practical_lights",
    "setup_anime_cinema_lighting",
    "setup_anime_compositor",
    "setup_ghibli_stage_lighting",
    "spawn_3d_voxel_clouds",
    "upgrade_scene_raytracing_and_ao_shaders",
]
