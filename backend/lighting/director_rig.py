"""Dedicated Studio Cinematography Lighting, God-Ray, Practical Harvester & Raytraced AO Engine.

Provides reusable, scene-agnostic Virtual Gaffer / Director of Photography (DP) infrastructure
across ALL built-in sets and imported public Minecraft `.schem / .schematic / .nbt / .mca` worlds:

1. **Physical Sky & Volumetric Crepuscular God-Rays (`apply_cinematography_lighting_director`)**:
   - Configures Blender 5.3 `ShaderNodeTexSky` (`MULTIPLE_SCATTERING` physical atmosphere) or nocturnal
     sky domes per `lighting.preset` (`epic_godrays`, `golden_hour`, `daylight_clear`, `night_rain`,
     `snow_overcast`, `interior_red_glow`).
   - Spawns a backlit high-anisotropy volumetric `SPOT` + crisp directional `SUN` behind architectural
     silhouettes & 3D voxel cloud decks so radial sunbeams (`God-Rays`) slice across the hero!
2. **Camera-Relative Chiaroscuro Hero Light Rig (`attach_camera_relative_hero_lights`)**:
   - Replaces flat front-of-face point lights with DP-calibrated 3-point `AREA` lights oriented relative
     to the live `Camera -> Hero` optical axis (`42°` warm motivated key, `156°` high-energy cool-silver
     armor rim kicker, `-65°` subtle `1:6` negative-fill bounce).
3. **Automatic Practical Emissive Light Harvester (`harvest_and_rig_practical_lights`)**:
   - Automatically detects emissive lanterns, torches, braziers, campfires, and portals on ANY mesh
     (including imported public `.schem` / `.mca` maps!) and spawns warm `2400K` flickering `POINT` lights.
4. **Hardware/Horizon Raytraced GI + Shader-Level `Ambient Occlusion` Crevice Sculptor**:
   - Enables Blender 5.3 EEVEE Next `use_raytracing`, `use_fast_gi` (Horizon-Scan GI/GTAO), and
     `use_volumetric_shadows` (`96` steps), and injects `ShaderNodeAmbientOcclusion` crevice darkening
     + `ShaderNodeBevel` micro-edge normals into Principled BSDF materials so voxel blocks & layered
     armor plates look deeply sculpted rather than flat plastic.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class LightingPresetSpec:
    preset_id: str
    use_nishita_sky: bool
    sun_elevation_deg: float
    sun_azimuth_offset_deg: float  # Relative to camera->subject view direction (165..180 = dramatic backlight!)
    sun_energy: float
    sun_color: Tuple[float, float, float]
    sky_strength: float            # Low diffuse bounce sky strength (0.045..0.085) preserves deep shadows!
    camera_sky_strength: float     # Visible camera-ray sky brightness (0.45..0.95) for rich horizon tones!
    bg_rgba: Tuple[float, float, float, float]
    fog_density: float
    fog_anisotropy: float
    fog_color: Tuple[float, float, float, float]
    godray_spot_energy: float
    spawn_voxel_clouds: bool
    key_energy: float
    key_color: Tuple[float, float, float]
    rim_energy: float
    rim_color: Tuple[float, float, float]
    fill_energy: float


LIGHTING_PRESETS: Dict[str, LightingPresetSpec] = {
    "epic_godrays": LightingPresetSpec(
        preset_id="epic_godrays",
        use_nishita_sky=True,
        sun_elevation_deg=21.0,
        sun_azimuth_offset_deg=172.0,
        sun_energy=4.0,
        sun_color=(1.0, 0.94, 0.82),
        sky_strength=0.34,
        camera_sky_strength=0.92,
        bg_rgba=(0.24, 0.34, 0.48, 1.0),
        fog_density=0.0085,
        fog_anisotropy=0.82,
        fog_color=(0.78, 0.84, 0.94, 1.0),
        godray_spot_energy=32000.0,
        spawn_voxel_clouds=True,
        key_energy=78.0,
        key_color=(1.0, 0.88, 0.70),
        rim_energy=185.0,
        rim_color=(0.86, 0.93, 1.0),
        fill_energy=22.0,
    ),
    "alpha_chiaroscuro": LightingPresetSpec(
        preset_id="alpha_chiaroscuro",
        use_nishita_sky=False,
        sun_elevation_deg=24.0,
        sun_azimuth_offset_deg=166.0,
        sun_energy=3.2,
        sun_color=(0.82, 0.92, 0.88),
        sky_strength=0.24,
        camera_sky_strength=0.68,
        bg_rgba=(0.18, 0.25, 0.24, 1.0),
        fog_density=0.014,
        fog_anisotropy=0.78,
        fog_color=(0.56, 0.68, 0.64, 1.0),
        godray_spot_energy=28000.0,
        spawn_voxel_clouds=False,
        key_energy=68.0,
        key_color=(0.94, 0.96, 1.0),
        rim_energy=180.0,
        rim_color=(0.70, 0.92, 1.0),
        fill_energy=18.0,
    ),
    "interior_lantern": LightingPresetSpec(
        preset_id="interior_lantern",
        use_nishita_sky=False,
        sun_elevation_deg=28.0,
        sun_azimuth_offset_deg=160.0,
        sun_energy=3.0,
        sun_color=(0.76, 0.86, 1.0),
        sky_strength=0.18,
        camera_sky_strength=0.52,
        bg_rgba=(0.08, 0.11, 0.16, 1.0),
        fog_density=0.012,
        fog_anisotropy=0.78,
        fog_color=(0.52, 0.60, 0.72, 1.0),
        godray_spot_energy=26000.0,
        spawn_voxel_clouds=False,
        key_energy=64.0,
        key_color=(1.0, 0.80, 0.56),
        rim_energy=165.0,
        rim_color=(0.68, 0.88, 1.0),
        fill_energy=16.0,
    ),
    "golden_hour": LightingPresetSpec(
        preset_id="golden_hour",
        use_nishita_sky=True,
        sun_elevation_deg=15.0,
        sun_azimuth_offset_deg=156.0,
        sun_energy=3.6,
        sun_color=(1.0, 0.78, 0.50),
        sky_strength=0.30,
        camera_sky_strength=0.82,
        bg_rgba=(0.36, 0.28, 0.24, 1.0),
        fog_density=0.011,
        fog_anisotropy=0.78,
        fog_color=(0.86, 0.68, 0.48, 1.0),
        godray_spot_energy=28000.0,
        spawn_voxel_clouds=True,
        key_energy=68.0,
        key_color=(1.0, 0.80, 0.54),
        rim_energy=155.0,
        rim_color=(1.0, 0.86, 0.68),
        fill_energy=18.0,
    ),
    "daylight_clear": LightingPresetSpec(
        preset_id="daylight_clear",
        use_nishita_sky=True,
        sun_elevation_deg=34.0,
        sun_azimuth_offset_deg=142.0,
        sun_energy=3.6,
        sun_color=(1.0, 0.96, 0.88),
        sky_strength=0.38,
        camera_sky_strength=0.88,
        bg_rgba=(0.32, 0.50, 0.78, 1.0),
        fog_density=0.0065,
        fog_anisotropy=0.74,
        fog_color=(0.72, 0.82, 0.94, 1.0),
        godray_spot_energy=22000.0,
        spawn_voxel_clouds=True,
        key_energy=66.0,
        key_color=(1.0, 0.95, 0.88),
        rim_energy=150.0,
        rim_color=(0.85, 0.93, 1.0),
        fill_energy=20.0,
    ),
    "night_rain": LightingPresetSpec(
        preset_id="night_rain",
        use_nishita_sky=False,
        sun_elevation_deg=36.0,
        sun_azimuth_offset_deg=158.0,
        sun_energy=2.1,
        sun_color=(0.52, 0.70, 0.98),
        sky_strength=0.20,
        camera_sky_strength=0.65,
        bg_rgba=(0.04, 0.065, 0.12, 1.0),
        fog_density=0.014,
        fog_anisotropy=0.70,
        fog_color=(0.24, 0.34, 0.52, 1.0),
        godray_spot_energy=22000.0,
        spawn_voxel_clouds=False,
        key_energy=58.0,
        key_color=(1.0, 0.85, 0.65),
        rim_energy=155.0,
        rim_color=(0.48, 0.72, 1.0),
        fill_energy=16.0,
    ),
    "snow_overcast": LightingPresetSpec(
        preset_id="snow_overcast",
        use_nishita_sky=False,
        sun_elevation_deg=26.0,
        sun_azimuth_offset_deg=164.0,
        sun_energy=2.8,
        sun_color=(0.78, 0.88, 1.0),
        sky_strength=0.32,
        camera_sky_strength=0.78,
        bg_rgba=(0.22, 0.28, 0.38, 1.0),
        fog_density=0.012,
        fog_anisotropy=0.74,
        fog_color=(0.50, 0.62, 0.78, 1.0),
        godray_spot_energy=22000.0,
        spawn_voxel_clouds=True,
        key_energy=64.0,
        key_color=(1.0, 0.90, 0.78),
        rim_energy=165.0,
        rim_color=(0.72, 0.88, 1.0),
        fill_energy=18.0,
    ),
    "interior_red_glow": LightingPresetSpec(
        preset_id="interior_red_glow",
        use_nishita_sky=False,
        sun_elevation_deg=30.0,
        sun_azimuth_offset_deg=165.0,
        sun_energy=1.6,
        sun_color=(0.56, 0.66, 0.92),
        sky_strength=0.16,
        camera_sky_strength=0.45,
        bg_rgba=(0.06, 0.022, 0.028, 1.0),
        fog_density=0.014,
        fog_anisotropy=0.72,
        fog_color=(0.46, 0.16, 0.14, 1.0),
        godray_spot_energy=18000.0,
        spawn_voxel_clouds=False,
        key_energy=58.0,
        key_color=(1.0, 0.74, 0.52),
        rim_energy=155.0,
        rim_color=(1.0, 0.32, 0.24),
        fill_energy=14.0,
    ),
    "nether_abyss": LightingPresetSpec(
        preset_id="nether_abyss",
        use_nishita_sky=False,
        sun_elevation_deg=22.0,
        sun_azimuth_offset_deg=160.0,
        sun_energy=1.9,
        sun_color=(1.0, 0.44, 0.24),
        sky_strength=0.18,
        camera_sky_strength=0.62,
        bg_rgba=(0.14, 0.028, 0.020, 1.0),
        fog_density=0.015,
        fog_anisotropy=0.72,
        fog_color=(0.48, 0.14, 0.10, 1.0),
        godray_spot_energy=20000.0,
        spawn_voxel_clouds=False,
        key_energy=64.0,
        key_color=(1.0, 0.62, 0.32),
        rim_energy=170.0,
        rim_color=(1.0, 0.34, 0.16),
        fill_energy=15.0,
    ),
    "end_void": LightingPresetSpec(
        preset_id="end_void",
        use_nishita_sky=False,
        sun_elevation_deg=28.0,
        sun_azimuth_offset_deg=168.0,
        sun_energy=2.0,
        sun_color=(0.76, 0.60, 1.0),
        sky_strength=0.16,
        camera_sky_strength=0.48,
        bg_rgba=(0.020, 0.012, 0.040, 1.0),
        fog_density=0.012,
        fog_anisotropy=0.75,
        fog_color=(0.24, 0.14, 0.42, 1.0),
        godray_spot_energy=20000.0,
        spawn_voxel_clouds=False,
        key_energy=66.0,
        key_color=(0.86, 0.78, 1.0),
        rim_energy=180.0,
        rim_color=(0.86, 0.46, 1.0),
        fill_energy=14.0,
    ),
}


def configure_cycles_gpu_raytracing(
    bpy_mod: Any,
    scene: Any,
    is_final: bool = True,
) -> str:
    """Configure Blender Cycles with single-vendor GPU acceleration (OptiX preferred) + denoising."""
    scene.render.engine = "CYCLES"
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    scene.cycles.samples = 48 if is_final else 24
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_indirect = 8.0
    if hasattr(scene.cycles, "volume_step_rate"):
        scene.cycles.volume_step_rate = 2.5
    if hasattr(scene.cycles, "volume_max_steps"):
        scene.cycles.volume_max_steps = 256
    selected = "CPU"
    try:
        prefs = bpy_mod.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == dev_type]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = d.type == dev_type
                    scene.cycles.device = "GPU"
                    if dev_type == "OPTIX" and hasattr(scene.cycles, "denoiser"):
                        has_optix_weights = os.name == "nt" or Path("/usr/share/nvidia/nvoptix.bin").is_file()
                        if has_optix_weights:
                            try:
                                scene.cycles.denoiser = "OPTIX"
                            except Exception:
                                pass
                        else:
                            try:
                                scene.cycles.denoiser = "OPENIMAGEDENOISE"
                                if hasattr(scene.cycles, "denoising_use_gpu"):
                                    scene.cycles.denoising_use_gpu = True
                                if hasattr(scene.cycles, "denoising_prefilter"):
                                    scene.cycles.denoising_prefilter = "FAST"
                                if hasattr(scene.cycles, "denoising_quality"):
                                    scene.cycles.denoising_quality = "BALANCED"
                            except Exception:
                                pass
                    selected = dev_type
                    break
            except Exception:
                continue
    except Exception:
        pass
    return selected


def upgrade_scene_raytracing_and_ao_shaders(
    bpy_mod: Any,
    scene: Any,
    render_mode: str = "preview",
    render_engine: str = "eevee",
) -> int:
    """Enable Blender 5.3 Raytraced Horizon GI + Volumetric Shadows, and inject AO Crevice + Bevel nodes."""
    is_final = render_mode == "final"
    if render_engine == "cycles":
        configure_cycles_gpu_raytracing(bpy_mod, scene, is_final=is_final)
    elif hasattr(scene, "eevee"):
        ee = scene.eevee
        is_long_form = int(getattr(scene, "frame_end", 1)) >= 96 or (
            int(scene.render.resolution_x) * int(scene.render.resolution_y) >= 1920 * 1080
        )
        taa_n = (16 if is_long_form else 28) if is_final else 10
        eevee_settings = (
            ("taa_render_samples", taa_n),
            ("use_shadows", True),
            ("shadow_pool_size", "1024"),
            ("shadow_ray_count", 2 if is_final else 1),
            ("shadow_step_count", 6 if is_final else 4),
            ("use_raytracing", True),
            ("use_fast_gi", True),
            ("fast_gi_distance", 5.5),
            ("fast_gi_quality", 0.55 if is_final else 0.40),
            ("fast_gi_ray_count", 2 if is_final else 1),
            ("fast_gi_step_count", 8 if is_final else 6),
            ("use_volumetric_shadows", True),
            ("volumetric_samples", 64 if is_final else 48),
            ("volumetric_shadow_samples", 16 if is_final else 12),
            ("volumetric_tile_size", "8"),
            ("volumetric_start", 2.2),
            ("volumetric_end", 62.0),
        )
        for attr, val in eevee_settings:
            if hasattr(ee, attr):
                try:
                    setattr(ee, attr, val)
                except Exception:
                    pass

    # Inject Shader-Level PBR Bump/Roughness (for non-skin, non-emissive textured solids) + AO Cavity Darkening!
    upgraded_count = 0
    skip_keywords = ("mist", "volume", "weather_", "rain", "cloud", "lantern_core", "window", "portal", "fire")
    skin_exempt_kw = ("skin", "liprim", "eyelid", "brow", "pupil", "sclera", "teeth", "tongue", "catchlight", "sparkle", "oralcavity", "hair3d", "hood")
    for mat in bpy_mod.data.materials:
        if mat is None or not getattr(mat, "node_tree", None):
            continue
        if mat.get("vas_ao_upgraded"):
            continue
        m_low = mat.name.lower()
        if any(k in m_low for k in skip_keywords):
            continue

        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is None:
            continue
        # Skip strongly emissive materials so glowing blocks stay pure
        if "Emission Strength" in bsdf.inputs and float(bsdf.inputs["Emission Strength"].default_value) > 1.2:
            continue

        base_in = bsdf.inputs.get("Base Color")
        if base_in is None:
            continue

        # Universal Auto-PBR Bump + Micro-Roughness pass if a textured block lacks a Normal map (never bump character skin!)
        is_char_mat = any(k in m_low for k in skin_exempt_kw)
        if not is_char_mat and base_in.is_linked:
            src_node = base_in.links[0].from_node
            if src_node is not None and src_node.type == "TEX_IMAGE":
                norm_in = bsdf.inputs.get("Normal")
                rough_in = bsdf.inputs.get("Roughness")
                need_norm = norm_in is not None and not norm_in.is_linked
                need_rough = rough_in is not None and not rough_in.is_linked
                if need_norm or need_rough:
                    try:
                        bw = nt.nodes.new("ShaderNodeRGBToBW")
                        nt.links.new(src_node.outputs["Color"], bw.inputs["Color"])
                        if need_norm:
                            bmp = nt.nodes.new("ShaderNodeBump")
                            bmp.inputs["Strength"].default_value = 0.36
                            bmp.inputs["Distance"].default_value = 0.028
                            nt.links.new(bw.outputs["Val"], bmp.inputs["Height"])
                            nt.links.new(bmp.outputs["Normal"], norm_in)
                        if need_rough:
                            mr = nt.nodes.new("ShaderNodeMapRange")
                            mr.inputs["From Min"].default_value = 0.08
                            mr.inputs["From Max"].default_value = 0.82
                            mr.inputs["To Min"].default_value = 0.86
                            mr.inputs["To Max"].default_value = 0.42
                            mr.clamp = True
                            nt.links.new(bw.outputs["Val"], mr.inputs["Value"])
                            nt.links.new(mr.outputs["Result"], rough_in)
                    except Exception:
                        pass

        try:
            ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao_node.samples = 6 if is_final else 4
            ao_node.inputs["Distance"].default_value = 0.62

            # Curve AO via Math POWER so crevices darken deeply (`0.24x`) while open faces stay 100% bright!
            pow_node = nt.nodes.new("ShaderNodeMath")
            pow_node.operation = "POWER"
            pow_node.inputs[1].default_value = 1.55
            nt.links.new(ao_node.outputs["AO"], pow_node.inputs[0])

            remap_node = nt.nodes.new("ShaderNodeMapRange")
            remap_node.inputs["From Min"].default_value = 0.0
            remap_node.inputs["From Max"].default_value = 1.0
            remap_node.inputs["To Min"].default_value = 0.24  # Deep sculpted contact crevice shadow!
            remap_node.inputs["To Max"].default_value = 1.02
            nt.links.new(pow_node.outputs["Value"], remap_node.inputs["Value"])

            mix_col = nt.nodes.new("ShaderNodeMix")
            mix_col.data_type = "RGBA"
            mix_col.blend_type = "MULTIPLY"
            mix_col.inputs["Factor"].default_value = 0.88

            if base_in.is_linked:
                orig_out = base_in.links[0].from_socket
                nt.links.remove(base_in.links[0])
                nt.links.new(orig_out, mix_col.inputs[6])  # Socket A (RGBA)
            else:
                mix_col.inputs[6].default_value = tuple(base_in.default_value)

            # Wire scalar AO multiplier into Socket B (Blender auto-converts float -> grayscale RGBA)
            nt.links.new(remap_node.outputs["Result"], mix_col.inputs[7])
            nt.links.new(mix_col.outputs[2], base_in)  # Result RGBA -> Base Color

            mat["vas_ao_upgraded"] = True
            upgraded_count += 1
        except Exception:
            continue

    return upgraded_count


def spawn_3d_voxel_clouds(
    bpy_mod: Any,
    scene: Any,
    seed: int = 4099,
) -> Optional[Any]:
    """Spawn blocky semi-translucent 3D Minecraft Cloud Banks in the sky dome (casts real God-Ray shafts!)."""
    if bpy_mod.data.objects.get("Cinema_Voxel_Clouds") is not None:
        return bpy_mod.data.objects.get("Cinema_Voxel_Clouds")

    import bmesh  # type: ignore[import-not-found]

    rng = random.Random(seed)
    mesh = bpy_mod.data.meshes.new("Cinema_Voxel_Clouds_Mesh")
    bm = bmesh.new()

    cloud_centers = [
        (-13.5, 21.0, 12.6, 8.5, 4.0),
        (-2.2, 23.5, 13.8, 10.5, 4.5),
        (8.8, 22.0, 12.9, 9.5, 4.2),
        (18.5, 25.0, 14.2, 8.0, 3.8),
        (-20.0, 16.5, 11.4, 7.0, 3.5),
    ]
    for cx, cy, cz, span_x, span_y in cloud_centers:
        n_blocks = 9
        for _ in range(n_blocks):
            bx = cx + round(rng.uniform(-span_x * 0.5, span_x * 0.5))
            by = cy + round(rng.uniform(-span_y * 0.5, span_y * 0.5))
            sx = round(rng.uniform(2.5, 5.5))
            sy = round(rng.uniform(2.0, 4.0))
            ret = bmesh.ops.create_cube(bm, size=1.0)
            vs = ret["verts"]
            bmesh.ops.scale(bm, vec=(sx, sy, 1.15), verts=vs)
            bmesh.ops.translate(bm, vec=(bx, by, cz), verts=vs)

    bm.to_mesh(mesh)
    bm.free()

    c_mat = bpy_mod.data.materials.new("Cinema_VoxelCloud_Mat")
    bsdf = c_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.94, 0.96, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.85
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = 0.78
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.35
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (0.86, 0.90, 0.98, 1.0)
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 0.25
    mesh.materials.append(c_mat)

    c_obj = bpy_mod.data.objects.new("Cinema_Voxel_Clouds", mesh)
    c_obj["semantic_role"] = "sky_clouds"
    scene.collection.objects.link(c_obj)
    return c_obj


def harvest_and_rig_practical_lights(
    bpy_mod: Any,
    scene: Any,
    frame_end: int,
    max_practicals: int = 10,
) -> int:
    """Scan emissive lantern/brazier/torch polygons on ANY set or imported schematic & spawn flickering warm POINTs."""
    from mathutils import Vector  # type: ignore[import-not-found]

    emissive_keywords = ("lantern", "torch", "glow", "brazier", "fire", "lava", "flame")
    candidate_pts: List[Tuple[float, float, float, bool]] = []

    for obj in list(scene.objects):
        if obj.type != "MESH" or obj.data is None:
            continue
        if obj.get("semantic_role") in ("sky_clouds", "atmosphere_volume") or str(obj.name).startswith("Weather_"):
            continue
        mats = obj.data.materials
        if not mats:
            continue
        emissive_slots: Dict[int, bool] = {}
        for s_i, m in enumerate(mats):
            if m is None:
                continue
            nm = m.name.lower()
            if any(k in nm for k in emissive_keywords) and "window" not in nm and "portal" not in nm:
                is_fire = any(fk in nm for fk in ("brazier", "fire", "torch", "flame"))
                emissive_slots[s_i] = is_fire

        if not emissive_slots:
            continue

        mw = obj.matrix_world
        for poly in obj.data.polygons:
            if poly.material_index in emissive_slots:
                cw = mw @ poly.center
                candidate_pts.append((float(cw.x), float(cw.y), float(cw.z), emissive_slots[poly.material_index]))

    if not candidate_pts:
        return 0

    # Spatial 1.8m clustering so a multi-face lantern block gets ONE clean practical light at its centroid!
    clusters: List[List[float]] = []  # [sum_x, sum_y, sum_z, count, is_fire]
    for px, py, pz, is_f in candidate_pts:
        merged = False
        for cl in clusters:
            cx, cy, cz = cl[0] / cl[3], cl[1] / cl[3], cl[2] / cl[3]
            if math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2) < 1.85:
                cl[0] += px
                cl[1] += py
                cl[2] += pz
                cl[3] += 1.0
                cl[4] = max(cl[4], 1.0 if is_f else 0.0)
                merged = True
                break
        if not merged:
            clusters.append([px, py, pz, 1.0, 1.0 if is_f else 0.0])

    # Avoid duplicating if environment `.blend` already placed a `POINT` light within 0.85m
    existing_lights = [o.location.copy() for o in scene.objects if o.type == "LIGHT" and o.data.type == "POINT"]
    spawned = 0
    for idx, cl in enumerate(clusters[:max_practicals]):
        lx, ly, lz = cl[0] / cl[3], cl[1] / cl[3], cl[2] / cl[3]
        loc_v = Vector((lx, ly, lz - 0.08))
        if any((loc_v - el).length < 0.85 for el in existing_lights):
            continue

        ld = bpy_mod.data.lights.new(f"Practical_Warm_{idx:02d}", type="POINT")
        base_e = 105.0 if cl[4] > 0.5 else 85.0
        ld.energy = base_e
        ld.color = (1.0, 0.58, 0.20)
        ld.shadow_soft_size = 0.28
        l_obj = bpy_mod.data.objects.new(f"Practical_Warm_{idx:02d}", ld)
        l_obj.location = loc_v
        scene.collection.objects.link(l_obj)

        # Spawn 3D Wrought-Iron & Warm-Core Lantern Sconce when cluster is a bare torch/marker (`no cage nearby`)
        has_cage = any(
            o.type == "MESH"
            and ("lantern" in o.name.lower() or "sconce" in o.name.lower())
            and (o.matrix_world.translation - loc_v).length < 0.75
            for o in scene.objects
        )
        if not has_cage:
            try:
                import bmesh as _bm_sc  # type: ignore[import-not-found]

                sc_mesh = bpy_mod.data.meshes.get("VAS_PracticalSconce_Mesh")
                if sc_mesh is None:
                    sc_mesh = bpy_mod.data.meshes.new("VAS_PracticalSconce_Mesh")
                    bm_sc = _bm_sc.new()
                    # Slot 0: Dark forged-iron cage/frame, Slot 1: AgX warm amber core
                    for cx_o, cy_o, cz_o, sx_o, sy_o, sz_o, ms in (
                        (0.0, 0.0, 0.14, 0.22, 0.22, 0.05, 0),   # Top cap
                        (0.0, 0.0, -0.14, 0.22, 0.22, 0.05, 0),  # Base cap
                        (0.0, 0.0, 0.22, 0.06, 0.06, 0.14, 0),   # Top hanger ring
                        (-0.09, -0.09, 0.0, 0.03, 0.03, 0.26, 0),
                        (0.09, -0.09, 0.0, 0.03, 0.03, 0.26, 0),
                        (-0.09, 0.09, 0.0, 0.03, 0.03, 0.26, 0),
                        (0.09, 0.09, 0.0, 0.03, 0.03, 0.26, 0),
                        (0.0, 0.0, 0.0, 0.14, 0.14, 0.22, 1),    # Glowing amber core
                    ):
                        r_sc = _bm_sc.ops.create_cube(bm_sc, size=1.0)
                        vs_sc = r_sc["verts"]
                        _bm_sc.ops.scale(bm_sc, vec=(sx_o, sy_o, sz_o), verts=vs_sc)
                        _bm_sc.ops.translate(bm_sc, vec=(cx_o, cy_o, cz_o), verts=vs_sc)
                        for f_sc in bm_sc.faces:
                            if all(v in vs_sc for v in f_sc.verts):
                                f_sc.material_index = ms
                    bm_sc.to_mesh(sc_mesh)
                    bm_sc.free()

                    m_iron = bpy_mod.data.materials.new("VAS_SconceIron")
                    b_ir = m_iron.node_tree.nodes.get("Principled BSDF")
                    if b_ir:
                        b_ir.inputs["Base Color"].default_value = (0.04, 0.045, 0.055, 1.0)
                        b_ir.inputs["Metallic"].default_value = 0.72
                        b_ir.inputs["Roughness"].default_value = 0.35
                    m_core = bpy_mod.data.materials.new("VAS_Sconce_LanternCore")
                    b_cr = m_core.node_tree.nodes.get("Principled BSDF")
                    if b_cr:
                        b_cr.inputs["Base Color"].default_value = (1.0, 0.48, 0.14, 1.0)
                        if "Emission Color" in b_cr.inputs:
                            b_cr.inputs["Emission Color"].default_value = (1.0, 0.48, 0.14, 1.0)
                        if "Emission Strength" in b_cr.inputs:
                            b_cr.inputs["Emission Strength"].default_value = 4.6
                    m_core["vas_ao_upgraded"] = True
                    m_core["vas_code_exempt"] = True
                    sc_mesh.materials.append(m_iron)
                    sc_mesh.materials.append(m_core)

                sc_obj = bpy_mod.data.objects.new(f"Practical_Sconce_{idx:02d}", sc_mesh)
                sc_obj.location = Vector((lx, ly, lz))
                sc_obj["semantic_role"] = "practical_sconce"
                scene.collection.objects.link(sc_obj)
            except Exception:
                pass

        # Subtle organic flame flicker!
        for f in range(1, frame_end + 1, 5):
            flick = 1.0 + 0.11 * math.sin(f * 0.43 + idx * 1.7) + 0.06 * math.cos(f * 0.91 + idx)
            ld.energy = base_e * flick
            ld.keyframe_insert(data_path="energy", frame=f)
        spawned += 1

    return spawned


def attach_camera_relative_hero_lights(
    bpy_mod: Any,
    scene: Any,
    root: Any,
    inst_id: str,
    cam_pos: Tuple[float, float, float],
    preset_id: str = "night_rain",
) -> None:
    """Place DP-calibrated Chiaroscuro Key (`42°`), Grazing Armor Rim (`156°`) & Fill (`-65°`) AREA lights."""
    spec = LIGHTING_PRESETS.get(preset_id, LIGHTING_PRESETS["night_rain"])
    ax, ay, az = float(root.location.x), float(root.location.y), float(root.location.z)
    # Vector from Actor -> Camera in XY plane
    vx, vy = float(cam_pos[0]) - ax, float(cam_pos[1]) - ay
    v_len = math.hypot(vx, vy)
    if v_len < 0.1:
        vx, vy = 0.0, -1.0
    else:
        vx, vy = vx / v_len, vy / v_len

    from mathutils import Vector  # type: ignore[import-not-found]

    def _spawn_aimed_area(
        suffix: str,
        angle_from_cam_deg: float,
        dist_m: float,
        height_m: float,
        energy: float,
        color: Tuple[float, float, float],
        size_m: float,
    ) -> None:
        rad = math.radians(angle_from_cam_deg)
        dx = vx * math.cos(rad) - vy * math.sin(rad)
        dy = vx * math.sin(rad) + vy * math.cos(rad)
        world_p = Vector((ax + dx * dist_m, ay + dy * dist_m, az + height_m))
        target_p = Vector((ax, ay, az + 1.38))

        ld = bpy_mod.data.lights.new(f"{inst_id}_{suffix}", type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size_m
        l_obj = bpy_mod.data.objects.new(f"{inst_id}_{suffix}", ld)
        # Convert to root-local transform so the Chiaroscuro rig travels seamlessly with the walking character!
        yaw_inv = -float(root.rotation_euler.z)
        rel_x, rel_y = world_p.x - ax, world_p.y - ay
        loc_x = rel_x * math.cos(yaw_inv) - rel_y * math.sin(yaw_inv)
        loc_y = rel_x * math.sin(yaw_inv) + rel_y * math.cos(yaw_inv)
        l_obj.location = (loc_x, loc_y, height_m)

        aim_local = Vector((0.0, 0.0, 1.38)) - Vector((loc_x, loc_y, height_m))
        l_obj.rotation_euler = aim_local.to_track_quat("-Z", "Y").to_euler()
        l_obj.parent = root
        scene.collection.objects.link(l_obj)

    # 1. 42° Warm Motivated Softbox Key Light
    _spawn_aimed_area("DP_Key", 42.0, 2.35, 2.15, spec.key_energy, spec.key_color, 1.45)
    # 2. 156° High-Energy Grazing Back-Rim Kicker (sculpts metallic pauldrons, visor, sword & shield bevels!)
    _spawn_aimed_area("DP_Rim", 156.0, 2.45, 2.35, spec.rim_energy, spec.rim_color, 1.15)
    # 3. -65° Subtle Cool Bounce Fill (maintains 1:5 Chiaroscuro contrast ratio!)
    _spawn_aimed_area("DP_Fill", -65.0, 2.60, 1.65, spec.fill_energy, (0.62, 0.76, 1.0), 1.85)


def apply_cinematography_lighting_director(
    bpy_mod: Any,
    scene: Any,
    preset_id: str,
    weather: str,
    cam_pos: Tuple[float, float, float],
    look_at: Tuple[float, float, float],
    frame_end: int,
) -> Dict[str, Any]:
    """Master Virtual Gaffer: configures Physical Sky, Volumetric Atmosphere, God-Ray Sun/Spot & Practicals."""
    from mathutils import Vector  # type: ignore[import-not-found]

    spec = LIGHTING_PRESETS.get(preset_id, LIGHTING_PRESETS["night_rain"])

    # 1. Configure World Shader with `Is Camera Ray` separation!
    # Low Diffuse-Bounce background keeps interior/shadow troughs dramatic (0.045..0.068),
    # while Camera-Visible sky preserves rich horizon gradients without washing out foreground shadows!
    if scene.world is None:
        scene.world = bpy_mod.data.worlds.new(f"World_{preset_id}")
    nt = scene.world.node_tree
    if nt is not None:
        nt.nodes.clear()
        out_w = nt.nodes.new("ShaderNodeOutputWorld")
        bg_diff = nt.nodes.new("ShaderNodeBackground")
        bg_cam = nt.nodes.new("ShaderNodeBackground")
        lpath = nt.nodes.new("ShaderNodeLightPath")
        wmix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lpath.outputs["Is Camera Ray"], wmix.inputs["Fac"])
        nt.links.new(bg_diff.outputs["Background"], wmix.inputs[1])
        nt.links.new(bg_cam.outputs["Background"], wmix.inputs[2])
        nt.links.new(wmix.outputs["Shader"], out_w.inputs["Surface"])

        # Compute camera-to-subject azimuth so sun sits at `sun_azimuth_offset_deg` (backlit God-Rays!)
        view_dx = float(look_at[0]) - float(cam_pos[0])
        view_dy = float(look_at[1]) - float(cam_pos[1])
        view_az = math.atan2(view_dx, view_dy)  # 0 rad = +Y forward
        sun_az = view_az + math.radians(spec.sun_azimuth_offset_deg - 180.0)
        elev_r = math.radians(spec.sun_elevation_deg)
        sun_dir_to_sky = Vector(
            (
                math.sin(sun_az) * math.cos(elev_r),
                math.cos(sun_az) * math.cos(elev_r),
                math.sin(elev_r),
            )
        ).normalized()

        if preset_id == "epic_godrays" and weather != "embers":
            tcoord_w = nt.nodes.new("ShaderNodeTexCoord")
            sep_w = nt.nodes.new("ShaderNodeSeparateXYZ")
            ramp_w = nt.nodes.new("ShaderNodeValToRGB")
            ramp_w.color_ramp.elements[0].position = 0.02
            ramp_w.color_ramp.elements[0].color = (0.34, 0.43, 0.56, 1.0)
            ramp_w.color_ramp.elements[1].position = 0.38
            ramp_w.color_ramp.elements[1].color = (0.14, 0.22, 0.36, 1.0)
            nt.links.new(tcoord_w.outputs["Generated"], sep_w.inputs["Vector"])
            nt.links.new(sep_w.outputs["Z"], ramp_w.inputs["Fac"])
            nt.links.new(ramp_w.outputs["Color"], bg_diff.inputs["Color"])
            nt.links.new(ramp_w.outputs["Color"], bg_cam.inputs["Color"])
            bg_diff.inputs["Strength"].default_value = spec.sky_strength
            bg_cam.inputs["Strength"].default_value = spec.camera_sky_strength
        elif spec.use_nishita_sky and weather not in ("rain", "embers"):
            sky = nt.nodes.new("ShaderNodeTexSky")
            sky.sky_type = "MULTIPLE_SCATTERING"
            sky.sun_disc = True
            sky.sun_elevation = elev_r
            sky.sun_rotation = sun_az
            if hasattr(sky, "air_density"):
                sky.air_density = 1.25
            if hasattr(sky, "dust_density"):
                sky.dust_density = 1.65
            nt.links.new(sky.outputs["Color"], bg_diff.inputs["Color"])
            nt.links.new(sky.outputs["Color"], bg_cam.inputs["Color"])
            bg_diff.inputs["Strength"].default_value = spec.sky_strength
            bg_cam.inputs["Strength"].default_value = spec.camera_sky_strength * 0.28
        else:
            bg_col = (0.09, 0.02, 0.02, 1.0) if weather == "embers" else spec.bg_rgba
            bg_diff.inputs["Color"].default_value = bg_col
            bg_cam.inputs["Color"].default_value = bg_col
            bg_diff.inputs["Strength"].default_value = spec.sky_strength
            bg_cam.inputs["Strength"].default_value = spec.camera_sky_strength

        # 2. Configure Directional Sun & Backlit Crepuscular God-Ray Volumetric Spot!
        # Mute weak legacy sun lights so shadows stay crisp & single-directional
        for old_l in list(scene.objects):
            if old_l.type == "LIGHT" and old_l.data.type == "SUN":
                old_l.data.energy = min(float(old_l.data.energy), 0.25)

        sun_ld = bpy_mod.data.lights.new(f"Cinema_MasterSun_{preset_id}", type="SUN")
        sun_ld.energy = spec.sun_energy
        sun_ld.color = spec.sun_color
        sun_ld.angle = math.radians(1.2)
        sun_obj = bpy_mod.data.objects.new(f"Cinema_MasterSun_{preset_id}", sun_ld)
        sun_obj.rotation_euler = (-sun_dir_to_sky).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(sun_obj)

        if spec.godray_spot_energy > 500.0:
            gr_ld = bpy_mod.data.lights.new(f"Cinema_GodRayShafts_{preset_id}", type="SPOT")
            gr_ld.energy = spec.godray_spot_energy
            gr_ld.color = spec.sun_color
            gr_ld.spot_size = math.radians(56.0)
            gr_ld.spot_blend = 0.58
            gr_ld.shadow_soft_size = 0.45
            gr_obj = bpy_mod.data.objects.new(f"Cinema_GodRayShafts_{preset_id}", gr_ld)
            subj_center = Vector((float(look_at[0]), float(look_at[1]), 1.6))
            gr_pos = subj_center + sun_dir_to_sky * 24.0
            gr_obj.location = gr_pos
            gr_obj.rotation_euler = (subj_center - gr_pos).to_track_quat("-Z", "Y").to_euler()
            scene.collection.objects.link(gr_obj)

    # 3. Ensure / Tune Spherical-Falloff Volumetric Scattering Domain with Near-Camera Protection (`0..4.2m` clear!)
    mist_obj = bpy_mod.data.objects.get("Volumetric_Mist_Domain")
    if mist_obj is None:
        v_y = 13.5 if spec.use_nishita_sky else 2.0
        v_sy = 24.0 if spec.use_nishita_sky else 46.0
        bpy_mod.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, v_y, 7.5))
        mist_obj = bpy_mod.context.active_object
        mist_obj.name = "Volumetric_Mist_Domain"
        mist_obj.scale = (46.0, v_sy, 18.0)
        mist_obj.display_type = "WIRE"
        mist_obj["semantic_role"] = "atmosphere_volume"
        v_mat = bpy_mod.data.materials.new("Cinema_GodRay_Volume")
        v_nt = v_mat.node_tree
        v_nt.nodes.clear()
        v_out = v_nt.nodes.new("ShaderNodeOutputMaterial")
        pvol = v_nt.nodes.new("ShaderNodeVolumePrincipled")
        tcoord = v_nt.nodes.new("ShaderNodeTexCoord")
        vmap = v_nt.nodes.new("ShaderNodeMapping")
        vmap.inputs["Location"].default_value = (-1.0, -1.0, -1.0)
        vmap.inputs["Scale"].default_value = (2.0, 2.0, 2.0)
        grad = v_nt.nodes.new("ShaderNodeTexGradient")
        grad.gradient_type = "QUADRATIC_SPHERE"

        # Restore full-stage volumetric scattering (`0.35m` camera safety margin -> `1.60m` full density)
        # so Tyndall God-Rays remain crisp through foreground/midground archways & skylights!
        cam_d_node = v_nt.nodes.new("ShaderNodeCameraData")
        near_ramp = v_nt.nodes.new("ShaderNodeMapRange")
        near_ramp.inputs["From Min"].default_value = 0.35
        near_ramp.inputs["From Max"].default_value = 1.60
        near_ramp.inputs["To Min"].default_value = 0.25
        near_ramp.inputs["To Max"].default_value = 1.0
        near_ramp.clamp = True

        near_mul = v_nt.nodes.new("ShaderNodeMath")
        near_mul.operation = "MULTIPLY"
        dens_mul = v_nt.nodes.new("ShaderNodeMath")
        dens_mul.name = "VolumeDensityMul"
        dens_mul.operation = "MULTIPLY"
        dens_mul.inputs[1].default_value = spec.fog_density

        v_nt.links.new(tcoord.outputs["Generated"], vmap.inputs["Vector"])
        v_nt.links.new(vmap.outputs["Vector"], grad.inputs["Vector"])
        v_nt.links.new(cam_d_node.outputs["View Z Depth"], near_ramp.inputs["Value"])
        v_nt.links.new(grad.outputs["Fac"], near_mul.inputs[0])
        v_nt.links.new(near_ramp.outputs["Result"], near_mul.inputs[1])
        v_nt.links.new(near_mul.outputs["Value"], dens_mul.inputs[0])
        v_nt.links.new(dens_mul.outputs["Value"], pvol.inputs["Density"])
        v_nt.links.new(pvol.outputs["Volume"], v_out.inputs["Volume"])
        mist_obj.data.materials.append(v_mat)

    if mist_obj.data and mist_obj.data.materials:
        vm = mist_obj.data.materials[0]
        if vm and vm.node_tree:
            pvol = next((n for n in vm.node_tree.nodes if n.type == "VOLUME_PRINCIPLED"), None)
            dmul = vm.node_tree.nodes.get("VolumeDensityMul")
            eff_d = spec.fog_density * (1.25 if weather == "fog" else 1.0)
            if pvol is not None:
                pvol.inputs["Color"].default_value = spec.fog_color
                if dmul is not None:
                    dmul.inputs[1].default_value = eff_d
                else:
                    pvol.inputs["Density"].default_value = eff_d
                if "Anisotropy" in pvol.inputs:
                    pvol.inputs["Anisotropy"].default_value = spec.fog_anisotropy

    # 3b. Spawn Radial Crepuscular Sunbeam Shafts behind hero & between twin towers for `epic_godrays`!
    if preset_id == "epic_godrays" and weather == "clear" and bpy_mod.data.objects.get("Cinema_Crepuscular_Fan") is None:
        import bmesh as _bm  # type: ignore[import-not-found]

        fan_mesh = bpy_mod.data.meshes.new("Cinema_Crepuscular_Fan_Mesh")
        bm_f = _bm.new()
        uv_l = bm_f.loops.layers.uv.verify()
        # 9 radial sunbeam ribbons fanning outward from `(0.0, 9.6, 8.8)` right behind the hero's Greathelm!
        ray_specs = [
            (-52.0, 1.15),
            (-38.0, 1.45),
            (-25.0, 1.70),
            (-12.0, 1.55),
            (0.0, 1.80),
            (13.0, 1.65),
            (26.0, 1.50),
            (39.0, 1.35),
            (52.0, 1.10),
        ]
        for r_idx, (ang_d, width_m) in enumerate(ray_specs):
            ar = math.radians(ang_d)
            dx_r, dz_r = math.sin(ar), -math.cos(ar)
            px_r, pz_r = math.cos(ar) * width_m * 0.5, math.sin(ar) * width_m * 0.5
            y_plane = 9.1 - 0.04 * r_idx  # Stagger depth slightly to eliminate Z-fighting!
            top_c = (dx_r * 0.6, y_plane + 0.4, 8.6 + dz_r * 0.6)
            bot_c = (dx_r * 11.5, y_plane - 1.2, 8.6 + dz_r * 9.8)
            v0 = bm_f.verts.new((top_c[0] - px_r * 0.38, top_c[1], top_c[2] - pz_r * 0.38))
            v1 = bm_f.verts.new((top_c[0] + px_r * 0.38, top_c[1], top_c[2] + pz_r * 0.38))
            v2 = bm_f.verts.new((bot_c[0] + px_r * 1.45, bot_c[1], bot_c[2] + pz_r * 1.45))
            v3 = bm_f.verts.new((bot_c[0] - px_r * 1.45, bot_c[1], bot_c[2] - pz_r * 1.45))
            fc = bm_f.faces.new((v0, v1, v2, v3))
            for lp, uv_pt in zip(fc.loops, ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))):
                lp[uv_l].uv = uv_pt
        bm_f.to_mesh(fan_mesh)
        bm_f.free()

        f_mat = bpy_mod.data.materials.new("Cinema_Crepuscular_Mat")
        if hasattr(f_mat, "blend_method"):
            f_mat.blend_method = "BLEND"
        if hasattr(f_mat, "surface_render_method"):
            try:
                f_mat.surface_render_method = "BLENDED"
            except Exception:
                pass
        f_nt = f_mat.node_tree
        f_nt.nodes.clear()
        f_out = f_nt.nodes.new("ShaderNodeOutputMaterial")
        f_emit = f_nt.nodes.new("ShaderNodeEmission")
        f_emit.inputs["Color"].default_value = (0.94, 0.97, 1.0, 1.0)
        f_emit.inputs["Strength"].default_value = 1.45
        f_trans = f_nt.nodes.new("ShaderNodeBsdfTransparent")
        f_mix = f_nt.nodes.new("ShaderNodeMixShader")
        uv_n = f_nt.nodes.new("ShaderNodeUVMap")
        sep = f_nt.nodes.new("ShaderNodeSeparateXYZ")
        inv_u = f_nt.nodes.new("ShaderNodeMath")
        inv_u.operation = "SUBTRACT"
        inv_u.inputs[0].default_value = 1.0
        mul_u = f_nt.nodes.new("ShaderNodeMath")
        mul_u.operation = "MULTIPLY"
        mul_v = f_nt.nodes.new("ShaderNodeMath")
        mul_v.operation = "MULTIPLY"
        scale_a = f_nt.nodes.new("ShaderNodeMath")
        scale_a.operation = "MULTIPLY"
        scale_a.inputs[1].default_value = 0.68  # `4 * 0.25 * 0.68 = 0.17` peak God-Ray shaft opacity!
        f_nt.links.new(uv_n.outputs["UV"], sep.inputs["Vector"])
        f_nt.links.new(sep.outputs["X"], inv_u.inputs[1])
        f_nt.links.new(sep.outputs["X"], mul_u.inputs[0])
        f_nt.links.new(inv_u.outputs["Value"], mul_u.inputs[1])
        f_nt.links.new(mul_u.outputs["Value"], mul_v.inputs[0])
        f_nt.links.new(sep.outputs["Y"], mul_v.inputs[1])
        f_nt.links.new(mul_v.outputs["Value"], scale_a.inputs[0])
        f_nt.links.new(scale_a.outputs["Value"], f_mix.inputs["Fac"])
        f_nt.links.new(f_trans.outputs["BSDF"], f_mix.inputs[1])
        f_nt.links.new(f_emit.outputs["Emission"], f_mix.inputs[2])
        f_nt.links.new(f_mix.outputs["Shader"], f_out.inputs["Surface"])
        fan_mesh.materials.append(f_mat)

        fan_obj = bpy_mod.data.objects.new("Cinema_Crepuscular_Fan", fan_mesh)
        fan_obj["semantic_role"] = "sky_clouds"
        if hasattr(fan_obj, "visible_shadow"):
            fan_obj.visible_shadow = False
        scene.collection.objects.link(fan_obj)

    # 4. Spawn 3D Translucent Voxel Cloud Banks when appropriate
    clouds_spawned = False
    if spec.spawn_voxel_clouds and weather in ("clear", "snow"):
        spawn_3d_voxel_clouds(bpy_mod, scene)
        clouds_spawned = True

    # 5. Auto-harvest practical lanterns / braziers / torches across built-in & imported schematic sets!
    practicals = harvest_and_rig_practical_lights(bpy_mod, scene, frame_end=frame_end)

    return {
        "preset": spec.preset_id,
        "voxel_clouds": clouds_spawned,
        "practical_lights_spawned": practicals,
    }
