"""GPU Shader Wind Sway & Fluttering Medieval War Banners (`Songs of War` Living World Atmosphere).

Solves Gap #5B — Makes trees, pine needles, grass, and citadel war banners breathe in the wind:
1. `apply_global_shader_wind_sway`:
   - Scans scene materials matching foliage (`pine`, `leaf`, `leaves`, `grass`, `moss`, `vine`)
     and cloth (`tabard`, `cloak`, `banner`), injecting an animated world-space travelling
     `ShaderNodeTexWave` normal/bump sway driven by scene frame time (`1..frame_end`)!
2. `spawn_fluttering_fortress_banners`:
   - Spawns articulated 3-segment crimson/azure heraldic voxel war banners hanging from fortress/courtyard
     walls that ripple continuously in the breeze!

Pure Python stdlib + `bpy / bmesh / mathutils` — 100% safe inside isolated Blender 5.3!
"""

from __future__ import annotations

import math
from typing import Any, Callable, Tuple


def apply_global_shader_wind_sway(
    bpy_mod: Any,
    scene: Any,
    weather: str = "clear",
    fps: int = 24,
    frame_end: int = 48,
) -> int:
    """Animate travelling wind-gust normal/foliage shimmer across all foliage & cloth materials in `scene`."""
    wind_speed = 2.6 if weather in ("rain", "snow", "embers") else 1.35
    upgraded = 0

    for mat in bpy_mod.data.materials:
        if not mat or not mat.node_tree or mat.get("vas_wind_upgraded"):
            continue
        m_low = mat.name.lower()
        is_foliage = any(k in m_low for k in ("pine", "leaf", "leaves", "grass", "foliage", "vine"))
        is_cloth = any(k in m_low for k in ("tabard", "cloak", "banner", "cape"))
        if not (is_foliage or is_cloth):
            continue

        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is None or "Normal" not in bsdf.inputs:
            continue

        try:
            tex_coord = nt.nodes.new("ShaderNodeTexCoord")
            mapping = nt.nodes.new("ShaderNodeMapping")
            wave_n = nt.nodes.new("ShaderNodeTexWave")
            bump_n = nt.nodes.new("ShaderNodeBump")

            wave_n.inputs["Scale"].default_value = 0.85 if is_foliage else 1.45
            wave_n.inputs["Distortion"].default_value = 2.2
            bump_n.inputs["Strength"].default_value = 0.22 if is_foliage else 0.16
            bump_n.inputs["Distance"].default_value = 0.06

            # Preserve existing Normal chain if PBR bump is already connected!
            if bsdf.inputs["Normal"].is_linked:
                old_src = bsdf.inputs["Normal"].links[0].from_socket
                nt.links.new(old_src, bump_n.inputs["Normal"])

            nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
            nt.links.new(mapping.outputs["Vector"], wave_n.inputs["Vector"])
            nt.links.new(wave_n.outputs["Fac"], bump_n.inputs["Height"])
            nt.links.new(bump_n.outputs["Normal"], bsdf.inputs["Normal"])

            # Keyframe `mapping.inputs["Location"]` linearly across `1..frame_end` so wind travels smoothly!
            dur_s = max(1, frame_end - 1) / float(max(12, fps))
            loc_in = mapping.inputs["Location"]
            loc_in.default_value = (0.0, 0.0, 0.0)
            loc_in.keyframe_insert(data_path="default_value", frame=1)
            loc_in.default_value = (wind_speed * dur_s, wind_speed * 0.65 * dur_s, 0.25 * dur_s)
            loc_in.keyframe_insert(data_path="default_value", frame=max(2, frame_end))

            mat["vas_wind_upgraded"] = True
            upgraded += 1
        except Exception:
            continue

    return upgraded


def spawn_fluttering_fortress_banners(
    bpy_mod: Any,
    scene: Any,
    env_asset_id: str,
    weather: str,
    fps: int,
    frame_end: int,
    bind_action_fn: Callable[[Any, Any], None],
    new_fcurve_fn: Callable[[Any, str, int], Any],
) -> int:
    """Attach 3-panel fluttering heraldic war banners onto `fortress_gate_011` / `courtyard_001` towers!"""
    env_low = (env_asset_id or "").lower()
    if "fortress" in env_low:
        mounts = [(-2.85, 9.55, 4.55, (0.14, 0.28, 0.56, 1.0)), (3.55, 9.55, 4.55, (0.14, 0.28, 0.56, 1.0))]
    elif "courtyard" in env_low:
        mounts = [(-3.6, 5.6, 3.6, (0.58, 0.12, 0.14, 1.0)), (3.6, 5.6, 3.6, (0.58, 0.12, 0.14, 1.0))]
    else:
        return 0

    import bmesh  # type: ignore[import-not-found]

    gust = 1.65 if weather in ("rain", "snow", "embers") else 1.0
    spawned = 0

    for b_idx, (bx, by, bz, rgba) in enumerate(mounts):
        mat = bpy_mod.data.materials.new(name=f"VAS_WarBannerMat_{b_idx}")
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = 0.80

        trim_mat = bpy_mod.data.materials.new(name=f"VAS_WarBannerGold_{b_idx}")
        tbsdf = trim_mat.node_tree.nodes.get("Principled BSDF")
        if tbsdf:
            tbsdf.inputs["Base Color"].default_value = (0.88, 0.70, 0.24, 1.0)
            tbsdf.inputs["Metallic"].default_value = 0.78
            tbsdf.inputs["Roughness"].default_value = 0.28

        parent_piv = None
        for seg_i in range(3):
            seg_h = 0.72
            w_seg = 0.68 if seg_i < 2 else 0.46  # Tapered swallowtail heraldic tip!
            piv = bpy_mod.data.objects.new(f"VAS_BannerPivot_{b_idx}_{seg_i}", None)
            scene.collection.objects.link(piv)
            if parent_piv is None:
                piv.location = (bx, by, bz)
            else:
                piv.parent = parent_piv
                piv.location = (0.0, 0.0, -seg_h)

            m = bpy_mod.data.meshes.new(f"VAS_BannerMesh_{b_idx}_{seg_i}")
            bm = bmesh.new()
            r1 = bmesh.ops.create_cube(bm, size=1.0)
            bmesh.ops.scale(bm, vec=(w_seg, 0.04, seg_h), verts=r1["verts"])
            bmesh.ops.translate(bm, vec=(0.0, 0.0, -seg_h * 0.5), verts=r1["verts"])
            bm.to_mesh(m)
            bm.free()
            m.materials.append(mat)

            mo = bpy_mod.data.objects.new(f"VAS_BannerCloth_{b_idx}_{seg_i}", m)
            mo["semantic_role"] = "fluttering_banner"
            mo.parent = piv
            scene.collection.objects.link(mo)

            # Travelling harmonic wind wave down segments `0 -> 1 -> 2`!
            act = bpy_mod.data.actions.new(name=f"VAS_BannerWave_{b_idx}_{seg_i}")
            fc_rx = new_fcurve_fn(act, "rotation_euler", 0)
            fc_ry = new_fcurve_fn(act, "rotation_euler", 1)
            for f in range(1, frame_end + 1, 2):
                t = (f - 1) / float(max(12, fps))
                ph = t * 4.4 - seg_i * 0.95 + b_idx * 0.8
                ang_x = (6.5 + seg_i * 5.2) * gust * math.sin(ph) + 4.0 * gust
                ang_y = (2.5 + seg_i * 2.4) * gust * math.cos(ph * 0.75)
                fc_rx.keyframe_points.insert(float(f), math.radians(ang_x)).interpolation = "BEZIER"
                fc_ry.keyframe_points.insert(float(f), math.radians(ang_y)).interpolation = "BEZIER"
            bind_action_fn(piv, act)
            parent_piv = piv

        spawned += 1

    return spawned
