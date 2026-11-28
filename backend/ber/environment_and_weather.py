"""Blender 5.3 Compositor Bloom, Terminal-Velocity Weather & Safe Pure-Python OBJ Importer.

Extracted from `backend/ber/executor.py` to modularize environment & post-FX setup while keeping
100% stdlib + `bpy / bmesh / mathutils` isolation inside portable Blender 5.3.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from backend.physics.rigidbody_and_weather import WEATHER_PROFILES


def setup_compositor_bloom(bpy_mod: Any, scene: Any) -> None:
    """Configure native Blender 5.3 `CompositorNodeTree` Fog-Glow Bloom & subtle Optical Dispersion."""
    try:
        if os.name != "nt" and not os.environ.get("DISPLAY") and hasattr(scene.render, "compositor_device"):
            try:
                scene.render.compositor_device = "CPU"
            except Exception:
                pass
        if hasattr(scene, "compositing_node_group"):
            if hasattr(scene.render, "use_compositing"):
                scene.render.use_compositing = True
            ng = bpy_mod.data.node_groups.new("VAS_CinemaCompositor", "CompositorNodeTree")
            ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            rl = ng.nodes.new("CompositorNodeRLayers")
            glare = ng.nodes.new("CompositorNodeGlare")
            out_n = ng.nodes.new("NodeGroupOutput")

            if hasattr(glare, "glare_type"):
                glare.glare_type = "FOG_GLOW"
            if "Type" in glare.inputs:
                try:
                    glare.inputs["Type"].default_value = "Fog Glow"
                except Exception:
                    pass
            if "Threshold" in glare.inputs:
                glare.inputs["Threshold"].default_value = 1.15
            if "Strength" in glare.inputs:
                glare.inputs["Strength"].default_value = 0.42
            if "Size" in glare.inputs:
                try:
                    glare.inputs["Size"].default_value = 0.55
                except Exception:
                    pass

            try:
                lens = ng.nodes.new("CompositorNodeLensdist")
                if "Dispersion" in lens.inputs:
                    lens.inputs["Dispersion"].default_value = 0.004
                elif "Distortion" in lens.inputs and len(lens.inputs) > 2:
                    lens.inputs[2].default_value = 0.004
                ng.links.new(rl.outputs["Image"], glare.inputs["Image"])
                ng.links.new(glare.outputs["Image"], lens.inputs["Image"])
                ng.links.new(lens.outputs["Image"], out_n.inputs["Image"])
            except Exception:
                ng.links.new(rl.outputs["Image"], glare.inputs["Image"])
                ng.links.new(glare.outputs["Image"], out_n.inputs["Image"])

            scene.compositing_node_group = ng
            return

        scene.use_nodes = True
        nt = getattr(scene, "node_tree", None)
        if nt is not None and hasattr(nt, "nodes"):
            rl = next((n for n in nt.nodes if n.type == "R_LAYERS"), None)
            comp = next((n for n in nt.nodes if n.type == "COMPOSITE"), None)
            if rl is not None and comp is not None:
                glare = nt.nodes.new("CompositorNodeGlare")
                if hasattr(glare, "glare_type"):
                    glare.glare_type = "FOG_GLOW"
                if hasattr(glare, "threshold"):
                    glare.threshold = 1.15
                nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
                nt.links.new(glare.outputs["Image"], comp.inputs["Image"])
    except Exception:
        pass


def setup_universal_weather(
    bpy_mod: Any,
    scene: Any,
    weather: str,
    fps: int,
    frame_end: int,
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_action_fn: Callable[[Any, Any], None],
) -> None:
    """Spawn universal terminal-velocity procedural weather (`rain` 8.8m/s, `snow` 1.28m/s, `embers` +0.92m/s)."""
    legacy_rain = bpy_mod.data.objects.get("Rain_Streaks")
    if legacy_rain is not None:
        legacy_rain.hide_render = True
        legacy_rain.hide_viewport = True

    spec = WEATHER_PROFILES.get(weather)
    if spec is None:
        return

    import bmesh  # type: ignore[import-not-found]
    from mathutils import Matrix  # type: ignore[import-not-found]

    try:
        scene.render.use_motion_blur = True
        scene.render.motion_blur_shutter = spec.motion_blur_shutter
    except Exception:
        pass

    rng = random.Random(202611 + sum(ord(c) for c in weather))
    tile_h = spec.tile_height_m
    tile_mesh = bpy_mod.data.meshes.new(f"Weather_{weather}_TileMesh")
    bm = bmesh.new()
    sx, sy, sz = spec.particle_scale_xyz
    rot_m = Matrix.Rotation(math.radians(spec.slant_deg_y), 3, "Y") if abs(spec.slant_deg_y) > 0.1 else None
    for _ in range(spec.particle_count):
        px = rng.uniform(-8.5, 8.5)
        py = rng.uniform(-11.5, 4.5)
        pz = rng.uniform(0.0, tile_h)
        ret = bmesh.ops.create_cube(bm, size=1.0)
        vs = ret["verts"]
        bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=vs)
        if rot_m is not None:
            bmesh.ops.rotate(bm, cent=(0.0, 0.0, 0.0), matrix=rot_m, verts=vs)
        bmesh.ops.translate(bm, vec=(px, py, pz), verts=vs)
    bm.to_mesh(tile_mesh)
    bm.free()

    w_mat = bpy_mod.data.materials.new(f"Weather_{weather}_Mat")
    bsdf = w_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = spec.albedo_rgba
        bsdf.inputs["Roughness"].default_value = 0.15
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = spec.emission_rgba
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = spec.emission_strength
    tile_mesh.materials.append(w_mat)

    vx, vy, vz = spec.velocity_xyz_m_s
    dur_sec = max(1, frame_end - 1) / float(max(12, fps))
    total_dz = vz * dur_sec
    n_tiles = max(2, int(math.ceil(abs(total_dz) / tile_h)) + 2)

    conveyor = bpy_mod.data.objects.new(f"Weather_Conveyor_{weather}", None)
    conveyor["semantic_role"] = "weather_conveyor"
    scene.collection.objects.link(conveyor)

    for k in range(-1, n_tiles):
        z_offset = (k * tile_h) if vz < 0 else (-k * tile_h)
        inst = bpy_mod.data.objects.new(f"Weather_{weather}_Tile_{k + 1}", tile_mesh)
        inst["semantic_role"] = f"weather_{weather}"
        inst.location = (0.0, 0.0, z_offset)
        inst.parent = conveyor
        scene.collection.objects.link(inst)

    act = bpy_mod.data.actions.new(name=f"BER_Weather_{weather}")
    fc_x = new_fcurve_fn(act, "location", 0)
    fc_y = new_fcurve_fn(act, "location", 1)
    fc_z = new_fcurve_fn(act, "location", 2)
    bind_action_fn(conveyor, act)

    if spec.swirl_amp_m > 1e-3:
        for f in range(1, frame_end + 1, 4):
            t_s = (f - 1) / float(max(12, fps))
            sw_x = vx * t_s + spec.swirl_amp_m * math.sin(t_s * 1.65)
            sw_y = vy * t_s + spec.swirl_amp_m * 0.75 * math.cos(t_s * 1.25)
            for fc_i, val_i in ((fc_x, sw_x), (fc_y, sw_y)):
                fc_i.keyframe_points.insert(f, val_i).interpolation = "BEZIER"
        if frame_end % 4 != 1:
            t_s = dur_sec
            fc_x.keyframe_points.insert(frame_end, vx * t_s + spec.swirl_amp_m * math.sin(t_s * 1.65)).interpolation = "BEZIER"
            fc_y.keyframe_points.insert(frame_end, vy * t_s + spec.swirl_amp_m * 0.75 * math.cos(t_s * 1.25)).interpolation = "BEZIER"
    else:
        for fc_i, v_comp in ((fc_x, vx), (fc_y, vy)):
            fc_i.keyframe_points.insert(1, 0.0).interpolation = "LINEAR"
            fc_i.keyframe_points.insert(max(2, frame_end), v_comp * dur_sec).interpolation = "LINEAR"

    fc_z.keyframe_points.insert(1, 0.0).interpolation = "LINEAR"
    fc_z.keyframe_points.insert(max(2, frame_end), total_dz).interpolation = "LINEAR"


def load_obj_into_scene(
    bpy_mod: Any,
    scene: Any,
    obj_path: Path,
    instance_id: str,
    asset_id: str,
    role: str,
) -> Any:
    """Pure-Python safe OBJ+MTL mesh importer with full UVMap, LabPBR/Auto-PBR & EEVEE Micro-Bevel support."""
    verts: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    faces: List[List[int]] = []
    face_uv_idxs: List[List[Optional[int]]] = []
    face_mats: List[str] = []
    mat_colors: Dict[str, Tuple[float, float, float, float]] = {}
    mat_textures: Dict[str, Dict[str, Path]] = {}
    mat_alpha_cutout: Dict[str, bool] = {}

    mtl_path = obj_path.with_suffix(".mtl")
    src_dir = obj_path.parent.resolve()
    if mtl_path.is_file():
        cur_m = None
        for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            low = s.lower()
            if s.startswith("newmtl "):
                cur_m = s[7:].strip()
            elif s.startswith("Kd ") and cur_m:
                parts = s.split()
                if len(parts) >= 4:
                    mat_colors[cur_m] = (float(parts[1]), float(parts[2]), float(parts[3]), 1.0)
            elif cur_m and low.startswith(("map_kd ", "map_kn ", "norm ", "map_bump ", "bump ", "map_pr ", "map_ns ", "map_pm ", "map_ke ")):
                tex_name = Path(s.split()[-1].replace("\\", "/")).name
                cand_tex = (src_dir / tex_name).resolve()
                if not cand_tex.is_file() and (src_dir / "tex" / tex_name).is_file():
                    cand_tex = (src_dir / "tex" / tex_name).resolve()
                if cand_tex.is_file() and (cand_tex.parent == src_dir or cand_tex.parent == (src_dir / "tex").resolve()):
                    slots = mat_textures.setdefault(cur_m, {})
                    if low.startswith("map_kd "):
                        slots["kd"] = cand_tex
                    elif low.startswith(("map_kn ", "norm ", "map_bump ", "bump ")):
                        slots["n"] = cand_tex
                    elif low.startswith("map_pr "):
                        slots["r"] = cand_tex
                    elif low.startswith("map_ns "):
                        slots["s"] = cand_tex
                    elif low.startswith("map_pm "):
                        slots["m"] = cand_tex
                    elif low.startswith("map_ke "):
                        slots["e"] = cand_tex
            elif low.startswith("map_d ") and cur_m:
                mat_alpha_cutout[cur_m] = True

    active_m = "default"
    for line in obj_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("v "):
            p = s.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif s.startswith("vt "):
            p = s.split()
            if len(p) >= 3:
                uvs.append((float(p[1]), float(p[2])))
        elif s.startswith("usemtl "):
            active_m = s[7:].strip()
        elif s.startswith("f "):
            v_is: List[int] = []
            t_is: List[Optional[int]] = []
            for tok in s.split()[1:]:
                segs = tok.split("/")
                vi = int(segs[0])
                v_is.append(vi - 1 if vi > 0 else len(verts) + vi)
                if len(segs) >= 2 and segs[1]:
                    ti = int(segs[1])
                    t_is.append(ti - 1 if ti > 0 else len(uvs) + ti)
                else:
                    t_is.append(None)
            if len(v_is) >= 3:
                faces.append(v_is)
                face_uv_idxs.append(t_is)
                face_mats.append(active_m)

    mesh = bpy_mod.data.meshes.new(f"Mesh_{instance_id}")
    mesh.from_pydata(verts, [], faces)
    mesh.update()

    if uvs and any(any(ti is not None for ti in f_uv) for f_uv in face_uv_idxs):
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for poly, f_uv in zip(mesh.polygons, face_uv_idxs):
            for loop_idx, ti in zip(poly.loop_indices, f_uv):
                if ti is not None and 0 <= ti < len(uvs):
                    uv_layer.data[loop_idx].uv = uvs[ti]

    loaded_imgs: Dict[Tuple[Path, bool], Any] = {}
    mat_slot_map: Dict[str, int] = {}

    def _get_img(p: Path, non_color: bool = False) -> Any:
        key = (p, non_color)
        img = loaded_imgs.get(key)
        if img is None:
            img = bpy_mod.data.images.load(str(p))
            if non_color:
                try:
                    img.colorspace_settings.name = "Non-Color"
                except Exception:
                    pass
            try:
                img.pack()
            except Exception:
                pass
            loaded_imgs[key] = img
        return img

    for m_name in sorted(set(face_mats)):
        bmat = bpy_mod.data.materials.new(name=f"{asset_id}_{m_name}")
        nt = bmat.node_tree
        nodes, links = nt.nodes, nt.links
        bsdf = nodes.get("Principled BSDF")
        m_low = m_name.lower()
        is_cutout = mat_alpha_cutout.get(m_name, False) or any(
            k in m_low for k in ("cutout", "leaf", "leaves", "glass", "door", "bars", "grass", "torch")
        )
        is_glitch = "glitch" in m_low or "missing" in m_low
        is_emissive = is_glitch or "emissive" in m_low or any(k in m_low for k in ("torch", "lantern", "glow", "lava"))
        if is_cutout and hasattr(bmat, "surface_render_method"):
            try:
                bmat.surface_render_method = "DITHERED"
            except Exception:
                pass
        if bsdf:
            bsdf.inputs["Base Color"].default_value = mat_colors.get(m_name, (0.55, 0.55, 0.58, 1.0))
            bsdf.inputs["Roughness"].default_value = 0.80
            m_slots = mat_textures.get(m_name, {})
            tex_p = m_slots.get("kd")
            if tex_p is not None:
                for suffix, key_s in (("_n", "n"), ("_r", "r"), ("_s", "s"), ("_m", "m"), ("_e", "e")):
                    if key_s not in m_slots:
                        cp = tex_p.parent / f"{tex_p.stem}{suffix}.png"
                        if cp.is_file():
                            m_slots[key_s] = cp

                tnode = nodes.new("ShaderNodeTexImage")
                tnode.image = _get_img(tex_p, False)
                tnode.interpolation = "Closest"
                links.new(tnode.outputs["Color"], bsdf.inputs["Base Color"])
                if is_cutout and "Alpha" in tnode.outputs and "Alpha" in bsdf.inputs:
                    links.new(tnode.outputs["Alpha"], bsdf.inputs["Alpha"])

                if "n" in m_slots:
                    ntex = nodes.new("ShaderNodeTexImage")
                    ntex.image = _get_img(m_slots["n"], True)
                    ntex.interpolation = "Closest"
                    nmap = nodes.new("ShaderNodeNormalMap")
                    nmap.inputs["Strength"].default_value = 0.85
                    links.new(ntex.outputs["Color"], nmap.inputs["Color"])
                    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
                if "r" in m_slots:
                    rtex = nodes.new("ShaderNodeTexImage")
                    rtex.image = _get_img(m_slots["r"], True)
                    rtex.interpolation = "Closest"
                    links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])
                elif "s" in m_slots:
                    stex = nodes.new("ShaderNodeTexImage")
                    stex.image = _get_img(m_slots["s"], True)
                    stex.interpolation = "Closest"
                    inv_n = nodes.new("ShaderNodeInvert")
                    links.new(stex.outputs["Color"], inv_n.inputs["Color"])
                    links.new(inv_n.outputs["Color"], bsdf.inputs["Roughness"])
                if "m" in m_slots and "Metallic" in bsdf.inputs:
                    mtex = nodes.new("ShaderNodeTexImage")
                    mtex.image = _get_img(m_slots["m"], True)
                    mtex.interpolation = "Closest"
                    links.new(mtex.outputs["Color"], bsdf.inputs["Metallic"])

                if "n" not in m_slots or ("r" not in m_slots and "s" not in m_slots):
                    bw = nodes.new("ShaderNodeRGBToBW")
                    links.new(tnode.outputs["Color"], bw.inputs["Color"])
                    if "n" not in m_slots and "Normal" in bsdf.inputs:
                        bmp = nodes.new("ShaderNodeBump")
                        bmp.inputs["Strength"].default_value = 0.38
                        bmp.inputs["Distance"].default_value = 0.028
                        links.new(bw.outputs["Val"], bmp.inputs["Height"])
                        links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
                    if "r" not in m_slots and "s" not in m_slots and "Roughness" in bsdf.inputs:
                        mr = nodes.new("ShaderNodeMapRange")
                        is_sm = any(k in m_low for k in ("stone", "cobble", "brick", "iron", "gold", "diamond", "metal", "deepslate"))
                        is_fol = any(k in m_low for k in ("leaf", "leaves", "grass", "dirt", "soil", "sand"))
                        mr.inputs["From Min"].default_value = 0.08
                        mr.inputs["From Max"].default_value = 0.82
                        mr.inputs["To Min"].default_value = 0.86
                        mr.inputs["To Max"].default_value = 0.36 if is_sm else (0.54 if is_fol else 0.44)
                        mr.clamp = True
                        links.new(bw.outputs["Val"], mr.inputs["Value"])
                        links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

                if is_emissive and "Emission Color" in bsdf.inputs:
                    if "e" in m_slots:
                        etex = nodes.new("ShaderNodeTexImage")
                        etex.image = _get_img(m_slots["e"], False)
                        etex.interpolation = "Closest"
                        links.new(etex.outputs["Color"], bsdf.inputs["Emission Color"])
                    else:
                        links.new(tnode.outputs["Color"], bsdf.inputs["Emission Color"])
                    bsdf.inputs["Emission Strength"].default_value = 3.2 if is_glitch else 4.2
                    bmat["vas_ao_upgraded"] = True

        mat_slot_map[m_name] = len(mesh.materials)
        mesh.materials.append(bmat)

    for poly, m_name in zip(mesh.polygons, face_mats):
        poly.material_index = mat_slot_map[m_name]

    obj = bpy_mod.data.objects.new(instance_id, mesh)
    obj["vsdl_instance_id"] = instance_id
    obj["asset_id"] = asset_id
    obj["semantic_role"] = role
    if len(faces) <= 120000 and role != "sky_clouds":
        try:
            bev = obj.modifiers.new("VAS_MicroBevel", "BEVEL")
            bev.width = 0.006
            bev.segments = 1
            bev.limit_method = "ANGLE"
            bev.angle_limit = math.radians(68.0)
        except Exception:
            pass
    scene.collection.objects.link(obj)
    return obj
