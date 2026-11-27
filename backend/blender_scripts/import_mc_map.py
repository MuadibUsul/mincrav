"""Automated Mineways / Minecraft Anvil `.obj` -> Cinematic Blender 5.3 `.blend` Scene Converter.

Implements modern Blender 5.3 Principled BSDF equivalent of Mineways `blender_mineways.py` + MCprep:
1. Imports Wavefront `.obj` + `.mtl` + `.png` texture atlases and packs all images inside `.blend`.
2. Forces every `ShaderNodeTexImage` to `Closest` interpolation (razor-sharp Minecraft pixels, zero mipmap blur).
3. Configures Alpha Cutout / Hashed transparency for leaves, grass, glass, torches, doors, and
   IOR 1.333 refractive water shader for `Water` / `Stationary_Water`.
4. Auto-detects emissive MC blocks (`torch`, `lantern`, `lava`, `glowstone`, `sea_lantern`, `redstone`, `glow_amber`)
   and enables real PBR emission + optional point lights.
5. Spawns articulated `prop_front_door` + `Door_RedGlow_Light` when `--meta-json` provides semantic door/light coords,
   so VSDL characters can walk up and open doors on imported Minecraft worlds!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import bpy  # type: ignore[import-not-found]
from mathutils import Vector  # type: ignore[import-not-found]

EMISSIVE_KEYWORDS = (
    "torch",
    "lantern",
    "lava",
    "glowstone",
    "sea_lantern",
    "redstone",
    "fire",
    "soul_fire",
    "shroomlight",
    "froglight",
    "glow_amber",
    "glow_cyan",
    "mc_emissive_atlas",
)
GLITCH_KEYWORDS = ("missing", "glitch", "mc_glitch_atlas", "corrupted")
ALPHA_CUTOUT_KEYWORDS = (
    "leaf",
    "leaves",
    "grass",
    "fern",
    "vine",
    "sapling",
    "glass",
    "torch",
    "flower",
    "door",
    "bars",
    "mc_cutout_atlas",
)
WATER_KEYWORDS = ("water", "stationary_water")
VALID_MAP_MOODS = ("night_fog", "daylight", "alpha_dead_fog", "alpha_chiaroscuro", "interior_lantern", "nether_abyss", "end_void")


def export_scene_navgrid_sidecar(
    bpy_mod: Any,
    collection: Any,
    output_blend: Path,
    cell_size: float = 0.50,
) -> Path:
    """Extract an accurate 2.5D `.navgrid.json` sidecar via BVHTree ground & chest raycasting."""
    from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]

    bpy_mod.context.view_layer.update()
    deps = bpy_mod.context.evaluated_depsgraph_get()
    env_bvhs = []
    min_bx, min_by = 1e9, 1e9
    max_bx, max_by = -1e9, -1e9
    for obj in collection.all_objects:
        if obj.type != "MESH" or obj.data is None or obj.get("semantic_role") != "environment":
            continue
        eval_obj = obj.evaluated_get(deps)
        me = eval_obj.to_mesh()
        mw = eval_obj.matrix_world
        verts_w = [mw @ v.co for v in me.vertices]
        polys_w = [tuple(p.vertices) for p in me.polygons if len(p.vertices) >= 3]
        eval_obj.to_mesh_clear()
        if not verts_w or not polys_w:
            continue
        for vw in verts_w:
            min_bx, max_bx = min(min_bx, float(vw.x)), max(max_bx, float(vw.x))
            min_by, max_by = min(min_by, float(vw.y)), max(max_by, float(vw.y))
        env_bvhs.append(BVHTree.FromPolygons(verts_w, polys_w, all_triangles=False))

    floor_z: Dict[tuple[int, int], float] = {}
    blocked_cells: list[list[int]] = []
    if env_bvhs and max_bx >= min_bx:
        gx0 = max(-48, int(math.floor(min_bx / cell_size)))
        gx1 = min(48, int(math.floor(max_bx / cell_size)))
        gy0 = max(-48, int(math.floor(min_by / cell_size)))
        gy1 = min(48, int(math.floor(max_by / cell_size)))
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                cx = (gx + 0.5) * cell_size
                cy = (gy + 0.5) * cell_size
                best_fz: float | None = None
                for eb in env_bvhs:
                    hloc, hnorm, _hi, _hd = eb.ray_cast(Vector((cx, cy, 2.75)), Vector((0.0, 0.0, -1.0)), 5.5)
                    if hloc is not None and (hnorm is None or float(hnorm.z) >= 0.45):
                        z_hit = float(hloc.z)
                        if best_fz is None or z_hit > best_fz:
                            best_fz = z_hit
                fz_val = 0.0 if best_fz is None else round(best_fz, 4)
                if best_fz is not None:
                    floor_z[(gx, gy)] = fz_val
                is_obs = False
                for probe_z in (fz_val + 0.55, fz_val + 1.25):
                    pt = Vector((cx, cy, probe_z))
                    for eb in env_bvhs:
                        nloc, nnorm, _ni, ndist = eb.find_nearest(pt, 0.24)
                        if nloc is not None and ndist < 0.24:
                            if nnorm is not None and float(nnorm.z) > 0.72 and float(nloc.z) <= fz_val + 0.14:
                                continue
                            is_obs = True
                            break
                    if is_obs:
                        break
                if is_obs:
                    blocked_cells.append([gx, gy])

    nav_sidecar = {
        "cell_size": cell_size,
        "heights": [[f"{gx},{gy}", fz] for (gx, gy), fz in sorted(floor_z.items())],
        "blocked": blocked_cells,
    }
    sidecar_path = output_blend.with_suffix(".navgrid.json")
    sidecar_path.write_text(json.dumps(nav_sidecar), encoding="utf-8")
    return sidecar_path


def _find_companion_tex(tex_path: Path, suffix: str) -> Path | None:
    stem = tex_path.stem
    for s in (f"{stem}{suffix}.png", f"{stem}{suffix}.tga", f"{stem}{suffix}.jpg"):
        c = tex_path.parent / s
        if c.is_file():
            return c
    return None


def _upgrade_mc_material_pbr(
    bpy_mod: Any,
    mat: Any,
    tex_dirs: list[Path] | None = None,
) -> None:
    """Universal MC PBR material upgrader: wires companion `_n/_r/_s/_m/_e` maps OR synthesizes Bump + Micro-Roughness."""
    if not getattr(mat, "node_tree", None):
        return
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        return

    m_low = mat.name.lower()
    is_glitch = any(k in m_low for k in GLITCH_KEYWORDS)
    is_emissive = is_glitch or any(k in m_low for k in EMISSIVE_KEYWORDS)
    is_water = any(k in m_low for k in WATER_KEYWORDS)
    is_alpha = any(k in m_low for k in ALPHA_CUTOUT_KEYWORDS)

    if is_water:
        bsdf.inputs["Roughness"].default_value = 0.08
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.333
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = 0.72
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    else:
        bsdf.inputs["Roughness"].default_value = 0.80

    if is_alpha and hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"

    tex_nodes = [n for n in nodes if n.type == "TEX_IMAGE"]
    albedo_node = None
    has_norm = bsdf.inputs.get("Normal") is not None and bsdf.inputs["Normal"].is_linked
    has_rough = bsdf.inputs.get("Roughness") is not None and bsdf.inputs["Roughness"].is_linked
    has_metal = bsdf.inputs.get("Metallic") is not None and bsdf.inputs["Metallic"].is_linked
    has_emit = bsdf.inputs.get("Emission Color") is not None and bsdf.inputs["Emission Color"].is_linked

    for tnode in tex_nodes:
        tnode.interpolation = "Closest"
        img = tnode.image
        if img is None:
            continue
        try:
            img.pack()
        except Exception:
            pass
        iname = (img.name or "").lower()
        fpath_l = (img.filepath or "").lower()
        is_non_color = (
            bsdf.inputs.get("Normal") is not None and any(lk.from_node == tnode for lk in bsdf.inputs["Normal"].links)
        ) or any(
            iname.endswith(s) or fpath_l.endswith(s)
            for s in ("_n.png", "_r.png", "_s.png", "_m.png", "_bump.png", "_rough.png", "_normal.png")
        )
        if is_non_color:
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
        if albedo_node is None and not is_non_color:
            albedo_node = tnode

        # Detect Blender OBJ importer's Roughness-bound `_s.png` (Smoothness -> Invert!) vs `_r.png`
        if any(s in iname or s in fpath_l for s in ("_s.png", "_s.0")):
            if bsdf.inputs.get("Roughness") is not None:
                for lk in list(bsdf.inputs["Roughness"].links):
                    if lk.from_node == tnode:
                        links.remove(lk)
                        inv_n = nodes.new("ShaderNodeInvert")
                        links.new(tnode.outputs["Color"], inv_n.inputs["Color"])
                        links.new(inv_n.outputs["Color"], bsdf.inputs["Roughness"])
                        has_rough = True
                        break

    # Fix Normal link if Blender connected an `_n.png` image directly without `ShaderNodeNormalMap`
    if has_norm and not any(n.type == "NORMAL_MAP" or n.type == "BUMP" for n in nodes):
        for lk in list(bsdf.inputs["Normal"].links):
            if lk.from_node.type == "TEX_IMAGE":
                src_sock = lk.from_socket
                links.remove(lk)
                nmap = nodes.new("ShaderNodeNormalMap")
                nmap.inputs["Strength"].default_value = 0.85
                links.new(src_sock, nmap.inputs["Color"])
                links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    # Search disk for companion LabPBR / Mineways maps (`_n.png`, `_r.png`, `_s.png`, `_m.png`, `_e.png`)
    if albedo_node is not None and albedo_node.image is not None and albedo_node.image.filepath:
        raw_fp = Path(bpy_mod.path.abspath(albedo_node.image.filepath))
        cand_paths = [raw_fp]
        for td in (tex_dirs or []):
            cand_paths.append(td / raw_fp.name)
        base_tex = next((cp for cp in cand_paths if cp.is_file()), None)
        if base_tex is not None:
            if not has_norm:
                np_p = _find_companion_tex(base_tex, "_n")
                if np_p is not None:
                    n_img = bpy_mod.data.images.load(str(np_p), check_existing=True)
                    n_img.colorspace_settings.name = "Non-Color"
                    n_img.pack()
                    n_tex = nodes.new("ShaderNodeTexImage")
                    n_tex.image = n_img
                    n_tex.interpolation = "Closest"
                    nmap = nodes.new("ShaderNodeNormalMap")
                    nmap.inputs["Strength"].default_value = 0.85
                    links.new(n_tex.outputs["Color"], nmap.inputs["Color"])
                    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
                    has_norm = True
            if not has_rough:
                rp = _find_companion_tex(base_tex, "_r")
                sp = _find_companion_tex(base_tex, "_s") if rp is None else None
                if rp is not None:
                    r_img = bpy_mod.data.images.load(str(rp), check_existing=True)
                    r_img.colorspace_settings.name = "Non-Color"
                    r_img.pack()
                    r_tex = nodes.new("ShaderNodeTexImage")
                    r_tex.image = r_img
                    r_tex.interpolation = "Closest"
                    links.new(r_tex.outputs["Color"], bsdf.inputs["Roughness"])
                    has_rough = True
                elif sp is not None:
                    s_img = bpy_mod.data.images.load(str(sp), check_existing=True)
                    s_img.colorspace_settings.name = "Non-Color"
                    s_img.pack()
                    s_tex = nodes.new("ShaderNodeTexImage")
                    s_tex.image = s_img
                    s_tex.interpolation = "Closest"
                    inv_n = nodes.new("ShaderNodeInvert")
                    links.new(s_tex.outputs["Color"], inv_n.inputs["Color"])
                    links.new(inv_n.outputs["Color"], bsdf.inputs["Roughness"])
                    has_rough = True
            if not has_metal and "Metallic" in bsdf.inputs:
                mp_p = _find_companion_tex(base_tex, "_m")
                if mp_p is not None:
                    m_img = bpy_mod.data.images.load(str(mp_p), check_existing=True)
                    m_img.colorspace_settings.name = "Non-Color"
                    m_img.pack()
                    m_tex = nodes.new("ShaderNodeTexImage")
                    m_tex.image = m_img
                    m_tex.interpolation = "Closest"
                    links.new(m_tex.outputs["Color"], bsdf.inputs["Metallic"])
                    has_metal = True
            if not has_emit and is_emissive and "Emission Color" in bsdf.inputs:
                ep_p = _find_companion_tex(base_tex, "_e")
                if ep_p is not None:
                    e_img = bpy_mod.data.images.load(str(ep_p), check_existing=True)
                    e_img.pack()
                    e_tex = nodes.new("ShaderNodeTexImage")
                    e_tex.image = e_img
                    e_tex.interpolation = "Closest"
                    links.new(e_tex.outputs["Color"], bsdf.inputs["Emission Color"])
                    bsdf.inputs["Emission Strength"].default_value = 3.2 if is_glitch else 4.2
                    has_emit = True

    if is_alpha and albedo_node is not None and "Alpha" in albedo_node.outputs and "Alpha" in bsdf.inputs:
        if not bsdf.inputs["Alpha"].is_linked:
            links.new(albedo_node.outputs["Alpha"], bsdf.inputs["Alpha"])

    # Automatic PBR Synthesis when an Albedo texture exists without companion Normal/Roughness!
    if albedo_node is not None and not is_water:
        bw = nodes.new("ShaderNodeRGBToBW")
        links.new(albedo_node.outputs["Color"], bw.inputs["Color"])
        if not has_norm and "Normal" in bsdf.inputs:
            bmp = nodes.new("ShaderNodeBump")
            bmp.inputs["Strength"].default_value = 0.38
            bmp.inputs["Distance"].default_value = 0.028
            links.new(bw.outputs["Val"], bmp.inputs["Height"])
            links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
        if not has_rough and "Roughness" in bsdf.inputs:
            mr = nodes.new("ShaderNodeMapRange")
            is_stone_metal = any(k in m_low for k in ("stone", "cobble", "brick", "iron", "gold", "diamond", "metal", "deepslate", "quartz"))
            is_foliage = any(k in m_low for k in ("leaf", "leaves", "grass", "dirt", "soil", "sand"))
            mr.inputs["From Min"].default_value = 0.08
            mr.inputs["From Max"].default_value = 0.82
            mr.inputs["To Min"].default_value = 0.86
            mr.inputs["To Max"].default_value = 0.36 if is_stone_metal else (0.54 if is_foliage else 0.44)
            mr.clamp = True
            links.new(bw.outputs["Val"], mr.inputs["Value"])
            links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    # AgX Chroma-Preserving Emissive calibration (never wash torches out to white sticks!)
    if is_emissive and "Emission Color" in bsdf.inputs and "Emission Strength" in bsdf.inputs:
        if not bsdf.inputs["Emission Color"].is_linked:
            if albedo_node is not None:
                links.new(albedo_node.outputs["Color"], bsdf.inputs["Emission Color"])
            else:
                bsdf.inputs["Emission Color"].default_value = tuple(bsdf.inputs["Base Color"].default_value)
        if bsdf.inputs["Emission Strength"].default_value < 0.8:
            bsdf.inputs["Emission Strength"].default_value = 3.2 if is_glitch else 4.2
        mat["vas_ao_upgraded"] = True


def convert_obj_to_scene_blend(
    obj_path: Path,
    output_blend: Path,
    mood: str = "night_fog",
    already_centered_zup: bool = False,
    meta_json: Path | None = None,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    asset_id = output_blend.stem

    map_col = bpy.data.collections.new(f"MCMap_{asset_id}")
    scene.collection.children.link(map_col)

    # Import Wavefront OBJ; if `already_centered_zup`, keep Z-up/Y-forward as-is!
    if already_centered_zup:
        bpy.ops.wm.obj_import(filepath=str(obj_path.resolve()), forward_axis="Y", up_axis="Z")
    else:
        bpy.ops.wm.obj_import(filepath=str(obj_path.resolve()))

    imported = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not imported:
        raise RuntimeError(f"No mesh objects found in {obj_path}")

    min_co = Vector((1e9, 1e9, 1e9))
    max_co = Vector((-1e9, -1e9, -1e9))
    for obj in imported:
        obj["asset_id"] = asset_id
        obj["semantic_role"] = "environment"
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        map_col.objects.link(obj)
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            min_co.x, min_co.y, min_co.z = min(min_co.x, w.x), min(min_co.y, w.y), min(min_co.z, w.z)
            max_co.x, max_co.y, max_co.z = max(max_co.x, w.x), max(max_co.y, w.y), max(max_co.z, w.z)

    if not already_centered_zup:
        center_x = (min_co.x + max_co.x) * 0.5
        center_y = (min_co.y + max_co.y) * 0.5
        for obj in imported:
            obj.location.x -= center_x
            obj.location.y -= center_y
            obj.location.z -= min_co.z

    # Attach EEVEE Next physical Micro-Bevel modifier on architectural/environment meshes + Upgrade PBR materials!
    for obj in imported:
        try:
            if obj.data and len(obj.data.polygons) <= 120000 and obj.get("semantic_role") != "sky_clouds":
                if "VAS_MicroBevel" not in obj.modifiers:
                    bev = obj.modifiers.new("VAS_MicroBevel", "BEVEL")
                    bev.width = 0.006
                    bev.segments = 1
                    bev.limit_method = "ANGLE"
                    bev.angle_limit = math.radians(68.0)
        except Exception:
            pass

    tex_dirs = [obj_path.parent.resolve()]
    if (obj_path.parent / "tex").is_dir():
        tex_dirs.append((obj_path.parent / "tex").resolve())
    for mat in bpy.data.materials:
        _upgrade_mc_material_pbr(bpy, mat, tex_dirs=tex_dirs)

    # Spawn real point lights & interactive door pivot if semantic metadata is supplied
    meta: Dict[str, Any] = {}
    if meta_json and meta_json.is_file():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))

    # Optional walkable floor Z-shift (from Mineways or Anvil strata histogram)
    z_shift_meta = float(meta.get("z_shift_m", 0.0))
    if abs(z_shift_meta) > 1e-4:
        for obj in imported:
            obj.location.z += z_shift_meta

    for idx, lspec in enumerate(meta.get("emissive_lights", [])[:12]):
        lx, ly, lz, bname = float(lspec[0]), float(lspec[1]), float(lspec[2]), str(lspec[3])
        ldata = bpy.data.lights.new(f"MC_Light_{idx}", type="POINT")
        ldata.energy = 45.0
        ldata.color = (0.35, 0.85, 1.0) if "soul" in bname or "sea" in bname else (1.0, 0.72, 0.34)
        lobj = bpy.data.objects.new(f"MC_Light_{idx}", ldata)
        lobj.location = (lx, ly, lz)
        map_col.objects.link(lobj)

    doors = meta.get("door_positions", [])
    door_pos = doors[0][:3] if doors else [0.0, 0.0, 0.0]
    door_pivot = bpy.data.objects.new("prop_front_door", None)
    door_pivot.location = (float(door_pos[0]), float(door_pos[1]), float(door_pos[2]))
    door_pivot["asset_id"] = asset_id
    door_pivot["vsdl_instance_id"] = f"{asset_id}.front_door"
    door_pivot["semantic_role"] = "interactive_door"
    map_col.objects.link(door_pivot)

    glow_light = bpy.data.lights.new("Door_RedGlow_Light", type="POINT")
    glow_light.energy = 80.0
    glow_light.color = (1.0, 0.55, 0.28)
    glow_obj = bpy.data.objects.new("Door_RedGlow_Light", glow_light)
    glow_obj.location = (float(door_pos[0]) + 0.5, float(door_pos[1]) + 1.2, float(door_pos[2]) + 1.2)
    glow_obj["semantic_role"] = "interactive_light"
    map_col.objects.link(glow_obj)

    # Atmospheric world + mood-specific volumetric mist & directional key sun
    scene.world = bpy.data.worlds.new(f"World_{mood}")
    w_nt = scene.world.node_tree
    bg = w_nt.nodes.get("Background")
    w_out = w_nt.nodes.get("World Output")
    if mood in ("daylight", "daylight_clear", "epic_godrays", "golden_hour"):
        if bg:
            bg.inputs[0].default_value = (0.48, 0.64, 0.88, 1.0) if mood in ("daylight", "daylight_clear") else (0.28, 0.22, 0.18, 1.0)
            bg.inputs[1].default_value = 0.95 if mood in ("daylight", "daylight_clear") else 0.45
        sun_energy, sun_color = (3.2, (1.0, 0.96, 0.88)) if mood in ("daylight", "daylight_clear") else (3.6, (1.0, 0.82, 0.56))
    elif mood in ("alpha_dead_fog", "alpha_chiaroscuro"):
        if bg:
            bg.inputs[0].default_value = (0.18, 0.24, 0.22, 1.0)
            bg.inputs[1].default_value = 0.08
        sun_energy, sun_color = 2.4, (0.82, 0.90, 0.85)
    elif mood == "interior_lantern":
        if bg:
            bg.inputs[0].default_value = (0.04, 0.03, 0.04, 1.0)
            bg.inputs[1].default_value = 0.06
        sun_energy, sun_color = 2.2, (0.76, 0.84, 0.96)
    elif mood == "nether_abyss":
        if bg:
            bg.inputs[0].default_value = (0.14, 0.025, 0.018, 1.0)
            bg.inputs[1].default_value = 0.65
        sun_energy, sun_color = 1.35, (1.0, 0.42, 0.22)
    elif mood == "end_void":
        if bg:
            bg.inputs[0].default_value = (0.012, 0.008, 0.024, 1.0)
            bg.inputs[1].default_value = 0.45
        sun_energy, sun_color = 1.40, (0.72, 0.56, 1.0)
    else:
        if bg:
            bg.inputs[0].default_value = (0.018, 0.028, 0.052, 1.0)
            bg.inputs[1].default_value = 0.60
        sun_energy, sun_color = 1.15, (0.48, 0.68, 1.0)

    sun_data = bpy.data.lights.new("Map_KeySun", type="SUN")
    sun_data.energy = sun_energy
    sun_data.color = sun_color
    sun_obj = bpy.data.objects.new("Map_KeySun", sun_data)
    sun_obj.rotation_euler = (math.radians(52), math.radians(-18), math.radians(145))
    map_col.objects.link(sun_obj)

    output_blend.parent.mkdir(parents=True, exist_ok=True)
    export_scene_navgrid_sidecar(bpy, map_col, output_blend)

    bpy.ops.wm.save_as_mainfile(filepath=str(output_blend.resolve()))
    print(f"MAP_SCENE_SAVED: {output_blend}", flush=True)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mood", default="night_fog")
    parser.add_argument("--already-zup", action="store_true")
    parser.add_argument("--meta-json", default="")
    args = parser.parse_args(argv)
    convert_obj_to_scene_blend(
        Path(args.obj),
        Path(args.output),
        mood=args.mood,
        already_centered_zup=args.already_zup,
        meta_json=Path(args.meta_json) if args.meta_json else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
