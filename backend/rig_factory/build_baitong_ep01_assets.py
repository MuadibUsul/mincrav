"""Build & Register V2 High-Fidelity Multi-Chunk Worlds, Clean Vanilla Cast & Props for 《白瞳逆命录》 Ep 1.

Executed inside portable Blender 5.3.0:
    ./runtime/blender/blender.exe --background --factory-startup --python-exit-code 1 \
        --python backend/rig_factory/build_baitong_ep01_assets.py

Upgrades over v1 prototype:
1. **Multi-Chunk `1m=16px` 6-Face UV + Shaped-Block Worlds (`ChunkWorldBuilder` + `.mca` Anvil Saves)**:
   - `alpha_dead_world_001`: 40x40m Alpha dead-archive valley with surrounding hills, fenced cobble yard,
     detailed cutaway oak-stairs homestead cabin (with chest, crafting table, furnace, bookshelf, torch,
     glass panes & sky-holes), 7m deep exposed underground strata (`grass -> dirt -> stone -> coal/iron ->
     deepslate/diamond -> bedrock`), missing-texture corruption vein, and abyss void dome!
   - `alpha_void_island_001`: Shattered multi-strata floating void island tapering down to bedrock stalactites.
   - `code_vision_void_001`: Dense 3D emerald/white wireframe world skeleton + Version Migration Rift.
   - `new_era_oak_forest_001`: 44x44m sunlit terraced oak forest with wildflowers, multi-layer leafy oaks,
     and the iconic eerie Leafless Oak (`无叶的橡树`) in the distant mist!
2. **Clean Vanilla Dark-Cinema Cast (`armor_style="vanilla_clean"`, ZERO knight shoulder pauldrons!)**:
   - `entity_000_v2`, `entity_000_glitch_v2`, `herobrine_him_v2` (blazing hollow white eyes + head point-light),
     `steve_miner_v2`, and `system_scavenger_v2` (AgX chroma-preserving crimson error frames + white geometry).
3. **Interactive Props**: `prop_glitch_dirt_01`, `prop_scavenger_halo_01`, `prop_filter_eye_shard_01`, and
   `prop_fleeing_pig_01` (ready for live `digital_dissolve` decomposition!).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import bmesh  # type: ignore[import-not-found]
import bpy  # type: ignore[import-not-found]
from mathutils import Matrix  # type: ignore[import-not-found]

from backend.ber.build_p0_assets import _add_plain_bone_part, add_volumetric_mist_and_rain, make_flat_mat
from backend.ber.pixel_textures import build_block_textures
from backend.blender_scripts.import_mc_map import convert_obj_to_scene_blend, export_scene_navgrid_sidecar
from backend.rig_factory.recessed_face_v2 import build_voxel_humanoid_v2, make_agx_chroma_emissive_mat
from backend.rig_factory.rig_spec import DEFAULT_V2_RIG_SPEC
from backend.world.anvil_reader import MinecraftAnvilReader, write_blocks_to_anvil_world
from backend.world.block_uv_atlas import build_mc_block_atlas
from backend.world.chunk_world_generator import ChunkWorldBuilder, fbm_height


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _add_void_sky_dome(
    col: bpy.types.Collection,
    name: str,
    rgba: Tuple[float, float, float, float] = (0.002, 0.003, 0.005, 1.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_DomeMesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=20, radius=68.0)
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mat = bpy.data.materials.new(f"{name}_AbyssMat")
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 1.0
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.0
    mat["vas_ao_upgraded"] = True
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (0.0, 0.0, 0.0)
    obj["semantic_role"] = "sky_clouds"
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    col.objects.link(obj)
    return obj


def _add_wireframe_box_to_col(
    name: str,
    col: bpy.types.Collection,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    wire_mat: bpy.types.Material,
    thickness: float = 0.042,
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    role: str = "environment_decor",
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_WireMesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    bmesh.ops.wireframe(bm, faces=list(bm.faces), thickness=thickness, offset=0.0, use_replace=True, use_boundary=True, use_even_offset=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(wire_mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    obj["semantic_role"] = role
    col.objects.link(obj)
    return obj


def _add_solid_box_to_col(
    name: str,
    col: bpy.types.Collection,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    mat: bpy.types.Material,
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    role: str = "prop",
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    uv_l = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for li, lp in enumerate(f.loops):
            lp[uv_l].uv = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))[li % 4]
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    obj["semantic_role"] = role
    col.objects.link(obj)
    return obj


def _compile_chunk_builder_to_blend(
    cwb: ChunkWorldBuilder,
    asset_id: str,
    out_blend: Path,
    walkable_top_mc_y: int,
    mood: str,
    palette_style: str,
    void_dome_rgba: Tuple[float, float, float, float] | None = None,
) -> None:
    """Write genuine `.mca` save, extract `1m=16px` 6-face UV + shaped blocks, and align `walkable_top_mc_y` to `Z=0.0m`!"""
    xs = [k[0] for k in cwb.blocks]
    ys = [k[1] for k in cwb.blocks]
    zs = [k[2] for k in cwb.blocks]
    min_y = min(ys)
    bbox = (min(xs), min_y, min(zs), max(xs), max(ys), max(zs))

    save_dir = PROJECT_ROOT / "assets" / "environments" / "anvil_saves" / asset_id
    write_blocks_to_anvil_world(save_dir, cwb.blocks, level_name=asset_id, spawn_xyz=(0, walkable_top_mc_y, 0))

    summary = MinecraftAnvilReader(save_dir).extract_region_to_mesh(bbox=bbox, block_scale_m=1.0)
    assert summary.textured_mesh is not None

    work_dir = PROJECT_ROOT / "assets" / "environments" / "terrain" / asset_id
    work_dir.mkdir(parents=True, exist_ok=True)
    atlas_png = build_mc_block_atlas(work_dir / f"{asset_id}_atlas.png", palette_style=palette_style)
    obj_path = work_dir / f"{asset_id}.obj"
    summary.textured_mesh.export_obj_with_atlas(obj_path, atlas_png)

    # Shift light/door metadata Z so walkable grass top (`mc_y = walkable_top_mc_y`) lands squarely at `Z = 0.0m`!
    z_shift = -float(walkable_top_mc_y - min_y)
    shifted_lights = [[lx, ly, round(lz + z_shift, 4), bn] for lx, ly, lz, bn in summary.emissive_lights]
    shifted_doors = [[dx, dy, round(dz + z_shift, 4), bn] for dx, dy, dz, bn in summary.door_positions]
    meta_path = work_dir / f"{asset_id}.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "emissive_lights": shifted_lights,
                "door_positions": shifted_doors,
                "bbox_mc": list(bbox),
                "z_shift_m": z_shift,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    convert_obj_to_scene_blend(
        obj_path=obj_path,
        output_blend=out_blend,
        mood=mood,
        already_centered_zup=True,
        meta_json=meta_path,
    )

    if void_dome_rgba is not None:
        col = bpy.data.collections.get(f"MCMap_{asset_id}") or bpy.context.scene.collection
        _add_void_sky_dome(col, f"{asset_id}_VoidDome", rgba=void_dome_rgba)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend.resolve()))


# ==============================================================================
# 1. Clean Vanilla Dark-Cinema Characters
# ==============================================================================
def _polish_entity_000_matte_eyes(blend_path: Path, asset_id: str) -> None:
    """Enforce `3d.md` Stage 1: pure-black matte eyes (`Roughness = 0.90`, zero specular catchlights)."""
    bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
    for o in list(bpy.data.objects):
        if "SparkHi_" in o.name or "SparkLo_" in o.name or "PupilCore_" in o.name:
            bpy.data.objects.remove(o, do_unlink=True)
    for m in bpy.data.materials:
        if any(k in m.name for k in ("_Sclera", "_Pupil")) and m.node_tree:
            bsdf = m.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.004, 0.004, 0.006, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.90
                if "Specular IOR Level" in bsdf.inputs:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.0
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = 0.0
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))


def _polish_him_white_eyes_and_particles(blend_path: Path, asset_id: str) -> None:
    """Enforce `3d.md` Stage 3: hollow eye sockets with `#EBF7FF` pure-white emission (`14.0`) + sparse purple-black motes."""
    bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
    col = bpy.data.collections.get(f"Char_{asset_id}") or bpy.context.scene.collection
    arm = bpy.data.objects.get(f"{asset_id}_rig")
    # `#EBF7FF` in linear RGB ~ (0.83, 0.93, 1.0)
    for m in bpy.data.materials:
        if any(k in m.name for k in ("_Sclera", "_Pupil")) and m.node_tree:
            bsdf = m.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.84, 0.94, 1.0, 1.0)
                if "Emission Color" in bsdf.inputs:
                    bsdf.inputs["Emission Color"].default_value = (0.84, 0.94, 1.0, 1.0)
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = 14.0
    if arm is not None:
        mote_mag = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_VoidMoteMag", (0.72, 0.06, 0.88), emission_strength=2.4)
        mote_blk = make_flat_mat(f"{asset_id}_VoidMoteBlk", (0.015, 0.005, 0.025, 1.0), roughness=0.5)
        for idx_m, (mx, my, mz) in enumerate((
            (-5.4, -1.2, 22.8),
            (5.6, 0.8, 21.4),
            (-4.8, 1.8, 16.5),
            (5.2, -1.6, 15.2),
            (-2.6, -2.8, 25.4),
            (3.1, -2.6, 26.8),
        )):
            _add_plain_bone_part(
                f"{asset_id}_AuraMote_{idx_m}",
                (mx, my, mz),
                (0.42, 0.42, 0.42),
                mote_mag if idx_m % 2 == 0 else mote_blk,
                arm,
                "torso",
                col,
            )
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))


def _attach_entity_000_glitch_patches(blend_path: Path, asset_id: str) -> None:
    """Attach corruption glitch checkerboard patches onto `entity_000_glitch_v2` + matte dark eyes."""
    _polish_entity_000_matte_eyes(blend_path, asset_id)
    atlas_png = build_mc_block_atlas(PROJECT_ROOT / "assets" / "materials" / "ep01_glitch_atlas.png", palette_style="alpha_dead")
    bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
    col = bpy.data.collections.get(f"Char_{asset_id}") or bpy.context.scene.collection
    arm = bpy.data.objects.get(f"{asset_id}_rig")

    if arm is not None:
        # Chroma-preserving `#F800F8` missing-texture + dark-black checkerboard patches!
        glitch_mag = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_GlitchMagenta", (0.95, 0.0, 0.95), emission_strength=1.75)
        glitch_blk = make_flat_mat(f"{asset_id}_GlitchBlack", (0.015, 0.005, 0.02, 1.0), roughness=0.45)
        blood_pix = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_MouthCrimsonNoise", (0.85, 0.04, 0.08), emission_strength=1.85)

        _add_plain_bone_part(f"{asset_id}_GlitchChestA", (0.55, 2.30, 19.8), (2.2, 0.85, 2.2), glitch_mag, arm, "torso", col)
        _add_plain_bone_part(f"{asset_id}_GlitchChestB", (2.15, 2.32, 21.4), (1.8, 0.85, 1.8), glitch_blk, arm, "torso", col)
        _add_plain_bone_part(f"{asset_id}_GlitchChestC", (-0.85, 2.28, 21.2), (1.6, 0.80, 1.6), glitch_mag, arm, "torso", col)
        ax_px = DEFAULT_V2_RIG_SPEC.arm_x_px
        _add_plain_bone_part(f"{asset_id}_GlitchArmR", (ax_px, 0.20, 19.8), (4.30, 4.30, 2.8), glitch_mag, arm, "arm_r", col)
        _add_plain_bone_part(f"{asset_id}_GlitchForearmR1", (ax_px, 0.20, 15.2), (4.38, 4.38, 2.6), glitch_blk, arm, "forearm_r", col)
        _add_plain_bone_part(f"{asset_id}_GlitchForearmR2", (ax_px, 0.25, 13.0), (4.42, 4.42, 2.2), glitch_mag, arm, "forearm_r", col)
        _add_plain_bone_part(f"{asset_id}_GlitchForearmL", (-ax_px, 0.20, 13.6), (4.36, 4.36, 2.4), glitch_mag, arm, "forearm_l", col)
        # Mouth corner dark-crimson & black pixel noise
        _add_plain_bone_part(f"{asset_id}_MouthNoise1", (1.62, 4.10, 24.85), (0.52, 0.30, 0.52), blood_pix, arm, "head", col)
        _add_plain_bone_part(f"{asset_id}_MouthNoise2", (2.02, 4.08, 24.42), (0.46, 0.28, 0.46), glitch_blk, arm, "head", col)

        if "torso" in arm.data.bones:
            ld = bpy.data.lights.new(f"{asset_id}_GlitchChestLight", type="POINT")
            ld.energy = 2.4
            ld.shadow_soft_size = 0.25
            ld.color = (0.95, 0.12, 1.0)
            lo = bpy.data.objects.new(f"{asset_id}_GlitchChestLight", ld)
            lo.location = (0.04, 0.26, 1.12)
            col.objects.link(lo)
            bpy.context.view_layer.update()
            w = lo.matrix_world.copy()
            lo.parent = arm
            lo.parent_type = "BONE"
            lo.parent_bone = "torso"
            bn = arm.data.bones["torso"]
            lo.matrix_parent_inverse = (arm.matrix_world @ bn.matrix_local @ Matrix.Translation((0.0, bn.length, 0.0))).inverted()
            lo.matrix_world = w

    _ = atlas_png
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))


def _add_bezier_prism_tentacle(
    name: str,
    col: bpy.types.Collection,
    pts: List[Tuple[float, float, float]],
    r_start: float,
    r_end: float,
    mat: bpy.types.Material,
    steps: int = 16,
) -> bpy.types.Object:
    """Build a smooth, non-voxel high-dimensional Bezier spline sharp 4-sided prism tentacle (`#FFFFFF` Emission)."""
    from mathutils import Vector  # type: ignore[import-not-found]

    p0, p1, p2, p3 = (Vector(p) for p in pts)
    centers: List[Any] = []
    for i in range(steps + 1):
        t = i / float(steps)
        omt = 1.0 - t
        c = (omt**3) * p0 + 3.0 * (omt**2) * t * p1 + 3.0 * omt * (t**2) * p2 + (t**3) * p3
        centers.append(c)

    mesh = bpy.data.meshes.new(f"{name}_SplineMesh")
    bm = bmesh.new()
    rings: List[List[Any]] = []
    for i, c in enumerate(centers):
        t = i / float(steps)
        rad = max(0.005, r_start * (1.0 - t) + r_end * t)
        tang = (centers[min(steps, i + 1)] - centers[max(0, i - 1)]).normalized()
        up_ref = Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        n1 = tang.cross(up_ref).normalized()
        n2 = tang.cross(n1).normalized()
        ring = [
            bm.verts.new(c + n1 * rad),
            bm.verts.new(c + n2 * rad),
            bm.verts.new(c - n1 * rad),
            bm.verts.new(c - n2 * rad),
        ]
        rings.append(ring)

    for i in range(steps):
        r_a, r_b = rings[i], rings[i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((r_a[k], r_a[kn], r_b[kn], r_b[k]))
    bm.faces.new(tuple(reversed(rings[0])))
    bm.faces.new(tuple(rings[-1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj["semantic_role"] = "character_part"
    col.objects.link(obj)
    return obj


def _customize_system_scavenger(blend_path: Path, asset_id: str = "system_scavenger_v2") -> None:
    """Sculpt non-humanoid `system_scavenger_v2` per `3d.md` 一.2:
    - Floating crimson wireframe error boxes + semi-transparent red garbled-code panel,
    - 6 smooth Bezier-curved pure-white `#FFFFFF` prism tentacles (zero humanoid torso/head silhouette!).
    """
    from backend.ui.mc_console_overlay import render_pixel_banner_png

    bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
    col = bpy.data.collections.get(f"Char_{asset_id}") or bpy.context.scene.collection
    arm = bpy.data.objects.get(f"{asset_id}_rig")

    for o in list(bpy.data.objects):
        if o != arm and o.type == "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    white_geo = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_PureWhiteSpline", (1.0, 1.0, 1.0), emission_strength=16.5, roughness=0.05)
    red_err = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_CrimsonErrWire", (1.0, 0.11, 0.15), emission_strength=4.6)

    # Semi-transparent crimson garbled-code core plane
    err_png = PROJECT_ROOT / "assets" / "materials" / "scavenger_err_core.png"
    err_png.parent.mkdir(parents=True, exist_ok=True)
    render_pixel_banner_png(
        err_png,
        text="ERR::0xFF_DELETE // SYS_GC",
        fg_rgba=(255, 220, 225, 255),
        border_rgba=(255, 30, 39, 255),
        bg_rgba=(140, 8, 18, 195),
        scale=3,
    )
    panel_mat = bpy.data.materials.new(f"{asset_id}_RedCodePanel")
    if hasattr(panel_mat, "surface_render_method"):
        try:
            panel_mat.surface_render_method = "DITHERED"
        except Exception:
            pass
    pnt = panel_mat.node_tree
    pbsdf = pnt.nodes.get("Principled BSDF")
    ptex = pnt.nodes.new("ShaderNodeTexImage")
    ptex.image = bpy.data.images.load(str(err_png))
    ptex.interpolation = "Closest"
    if pbsdf:
        pnt.links.new(ptex.outputs["Color"], pbsdf.inputs["Base Color"])
        if "Alpha" in pbsdf.inputs:
            pbsdf.inputs["Alpha"].default_value = 0.82
        if "Emission Color" in pbsdf.inputs:
            pnt.links.new(ptex.outputs["Color"], pbsdf.inputs["Emission Color"])
            pbsdf.inputs["Emission Strength"].default_value = 4.2
    panel_mat["vas_ao_upgraded"] = True
    panel_mat["vas_code_exempt"] = True

    def _bind(obj: bpy.types.Object, bname: str) -> None:
        if arm is None or bname not in arm.data.bones:
            return
        bpy.context.view_layer.update()
        w = obj.matrix_world.copy()
        obj.parent = arm
        obj.parent_type = "BONE"
        obj.parent_bone = bname
        bn = arm.data.bones[bname]
        obj.matrix_parent_inverse = (arm.matrix_world @ bn.matrix_local @ Matrix.Translation((0.0, bn.length, 0.0))).inverted()
        obj.matrix_world = w

    if arm is not None:
        # Floating Crimson Error Frame Core (`torso` + `head` counter-rotated nested error frames)
        for o in (
            _add_wireframe_box_to_col(f"{asset_id}_ErrOuterFrame", col, (0.0, 0.0, 1.38), (0.86, 0.22, 0.62), red_err, 0.032, (8.0, -10.0, 4.0)),
            _add_wireframe_box_to_col(f"{asset_id}_ErrTiltedFrame", col, (0.0, 0.04, 1.38), (0.68, 0.34, 0.68), red_err, 0.024, (24.0, 32.0, 45.0)),
            _add_solid_box_to_col(f"{asset_id}_ErrCodePlane", col, (0.0, 0.0, 1.38), (0.78, 0.03, 0.52), panel_mat, (8.0, -10.0, 4.0)),
        ):
            _bind(o, "torso")

        for o in (
            _add_wireframe_box_to_col(f"{asset_id}_SubErrTop", col, (0.0, 0.12, 1.82), (0.48, 0.48, 0.24), red_err, 0.022, (0.0, 18.0, 45.0)),
        ):
            _bind(o, "head")

        # 6 High-Dimensional Pure-White Smooth Bezier Prism Tentacles (`#FFFFFF`)!
        for sgn, lbl in ((-1.0, "l"), (1.0, "r")):
            t_up = _add_bezier_prism_tentacle(
                f"{asset_id}_SplineWing_{lbl}",
                col,
                [(sgn * 0.22, 0.0, 1.48), (sgn * 0.85, -0.25, 1.92), (sgn * 1.35, 0.30, 1.55), (sgn * 1.65, 0.85, 1.18)],
                0.085,
                0.008,
                white_geo,
            )
            _bind(t_up, f"arm_{lbl}")

            t_mid = _add_bezier_prism_tentacle(
                f"{asset_id}_SplineLash_{lbl}",
                col,
                [(sgn * 0.24, 0.06, 1.32), (sgn * 0.92, 0.45, 1.12), (sgn * 1.18, 0.95, 0.68), (sgn * 0.82, 1.48, 0.35)],
                0.075,
                0.006,
                white_geo,
            )
            _bind(t_mid, f"forearm_{lbl}")

            t_low = _add_bezier_prism_tentacle(
                f"{asset_id}_SplineTail_{lbl}",
                col,
                [(sgn * 0.16, -0.05, 1.12), (sgn * 0.58, -0.35, 0.68), (sgn * 0.72, 0.18, 0.22), (sgn * 0.45, 0.65, -0.18)],
                0.068,
                0.006,
                white_geo,
            )
            _bind(t_low, f"leg_{lbl}")

        ld = bpy.data.lights.new(f"{asset_id}_ScavLight", type="POINT")
        ld.energy = 46.0
        ld.color = (1.0, 0.16, 0.20)
        lo = bpy.data.objects.new(f"{asset_id}_ScavLight", ld)
        lo.location = (0.0, 0.36, 1.38)
        col.objects.link(lo)
        _bind(lo, "torso")

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))


# ==============================================================================
# 2. Multi-Chunk `1m=16px` Environments
# ==============================================================================
def _build_alpha_dead_world_v2(out_path: Path, asset_id: str = "alpha_dead_world_001") -> Dict[str, Any]:
    """Build 40x40m multi-chunk Alpha Dead World (`mc_x in [-20..19], mc_z in [-20..19]`, walkable `mc_y = 64 -> Z = 0.0m`).

    Note coordinate mapping: `VSDL_X = mc_x`, `VSDL_Y = -mc_z`!
    - Intact plateau + ruined homestead cabin: `mc_z in [-3..19]` -> `VSDL_Y in [-19..+3m]`!
    - Void deletion chasm & jagged cliff edge: `mc_z in [-20..-4]` -> `VSDL_Y in [+4..+20m]`!
    """
    cwb = ChunkWorldBuilder(seed=1001)
    walk_y = 64  # Top surface of block `mc_y = 63` is `64` -> aligned to `Z = 0.0m`!

    for mx in range(-20, 20):
        for mz in range(-20, 20):
            # Void cliff edge along `mz = -3..-5` (`VSDL_Y = +3..+5m`) with jagged teeth!
            cliff_noise = int(round((fbm_height(mx, mz, 404, scale=7.0) - 0.5) * 4.0))
            if mz < -4 + cliff_noise:
                # Detached floating strata islets out in the abyss (`mz in [-14..-8]`)!
                if -13 <= mz <= -9 and abs(mx - 4) <= 2 or (-15 <= mz <= -11 and abs(mx + 6) <= 2):
                    cwb.generate_strata_column(mx, mz, top_y=62, bottom_y=58, surface_block="minecraft:grass_block")
                continue

            # Surrounding hills on East/West/South borders (`|mx| >= 11` or `mz >= 12`) for rich depth!
            hill_boost = 0
            edge_d = max(0, abs(mx) - 10, mz - 11)
            if edge_d > 0:
                hill_boost = min(5, int(round(edge_d * 0.55 + fbm_height(mx, mz, 808, scale=9.0) * 2.0)))

            surf = "minecraft:podzol" if (mx + mz * 3) % 13 == 0 else "minecraft:grass_block"
            bot_y = 56 + int(round(fbm_height(mx, mz, 909, scale=6.0) * 3.0))
            cwb.generate_strata_column(mx, mz, top_y=63 + hill_boost, bottom_y=bot_y, surface_block=surf)

            # Cobblestone path from cabin door (`mx=-3, mz=9..10`) toward void cliff (`mx=1, mz=-2`)
            if hill_boost == 0 and abs(mx - (-1 if mz > 2 else 1)) <= 1 and -2 <= mz <= 10:
                cwb.set_block(mx, 63, mz, "minecraft:mossy_cobblestone" if (mx + mz) % 3 == 0 else "minecraft:cobblestone")
            elif hill_boost == 0 and (mx * 7 + mz * 11) % 19 == 0 and abs(mx + 3) > 6:
                cwb.set_block(mx, 64, mz, "minecraft:dead_bush" if (mx + mz) % 2 == 0 else "minecraft:short_grass")

    # Detailed Ruined Homestead Cabin (`11x11` spacious interior) at `(cx=-3, floor_y=63, cz=4)` -> `VSDL (-3.0, -4.0, 0.0)`!
    cwb.stamp_detailed_cabin(cx=-3, floor_y=63, cz=4, ruined=True)

    # Fenced homestead yard (placed outside expanded 11x11 walls) & dead/gnarled Alpha oak trees
    for fx in range(-11, -8):
        cwb.set_block(fx, 64, 10, "minecraft:oak_fence")
    for tx, tz, th, bare in ((-11, 2, 6, True), (9, 3, 6, True), (-13, 11, 7, False), (12, 10, 7, False), (7, -1, 5, True)):
        top_here = max([y for (x, y, z) in cwb.blocks if x == tx and z == tz] or [63])
        cwb.stamp_oak_tree(tx, top_here + 1, tz, height=th, leafless=bare)

    # Iconic flickering Purple-Black `missing_glitch` vein on the cliff promontory `(mx=1, my=63, mz=-3)` -> `VSDL (1.2, 3.0, 0.0)`!
    cwb.stamp_missing_glitch_corruption(gx=1, gy=63, gz=-3, radius=2)

    _compile_chunk_builder_to_blend(
        cwb=cwb,
        asset_id=asset_id,
        out_blend=out_path,
        walkable_top_mc_y=walk_y,
        mood="alpha_chiaroscuro",
        palette_style="alpha_dead",
        void_dome_rgba=(0.14, 0.17, 0.16, 1.0),
    )
    return {
        "front_door": {"position": [-3.0, -9.5, 0.0], "forward": [0.0, 1.0, 0.0]},
        "door_handle": {"position": [1.2, 2.8, 0.55], "hinge_object": "prop_front_door", "light_object": "Door_RedGlow_Light"},
        "glitch_node": {"position": [1.2, 2.8, 0.45], "forward": [0.0, 1.0, 0.0]},
    }


def _build_alpha_void_island_v2(out_path: Path, asset_id: str = "alpha_void_island_001") -> Dict[str, Any]:
    """Build multi-strata Last Void Island (`11x11m` tapering down `7m` to jagged bedrock stalactites in pitch-black abyss)."""
    cwb = ChunkWorldBuilder(seed=2002)
    walk_y = 64
    for mx in range(-5, 6):
        for mz in range(-5, 6):
            rad = math.hypot(mx, mz)
            if rad > 4.8 + (fbm_height(mx, mz, 303, scale=4.0) - 0.5) * 1.6:
                continue
            cone_depth = max(2, int(round(7.5 - rad * 1.25)))
            cwb.generate_strata_column(mx, mz, top_y=63, bottom_y=63 - cone_depth, surface_block="minecraft:grass_block")

    # Ruined fence post, dead stump, and purple-black glitch stepping ledge at North (`mz = -5` -> `VSDL_Y = +5.0m`)!
    cwb.set_block(-3, 64, 2, "minecraft:oak_fence")
    cwb.set_block(-3, 65, 2, "minecraft:lantern")
    cwb.stamp_oak_tree(3, 64, 2, height=4, leafless=True)
    cwb.stamp_missing_glitch_corruption(gx=0, gy=63, gz=-4, radius=1)
    cwb.set_block(0, 63, -6, "minecraft:missing_glitch")

    _compile_chunk_builder_to_blend(
        cwb=cwb,
        asset_id=asset_id,
        out_blend=out_path,
        walkable_top_mc_y=walk_y,
        mood="night_fog",
        palette_style="alpha_dead",
        void_dome_rgba=(0.002, 0.003, 0.006, 1.0),
    )
    return {
        "front_door": {"position": [0.0, 0.0, 0.0], "forward": [0.0, 1.0, 0.0]},
        "door_handle": {"position": [0.0, 3.5, 0.5], "hinge_object": "prop_front_door", "light_object": "Door_RedGlow_Light"},
        "island_edge": {"position": [0.0, 2.5, 0.0], "forward": [0.0, 1.0, 0.0]},
    }


def _build_code_vision_void_v2(out_path: Path, asset_id: str = "code_vision_void_001") -> Dict[str, Any]:
    """Build HIM's raw green/white underlying Code Skeleton World + towering Version Migration Rift."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new(f"Env_{asset_id}")
    scene.collection.children.link(col)

    _add_void_sky_dome(col, f"{asset_id}_CodeAbyssDome", rgba=(0.001, 0.005, 0.002, 1.0))
    m_dark = make_flat_mat(f"{asset_id}_DarkMatrixFloor", (0.004, 0.018, 0.008, 1.0), roughness=0.25)
    m_green = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_CodeGreen", (0.10, 1.0, 0.38), emission_strength=4.2)
    m_white = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_CodeWhite", (0.86, 1.0, 0.92), emission_strength=9.5)
    m_rift_c = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_RiftCyan", (0.55, 0.98, 1.0), emission_strength=16.0)
    m_rift_m = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_RiftMag", (0.95, 0.10, 0.95), emission_strength=4.0)

    _add_solid_box_to_col(f"{asset_id}_FloorCore", col, (0.0, 2.0, -0.25), (8.0, 12.0, 0.50), m_dark, role="environment")
    for gx in range(-3, 4):
        for gy in range(-3, 8):
            wm = m_white if (gx == 0 and gy >= 0) else m_green
            _add_wireframe_box_to_col(f"{asset_id}_Cell_{gx}_{gy}", col, (gx * 1.02, gy * 1.02, -0.25), (1.0, 1.0, 0.50), wm, 0.022)

    for tx, ty, th in ((-4.2, 1.8, 4.2), (4.2, 2.2, 4.5), (-5.0, 6.2, 5.2), (5.0, 6.4, 4.8)):
        _add_wireframe_box_to_col(f"{asset_id}_CodeTree_{tx}_{ty}", col, (tx, ty, th * 0.5), (0.72, 0.72, th), m_green, 0.026)
        _add_wireframe_box_to_col(f"{asset_id}_CodeCanopy_{tx}_{ty}", col, (tx, ty, th + 0.8), (2.4, 2.4, 1.6), m_white if tx > 0 else m_green, 0.020)

    rng = random.Random(1337)
    for i in range(110):
        ang = rng.uniform(-1.45, 1.45)
        dist = rng.uniform(5.2, 20.0)
        _add_solid_box_to_col(
            f"{asset_id}_CodeRain_{i:03d}",
            col,
            (math.sin(ang) * dist, math.cos(ang) * dist, rng.uniform(-3.5, 8.5)),
            (0.055, 0.055, rng.uniform(0.5, 2.8)),
            m_white if i % 6 == 0 else m_green,
            role="environment_decor",
        )

    # Towering Version Migration Rift (`版本迁移裂缝`) at `(0.0, 8.5, 2.0)`
    for idx_r, (rx, rz, rw, rh, tilt) in enumerate((
        (0.0, 0.65, 0.20, 1.15, 12.0),
        (0.16, 1.65, 0.28, 1.25, -14.0),
        (-0.10, 2.75, 0.30, 1.30, 11.0),
        (0.12, 3.85, 0.20, 1.10, -9.0),
    )):
        _add_solid_box_to_col(f"{asset_id}_RiftCore_{idx_r}", col, (rx, 8.5, rz), (rw, 0.14, rh), m_rift_c, (0.0, tilt, 0.0), "environment_decor")
        _add_wireframe_box_to_col(f"{asset_id}_RiftFrame_{idx_r}", col, (rx, 8.5, rz), (rw * 3.4, 0.30, rh * 1.06), m_rift_m, 0.026, (0.0, tilt, 0.0))

    ld = bpy.data.lights.new(f"{asset_id}_RiftLight", type="POINT")
    ld.energy = 135.0
    ld.color = (0.45, 0.96, 1.0)
    lo = bpy.data.objects.new(f"{asset_id}_RiftLight", ld)
    lo.location = (0.0, 7.8, 2.0)
    col.objects.link(lo)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_scene_navgrid_sidecar(bpy, col, out_path)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))
    return {
        "front_door": {"position": [0.0, 7.8, 0.0], "forward": [0.0, 1.0, 0.0]},
        "door_handle": {"position": [0.0, 8.2, 1.6], "hinge_object": f"{asset_id}_RiftCore_1", "light_object": f"{asset_id}_RiftLight"},
        "rift_core": {"position": [0.0, 8.3, 1.8], "forward": [0.0, 1.0, 0.0]},
    }


def _build_new_era_oak_forest_v2(out_path: Path, asset_id: str = "new_era_oak_forest_001") -> Dict[str, Any]:
    """Build 44x44m vibrant multi-chunk New-Version Oak Forest + Foreground Choppable Oak + Misty Leafless Oak (`无叶的橡树`)!"""
    cwb = ChunkWorldBuilder(seed=3003)
    walk_y = 64

    for mx in range(-22, 22):
        for mz in range(-22, 22):
            # Gentle rolling forest hills on outer flanks while keeping central clearing (`|mx|<=5, -8<=mz<=8`) walkable at `Z=0.0m`!
            dist_clear = max(0.0, abs(mx) - 5.5, abs(mz) - 8.5)
            hill = min(5, int(round(dist_clear * 0.42 + fbm_height(mx, mz, 606, scale=10.0) * 1.6))) if dist_clear > 0.5 else 0
            cwb.generate_strata_column(mx, mz, top_y=63 + hill, bottom_y=60, surface_block="minecraft:grass_block")

            # Winding coarse-dirt & mossy cobble forest trail
            if hill == 0 and abs(mx - math.sin(mz * 0.25) * 1.5) < 1.1 and -4 <= mz <= 12:
                cwb.set_block(mx, 63, mz, "minecraft:coarse_dirt" if (mx + mz) % 2 == 0 else "minecraft:mossy_cobblestone")
            elif hill == 0 and math.hypot(mx + 1.0, mz - 2.0) > 2.2 and (mx * 13 + mz * 7) % 9 == 0:
                flora = "minecraft:poppy" if (mx + mz) % 5 == 0 else ("minecraft:dandelion" if (mx + mz) % 3 == 0 else "minecraft:short_grass")
                cwb.set_block(mx, 64, mz, flora)

    # Foreground choppable lush Oak Tree at `(mx=-1, mz=2)` -> `VSDL (-1.0, -2.0, 0.0)`!
    cwb.stamp_oak_tree(tx=-1, base_y=64, tz=2, height=6, leafless=False)

    # Rich surrounding multi-height leafy oak & white-bark birch trees
    for idx_t, (tx, tz, th) in enumerate((
        (-7, 4, 6),
        (6, 3, 7),
        (-9, -3, 7),
        (8, -2, 6),
        (-7, -10, 7),
        (8, -11, 7),
        (-12, 9, 8),
        (11, 8, 7),
    )):
        top_here = max([y for (x, y, z) in cwb.blocks if x == tx and z == tz] or [63])
        cwb.stamp_oak_tree(tx, top_here + 1, tz, height=th, leafless=False)
        if idx_t % 2 == 1:
            for by in range(top_here + 1, top_here + th):
                cwb.set_block(tx, by, tz, "minecraft:birch_planks")

    # Iconic SINGLE isolated LEAFLESS OAK (`无叶橡树`, `3d.md` line 97) in the distant misty clearing (`(2, -7)` -> `VSDL (2.0, 7.0, 0.0)`)!
    cwb.stamp_oak_tree(tx=2, base_y=64, tz=-7, height=6, leafless=True)

    _compile_chunk_builder_to_blend(
        cwb=cwb,
        asset_id=asset_id,
        out_blend=out_path,
        walkable_top_mc_y=walk_y,
        mood="daylight",
        palette_style="lush",
        void_dome_rgba=None,
    )
    col = bpy.data.collections.get(f"MCMap_{asset_id}") or bpy.context.scene.collection
    add_volumetric_mist_and_rain(col, fog_density=0.008, include_rain=False)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))
    return {
        "front_door": {"position": [-1.0, -2.0, 0.0], "forward": [0.0, 1.0, 0.0]},
        "door_handle": {"position": [-0.6, -2.0, 1.05], "hinge_object": "prop_front_door", "light_object": "Door_RedGlow_Light"},
        "oak_trunk": {"position": [-0.6, -2.0, 1.05], "forward": [-1.0, 0.0, 0.0]},
    }


def _build_void_black_epilogue_v2(out_path: Path, asset_id: str = "void_black_epilogue_001") -> Dict[str, Any]:
    """Pure `#000000` pitch-black void stage for S22 full-screen glitch transition & S25 black-screen warning."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new(f"Env_{asset_id}")
    scene.collection.children.link(col)
    _add_void_sky_dome(col, f"{asset_id}_BlackDome", rgba=(0.0, 0.0, 0.0, 1.0))
    m_blk = make_flat_mat(f"{asset_id}_PitchFloor", (0.0, 0.0, 0.0, 1.0), roughness=1.0)
    if m_blk.node_tree and m_blk.node_tree.nodes.get("Principled BSDF"):
        bs = m_blk.node_tree.nodes["Principled BSDF"]
        if "Specular IOR Level" in bs.inputs:
            bs.inputs["Specular IOR Level"].default_value = 0.0
    _add_solid_box_to_col(f"{asset_id}_Floor", col, (0.0, 0.0, -0.25), (16.0, 16.0, 0.50), m_blk, role="environment")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_scene_navgrid_sidecar(bpy, col, out_path)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))
    return {"front_door": {"position": [0.0, 0.0, 0.0], "forward": [0.0, 1.0, 0.0]}}


# ==============================================================================
# 3. Episode 1 Custom Props
# ==============================================================================
def _build_ep01_props(props_dir: Path) -> List[Dict[str, Any]]:
    prop_manifests: List[Dict[str, Any]] = []

    def _reg_prop(asset_id: str, bp: Path, bounds: List[float], tags: List[str], arch: str = "arcane_artifact") -> None:
        prop_manifests.append(
            {
                "asset_id": asset_id,
                "version": "1.0.0",
                "uri": f"asset://props/{asset_id}@1.0.0",
                "content_sha256": sha256_file(bp),
                "file_path": bp.relative_to(PROJECT_ROOT).as_posix(),
                "type": "prop",
                "format": "blend",
                "rig_profile": None,
                "archetype": arch,
                "tags": tags,
                "bounds_m": bounds,
                "anchors": {"grip": {"position": [0.0, 0.0, 0.0]}},
                "capabilities": ["prop_interaction"],
                "dependencies": [],
                "license": {"type": "CC0-1.0", "commercial_use": True},
                "provenance": {
                    "source": "baitong_ep01_v2_foundry",
                    "author": "Voxel Animation Studio",
                    "evidence_uri": "local://build_baitong_ep01_assets",
                },
            }
        )

    # 1. `prop_glitch_dirt_01` — Chroma-preserving `#F800F8` / `#000000` 2x2 Missing-Texture Glitch Cube
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection
    m_mag = make_agx_chroma_emissive_mat(bpy, "GlitchMag", (0.95, 0.0, 0.95), emission_strength=3.6)
    m_blk = make_flat_mat("GlitchBlk", (0.015, 0.005, 0.02, 1.0), roughness=0.35)
    for ix in (-1, 1):
        for iy in (-1, 1):
            for iz in (-1, 1):
                m_use = m_mag if ((ix + iy + iz) // 2) % 2 == 0 else m_blk
                _add_solid_box_to_col(f"GlitchSub_{ix}_{iy}_{iz}", col, (ix * 0.09, iy * 0.09, 0.18 + iz * 0.09), (0.18, 0.18, 0.18), m_use)
    p1 = props_dir / "prop_glitch_dirt_01.blend"
    p1.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(p1.resolve()))
    _reg_prop("prop_glitch_dirt_01", p1, [0.40, 0.40, 0.40], ["glitch", "missing_texture", "gu"], "handheld_orb")

    # 2. `prop_scavenger_halo_01` — Colossal Concentric Purge Halo (`DELETE / FORMAT` inner banner + refractive gravity sphere!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection
    m_hw = make_agx_chroma_emissive_mat(bpy, "HaloWhite", (1.0, 1.0, 1.0), emission_strength=16.5)
    m_hr = make_agx_chroma_emissive_mat(bpy, "HaloRed", (1.0, 0.10, 0.14), emission_strength=4.5)

    # Concentric 24-segment circular rings (`outer=7.2m`, `mid=5.2m`, `inner_red=3.4m`)
    for r_nm, rad_r, z_r, thick_r, r_mat in (
        ("HaloCircleOuter", 3.6, 0.0, 0.11, m_hw),
        ("HaloCircleMid", 2.6, -0.10, 0.08, m_hw),
        ("HaloCircleInnerRed", 1.7, -0.22, 0.09, m_hr),
    ):
        rmesh = bpy.data.meshes.new(f"{r_nm}_Mesh")
        bm_r = bmesh.new()
        n_seg = 24
        for si in range(n_seg):
            a0 = 2.0 * math.pi * si / n_seg
            a1 = 2.0 * math.pi * (si + 1) / n_seg
            amid = 0.5 * (a0 + a1)
            seg_len = 2.0 * rad_r * math.sin(math.pi / n_seg) * 1.06
            ret_r = bmesh.ops.create_cube(bm_r, size=1.0)
            vs_r = ret_r["verts"]
            bmesh.ops.scale(bm_r, vec=(thick_r, seg_len, thick_r * 1.6), verts=vs_r)
            bmesh.ops.rotate(bm_r, cent=(0.0, 0.0, 0.0), matrix=Matrix.Rotation(amid, 3, "Z"), verts=vs_r)
            bmesh.ops.translate(bm_r, vec=(math.cos(amid) * rad_r, math.sin(amid) * rad_r, z_r), verts=vs_r)
        bm_r.to_mesh(rmesh)
        bm_r.free()
        rmesh.materials.append(r_mat)
        ro = bpy.data.objects.new(r_nm, rmesh)
        ro["semantic_role"] = "prop"
        col.objects.link(ro)

    # Center Refractive Gravity-Distortion Sphere (`IOR=1.16`, `Transmission=0.92`)
    g_mesh = bpy.data.meshes.new("HaloGravitySphere_Mesh")
    bm_g = bmesh.new()
    bmesh.ops.create_uvsphere(bm_g, u_segments=20, v_segments=14, radius=0.92)
    bm_g.to_mesh(g_mesh)
    bm_g.free()
    m_glass = bpy.data.materials.new("HaloGravityLens")
    g_bsdf = m_glass.node_tree.nodes.get("Principled BSDF")
    if g_bsdf:
        g_bsdf.inputs["Base Color"].default_value = (0.90, 0.96, 1.0, 1.0)
        g_bsdf.inputs["Roughness"].default_value = 0.04
        if "IOR" in g_bsdf.inputs:
            g_bsdf.inputs["IOR"].default_value = 1.16
        if "Transmission Weight" in g_bsdf.inputs:
            g_bsdf.inputs["Transmission Weight"].default_value = 0.92
    m_glass["vas_ao_upgraded"] = True
    g_mesh.materials.append(m_glass)
    go = bpy.data.objects.new("HaloGravitySphere", g_mesh)
    go.location = (0.0, 0.0, -0.18)
    go["semantic_role"] = "prop"
    col.objects.link(go)

    for k in range(12):
        ang = (2.0 * math.pi * k) / 12.0
        _add_solid_box_to_col(f"HaloSpear_{k}", col, (math.cos(ang) * 2.6, math.sin(ang) * 2.6, -0.52), (0.12, 0.12, 0.95), m_hw if k % 3 != 0 else m_hr)
    p4 = props_dir / "prop_scavenger_halo_01.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(p4.resolve()))
    _reg_prop("prop_scavenger_halo_01", p4, [7.4, 7.4, 1.5], ["halo", "scavenger", "purge"], "vfx_prop")

    # 3. `prop_filter_eye_shard_01` — Semi-translucent Grey-Blue Polyhedral Crystalline Render-Filter Shards (`3d.md` 三.1.2)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection
    m_sh = bpy.data.materials.new("FilterShardCrystal")
    s_bsdf = m_sh.node_tree.nodes.get("Principled BSDF")
    if s_bsdf:
        s_bsdf.inputs["Base Color"].default_value = (0.46, 0.74, 0.92, 1.0)
        s_bsdf.inputs["Roughness"].default_value = 0.08
        if "Transmission Weight" in s_bsdf.inputs:
            s_bsdf.inputs["Transmission Weight"].default_value = 0.76
        if "IOR" in s_bsdf.inputs:
            s_bsdf.inputs["IOR"].default_value = 1.46
        if "Emission Color" in s_bsdf.inputs:
            s_bsdf.inputs["Emission Color"].default_value = (0.42, 0.76, 0.96, 1.0)
        if "Emission Strength" in s_bsdf.inputs:
            s_bsdf.inputs["Emission Strength"].default_value = 3.2
    m_sh["vas_ao_upgraded"] = True
    m_sh["vas_code_exempt"] = True
    for i, (ox, oy, oz, rad_s, rx, ry) in enumerate((
        (-0.08, 0.02, 0.08, 0.068, 22.0, -28.0),
        (0.08, -0.01, 0.06, 0.064, -18.0, 32.0),
        (0.0, 0.04, 0.16, 0.048, 38.0, 14.0),
        (-0.04, -0.03, -0.01, 0.044, -24.0, -20.0),
    )):
        smesh = bpy.data.meshes.new(f"EyeShardPoly_{i}")
        bm_s = bmesh.new()
        bmesh.ops.create_icosphere(bm_s, subdivisions=1, radius=rad_s)
        bmesh.ops.scale(bm_s, vec=(0.85, 0.62, 1.35), verts=bm_s.verts)
        bm_s.to_mesh(smesh)
        bm_s.free()
        smesh.materials.append(m_sh)
        so = bpy.data.objects.new(f"EyeShard_{i}", smesh)
        so.location = (ox, oy, oz)
        so.rotation_euler = tuple(math.radians(a) for a in (rx, ry, 19.0 * i))
        so["semantic_role"] = "prop"
        col.objects.link(so)
    p5 = props_dir / "prop_filter_eye_shard_01.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(p5.resolve()))
    _reg_prop("prop_filter_eye_shard_01", p5, [0.28, 0.18, 0.28], ["shard", "eye", "filter"], "handheld_orb")

    # 4. `prop_green_digit_stream_01` — Intact Voxel Pink Pig (for live movement -> `digital_dissolve` into green digits!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection
    m_pig = make_flat_mat("PigPink", (0.92, 0.56, 0.60, 1.0), roughness=0.65)
    m_snout = make_flat_mat("PigSnout", (0.82, 0.42, 0.48, 1.0), roughness=0.65)
    m_eye = make_flat_mat("PigEye", (0.06, 0.06, 0.08, 1.0), roughness=0.30)
    _add_solid_box_to_col("PigBody", col, (0.0, 0.0, 0.46), (0.50, 0.80, 0.44), m_pig)
    _add_solid_box_to_col("PigHead", col, (0.0, 0.52, 0.58), (0.42, 0.42, 0.42), m_pig)
    _add_solid_box_to_col("PigSnout", col, (0.0, 0.75, 0.50), (0.22, 0.10, 0.16), m_snout)
    _add_solid_box_to_col("PigEyeL", col, (-0.14, 0.73, 0.62), (0.06, 0.04, 0.06), m_eye)
    _add_solid_box_to_col("PigEyeR", col, (0.14, 0.73, 0.62), (0.06, 0.04, 0.06), m_eye)
    for lx, ly in ((-0.16, 0.26), (0.16, 0.26), (-0.16, -0.26), (0.16, -0.26)):
        _add_solid_box_to_col(f"PigLeg_{lx}_{ly}", col, (lx, ly, 0.14), (0.16, 0.16, 0.28), m_pig)
    p6 = props_dir / "prop_green_digit_stream_01.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(p6.resolve()))
    _reg_prop("prop_green_digit_stream_01", p6, [0.55, 1.05, 0.82], ["pig", "creature", "dissolve"], "vfx_prop")

    return prop_manifests


def build_and_register_all() -> None:
    pbr = build_block_textures()
    c_dir = PROJECT_ROOT / "assets" / "characters"
    e_dir = PROJECT_ROOT / "assets" / "environments" / "buildings"
    p_dir = PROJECT_ROOT / "assets" / "props" / "interactive"

    all_manifests: List[Dict[str, Any]] = []

    # 1. Build 5 Clean Vanilla Dark-Cinema Characters (`armor_style="vanilla_clean"` — zero knight pauldrons!)
    char_specs = [
        (
            "entity_000_v2",
            (198, 152, 124),
            ((0.06, 0.44, 0.52, 1.0), (0.09, 0.54, 0.62, 1.0)),
            ((0.12, 0.14, 0.36, 1.0), (0.16, 0.19, 0.46, 1.0)),
            (0.15, 0.10, 0.07, 1.0),
            (0.03, 0.03, 0.04),
            False,
            "vanilla_clean",
            0.0,
            False,
            0.0,
            "explorer_hero",
            ["entity_000", "him_origin", "alpha", "vanilla_clean", "v2"],
        ),
        (
            "entity_000_glitch_v2",
            (192, 146, 118),
            ((0.06, 0.42, 0.48, 1.0), (0.09, 0.52, 0.58, 1.0)),
            ((0.12, 0.13, 0.36, 1.0), (0.16, 0.18, 0.46, 1.0)),
            (0.15, 0.10, 0.07, 1.0),
            (0.03, 0.03, 0.04),
            False,
            "vanilla_clean",
            0.0,
            False,
            0.0,
            "mythic_entity",
            ["entity_000", "glitch", "null_pointer", "vanilla_clean", "v2"],
        ),
        (
            "herobrine_him_v2",
            (194, 148, 120),
            ((0.05, 0.42, 0.50, 1.0), (0.08, 0.52, 0.60, 1.0)),
            ((0.11, 0.13, 0.34, 1.0), (0.15, 0.18, 0.44, 1.0)),
            (0.14, 0.09, 0.06, 1.0),
            (1.0, 1.0, 1.0),
            False,
            "vanilla_clean",
            18.0,
            True,
            11.0,
            "mythic_entity",
            ["herobrine", "him", "white_eyes", "vanilla_clean", "v2"],
        ),
        (
            "steve_miner_v2",
            (204, 158, 128),
            ((0.08, 0.52, 0.62, 1.0), (0.12, 0.62, 0.72, 1.0)),
            ((0.16, 0.20, 0.52, 1.0), (0.20, 0.26, 0.62, 1.0)),
            (0.20, 0.13, 0.08, 1.0),
            (0.22, 0.36, 0.86),
            False,
            "vanilla_clean",
            0.55,
            False,
            0.0,
            "explorer_hero",
            ["steve", "rookie", "player", "vanilla_clean", "v2"],
        ),
        (
            "system_scavenger_v2",
            (230, 235, 245),
            ((0.92, 0.96, 1.0, 1.0), (0.96, 0.99, 1.0, 1.0)),
            ((0.88, 0.92, 0.98, 1.0), (0.94, 0.97, 1.0, 1.0)),
            (0.95, 0.10, 0.12, 1.0),
            (1.0, 0.10, 0.12),
            False,
            "vanilla_clean",
            2.0,
            False,
            0.0,
            "mythic_entity",
            ["scavenger", "system", "purge", "geometric", "v2"],
        ),
        (
            "alpha_villager_v2",
            (182, 132, 102),
            ((0.28, 0.17, 0.09, 1.0), (0.34, 0.21, 0.12, 1.0)),
            ((0.18, 0.11, 0.06, 1.0), (0.22, 0.14, 0.08, 1.0)),
            (0.14, 0.09, 0.05, 1.0),
            (0.12, 0.42, 0.18),
            False,
            "civilian_tunic",
            0.0,
            False,
            0.0,
            "civilian_cloth",
            ["villager", "alpha", "npc", "vanilla_clean", "v2"],
        ),
        (
            "alpha_zombie_v2",
            (92, 142, 74),
            ((0.06, 0.40, 0.46, 1.0), (0.08, 0.48, 0.54, 1.0)),
            ((0.14, 0.14, 0.34, 1.0), (0.18, 0.18, 0.42, 1.0)),
            (0.08, 0.18, 0.07, 1.0),
            (0.02, 0.03, 0.02),
            False,
            "vanilla_clean",
            0.0,
            False,
            0.0,
            "civilian_cloth",
            ["zombie", "alpha", "undead", "vanilla_clean", "v2"],
        ),
    ]

    for aid, st, jc, pc, hc, er, cape, astyle, eye_em, hollow_w, eye_pt, arch, tags in char_specs:
        bp = c_dir / aid / f"{aid}.blend"
        eff_eye_mode = (
            "dark_soul"
            if aid in ("entity_000_v2", "entity_000_glitch_v2", "alpha_zombie_v2")
            else ("emissive_god" if hollow_w else "expressive")
        )
        build_voxel_humanoid_v2(
            output_path=bp,
            asset_id=aid,
            skin_tone_rgb255=st,
            jacket_colors=jc,
            pants_colors=pc,
            hair_color=hc,
            eye_rgb=er,
            with_cape=cape,
            armor_style=astyle,
            pbr=pbr,
            eye_emission_strength=eye_em,
            pure_white_hollow_eyes=hollow_w,
            eye_point_light_energy=eye_pt,
            eye_mode=eff_eye_mode,
        )
        if aid in ("entity_000_v2", "alpha_zombie_v2"):
            _polish_entity_000_matte_eyes(bp, aid)
        elif aid == "entity_000_glitch_v2":
            _attach_entity_000_glitch_patches(bp, aid)
        elif aid == "herobrine_him_v2":
            _polish_him_white_eyes_and_particles(bp, aid)
        elif aid == "system_scavenger_v2":
            _customize_system_scavenger(bp, aid)

        all_manifests.append(
            {
                "asset_id": aid,
                "type": "character",
                "version": "2.0.0",
                "uri": f"asset://characters/{aid}@2.0.0",
                "file_path": bp.relative_to(PROJECT_ROOT).as_posix(),
                "format": "blend",
                "content_sha256": sha256_file(bp),
                "rig_profile": "voxel_humanoid_v2",
                "archetype": arch,
                "bounds_m": [0.88, 0.56, 1.86],
                "capabilities": ["locomotion", "facial_rig", "recessed_face_v2", "viseme_shapekeys", "weapon_sockets", "articulated_hands"],
                "dependencies": [],
                "anchors": {
                    "hand_r": {"bone": "forearm_r", "position": [0.34, 0.0, 0.68]},
                    "hand_l": {"bone": "forearm_l", "position": [-0.34, 0.0, 0.68]},
                    "back": {"bone": "torso", "position": [0.0, -0.14, 1.18]},
                    "head": {"bone": "head", "position": [0.0, 0.0, 1.60]},
                },
                "tags": tags,
                "license": {"type": "CC0-1.0", "commercial_use": True},
                "provenance": {
                    "source": "baitong_ep01_v2_foundry",
                    "author": "Voxel Animation Studio",
                    "evidence_uri": "local://build_baitong_ep01_assets",
                },
            }
        )

    # 2. Build 4 Multi-Chunk `1m=16px` Episode 1 Environments
    env_builders = [
        ("alpha_dead_world_001", _build_alpha_dead_world_v2, ["alpha", "dead_world", "cabin", "uv_atlas_16px", "strata"], "wood_cabin", [40.0, 40.0, 14.0]),
        ("alpha_void_island_001", _build_alpha_void_island_v2, ["void", "island", "strata", "uv_atlas_16px"], "natural_terrain", [12.0, 12.0, 10.0]),
        ("code_vision_void_001", _build_code_vision_void_v2, ["code", "matrix", "wireframe", "rift"], "fortress_stone", [40.0, 40.0, 12.0]),
        ("new_era_oak_forest_001", _build_new_era_oak_forest_v2, ["forest", "oak", "leafless", "uv_atlas_16px", "daylight"], "natural_terrain", [44.0, 44.0, 14.0]),
        ("void_black_epilogue_001", _build_void_black_epilogue_v2, ["void", "black", "epilogue"], "fortress_stone", [16.0, 16.0, 4.0]),
    ]
    for eid, builder_fn, etags, earch, ebnds in env_builders:
        ep = e_dir / f"{eid}.blend"
        anchors = builder_fn(ep, eid)
        all_manifests.append(
            {
                "asset_id": eid,
                "version": "1.0.0",
                "uri": f"asset://environments/{eid}@1.0.0",
                "content_sha256": sha256_file(ep),
                "file_path": ep.relative_to(PROJECT_ROOT).as_posix(),
                "type": "environment",
                "format": "blend",
                "rig_profile": None,
                "archetype": earch,
                "tags": etags,
                "bounds_m": ebnds,
                "anchors": anchors,
                "capabilities": ["open_front_door", "uv_atlas_16px"],
                "dependencies": [],
                "license": {"type": "CC0-1.0", "commercial_use": True},
                "provenance": {
                    "source": "baitong_ep01_v2_foundry",
                    "author": "Voxel Animation Studio",
                    "evidence_uri": "local://build_baitong_ep01_assets",
                },
            }
        )

    # 3. Build Custom Props
    all_manifests.extend(_build_ep01_props(p_dir))

    # 4. Sync Asset Registry & Index
    reg_dir = PROJECT_ROOT / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    for m in all_manifests:
        (reg_dir / f"{m['asset_id']}.manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    idx_path = reg_dir / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    new_ids = {m["asset_id"] for m in all_manifests}
    merged_assets = [a for a in idx_data.get("assets", []) if a.get("asset_id") not in new_ids] + all_manifests
    idx_data["assets"] = merged_assets
    idx_data["counts"] = {
        "characters": sum(1 for a in merged_assets if a.get("type") == "character"),
        "environments": sum(1 for a in merged_assets if a.get("type") == "environment"),
        "props": sum(1 for a in merged_assets if a.get("type") == "prop"),
        "total": len(merged_assets),
    }
    idx_path.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")
    print(f"BAITONG_EP01_V2_ASSETS_READY: built={len(all_manifests)} registry_total={len(merged_assets)}", flush=True)


if __name__ == "__main__":
    build_and_register_all()
