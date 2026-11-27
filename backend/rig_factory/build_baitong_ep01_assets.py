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
def _attach_entity_000_glitch_patches(blend_path: Path, asset_id: str) -> None:
    """Attach corruption glitch checkerboard patches onto `entity_000_glitch_v2` (eyes already use `eye_mode='dark_soul'`)."""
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


def _customize_system_scavenger(blend_path: Path, asset_id: str = "system_scavenger_v2") -> None:
    """Sculpt `system_scavenger_v2` with AgX chroma-preserving crimson `[DELETE]` error frames & white vector tentacles."""
    bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
    col = bpy.data.collections.get(f"Char_{asset_id}") or bpy.context.scene.collection
    arm = bpy.data.objects.get(f"{asset_id}_rig")

    for o in list(bpy.data.objects):
        if o != arm and o.type == "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    white_geo = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_PureWhiteGeo", (0.96, 0.99, 1.0), emission_strength=14.0)
    red_err = make_agx_chroma_emissive_mat(bpy, f"{asset_id}_CrimsonErrFrame", (1.0, 0.08, 0.12), emission_strength=3.8)
    core_dark = make_flat_mat(f"{asset_id}_KernelCore", (0.03, 0.04, 0.07, 1.0), roughness=0.12, metallic=0.85)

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
        for o in (
            _add_wireframe_box_to_col(f"{asset_id}_HeadOcta", col, (0.0, 0.0, 1.78), (0.52, 0.52, 0.52), white_geo, 0.030, (45.0, 0.0, 45.0)),
            _add_wireframe_box_to_col(f"{asset_id}_HeadErr", col, (0.0, 0.06, 1.78), (0.40, 0.40, 0.40), red_err, 0.024, (0.0, 0.0, 0.0)),
            _add_solid_box_to_col(f"{asset_id}_OpticEye", col, (0.0, 0.16, 1.78), (0.24, 0.08, 0.10), red_err),
        ):
            _bind(o, "head")

        for o in (
            _add_wireframe_box_to_col(f"{asset_id}_TorsoFrame", col, (0.0, 0.0, 1.12), (0.54, 0.40, 0.52), white_geo, 0.032, (0.0, 22.0, 45.0)),
            _add_wireframe_box_to_col(f"{asset_id}_TorsoErrBox", col, (0.0, 0.18, 1.12), (0.36, 0.18, 0.34), red_err, 0.022, (10.0, -8.0, 0.0)),
            _add_solid_box_to_col(f"{asset_id}_CorePrism", col, (0.0, -0.06, 1.12), (0.18, 0.18, 0.24), core_dark),
        ):
            _bind(o, "torso")

        for sgn, lbl in ((-1.0, "l"), (1.0, "r")):
            _bind(_add_wireframe_box_to_col(f"{asset_id}_TentUp_{lbl}", col, (sgn * 0.68, 0.0, 1.16), (0.18, 0.18, 0.40), white_geo, 0.022, (0.0, sgn * 16.0, 20.0)), f"arm_{lbl}")
            _bind(_add_wireframe_box_to_col(f"{asset_id}_TentLo_{lbl}", col, (sgn * 0.76, 0.08, 0.62), (0.15, 0.15, 0.36), white_geo, 0.020, (18.0, 0.0, 32.0)), f"forearm_{lbl}")
            _bind(_add_wireframe_box_to_col(f"{asset_id}_ClawErr_{lbl}", col, (sgn * 0.80, 0.14, 0.34), (0.20, 0.20, 0.20), red_err, 0.018, (45.0, 45.0, 0.0)), f"forearm_{lbl}")
            _bind(_add_wireframe_box_to_col(f"{asset_id}_Tail_{lbl}", col, (sgn * 0.24, -0.06, 0.28), (0.14, 0.14, 0.38), white_geo, 0.020, (0.0, -sgn * 8.0, 45.0)), f"leg_{lbl}")

        ld = bpy.data.lights.new(f"{asset_id}_ScavLight", type="POINT")
        ld.energy = 32.0
        ld.color = (1.0, 0.24, 0.28)
        lo = bpy.data.objects.new(f"{asset_id}_ScavLight", ld)
        lo.location = (0.0, 0.32, 1.35)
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

    # Rich surrounding multi-height leafy oak trees
    for tx, tz, th in (
        (-7, 4, 6),
        (6, 3, 7),
        (-9, -3, 7),
        (8, -2, 6),
        (-6, -10, 7),
        (7, -11, 7),
        (-12, 9, 8),
        (11, 8, 7),
    ):
        top_here = max([y for (x, y, z) in cwb.blocks if x == tx and z == tz] or [63])
        cwb.stamp_oak_tree(tx, top_here + 1, tz, height=th, leafless=False)

    # Iconic Eerie LEAFLESS OAK TREES (`无叶的橡树`) in the foggy clearing (`mz = -6` -> `VSDL_Y = +6.0m`)!
    cwb.stamp_oak_tree(tx=2, base_y=64, tz=-6, height=6, leafless=True)
    cwb.stamp_oak_tree(tx=-3, base_y=64, tz=-8, height=6, leafless=True)
    cwb.stamp_oak_tree(tx=4, base_y=64, tz=-9, height=5, leafless=True)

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

    # 2. `prop_scavenger_halo_01` — Colossal Merged Pure-White & Crimson Purge Halo (animated via `prop.keyframes`!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection
    m_hw = make_agx_chroma_emissive_mat(bpy, "HaloWhite", (0.96, 0.99, 1.0), emission_strength=16.0)
    m_hr = make_agx_chroma_emissive_mat(bpy, "HaloRed", (1.0, 0.08, 0.14), emission_strength=3.8)
    _add_wireframe_box_to_col("HaloRingOuter", col, (0.0, 0.0, 0.0), (6.2, 6.2, 0.34), m_hw, 0.080, (0.0, 0.0, 0.0), "prop")
    _add_wireframe_box_to_col("HaloRingDiag", col, (0.0, 0.0, 0.0), (6.0, 6.0, 0.28), m_hw, 0.070, (0.0, 0.0, 45.0), "prop")
    _add_wireframe_box_to_col("HaloRingInner", col, (0.0, 0.0, -0.20), (3.4, 3.4, 0.26), m_hr, 0.055, (0.0, 0.0, 22.5), "prop")
    for k in range(8):
        ang = (2.0 * math.pi * k) / 8.0
        _add_solid_box_to_col(f"HaloSpear_{k}", col, (math.cos(ang) * 2.7, math.sin(ang) * 2.7, -0.48), (0.15, 0.15, 0.98), m_hw)
    p4 = props_dir / "prop_scavenger_halo_01.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(p4.resolve()))
    _reg_prop("prop_scavenger_halo_01", p4, [6.4, 6.4, 1.3], ["halo", "scavenger", "purge"], "vfx_prop")

    # 3. `prop_filter_eye_shard_01` — Gray-Blue Render-Distance & Shader-Filter Eye Shards
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection
    m_sh = make_agx_chroma_emissive_mat(bpy, "FilterShard", (0.48, 0.76, 0.96), emission_strength=4.2)
    for i, (ox, oy, oz, rx, ry) in enumerate((
        (-0.09, 0.02, 0.08, 18.0, -24.0),
        (0.09, -0.01, 0.06, -15.0, 28.0),
        (0.0, 0.05, 0.17, 35.0, 12.0),
        (-0.05, -0.04, -0.02, -22.0, -18.0),
    )):
        _add_solid_box_to_col(f"EyeShard_{i}", col, (ox, oy, oz), (0.08, 0.04, 0.10), m_sh, (rx, ry, 14.0 * i))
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
    ]

    for aid, st, jc, pc, hc, er, cape, astyle, eye_em, hollow_w, eye_pt, arch, tags in char_specs:
        bp = c_dir / aid / f"{aid}.blend"
        eff_eye_mode = "dark_soul" if aid.startswith("entity_000") else ("emissive_god" if hollow_w else "expressive")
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
        if aid == "entity_000_glitch_v2":
            _attach_entity_000_glitch_patches(bp, aid)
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
