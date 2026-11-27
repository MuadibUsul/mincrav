"""Heroic 3D Layered Voxel Armor, 3D Pixel-Relief Extruded Weapons/Shields & Medieval Fortress Citadel Builder.

Builds reusable Squared-Media / Minecraft-Dungeons-grade high-detail 3D assets directly inside Blender 5.3:
1. `iron_knight_006`: `voxel_humanoid_v1`-compatible Heroic Dark-Iron Vanguard Knight featuring:
   - 3D Recessed T-Visor Greathelm with inner shadow cavity & glowing visor eyes,
   - Dual-tier tilted 3D Pauldrons (shoulder plates) with silver pixel-bevel rims + Gauntlet Vambraces,
   - 3D Layered Cuirass (chestplate), belt buckle, articulated hip Tassets, central Tabard, Knee Cops & Sabatons!
2. `prop_greatsword_iron_07` & `prop_tower_shield_crest_08`:
   - 3D multi-depth pixel-relief extruded broad greatsword (recessed fuller, flared tip, riveted crossguard)
     and heavy heraldic tower shield (bronze notched frame + 3D raised shield crest).
3. `fortress_gate_011`:
   - Epic Medieval Fortress Gatehouse with twin crenellated stone-and-spruce towers, portcullis iron bars,
     3D hanging voxel iron chains, rooftop flaming braziers, wrought-iron hanging warm lanterns, mixed
     cobblestone/moss/dirt road, multi-tier stepped voxel hillsides, and 6-tier pagoda spruce pines!
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh  # type: ignore[import-not-found]
import bpy  # type: ignore[import-not-found]
from mathutils import Euler, Matrix, Vector  # type: ignore[import-not-found]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ber.build_p0_assets import (
    PX,
    VoxelSceneBatcher,
    _add_plain_bone_part,
    build_voxel_humanoid_v1,
    make_flat_mat,
    make_pbr_block_mat,
)
from backend.ber.pixel_textures import build_block_textures


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _add_armored_bone_plate(
    name: str,
    center_px: Tuple[float, float, float],
    size_px: Tuple[float, float, float],
    mat: bpy.types.Material,
    arm: bpy.types.Object,
    bone_name: str,
    col: bpy.types.Collection,
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_m: float = 0.0045,
) -> bpy.types.Object:
    """Create a beveled 3D armor plate in character-pixel coordinates (`1px = 0.05625m`) parented to `bone_name`."""
    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=(center_px[0] * PX, center_px[1] * PX, center_px[2] * PX),
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_px[0] * PX, size_px[1] * PX, size_px[2] * PX)
    obj.rotation_euler = (
        math.radians(rot_deg[0]),
        math.radians(rot_deg[1]),
        math.radians(rot_deg[2]),
    )
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Box-project world-scale pixel UVs so `16x16` forged-iron texture stays crisp across armor plates!
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in face.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * 1.4 + 0.5, co.y * 1.4 + 0.5
            elif ax >= ay:
                u, v = co.y * 1.4 + 0.5, co.z * 1.4 + 0.5
            else:
                u, v = co.x * 1.4 + 0.5, co.z * 1.4 + 0.5
            lp[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()

    obj.data.materials.append(mat)
    if bevel_m > 0.0:
        bev = obj.modifiers.new("ArmorBevel", "BEVEL")
        bev.width = bevel_m
        bev.segments = 1
        bev.limit_method = "ANGLE"

    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)

    world_mat = obj.matrix_world.copy()
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    bone = arm.data.bones[bone_name]
    tail_mat = arm.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    obj.matrix_parent_inverse = tail_mat.inverted()
    obj.matrix_world = world_mat
    return obj


def build_iron_knight_006(output_path: Path, pbr: Dict[str, Dict[str, Path]]) -> Path:
    """Build Heroic 3D Layered Dark-Iron Vanguard Knight (`iron_knight_006`, 100% `voxel_humanoid_v1` compatible)."""
    asset_id = "iron_knight_006"
    # 1. Start with full `voxel_humanoid_v1` base rig in dark gambeson/chainmail tones
    build_voxel_humanoid_v1(
        output_path=output_path,
        asset_id=asset_id,
        jacket_colors=((0.16, 0.17, 0.20, 1.0), (0.24, 0.26, 0.30, 1.0)),
        pants_colors=((0.13, 0.12, 0.11, 1.0), (0.18, 0.17, 0.16, 1.0)),
        hair_color=(0.14, 0.14, 0.16, 1.0),
        eye_rgb=(0.82, 0.88, 0.76),
    )

    # Re-open or modify active scene right in memory before final save!
    col = bpy.data.collections.get(f"Char_{asset_id}") or bpy.context.scene.collection
    arm = bpy.data.objects[f"{asset_id}_rig"]

    # Hide civilian 3D hair bangs so the Greathelm sits cleanly over the head!
    for obj in list(bpy.data.objects):
        if any(h_tag in obj.name for h_tag in ("_Hair", "_CollarBack")):
            bpy.data.objects.remove(obj, do_unlink=True)

    m_iron = make_pbr_block_mat("Armor_DarkForgedIron", pbr["dark_forged_iron"], bump_strength=0.42, metallic=0.52)
    m_trim = make_pbr_block_mat("Armor_SteelBevelTrim", pbr["steel_bevel_trim"], bump_strength=0.36, metallic=0.58)
    m_dark_cavity = make_flat_mat("Armor_VisorShadow", (0.03, 0.035, 0.04, 1.0), roughness=0.90)
    m_leather = make_flat_mat("Armor_DarkLeather", (0.19, 0.13, 0.09, 1.0), roughness=0.78)
    m_tabard = make_flat_mat("Armor_TabardSlate", (0.12, 0.16, 0.22, 1.0), roughness=0.82)

    # Make knight eyes glow subtly inside the recessed visor shadow!
    for m in bpy.data.materials:
        if m.name.endswith("_Pupil") and m.node_tree:
            bsdf = m.node_tree.nodes.get("Principled BSDF")
            if bsdf and "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 2.4

    # A. 3D Recessed T-Visor Greathelm (`head` bone: head box is centered at `(0, 0, 28)` size `(8, 8, 8)`)
    # Dark shadow mask around face so visor recess looks deep
    _add_armored_bone_plate(f"{asset_id}_VisorMask", (0.0, 3.85, 27.6), (7.6, 0.55, 2.8), m_dark_cavity, arm, "head", col, bevel_m=0.001)
    # Helmet Crown & Back/Side Shell
    _add_armored_bone_plate(f"{asset_id}_HelmTop", (0.0, -0.1, 31.6), (9.1, 9.3, 2.1), m_iron, arm, "head", col)
    _add_armored_bone_plate(f"{asset_id}_HelmCrest", (0.0, -0.1, 32.6), (2.1, 9.6, 1.15), m_trim, arm, "head", col)
    _add_armored_bone_plate(f"{asset_id}_HelmBack", (0.0, -4.15, 27.8), (9.1, 1.4, 8.2), m_iron, arm, "head", col)
    _add_armored_bone_plate(f"{asset_id}_HelmSideL", (-4.25, -0.3, 27.8), (1.1, 8.6, 8.0), m_iron, arm, "head", col)
    _add_armored_bone_plate(f"{asset_id}_HelmSideR", (4.25, -0.3, 27.8), (1.1, 8.6, 8.0), m_iron, arm, "head", col)
    # Heavy Brow Visor Bar + Iconic Central Nose-Guard + Cheek/Jaw Mandibles (forming the Knight T-Visor!)
    _add_armored_bone_plate(f"{asset_id}_HelmBrow", (0.0, 4.35, 29.55), (9.3, 1.35, 1.85), m_trim, arm, "head", col)
    _add_armored_bone_plate(f"{asset_id}_HelmNoseBar", (0.0, 4.52, 27.15), (1.45, 1.10, 4.9), m_trim, arm, "head", col)
    _add_armored_bone_plate(f"{asset_id}_HelmJawL", (-2.65, 4.28, 25.55), (3.35, 1.25, 3.35), m_iron, arm, "head", col)
    _add_armored_bone_plate(f"{asset_id}_HelmJawR", (2.65, 4.28, 25.55), (3.35, 1.25, 3.35), m_iron, arm, "head", col)

    # B. 3D Layered Heroic Cuirass (Chestplate), Gorget, Belt & Tabard (`torso` & `pelvis`)
    _add_armored_bone_plate(f"{asset_id}_Gorget", (0.0, 0.1, 23.6), (8.8, 5.4, 1.5), m_trim, arm, "torso", col)
    _add_armored_bone_plate(f"{asset_id}_ChestUpper", (0.0, 0.15, 20.4), (9.4, 5.8, 5.4), m_iron, arm, "torso", col)
    _add_armored_bone_plate(f"{asset_id}_ChestTrim", (0.0, 0.22, 18.0), (9.6, 6.0, 1.05), m_trim, arm, "torso", col)
    _add_armored_bone_plate(f"{asset_id}_SternumBar", (0.0, 2.95, 20.5), (1.5, 0.65, 5.6), m_trim, arm, "torso", col)
    _add_armored_bone_plate(f"{asset_id}_AbPlate", (0.0, 0.1, 15.6), (8.6, 5.0, 3.8), m_iron, arm, "torso", col)
    # Belt, Forged Buckle & Hanging Front Tabard
    _add_armored_bone_plate(f"{asset_id}_WarBelt", (0.0, 0.0, 13.0), (8.9, 5.3, 1.7), m_leather, arm, "pelvis", col)
    _add_armored_bone_plate(f"{asset_id}_BeltBuckle", (0.0, 2.65, 13.0), (2.8, 0.75, 2.3), m_trim, arm, "pelvis", col)
    _add_armored_bone_plate(f"{asset_id}_Tabard", (0.0, 2.45, 9.6), (3.5, 0.55, 5.6), m_tabard, arm, "pelvis", col)

    # C. Dual-Tier Tilted Heroic Pauldrons (`arm_l` & `arm_r`) + Forearm Vambraces (`forearm_l` & `forearm_r`)
    for sign, side, b_up, b_lo in ((-1.0, "L", "arm_l", "forearm_l"), (1.0, "R", "arm_r", "forearm_r")):
        tilt = (0.0, -13.0 * sign, 0.0)
        _add_armored_bone_plate(f"{asset_id}_PauldronMain_{side}", (6.65 * sign, 0.0, 22.6), (5.8, 6.2, 4.6), m_iron, arm, b_up, col, rot_deg=tilt)
        _add_armored_bone_plate(f"{asset_id}_PauldronRim_{side}", (6.75 * sign, 0.0, 24.7), (6.1, 6.5, 1.05), m_trim, arm, b_up, col, rot_deg=tilt)
        _add_armored_bone_plate(f"{asset_id}_PauldronLower_{side}", (6.55 * sign, 0.0, 19.8), (5.3, 5.6, 2.1), m_trim, arm, b_up, col, rot_deg=tilt)
        _add_armored_bone_plate(f"{asset_id}_Vambrace_{side}", (6.05 * sign, 0.1, 15.2), (4.65, 4.75, 4.2), m_iron, arm, b_lo, col)
        _add_armored_bone_plate(f"{asset_id}_VambraceCuff_{side}", (6.05 * sign, 0.1, 17.2), (4.85, 4.95, 0.95), m_trim, arm, b_lo, col)
        _add_armored_bone_plate(f"{asset_id}_Gauntlet_{side}", (6.05 * sign, 0.15, 12.6), (4.45, 4.55, 2.5), m_iron, arm, b_lo, col)

    # D. Articulated Hip Tassets (`leg_l/r`) + Knee Cops, Shin Greaves & Heavy Sabatons (`shin_l/r`)
    for sign, side, b_th, b_sh in ((-1.0, "L", "leg_l", "shin_l"), (1.0, "R", "leg_r", "shin_r")):
        _add_armored_bone_plate(
            f"{asset_id}_Tasset_{side}",
            (4.45 * sign, 0.1, 10.2),
            (1.25, 5.2, 4.8),
            m_iron,
            arm,
            b_th,
            col,
            rot_deg=(0.0, -12.0 * sign, 0.0),
        )
        _add_armored_bone_plate(f"{asset_id}_KneeCop_{side}", (2.05 * sign, 2.15, 6.2), (4.5, 1.1, 2.3), m_trim, arm, b_sh, col)
        _add_armored_bone_plate(f"{asset_id}_Greave_{side}", (2.05 * sign, 0.1, 3.6), (4.7, 4.8, 4.2), m_iron, arm, b_sh, col)
        _add_armored_bone_plate(f"{asset_id}_Sabaton_{side}", (2.05 * sign, 0.55, 1.05), (4.95, 5.7, 2.1), m_trim, arm, b_sh, col)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path.resolve()))
    return output_path


def build_greatsword_prop_07(output_path: Path, pbr: Dict[str, Dict[str, Path]]) -> Path:
    """Build 3D Multi-Depth Pixel-Relief Dark-Iron Broad Greatsword (`prop_greatsword_iron_07`).

    Authored in normalized Character Socket Space (`+X Right`, `+Y Forward`, `+Z Up`):
    - Origin `(0, 0, 0)` is inside the palm grip,
    - Blade extends along `+Y` (`Character Forward` when `rot_deg = [0, 0, 0]`, `1.48m` long),
    - Cutting edges & crossguard span `±Z` (`Up/Down`), flat fuller faces `±X`.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("Prop_prop_greatsword_iron_07")
    bpy.context.scene.collection.children.link(col)

    m_blade_edge = make_pbr_block_mat("Sword_SteelEdge", pbr["steel_bevel_trim"], bump_strength=0.35, metallic=0.68)
    m_fuller = make_pbr_block_mat("Sword_DarkFuller", pbr["dark_forged_iron"], bump_strength=0.45, metallic=0.58)
    m_guard = make_pbr_block_mat("Sword_IronGuard", pbr["steel_bevel_trim"], bump_strength=0.40, metallic=0.62)
    m_grip = make_flat_mat("Sword_LeatherGrip", (0.20, 0.13, 0.09, 1.0), roughness=0.82)

    b = VoxelSceneBatcher("prop_greatsword_iron_07", col)
    # Pommel & Leather Grip (`Y = -0.26 .. +0.06m`)
    b.add_box("guard", m_guard, (0.0, -0.24, 0.0), (0.11, 0.09, 0.11))
    b.add_box("grip", m_grip, (0.0, -0.09, 0.0), (0.065, 0.24, 0.075))
    # Heavy Riveted Crossguard (`Y = +0.07m`, span in Z `0.46m`)
    b.add_box("guard", m_guard, (0.0, 0.07, 0.0), (0.10, 0.09, 0.46))
    b.add_box("edge", m_blade_edge, (0.0, 0.07, 0.24), (0.11, 0.10, 0.05))
    b.add_box("edge", m_blade_edge, (0.0, 0.07, -0.24), (0.11, 0.10, 0.05))
    b.add_box("guard", m_guard, (0.0, 0.16, 0.0), (0.11, 0.10, 0.17))  # Ricasso collar
    # Broad Blade: Recessed Dark-Iron Fuller Core + Raised Sharp Steel Cutting Edges!
    b.add_box("fuller", m_fuller, (0.0, 0.78, 0.0), (0.048, 1.18, 0.18))
    b.add_box("edge", m_blade_edge, (0.0, 0.78, 0.112), (0.032, 1.18, 0.048))
    b.add_box("edge", m_blade_edge, (0.0, 0.78, -0.112), (0.032, 1.18, 0.048))
    # Iconic Flared Executioner / Vanguard Tip (`Y = 1.38 .. 1.48m`) matching reference image!
    b.add_box("edge", m_blade_edge, (0.0, 1.38, 0.145), (0.038, 0.08, 0.065))
    b.add_box("edge", m_blade_edge, (0.0, 1.38, -0.145), (0.038, 0.08, 0.065))
    b.add_box("edge", m_blade_edge, (0.0, 1.42, 0.0), (0.036, 0.12, 0.25))

    for o in b.flush(bevel_width=0.004):
        o["semantic_role"] = "prop"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path.resolve()))
    return output_path


def build_tower_shield_prop_08(output_path: Path, pbr: Dict[str, Dict[str, Path]]) -> Path:
    """Build Heavy Heraldic Tower Shield (`prop_tower_shield_crest_08`) with 3D Raised Bronze Frame & Crest.

    Authored in normalized Character Socket Space (`+X Right`, `+Y Forward`, `+Z Up`):
    - At `rot_deg = [0, 0, 0]`, Shield stands 100% upright (`+Z` = World Up, `-Z` = World Down),
    - Front Bronze Crest faces `+Y` (`Character Forward`, directly toward the viewer!),
    - Shield width spans `±X`.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("Prop_prop_tower_shield_crest_08")
    bpy.context.scene.collection.children.link(col)

    m_face = make_flat_mat("Shield_DarkSlate", (0.11, 0.12, 0.14, 1.0), roughness=0.52, metallic=0.45)
    m_bronze = make_pbr_block_mat("Shield_BronzeTrim", pbr["bronze_trim"], bump_strength=0.40, metallic=0.62)
    m_crest_dark = make_flat_mat("Shield_CrestBg", (0.09, 0.10, 0.12, 1.0), roughness=0.65, metallic=0.4)
    m_handle = make_flat_mat("Shield_Straps", (0.20, 0.13, 0.09, 1.0), roughness=0.8)

    b = VoxelSceneBatcher("prop_tower_shield_crest_08", col)
    # Recessed Main Dark-Iron Shield Body (`0.72m` wide along X, `1.34m` tall along Z; `+Z` is UP!)
    b.add_box("face", m_face, (0.0, 0.06, -0.02), (0.70, 0.07, 1.28))
    # Raised 3D Bronze Notched Frame & Corner Bosses (`Y = +0.085` facing forward!)
    b.add_box("bronze", m_bronze, (0.0, 0.085, 0.62), (0.76, 0.09, 0.09))    # Top rim (`+Z` = Up!)
    b.add_box("bronze", m_bronze, (0.0, 0.085, -0.66), (0.76, 0.09, 0.09))   # Bottom rim (`-Z` = Down!)
    b.add_box("bronze", m_bronze, (0.35, 0.085, -0.02), (0.08, 0.09, 1.34))  # Right vertical rim
    b.add_box("bronze", m_bronze, (-0.35, 0.085, -0.02), (0.08, 0.09, 1.34)) # Left vertical rim
    # Decorative inward frame lugs (exact match to reference shield!)
    for lz in (0.54, -0.02, -0.56):
        b.add_box("bronze", m_bronze, (0.28, 0.095, lz), (0.09, 0.09, 0.08))
        b.add_box("bronze", m_bronze, (-0.28, 0.095, lz), (0.09, 0.09, 0.08))
    b.add_box("bronze", m_bronze, (0.0, 0.095, 0.54), (0.12, 0.09, 0.09))
    b.add_box("bronze", m_bronze, (0.0, 0.095, -0.58), (0.12, 0.09, 0.09))

    # Central 3D Extruded Heraldic Escutcheon Crest (`Y = +0.11 .. +0.145` facing forward!)
    b.add_box("bronze", m_bronze, (0.0, 0.11, 0.02), (0.34, 0.06, 0.40))
    b.add_box("crest_bg", m_crest_dark, (0.0, 0.125, 0.03), (0.26, 0.05, 0.30))
    b.add_box("bronze", m_bronze, (0.0, 0.14, 0.05), (0.16, 0.05, 0.19))   # Crowned Lion/Skull motif
    b.add_box("bronze", m_bronze, (0.0, 0.11, -0.20), (0.20, 0.06, 0.10))  # Pointed shield tip (down `-Z`)
    # Inner arm grip straps (`Y = -0.02`)
    b.add_box("handle", m_handle, (0.0, -0.02, 0.04), (0.26, 0.08, 0.12))

    for o in b.flush(bevel_width=0.004):
        o["semantic_role"] = "prop"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path.resolve()))
    return output_path


def build_fortress_gate_011(output_path: Path, pbr: Dict[str, Dict[str, Path]]) -> Path:
    """Build Epic Medieval Fortress Gatehouse & Stepped Mountain Vista (`fortress_gate_011`)."""
    asset_id = "fortress_gate_011"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new(f"Env_{asset_id}")
    scene.collection.children.link(col)

    m_road = make_pbr_block_mat("PBR_MixedRoad", pbr["courtyard_mixed_road"], bump_strength=0.48, uv_scale=0.5)
    m_ashlar = make_pbr_block_mat("PBR_FortressAshlar", pbr["fortress_ashlar"], bump_strength=0.52)
    m_moss = make_pbr_block_mat("PBR_MossyStone", pbr["stone_brick_mossy"], bump_strength=0.50)
    m_grass = make_pbr_block_mat("PBR_HillGrass", pbr["forest_grass"], bump_strength=0.35)
    m_dirt = make_flat_mat("PBR_CliffDirt", (0.34, 0.23, 0.15, 1.0), roughness=0.92)
    m_log = make_pbr_block_mat("PBR_SpruceBeam", pbr["spruce_log"], bump_strength=0.52)
    m_plank = make_pbr_block_mat("PBR_OakPlank", pbr["oak_planks"], bump_strength=0.42)
    m_pine = make_pbr_block_mat("PBR_PagodaPine", pbr["pine_leaves"], bump_strength=0.38)
    m_iron = make_flat_mat("PBR_PortcullisIron", (0.18, 0.20, 0.23, 1.0), roughness=0.38, metallic=0.88)
    m_lantern = make_pbr_block_mat(
        "Lantern_Core",
        pbr["warm_lantern_glass"],
        bump_strength=0.25,
        uv_scale=2.0,
        emission_rgba=(1.0, 0.62, 0.18, 1.0),
        emission_strength=3.8,
    )
    m_brazier = make_flat_mat(
        "Brazier_Fire",
        (1.0, 0.52, 0.14, 1.0),
        roughness=0.15,
        emission_rgba=(1.0, 0.45, 0.08, 1.0),
        emission_strength=22.0,
    )
    m_door = make_pbr_block_mat("PBR_CrimsonDoor", pbr["crimson_door"], bump_strength=0.50)
    m_brass = make_flat_mat("Brass_Handle", (0.90, 0.72, 0.26, 1.0), roughness=0.24, metallic=0.90)

    b = VoxelSceneBatcher(asset_id, col)

    # 1. Broad Courtyard Mixed Road (`Y = -16..+22, X = -4.2..+4.2, Z_top = 0.0m`) + Low Stone Parapet Curbs!
    b.add_box("road", m_road, (0.0, 3.0, -0.50), (8.4, 38.0, 1.0))
    b.add_box("grass", m_grass, (-16.0, 4.0, -0.52), (24.0, 46.0, 1.0))
    b.add_box("grass", m_grass, (16.0, 4.0, -0.52), (24.0, 46.0, 1.0))
    # Courtyard parapet side walls (matching the low stone curbs on left & right of reference image!)
    b.add_box("ashlar", m_ashlar, (-3.85, 0.5, 0.36), (0.85, 20.0, 0.72))
    b.add_box("moss", m_moss, (-3.85, 0.5, 0.78), (0.98, 20.2, 0.16))
    b.add_box("ashlar", m_ashlar, (3.85, 0.5, 0.36), (0.85, 20.0, 0.72))
    b.add_box("moss", m_moss, (3.85, 0.5, 0.78), (0.98, 20.2, 0.16))

    # 2. Stepped Voxel Hillside Terraces + 6-Tier Pagoda Spruce Forest on Left & Right Vista!
    for step_i in range(1, 6):
        w_left = 13.0 - step_i * 1.6
        b.add_box("dirt", m_dirt, (-9.8 - step_i * 1.3, 4.0 + step_i * 1.4, step_i * 0.9 - 0.5), (w_left, 26.0, 0.9))
        b.add_box("grass", m_grass, (-9.8 - step_i * 1.3, 4.0 + step_i * 1.4, step_i * 0.9 + 0.02), (w_left, 26.0, 0.18))
        b.add_box("dirt", m_dirt, (11.5 + step_i * 1.4, 6.0 + step_i * 1.5, step_i * 0.85 - 0.5), (w_left, 24.0, 0.85))
        b.add_box("grass", m_grass, (11.5 + step_i * 1.4, 6.0 + step_i * 1.5, step_i * 0.85 + 0.02), (w_left, 24.0, 0.18))

    def _add_pagoda_pine(tx: float, ty: float, base_z: float, scale_h: float = 1.0) -> None:
        trunk_h = 5.6 * scale_h
        b.add_box("log", m_log, (tx, ty, base_z + trunk_h * 0.5), (0.76, 0.76, trunk_h))
        tiers = [
            (1.9, 3.3, 0.85),
            (3.0, 2.7, 0.80),
            (4.0, 2.1, 0.75),
            (4.9, 1.5, 0.70),
            (5.7, 0.95, 0.75),
        ]
        for z_rel, span, th in tiers:
            b.add_box("pine", m_pine, (tx, ty, base_z + z_rel * scale_h), (span, span, th))

    for px, py, pz, ps in (
        (-6.8, 1.2, 0.0, 1.08),
        (-9.4, 6.2, 1.6, 1.05),
        (-11.8, 11.2, 2.5, 1.15),
        (-7.8, 14.5, 1.2, 0.95),
        (10.8, 14.0, 1.6, 1.05),
    ):
        _add_pagoda_pine(px, py, pz, ps)

    # 3. Twin Crenellated Fortress Guard Towers (`X = -4.6, Y = 10.6` Left Tower; `X = +5.8, Y = 8.4` Right Bastion)!
    # Placed at `Y = 8.4..10.6` with a `Z = 4.2..5.3m` central bridge so wide sky + God-Rays shine behind the hero's head!
    def _add_guard_tower(cx: float, cy: float, width_x: float, depth_y: float, tower_h: float) -> None:
        b.add_box("moss", m_moss, (cx, cy, 1.0), (width_x + 0.32, depth_y + 0.32, 2.0))
        b.add_box("ashlar", m_ashlar, (cx, cy, tower_h * 0.5), (width_x, depth_y, tower_h))
        # Dark-spruce corner timber pillars
        hw, hd = width_x * 0.5, depth_y * 0.5
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                b.add_box("log", m_log, (cx + sx * hw, cy + sy * hd, tower_h * 0.5), (0.48, 0.48, tower_h + 0.2))
        # Recessed arrow-slit windows
        b.add_box("iron", m_iron, (cx, cy - hd - 0.02, tower_h * 0.56), (0.40, 0.14, 1.75))
        # Overhanging stone crown + Crenellated Battlement Merlons (casts God-Ray shadow shafts!)
        b.add_box("ashlar", m_ashlar, (cx, cy, tower_h + 0.30), (width_x + 0.62, depth_y + 0.62, 0.60))
        merlon_z = tower_h + 0.98
        for mx in (-hw - 0.12, 0.0, hw + 0.12):
            b.add_box("ashlar", m_ashlar, (cx + mx, cy - hd - 0.14, merlon_z), (0.78, 0.58, 0.80))
            b.add_box("ashlar", m_ashlar, (cx + mx, cy + hd + 0.14, merlon_z), (0.78, 0.58, 0.80))
        # Wall torch bracket + Warm Lantern on front face of tower!
        b.add_box("log", m_log, (cx, cy - hd - 0.35, 3.6), (0.22, 0.52, 0.22))
        b.add_box("lantern", m_lantern, (cx, cy - hd - 0.50, 3.24), (0.36, 0.36, 0.44))
        # Hanging 3D Voxel Iron Chains under tower eaves!
        for ch_z in range(int(tower_h) - 3, int(tower_h) + 1):
            b.add_box("iron", m_iron, (cx + (hw + 0.24) * (-1.0 if cx > 0 else 1.0), cy - hd, float(ch_z) - 0.25), (0.09, 0.12, 0.42))

    _add_guard_tower(-4.6, 10.6, 3.8, 3.8, 9.2)
    _add_guard_tower(5.8, 8.2, 4.4, 5.2, 10.2)
    # Right courtyard bastion curtain wall extending forward to support the warm hanging lanterns!
    b.add_box("ashlar", m_ashlar, (5.2, 2.2, 2.6), (2.4, 8.2, 5.2))
    b.add_box("moss", m_moss, (4.6, 2.2, 0.85), (1.4, 8.4, 1.7))

    # 4. Central Fortress Gatehouse Bridge (`Z = 4.0..5.2m`), Portcullis Iron Grille & Rooftop Braziers!
    b.add_box("ashlar", m_ashlar, (-2.15, 10.8, 2.6), (1.5, 2.0, 5.2))
    b.add_box("ashlar", m_ashlar, (2.85, 10.8, 2.6), (1.5, 2.0, 5.2))
    # Upper Gatehouse Bridge (`Z = 4.1..5.3m`) + Battlement Walkway Railing (`Z = 5.7m`) + Flaming Braziers!
    b.add_box("ashlar", m_ashlar, (0.4, 10.8, 4.65), (6.8, 2.2, 1.3))
    for rx in [x * 0.62 for x in range(-4, 6)]:
        b.add_box("log", m_log, (rx, 9.8, 5.65), (0.16, 0.16, 0.72))
    b.add_box("plank", m_plank, (0.4, 9.8, 5.98), (6.4, 0.15, 0.15))
    # Burning Braziers on Gatehouse Bridge!
    for bzx in (-1.9, 2.5):
        b.add_box("iron", m_iron, (bzx, 10.0, 5.58), (0.58, 0.58, 0.50))
        b.add_box("brazier", m_brazier, (bzx, 10.0, 5.98), (0.46, 0.46, 0.40))
    # Raised Iron Portcullis Teeth & Hanging Chains inside Gate Archway!
    for px_bar in (-1.0, -0.45, 0.1, 0.65, 1.2, 1.75):
        b.add_box("iron", m_iron, (px_bar, 10.8, 3.45), (0.10, 0.10, 1.45))
    for cz in (4.8, 5.4, 6.0, 6.6, 7.2):
        b.add_box("iron", m_iron, (-1.45, 9.5, cz), (0.09, 0.11, 0.40))
        b.add_box("iron", m_iron, (2.25, 9.5, cz), (0.09, 0.11, 0.40))

    # 5. Foreground & Midground Wrought-Iron Hanging Warm Lanterns on Right Parapet (exact match to reference!)
    for ly, lx_wall, post_h in ((-2.35, 3.85, 2.45), (2.85, 3.85, 2.30)):
        b.add_box("plank", m_plank, (lx_wall, ly, post_h * 0.5 + 0.35), (0.26, 0.26, post_h))
        b.add_box("plank", m_plank, (lx_wall - 0.52, ly, post_h + 0.28), (1.20, 0.22, 0.20))
        b.add_box("iron", m_iron, (lx_wall - 0.92, ly, post_h + 0.02), (0.09, 0.09, 0.34))
        b.add_box("iron", m_iron, (lx_wall - 0.92, ly, post_h - 0.20), (0.52, 0.52, 0.10))
        b.add_box("lantern", m_lantern, (lx_wall - 0.92, ly, post_h - 0.48), (0.44, 0.44, 0.50))
        b.add_box("iron", m_iron, (lx_wall - 0.92, ly, post_h - 0.76), (0.48, 0.48, 0.08))

    b.flush(bevel_width=0.008)

    # Interactive Fortress Keep Gate Door (`prop_front_door` at `Y = 12.0` so all VSDL door_open scripts work too!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.52, 12.0, 1.06))
    door = bpy.context.active_object
    door.name = "prop_front_door"
    door["semantic_role"] = "interactive_door"
    door.scale = (1.04, 0.14, 2.12)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for v in door.data.vertices:
        v.co.x += 0.52
    door.data.materials.append(m_door)
    for c in list(door.users_collection):
        c.objects.unlink(door)
    col.objects.link(door)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.40, 11.90, 1.05))
    hnd = bpy.context.active_object
    hnd.name = "DoorHandle"
    hnd.scale = (0.08, 0.10, 0.20)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    hnd.data.materials.append(m_brass)
    for c in list(hnd.users_collection):
        c.objects.unlink(hnd)
    col.objects.link(hnd)
    hnd.parent = door
    hnd.matrix_parent_inverse = door.matrix_world.inverted()

    # Dedicated warm point light right at foreground right lantern (`(3.18, -1.85, 2.25)`) for rich warm road bounce!
    fg_ld = bpy.data.lights.new("Fortress_Foreground_Lantern_Light", type="POINT")
    fg_ld.energy = 165.0
    fg_ld.color = (1.0, 0.62, 0.22)
    fg_ld.shadow_soft_size = 0.35
    fg_lo = bpy.data.objects.new("Fortress_Foreground_Lantern_Light", fg_ld)
    fg_lo.location = (3.05, -1.85, 2.25)
    col.objects.link(fg_lo)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path.resolve()))
    return output_path


def register_heroic_assets() -> None:
    pbr = build_block_textures()
    char_blend = PROJECT_ROOT / "assets" / "characters" / "iron_knight_006" / "iron_knight_006.blend"
    sword_blend = PROJECT_ROOT / "assets" / "props" / "prop_greatsword_iron_07" / "prop_greatsword_iron_07.blend"
    shield_blend = PROJECT_ROOT / "assets" / "props" / "prop_tower_shield_crest_08" / "prop_tower_shield_crest_08.blend"
    fort_blend = PROJECT_ROOT / "assets" / "environments" / "fortress_gate_011" / "fortress_gate_011.blend"

    build_iron_knight_006(char_blend, pbr)
    build_greatsword_prop_07(sword_blend, pbr)
    build_tower_shield_prop_08(shield_blend, pbr)
    build_fortress_gate_011(fort_blend, pbr)

    manifests = [
        {
            "asset_id": "iron_knight_006",
            "type": "character",
            "version": "1.0.0",
            "uri": "asset://characters/iron_knight_006@1.0.0",
            "file_path": char_blend.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(char_blend),
            "rig_profile": "voxel_humanoid_v1",
            "bounds_m": [0.95, 0.62, 1.92],
            "capabilities": ["locomotion", "facial_rig", "weapon_sockets", "layered_armor_3d"],
            "dependencies": [],
            "anchors": {
                "hand_r": {"bone": "forearm_r", "position": [0.36, 0.0, 0.72]},
                "hand_l": {"bone": "forearm_l", "position": [-0.36, 0.0, 0.72]},
                "head": {"bone": "head", "position": [0.0, 0.0, 1.62]},
            },
            "tags": ["knight", "armor", "heroic", "iron", "warrior", "medieval"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "procedural_heroic_voxel", "author": "Voxel Animation Studio", "evidence_uri": "local://heroic_voxel_builder"},
        },
        {
            "asset_id": "prop_greatsword_iron_07",
            "type": "prop",
            "version": "1.0.0",
            "uri": "asset://props/prop_greatsword_iron_07@1.0.0",
            "file_path": sword_blend.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(sword_blend),
            "bounds_m": [0.12, 1.68, 0.44],
            "capabilities": ["hand_socket"],
            "dependencies": [],
            "anchors": {"grip": {"position": [0.0, 0.0, 0.0]}},
            "tags": ["sword", "greatsword", "weapon", "iron", "medieval"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "procedural_heroic_voxel", "author": "Voxel Animation Studio", "evidence_uri": "local://heroic_voxel_builder"},
        },
        {
            "asset_id": "prop_tower_shield_crest_08",
            "type": "prop",
            "version": "1.0.0",
            "uri": "asset://props/prop_tower_shield_crest_08@1.0.0",
            "file_path": shield_blend.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(shield_blend),
            "bounds_m": [0.18, 0.78, 1.38],
            "capabilities": ["hand_socket"],
            "dependencies": [],
            "anchors": {"grip": {"position": [0.0, 0.0, 0.0]}},
            "tags": ["shield", "tower_shield", "armor", "crest", "medieval"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "procedural_heroic_voxel", "author": "Voxel Animation Studio", "evidence_uri": "local://heroic_voxel_builder"},
        },
        {
            "asset_id": "fortress_gate_011",
            "type": "environment",
            "version": "1.0.0",
            "uri": "asset://environments/fortress_gate_011@1.0.0",
            "file_path": fort_blend.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(fort_blend),
            "bounds_m": [42.0, 44.0, 14.0],
            "capabilities": ["door_open", "godrays_ready", "practical_lanterns"],
            "dependencies": [],
            "anchors": {
                "front_door": {"position": [0.4, 7.2, 2.2]},
                "door_handle": {"position": [0.40, 11.90, 1.05], "hinge_object": "prop_front_door"},
                "courtyard_center": {"position": [0.0, -1.5, 0.0]},
                "interior_focal": {"position": [0.4, 14.5, 1.8]},
            },
            "tags": ["fortress", "castle", "citadel", "gatehouse", "medieval", "towers"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "procedural_heroic_voxel", "author": "Voxel Animation Studio", "evidence_uri": "local://heroic_voxel_builder"},
        },
    ]

    reg_dir = PROJECT_ROOT / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    for m in manifests:
        (reg_dir / f"{m['asset_id']}.manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    idx_path = PROJECT_ROOT / "assets" / "registry" / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    new_ids = {m["asset_id"] for m in manifests}
    idx_data["assets"] = [a for a in idx_data.get("assets", []) if a.get("asset_id") not in new_ids] + manifests
    idx_path.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")
    print(f"HEROIC_ASSETS_READY: count={len(idx_data['assets'])}", flush=True)


if __name__ == "__main__":
    register_heroic_assets()
