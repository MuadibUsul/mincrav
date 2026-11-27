"""P1 Non-Humanoid Quadruped Mount, Giant Boss & Hostile Minecraft Mob Rig Builder.

Builds & registers 5 new production-ready CC0 3D `.blend` assets inside Blender 5.3:
1. `warhorse_mount_001` (`rig_profile: voxel_quadruped_v1`): Armored Destrier Warhorse with 4 articulated legs,
   neck/head/tail bones, dark-iron barding plates, and dorsal `saddle` socket for horseback riders!
2. `skeleton_archer_007` (`rig_profile: voxel_humanoid_v1`): 3D hollowed ribcage, spine & skull Undead Archer.
3. `enderman_shadow_008` (`rig_profile: voxel_humanoid_v1`): Elongated obsidian Void Stalker with glowing violet eyes.
4. `iron_golem_boss_009` (`rig_profile: voxel_giant_boss_v1`): `2.85m` tall moss-covered Stone & Iron Citadel Boss.
5. `prop_recurve_bow_09` (`type: prop`): 3D recurve warbow with taut string & knocked steel-tipped voxel arrow.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bpy  # type: ignore[import-not-found]
from mathutils import Matrix, Vector  # type: ignore[import-not-found]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ber.build_p0_assets import PX, VoxelSceneBatcher, make_flat_mat, make_pbr_block_mat
from backend.ber.heroic_voxel_builder import _add_armored_bone_plate
from backend.ber.pixel_textures import build_block_textures


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _create_rig_armature(asset_id: str, rig_profile: str, col: bpy.types.Collection, bone_specs: List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float], Optional[str], bool, Tuple[float, float, float]]]) -> bpy.types.Object:
    arm_d = bpy.data.armatures.new(f"{asset_id}_rig")
    arm = bpy.data.objects.new(f"{asset_id}_rig", arm_d)
    arm["rig_profile"] = rig_profile
    arm["asset_id"] = asset_id
    col.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_d.edit_bones
    for nm, h, t, par, conn, rz in bone_specs:
        b = eb.new(nm)
        b.head = (h[0] * PX, h[1] * PX, h[2] * PX)
        b.tail = (t[0] * PX, t[1] * PX, t[2] * PX)
        if par:
            b.parent = eb[par]
            b.use_connect = conn
        b.align_roll(Vector(rz))
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
    return arm


def build_warhorse_mount_001(out_path: Path, pbr: Dict[str, Dict[str, Path]]) -> Path:
    """Build Armored Destrier Warhorse (`warhorse_mount_001`, `voxel_quadruped_v1` with `saddle` bone)."""
    aid = "warhorse_mount_001"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Char_{aid}")
    bpy.context.scene.collection.children.link(col)

    bones = [
        ("root", (0, 0, 0), (0, 0, 4), None, False, (0, -1, 0)),
        ("pelvis", (0, -6, 17), (0, 6, 17), "root", False, (0, 0, 1)),
        ("torso", (0, -7, 18), (0, 8, 18), "pelvis", False, (0, 0, 1)),
        ("saddle", (0, -1.0, 22.0), (0, -1.0, 25.0), "torso", False, (0, -1, 0)),
        ("neck", (0, 7.0, 19.5), (0, 11.5, 27.5), "torso", False, (0, -1, 0)),
        ("head", (0, 11.5, 27.5), (0, 16.5, 25.5), "neck", True, (0, 0, 1)),
        ("tail", (0, -9.5, 20.0), (0, -13.5, 13.0), "pelvis", False, (0, -1, 0)),
        ("leg_fl", (-3.2, 6.2, 14.0), (-3.2, 6.2, 7.0), "torso", False, (0, 1, 0)),
        ("shin_fl", (-3.2, 6.2, 7.0), (-3.2, 6.2, 0.0), "leg_fl", True, (0, 1, 0)),
        ("leg_fr", (3.2, 6.2, 14.0), (3.2, 6.2, 7.0), "torso", False, (0, 1, 0)),
        ("shin_fr", (3.2, 6.2, 7.0), (3.2, 6.2, 0.0), "leg_fr", True, (0, 1, 0)),
        ("leg_bl", (-3.2, -6.5, 14.0), (-3.2, -6.5, 7.0), "pelvis", False, (0, 1, 0)),
        ("shin_bl", (-3.2, -6.5, 7.0), (-3.2, -6.5, 0.0), "leg_bl", True, (0, 1, 0)),
        ("leg_br", (3.2, -6.5, 14.0), (3.2, -6.5, 7.0), "pelvis", False, (0, 1, 0)),
        ("shin_br", (3.2, -6.5, 7.0), (3.2, -6.5, 0.0), "leg_br", True, (0, 1, 0)),
    ]
    arm = _create_rig_armature(aid, "voxel_quadruped_v1", col, bones)

    m_coat = make_flat_mat("Horse_ChestnutCoat", (0.24, 0.15, 0.10, 1.0), roughness=0.78)
    m_mane = make_flat_mat("Horse_DarkMane", (0.08, 0.07, 0.07, 1.0), roughness=0.85)
    m_iron = make_pbr_block_mat("Horse_DarkBarding", pbr["dark_forged_iron"], bump_strength=0.42, metallic=0.55)
    m_bronze = make_pbr_block_mat("Horse_BronzeTrim", pbr["bronze_trim"], bump_strength=0.38, metallic=0.65)
    m_leather = make_flat_mat("Horse_SaddleLeather", (0.32, 0.18, 0.09, 1.0), roughness=0.72)
    m_hoof = make_flat_mat("Horse_Hoof", (0.10, 0.10, 0.11, 1.0), roughness=0.55)

    # Horse Barrel Body, Saddle & Armored Flank Barding
    _add_armored_bone_plate(f"{aid}_Body", (0, 0.0, 18.0), (9.6, 18.5, 9.2), m_coat, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_BardingFront", (0, 5.2, 18.4), (10.3, 8.2, 8.6), m_iron, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_BardingRear", (0, -5.4, 18.4), (10.2, 7.6, 8.2), m_iron, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_BardingTrim", (0, 0.0, 14.2), (10.5, 18.8, 1.2), m_bronze, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_SaddleSeat", (0, -0.8, 22.8), (8.2, 7.5, 1.8), m_leather, arm, "saddle", col)
    _add_armored_bone_plate(f"{aid}_SaddleCantle", (0, -4.0, 24.0), (7.6, 1.5, 2.2), m_bronze, arm, "saddle", col)

    # Neck, Mane, Snout & Armored Chanfron (Headplate)
    _add_armored_bone_plate(f"{aid}_Neck", (0, 9.2, 23.5), (5.2, 5.6, 10.5), m_coat, arm, "neck", col, rot_deg=(-28.0, 0.0, 0.0))
    _add_armored_bone_plate(f"{aid}_Mane", (0, 6.8, 24.8), (1.6, 2.2, 10.2), m_mane, arm, "neck", col, rot_deg=(-28.0, 0.0, 0.0))
    _add_armored_bone_plate(f"{aid}_HeadBox", (0, 13.8, 26.8), (5.4, 8.2, 5.2), m_coat, arm, "head", col, rot_deg=(18.0, 0.0, 0.0))
    _add_armored_bone_plate(f"{aid}_Chanfron", (0, 14.2, 28.4), (5.8, 7.6, 2.2), m_iron, arm, "head", col, rot_deg=(18.0, 0.0, 0.0))
    _add_armored_bone_plate(f"{aid}_EarL", (-2.0, 11.2, 30.2), (1.1, 1.1, 2.4), m_coat, arm, "head", col)
    _add_armored_bone_plate(f"{aid}_EarR", (2.0, 11.2, 30.2), (1.1, 1.1, 2.4), m_coat, arm, "head", col)
    _add_armored_bone_plate(f"{aid}_Tail", (0, -11.2, 16.5), (2.2, 2.4, 9.5), m_mane, arm, "tail", col, rot_deg=(24.0, 0.0, 0.0))

    # 4 Articulated Legs & Hooves
    for nm_u, nm_l, lx, ly in (("leg_fl", "shin_fl", -3.2, 6.2), ("leg_fr", "shin_fr", 3.2, 6.2), ("leg_bl", "shin_bl", -3.2, -6.5), ("leg_br", "shin_br", 3.2, -6.5)):
        _add_armored_bone_plate(f"{aid}_{nm_u}", (lx, ly, 10.6), (3.2, 3.4, 7.2), m_coat, arm, nm_u, col)
        _add_armored_bone_plate(f"{aid}_{nm_l}", (lx, ly, 4.2), (2.9, 3.0, 6.4), m_coat, arm, nm_l, col)
        _add_armored_bone_plate(f"{aid}_hoof_{nm_l}", (lx, ly, 0.8), (3.2, 3.4, 1.6), m_hoof, arm, nm_l, col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))
    return out_path


def _standard_humanoid_bones(scale_z: float = 1.0, shoulder_x: float = 6.0) -> List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float], Optional[str], bool, Tuple[float, float, float]]]:
    s = scale_z
    return [
        ("root", (0, 0, 0), (0, 0, 4 * s), None, False, (0, -1, 0)),
        ("pelvis", (0, 0, 11 * s), (0, 0, 13 * s), "root", False, (0, -1, 0)),
        ("torso", (0, 0, 12.5 * s), (0, 0, 23.5 * s), "pelvis", False, (0, -1, 0)),
        ("neck", (0, 0, 23.5 * s), (0, 0, 24.5 * s), "torso", True, (0, -1, 0)),
        ("head", (0, 0, 24.5 * s), (0, 0, 32.0 * s), "neck", True, (0, -1, 0)),
        ("brow_l", (-2.1, 4.0, 28.7 * s), (-2.1, 4.6, 28.7 * s), "head", False, (0, 0, 1)),
        ("brow_r", (2.1, 4.0, 28.7 * s), (2.1, 4.6, 28.7 * s), "head", False, (0, 0, 1)),
        ("eye_l", (-1.75, 4.0, 27.55 * s), (-1.75, 4.5, 27.55 * s), "head", False, (0, 0, 1)),
        ("eye_r", (1.75, 4.0, 27.55 * s), (1.75, 4.5, 27.55 * s), "head", False, (0, 0, 1)),
        ("mouth", (0.0, 4.0, 25.45 * s), (0.0, 4.6, 25.45 * s), "head", False, (0, 0, 1)),
        ("arm_l", (-shoulder_x, 0, 23.5 * s), (-shoulder_x, 0, 18.0 * s), "torso", False, (0, 1, 0)),
        ("forearm_l", (-shoulder_x, 0, 18.0 * s), (-shoulder_x, 0, 12.0 * s), "arm_l", True, (0, 1, 0)),
        ("arm_r", (shoulder_x, 0, 23.5 * s), (shoulder_x, 0, 18.0 * s), "torso", False, (0, 1, 0)),
        ("forearm_r", (shoulder_x, 0, 18.0 * s), (shoulder_x, 0, 12.0 * s), "arm_r", True, (0, 1, 0)),
        ("leg_l", (-2.2, 0, 12.0 * s), (-2.2, 0, 6.0 * s), "pelvis", False, (0, 1, 0)),
        ("shin_l", (-2.2, 0, 6.0 * s), (-2.2, 0, 0.0), "leg_l", True, (0, 1, 0)),
        ("leg_r", (2.2, 0, 12.0 * s), (2.2, 0, 6.0 * s), "pelvis", False, (0, 1, 0)),
        ("shin_r", (2.2, 0, 6.0 * s), (2.2, 0, 0.0), "leg_r", True, (0, 1, 0)),
    ]


def build_skeleton_archer_007(out_path: Path, pbr: Dict[str, Dict[str, Path]]) -> Path:
    """Build 3D Hollowed Ribcage & Skull Undead Skeleton Archer (`skeleton_archer_007`)."""
    aid = "skeleton_archer_007"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Char_{aid}")
    bpy.context.scene.collection.children.link(col)
    arm = _create_rig_armature(aid, "voxel_humanoid_v1", col, _standard_humanoid_bones(1.0, 5.6))

    m_bone = make_flat_mat("Skel_AgedBone", (0.78, 0.75, 0.68, 1.0), roughness=0.68)
    m_dark = make_flat_mat("Skel_HollowShadow", (0.04, 0.04, 0.05, 1.0), roughness=0.92)
    m_eye = make_flat_mat("Skel_SoulEye", (0.35, 0.88, 1.0, 1.0), roughness=0.1, emission_rgba=(0.35, 0.88, 1.0, 1.0), emission_strength=4.5)
    m_iron = make_pbr_block_mat("Skel_RustedHelm", pbr["dark_forged_iron"], bump_strength=0.45, metallic=0.48)

    # 3D Skull + Hollow Eye Cavities + Glowing Soul Pupils + Iron Pauldron
    _add_armored_bone_plate(f"{aid}_Cranium", (0, 0, 28.4), (7.8, 7.8, 6.8), m_bone, arm, "head", col)
    _add_armored_bone_plate(f"{aid}_Jaw", (0, 0.6, 24.8), (6.2, 6.4, 1.6), m_bone, arm, "mouth", col)
    _add_armored_bone_plate(f"{aid}_EyeCavity", (0, 3.65, 27.6), (6.6, 0.8, 1.8), m_dark, arm, "head", col)
    _add_armored_bone_plate(f"{aid}_EyeL", (-1.8, 3.95, 27.6), (1.1, 0.3, 0.9), m_eye, arm, "eye_l", col)
    _add_armored_bone_plate(f"{aid}_EyeR", (1.8, 3.95, 27.6), (1.1, 0.3, 0.9), m_eye, arm, "eye_r", col)
    _add_armored_bone_plate(f"{aid}_Cap", (0, 0, 31.8), (8.3, 8.3, 1.6), m_iron, arm, "head", col)

    # 3D Spine Column + 3 Hollow Ribcage Hoops + Pelvis!
    _add_armored_bone_plate(f"{aid}_Spine", (0, -1.1, 18.0), (2.1, 1.9, 11.5), m_bone, arm, "torso", col)
    for rz in (22.2, 19.6, 17.0):
        _add_armored_bone_plate(f"{aid}_Rib_{rz}", (0, 0.2, rz), (7.4, 3.8, 1.25), m_bone, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_Pelvis", (0, 0, 12.6), (7.2, 3.6, 1.8), m_bone, arm, "pelvis", col)
    _add_armored_bone_plate(f"{aid}_PauldronL", (-6.0, 0, 22.8), (4.5, 4.8, 3.2), m_iron, arm, "arm_l", col)

    # Slender Skeletal Limbs (`2.1px` thick bones!)
    for b_u, b_l, lx in (("arm_l", "forearm_l", -5.6), ("arm_r", "forearm_r", 5.6)):
        _add_armored_bone_plate(f"{aid}_{b_u}", (lx, 0, 20.8), (2.1, 2.1, 5.8), m_bone, arm, b_u, col)
        _add_armored_bone_plate(f"{aid}_{b_l}", (lx, 0, 15.0), (2.0, 2.0, 6.0), m_bone, arm, b_l, col)
    for b_u, b_l, lx in (("leg_l", "shin_l", -2.2), ("leg_r", "shin_r", 2.2)):
        _add_armored_bone_plate(f"{aid}_{b_u}", (lx, 0, 9.0), (2.2, 2.2, 6.0), m_bone, arm, b_u, col)
        _add_armored_bone_plate(f"{aid}_{b_l}", (lx, 0, 3.0), (2.1, 2.1, 6.0), m_bone, arm, b_l, col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))
    return out_path


def build_enderman_shadow_008(out_path: Path) -> Path:
    """Build Tall Elongated Void Stalker (`enderman_shadow_008`, `2.5m` tall on `voxel_humanoid_v1`)."""
    aid = "enderman_shadow_008"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Char_{aid}")
    bpy.context.scene.collection.children.link(col)
    s = 1.38
    arm = _create_rig_armature(aid, "voxel_humanoid_v1", col, _standard_humanoid_bones(s, 5.5))

    m_void = make_flat_mat("Ender_ObsidianSkin", (0.045, 0.04, 0.065, 1.0), roughness=0.55)
    m_eye = make_flat_mat("Ender_VioletEye", (0.88, 0.24, 1.0, 1.0), roughness=0.08, emission_rgba=(0.88, 0.24, 1.0, 1.0), emission_strength=8.5)
    m_core = make_flat_mat("Ender_VoidShard", (0.55, 0.14, 0.92, 1.0), roughness=0.15, emission_rgba=(0.55, 0.14, 0.92, 1.0), emission_strength=5.5)

    _add_armored_bone_plate(f"{aid}_Head", (0, 0, 27.8 * s), (7.8, 7.8, 7.8), m_void, arm, "head", col)
    _add_armored_bone_plate(f"{aid}_EyeL", (-2.2, 4.02, 27.2 * s), (2.4, 0.25, 0.95), m_eye, arm, "eye_l", col)
    _add_armored_bone_plate(f"{aid}_EyeR", (2.2, 4.02, 27.2 * s), (2.4, 0.25, 0.95), m_eye, arm, "eye_r", col)
    _add_armored_bone_plate(f"{aid}_Torso", (0, 0, 18.2 * s), (7.4, 3.8, 11.2 * s), m_void, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_VoidHeart", (0, 1.8, 19.5 * s), (2.2, 0.8, 2.2), m_core, arm, "torso", col)

    for b_u, b_l, lx in (("arm_l", "forearm_l", -5.5), ("arm_r", "forearm_r", 5.5)):
        _add_armored_bone_plate(f"{aid}_{b_u}", (lx, 0, 20.6 * s), (2.2, 2.2, 6.2 * s), m_void, arm, b_u, col)
        _add_armored_bone_plate(f"{aid}_{b_l}", (lx, 0, 14.5 * s), (2.1, 2.1, 6.8 * s), m_void, arm, b_l, col)
    for b_u, b_l, lx in (("leg_l", "shin_l", -2.2), ("leg_r", "shin_r", 2.2)):
        _add_armored_bone_plate(f"{aid}_{b_u}", (lx, 0, 9.0 * s), (2.2, 2.2, 6.2 * s), m_void, arm, b_u, col)
        _add_armored_bone_plate(f"{aid}_{b_l}", (lx, 0, 3.0 * s), (2.1, 2.1, 6.2 * s), m_void, arm, b_l, col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))
    return out_path


def build_iron_golem_boss_009(out_path: Path, pbr: Dict[str, Dict[str, Path]]) -> Path:
    """Build Towering `2.85m` Runic Moss-Covered Stone & Iron Golem Boss (`iron_golem_boss_009`)."""
    aid = "iron_golem_boss_009"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Char_{aid}")
    bpy.context.scene.collection.children.link(col)
    s = 1.56
    arm = _create_rig_armature(aid, "voxel_giant_boss_v1", col, _standard_humanoid_bones(s, 11.2))

    m_stone = make_pbr_block_mat("Golem_AncientStone", pbr["fortress_ashlar"], bump_strength=0.52)
    m_moss = make_pbr_block_mat("Golem_MossVine", pbr["stone_brick_mossy"], bump_strength=0.50)
    m_iron = make_pbr_block_mat("Golem_ForgedPlate", pbr["dark_forged_iron"], bump_strength=0.45, metallic=0.58)
    m_core = make_flat_mat("Golem_AmberCore", (1.0, 0.58, 0.12, 1.0), roughness=0.1, emission_rgba=(1.0, 0.58, 0.12, 1.0), emission_strength=9.5)

    # Tall Monolithic Golem Head + Glowing Eyes + Nose Ridge
    _add_armored_bone_plate(f"{aid}_Head", (0, 1.2, 27.6 * s), (8.4, 8.2, 10.2), m_stone, arm, "head", col)
    _add_armored_bone_plate(f"{aid}_Nose", (0, 5.6, 26.2 * s), (2.2, 1.6, 4.2), m_iron, arm, "head", col)
    _add_armored_bone_plate(f"{aid}_EyeL", (-2.2, 5.4, 28.4 * s), (1.8, 0.4, 1.1), m_core, arm, "eye_l", col)
    _add_armored_bone_plate(f"{aid}_EyeR", (2.2, 5.4, 28.4 * s), (1.8, 0.4, 1.1), m_core, arm, "eye_r", col)

    # Massive Barrel Chest + Mossy Shoulder Boulders + Glowing Runic Furnace Core!
    _add_armored_bone_plate(f"{aid}_Chest", (0, 0, 19.6 * s), (18.5, 10.6, 11.5), m_stone, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_MossShoulderL", (-6.2, 0.2, 23.4 * s), (7.6, 11.2, 4.2), m_moss, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_Core", (0, 5.4, 19.8 * s), (4.2, 0.8, 4.2), m_core, arm, "torso", col)
    _add_armored_bone_plate(f"{aid}_Waist", (0, 0, 13.6 * s), (10.5, 7.2, 5.2), m_iron, arm, "pelvis", col)

    # Long Heavy Slamming Arms + Pillar Legs
    for b_u, b_l, lx in (("arm_l", "forearm_l", -11.4), ("arm_r", "forearm_r", 11.4)):
        _add_armored_bone_plate(f"{aid}_{b_u}", (lx, 0, 20.0 * s), (5.2, 5.6, 9.5), m_moss if "l" in b_u else m_stone, arm, b_u, col)
        _add_armored_bone_plate(f"{aid}_{b_l}", (lx, 0.4, 11.5 * s), (5.8, 6.2, 11.5), m_iron, arm, b_l, col)
    for b_u, b_l, lx in (("leg_l", "shin_l", -4.4), ("leg_r", "shin_r", 4.4)):
        _add_armored_bone_plate(f"{aid}_{b_u}", (lx, 0, 9.2 * s), (5.8, 6.2, 8.2), m_stone, arm, b_u, col)
        _add_armored_bone_plate(f"{aid}_{b_l}", (lx, 0.3, 3.2 * s), (6.4, 7.0, 7.6), m_iron, arm, b_l, col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))
    return out_path


def build_recurve_bow_09(out_path: Path, pbr: Dict[str, Dict[str, Path]]) -> Path:
    """Build 3D Pixel-Stepped Yew & Steel Recurve Warbow (`prop_recurve_bow_09`)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("Prop_prop_recurve_bow_09")
    bpy.context.scene.collection.children.link(col)

    m_wood = make_pbr_block_mat("Bow_YewWood", pbr["spruce_log"], bump_strength=0.45)
    m_steel = make_pbr_block_mat("Bow_SteelTip", pbr["steel_bevel_trim"], bump_strength=0.35, metallic=0.65)
    m_string = make_flat_mat("Bow_String", (0.85, 0.84, 0.78, 1.0), roughness=0.6)
    m_fletch = make_flat_mat("Arrow_Feather", (0.92, 0.94, 0.96, 1.0), roughness=0.75)

    b = VoxelSceneBatcher("prop_recurve_bow_09", col)
    # Riser grip at `(0, 0, 0)`, curved limbs spanning `±Z` (`1.18m` tall), aiming `+Y` forward!
    b.add_box("grip", m_steel, (0.0, 0.02, 0.0), (0.055, 0.07, 0.22))
    for sign in (-1.0, 1.0):
        b.add_box("wood", m_wood, (0.0, -0.04, 0.22 * sign), (0.048, 0.065, 0.26))
        b.add_box("wood", m_wood, (0.0, -0.13, 0.42 * sign), (0.044, 0.060, 0.22))
        b.add_box("steel", m_steel, (0.0, -0.20, 0.56 * sign), (0.048, 0.065, 0.10))
    # Taut bowstring + knocked voxel arrow pointing `+Y`!
    b.add_box("string", m_string, (0.0, -0.21, 0.0), (0.014, 0.014, 1.12))
    b.add_box("wood", m_wood, (0.02, 0.16, 0.02), (0.024, 0.78, 0.024))
    b.add_box("steel", m_steel, (0.02, 0.58, 0.02), (0.055, 0.09, 0.055))
    b.add_box("fletch", m_fletch, (0.02, -0.20, 0.02), (0.065, 0.10, 0.065))

    for o in b.flush(bevel_width=0.003):
        o["semantic_role"] = "prop"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))
    return out_path


def register_p1_mobs_and_mounts() -> None:
    pbr = build_block_textures()
    c_dir = PROJECT_ROOT / "assets" / "characters"
    p_dir = PROJECT_ROOT / "assets" / "props"

    horse_p = build_warhorse_mount_001(c_dir / "warhorse_mount_001" / "warhorse_mount_001.blend", pbr)
    skel_p = build_skeleton_archer_007(c_dir / "skeleton_archer_007" / "skeleton_archer_007.blend", pbr)
    ender_p = build_enderman_shadow_008(c_dir / "enderman_shadow_008" / "enderman_shadow_008.blend")
    golem_p = build_iron_golem_boss_009(c_dir / "iron_golem_boss_009" / "iron_golem_boss_009.blend", pbr)
    bow_p = build_recurve_bow_09(p_dir / "prop_recurve_bow_09" / "prop_recurve_bow_09.blend", pbr)

    manifests = [
        {
            "asset_id": "warhorse_mount_001",
            "type": "character",
            "version": "1.0.0",
            "uri": "asset://characters/warhorse_mount_001@1.0.0",
            "file_path": horse_p.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(horse_p),
            "rig_profile": "voxel_quadruped_v1",
            "bounds_m": [0.65, 1.55, 1.72],
            "capabilities": ["locomotion", "mount_saddle"],
            "dependencies": [],
            "anchors": {"saddle": {"bone": "saddle", "position": [0.0, -0.06, 1.28]}},
            "tags": ["horse", "warhorse", "mount", "steed", "quadruped", "medieval"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "mob_and_mount_builder", "author": "Voxel Animation Studio", "evidence_uri": "local://mob_and_mount_builder"},
        },
        {
            "asset_id": "skeleton_archer_007",
            "type": "character",
            "version": "1.0.0",
            "uri": "asset://characters/skeleton_archer_007@1.0.0",
            "file_path": skel_p.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(skel_p),
            "rig_profile": "voxel_humanoid_v1",
            "bounds_m": [0.72, 0.45, 1.82],
            "capabilities": ["locomotion", "weapon_sockets", "undead_mob"],
            "dependencies": [],
            "anchors": {"hand_r": {"bone": "forearm_r", "position": [0.32, 0.0, 0.68]}, "hand_l": {"bone": "forearm_l", "position": [-0.32, 0.0, 0.68]}},
            "tags": ["skeleton", "archer", "undead", "mob", "monster"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "mob_and_mount_builder", "author": "Voxel Animation Studio", "evidence_uri": "local://mob_and_mount_builder"},
        },
        {
            "asset_id": "enderman_shadow_008",
            "type": "character",
            "version": "1.0.0",
            "uri": "asset://characters/enderman_shadow_008@1.0.0",
            "file_path": ender_p.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(ender_p),
            "rig_profile": "voxel_humanoid_v1",
            "bounds_m": [0.75, 0.45, 2.48],
            "capabilities": ["locomotion", "facial_rig", "void_mob"],
            "dependencies": [],
            "anchors": {"head": {"bone": "head", "position": [0.0, 0.0, 2.15]}},
            "tags": ["enderman", "void", "shadow", "mob", "monster"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "mob_and_mount_builder", "author": "Voxel Animation Studio", "evidence_uri": "local://mob_and_mount_builder"},
        },
        {
            "asset_id": "iron_golem_boss_009",
            "type": "character",
            "version": "1.0.0",
            "uri": "asset://characters/iron_golem_boss_009@1.0.0",
            "file_path": golem_p.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(golem_p),
            "rig_profile": "voxel_giant_boss_v1",
            "bounds_m": [1.65, 0.95, 2.85],
            "capabilities": ["locomotion", "heavy_slam", "giant_boss"],
            "dependencies": [],
            "anchors": {"head": {"bone": "head", "position": [0.0, 0.0, 2.55]}},
            "tags": ["golem", "boss", "giant", "guardian", "iron", "monster"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "mob_and_mount_builder", "author": "Voxel Animation Studio", "evidence_uri": "local://mob_and_mount_builder"},
        },
        {
            "asset_id": "prop_recurve_bow_09",
            "type": "prop",
            "version": "1.0.0",
            "uri": "asset://props/prop_recurve_bow_09@1.0.0",
            "file_path": bow_p.relative_to(PROJECT_ROOT).as_posix(),
            "format": "blend",
            "content_sha256": _sha256(bow_p),
            "bounds_m": [0.12, 0.85, 1.18],
            "capabilities": ["hand_socket"],
            "dependencies": [],
            "anchors": {"grip": {"position": [0.0, 0.0, 0.0]}},
            "tags": ["bow", "arrow", "weapon", "archer", "ranged"],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "mob_and_mount_builder", "author": "Voxel Animation Studio", "evidence_uri": "local://mob_and_mount_builder"},
        },
    ]

    reg_dir = PROJECT_ROOT / "assets" / "registry"
    for m in manifests:
        (reg_dir / f"{m['asset_id']}.manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    idx_path = reg_dir / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    new_ids = {m["asset_id"] for m in manifests}
    idx_data["assets"] = [a for a in idx_data.get("assets", []) if a.get("asset_id") not in new_ids] + manifests
    idx_path.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")
    print(f"P1_MOBS_AND_MOUNTS_READY: total_assets={len(idx_data['assets'])}", flush=True)


if __name__ == "__main__":
    register_p1_mobs_and_mounts()
