"""Build production-quality `assets/rigs/steve.blend` and `assets/scenes/misty_village.blend`.

Run inside portable Blender:
    ./runtime/blender/blender.exe --background --python backend/blender_scripts/build_mc_assets.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import bpy  # type: ignore[import-not-found]
from mathutils import Matrix, Vector  # type: ignore[import-not-found]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STEVE_RIG_OUT = PROJECT_ROOT / "assets" / "rigs" / "steve.blend"
VILLAGE_SCENE_OUT = PROJECT_ROOT / "assets" / "scenes" / "misty_village.blend"

PX = 1.85 / 32.0


def make_mat(
    name: str,
    rgba: Tuple[float, float, float, float],
    roughness: float = 0.85,
    emission_rgba: Tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        if emission_rgba is not None and emission_strength > 0.0:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = emission_rgba
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_voxel_textured_mat(
    name: str,
    color_a: Tuple[float, float, float, float],
    color_b: Tuple[float, float, float, float],
    scale: float = 16.0,
    roughness: float = 0.9,
) -> bpy.types.Material:
    """Create a crisp procedural pixelated Minecraft-style material using stepped Voronoi."""
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")

    tex_coord = nodes.new("ShaderNodeTexCoord")
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = scale
    vor.inputs["Randomness"].default_value = 0.0  # Pure grid cells = crisp MC pixels!
    vor.feature = "F1"

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale * 0.65
    noise.inputs["Detail"].default_value = 2.0

    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = color_a
    mix.inputs["B"].default_value = color_b

    # Quantize position via Voronoi Position output -> feeds Noise for flat per-pixel colors
    links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])
    links.new(vor.outputs["Position"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def add_rig_box(
    name: str,
    center_px: Tuple[float, float, float],
    size_px: Tuple[float, float, float],
    mat: bpy.types.Material,
    armature: bpy.types.Object,
    bone_name: str,
) -> bpy.types.Object:
    loc = (center_px[0] * PX, center_px[1] * PX, center_px[2] * PX)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_px[0] * PX, size_px[1] * PX, size_px[2] * PX)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)

    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    bone = armature.data.bones[bone_name]
    tail_matrix = armature.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    obj.matrix_parent_inverse = tail_matrix.inverted()
    return obj


def build_steve_rig() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    arm_data = bpy.data.armatures.new("Steve_Rig")
    arm = bpy.data.objects.new("Steve_Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(name: str, h: Tuple[float, float, float], t: Tuple[float, float, float], parent: str | None = None) -> None:
        b = eb.new(name)
        b.head = (h[0] * PX, h[1] * PX, h[2] * PX)
        b.tail = (t[0] * PX, t[1] * PX, t[2] * PX)
        if parent:
            b.parent = eb[parent]

    add_bone("Root", (0, 0, 0), (0, 0, 4))
    add_bone("Torso", (0, 0, 12), (0, 0, 24), "Root")
    add_bone("Head", (0, 0, 24), (0, 0, 32), "Torso")
    add_bone("Mouth", (0, 3.8, 25.4), (0, 4.6, 25.4), "Head")
    add_bone("Arm_L", (-6, 0, 23), (-6, 0, 12), "Torso")
    add_bone("Arm_R", (6, 0, 23), (6, 0, 12), "Torso")
    add_bone("Leg_L", (-2, 0, 12), (-2, 0, 0), "Root")
    add_bone("Leg_R", (2, 0, 12), (2, 0, 0), "Root")
    bpy.ops.object.mode_set(mode="OBJECT")

    skin_mat = make_mat("Steve_Skin", (0.78, 0.58, 0.44, 1.0), roughness=0.82)
    skin_dark = make_mat("Steve_Nose", (0.60, 0.41, 0.29, 1.0), roughness=0.85)
    hair_mat = make_mat("Steve_Hair", (0.16, 0.09, 0.05, 1.0), roughness=0.9)
    shirt_mat = make_mat("Steve_Shirt", (0.04, 0.58, 0.65, 1.0), roughness=0.8)
    shirt_dark = make_mat("Steve_ShirtDark", (0.02, 0.44, 0.50, 1.0), roughness=0.85)
    pants_mat = make_mat("Steve_Pants", (0.18, 0.20, 0.52, 1.0), roughness=0.85)
    shoe_mat = make_mat("Steve_Shoes", (0.22, 0.22, 0.24, 1.0), roughness=0.75)
    eye_white = make_mat("Steve_EyeWhite", (0.95, 0.95, 0.97, 1.0), roughness=0.35)
    eye_pupil = make_mat("Steve_EyeBlue", (0.18, 0.22, 0.62, 1.0), roughness=0.25)
    mouth_mat = make_mat("Steve_Mouth", (0.30, 0.16, 0.12, 1.0), roughness=0.7)

    # Legs
    add_rig_box("Leg_L_Pants", (-2.0, 0.0, 7.0), (3.95, 4.0, 10.0), pants_mat, arm, "Leg_L")
    add_rig_box("Leg_L_Shoe", (-2.0, 0.0, 1.0), (3.98, 4.05, 2.0), shoe_mat, arm, "Leg_L")
    add_rig_box("Leg_R_Pants", (2.0, 0.0, 7.0), (3.95, 4.0, 10.0), pants_mat, arm, "Leg_R")
    add_rig_box("Leg_R_Shoe", (2.0, 0.0, 1.0), (3.98, 4.05, 2.0), shoe_mat, arm, "Leg_R")

    # Torso
    add_rig_box("Torso_Shirt", (0.0, 0.0, 18.0), (8.0, 4.0, 12.0), shirt_mat, arm, "Torso")
    add_rig_box("Torso_Collar", (0.0, 2.02, 23.2), (3.2, 0.12, 1.6), skin_mat, arm, "Torso")
    add_rig_box("Torso_Hem", (0.0, 0.0, 12.6), (8.06, 4.06, 1.2), shirt_dark, arm, "Torso")

    # Arms
    add_rig_box("Arm_L_Sleeve", (-6.0, 0.0, 21.5), (3.95, 4.0, 5.0), shirt_mat, arm, "Arm_L")
    add_rig_box("Arm_L_Forearm", (-6.0, 0.0, 15.5), (3.92, 3.96, 7.0), skin_mat, arm, "Arm_L")
    add_rig_box("Arm_R_Sleeve", (6.0, 0.0, 21.5), (3.95, 4.0, 5.0), shirt_mat, arm, "Arm_R")
    add_rig_box("Arm_R_Forearm", (6.0, 0.0, 15.5), (3.92, 3.96, 7.0), skin_mat, arm, "Arm_R")

    # Head + Steve blue eyes + hair
    add_rig_box("Head_Base", (0.0, 0.0, 28.0), (8.0, 8.0, 8.0), skin_mat, arm, "Head")
    add_rig_box("Hair_Top", (0.0, 0.0, 31.4), (8.25, 8.25, 1.6), hair_mat, arm, "Head")
    add_rig_box("Hair_Back", (0.0, -3.55, 28.6), (8.25, 1.2, 6.2), hair_mat, arm, "Head")
    add_rig_box("Hair_Side_L", (-3.85, -1.0, 29.8), (0.6, 6.2, 2.8), hair_mat, arm, "Head")
    add_rig_box("Hair_Side_R", (3.85, -1.0, 29.8), (0.6, 6.2, 2.8), hair_mat, arm, "Head")
    add_rig_box("Hair_Bang_L", (-3.4, 3.85, 30.3), (1.3, 0.5, 1.1), hair_mat, arm, "Head")
    add_rig_box("Hair_Bang_R", (3.4, 3.85, 30.3), (1.3, 0.5, 1.1), hair_mat, arm, "Head")

    # Normal Steve eyes (white sclera + indigo pupils)
    add_rig_box("Eye_White_L", (-2.5, 4.03, 27.6), (1.0, 0.14, 1.0), eye_white, arm, "Head")
    add_rig_box("Eye_Pupil_L", (-1.5, 4.04, 27.6), (1.0, 0.15, 1.0), eye_pupil, arm, "Head")
    add_rig_box("Eye_Pupil_R", (1.5, 4.04, 27.6), (1.0, 0.15, 1.0), eye_pupil, arm, "Head")
    add_rig_box("Eye_White_R", (2.5, 4.03, 27.6), (1.0, 0.14, 1.0), eye_white, arm, "Head")

    add_rig_box("Face_Nose", (0.0, 4.03, 26.5), (2.0, 0.12, 1.0), skin_dark, arm, "Head")
    add_rig_box("Face_Beard_L", (-1.5, 4.03, 25.0), (1.0, 0.14, 1.9), hair_mat, arm, "Head")
    add_rig_box("Face_Beard_R", (1.5, 4.03, 25.0), (1.0, 0.14, 1.9), hair_mat, arm, "Head")
    add_rig_box("Face_Beard_Chin", (0.0, 4.03, 24.45), (4.0, 0.14, 0.85), hair_mat, arm, "Head")
    add_rig_box("Mouth", (0.0, 4.05, 25.45), (2.0, 0.16, 0.75), mouth_mat, arm, "Mouth")

    STEVE_RIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(STEVE_RIG_OUT))
    print(f"SAVED: {STEVE_RIG_OUT}", flush=True)


def build_misty_village_scene() -> None:
    """Build an atmospheric nighttime Minecraft village with pixel textures, lanterns, and leafless trees."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    env_col = bpy.data.collections.new("MistyVillage_World")
    scene.collection.children.link(env_col)

    grass_mat = make_voxel_textured_mat("MC_NightGrass", (0.09, 0.21, 0.08, 1.0), (0.14, 0.28, 0.11, 1.0), scale=28.0)
    cobble_mat = make_voxel_textured_mat("MC_Cobble", (0.18, 0.19, 0.21, 1.0), (0.30, 0.31, 0.34, 1.0), scale=24.0)
    plank_mat = make_voxel_textured_mat("MC_OakPlanks", (0.34, 0.22, 0.12, 1.0), (0.44, 0.30, 0.16, 1.0), scale=20.0)
    log_mat = make_voxel_textured_mat("MC_OakLog", (0.17, 0.11, 0.06, 1.0), (0.24, 0.16, 0.09, 1.0), scale=18.0)
    roof_mat = make_voxel_textured_mat("MC_DarkOakRoof", (0.14, 0.09, 0.06, 1.0), (0.20, 0.13, 0.08, 1.0), scale=20.0)
    lantern_mat = make_mat("MC_LanternGlow", (1.0, 0.82, 0.45, 1.0), roughness=0.2, emission_rgba=(1.0, 0.72, 0.30, 1.0), emission_strength=14.0)
    window_mat = make_mat("MC_WarmWindow", (1.0, 0.78, 0.40, 1.0), roughness=0.15, emission_rgba=(1.0, 0.68, 0.26, 1.0), emission_strength=6.0)
    redstone_mat = make_mat("MC_RedstoneTorch", (1.0, 0.15, 0.10, 1.0), roughness=0.2, emission_rgba=(1.0, 0.12, 0.08, 1.0), emission_strength=16.0)

    def place_block(name: str, loc: Tuple[float, float, float], scale: Tuple[float, float, float], mat: bpy.types.Material) -> bpy.types.Object:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = scale
        obj.data.materials.append(mat)
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        env_col.objects.link(obj)
        return obj

    # Ground + cobblestone village road along Y axis
    place_block("Ground_Grass", (0.0, 2.0, -0.5), (34.0, 34.0, 1.0), grass_mat)
    place_block("Village_Road", (0.5, 3.0, -0.46), (3.2, 22.0, 1.0), cobble_mat)

    # Village House (left side of road, X = -4.5, Y = 3.5)
    place_block("House_Base", (-4.5, 3.5, 0.5), (4.6, 5.6, 1.0), cobble_mat)
    place_block("House_Walls", (-4.5, 3.5, 2.5), (4.4, 5.4, 3.0), plank_mat)
    for cx, cy in [(-6.6, 0.9), (-2.4, 0.9), (-6.6, 6.1), (-2.4, 6.1)]:
        place_block(f"House_Pillar_{cx}_{cy}", (cx, cy, 2.0), (0.65, 0.65, 4.0), log_mat)
    place_block("House_Roof1", (-4.5, 3.5, 4.4), (5.4, 6.4, 0.8), roof_mat)
    place_block("House_Roof2", (-4.5, 3.5, 5.2), (4.0, 5.8, 0.8), roof_mat)
    place_block("House_Roof3", (-4.5, 3.5, 6.0), (2.4, 5.2, 0.8), roof_mat)
    # Warm glowing cottage window facing the road
    place_block("House_Window", (-2.28, 3.5, 2.4), (0.12, 1.4, 1.2), window_mat)

    # Village Lamp Post near Steve (X = -1.6, Y = 0.8) with warm point light
    place_block("Lamp_Post", (-1.6, 0.8, 1.5), (0.28, 0.28, 3.0), log_mat)
    place_block("Lamp_Arm", (-1.1, 0.8, 2.9), (1.1, 0.24, 0.24), log_mat)
    place_block("Lamp_Lantern", (-0.7, 0.8, 2.55), (0.36, 0.36, 0.45), lantern_mat)

    lamp_light = bpy.data.lights.new("Village_Lantern_Light", type="POINT")
    lamp_light.energy = 110.0
    lamp_light.color = (1.0, 0.72, 0.35)
    lamp_light.shadow_soft_size = 0.25
    lamp_obj = bpy.data.objects.new("Village_Lantern_Light", lamp_light)
    lamp_obj.location = (-0.7, 0.8, 2.25)
    env_col.objects.link(lamp_obj)

    # Second distant eerie Redstone Torch Shrine (classic Herobrine lore!) at (3.6, 5.6)
    place_block("Shrine_Cobble", (3.6, 5.6, 0.45), (1.8, 1.8, 0.9), cobble_mat)
    place_block("Shrine_TorchStick", (3.6, 5.6, 1.2), (0.18, 0.18, 0.65), log_mat)
    place_block("Shrine_RedstoneTip", (3.6, 5.6, 1.6), (0.24, 0.24, 0.24), redstone_mat)
    red_light = bpy.data.lights.new("Shrine_RedLight", type="POINT")
    red_light.energy = 55.0
    red_light.color = (1.0, 0.20, 0.12)
    red_obj = bpy.data.objects.new("Shrine_RedLight", red_light)
    red_obj.location = (3.6, 5.6, 1.9)
    env_col.objects.link(red_obj)

    # Eerie Leafless Oak Trees looming behind Herobrine (iconic Herobrine urban legend)
    for idx, (tx, ty, th) in enumerate([
        (4.2, 2.8, 4.8),
        (1.6, 8.2, 5.5),
        (-2.2, 9.5, 5.0),
        (5.5, 7.6, 4.6),
        (-4.8, 9.0, 4.4),
    ]):
        place_block(f"LeaflessTree_{idx}", (tx, ty, th * 0.5), (0.85, 0.85, th), log_mat)

    # Wooden fence along right side of path
    for fy in (0.0, 1.5, 3.0):
        place_block(f"FencePost_{fy}", (2.6, fy, 0.55), (0.22, 0.22, 1.1), plank_mat)
    place_block("FenceRail", (2.6, 1.5, 0.8), (0.14, 3.2, 0.16), plank_mat)

    # Cold blue moonlight rim light
    moon_data = bpy.data.lights.new("Night_MoonLight", type="SUN")
    moon_data.energy = 0.85
    moon_data.color = (0.45, 0.62, 0.95)
    moon_obj = bpy.data.objects.new("Night_MoonLight", moon_data)
    moon_obj.rotation_euler = (math.radians(52), math.radians(-20), math.radians(145))
    env_col.objects.link(moon_obj)

    # Dark misty night world background
    scene.world = bpy.data.worlds.new("MistyNight_World")
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.015, 0.024, 0.045, 1.0)
        bg.inputs[1].default_value = 0.55

    VILLAGE_SCENE_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(VILLAGE_SCENE_OUT))
    print(f"SAVED: {VILLAGE_SCENE_OUT}", flush=True)


def main() -> int:
    build_steve_rig()
    build_misty_village_scene()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
