"""Generate a production-ready, rigged Minecraft Herobrine (HIM) `.blend` character asset.

Executed inside portable Blender:
    ./runtime/blender/blender.exe --background --python backend/blender_scripts/build_herobrine_rig.py

Outputs:
1. `assets/rigs/herobrine.blend` — Clean, rigged Herobrine character with glowing
   white emissive eyes, layered pixel hair/beard/collar/sleeves/shoes, and an
   Armature (`Herobrine_Rig`) including a `Mouth` bone for MC-AutoStudio lip-sync.
2. `output/previews/herobrine_preview.png` — Dramatic urban-legend preview render.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import bpy  # type: ignore[import-not-found]
from mathutils import Matrix, Vector  # type: ignore[import-not-found]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RIG_OUTPUT = PROJECT_ROOT / "assets" / "rigs" / "herobrine.blend"
PREVIEW_OUTPUT = PROJECT_ROOT / "output" / "previews" / "herobrine_preview.png"

# 1 Minecraft pixel in meters (32 px tall = 1.85m character height)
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


def add_voxel_box(
    name: str,
    center_px: Tuple[float, float, float],
    size_px: Tuple[float, float, float],
    mat: bpy.types.Material,
    armature: bpy.types.Object,
    bone_name: str,
) -> bpy.types.Object:
    """Create a crisp Minecraft box in pixel units and parent it rigidly to an armature bone."""
    loc = (center_px[0] * PX, center_px[1] * PX, center_px[2] * PX)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_px[0] * PX, size_px[1] * PX, size_px[2] * PX)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)

    # Rigid bone parenting (classic Minecraft non-deforming limbs)
    # In Blender, BONE parenting attaches to the bone's tail (local +Y = bone.length).
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    bone = armature.data.bones[bone_name]
    tail_matrix = armature.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    obj.matrix_parent_inverse = tail_matrix.inverted()
    return obj


def build_herobrine_armature() -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("Herobrine_Rig")
    arm_obj = bpy.data.objects.new("Herobrine_Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones

    def add_bone(
        name: str,
        head_px: Tuple[float, float, float],
        tail_px: Tuple[float, float, float],
        parent_name: str | None = None,
    ) -> None:
        b = eb.new(name)
        b.head = (head_px[0] * PX, head_px[1] * PX, head_px[2] * PX)
        b.tail = (tail_px[0] * PX, tail_px[1] * PX, tail_px[2] * PX)
        if parent_name:
            b.parent = eb[parent_name]

    add_bone("Root", (0, 0, 0), (0, 0, 4))
    add_bone("Torso", (0, 0, 12), (0, 0, 24), "Root")
    add_bone("Head", (0, 0, 24), (0, 0, 32), "Torso")
    add_bone("Mouth", (0, 3.8, 25.4), (0, 4.6, 25.4), "Head")
    add_bone("Arm_L", (-6, 0, 23), (-6, 0, 12), "Torso")
    add_bone("Arm_R", (6, 0, 23), (6, 0, 12), "Torso")
    add_bone("Leg_L", (-2, 0, 12), (-2, 0, 0), "Root")
    add_bone("Leg_R", (2, 0, 12), (2, 0, 0), "Root")

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def build_herobrine_meshes(arm: bpy.types.Object) -> None:
    # Classic Steve / Herobrine color palette
    skin_mat = make_mat("HIM_Skin", (0.76, 0.56, 0.43, 1.0), roughness=0.82)
    skin_dark = make_mat("HIM_NoseBeard", (0.58, 0.39, 0.28, 1.0), roughness=0.85)
    hair_mat = make_mat("HIM_Hair", (0.14, 0.08, 0.05, 1.0), roughness=0.9)
    shirt_mat = make_mat("HIM_Shirt", (0.04, 0.56, 0.62, 1.0), roughness=0.8)
    shirt_shadow = make_mat("HIM_ShirtDark", (0.02, 0.42, 0.48, 1.0), roughness=0.85)
    pants_mat = make_mat("HIM_Pants", (0.17, 0.19, 0.48, 1.0), roughness=0.85)
    shoe_mat = make_mat("HIM_Shoes", (0.20, 0.20, 0.22, 1.0), roughness=0.75)
    mouth_mat = make_mat("HIM_Mouth", (0.26, 0.14, 0.10, 1.0), roughness=0.7)
    # Iconic Herobrine glowing pure-white eyes
    eye_glow_mat = make_mat(
        "HIM_GlowingEyes",
        (1.0, 1.0, 1.0, 1.0),
        roughness=0.1,
        emission_rgba=(0.94, 0.98, 1.0, 1.0),
        emission_strength=18.0,
    )

    # --- Legs (facing +Y) ---
    add_voxel_box("Leg_L_Pants", (-2.0, 0.0, 7.0), (3.95, 4.0, 10.0), pants_mat, arm, "Leg_L")
    add_voxel_box("Leg_L_Shoe", (-2.0, 0.0, 1.0), (3.98, 4.05, 2.0), shoe_mat, arm, "Leg_L")
    add_voxel_box("Leg_R_Pants", (2.0, 0.0, 7.0), (3.95, 4.0, 10.0), pants_mat, arm, "Leg_R")
    add_voxel_box("Leg_R_Shoe", (2.0, 0.0, 1.0), (3.98, 4.05, 2.0), shoe_mat, arm, "Leg_R")

    # --- Torso ---
    add_voxel_box("Torso_Shirt", (0.0, 0.0, 18.0), (8.0, 4.0, 12.0), shirt_mat, arm, "Torso")
    # V-neck skin collar + subtle shirt hem shadow
    add_voxel_box("Torso_Collar", (0.0, 2.02, 23.2), (3.2, 0.12, 1.6), skin_mat, arm, "Torso")
    add_voxel_box("Torso_Hem", (0.0, 0.0, 12.6), (8.06, 4.06, 1.2), shirt_shadow, arm, "Torso")

    # --- Arms (4x12x4 px: upper cyan sleeve, lower tan forearm) ---
    add_voxel_box("Arm_L_Sleeve", (-6.0, 0.0, 21.5), (3.95, 4.0, 5.0), shirt_mat, arm, "Arm_L")
    add_voxel_box("Arm_L_Forearm", (-6.0, 0.0, 15.5), (3.92, 3.96, 7.0), skin_mat, arm, "Arm_L")
    add_voxel_box("Arm_R_Sleeve", (6.0, 0.0, 21.5), (3.95, 4.0, 5.0), shirt_mat, arm, "Arm_R")
    add_voxel_box("Arm_R_Forearm", (6.0, 0.0, 15.5), (3.92, 3.96, 7.0), skin_mat, arm, "Arm_R")

    # --- Head (8x8x8 px, Z from 24 to 32) ---
    add_voxel_box("Head_Base", (0.0, 0.0, 28.0), (8.0, 8.0, 8.0), skin_mat, arm, "Head")
    # Hair cap (top, back, sideburns, bangs)
    add_voxel_box("Hair_Top", (0.0, 0.0, 31.4), (8.25, 8.25, 1.6), hair_mat, arm, "Head")
    add_voxel_box("Hair_Back", (0.0, -3.55, 28.6), (8.25, 1.2, 6.2), hair_mat, arm, "Head")
    add_voxel_box("Hair_Side_L", (-3.85, -1.0, 29.8), (0.6, 6.2, 2.8), hair_mat, arm, "Head")
    add_voxel_box("Hair_Side_R", (3.85, -1.0, 29.8), (0.6, 6.2, 2.8), hair_mat, arm, "Head")
    add_voxel_box("Hair_Bang_L", (-3.4, 3.85, 30.3), (1.3, 0.5, 1.1), hair_mat, arm, "Head")
    add_voxel_box("Hair_Bang_R", (3.4, 3.85, 30.3), (1.3, 0.5, 1.1), hair_mat, arm, "Head")

    # Iconic Pure-White Glowing Eyes (2x1 px each, recessed slightly forward on +Y face)
    add_voxel_box("Eye_Glow_L", (-2.0, 4.04, 27.6), (2.05, 0.16, 1.05), eye_glow_mat, arm, "Head")
    add_voxel_box("Eye_Glow_R", (2.0, 4.04, 27.6), (2.05, 0.16, 1.05), eye_glow_mat, arm, "Head")

    # Nose + classic Steve/Herobrine goatee framing the mouth
    add_voxel_box("Face_Nose", (0.0, 4.03, 26.5), (2.0, 0.12, 1.0), skin_dark, arm, "Head")
    add_voxel_box("Face_Beard_L", (-1.5, 4.03, 25.0), (1.0, 0.14, 1.9), hair_mat, arm, "Head")
    add_voxel_box("Face_Beard_R", (1.5, 4.03, 25.0), (1.0, 0.14, 1.9), hair_mat, arm, "Head")
    add_voxel_box("Face_Beard_Chin", (0.0, 4.03, 24.45), (4.0, 0.14, 0.85), hair_mat, arm, "Head")

    # Dedicated Mouth mesh attached to Mouth bone for audio-driven lip-sync
    add_voxel_box("Mouth", (0.0, 4.05, 25.45), (2.0, 0.16, 0.75), mouth_mat, arm, "Mouth")


def render_dramatic_preview(arm: bpy.types.Object) -> None:
    """Render an atmospheric Minecraft urban-legend preview of Herobrine."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32

    scene.render.resolution_x = 960
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    PREVIEW_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(PREVIEW_OUTPUT)

    # Pose Herobrine slightly menacingly for the preview
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    arm.pose.bones["Head"].rotation_mode = "XYZ"
    arm.pose.bones["Head"].rotation_euler = (math.radians(-4), 0, math.radians(-12))
    arm.pose.bones["Arm_L"].rotation_mode = "XYZ"
    arm.pose.bones["Arm_L"].rotation_euler = (math.radians(10), 0, math.radians(-6))
    arm.pose.bones["Arm_R"].rotation_mode = "XYZ"
    arm.pose.bones["Arm_R"].rotation_euler = (math.radians(-14), 0, math.radians(6))
    bpy.ops.object.mode_set(mode="OBJECT")

    # Dark foggy Minecraft forest backdrop
    ground_mat = make_mat("Prev_Grass", (0.08, 0.16, 0.08, 1.0), roughness=0.92)
    bark_mat = make_mat("Prev_Bark", (0.12, 0.08, 0.05, 1.0), roughness=0.95)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.25))
    ground = bpy.context.active_object
    ground.scale = (18.0, 18.0, 0.5)
    ground.data.materials.append(ground_mat)

    # Eerie leafless oak trunks in the fog (classic Herobrine lore!)
    for idx, (tx, ty) in enumerate([(-2.8, -3.2), (2.6, -2.5), (-1.2, -5.0), (3.8, -4.5)]):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(tx, ty, 2.2))
        trunk = bpy.context.active_object
        trunk.name = f"LeaflessTree_{idx}"
        trunk.scale = (0.75, 0.75, 4.4)
        trunk.data.materials.append(bark_mat)

    # World dark misty sky
    scene.world = bpy.data.worlds.new("HIM_PreviewWorld")
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.02, 0.035, 0.055, 1.0)
        bg.inputs[1].default_value = 0.65

    # Cold moonlight rim light + subtle eerie eye glow fill
    rim_data = bpy.data.lights.new("Moon_Rim", type="AREA")
    rim_data.energy = 160.0
    rim_data.color = (0.55, 0.75, 1.0)
    rim_data.size = 2.4
    rim_obj = bpy.data.objects.new("Moon_Rim", rim_data)
    rim_obj.location = (-2.6, -2.2, 3.2)
    rim_obj.rotation_euler = (Vector((0, 0, 1.2)) - rim_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(rim_obj)

    key_data = bpy.data.lights.new("Mist_Key", type="AREA")
    key_data.energy = 45.0
    key_data.color = (0.75, 0.85, 0.95)
    key_data.size = 3.0
    key_obj = bpy.data.objects.new("Mist_Key", key_data)
    key_obj.location = (2.4, 3.0, 2.2)
    key_obj.rotation_euler = (Vector((0, 0, 1.2)) - key_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(key_obj)

    eye_light = bpy.data.lights.new("Eye_Aura", type="POINT")
    eye_light.energy = 6.0
    eye_light.color = (0.85, 0.96, 1.0)
    eye_light.shadow_soft_size = 0.15
    eye_light_obj = bpy.data.objects.new("Eye_Aura", eye_light)
    eye_light_obj.location = (0.0, 0.36, 27.6 * PX)
    scene.collection.objects.link(eye_light_obj)

    # Hero 3/4 low-angle camera
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    cam_obj.location = (0.95, 3.15, 1.18)
    cam_obj.rotation_euler = (Vector((0.0, 0.0, 1.12)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    bpy.ops.render.render(write_still=True)
    print(f"PREVIEW_RENDERED: {PREVIEW_OUTPUT}", flush=True)


def main() -> int:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = build_herobrine_armature()
    build_herobrine_meshes(arm)

    # Save clean, ready-to-append character rig FIRST (no preview lights/ground/pose)
    RIG_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(RIG_OUTPUT))
    print(f"RIG_SAVED: {RIG_OUTPUT}", flush=True)

    # Now build atmospheric preview scene and render PNG
    render_dramatic_preview(arm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
