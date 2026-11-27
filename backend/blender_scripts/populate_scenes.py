"""Build additional atmospheric Minecraft 3D scenes: `sunny_village.blend` and `nether_shrine.blend`."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import bpy  # type: ignore[import-not-found]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCENES_DIR = PROJECT_ROOT / "assets" / "scenes"


def make_mat(
    name: str,
    rgba: Tuple[float, float, float, float],
    roughness: float = 0.85,
    emission_rgba: Tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_rgba is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_rgba
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_pixel_mat(
    name: str,
    col_a: Tuple[float, float, float, float],
    col_b: Tuple[float, float, float, float],
    scale: float = 22.0,
    roughness: float = 0.88,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    tc = nodes.new("ShaderNodeTexCoord")
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = scale
    vor.inputs["Randomness"].default_value = 0.0
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale * 0.6
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = col_a
    mix.inputs["B"].default_value = col_b
    links.new(tc.outputs["Object"], vor.inputs["Vector"])
    links.new(vor.outputs["Position"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _place(col: bpy.types.Collection, name: str, loc: Tuple[float, float, float], scale: Tuple[float, float, float], mat: bpy.types.Material) -> None:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def build_sunny_village() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new("SunnyVillage_World")
    scene.collection.children.link(col)

    grass = make_pixel_mat("Sun_Grass", (0.20, 0.54, 0.14, 1.0), (0.30, 0.64, 0.20, 1.0), 28.0)
    path_mat = make_pixel_mat("Sun_Path", (0.58, 0.48, 0.28, 1.0), (0.68, 0.58, 0.36, 1.0), 24.0)
    cobble = make_pixel_mat("Sun_Cobble", (0.38, 0.40, 0.42, 1.0), (0.52, 0.54, 0.56, 1.0), 24.0)
    plank = make_pixel_mat("Sun_OakPlank", (0.52, 0.36, 0.20, 1.0), (0.64, 0.46, 0.26, 1.0), 20.0)
    log = make_pixel_mat("Sun_OakLog", (0.28, 0.19, 0.10, 1.0), (0.38, 0.26, 0.14, 1.0), 18.0)
    leaves = make_pixel_mat("Sun_Leaves", (0.14, 0.44, 0.12, 1.0), (0.24, 0.58, 0.18, 1.0), 22.0)
    water = make_mat("Sun_Water", (0.12, 0.44, 0.82, 1.0), roughness=0.08)

    _place(col, "Meadow_Ground", (0.0, 2.0, -0.5), (36.0, 36.0, 1.0), grass)
    _place(col, "Village_DirtPath", (0.5, 2.0, -0.46), (3.0, 22.0, 1.0), path_mat)

    # Village Cottage
    _place(col, "Cottage_Base", (-4.8, 3.8, 0.5), (4.6, 5.4, 1.0), cobble)
    _place(col, "Cottage_Walls", (-4.8, 3.8, 2.5), (4.4, 5.2, 3.0), plank)
    _place(col, "Cottage_Roof1", (-4.8, 3.8, 4.4), (5.4, 6.2, 0.8), log)
    _place(col, "Cottage_Roof2", (-4.8, 3.8, 5.2), (3.8, 5.6, 0.8), log)

    # Stone Village Well
    _place(col, "Well_Rim", (4.2, 2.6, 0.45), (2.2, 2.2, 0.9), cobble)
    _place(col, "Well_Water", (4.2, 2.6, 0.65), (1.4, 1.4, 0.6), water)
    _place(col, "Well_Roof", (4.2, 2.6, 2.7), (2.4, 2.4, 0.4), plank)

    # Lush Oak Trees
    for idx, (tx, ty) in enumerate([(4.6, 6.8), (-3.2, 8.8), (1.8, 9.6)]):
        _place(col, f"OakTrunk_{idx}", (tx, ty, 1.8), (0.9, 0.9, 3.6), log)
        _place(col, f"OakCanopy1_{idx}", (tx, ty, 4.0), (3.4, 3.4, 1.4), leaves)
        _place(col, f"OakCanopy2_{idx}", (tx, ty, 5.1), (2.2, 2.2, 1.0), leaves)

    # Warm Sunny Sky & Sunlight
    scene.world = bpy.data.worlds.new("SunnyDay_World")
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.38, 0.68, 0.98, 1.0)
        bg.inputs[1].default_value = 0.95

    sun = bpy.data.lights.new("Day_Sun", type="SUN")
    sun.energy = 3.8
    sun.color = (1.0, 0.96, 0.86)
    sun_obj = bpy.data.objects.new("Day_Sun", sun)
    sun_obj.rotation_euler = (math.radians(42), math.radians(18), math.radians(32))
    col.objects.link(sun_obj)

    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    out = SCENES_DIR / "sunny_village.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(f"SAVED: {out}", flush=True)


def build_nether_shrine() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new("NetherShrine_World")
    scene.collection.children.link(col)

    netherrack = make_pixel_mat("Nether_Rack", (0.24, 0.07, 0.07, 1.0), (0.34, 0.11, 0.10, 1.0), 26.0)
    blackstone = make_pixel_mat("Nether_Blackstone", (0.09, 0.08, 0.11, 1.0), (0.16, 0.15, 0.19, 1.0), 24.0)
    lava = make_mat("Nether_Lava", (1.0, 0.35, 0.04, 1.0), roughness=0.25, emission_rgba=(1.0, 0.30, 0.02, 1.0), emission_strength=14.0)
    soul_fire = make_mat("Nether_SoulLantern", (0.2, 0.95, 1.0, 1.0), roughness=0.15, emission_rgba=(0.15, 0.90, 1.0, 1.0), emission_strength=16.0)

    _place(col, "Nether_Floor", (0.0, 2.0, -0.5), (34.0, 34.0, 1.0), netherrack)
    _place(col, "Blackstone_Bridge", (0.0, 2.5, -0.44), (3.8, 18.0, 1.0), blackstone)
    _place(col, "Lava_Channel_L", (-3.8, 2.5, -0.48), (3.2, 22.0, 0.92), lava)
    _place(col, "Lava_Channel_R", (3.8, 2.5, -0.48), (3.2, 22.0, 0.92), lava)

    # Obsidian / Blackstone Temple Pillars + Soul Lanterns
    for px, py in [(-2.0, 1.5), (2.0, 1.5), (-2.0, 5.5), (2.0, 5.5)]:
        _place(col, f"Pillar_{px}_{py}", (px, py, 2.4), (0.9, 0.9, 4.8), blackstone)
        _place(col, f"SoulLantern_{px}_{py}", (px, py, 5.1), (0.45, 0.45, 0.55), soul_fire)

    _place(col, "Temple_Arch", (0.0, 5.5, 5.2), (5.4, 1.1, 1.0), blackstone)

    # Warm lava underglow + cool soul-fire fill
    lava_light = bpy.data.lights.new("Lava_Glow", type="AREA")
    lava_light.energy = 180.0
    lava_light.color = (1.0, 0.35, 0.08)
    lava_light.size = 6.0
    ll_obj = bpy.data.objects.new("Lava_Glow", lava_light)
    ll_obj.location = (0.0, 2.5, 0.6)
    ll_obj.rotation_euler = (math.radians(180), 0, 0)
    col.objects.link(ll_obj)

    soul_light = bpy.data.lights.new("Soul_Fill", type="POINT")
    soul_light.energy = 120.0
    soul_light.color = (0.25, 0.88, 1.0)
    sl_obj = bpy.data.objects.new("Soul_Fill", soul_light)
    sl_obj.location = (0.0, 3.5, 4.2)
    col.objects.link(sl_obj)

    scene.world = bpy.data.worlds.new("Nether_World")
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.09, 0.02, 0.015, 1.0)
        bg.inputs[1].default_value = 0.7

    out = SCENES_DIR / "nether_shrine.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print(f"SAVED: {out}", flush=True)


def main() -> int:
    build_sunny_village()
    build_nether_shrine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
