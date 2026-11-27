"""Batch & Single-Asset 3D Studio Thumbnail Renderer for Voxel Animation Studio.

Executed inside portable Blender 5.3.0:
    ./runtime/blender/blender.exe --background --factory-startup --python-exit-code 1 \
        --python backend/ber/render_thumbnails.py [-- --asset-id <id> --force]

Renders crisp 384x240 (16:10) `AgX` EEVEE Next PNG thumbnails into `assets/thumbnails/<asset_id>.png`
for all registered characters (3/4 front hero portrait), environments (cinematic establishing view),
and voxel props (3-point lit isometric studio turntable).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import bpy  # type: ignore[import-not-found]
from mathutils import Vector  # type: ignore[import-not-found]

from backend.ber.executor import _load_obj_into_scene


def _configure_render_scene(scene: Any, width: int = 384, height: int = 240, exposure: float = 0.25) -> None:
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except Exception:
        scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        try:
            scene.eevee.taa_render_samples = 16
        except Exception:
            pass
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
        scene.view_settings.exposure = exposure
    except Exception:
        pass
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def _setup_studio_world(scene: Any, bg_rgba: Tuple[float, float, float, float] = (0.032, 0.052, 0.068, 1.0), strength: float = 0.95) -> None:
    world = bpy.data.worlds.new("ThumbStudioWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = bg_rgba
        bg.inputs[1].default_value = strength


def _add_camera_aimed(scene: Any, pos: Vector, target: Vector, lens_mm: float = 45.0) -> Any:
    cam_data = bpy.data.cameras.new("ThumbCam")
    cam_data.lens = lens_mm
    cam_obj = bpy.data.objects.new("ThumbCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = pos
    cam_obj.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj
    return cam_obj


def _add_three_point_lights(scene: Any, center: Vector, radius: float) -> None:
    specs = [
        ("ThumbKey", "AREA", center + Vector((radius * 1.1, -radius * 1.2, radius * 1.35)), 65.0 * (radius ** 1.4), (1.0, 0.94, 0.86)),
        ("ThumbFill", "POINT", center + Vector((-radius * 1.3, -radius * 0.9, radius * 0.7)), 28.0 * (radius ** 1.3), (0.68, 0.84, 1.0)),
        ("ThumbRim", "POINT", center + Vector((-radius * 0.8, radius * 1.3, radius * 1.25)), 45.0 * (radius ** 1.3), (0.78, 0.96, 0.58)),
    ]
    for name, ltype, loc, energy, col in specs:
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = max(8.0, float(energy))
        ld.color = col
        if hasattr(ld, "size"):
            ld.size = max(0.6, radius * 0.9)
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)


def _compute_world_bounds(objs: List[Any]) -> Tuple[Vector, Vector]:
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    found = False
    for obj in objs:
        if obj.type != "MESH" or obj.data is None:
            continue
        if obj.get("semantic_role") in ("atmosphere_volume", "weather_rain"):
            continue
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            mins.x, mins.y, mins.z = min(mins.x, w.x), min(mins.y, w.y), min(mins.z, w.z)
            maxs.x, maxs.y, maxs.z = max(maxs.x, w.x), max(maxs.y, w.y), max(maxs.z, w.z)
            found = True
    if not found:
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.0))
    return mins, maxs


def render_character_thumb(blend_file: Path, out_png: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _configure_render_scene(scene, exposure=0.30)
    _setup_studio_world(scene, (0.026, 0.044, 0.058, 1.0), strength=0.85)

    with bpy.data.libraries.load(str(blend_file), link=False) as (data_from, data_to):
        data_to.objects = list(data_from.objects)

    arm_obj = None
    for obj in data_to.objects:
        if obj is not None:
            scene.collection.objects.link(obj)
            if obj.type == "ARMATURE":
                arm_obj = obj

    # Heroic Squared-Media 3/4 portrait pose (remember character front face is +Y!)
    if arm_obj is not None:
        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "XYZ"
        pose_rot = {
            "torso": (-3.0, -8.0, 0.0),
            "head": (-2.0, 10.0, 2.0),
            "arm_r": (28.0, 0.0, -6.0),
            "forearm_r": (34.0, 0.0, 0.0),
            "arm_l": (-10.0, 0.0, 7.0),
            "forearm_l": (18.0, 0.0, 0.0),
            "leg_l": (10.0, 0.0, 0.0),
            "leg_r": (-8.0, 0.0, 0.0),
            "brow_l": (0.0, -4.0, 0.0),
            "brow_r": (0.0, 4.0, 0.0),
        }
        for bname, degs in pose_rot.items():
            if bname in arm_obj.pose.bones:
                arm_obj.pose.bones[bname].rotation_euler = tuple(math.radians(d) for d in degs)

    # Studio lights placed on +Y (front of character face!)
    for lname, loc, energy, col in [
        ("CharKey", (1.25, 2.10, 2.15), 55.0, (1.0, 0.92, 0.82)),
        ("CharFill", (-1.45, 1.75, 1.45), 26.0, (0.62, 0.82, 1.0)),
        ("CharRim", (-1.10, -1.55, 2.25), 52.0, (0.72, 0.95, 0.55)),
    ]:
        ld = bpy.data.lights.new(lname, type="POINT")
        ld.energy = energy
        ld.color = col
        ld.shadow_soft_size = 0.35
        lo = bpy.data.objects.new(lname, ld)
        lo.location = loc
        scene.collection.objects.link(lo)

    # Subtle dark pedestal disc
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1.1, depth=0.08, location=(0.0, 0.0, -0.04))
    ped = bpy.context.active_object
    pmat = bpy.data.materials.new("PedestalMat")
    pbsdf = pmat.node_tree.nodes.get("Principled BSDF")
    pbsdf.inputs["Base Color"].default_value = (0.05, 0.08, 0.10, 1.0)
    pbsdf.inputs["Roughness"].default_value = 0.35
    ped.data.materials.append(pmat)

    # Camera at +Y looking -Y at upper/3-4 body & full hair crown with generous headroom!
    _add_camera_aimed(scene, Vector((-0.96, 2.28, 1.44)), Vector((0.02, 0.0, 1.24)), lens_mm=42.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_png.resolve())
    bpy.ops.render.render(write_still=True)


def render_environment_thumb(asset_path: Path, asset_id: str, out_png: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _configure_render_scene(scene, exposure=0.55)

    if asset_path.suffix.lower() == ".obj":
        obj = _load_obj_into_scene(bpy, scene, asset_path, f"Env_{asset_id}", asset_id, "environment")
        _setup_studio_world(scene, (0.05, 0.09, 0.14, 1.0), strength=1.1)
        bpy.context.view_layer.update()
        mn, mx = _compute_world_bounds([obj])
        center = (mn + mx) * 0.5
        span = max(3.0, (mx - mn).length * 0.65)
        _add_three_point_lights(scene, center, span * 0.5)
        _add_camera_aimed(scene, center + Vector((span * 0.85, -span * 1.05, span * 0.62)), center, lens_mm=30.0)
    else:
        with bpy.data.libraries.load(str(asset_path), link=False) as (data_from, data_to):
            data_to.collections = list(data_from.collections)
            data_to.worlds = list(data_from.worlds)
        for col in data_to.collections:
            if col is not None:
                scene.collection.children.link(col)
        for w in data_to.worlds:
            if w is not None:
                scene.world = w
                break

        # Add gentle thumbnail fill sun so dark night sets show clear architectural silhouette in small cards
        fill_sun = bpy.data.lights.new("ThumbEnvFill", type="SUN")
        fill_sun.energy = 1.35
        fill_sun.color = (0.72, 0.84, 1.0)
        fill_obj = bpy.data.objects.new("ThumbEnvFill", fill_sun)
        fill_obj.rotation_euler = (math.radians(48), math.radians(-28), math.radians(35))
        scene.collection.objects.link(fill_obj)

        bpy.context.view_layer.update()
        # Built-in environments center their hero facade around (0, 0..2, 1.6); custom imported MC maps may differ
        if asset_id.startswith("mc_") or "import" in asset_id:
            mn, mx = _compute_world_bounds(list(scene.objects))
            center = (mn + mx) * 0.5
            span = max(4.0, (mx - mn).length * 0.58)
            _add_camera_aimed(scene, center + Vector((span * 0.8, -span * 1.0, span * 0.58)), center, lens_mm=28.0)
        else:
            # Clear central walkway position (avoids flanking pine trees at X = +-4.5!)
            _add_camera_aimed(scene, Vector((1.75, -8.6, 2.35)), Vector((0.0, 0.2, 1.65)), lens_mm=24.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_png.resolve())
    bpy.ops.render.render(write_still=True)


def render_prop_thumb(obj_path: Path, asset_id: str, out_png: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _configure_render_scene(scene, exposure=0.35)
    _setup_studio_world(scene, (0.030, 0.048, 0.062, 1.0), strength=0.95)

    p_objs: List[Any] = []
    if obj_path.suffix.lower() == ".blend":
        with bpy.data.libraries.load(str(obj_path), link=False) as (d_f, d_t):
            d_t.objects = list(d_f.objects)
        for o in d_t.objects:
            if o is not None:
                scene.collection.objects.link(o)
                p_objs.append(o)
    else:
        p_obj = _load_obj_into_scene(bpy, scene, obj_path, f"Prop_{asset_id}", asset_id, "prop")
        bev = p_obj.modifiers.new("ThumbBevel", "BEVEL")
        bev.width = 0.005
        bev.segments = 1
        bev.limit_method = "ANGLE"
        p_objs.append(p_obj)

    bpy.context.view_layer.update()
    mn, mx = _compute_world_bounds(p_objs)
    center = (mn + mx) * 0.5
    dims = mx - mn
    max_dim = max(0.35, float(max(dims.x, dims.y, dims.z)))

    # Subtle studio floor beneath prop minimum Z
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32,
        radius=max_dim * 1.6,
        depth=max_dim * 0.08,
        location=(center.x, center.y, mn.z - max_dim * 0.04),
    )
    ped = bpy.context.active_object
    pmat = bpy.data.materials.new("PropFloorMat")
    pbsdf = pmat.node_tree.nodes.get("Principled BSDF")
    pbsdf.inputs["Base Color"].default_value = (0.055, 0.085, 0.105, 1.0)
    pbsdf.inputs["Roughness"].default_value = 0.38
    ped.data.materials.append(pmat)

    _add_three_point_lights(scene, center, max_dim * 1.45)
    cam_dir = Vector((1.28, -1.62, 0.98)).normalized()
    _add_camera_aimed(scene, center + cam_dir * (max_dim * 2.15), center, lens_mm=46.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_png.resolve())
    bpy.ops.render.render(write_still=True)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-id", default=None)
    parser.add_argument("--types", default=None, help="Comma-separated types e.g. character,environment")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    allowed_types = set(args.types.split(",")) if args.types else None

    reg_path = PROJECT_ROOT / "assets" / "registry" / "index.json"
    assets: List[Dict[str, Any]] = json.loads(reg_path.read_text(encoding="utf-8")).get("assets", [])
    thumbs_dir = PROJECT_ROOT / "assets" / "thumbnails"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    for item in assets:
        aid = str(item["asset_id"])
        if args.asset_id and aid != args.asset_id:
            continue
        if allowed_types and item.get("type") not in allowed_types:
            continue
        out_png = thumbs_dir / f"{aid}.png"
        if out_png.is_file() and out_png.stat().st_size > 256 and not args.force:
            continue
        fpath = (PROJECT_ROOT / str(item["file_path"])).resolve()
        if not fpath.is_file():
            continue
        atype = item.get("type")
        if atype == "character":
            render_character_thumb(fpath, out_png)
        elif atype == "environment":
            render_environment_thumb(fpath, aid, out_png)
        else:
            render_prop_thumb(fpath, aid, out_png)
        rendered += 1
        print(f"THUMB_OK: {aid}", flush=True)

    print(f"THUMBNAILS_COMPLETE: rendered={rendered}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
