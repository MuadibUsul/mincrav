"""Headless Blender 4.2+ LTS scene builder and renderer for MC-AutoStudio.

Executed INSIDE Blender's embedded Python:
    ./runtime/blender/blender.exe --background --python backend/blender_scripts/render_scene.py -- \
        --script <path/to/script.json> \
        --output <path/to/output_dir> \
        --assets <path/to/assets_dir>

Design guarantees:
1. No AI-generated raw keyframes: loads/appends collections & pre-made NLA Actions
   with `blend_in = 5` frames, places characters on integer voxel `grid_pos`, and
   rotates by cardinal `facing`.
2. Audio-driven lip-sync: reads `lip_sync_frames` (0.0-1.0 per frame) and keyframes
   the character's mouth bone / shape key / proxy mouth controller.
3. Deterministic cameras: 5 mathematical presets relative to `target_char` bounding
   box and facing vector.
4. NVIDIA GPU rendering: `fast` -> EEVEE Next; `cinematic` -> Cycles OPTIX +
   OptiX Denoiser with automatic CUDA fallback.
5. Procedural proxy fallback: if `assets/scenes/` or `assets/rigs/` are empty or
   missing a requested `.blend`, builds colored Minecraft-style voxel cube proxies
   so the full pipeline runs end-to-end without external `.blend` files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Pure-Python deterministic math helpers (importable & testable outside bpy)
# ---------------------------------------------------------------------------

FACING_YAW_RAD: Dict[str, float] = {
    "N": 0.0,                 # Facing +Y
    "E": -math.pi / 2.0,      # Facing +X
    "S": math.pi,             # Facing -Y
    "W": math.pi / 2.0,       # Facing -X
}

FACING_FORWARD_VEC: Dict[str, Tuple[float, float, float]] = {
    "N": (0.0, 1.0, 0.0),
    "E": (1.0, 0.0, 0.0),
    "S": (0.0, -1.0, 0.0),
    "W": (-1.0, 0.0, 0.0),
}

FACING_RIGHT_VEC: Dict[str, Tuple[float, float, float]] = {
    "N": (1.0, 0.0, 0.0),
    "E": (0.0, -1.0, 0.0),
    "S": (-1.0, 0.0, 0.0),
    "W": (0.0, 1.0, 0.0),
}


def voxel_to_blender_location(grid_pos: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """Convert Minecraft voxel coordinates (x, y_up, z) to Blender (X, Y, Z_up)."""
    vx, vy, vz = grid_pos
    return (float(vx), float(vz), float(vy))


def actor_pos_to_blender_location(actor_cfg: Dict[str, Any]) -> Tuple[float, float, float]:
    """Resolve either `world_pos` (float) or `grid_pos` (int) to Blender (X, Y, Z_up)."""
    pos = actor_cfg.get("world_pos")
    if pos is None:
        pos = actor_cfg["grid_pos"]
    return (float(pos[0]), float(pos[2]), float(pos[1]))


def load_pack_manifest_dict(assets_dir: Path, pack_id: str) -> Dict[str, Any]:
    """Load `assets/packs/<pack_id>/pack.json` if present, else return voxel defaults."""
    manifest_path = assets_dir / "packs" / pack_id / "pack.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "pack_id": pack_id,
        "lighting_mood": "daylight",
        "proxy_style": "minecraft_blocky",
    }


def resolve_pack_asset(assets_dir: Path, pack_id: str, subdir: str, filename: str) -> Optional[Path]:
    """Look up an asset inside `assets/packs/<pack_id>/<subdir>/` first, then `assets/<subdir>/`."""
    if not filename:
        return None
    for base in (assets_dir / "packs" / pack_id / subdir, assets_dir / subdir):
        candidate = base / filename
        if candidate.is_file():
            return candidate
    return None


def facing_to_yaw(facing: str) -> float:
    """Return Blender Z-axis rotation in radians for a cardinal facing direction."""
    if facing not in FACING_YAW_RAD:
        raise ValueError(f"Unsupported facing direction: {facing!r}")
    return FACING_YAW_RAD[facing]


def compute_camera_pose(
    preset: str,
    target_origin: Tuple[float, float, float],
    target_height: float,
    facing: str,
    progress: float = 0.0,
    frame_index: int = 0,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float]:
    """Compute deterministic camera (location, look_at, focal_length_mm) for a preset.

    `target_origin` is the actor's base world position `(x, y, z)`.
    `target_height` is the actor's bounding box height (approx 1.85 for MC characters).
    `progress` is normalized `[0.0, 1.0]` within the shot (used by `slow_push_in`).
    `frame_index` is the frame offset within the shot (used by `shake`).
    """
    tx, ty, tz = target_origin
    fx, fy, _ = FACING_FORWARD_VEC[facing]
    rx, ry, _ = FACING_RIGHT_VEC[facing]

    head_z = tz + target_height * 0.82
    chest_z = tz + target_height * 0.62

    if preset == "wide":
        loc = (
            tx + fx * 5.8 + rx * 2.6,
            ty + fy * 5.8 + ry * 2.6,
            tz + target_height * 1.65,
        )
        look_at = (tx, ty, chest_z)
        lens = 32.0
    elif preset == "close_up":
        loc = (
            tx + fx * 2.0 + rx * 0.45,
            ty + fy * 2.0 + ry * 0.45,
            head_z + 0.05,
        )
        look_at = (tx, ty, head_z)
        lens = 52.0
    elif preset == "over_shoulder":
        loc = (
            tx - fx * 1.9 + rx * 0.72,
            ty - fy * 1.9 + ry * 0.72,
            head_z + 0.18,
        )
        look_at = (
            tx + fx * 3.0,
            ty + fy * 3.0,
            chest_z,
        )
        lens = 40.0
    elif preset == "slow_push_in":
        dist = 4.6 - 2.1 * max(0.0, min(1.0, progress))
        side = 0.9 - 0.45 * max(0.0, min(1.0, progress))
        loc = (
            tx + fx * dist + rx * side,
            ty + fy * dist + ry * side,
            chest_z + 0.35,
        )
        look_at = (tx, ty, head_z - 0.05)
        lens = 42.0
    elif preset == "shake":
        amp = 0.14
        sx = math.sin(frame_index * 1.9) * amp
        sy = math.cos(frame_index * 2.7) * amp
        sz = math.sin(frame_index * 3.3 + 0.7) * (amp * 0.7)
        loc = (
            tx + fx * 3.0 + rx * 0.5 + sx,
            ty + fy * 3.0 + ry * 0.5 + sy,
            chest_z + 0.25 + sz,
        )
        look_at = (tx + sx * 0.25, ty + sy * 0.25, head_z + sz * 0.25)
        lens = 38.0
    else:
        raise ValueError(f"Unsupported camera preset: {preset!r}")

    return loc, look_at, lens


def actor_palette(actor_name: str) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float], Tuple[float, float, float, float]]:
    """Return deterministic (head_rgba, torso_rgba, legs_rgba) colors for procedural MC proxies."""
    lower = actor_name.lower()
    if "steve" in lower:
        return ((0.84, 0.65, 0.50, 1.0), (0.05, 0.62, 0.70, 1.0), (0.18, 0.22, 0.55, 1.0))
    if "alex" in lower:
        return ((0.88, 0.70, 0.55, 1.0), (0.28, 0.58, 0.22, 1.0), (0.35, 0.25, 0.18, 1.0))
    if "villager" in lower:
        return ((0.76, 0.55, 0.42, 1.0), (0.42, 0.26, 0.15, 1.0), (0.30, 0.20, 0.12, 1.0))
    if "creeper" in lower:
        return ((0.18, 0.72, 0.20, 1.0), (0.14, 0.62, 0.16, 1.0), (0.10, 0.50, 0.12, 1.0))
    if "zombie" in lower:
        return ((0.30, 0.55, 0.28, 1.0), (0.12, 0.52, 0.56, 1.0), (0.20, 0.22, 0.48, 1.0))

    digest = hashlib.sha256(actor_name.encode("utf-8")).digest()
    r1, g1, b1 = 0.25 + (digest[0] / 255.0) * 0.6, 0.25 + (digest[1] / 255.0) * 0.6, 0.25 + (digest[2] / 255.0) * 0.6
    return ((0.82, 0.64, 0.50, 1.0), (r1, g1, b1, 1.0), (r1 * 0.5, g1 * 0.5, b1 * 0.6, 1.0))


def parse_cli_args(argv: List[str]) -> argparse.Namespace:
    """Parse arguments passed after Blender's `--` separator."""
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="MC-AutoStudio headless Blender renderer")
    parser.add_argument("--script", required=True, help="Path to validated ProjectScript JSON")
    parser.add_argument("--output", required=True, help="Output directory for rendered video")
    parser.add_argument("--assets", required=True, help="Path to MC-AutoStudio assets directory")
    parser.add_argument(
        "--output-filename",
        default="raw_video.mp4",
        help="Output video filename inside --output directory",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Blender (bpy) execution engine
# ---------------------------------------------------------------------------


def _run_blender_pipeline(args: argparse.Namespace) -> None:
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    script_path = Path(args.script).resolve()
    output_dir = Path(args.output).resolve()
    assets_dir = Path(args.assets).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    script_data: Dict[str, Any] = json.loads(script_path.read_text(encoding="utf-8"))
    fps = int(script_data.get("fps", 30))
    width, height = int(script_data["resolution"][0]), int(script_data["resolution"][1])
    render_preset = str(script_data.get("render_preset", "fast"))
    asset_pack = str(script_data.get("asset_pack", "minecraft_voxel"))
    scene_asset = str(script_data.get("scene_asset", ""))
    shots: List[Dict[str, Any]] = list(script_data["shots"])

    pack_manifest = load_pack_manifest_dict(assets_dir, asset_pack)
    lighting_mood = str(pack_manifest.get("lighting_mood", "daylight"))
    proxy_style = str(pack_manifest.get("proxy_style", "minecraft_blocky"))

    # 1. Reset to clean empty scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100

    # 2. Configure Render Engine (EEVEE Next vs Cycles OPTIX/CUDA)
    _configure_render_engine(bpy, scene, render_preset)

    # 3. Configure Video Output (H.264 MP4) — compatible with both Blender 4.2+ and 5.0+
    output_video_path = output_dir / args.output_filename
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "VIDEO"
    else:
        scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.ffmpeg.audio_codec = "NONE"
    scene.render.filepath = str(output_video_path)

    # 4. Load World Scene (pack-first, then global) or Build Genre-Appropriate Procedural Proxy
    scene_blend = resolve_pack_asset(assets_dir, asset_pack, "scenes", scene_asset)
    if scene_blend is not None:
        _append_scene_blend(bpy, scene, scene_blend)
    else:
        _build_procedural_world(bpy, scene, proxy_style)

    # Ensure genre-appropriate lighting exists
    _ensure_world_lighting(bpy, scene, lighting_mood)

    # 5. Create Master Camera
    cam_data = bpy.data.cameras.new(name="MC_MasterCam")
    cam_obj = bpy.data.objects.new(name="MC_MasterCam", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # 6. Pre-load / Cache Reusable Actions from pack + shared assets/actions/
    loaded_actions: Dict[str, Any] = _preload_action_library(bpy, assets_dir / "actions")
    loaded_actions.update(_preload_action_library(bpy, assets_dir / "packs" / asset_pack / "actions"))

    # 7. Assemble Multi-Shot Timeline
    actor_registry: Dict[str, Dict[str, Any]] = {}
    current_frame = 1
    shot_ranges: List[Tuple[int, int, Dict[str, Any]]] = []

    for shot in shots:
        duration_sec = float(shot["duration_sec"])
        num_frames = max(1, round(duration_sec * fps))
        start_f = current_frame
        end_f = current_frame + num_frames - 1
        shot_ranges.append((start_f, end_f, shot))
        current_frame = end_f + 1

    total_frames = max(1, current_frame - 1)
    scene.frame_start = 1
    scene.frame_end = total_frames

    # Instantiate all unique actors across all shots
    for _, _, shot in shot_ranges:
        for actor_cfg in shot["actors"]:
            name = actor_cfg["name"]
            if name not in actor_registry:
                rig_blend = resolve_pack_asset(assets_dir, asset_pack, "rigs", actor_cfg["rig_asset"])
                if rig_blend is not None:
                    actor_info = _append_rig_blend(bpy, scene, name, rig_blend)
                else:
                    actor_info = _build_procedural_actor(bpy, scene, name, proxy_style)
                actor_registry[name] = actor_info

    # Keyframe per-shot visibility, placement/movement, facing, NLA actions, lip-sync, and camera
    for start_f, end_f, shot in shot_ranges:
        present_names = {a["name"] for a in shot["actors"]}

        # Toggle visibility for all actors at shot start
        for actor_name, info in actor_registry.items():
            is_visible = actor_name in present_names
            for obj in info["objects"]:
                obj.hide_render = not is_visible
                obj.hide_viewport = not is_visible
                obj.keyframe_insert(data_path="hide_render", frame=start_f)
                obj.keyframe_insert(data_path="hide_viewport", frame=start_f)

        # Place actors, push NLA actions, and apply optional smooth move_to
        actor_lookup: Dict[str, Dict[str, Any]] = {}
        for actor_cfg in shot["actors"]:
            name = actor_cfg["name"]
            actor_lookup[name] = actor_cfg
            info = actor_registry[name]
            root = info["root"]

            loc = actor_pos_to_blender_location(actor_cfg)
            yaw = facing_to_yaw(actor_cfg["facing"])
            root.location = loc
            root.rotation_euler = (0.0, 0.0, yaw)
            root.keyframe_insert(data_path="location", frame=start_f)
            root.keyframe_insert(data_path="rotation_euler", frame=start_f)

            move_to = actor_cfg.get("move_to")
            if move_to is not None and end_f > start_f:
                end_loc = (float(move_to[0]), float(move_to[2]), float(move_to[1]))
                root.location = end_loc
                root.keyframe_insert(data_path="location", frame=end_f)
            else:
                _set_constant_interpolation(root, start_f)

            # Push NLA Action onto actor's armature/body with blend_in = 5 frames
            action_name = actor_cfg["action"]
            target_anim_obj = info["anim_target"]
            action = _get_or_create_action(bpy, loaded_actions, action_name, target_anim_obj)
            if action is not None:
                _push_nla_action(target_anim_obj, action, start_f, end_f, blend_in=5)

        # Audio-driven lip-sync for speaking character
        dialogue = shot.get("dialogue")
        if dialogue and dialogue.get("lip_sync_frames"):
            speaker_name = dialogue["character"]
            if speaker_name in actor_registry:
                _apply_lip_sync(
                    actor_registry[speaker_name],
                    dialogue["lip_sync_frames"],
                    start_f,
                    end_f,
                )

        # Deterministic camera animation for this shot
        cam_cfg = shot["camera"]
        target_name = cam_cfg["target_char"]
        target_cfg = actor_lookup[target_name]
        target_info = actor_registry[target_name]
        target_origin = actor_pos_to_blender_location(target_cfg)
        target_height = float(target_info.get("height", 1.85))
        preset = cam_cfg["preset"]
        facing = target_cfg["facing"]

        _animate_camera_for_shot(
            cam_obj,
            cam_data,
            Vector,
            preset,
            target_origin,
            target_height,
            facing,
            start_f,
            end_f,
        )

    # 8. Register real-time PROGRESS handler for blender_runner.py
    def _on_frame_rendered(scn: Any, depsgraph: Any = None) -> None:
        frame_done = scn.frame_current - scn.frame_start + 1
        print(f"PROGRESS: {frame_done}/{total_frames}", flush=True)

    bpy.app.handlers.render_post.clear()
    bpy.app.handlers.render_post.append(_on_frame_rendered)

    print(f"PROGRESS: 0/{total_frames}", flush=True)
    bpy.ops.render.render(animation=True)
    print(f"RENDER_COMPLETE: {output_video_path}", flush=True)


def _configure_render_engine(bpy: Any, scene: Any, render_preset: str) -> None:
    if render_preset == "cinematic":
        scene.render.engine = "CYCLES"
        # RTX 2060S 8GB VRAM Guardrail: cap Cycles samples to 48 (32-64 range) + auto-tiling
        scene.cycles.samples = 48
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.use_denoising = True
        if hasattr(scene.cycles, "use_auto_tile"):
            scene.cycles.use_auto_tile = True
        if hasattr(scene.cycles, "tile_size"):
            scene.cycles.tile_size = 512

        prefs = bpy.context.preferences.addons.get("cycles")
        gpu_configured = False
        if prefs is not None:
            cprefs = prefs.preferences
            for backend in ("OPTIX", "CUDA"):
                try:
                    cprefs.compute_device_type = backend
                    cprefs.get_devices()
                    gpu_found = False
                    for dev in cprefs.devices:
                        if dev.type == backend:
                            dev.use = True
                            gpu_found = True
                        else:
                            dev.use = False
                    if gpu_found:
                        scene.cycles.device = "GPU"
                        if backend == "OPTIX":
                            try:
                                scene.cycles.denoiser = "OPTIX"
                            except Exception:
                                scene.cycles.denoiser = "OPENIMAGEDENOISE"
                        else:
                            scene.cycles.denoiser = "OPENIMAGEDENOISE"
                        print(f"GPU_BACKEND: {backend}", flush=True)
                        gpu_configured = True
                        break
                except Exception:
                    continue

        if not gpu_configured:
            scene.cycles.device = "CPU"
            try:
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
            except Exception:
                pass
            print("GPU_BACKEND: CPU_FALLBACK", flush=True)
    else:
        # Fast preset: EEVEE Next (Blender 4.2+) with fallback to BLENDER_EEVEE
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except Exception:
            scene.render.engine = "BLENDER_EEVEE"
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 24
        print(f"RENDER_ENGINE: {scene.render.engine}", flush=True)

    # Squared-Media Style Color Management: AgX High Contrast
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass

    # Subtle Compositor Glare (Bloom) so glowing eyes & torches radiate cinematic light
    try:
        scene.use_nodes = True
        nt = scene.node_tree
        if nt is not None:
            rl = next((n for n in nt.nodes if n.type == "R_LAYERS"), None)
            comp = next((n for n in nt.nodes if n.type == "COMPOSITE"), None)
            if rl is not None and comp is not None:
                glare = nt.nodes.new("CompositorNodeGlare")
                glare.glare_type = "FOG_GLOW"
                glare.quality = "MEDIUM"
                glare.threshold = 1.4
                glare.size = 7
                nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
                nt.links.new(glare.outputs["Image"], comp.inputs["Image"])
    except Exception:
        pass


def _make_material(bpy: Any, name: str, rgba: Tuple[float, float, float, float], roughness: float = 0.85) -> Any:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _append_scene_blend(bpy: Any, scene: Any, blend_path: Path) -> None:
    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        data_to.collections = list(data_from.collections)
        data_to.worlds = list(data_from.worlds)
    for col in data_to.collections:
        if col is not None:
            scene.collection.children.link(col)
    if data_to.worlds:
        for w in data_to.worlds:
            if w is not None:
                scene.world = w
                break
    print(f"SCENE_LOADED: {blend_path.name}", flush=True)


def _build_procedural_mc_world(bpy: Any, scene: Any) -> None:
    """Create a crisp Minecraft-style voxel ground platform and decorative blocks."""
    grass_mat = _make_material(bpy, "MC_Grass", (0.28, 0.58, 0.20, 1.0))
    dirt_mat = _make_material(bpy, "MC_Dirt", (0.36, 0.24, 0.14, 1.0))
    stone_mat = _make_material(bpy, "MC_Stone", (0.45, 0.46, 0.48, 1.0))
    wood_mat = _make_material(bpy, "MC_OakWood", (0.42, 0.30, 0.17, 1.0))
    leaves_mat = _make_material(bpy, "MC_Leaves", (0.16, 0.44, 0.14, 1.0))

    # Grass ground slab (Z top surface at 0.0)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.25))
    ground = bpy.context.active_object
    ground.name = "MC_Proxy_GrassGround"
    ground.scale = (24.0, 24.0, 0.5)
    ground.data.materials.append(grass_mat)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -1.0))
    subsoil = bpy.context.active_object
    subsoil.name = "MC_Proxy_DirtBase"
    subsoil.scale = (24.0, 24.0, 1.0)
    subsoil.data.materials.append(dirt_mat)

    # Background Minecraft voxel props (stone pillars + voxel tree)
    prop_blocks = [
        ("MC_Stone_1", (-4.0, 5.0, 0.5), (1.0, 1.0, 1.0), stone_mat),
        ("MC_Stone_2", (-3.0, 5.0, 0.5), (1.0, 1.0, 1.0), stone_mat),
        ("MC_Stone_3", (-4.0, 5.0, 1.5), (1.0, 1.0, 1.0), stone_mat),
        ("MC_TreeTrunk", (5.0, 5.0, 1.5), (1.0, 1.0, 3.0), wood_mat),
        ("MC_TreeCanopy1", (5.0, 5.0, 3.5), (3.0, 3.0, 1.0), leaves_mat),
        ("MC_TreeCanopy2", (5.0, 5.0, 4.5), (2.0, 2.0, 1.0), leaves_mat),
    ]
    for name, loc, scale, mat in prop_blocks:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = scale
        obj.data.materials.append(mat)

    print("SCENE_PROXY_GENERATED: procedural_mc_world", flush=True)


def _build_procedural_world(bpy: Any, scene: Any, proxy_style: str) -> None:
    if proxy_style == "stylized_humanoid":
        floor_mat = _make_material(bpy, "Cyber_Floor", (0.05, 0.06, 0.09, 1.0), roughness=0.25)
        neon_cyan = _make_material(bpy, "Cyber_NeonCyan", (0.0, 0.9, 1.0, 1.0), roughness=0.2)
        neon_pink = _make_material(bpy, "Cyber_NeonPink", (1.0, 0.1, 0.65, 1.0), roughness=0.2)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.25))
        g = bpy.context.active_object
        g.name = "Cyber_Floor"
        g.scale = (26.0, 26.0, 0.5)
        g.data.materials.append(floor_mat)
        for name, loc, scale, mat in [
            ("Neon_Pillar_L", (-4.5, 5.0, 2.5), (0.6, 0.6, 5.0), neon_cyan),
            ("Neon_Pillar_R", (4.5, 5.0, 2.5), (0.6, 0.6, 5.0), neon_pink),
        ]:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
            obj = bpy.context.active_object
            obj.name = name
            obj.scale = scale
            obj.data.materials.append(mat)
        print("SCENE_PROXY_GENERATED: cyberpunk_scifi", flush=True)
        return

    if proxy_style == "podcast_host":
        floor_mat = _make_material(bpy, "Studio_Floor", (0.14, 0.15, 0.18, 1.0), roughness=0.6)
        wall_mat = _make_material(bpy, "Studio_Backdrop", (0.09, 0.12, 0.22, 1.0), roughness=0.7)
        desk_mat = _make_material(bpy, "Studio_Desk", (0.32, 0.22, 0.14, 1.0), roughness=0.4)
        for name, loc, scale, mat in [
            ("Studio_Floor", (0.0, 0.0, -0.25), (18.0, 18.0, 0.5), floor_mat),
            ("Studio_Backdrop", (0.0, 4.5, 2.5), (12.0, 0.3, 5.0), wall_mat),
            ("Studio_Desk", (0.0, 1.0, 0.45), (3.8, 1.0, 0.9), desk_mat),
        ]:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
            obj = bpy.context.active_object
            obj.name = name
            obj.scale = scale
            obj.data.materials.append(mat)
        print("SCENE_PROXY_GENERATED: studio_podcast", flush=True)
        return

    if proxy_style == "anime_smooth":
        roof_mat = _make_material(bpy, "Anime_Concrete", (0.62, 0.60, 0.58, 1.0), roughness=0.8)
        rail_mat = _make_material(bpy, "Anime_Fence", (0.28, 0.32, 0.38, 1.0), roughness=0.5)
        for name, loc, scale, mat in [
            ("Anime_Rooftop", (0.0, 0.0, -0.25), (20.0, 20.0, 0.5), roof_mat),
            ("Anime_Railing", (0.0, 5.5, 0.6), (12.0, 0.15, 1.2), rail_mat),
        ]:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
            obj = bpy.context.active_object
            obj.name = name
            obj.scale = scale
            obj.data.materials.append(mat)
        print("SCENE_PROXY_GENERATED: anime_cel", flush=True)
        return

    _build_procedural_mc_world(bpy, scene)


def _ensure_world_lighting(bpy: Any, scene: Any, lighting_mood: str = "daylight") -> None:
    if scene.world is None:
        scene.world = bpy.data.worlds.new("MC_World")
        scene.world.use_nodes = True
        bg = scene.world.node_tree.nodes.get("Background")

        mood_sky = {
            "daylight": ((0.45, 0.72, 0.96, 1.0), 0.85, 3.2),
            "neon_night": ((0.03, 0.04, 0.10, 1.0), 0.35, 1.2),
            "golden_hour": ((0.95, 0.55, 0.28, 1.0), 0.9, 3.8),
            "studio_soft": ((0.18, 0.20, 0.25, 1.0), 0.7, 2.6),
            "horror_fog": ((0.04, 0.06, 0.06, 1.0), 0.25, 0.9),
        }
        sky_rgba, sky_strength, _ = mood_sky.get(lighting_mood, mood_sky["daylight"])
        if bg is not None:
            bg.inputs[0].default_value = sky_rgba
            bg.inputs[1].default_value = sky_strength

    has_light = any(obj.type == "LIGHT" for obj in scene.objects)
    if not has_light:
        sun_data = bpy.data.lights.new(name="Studio_KeyLight", type="SUN")
        sun_data.energy = 3.2
        sun_obj = bpy.data.objects.new(name="Studio_KeyLight", object_data=sun_data)
        sun_obj.location = (6.0, -6.0, 12.0)
        sun_obj.rotation_euler = (math.radians(48.0), math.radians(15.0), math.radians(35.0))
        scene.collection.objects.link(sun_obj)


def _build_procedural_actor(bpy: Any, scene: Any, actor_name: str, proxy_style: str) -> Dict[str, Any]:
    """Dispatch procedural actor proxy creation by asset pack style."""
    if proxy_style == "minecraft_blocky":
        return _build_procedural_mc_actor(bpy, scene, actor_name)

    # Stylized / Anime / Podcast humanoid proxy (rounded head + tailored proportions)
    head_rgba, torso_rgba, legs_rgba = actor_palette(actor_name)
    head_mat = _make_material(bpy, f"Mat_{actor_name}_Head", head_rgba, roughness=0.55)
    torso_mat = _make_material(bpy, f"Mat_{actor_name}_Torso", torso_rgba, roughness=0.5)
    legs_mat = _make_material(bpy, f"Mat_{actor_name}_Legs", legs_rgba, roughness=0.6)
    eye_mat = _make_material(bpy, f"Mat_{actor_name}_Eyes", (0.06, 0.08, 0.14, 1.0), roughness=0.2)
    mouth_mat = _make_material(bpy, f"Mat_{actor_name}_Mouth", (0.25, 0.06, 0.08, 1.0), roughness=0.4)

    root = bpy.data.objects.new(f"ActorRoot_{actor_name}", None)
    scene.collection.objects.link(root)
    body_pivot = bpy.data.objects.new(f"BodyPivot_{actor_name}", None)
    body_pivot.parent = root
    scene.collection.objects.link(body_pivot)
    created: List[Any] = [root, body_pivot]

    def add_prim(kind: str, part: str, loc: Tuple[float, float, float], scale: Tuple[float, float, float], mat: Any) -> Any:
        if kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=loc)
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1.0, location=loc)
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = f"{actor_name}_{part}"
        obj.scale = scale
        obj.data.materials.append(mat)
        obj.parent = body_pivot
        created.append(obj)
        return obj

    add_prim("cylinder", "Leg_L", (-0.12, 0.0, 0.38), (0.16, 0.16, 0.76), legs_mat)
    add_prim("cylinder", "Leg_R", (0.12, 0.0, 0.38), (0.16, 0.16, 0.76), legs_mat)
    add_prim("cylinder", "Torso", (0.0, 0.0, 1.06), (0.40, 0.24, 0.62), torso_mat)
    add_prim("cylinder", "Arm_L", (-0.30, 0.0, 1.04), (0.13, 0.13, 0.58), torso_mat)
    add_prim("cylinder", "Arm_R", (0.30, 0.0, 1.04), (0.13, 0.13, 0.58), torso_mat)
    head_scale = (0.44, 0.44, 0.46) if proxy_style == "anime_smooth" else (0.38, 0.38, 0.42)
    add_prim("sphere", "Head", (0.0, 0.0, 1.60), head_scale, head_mat)
    eye_sz = 0.085 if proxy_style == "anime_smooth" else 0.06
    add_prim("sphere", "Eye_L", (-0.09, 0.19, 1.63), (eye_sz, 0.03, eye_sz), eye_mat)
    add_prim("sphere", "Eye_R", (0.09, 0.19, 1.63), (eye_sz, 0.03, eye_sz), eye_mat)
    mouth_obj = add_prim("cube", "Mouth", (0.0, 0.195, 1.50), (0.12, 0.025, 0.028), mouth_mat)

    return {
        "root": root,
        "anim_target": body_pivot,
        "mouth_obj": mouth_obj,
        "objects": created,
        "height": 1.82,
    }


def _append_rig_blend(bpy: Any, scene: Any, actor_name: str, rig_blend: Path) -> Dict[str, Any]:
    with bpy.data.libraries.load(str(rig_blend), link=False) as (data_from, data_to):
        data_to.objects = list(data_from.objects)

    root = bpy.data.objects.new(f"ActorRoot_{actor_name}", None)
    scene.collection.objects.link(root)

    objs: List[Any] = [root]
    armature = None
    mouth_obj = None

    for obj in data_to.objects:
        if obj is None:
            continue
        obj.name = f"{actor_name}_{obj.name}"
        scene.collection.objects.link(obj)
        if obj.parent is None:
            obj.parent = root
        objs.append(obj)
        if obj.type == "ARMATURE" and armature is None:
            armature = obj
        if "mouth" in obj.name.lower() or "jaw" in obj.name.lower():
            mouth_obj = obj

    return {
        "root": root,
        "anim_target": armature or root,
        "mouth_obj": mouth_obj,
        "objects": objs,
        "height": 1.85,
    }


def _build_procedural_mc_actor(bpy: Any, scene: Any, actor_name: str) -> Dict[str, Any]:
    """Build a stylized Minecraft voxel character proxy with a dedicated animated mouth."""
    head_rgba, torso_rgba, legs_rgba = actor_palette(actor_name)
    head_mat = _make_material(bpy, f"Mat_{actor_name}_Head", head_rgba)
    torso_mat = _make_material(bpy, f"Mat_{actor_name}_Torso", torso_rgba)
    legs_mat = _make_material(bpy, f"Mat_{actor_name}_Legs", legs_rgba)
    eye_mat = _make_material(bpy, f"Mat_{actor_name}_Eyes", (0.08, 0.08, 0.12, 1.0))
    mouth_mat = _make_material(bpy, f"Mat_{actor_name}_Mouth", (0.12, 0.04, 0.04, 1.0))

    root = bpy.data.objects.new(f"ActorRoot_{actor_name}", None)
    scene.collection.objects.link(root)

    # Body pivot animated by NLA actions so root stays cleanly on voxel grid_pos
    body_pivot = bpy.data.objects.new(f"BodyPivot_{actor_name}", None)
    body_pivot.parent = root
    scene.collection.objects.link(body_pivot)

    created_objects: List[Any] = [root, body_pivot]

    def add_box(part: str, loc: Tuple[float, float, float], scale: Tuple[float, float, float], mat: Any) -> Any:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = f"{actor_name}_{part}"
        obj.scale = scale
        obj.data.materials.append(mat)
        obj.parent = body_pivot
        created_objects.append(obj)
        return obj

    # Standard Minecraft proportions (~1.85m tall, facing +Y)
    add_box("Leg_L", (-0.13, 0.0, 0.36), (0.22, 0.24, 0.72), legs_mat)
    add_box("Leg_R", (0.13, 0.0, 0.36), (0.22, 0.24, 0.72), legs_mat)
    add_box("Torso", (0.0, 0.0, 1.05), (0.48, 0.26, 0.66), torso_mat)
    add_box("Arm_L", (-0.36, 0.0, 1.05), (0.20, 0.22, 0.64), torso_mat)
    add_box("Arm_R", (0.36, 0.0, 1.05), (0.20, 0.22, 0.64), torso_mat)
    add_box("Head", (0.0, 0.0, 1.62), (0.46, 0.46, 0.46), head_mat)
    add_box("Eye_L", (-0.11, 0.235, 1.67), (0.08, 0.02, 0.07), eye_mat)
    add_box("Eye_R", (0.11, 0.235, 1.67), (0.08, 0.02, 0.07), eye_mat)
    mouth_obj = add_box("Mouth", (0.0, 0.236, 1.50), (0.16, 0.025, 0.03), mouth_mat)

    return {
        "root": root,
        "anim_target": body_pivot,
        "mouth_obj": mouth_obj,
        "objects": created_objects,
        "height": 1.85,
    }


def _preload_action_library(bpy: Any, actions_dir: Path) -> Dict[str, Any]:
    actions: Dict[str, Any] = {}
    if not actions_dir.is_dir():
        return actions
    for blend_file in sorted(actions_dir.glob("*.blend")):
        with bpy.data.libraries.load(str(blend_file), link=False) as (data_from, data_to):
            data_to.actions = list(data_from.actions)
        for act in data_to.actions:
            if act is not None:
                actions[act.name.lower()] = act
    return actions


def _iter_action_fcurves(action: Any) -> List[Any]:
    """Return all F-Curves for an Action in both Blender 4.x and Blender 5.x (Slotted Actions)."""
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    curves: List[Any] = []
    for layer in getattr(action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for bag in getattr(strip, "channelbags", ()):
                curves.extend(bag.fcurves)
    return curves


def _new_action_fcurve(action: Any, data_path: str, index: int = 0) -> Any:
    """Create an F-Curve on an Action in both Blender 4.x and Blender 5.x (Slotted Actions)."""
    if hasattr(action, "fcurves"):
        return action.fcurves.new(data_path=data_path, index=index)
    slot = action.slots[0] if len(action.slots) > 0 else action.slots.new(id_type="OBJECT", name="Object")
    layer = action.layers[0] if len(action.layers) > 0 else action.layers.new("Layer")
    strip = layer.strips[0] if len(layer.strips) > 0 else layer.strips.new(type="KEYFRAME")
    bag = strip.channelbag(slot, ensure=True)
    return bag.fcurves.new(data_path=data_path, index=index)


def _get_or_create_action(bpy: Any, loaded_actions: Dict[str, Any], action_name: str, target_obj: Any) -> Any:
    key = action_name.lower()
    if key in loaded_actions:
        return loaded_actions[key]

    is_armature = getattr(target_obj, "type", "") == "ARMATURE"
    if is_armature:
        for pbone in target_obj.pose.bones:
            pbone.rotation_mode = "XYZ"

    act_key = f"MC_RigAction_{key}" if is_armature else f"MC_ProxyAction_{key}"
    existing = bpy.data.actions.get(act_key)
    if existing is not None:
        return existing

    action = bpy.data.actions.new(name=act_key)

    if is_armature:
        def key_bone(bone_name: str, axis_idx: int, frames: List[Tuple[int, float]]) -> None:
            if bone_name not in target_obj.pose.bones:
                return
            fc = _new_action_fcurve(action, data_path=f'pose.bones["{bone_name}"].rotation_euler', index=axis_idx)
            for f, deg in frames:
                fc.keyframe_points.insert(f, math.radians(deg))

        if key in ("walk", "run"):
            # Squared-Media style walk cycle WITH elbow & knee bending + brow expression
            key_bone("Leg_L", 0, [(1, 0), (7, 36), (13, 0), (19, -32), (25, 0)])
            key_bone("Shin_L", 0, [(1, -8), (7, -6), (13, -38), (19, -12), (25, -8)])
            key_bone("Leg_R", 0, [(1, 0), (7, -32), (13, 0), (19, 36), (25, 0)])
            key_bone("Shin_R", 0, [(1, -38), (7, -12), (13, -8), (19, -6), (25, -38)])
            key_bone("Arm_L", 0, [(1, 0), (7, -28), (13, 0), (19, 28), (25, 0)])
            key_bone("Forearm_L", 0, [(1, 18), (7, 10), (13, 18), (19, 38), (25, 18)])
            key_bone("Arm_R", 0, [(1, 0), (7, 28), (13, 0), (19, -28), (25, 0)])
            key_bone("Forearm_R", 0, [(1, 18), (7, 38), (13, 18), (19, 10), (25, 18)])
            key_bone("Arm_L", 2, [(1, -6), (25, -6)])
            key_bone("Arm_R", 2, [(1, 6), (25, 6)])
            key_bone("Torso", 0, [(1, 5), (7, 8), (13, 5), (19, 8), (25, 5)])
            key_bone("Head", 1, [(1, -4), (13, 4), (25, -4)])
            key_bone("Brow_L", 2, [(1, -10), (25, -10)])
            key_bone("Brow_R", 2, [(1, 10), (25, 10)])
        elif key in ("shock", "surprised", "jump"):
            # Startled recoil: elbows bent defensively, knees braced, eyebrows raised high!
            key_bone("Arm_L", 0, [(1, 0), (6, 85), (16, 75), (28, 82)])
            key_bone("Forearm_L", 0, [(1, 0), (6, 55), (16, 48), (28, 52)])
            key_bone("Arm_R", 0, [(1, 0), (6, 90), (16, 80), (28, 86)])
            key_bone("Forearm_R", 0, [(1, 0), (6, 58), (16, 50), (28, 55)])
            key_bone("Arm_L", 2, [(1, 0), (6, -22), (28, -18)])
            key_bone("Arm_R", 2, [(1, 0), (6, 22), (28, 18)])
            key_bone("Leg_L", 0, [(1, 0), (6, 16), (28, 14)])
            key_bone("Shin_L", 0, [(1, 0), (6, -24), (28, -20)])
            key_bone("Torso", 0, [(1, 0), (6, -14), (18, -10), (28, -12)])
            key_bone("Head", 0, [(1, 0), (6, -10), (14, -4), (28, -8)])
            key_bone("Brow_L", 2, [(1, 0), (6, 18), (28, 16)])
            key_bone("Brow_R", 2, [(1, 0), (6, -18), (28, -16)])
        elif key in ("swing_sword", "attack", "menace"):
            # Menacing lunge + bent elbow strike + furrowed brows
            key_bone("Arm_R", 0, [(1, 18), (8, 115), (14, 25), (24, 85)])
            key_bone("Forearm_R", 0, [(1, 28), (8, 45), (14, 15), (24, 35)])
            key_bone("Arm_L", 0, [(1, -15), (8, -32), (14, 20), (24, -15)])
            key_bone("Forearm_L", 0, [(1, 22), (24, 22)])
            key_bone("Arm_L", 2, [(1, -12), (24, -12)])
            key_bone("Arm_R", 2, [(1, 10), (24, 10)])
            key_bone("Torso", 2, [(1, -10), (8, -22), (14, 18), (24, -6)])
            key_bone("Head", 1, [(1, -10), (12, -16), (24, -10)])
            key_bone("Head", 0, [(1, -6), (24, -6)])
            key_bone("Brow_L", 2, [(1, -16), (24, -16)])
            key_bone("Brow_R", 2, [(1, 16), (24, 16)])
        elif key == "talk":
            key_bone("Arm_L", 0, [(1, 12), (9, 28), (17, 16), (25, 12)])
            key_bone("Forearm_L", 0, [(1, 25), (9, 45), (25, 25)])
            key_bone("Arm_R", 0, [(1, 16), (11, 36), (19, 14), (25, 16)])
            key_bone("Forearm_R", 0, [(1, 30), (11, 52), (25, 30)])
            key_bone("Head", 0, [(1, 0), (8, 8), (16, -4), (25, 0)])
            key_bone("Head", 2, [(1, -6), (12, 6), (25, -6)])
        else:  # idle — relaxed bent elbows + subtle breathing + eerie brow tilt
            key_bone("Arm_L", 0, [(1, 4), (18, 9), (36, 4)])
            key_bone("Forearm_L", 0, [(1, 16), (18, 22), (36, 16)])
            key_bone("Arm_R", 0, [(1, -3), (18, 5), (36, -3)])
            key_bone("Forearm_R", 0, [(1, 14), (18, 20), (36, 14)])
            key_bone("Arm_L", 2, [(1, -6), (18, -9), (36, -6)])
            key_bone("Arm_R", 2, [(1, 6), (18, 9), (36, 6)])
            key_bone("Head", 1, [(1, -5), (18, -13), (36, -5)])
            key_bone("Head", 0, [(1, -2), (18, 4), (36, -2)])
            key_bone("Torso", 0, [(1, 0), (18, 3), (36, 0)])
            key_bone("Brow_L", 2, [(1, -12), (36, -12)])
            key_bone("Brow_R", 2, [(1, 12), (36, 12)])

        loaded_actions[key] = action
        return action

    fc_z = _new_action_fcurve(action, data_path="location", index=2)
    fc_rx = _new_action_fcurve(action, data_path="rotation_euler", index=0)
    fc_rz = _new_action_fcurve(action, data_path="rotation_euler", index=2)

    if key in ("walk", "run"):
        keyframes_z = [(1, 0.0), (8, 0.12), (15, 0.0), (22, 0.12), (30, 0.0)]
        keyframes_rx = [(1, 0.05), (15, -0.05), (30, 0.05)]
        keyframes_rz = [(1, -0.06), (15, 0.06), (30, -0.06)]
    elif key in ("shock", "surprised", "jump"):
        keyframes_z = [(1, 0.0), (6, 0.35), (14, 0.0), (30, 0.0)]
        keyframes_rx = [(1, 0.0), (6, -0.18), (14, 0.0), (30, 0.0)]
        keyframes_rz = [(1, 0.0), (30, 0.0)]
    elif key in ("swing_sword", "attack"):
        keyframes_z = [(1, 0.0), (10, 0.05), (20, 0.0)]
        keyframes_rx = [(1, 0.0), (8, 0.22), (16, -0.10), (24, 0.0)]
        keyframes_rz = [(1, 0.0), (8, -0.35), (16, 0.35), (24, 0.0)]
    elif key == "talk":
        keyframes_z = [(1, 0.0), (10, 0.03), (20, 0.0)]
        keyframes_rx = [(1, 0.0), (10, 0.06), (20, 0.0)]
        keyframes_rz = [(1, -0.05), (10, 0.05), (20, -0.05)]
    else:  # idle / default
        keyframes_z = [(1, 0.0), (15, 0.025), (30, 0.0)]
        keyframes_rx = [(1, 0.0), (30, 0.0)]
        keyframes_rz = [(1, 0.0), (30, 0.0)]

    for f, v in keyframes_z:
        fc_z.keyframe_points.insert(f, v)
    for f, v in keyframes_rx:
        fc_rx.keyframe_points.insert(f, v)
    for f, v in keyframes_rz:
        fc_rz.keyframe_points.insert(f, v)

    loaded_actions[key] = action
    return action


def _push_nla_action(target_obj: Any, action: Any, start_f: int, end_f: int, blend_in: int = 5) -> None:
    if target_obj.animation_data is None:
        target_obj.animation_data_create()
    track = target_obj.animation_data.nla_tracks.new()
    track.name = f"NLA_{action.name}_{start_f}"
    strip = track.strips.new(name=action.name, start=start_f, action=action)
    if hasattr(strip, "action_slot") and getattr(action, "slots", None) and len(action.slots) > 0:
        strip.action_slot = action.slots[0]
    action_len = max(1.0, float(action.frame_range[1] - action.frame_range[0]))
    shot_len = max(1.0, float(end_f - start_f + 1))
    strip.repeat = max(1.0, shot_len / action_len)
    strip.frame_end = float(end_f + 1)
    strip.blend_in = min(float(blend_in), shot_len * 0.5)
    strip.extrapolation = "NOTHING"


def _apply_lip_sync(actor_info: Dict[str, Any], lip_sync_frames: List[float], start_f: int, end_f: int) -> None:
    mouth_obj = actor_info.get("mouth_obj")
    anim_target = actor_info.get("anim_target")

    # 1. Check shape keys on mouth/mesh objects
    for obj in actor_info["objects"]:
        if obj.type == "MESH" and obj.data and obj.data.shape_keys:
            for kb in obj.data.shape_keys.key_blocks:
                if kb.name.lower() in ("mouth_open", "jaw_open", "mouthopen", "jawopen"):
                    for idx, frame in enumerate(range(start_f, end_f + 1)):
                        amp = lip_sync_frames[idx] if idx < len(lip_sync_frames) else 0.0
                        kb.value = max(0.0, min(1.0, float(amp)))
                        kb.keyframe_insert(data_path="value", frame=frame)
                    return

    # 2. Check mouth/jaw pose bone on an Armature
    if anim_target is not None and anim_target.type == "ARMATURE":
        for bone_name in ("Mouth", "mouth", "Jaw", "jaw"):
            pbone = anim_target.pose.bones.get(bone_name)
            if pbone is not None:
                for idx, frame in enumerate(range(start_f, end_f + 1)):
                    amp = lip_sync_frames[idx] if idx < len(lip_sync_frames) else 0.0
                    pbone.rotation_euler[0] = max(0.0, min(1.0, float(amp))) * 0.45
                    pbone.keyframe_insert(data_path="rotation_euler", index=0, frame=frame)
                return

    # 3. Procedural proxy mouth box scale-Z animation
    if mouth_obj is not None:
        base_z = 0.025
        for idx, frame in enumerate(range(start_f, end_f + 1)):
            amp = lip_sync_frames[idx] if idx < len(lip_sync_frames) else 0.0
            mouth_obj.scale[2] = base_z + max(0.0, min(1.0, float(amp))) * 0.10
            mouth_obj.keyframe_insert(data_path="scale", index=2, frame=frame)


def _animate_camera_for_shot(
    cam_obj: Any,
    cam_data: Any,
    Vector: Any,
    preset: str,
    target_origin: Tuple[float, float, float],
    target_height: float,
    facing: str,
    start_f: int,
    end_f: int,
) -> None:
    span = max(1, end_f - start_f)

    if preset in ("slow_push_in", "shake"):
        frames_to_key = range(start_f, end_f + 1)
    else:
        frames_to_key = (start_f, end_f)

    for frame in frames_to_key:
        progress = (frame - start_f) / float(span) if span > 0 else 0.0
        loc, look_at, lens = compute_camera_pose(
            preset=preset,
            target_origin=target_origin,
            target_height=target_height,
            facing=facing,
            progress=progress,
            frame_index=frame - start_f,
        )
        cam_obj.location = loc
        direction = Vector(look_at) - Vector(loc)
        rot_quat = direction.to_track_quat("-Z", "Y")
        cam_obj.rotation_euler = rot_quat.to_euler()
        cam_data.lens = lens

        # Cinematic Depth of Field locked onto target character
        cam_data.dof.use_dof = True
        cam_data.dof.focus_distance = max(0.5, float(direction.length))
        cam_data.dof.aperture_fstop = 2.6

        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame)
        cam_data.keyframe_insert(data_path="lens", frame=frame)
        cam_data.dof.keyframe_insert(data_path="focus_distance", frame=frame)

    if preset not in ("slow_push_in", "shake"):
        _set_constant_interpolation(cam_obj, start_f)


def _set_constant_interpolation(obj: Any, frame: int) -> None:
    if obj.animation_data and obj.animation_data.action:
        for fcurve in _iter_action_fcurves(obj.animation_data.action):
            for kp in fcurve.keyframe_points:
                if int(round(kp.co[0])) == frame:
                    kp.interpolation = "CONSTANT"


def main() -> int:
    args = parse_cli_args(sys.argv)
    _run_blender_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
