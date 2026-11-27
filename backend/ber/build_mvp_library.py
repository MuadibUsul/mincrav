"""Full MVP Asset & Motion Library Builder (Master Plan §7.2, §8.3, P1-03, P4-01, P4-03).

Executed inside portable Blender 5.3.0:
    ./runtime/blender/blender.exe --background --factory-startup --python-exit-code 1 \
        --python backend/ber/build_mvp_library.py

Builds and locks with SHA-256 + CC0-1.0 commercial provenance:
- 5 `voxel_humanoid_v1` characters (preserving P0 `boy_explorer_001` & `ranger_002` hashes!)
- 10 original voxel environment `.blend` scenes (preserving P0 `cabin_wood_001` hash!)
- 50 original voxel interactive props via `NativeVoxelGenerator` greedy meshing (`assets/props/interactive/`)
- 30 standard reusable motion clips in `assets/motions/catalog.json`
- Presets (`assets/presets/{lighting,weather,cameras}/catalog.json`)
"""

from __future__ import annotations

import hashlib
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
from backend.ber.build_p0_assets import (
    VoxelSceneBatcher,
    add_volumetric_mist_and_rain,
    build_cabin_wood_001,
    build_voxel_humanoid_v1,
    make_flat_mat,
    make_pbr_block_mat,
)
from backend.ber.pixel_textures import build_block_textures
from backend.world.voxel_generator import NativeVoxelGenerator


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


CHARACTER_SPECS = [
    {
        "asset_id": "boy_explorer_001",
        "tags": ["humanoid", "explorer", "boy", "protagonist", "original"],
        "jacket": ((0.62, 0.16, 0.14, 1.0), (0.76, 0.22, 0.18, 1.0)),
        "pants": ((0.14, 0.19, 0.34, 1.0), (0.19, 0.25, 0.42, 1.0)),
        "hair": (0.16, 0.10, 0.06, 1.0),
    },
    {
        "asset_id": "ranger_002",
        "tags": ["humanoid", "ranger", "scout", "original"],
        "jacket": ((0.14, 0.38, 0.20, 1.0), (0.20, 0.48, 0.26, 1.0)),
        "pants": ((0.24, 0.18, 0.12, 1.0), (0.32, 0.24, 0.16, 1.0)),
        "hair": (0.45, 0.24, 0.10, 1.0),
    },
    {
        "asset_id": "mage_scholar_003",
        "tags": ["humanoid", "mage", "scholar", "original"],
        "jacket": ((0.18, 0.22, 0.56, 1.0), (0.28, 0.34, 0.72, 1.0)),
        "pants": ((0.14, 0.14, 0.22, 1.0), (0.20, 0.20, 0.30, 1.0)),
        "hair": (0.78, 0.80, 0.86, 1.0),
    },
    {
        "asset_id": "blacksmith_004",
        "tags": ["humanoid", "blacksmith", "artisan", "original"],
        "jacket": ((0.28, 0.22, 0.18, 1.0), (0.38, 0.28, 0.20, 1.0)),
        "pants": ((0.16, 0.16, 0.18, 1.0), (0.22, 0.22, 0.25, 1.0)),
        "hair": (0.10, 0.08, 0.07, 1.0),
    },
    {
        "asset_id": "sentinel_guard_005",
        "tags": ["humanoid", "guard", "knight", "original"],
        "jacket": ((0.52, 0.55, 0.60, 1.0), (0.66, 0.70, 0.76, 1.0)),
        "pants": ((0.24, 0.26, 0.30, 1.0), (0.32, 0.35, 0.40, 1.0)),
        "hair": (0.32, 0.20, 0.12, 1.0),
    },
]

ENVIRONMENT_SPECS = [
    ("forest_clearing_002", ["forest", "clearing", "mist", "night", "original"], (0.06, 0.15, 0.09, 1.0), (0.02, 0.03, 0.06, 1.0), "lantern_post"),
    ("stone_watchtower_003", ["watchtower", "castle", "stone", "gate", "original"], (0.18, 0.20, 0.22, 1.0), (0.04, 0.05, 0.08, 1.0), "tower_gate"),
    ("village_square_004", ["village", "plaza", "well", "daylight", "original"], (0.24, 0.25, 0.27, 1.0), (0.18, 0.28, 0.46, 1.0), "plaza_well"),
    ("ancient_ruins_005", ["ruins", "altar", "monolith", "forest", "original"], (0.11, 0.18, 0.12, 1.0), (0.03, 0.04, 0.07, 1.0), "altar_core"),
    ("crimson_hall_006", ["interior", "crimson", "hall", "red_door", "original"], (0.12, 0.07, 0.10, 1.0), (0.05, 0.01, 0.02, 1.0), "crimson_throne"),
    ("wooden_bridge_ravine_007", ["bridge", "ravine", "canyon", "sunset", "original"], (0.16, 0.13, 0.10, 1.0), (0.16, 0.09, 0.05, 1.0), "bridge_center"),
    ("snowy_outpost_008", ["snow", "winter", "outpost", "cabin", "original"], (0.78, 0.84, 0.92, 1.0), (0.10, 0.15, 0.26, 1.0), "front_door"),
    ("harbor_dock_009", ["harbor", "dock", "pier", "water", "original"], (0.12, 0.18, 0.26, 1.0), (0.06, 0.11, 0.20, 1.0), "pier_end"),
    ("library_sanctum_010", ["library", "interior", "books", "warm", "original"], (0.22, 0.14, 0.09, 1.0), (0.06, 0.04, 0.03, 1.0), "reading_desk"),
]

PROP_IDS_50 = [
    "prop_lantern_iron_01", "prop_lantern_brass_02", "prop_chest_wood_03", "prop_chest_iron_04", "prop_red_door_05",
    "prop_oak_door_06", "prop_torch_wall_07", "prop_campfire_stone_08", "prop_anvil_iron_09", "prop_bookshelf_oak_10",
    "prop_workbench_oak_11", "prop_crate_small_12", "prop_crate_large_13", "prop_barrel_oak_14", "prop_fence_oak_15",
    "prop_fence_stone_16", "prop_signpost_wood_17", "prop_well_stone_18", "prop_bench_wood_19", "prop_table_oak_20",
    "prop_chair_oak_21", "prop_bed_crimson_22", "prop_altar_obsidian_23", "prop_crystal_red_24", "prop_crystal_blue_25",
    "prop_sword_iron_26", "prop_pickaxe_iron_27", "prop_shield_crest_28", "prop_staff_mage_29", "prop_scroll_map_30",
    "prop_potion_red_31", "prop_potion_blue_32", "prop_key_brass_33", "prop_lever_wall_34", "prop_button_stone_35",
    "prop_banner_crimson_36", "prop_banner_emerald_37", "prop_tree_pine_38", "prop_tree_oak_39", "prop_bush_berry_40",
    "prop_rock_mossy_41", "prop_boulder_granite_42", "prop_mushroom_glow_43", "prop_gravestone_moss_44", "prop_cart_wooden_45",
    "prop_ladder_wood_46", "prop_window_frame_47", "prop_chimney_brick_48", "prop_pillar_stone_49", "prop_bell_bronze_50",
]


def build_template_environment(
    out_path: Path,
    asset_id: str,
    ground_col: Tuple[float, float, float, float],
    sky_col: Tuple[float, float, float, float],
    primary_anchor: str,
) -> Dict[str, Any]:
    pbr = build_block_textures()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new(f"Env_{asset_id}")
    scene.collection.children.link(col)

    is_snow = "snow" in asset_id
    is_interior = "library" in asset_id or "crimson" in asset_id
    m_ground = make_flat_mat(f"{asset_id}_Snow", ground_col, roughness=0.55) if is_snow else make_pbr_block_mat(f"{asset_id}_Grass", pbr["forest_grass"])
    m_path = make_pbr_block_mat(f"{asset_id}_Path", pbr["cobble_wet"])
    m_wall = make_pbr_block_mat(f"{asset_id}_Wall", pbr["bookshelf" if "library" in asset_id else ("crimson_obsidian" if "crimson" in asset_id else "stone_brick_mossy")])
    m_plank = make_pbr_block_mat(f"{asset_id}_Plank", pbr["oak_planks"])
    m_beam = make_pbr_block_mat(f"{asset_id}_Beam", pbr["spruce_log"])
    m_roof = make_flat_mat(f"{asset_id}_SnowRoof", (0.86, 0.90, 0.96, 1.0), roughness=0.50) if is_snow else make_pbr_block_mat(f"{asset_id}_Roof", pbr["dark_roof_tile"])
    m_win = make_pbr_block_mat(f"{asset_id}_Win", pbr["warm_window"], emission_rgba=(1.0, 0.75, 0.35, 1.0), emission_strength=8.5)
    m_door = make_pbr_block_mat(f"{asset_id}_Door", pbr["crimson_door"])
    m_pine = make_pbr_block_mat(f"{asset_id}_Pine", pbr["pine_leaves"])
    m_books = make_pbr_block_mat(f"{asset_id}_Books", pbr["bookshelf"])
    m_brass = make_flat_mat(f"{asset_id}_Brass", (0.92, 0.74, 0.26, 1.0), roughness=0.22, metallic=0.90)
    m_lantern = make_flat_mat(f"{asset_id}_Lantern", (1.0, 0.82, 0.42, 1.0), roughness=0.15, emission_rgba=(1.0, 0.72, 0.32, 1.0), emission_strength=14.0)
    hearth_col = (1.0, 0.38, 0.10, 1.0) if not ("crimson" in asset_id or "ruins" in asset_id) else (1.0, 0.16, 0.14, 1.0)
    m_hearth = make_pbr_block_mat(f"{asset_id}_HearthCore", pbr["crimson_portal"], emission_rgba=hearth_col, emission_strength=3.8)

    b = VoxelSceneBatcher(asset_id, col)
    # Standardized ground (`Z <= 0.0`) & walkway (`Z_top = 0.02m`) so characters never clip into slabs!
    b.add_box("ground", m_ground, (0.0, -1.0, -0.50), (36.0, 36.0, 1.0))
    b.add_box("path", m_path, (0.0, -5.0, -0.48), (2.2, 9.6, 1.0))
    b.add_box("wall", m_wall, (0.0, -0.55, -0.44), (3.4, 1.2, 0.92))

    # Standardized front facade matching `cabin_wood_001` doorway `X in [-0.55, +0.55]` & `door_handle` `(0.34, -0.05, 1.02)`!
    b.add_box("wall", m_wall, (-1.02, 0.14, 1.60), (0.92, 0.30, 3.20))
    b.add_box("wall", m_wall, (1.02, 0.14, 1.60), (0.92, 0.30, 3.20))
    b.add_box("wall", m_wall, (-3.05, 0.14, 1.60), (0.95, 0.30, 3.20))
    b.add_box("wall", m_wall, (3.05, 0.14, 1.60), (0.95, 0.30, 3.20))
    b.add_box("wall", m_wall, (-2.05, 0.14, 0.62), (1.15, 0.30, 1.24))
    b.add_box("wall", m_wall, (2.05, 0.14, 0.62), (1.15, 0.30, 1.24))
    b.add_box("wall", m_wall, (-2.05, 0.14, 2.72), (1.20, 0.34, 0.96))
    b.add_box("wall", m_wall, (2.05, 0.14, 2.72), (1.20, 0.34, 0.96))
    b.add_box("wall", m_wall, (0.0, 0.14, 2.66), (1.40, 0.34, 1.08))
    b.add_box("win", m_win, (-2.05, 0.14, 1.75), (1.10, 0.12, 1.02))
    b.add_box("win", m_win, (2.05, 0.14, 1.75), (1.10, 0.12, 1.02))

    for px in (-3.55, -0.62, 0.62, 3.55):
        b.add_box("beam", m_beam, (px, 0.08, 1.60), (0.34, 0.38, 3.20))
    b.add_box("roof", m_roof, (0.0, -0.50, 2.68), (2.4, 1.10, 0.22))
    b.add_box("lantern", m_lantern, (-0.82, -0.35, 2.28), (0.22, 0.22, 0.28))
    b.add_box("roof", m_roof, (0.0, 2.6, 3.45), (8.0, 6.2, 0.52))
    b.add_box("roof", m_roof, (0.0, 2.6, 3.98), (5.8, 5.8, 0.52))
    b.add_box("roof", m_roof, (0.0, 2.6, 4.48), (3.4, 5.4, 0.48))

    # Full Furnished Interior Chamber (`Y = 0.2..5.6m`) so opening ANY environment's door reveals rich depth!
    b.add_box("plank", m_plank, (0.0, 2.9, -0.04), (7.0, 5.6, 0.10))
    b.add_box("wall", m_wall, (-3.55, 2.9, 1.6), (0.30, 5.4, 3.2))
    b.add_box("wall", m_wall, (3.55, 2.9, 1.6), (0.30, 5.4, 3.2))
    b.add_box("wall", m_wall, (0.0, 5.65, 1.8), (7.2, 0.35, 3.6))
    b.add_box("books", m_books, (-2.5, 3.1, 1.15), (0.85, 2.6, 2.1))
    b.add_box("books", m_books, (2.5, 3.1, 1.15), (0.85, 2.6, 2.1))
    # Central Fireplace Hearth / Altar Focal Point at `Y = 4.55m`!
    b.add_box("wall", m_wall, (0.0, 4.55, 0.35), (2.2, 1.1, 0.7))
    b.add_box("wall", m_wall, (-0.88, 4.55, 1.50), (0.44, 0.48, 2.1))
    b.add_box("wall", m_wall, (0.88, 4.55, 1.50), (0.44, 0.48, 2.1))
    b.add_box("wall", m_wall, (0.0, 4.55, 2.65), (2.2, 0.52, 0.46))
    b.add_box("hearth", m_hearth, (0.0, 4.60, 1.48), (1.32, 0.18, 1.82))

    if not is_interior:
        for tx, ty, th in [(-4.8, -6.8, 4.8), (4.8, -7.0, 5.0), (-5.6, 3.5, 5.8), (5.6, 3.5, 5.6)]:
            b.add_box("beam", m_beam, (tx, ty, th * 0.32), (0.6, 0.6, th * 0.64))
            b.add_box("pine", m_pine, (tx, ty, th * 0.66), (2.4, 2.4, 1.3))
            b.add_box("pine", m_pine, (tx, ty, th * 0.90), (1.4, 1.4, 1.1))
            if is_snow:
                b.add_box("roof", m_roof, (tx, ty, th * 1.03), (1.45, 1.45, 0.22))
    b.flush(bevel_width=0.007)

    door_pivot = bpy.data.objects.new("prop_front_door", None)
    door_pivot.location = (-0.52, 0.14, 0.02)
    door_pivot["asset_id"] = asset_id
    door_pivot["vsdl_instance_id"] = f"{asset_id}.front_door"
    door_pivot["semantic_role"] = "interactive_door"
    col.objects.link(door_pivot)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.52, 0.0, 1.04))
    leaf = bpy.context.active_object
    leaf.name = f"{asset_id}_DoorLeaf"
    leaf.scale = (1.04, 0.12, 2.08)
    bpy.ops.object.transform_apply(scale=True)
    leaf.data.materials.append(m_door)
    for c in list(leaf.users_collection):
        c.objects.unlink(leaf)
    col.objects.link(leaf)
    leaf.parent = door_pivot

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.88, -0.09, 1.00))
    d_handle = bpy.context.active_object
    d_handle.name = f"{asset_id}_DoorHandle"
    d_handle.scale = (0.09, 0.10, 0.18)
    bpy.ops.object.transform_apply(scale=True)
    d_handle.data.materials.append(m_brass)
    for c in list(d_handle.users_collection):
        c.objects.unlink(d_handle)
    col.objects.link(d_handle)
    d_handle.parent = door_pivot

    key_light = bpy.data.lights.new("Door_RedGlow_Light", type="SPOT")
    key_light.energy = 65.0
    key_light.color = (1.0, 0.18, 0.12) if "crimson" in asset_id else (1.0, 0.58, 0.24)
    key_light.spot_size = math.radians(68.0)
    key_light.spot_blend = 0.45
    key_obj = bpy.data.objects.new("Door_RedGlow_Light", key_light)
    key_obj.location = (0.0, 3.2, 1.55)
    key_obj.rotation_euler = (Vector((0.0, -3.0, 1.0)) - key_obj.location).to_track_quat("-Z", "Y").to_euler()
    key_obj["semantic_role"] = "interactive_light"
    col.objects.link(key_obj)

    porch_pt = bpy.data.lights.new(f"{asset_id}_PorchPt", type="POINT")
    porch_pt.energy = 85.0
    porch_pt.color = (1.0, 0.74, 0.36)
    porch_obj = bpy.data.objects.new(f"{asset_id}_PorchPt", porch_pt)
    porch_obj.location = (-1.2, -0.5, 2.1)
    col.objects.link(porch_obj)

    sun = bpy.data.lights.new(f"{asset_id}_KeySun", type="SUN")
    sun.energy = 1.8
    sun.color = (0.65, 0.80, 1.0)
    sun_obj = bpy.data.objects.new(f"{asset_id}_KeySun", sun)
    sun_obj.rotation_euler = (math.radians(50), math.radians(-22), math.radians(145))
    col.objects.link(sun_obj)

    scene.world = bpy.data.worlds.new(f"{asset_id}_World")
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = sky_col
        bg.inputs[1].default_value = 0.85

    add_volumetric_mist_and_rain(col, fog_density=0.012, include_rain=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path.resolve()))

    anchors = {
        "front_door": {"position": [0.0, -0.85, 0.0], "forward": [0.0, 1.0, 0.0]},
        "door_handle": {
            "position": [0.34, -0.05, 1.02],
            "hinge_object": "prop_front_door",
            "light_object": "Door_RedGlow_Light",
        },
        primary_anchor: {"position": [0.0, -1.2, 0.0], "forward": [0.0, 1.0, 0.0]},
    }
    return anchors


def build_30_motions_catalog() -> Dict[str, Any]:
    """30 reusable `voxel_humanoid_v1` motion clips (§7.2 & P4-01)."""
    def clip(
        cid: str,
        frames: int,
        loop: bool,
        root_motion: bool,
        bones: List[str],
        req_anchor: bool = False,
        body_mask: str = "full",
        foot_lock: bool = True,
        category: str = "general",
    ) -> Dict[str, Any]:
        return {
            "clip_id": cid,
            "version": "1.0.0",
            "category": category,
            "cycle_frames": frames,
            "loop": loop,
            "root_motion": root_motion,
            "body_mask": body_mask,
            "foot_lock": foot_lock,
            "bones": bones,
            "requires_anchor": req_anchor,
        }

    full_body = ["pelvis", "torso", "neck", "head", "leg_l", "shin_l", "leg_r", "shin_r", "arm_l", "forearm_l", "arm_r", "forearm_r"]
    upper_body = ["torso", "neck", "head", "arm_l", "forearm_l", "arm_r", "forearm_r"]
    head_torso = ["torso", "neck", "head"]

    clips_list = [
        # Original 6 P0 clips (exact versions preserved!)
        clip("idle", 36, True, False, ["torso", "head", "arm_l", "forearm_l", "arm_r", "forearm_r"], False, "full", True, "locomotion"),
        clip("walk", 24, True, True, full_body, False, "full", True, "locomotion"),
        clip("turn", 20, False, False, ["pelvis", "torso", "head", "leg_l", "leg_r"], False, "full", True, "locomotion"),
        clip("look_at", 24, False, False, head_torso, False, "upper", True, "emotion"),
        clip("reach", 24, False, False, ["torso", "head", "arm_r", "forearm_r"], True, "upper", True, "interaction"),
        clip("open_door", 36, False, False, ["torso", "head", "arm_r", "forearm_r", "arm_l"], True, "upper", True, "interaction"),
        # +24 MVP clips = 30 total!
        clip("walk_slow", 36, True, True, full_body, False, "full", True, "locomotion"),
        clip("run", 16, True, True, full_body, False, "full", False, "locomotion"),
        clip("step_back", 24, False, True, full_body, False, "full", True, "locomotion"),
        clip("crouch_idle", 32, True, False, full_body, False, "full", True, "locomotion"),
        clip("crouch_walk", 28, True, True, full_body, False, "full", True, "locomotion"),
        clip("jump_hop", 20, False, True, full_body, False, "full", False, "locomotion"),
        clip("close_door", 32, False, False, upper_body, True, "upper", True, "interaction"),
        clip("pick_up", 28, False, False, full_body, True, "full", True, "interaction"),
        clip("place_down", 28, False, False, full_body, True, "full", True, "interaction"),
        clip("pull_lever", 26, False, False, upper_body, True, "upper", True, "interaction"),
        clip("use_key", 24, False, False, upper_body, True, "upper", True, "interaction"),
        clip("hold_lantern", 36, True, False, ["arm_r", "forearm_r", "torso"], False, "upper", True, "interaction"),
        clip("look_back", 30, False, False, ["pelvis", "torso", "neck", "head"], False, "upper", True, "emotion"),
        clip("hesitate", 48, False, False, upper_body, False, "upper", True, "emotion"),
        clip("nod", 20, False, False, head_torso, False, "upper", True, "emotion"),
        clip("shake_head", 24, False, False, head_torso, False, "upper", True, "emotion"),
        clip("startle", 22, False, False, full_body, False, "full", True, "emotion"),
        clip("sigh", 32, False, False, upper_body, False, "upper", True, "emotion"),
        clip("cheer", 30, False, False, upper_body, False, "upper", True, "emotion"),
        clip("talk_gesture", 28, True, False, upper_body, False, "upper", True, "narrative"),
        clip("point_forward", 24, False, False, upper_body, False, "upper", True, "narrative"),
        clip("wave", 24, False, False, ["arm_r", "forearm_r", "head"], False, "upper", True, "narrative"),
        clip("inspect_ground", 36, False, False, full_body, False, "full", True, "narrative"),
        clip("brace_wind", 32, True, False, full_body, False, "full", True, "narrative"),
    ]
    assert len(clips_list) == 30
    return {
        "rig_profile": "voxel_humanoid_v1",
        "version": "1.0.0",
        "clip_count": len(clips_list),
        "clips": {c["clip_id"]: c for c in clips_list},
    }


def write_presets() -> None:
    presets_root = PROJECT_ROOT / "assets" / "presets"
    for sub, payload in [
        (
            "lighting",
            {
                "night_rain": {"exposure": 0.1, "world_strength": 0.65, "tint": [0.48, 0.66, 0.98]},
                "daylight_clear": {"exposure": 0.35, "world_strength": 1.15, "tint": [1.0, 0.96, 0.90]},
                "golden_hour": {"exposure": 0.25, "world_strength": 0.95, "tint": [1.0, 0.68, 0.36]},
                "interior_red_glow": {"exposure": 0.2, "world_strength": 0.45, "tint": [1.0, 0.18, 0.12]},
                "snow_overcast": {"exposure": 0.3, "world_strength": 1.05, "tint": [0.82, 0.90, 1.0]},
            },
        ),
        (
            "weather",
            {
                "clear": {"fog_density": 0.0, "particles": None},
                "rain": {"fog_density": 0.018, "particles": "rain_streaks"},
                "fog": {"fog_density": 0.035, "particles": None},
                "snow": {"fog_density": 0.020, "particles": "snow_flakes"},
                "embers": {"fog_density": 0.012, "particles": "crimson_embers"},
            },
        ),
        (
            "cameras",
            {
                "establishing_wide": {"focal_length_mm": 26.0, "dof_fstop": 5.6},
                "medium_follow": {"focal_length_mm": 35.0, "dof_fstop": 2.8},
                "close_up_portrait": {"focal_length_mm": 55.0, "dof_fstop": 2.0},
                "dramatic_low_angle": {"focal_length_mm": 28.0, "dof_fstop": 2.8},
            },
        ),
    ]:
        d = presets_root / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / "catalog.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    reg_dir = PROJECT_ROOT / "assets" / "registry"
    chars_dir = PROJECT_ROOT / "assets" / "characters" / "humanoids"
    envs_dir = PROJECT_ROOT / "assets" / "environments" / "buildings"
    props_dir = PROJECT_ROOT / "assets" / "props" / "interactive"
    motions_dir = PROJECT_ROOT / "assets" / "motions"
    for d in (reg_dir, chars_dir, envs_dir, props_dir, motions_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_manifests: List[Dict[str, Any]] = []

    force_rebuild = "--rebuild" in sys.argv

    # 1. 5 Characters (Squared-Media Seamless Bendable Facial Rigs)
    eye_palette = [
        (0.16, 0.52, 0.92),
        (0.18, 0.68, 0.36),
        (0.56, 0.32, 0.92),
        (0.85, 0.52, 0.16),
        (0.24, 0.62, 0.78),
    ]
    for idx_c, cspec in enumerate(CHARACTER_SPECS):
        cid = cspec["asset_id"]
        cpath = chars_dir / f"{cid}.blend"
        if force_rebuild or not cpath.is_file():
            build_voxel_humanoid_v1(
                cpath,
                cid,
                jacket_colors=cspec["jacket"],  # type: ignore[arg-type]
                pants_colors=cspec["pants"],  # type: ignore[arg-type]
                hair_color=cspec["hair"],  # type: ignore[arg-type]
                eye_rgb=eye_palette[idx_c % len(eye_palette)],
            )
        cm = {
            "asset_id": cid,
            "version": "1.0.0",
            "uri": f"asset://characters/{cid}@1.0.0",
            "content_sha256": sha256_file(cpath),
            "file_path": cpath.relative_to(PROJECT_ROOT).as_posix(),
            "type": "character",
            "format": "blend",
            "rig_profile": "voxel_humanoid_v1",
            "tags": cspec["tags"],
            "bounds_m": [0.75, 0.45, 1.80],
            "anchors": {
                "hand_r": {"bone": "forearm_r", "offset": [0.0, 0.0, 0.0]},
                "hand_l": {"bone": "forearm_l", "offset": [0.0, 0.0, 0.0]},
                "head_look": {"bone": "head", "offset": [0.0, 0.22, 1.58]},
            },
            "capabilities": ["locomotion", "door_interaction", "prop_interaction", "head_look"],
            "dependencies": [],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "original_procedural_voxel", "author": "voxel-animation-studio", "evidence_uri": ""},
        }
        (reg_dir / f"{cid}.manifest.json").write_text(json.dumps(cm, indent=2), encoding="utf-8")
        all_manifests.append(cm)

    # 2. 10 Environments (Squared-Media 1m=16px PBR Block Sets)
    cabin_path = envs_dir / "cabin_wood_001.blend"
    if force_rebuild or not cabin_path.is_file():
        build_cabin_wood_001(cabin_path)
    cabin_manifest = {
        "asset_id": "cabin_wood_001",
        "version": "1.0.0",
        "uri": "asset://environments/cabin_wood_001@1.0.0",
        "content_sha256": sha256_file(cabin_path),
        "file_path": cabin_path.relative_to(PROJECT_ROOT).as_posix(),
        "type": "environment",
        "format": "blend",
        "rig_profile": None,
        "tags": ["cabin", "wooden", "forest", "red_door", "original"],
        "bounds_m": [32.0, 32.0, 5.2],
        "anchors": {
            "front_door": {"position": [0.0, -0.85, 0.0], "forward": [0.0, 1.0, 0.0]},
            "door_handle": {
                "position": [0.34, -0.05, 1.02],
                "hinge_object": "prop_front_door",
                "light_object": "Door_RedGlow_Light",
            },
        },
        "capabilities": ["open_front_door", "interior_red_glow"],
        "dependencies": [],
        "license": {"type": "CC0-1.0", "commercial_use": True},
        "provenance": {"source": "original_procedural_voxel", "author": "voxel-animation-studio", "evidence_uri": ""},
    }
    (reg_dir / "cabin_wood_001.manifest.json").write_text(json.dumps(cabin_manifest, indent=2), encoding="utf-8")
    all_manifests.append(cabin_manifest)

    for eid, etags, gcol, scol, p_anchor in ENVIRONMENT_SPECS:
        epath = envs_dir / f"{eid}.blend"
        if force_rebuild or not epath.is_file():
            anchors = build_template_environment(epath, eid, gcol, scol, p_anchor)
        else:
            anchors = {
                "front_door": {"position": [0.0, -0.85, 0.0], "forward": [0.0, 1.0, 0.0]},
                "door_handle": {
                    "position": [0.34, -0.05, 1.02],
                    "hinge_object": "prop_front_door",
                    "light_object": "Door_RedGlow_Light",
                },
                p_anchor: {"position": [0.0, -1.2, 0.0], "forward": [0.0, 1.0, 0.0]},
            }
        em = {
            "asset_id": eid,
            "version": "1.0.0",
            "uri": f"asset://environments/{eid}@1.0.0",
            "content_sha256": sha256_file(epath),
            "file_path": epath.relative_to(PROJECT_ROOT).as_posix(),
            "type": "environment",
            "format": "blend",
            "rig_profile": None,
            "tags": etags,
            "bounds_m": [30.0, 30.0, 4.5],
            "anchors": anchors,
            "capabilities": ["open_front_door", "interior_red_glow", p_anchor],
            "dependencies": [],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {"source": "original_procedural_voxel", "author": "voxel-animation-studio", "evidence_uri": ""},
        }
        (reg_dir / f"{eid}.manifest.json").write_text(json.dumps(em, indent=2), encoding="utf-8")
        all_manifests.append(em)

    # 3. 50 Interactive Props via Native Voxel Generator Greedy Meshing
    for pid in PROP_IDS_50:
        p_obj = props_dir / f"{pid}.obj"
        _, mesh = NativeVoxelGenerator.build_from_grammar(
            {"voxel_size_m": 0.16, "primitives": [{"kind": "prop", "preset": pid}]}
        )
        NativeVoxelGenerator.export_obj_mtl(mesh, p_obj)
        pm = NativeVoxelGenerator.save_manifest(
            asset_id=pid,
            category="props",
            asset_type="prop",
            file_path=p_obj,
            project_root=PROJECT_ROOT,
            mesh=mesh,
            tags=["prop", "voxel", "greedy_mesh", pid.split("_")[1]],
            capabilities=sorted(list(mesh.anchors.keys())) or ["static_prop"],
        )
        all_manifests.append(pm)

    # 4. Write Master Registry Index + 30-Motion Catalog + Presets
    (reg_dir / "index.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "counts": {
                    "characters": 5,
                    "environments": 10,
                    "props": 50,
                    "total": len(all_manifests),
                },
                "assets": all_manifests,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    motion_cat = build_30_motions_catalog()
    (motions_dir / "catalog.json").write_text(json.dumps(motion_cat, indent=2), encoding="utf-8")
    write_presets()
    print(f"MVP_LIBRARY_READY: assets={len(all_manifests)} motions={motion_cat['clip_count']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
