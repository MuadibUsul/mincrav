"""Unit & Headless Blender Regression Tests for Permanent 4-Layer Engineering Guardrails."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.ber.technical_qa import evaluate_inspection_qa, run_project_technical_qa
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT, load_config
from backend.motion.stance_registry import resolve_clip_stance
from backend.physics.terrain_nav import TerrainNavGrid
from backend.rig_factory.rig_spec import DEFAULT_V2_RIG_SPEC, rgba_srgb_to_linear, srgb_channel_to_linear
from backend.vsdl.models import VSDLDocument


def test_v2_rig_spec_ssot_invariants_and_srgb_transfer() -> None:
    s = DEFAULT_V2_RIG_SPEC
    # Canonical flush Minecraft proportions matching build_voxel_humanoid_v1
    assert s.px == pytest.approx(1.80 / 32.0)
    assert s.arm_x_px == pytest.approx(6.0)
    assert s.torso_size_px == (8.0, 4.0, 12.0)
    assert s.leg_top_px == pytest.approx(12.0)
    shoulder_seam_gap = (s.arm_x_px - s.arm_width_px / 2.0) - (s.torso_size_px[0] / 2.0)
    assert abs(shoulder_seam_gap) < 0.05
    torso_bottom_px = s.torso_center_z_px - (s.torso_size_px[2] / 2.0)
    assert abs(torso_bottom_px - s.leg_top_px) == pytest.approx(0.0)

    assert srgb_channel_to_linear(0.0) == 0.0
    assert srgb_channel_to_linear(1.0) == 1.0
    assert abs(srgb_channel_to_linear(0.04045) - 0.04045 / 12.92) < 1e-6
    assert abs(srgb_channel_to_linear(0.5) - ((0.555 / 1.055) ** 2.4)) < 1e-6
    lin_rgba = rgba_srgb_to_linear((0.5, 0.0, 1.0, 0.75))
    assert lin_rgba[3] == 0.75


def test_stance_registry_reads_profiles_and_defaults() -> None:
    st_sit = resolve_clip_stance("sit_cabin_floor")
    assert st_sit.mode == "seated"
    assert st_sit.pelvis_offset_z_m == pytest.approx(-0.21)

    st_air = resolve_clip_stance("ominous_levitate")
    assert st_air.mode == "airborne"

    st_chop = resolve_clip_stance("chop_tree_loop")
    assert st_chop.mode == "grounded"
    assert st_chop.min_env_clearance_m == pytest.approx(0.78)

    st_fallback = resolve_clip_stance("sit_edge")
    assert st_fallback.mode == "seated"

    st_default = resolve_clip_stance("never_heard_of_clip")
    assert st_default.mode == "grounded"
    assert st_default.min_env_clearance_m == pytest.approx(0.66)


def test_navgrid_sidecar_and_compiler_obstacle_warnings(tmp_path: Path) -> None:
    # Build a synthetic `.blend` path + `.navgrid.json` sidecar under temp assets-like env check
    env_dir = PROJECT_ROOT / "assets" / "environments" / "buildings"
    nav_blend = env_dir / "alpha_dead_world_001.blend"
    assert nav_blend.with_suffix(".navgrid.json").is_file()

    nav = TerrainNavGrid.from_environment("alpha_dead_world_001", obj_file_path=nav_blend)
    assert len(nav._obj_heights) > 10
    assert len(nav._obj_blocked) > 0

    # Pick two ground-level blocked cells >= 4.0m apart so perspective guard doesn't push camera
    ground_blocked = [
        (cx, cy)
        for (cx, cy) in sorted(nav._obj_blocked)
        if nav.sample_ground_and_blocked(*nav._to_world(cx, cy))[0] <= 1.5
    ]
    assert len(ground_blocked) >= 2
    bx, by = ground_blocked[0]
    wx, wy = nav._to_world(bx, by)
    cam_cx, cam_cy = next(
        ((cx, cy) for (cx, cy) in ground_blocked if math.hypot(*((nav._to_world(cx, cy)[0] - wx), (nav._to_world(cx, cy)[1] - wy))) >= 4.0),
        ground_blocked[-1],
    )
    cam_wx, cam_wy = nav._to_world(cam_cx, cam_cy)
    fz, is_blk = nav.sample_ground_and_blocked(cam_wx, cam_wy)
    assert is_blk is True

    raw_doc = {
        "schema_version": "0.2.0",
        "project_id": "test_navgrid_diag",
        "film": {"title": "Test", "fps": 24, "duration_frames": 48, "resolution": [960, 540]},
        "render": {"mode": "preview", "engine": "eevee", "preview_resolution": [960, 540]},
        "assets": [
            {"id": "env_test", "type": "environment", "uri": "asset://environments/alpha_dead_world_001@1.0.0"},
            {"id": "char_test", "type": "character", "uri": "asset://characters/entity_000_v2@2.0.0", "rig_profile": "voxel_humanoid_v2"},
        ],
        "shots": [
            {
                "id": "shot_blocked_check",
                "range": [0, 48],
                "environment": "env_test",
                "camera": {"position": [cam_wx, cam_wy, fz + 0.8], "look_at": [wx, wy, 1.4], "focal_length_mm": 35.0},
                "lighting": {"preset": "daylight_clear", "weather": "clear"},
                "characters": [
                    {
                        "asset": "char_test",
                        "instance_id": "hero",
                        "position": [wx, wy, 0.0],
                        "yaw_deg": 0.0,
                        "actions": [{"clip": "idle", "range": [0, 48]}],
                    }
                ],
            }
        ],
    }
    doc = VSDLDocument.model_validate(raw_doc)
    comp = SceneCompiler(project_root=PROJECT_ROOT).compile(doc)
    codes = {d.code for d in comp.diagnostics}
    assert "W_ACTOR_SPAWN_BLOCKED" in codes
    assert "W_CAMERA_INSIDE_OBSTACLE" in codes


def test_technical_qa_enforces_bvh_and_interpenetration(tmp_path: Path) -> None:
    clean_insp = {
        "mesh_count": 20,
        "triangle_count": 5000,
        "missing_textures": [],
        "active_camera": "Cam_01",
        "interpenetration": {"clean": True, "violations": []},
        "bvh_audit": {"clean": True, "env_overlap_count": 0, "camera_obstruction_count": 0},
    }
    ok, _ = evaluate_inspection_qa(clean_insp)
    assert ok is True

    bad_bvh = dict(clean_insp)
    bad_bvh["bvh_audit"] = {"clean": False, "env_overlap_count": 2, "env_overlaps": ["[f1] LegR<->Wall(8)"], "camera_obstruction_count": 0}
    ok_bvh, det_bvh = evaluate_inspection_qa(bad_bvh)
    assert ok_bvh is False
    assert "bvh_env" in det_bvh

    bad_cam = dict(clean_insp)
    bad_cam["bvh_audit"] = {"clean": False, "env_overlap_count": 0, "camera_obstruction_count": 1, "camera_obstructions": ["[f24] Halo@1.2m"]}
    ok_cam, det_cam = evaluate_inspection_qa(bad_cam)
    assert ok_cam is False
    assert "cam_obs" in det_cam

    bad_cap = dict(clean_insp)
    bad_cap["interpenetration"] = {"clean": False, "violations": [{"kind": "actor_capsule_overlap"}]}
    ok_cap, _ = evaluate_inspection_qa(bad_cap)
    assert ok_cap is False

    # Integration check via run_project_technical_qa
    bdir = tmp_path / "build"
    (bdir / "frames" / "s1").mkdir(parents=True)
    (bdir / "shots").mkdir(parents=True)
    for f in range(1, 5):
        (bdir / "frames" / "s1" / f"frame_{f:04d}.png").write_bytes(b"\x89PNG" + b"\x00" * 300)
    (bdir / "shots" / "s1.inspection.json").write_text(json.dumps(bad_bvh), encoding="utf-8")
    comp_mock = SimpleNamespace(
        shot_manifests=[SimpleNamespace(shot_id="s1", local_frame_end=4)],
        timeline_ir=SimpleNamespace(resolution=(960, 540), duration_frames=4),
    )
    checks = run_project_technical_qa(comp_mock, bdir, tmp_path / "missing.mp4", Path("ffmpeg"), Path("ffprobe"))
    insp_items = [c for c in checks if c.check_id == "QA_SCENE_INSPECTOR_CLEAN"]
    assert len(insp_items) == 1 and insp_items[0].passed is False


def test_blender_env_tagging_and_bvh_mesh_auditor(tmp_path: Path) -> None:
    cfg = load_config(root=PROJECT_ROOT)
    blender = cfg.blender_executable(PROJECT_ROOT)
    if not blender.is_file():
        pytest.skip("Blender executable not available")

    script = tmp_path / "verify_bvh.py"
    script.write_text(
        f"""
import json, sys
from pathlib import Path
sys.path.insert(0, r"{PROJECT_ROOT}")
import bpy
from mathutils import Vector
from backend.ber.bvh_mesh_auditor import audit_scene_bvh_overlaps

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = 10

# 1. Verify .blend environment collection tagging matches executor logic
env_blend = Path(r"{PROJECT_ROOT}") / "assets" / "environments" / "buildings" / "alpha_dead_world_001.blend"
with bpy.data.libraries.load(str(env_blend), link=False) as (df, dt):
    dt.collections = list(df.collections)
tagged_count = 0
for col in dt.collections:
    if col is not None:
        scene.collection.children.link(col)
        for o in col.all_objects:
            if o.type == "MESH" and not o.get("semantic_role") and not any(t in o.name for t in ("Sky", "Mist", "Horizon", "prop_front_door")):
                o["semantic_role"] = "environment"
            if o.type == "MESH" and o.get("semantic_role") == "environment":
                tagged_count += 1
assert tagged_count > 0, "Expected tagged environment meshes"

# 2. Isolated BVH audit: wall intersecting actor torso vs clear actor
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = 10
char_blend = Path(r"{PROJECT_ROOT}") / "assets" / "characters" / "entity_000_v2" / "entity_000_v2.blend"
with bpy.data.libraries.load(str(char_blend), link=False) as (df, dt):
    dt.objects = list(df.objects)
arm = None
for o in dt.objects:
    if o is not None:
        o.name = f"hero_{{o.name}}"
        scene.collection.objects.link(o)
        if o.type == "ARMATURE":
            arm = o

bpy.ops.mesh.primitive_cube_add(size=1.2, location=(0.0, 0.0, 1.0))
wall = bpy.context.active_object
wall.name = "TestWall"
wall["semantic_role"] = "environment"
bpy.context.view_layer.update()

res_hit = audit_scene_bvh_overlaps(bpy, scene, sample_frames=[5])
assert res_hit["env_overlap_count"] > 0 and res_hit["clean"] is False, res_hit

wall.location.x = 5.0
bpy.context.view_layer.update()
res_clear = audit_scene_bvh_overlaps(bpy, scene, sample_frames=[5])
assert res_clear["env_overlap_count"] == 0, res_clear
print("BLENDER_GUARDRAIL_OK", tagged_count, res_hit["env_overlap_count"], res_clear["env_overlap_count"])
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script)],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"Blender failed:\n{proc.stdout}\n{proc.stderr}"
    assert "BLENDER_GUARDRAIL_OK" in proc.stdout


def test_voxel_boot_sole_squat_clearance() -> None:
    from backend.motion.biped_ik_and_com import (
        HIP_HALF_WIDTH_M,
        HIP_REST_Z_M,
        SHIN_LEN_M,
        THIGH_LEN_M,
        apply_grounded_biped_ik,
        build_standing_and_lunge_foot_targets,
        solve_ik_locomotion_gait,
    )

    n = 24
    root_positions = [(0.65, 3.95, 0.0)] * n
    root_yaws = [-22.0] * n
    fl_w, fr_w, cx, cy, cz = build_standing_and_lunge_foot_targets(
        root_positions=root_positions,
        root_yaws_deg=root_yaws,
        primary_clip="pick_up",
        fps=24,
    )
    bone_rot: dict = {}
    bone_loc: dict = {"pelvis": {0: cx, 1: cz, 2: [-v for v in cy]}}
    apply_grounded_biped_ik(bone_rot, bone_loc, root_positions, root_yaws, fl_w, fr_w)

    def _assert_boots_clear_floor(rots: dict, locs: dict, roots: list, label: str) -> None:
        for i in range(len(roots)):
            pz = locs["pelvis"][1][i]
            for side in ("l", "r"):
                tl_x = math.radians(rots[f"leg_{side}"][0][i])
                tl_z = math.radians(rots[f"leg_{side}"][2][i])
                sl_x = math.radians(rots[f"shin_{side}"][0][i])
                hip_z = HIP_REST_Z_M + pz
                ankle_z_local = hip_z - THIGH_LEN_M * math.cos(tl_x) * math.cos(tl_z) - SHIN_LEN_M * math.cos(tl_x + sl_x) * math.cos(tl_z)
                corner_dip = 0.112 * abs(math.sin(tl_x + sl_x))
                sole_min_world_z = roots[i][2] + ankle_z_local - corner_dip
                assert sole_min_world_z >= -0.010, f"{label} frame {i} side={side} boot sole dips below floor: {sole_min_world_z:.4f}m"

    _assert_boots_clear_floor(bone_rot, bone_loc, root_positions, "pick_up")

    walk_n = 48
    walk_roots = [(0.30, 3.65 + (i / 47.0) * 1.1, 0.0) for i in range(walk_n)]
    w_rot: dict = {}
    w_loc: dict = {"pelvis": {0: [0.0] * walk_n, 1: [0.0] * walk_n, 2: [0.0] * walk_n}}
    solve_ik_locomotion_gait(
        bone_rot=w_rot,
        bone_loc=w_loc,
        root_positions=walk_roots,
        stride_cycle_m=1.18,
        arrival_frame=walk_n,
        clip_id="walk_slow",
        fps=24,
    )
    _assert_boots_clear_floor(w_rot, w_loc, walk_roots, "walk_slow")
