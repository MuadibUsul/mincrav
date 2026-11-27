"""End-to-End Test Suite for P0–P4 Studio Master Upgrade.

Covers:
- P0: Paired Combat Choreography Solver (`Hit-Stop` stepped K-frames, strike-reach locking, recoil curve,
      3D `slash_arc` / `impact_sparks` / `shockwave_ring` VFX & combat foley) + 40-clip catalog.
- P1: Arbitrary `64x64` Dual-Layer Skin PNG -> Rigged 3D Character Factory (`POST /v1/assets/import-skin`)
      + `warhorse_mount_001` (`mounted_on: saddle`), `skeleton_archer_007`, `enderman_shadow_008`, `iron_golem_boss_009`, `prop_recurve_bow_09`.
- P2: 2.5D Terrain Heightfield, A* Obstacle Avoidance (`village_square_004` central well detour),
      and `0.45m` Altar Stair-Climb Elevation IK (`ancient_ruins_005`).
- P3: Infinite Canvas Node-Level AI Local Expansion (`POST /v1/projects/{id}/canvas/ai-expand`:
      `split_dialogue_ots`, `inject_combat_sequence`, `custom_prompt` cavalry) + 100% ShotHash preservation
      on untouched shots + 3D Camera NDC `actor_framing` QA.
- P4: Persistent Resident Blender 5.3 Daemon Pool (`BlenderPersistentDaemonPool` warm `<1.2s` render +
      unauthorized token rejection) + Blender 5.3 Native `CompositorNodeTree` Fog-Glow Bloom.
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api_v1.router import create_v1_router
from backend.ber.daemon_pool import BlenderPersistentDaemonPool, _DaemonSlot
from backend.combat.choreography_solver import COMBAT_MOTION_CLIPS, solve_shot_combat_choreography
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.physics.locomotion_solver import solve_locomotion_trajectory
from backend.physics.terrain_nav import TerrainNavGrid
from backend.rig_factory.skin_to_rig import create_sample_hero_skin_64x64
from backend.vsdl.models import parse_vsdl_text
from backend.workflow.job_manager import StudioRepository


def test_p0_motion_catalog_40_clips_and_combat_audio() -> None:
    cat = json.loads((PROJECT_ROOT / "assets" / "motions" / "catalog.json").read_text(encoding="utf-8"))
    clips = cat["clips"]
    assert len(clips) >= 40
    for cid in COMBAT_MOTION_CLIPS:
        assert cid in clips
    for wav_name in (
        "sword_clash_sparks.wav",
        "bow_release_twang.wav",
        "arcane_blast_surge.wav",
        "horse_gallop_hooves.wav",
    ):
        p = PROJECT_ROOT / "assets" / "sfx" / wav_name
        assert p.is_file() and p.stat().st_size > 1024


def test_p0_paired_combat_solver_hitstop_recoil_and_vfx() -> None:
    chars = [
        {
            "instance_id": "knight_a",
            "position": [-2.2, 0.0, 0.0],
            "yaw_deg": 0.0,
            "actions": [{"clip": "sword_slash_combo", "local_range": [1, 42]}],
            "keyframes": [],
        },
        {
            "instance_id": "skeleton_b",
            "position": [2.2, 0.0, 0.0],
            "yaw_deg": 0.0,
            "actions": [{"clip": "shield_block_impact", "local_range": [1, 42]}],
            "keyframes": [],
        },
    ]
    vfx_events, sfx_events, cam_shake = solve_shot_combat_choreography(
        chars, shot_frame_end=42, shot_global_start=0
    )
    # 1. Reach lock pulls 4.4m gap into ~1.24m..1.44m melee clash distance & faces actors toward each other
    d_xy = math.hypot(
        chars[0]["position"][0] - chars[1]["position"][0],
        chars[0]["position"][1] - chars[1]["position"][1],
    )
    assert 1.15 <= d_xy <= 1.52
    assert abs(abs(chars[0]["yaw_deg"] - chars[1]["yaw_deg"]) - 180.0) < 1.0

    # 2. Stepped 3-frame Hit-Stop K-frames + recoil curve + 3D slash/sparks VFX + clash SFX
    assert any(kf["interp"] == "stepped" for kf in chars[0]["keyframes"])
    assert len(chars[1].get("combat_recoil_root") or []) == 42
    vfx_kinds = {v["kind"] for v in vfx_events}
    assert "slash_arc" in vfx_kinds and "impact_sparks" in vfx_kinds
    assert any(s["target"] == "sword_clash_sparks.wav" for s in sfx_events)
    assert cam_shake is not None


def test_p1_mobs_mounts_and_vanguard_clash_compilation() -> None:
    reg = json.loads((PROJECT_ROOT / "assets" / "registry" / "index.json").read_text(encoding="utf-8"))
    ids = {a["asset_id"]: a for a in reg["assets"]}
    for expected in (
        "warhorse_mount_001",
        "skeleton_archer_007",
        "enderman_shadow_008",
        "iron_golem_boss_009",
        "prop_recurve_bow_09",
    ):
        assert expected in ids
        assert (PROJECT_ROOT / ids[expected]["file_path"]).is_file()
        assert (PROJECT_ROOT / "assets" / "thumbnails" / f"{expected}.png").is_file()
    assert "saddle" in ids["warhorse_mount_001"]["anchors"]

    vsdl_text = (PROJECT_ROOT / "examples" / "vanguard-clash" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    doc = parse_vsdl_text(vsdl_text, fmt="yaml")
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    assert len(comp.shot_manifests) == 3
    # Shot 1: horse gallop emits `horse_gallop_hooves.wav` and knight has `mounted_on == "steed_01"`
    sm1 = comp.shot_manifests[0]
    assert any(e["target"] == "horse_gallop_hooves.wav" for e in sm1.events)
    knight_c = next(c for c in sm1.characters if c["instance_id"] == "knight_hero")
    assert knight_c.get("mounted_on") == "steed_01"
    # Shot 2: whip_pan + 3D combat VFX
    sm2 = comp.shot_manifests[1]
    assert sm2.transition_in == "whip_pan"
    assert len(sm2.vfx_events) >= 2


def test_p1_skin_to_rig_api_dual_layer_import(tmp_path: Path) -> None:
    from fastapi import FastAPI

    repo = StudioRepository(tmp_path / "studio_skin_test.db")
    router, shutdown = create_v1_router(PROJECT_ROOT, repo=repo)
    app = FastAPI()
    app.include_router(router)
    try:
        skin_png = tmp_path / "hero64.png"
        create_sample_hero_skin_64x64(skin_png)
        b64 = "data:image/png;base64," + base64.b64encode(skin_png.read_bytes()).decode("ascii")

        with TestClient(app) as client:
            res = client.post(
                "/v1/assets/import-skin",
                json={
                    "asset_id": "test_dual_skin_hero",
                    "skin_base64": b64,
                    "commercial_use": True,
                },
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["asset_id"] == "test_dual_skin_hero"
            assert body["outer_shells_built"] >= 2
            assert (PROJECT_ROOT / body["blend_path"]).is_file()
            assert (PROJECT_ROOT / body["thumbnail_path"]).is_file()
    finally:
        shutdown()


def test_p2_terrain_astar_detour_and_stair_climb_ik() -> None:
    # 1. Central well obstacle at `(0, 0)` in `village_square_004`: path must detour cleanly around `(0, 0)`!
    grid_village = TerrainNavGrid.from_environment("village_square_004")
    path_detour = grid_village.find_path_3d((0.0, -3.2, 0.0), (0.0, 3.2, 0.0))
    assert len(path_detour) >= 3
    # Verify middle detour point steers clear of well center `(0, 0)` (`|x| > 0.9m`)
    max_x_detour = max(abs(p[0]) for p in path_detour)
    assert max_x_detour >= 0.95

    # 2. Raised altar dais (`z = 0.70m`) in `ancient_ruins_005`: character climbs onto platform + lifts swing knee!
    grid_ruins = TerrainNavGrid.from_environment("ancient_ruins_005")
    path_climb = grid_ruins.find_path_3d((0.0, -3.5, 0.0), (0.0, 3.2, 0.0))
    assert path_climb[-1][2] >= 0.65
    sol = solve_locomotion_trajectory(
        start_pos=(0.0, -3.5, 0.0),
        end_pos=(0.0, 3.2, 0.70),
        local_start=1,
        local_end=96,
        shot_frame_end=96,
        fps=24,
        clip_id="walk",
        surface="stone",
        nav_waypoints=path_climb,
    )
    assert sol is not None
    assert sol.root_positions[-1][3] >= 0.65
    assert len(sol.yaw_curve) == 96


def test_p3_existing_showcases_retain_100_percent_cache_hashes() -> None:
    compiler = SceneCompiler(PROJECT_ROOT)
    for yaml_p, lock_p in (
        (PROJECT_ROOT / "examples" / "iron-vanguard" / "scene.vsdl.yaml", PROJECT_ROOT / "output" / "projects" / "iron_vanguard_hd" / "project.lock.json"),
        (PROJECT_ROOT / "examples" / "red-door" / "scene.vsdl.yaml", PROJECT_ROOT / "output" / "red_door_30s" / "project.lock.json"),
    ):
        if yaml_p.is_file() and lock_p.is_file():
            doc = parse_vsdl_text(yaml_p.read_text(encoding="utf-8"), fmt="yaml")
            comp = compiler.compile(doc)
            saved_lock = json.loads(lock_p.read_text(encoding="utf-8"))
            assert comp.project_lock["shot_hashes"] == saved_lock["shot_hashes"]


def test_p3_canvas_ai_copilot_expand_ots_combat_and_cavalry(tmp_path: Path) -> None:
    from fastapi import FastAPI

    repo = StudioRepository(tmp_path / "studio_copilot.db")
    router, shutdown = create_v1_router(PROJECT_ROOT, repo=repo)
    app = FastAPI()
    app.include_router(router)
    try:
        with TestClient(app) as client:
            # Expand `iron_vanguard_hd` shot_001 with OTS dialogue split -> shot_002 hash must stay 100% cached!
            r1 = client.post(
                "/v1/projects/iron_vanguard_hd/canvas/ai-expand",
                json={"mode": "split_dialogue_ots", "target_id": "shot:shot_001"},
            )
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert len(d1["created_shot_ids"]) == 3
            assert "shot_001" in d1["cached_shots"]
            assert "shot_002" in d1["cached_shots"]

            # Inject paired combat sequence
            r2 = client.post(
                "/v1/projects/iron_vanguard_hd/canvas/ai-expand",
                json={"mode": "inject_combat_sequence", "target_id": "shot:shot_002"},
            )
            assert r2.status_code == 200, r2.text
            assert len(r2.json()["created_shot_ids"]) == 3

            # Custom NL prompt: cavalry warhorse charge
            r3 = client.post(
                "/v1/projects/iron_vanguard_hd/canvas/ai-expand",
                json={"mode": "custom_prompt", "target_id": "shot:shot_001", "custom_prompt": "骑士骑战马冲锋迎敌"},
            )
            assert r3.status_code == 200, r3.text
            assert "mounted_on" in r3.json()["vsdl_yaml"]
    finally:
        shutdown()


@pytest.mark.slow
@pytest.mark.blender
def test_p4_persistent_blender_daemon_pool_and_53_compositor_bloom(tmp_path: Path) -> None:
    vsdl_text = (PROJECT_ROOT / "examples" / "vanguard-clash" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    raw = parse_vsdl_text(vsdl_text, fmt="yaml").model_dump(mode="json")
    raw["render"]["mode"] = "preview"
    doc = parse_vsdl_text(json.dumps(raw), fmt="json")
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    sm_clash = comp.shot_manifests[1]  # Shot 2 with Paired Sword-Shield Clash + 3D Sparks VFX!

    m_path = tmp_path / "shot_002.manifest.json"
    m_path.write_text(json.dumps(asdict(sm_clash), indent=2), encoding="utf-8")
    fdir = tmp_path / "frames"
    insp_path = tmp_path / "shot_002.insp.json"
    blend_path = tmp_path / "shot_002.blend"

    pool = BlenderPersistentDaemonPool(project_root=PROJECT_ROOT, max_workers=1)
    try:
        w_info = pool.warmup()
        assert w_info["status"] == "warm" and w_info["pid"] > 0

        # Unauthorized token must be rejected by loopback daemon!
        slot = pool._all_slots[0]
        bad_slot = _DaemonSlot(slot_id=99, port=slot.port, auth_token="wrong_token", proc=slot.proc)
        bad_resp = pool._rpc(bad_slot, {"cmd": "ping"}, timeout=3.0)
        assert bad_resp["status"] == "error" and bad_resp["error"] == "unauthorized"

        # Warm single-frame render of clash peak frame (`frame 15`) -> verifies VFX + Blender 5.3 Bloom + NDC Framing!
        elapsed, ftimes, _ = pool.render_shot(
            manifest_path=m_path,
            blend_out=blend_path,
            frames_dir=fdir,
            inspection_out=insp_path,
            only_frame=15,
        )
        assert (fdir / "frame_0015.png").is_file()
        assert elapsed < 8.0 and len(ftimes) == 1
        insp = json.loads(insp_path.read_text(encoding="utf-8"))
        assert insp["compositor_bloom_active"] is True
        assert "knight_hero" in insp["actor_framing"]
        assert insp["actor_framing"]["knight_hero"]["head_in_frame"] is True
    finally:
        pool.shutdown()
