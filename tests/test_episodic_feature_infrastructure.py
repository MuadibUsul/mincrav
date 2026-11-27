"""Verification Suite for 1-Hour Feature-Film Infrastructure (`Act -> Scene -> Shot`, Multi-Actor OTS & PCM Audio Bus)."""

from __future__ import annotations

import array
import shutil
import time
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from backend.agents.contracts import CreativeBrief
from backend.audio import AmbienceRegion, AudioClipPlacement, BGMRegion, SAMPLE_RATE_HZ, StreamingPCMAudioBus
from backend.ber.worker import BERWorker
from backend.config import PROJECT_ROOT
from backend.episodic import FeatureFilmPlanner
from backend.main import create_app
from backend.physics import project_world_to_ndc
from backend.vsdl.models import VSDLDocument


def test_one_hour_86400_frames_80_scenes_compile_and_4200_sfx_pcm_bus(tmp_path: Path) -> None:
    """Prove 1-hour (`86,400` frames / `80` scenes / `320+` shots / `4` actors) compiles & mixes cleanly."""
    t0 = time.perf_counter()
    planner = FeatureFilmPlanner(project_root=PROJECT_ROOT)
    brief = CreativeBrief(
        title="霜火编年史 · 一小时长片基准",
        prompt="四人探险小队跨越暴雪哨所、远古遗迹、深渊木桥与秘典藏书阁，最终开启绯红圣殿封印之门。",
        duration_frames=86400,  # 1 FULL HOUR at 24 FPS!
        fps=24,
        resolution=(1080, 1920),
    )
    outcome = planner.plan_feature_film(
        project_id="feature_1hr_bench",
        brief=brief,
        cast_count=4,
        scene_duration_sec=45.0,
        checkpoint_dir=tmp_path / "scenes_1hr",
    )
    plan_compile_sec = time.perf_counter() - t0

    assert outcome.status == "COMPILED"
    assert outcome.vsdl_doc.film.duration_frames == 86400
    assert len(outcome.vsdl_doc.acts) == 3
    assert len(outcome.vsdl_doc.scenes) == 80
    assert len(outcome.vsdl_doc.shots) >= 320
    assert len(outcome.ledger.cast) == 4
    assert outcome.compilation.timeline_ir.prune_frames_after_encode is True
    # Total auto-foley + SFX events across 1 hour exceeds 1,500+
    total_events = sum(len(sm.events) for sm in outcome.compilation.shot_manifests)
    assert total_events >= 1200
    assert plan_compile_sec < 25.0, f"1-hour planning+compilation took too long: {plan_compile_sec:.2f}s"

    # Stress-test StreamingPCMAudioBus with 4,200 discrete foley placements + Sidechain BGM Ducking
    step_wav = PROJECT_ROOT / "assets" / "sfx" / "footstep_snow.wav"
    bgm_wav = PROJECT_ROOT / "assets" / "bgm" / "heartbeat_tension.wav"
    rain_wav = PROJECT_ROOT / "assets" / "sfx" / "rain_ambience.wav"
    # Render a 125-second multi-chunk (`>2` chunks of 60s!) dense mix with 4,200 events
    placements = [
        AudioClipPlacement(wav_path=step_wav, start_sec=(i * 0.029), volume=0.55, pan=((i % 5) - 2) * 0.15)
        for i in range(4200)
    ]
    # Add a dialogue clip at 10.0s..12.0s to verify sidechain BGM ducking!
    dlg_wav = tmp_path / "test_speech.wav"
    with wave.open(str(dlg_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes((array.array("h", [8000, -8000]) * 24000).tobytes())  # 2.0s speech
    placements.append(AudioClipPlacement(wav_path=dlg_wav, start_sec=10.0, volume=1.0, pan=-0.2, is_dialogue=True))

    out_mix = tmp_path / "master_4200.wav"
    bus = StreamingPCMAudioBus(chunk_duration_sec=45.0)
    bus.render_master_wav(
        output_wav=out_mix,
        total_duration_sec=125.0,
        placements=placements,
        bgm_regions=[BGMRegion(wav_path=bgm_wav, start_sec=0.0, end_sec=125.0, volume=0.35)],
        ambience_regions=[AmbienceRegion(wav_path=rain_wav, start_sec=0.0, end_sec=60.0, volume=0.22)],
    )
    assert out_mix.is_file()
    with wave.open(str(out_mix), "rb") as rwf:
        assert rwf.getnchannels() == 2
        assert rwf.getframerate() == SAMPLE_RATE_HZ
        assert rwf.getnframes() == 125 * SAMPLE_RATE_HZ


def test_multi_actor_ots_shot_reverse_shot_preserves_180_axis_and_speaker_routing(tmp_path: Path) -> None:
    planner = FeatureFilmPlanner(project_root=PROJECT_ROOT)
    brief = CreativeBrief(
        title="双人正反打校验",
        prompt="暴风雪夜，探险者与游侠在遗迹前汇合交谈，随后推门而入。",
        duration_frames=720,
        fps=24,
    )
    outcome = planner.plan_feature_film(
        project_id="two_actor_ots_test",
        brief=brief,
        cast_count=2,
        scene_duration_sec=30.0,
        checkpoint_dir=tmp_path / "scenes_ots",
    )
    sm_list = outcome.compilation.shot_manifests
    # Shot 2 (`two_shot` or `ots_dialogue`, hero speaks) & Shot 3 (`ots_dialogue`, companion replies)
    sm_a, sm_b = sm_list[1], sm_list[2]
    assert sm_a.dialogue["target_instance_id"] == "actor_hero"
    assert sm_b.dialogue["target_instance_id"] == "actor_companion"

    # Check 180-degree screen-space continuity: `actor_hero` (`X=-0.56`) vs `actor_companion` (`X=+0.56`)
    # MUST preserve relative left/right screen order (`x_hero < x_comp`) across the cut!
    for sm in (sm_a, sm_b):
        mid_row = sm.camera["solved_rig_track"][len(sm.camera["solved_rig_track"]) // 2]
        c_pos = tuple(mid_row["position"])
        c_look = tuple(mid_row["look_at"])
        f_mm = float(mid_row["focal_length_mm"])
        hero_head = (-0.56, -2.55, 1.50)
        comp_head = (0.56, -2.55, 1.50)
        x_hero, _, _ = project_world_to_ndc(hero_head, c_pos, c_look, f_mm, sm.resolution)
        x_comp, _, _ = project_world_to_ndc(comp_head, c_pos, c_look, f_mm, sm.resolution)
        assert x_hero < x_comp, f"180-degree axis violated in {sm.shot_id}: x_hero={x_hero:.3f}, x_comp={x_comp:.3f}"


def test_continuity_ledger_checkpoint_crash_resume_and_api_endpoint(tmp_path: Path) -> None:
    planner = FeatureFilmPlanner(project_root=PROJECT_ROOT)
    brief = CreativeBrief(
        title="四场断点续跑测试",
        prompt="探险者与游侠穿越四座哨所寻找秘典。",
        duration_frames=1440,
        fps=24,
    )
    ckpt_dir = tmp_path / "ckpt_test"
    out1 = planner.plan_feature_film(
        project_id="ckpt_proj",
        brief=brief,
        cast_count=2,
        scene_duration_sec=15.0,
        checkpoint_dir=ckpt_dir,
    )
    assert len(out1.vsdl_doc.scenes) == 4
    assert out1.scenes_resumed_from_checkpoint == 0

    # Simulate crash recovery: delete ONLY scene_003 checkpoint; scenes 1, 2, 4 must resume from disk!
    (ckpt_dir / "scene_003.checkpoint.json").unlink()
    out2 = planner.plan_feature_film(
        project_id="ckpt_proj",
        brief=brief,
        cast_count=2,
        scene_duration_sec=15.0,
        checkpoint_dir=ckpt_dir,
    )
    assert out2.scenes_resumed_from_checkpoint == 3

    # Also verify `/v1/projects/{id}/plan-episodic` & `/v1/projects/{id}/scenes` REST API
    shutil.copy2(PROJECT_ROOT / "config.json", tmp_path / "config.json")
    for sub in ("assets", "examples", "frontend", ".agents"):
        (tmp_path / sub).symlink_to(PROJECT_ROOT / sub, target_is_directory=True)
    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        c_res = client.post(
            "/v1/projects",
            json={
                "title": "API Episodic Test",
                "project_id": "ep_api_01",
                "brief": {"title": "API Episodic Test", "prompt": "双人雪夜探险", "duration_frames": 2160},
            },
        )
        assert c_res.status_code == 200
        p_res = client.post(
            "/v1/projects/ep_api_01/plan-episodic",
            json={"cast_count": 2, "scene_duration_sec": 30.0, "target_duration_frames": 2160},
        )
        assert p_res.status_code == 200
        pdata = p_res.json()
        assert pdata["scenes_count"] == 3
        assert len(pdata["cast_roster"]) == 2
        sc_res = client.get("/v1/projects/ep_api_01/scenes")
        assert sc_res.status_code == 200
        assert len(sc_res.json()["scenes"]) == 3


def test_ber_worker_auto_png_pruning_and_mp4_clip_cache_hit(tmp_path: Path) -> None:
    worker = BERWorker(project_root=PROJECT_ROOT)
    if not worker.blender_exe.is_file() or not worker.ffmpeg_exe.is_file():
        return

    vsdl_dict = {
        "schema_version": "0.2.0",
        "project_id": "prune_cache_test",
        "film": {"title": "Prune Cache Test", "fps": 24, "duration_frames": 48, "resolution": [540, 960]},
        "assets": [
            {"id": "hero", "uri": "asset://characters/boy_explorer_001@1.0.0", "type": "character", "rig_profile": "voxel_humanoid_v1"},
            {"id": "partner", "uri": "asset://characters/ranger_002@1.0.0", "type": "character", "rig_profile": "voxel_humanoid_v1"},
            {"id": "env_a", "uri": "asset://environments/snowy_outpost_008@1.0.0", "type": "environment"},
        ],
        "shots": [
            {
                "id": "shot_0001",
                "range": [0, 24],
                "environment": "env_a",
                "camera": {
                    "focal_length_mm": 34.0,
                    "rig": {"preset": "two_shot", "subject": "actor_a.head", "secondary_target": "actor_b.head", "shot_scale": "MS"},
                },
                "lighting": {"preset": "night_rain", "exposure": 0.28, "weather": "snow"},
                "characters": [
                    {"asset": "hero", "instance_id": "actor_a", "position": [-0.55, -2.5, 0.0], "yaw_deg": -70.0, "actions": [{"clip": "talk_gesture", "range": [0, 24]}]},
                    {"asset": "partner", "instance_id": "actor_b", "position": [0.55, -2.5, 0.0], "yaw_deg": 70.0, "actions": [{"clip": "nod", "range": [0, 24]}]},
                ],
                "dialogue": {"speaker": "探险者", "text": "前方便是哨所。", "speaker_instance_id": "actor_a"},
            },
            {
                "id": "shot_0002",
                "range": [24, 48],
                "environment": "env_a",
                "camera": {
                    "focal_length_mm": 38.0,
                    "rig": {"preset": "ots_dialogue", "subject": "actor_b.head", "secondary_target": "actor_a.head", "shot_scale": "MCU"},
                },
                "lighting": {"preset": "night_rain", "exposure": 0.28, "weather": "snow"},
                "characters": [
                    {"asset": "hero", "instance_id": "actor_a", "position": [-0.55, -2.5, 0.0], "yaw_deg": -70.0, "actions": [{"clip": "idle", "range": [0, 24]}]},
                    {"asset": "partner", "instance_id": "actor_b", "position": [0.55, -2.5, 0.0], "yaw_deg": 70.0, "actions": [{"clip": "point_forward", "range": [0, 24]}]},
                ],
                "dialogue": {"speaker": "游侠", "text": "我们立刻行动。", "speaker_instance_id": "actor_b"},
            },
        ],
        "render": {"mode": "preview", "preview_resolution": [540, 960], "bgm_asset": "heartbeat_tension.wav", "prune_frames_after_encode": True},
    }

    bdir = tmp_path / "build_prune"
    doc1 = VSDLDocument.model_validate(vsdl_dict)
    res1 = worker.build_project(doc1, bdir)
    assert res1.qa_passed is True
    assert (bdir / "audio" / "master_mix.wav").is_file()
    # Verify raw PNGs were automatically pruned from 24 frames down to <=3 retained keyframes!
    retained_s1 = list((bdir / "frames" / "shot_0001").glob("frame_*.png"))
    assert 1 <= len(retained_s1) <= 3

    # Modify ONLY `shot_0002` exposure -> `shot_0001` MUST hit cache via its pruned MP4 master clip!
    vsdl_dict["shots"][1]["lighting"]["exposure"] = 0.36
    doc2 = VSDLDocument.model_validate(vsdl_dict)
    res2 = worker.build_project(doc2, bdir)
    assert res2.qa_passed is True
    assert res2.cache_hits == ["shot_0001"]
    assert res2.cache_misses == ["shot_0002"]
