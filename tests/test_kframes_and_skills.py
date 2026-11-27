"""Tests for Disney 12-Principles K-Frame Animation Curves, Dolly-Zoom Camera K-Frames & Director Skills."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from backend.agents.contracts import CreativeBrief
from backend.agents.pipeline import AgentOrchestrationPipeline
from backend.agents.skills_registry import StudioSkillRegistry
from backend.config import PROJECT_ROOT
from backend.main import create_app


def test_workspace_director_and_animator_skills_discovered() -> None:
    reg = StudioSkillRegistry(PROJECT_ROOT)
    skills = reg.list_skills()
    skill_ids = {s["skill_id"] for s in skills}
    assert {"squared_cinematic", "action_choreography", "suspense_thriller", "voxel_kframe_animator"} <= skill_ids
    for s in skills:
        assert (PROJECT_ROOT / s["skill_path"]).is_file()


def test_director_skills_emit_bone_and_dolly_zoom_camera_kframes() -> None:
    pipe = AgentOrchestrationPipeline(project_root=PROJECT_ROOT)

    # 1. Suspense Thriller -> Hitchcock Dolly-Zoom on shot_003 (36mm -> 22mm focal rack!)
    brief_suspense = CreativeBrief(
        title="Suspense Red Door",
        prompt="暗夜森林木屋，门缝红光渗出，探险者惊觉凝视后推门。",
        director_skill="suspense_thriller",
        duration_frames=720,
    )
    out_sus = pipe.plan_to_vsdl("sus_kframe_01", brief_suspense)
    assert out_sus.status == "COMPILED"
    assert out_sus.vsdl_doc is not None
    s3_cam = out_sus.vsdl_doc.shots[2].camera
    assert s3_cam.rig is not None
    assert s3_cam.rig.preset == "ots_anchor"
    assert s3_cam.rig.focal_length_mm == 44.0
    assert s3_cam.rig.end_focal_length_mm == 26.0

    # 2. Action Choreography -> Strong overshoot (0.22) + Dutch Roll (-5.5 deg) on climax!
    brief_action = CreativeBrief(
        title="Action Red Door",
        prompt="暴风雨中冲向木屋，蓄力猛推深红大门！",
        director_skill="action_choreography",
        duration_frames=720,
    )
    out_act = pipe.plan_to_vsdl("act_kframe_01", brief_action)
    assert out_act.status == "COMPILED"
    assert out_act.vsdl_doc is not None
    s4 = out_act.vsdl_doc.shots[3]
    assert s4.camera.roll_deg == -5.5
    assert s4.characters[0].polish.overshoot_factor == 0.22
    assert any(kf.interp == "anticipation" for kf in s4.characters[0].keyframes)
    assert any(kf.interp == "overshoot" for kf in s4.characters[0].keyframes)


def test_single_shot_kframe_patch_invalidates_only_target_shot(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_bytes((PROJECT_ROOT / "config.json").read_bytes())
    for sub in ("assets", "examples", "frontend", ".agents"):
        src = PROJECT_ROOT / sub
        dst = tmp_path / sub
        dst.symlink_to(src, target_is_directory=True)

    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        skills_res = client.get("/v1/skills")
        assert skills_res.status_code == 200
        assert skills_res.json()["count"] >= 4

        c_res = client.post(
            "/v1/projects",
            json={
                "title": "KFrame Isolation Check",
                "brief": {
                    "title": "KFrame Isolation Check",
                    "prompt": "雨夜木屋推门测试",
                    "director_skill": "squared_cinematic",
                    "duration_frames": 720,
                },
            },
        )
        pid = c_res.json()["project_id"]
        client.post(f"/v1/projects/{pid}/plan", json={"render_mode": "preview"})

        # Patch ONLY shot_002's bone K-frames via review endpoint
        rev_res = client.post(
            "/v1/shots/shot_002/review",
            json={
                "project_id": pid,
                "decision": "request_revision",
                "notes": "Add custom overshoot head K-frame",
                "bone_keyframes": [
                    {"frame": 90, "bone": "head", "rot_deg": [4.0, 28.0, -4.0], "interp": "overshoot"}
                ],
            },
        )
        assert rev_res.status_code == 200
        data = rev_res.json()
        assert data["changed_shots"] == ["shot_002"]
        assert set(data["cached_shots"]) == {"shot_001", "shot_003", "shot_004"}
