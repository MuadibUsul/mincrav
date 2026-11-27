"""Automated Tests for 2D Infinite Story & Storyboard Canvas Engine & `/v1/projects/{id}/canvas` APIs."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api_v1.router import create_v1_router
from backend.canvas import InfiniteStoryboardEngine
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.main import create_app
from backend.vsdl.models import load_vsdl_file
from backend.workflow.job_manager import StudioRepository


def test_infinite_canvas_graph_and_atomic_mutations_preserve_cache(tmp_path: Path) -> None:
    engine = InfiniteStoryboardEngine(project_root=PROJECT_ROOT)
    vsdl_path = PROJECT_ROOT / "examples" / "iron-vanguard" / "scene.vsdl.yaml"
    raw_yaml = vsdl_path.read_text(encoding="utf-8")
    doc = load_vsdl_file(vsdl_path)
    comp0 = SceneCompiler(PROJECT_ROOT).compile(doc)
    orig_s1_hash = comp0.project_lock["shot_hashes"]["shot_001"]

    graph = engine.build_canvas_graph(
        project={"project_id": "iron_vanguard_hd", "current_revision": 1, "shot_hashes": comp0.project_lock["shot_hashes"]},
        doc=doc,
        build_dir=tmp_path,
        cache_forecast={"shot_001": "CACHE_HIT", "shot_002": "CACHE_HIT"},
    )
    kinds = [n["kind"] for n in graph["nodes"]]
    assert "story" in kinds and "act" in kinds and "scene" in kinds and kinds.count("shot") == 2
    assert len(graph["edges"]) >= 4

    # 1. Insert a new shot after shot_002 -> shot_001 visual hash MUST remain 100% untouched!
    doc1, yaml1, _ = engine.apply_mutation(raw_yaml, "insert_shot_after", {"shot_id": "shot_002", "duration_sec": 2.5})
    assert len(doc1.shots) == 3
    comp1 = SceneCompiler(PROJECT_ROOT).compile(doc1)
    assert comp1.project_lock["shot_hashes"]["shot_001"] == orig_s1_hash

    # 2. Update new shot_003 dialogue, voice profile & camera rig -> compiles cleanly!
    doc2, yaml2, _ = engine.apply_mutation(
        yaml1,
        "update_shot",
        {
            "shot_id": "shot_003",
            "speaker": "黑铁守誓者",
            "voice_id": "knight_vanguard",
            "emotion": "climax",
            "dialogue_text": "全军列阵，迎接黎明！",
            "rig_preset": "close_up_reaction",
            "shot_scale": "CU",
            "focal_length_mm": 50.0,
        },
    )
    assert doc2.shots[2].dialogue is not None
    assert doc2.shots[2].dialogue.voice_id == "knight_vanguard"
    assert doc2.shots[2].camera.focal_length_mm == 50.0

    # 3. Add a brand-new Scene swimlane (`scene_002`) -> materializes multi-scene structure cleanly!
    doc3, yaml3, _ = engine.apply_mutation(
        yaml2,
        "add_scene",
        {"title": "第 2 场 · 绯红大殿", "environment_asset_id": "crimson_hall_006", "duration_sec": 3.0},
    )
    assert len(doc3.scenes) == 2
    assert len(doc3.shots) == 4
    assert doc3.shots[-1].range[1] == doc3.film.duration_frames

    # 4. Reorder & Delete shot -> maintains strict timeline contiguity `[0, duration_frames)`!
    doc4, yaml4, _ = engine.apply_mutation(yaml3, "move_shot", {"shot_id": "shot_003", "delta": -1})
    assert [s.id for s in doc4.shots] == ["shot_001", "shot_003", "shot_002", "shot_004"]
    doc5, _, _ = engine.apply_mutation(yaml4, "delete_shot", {"shot_id": "shot_003"})
    assert len(doc5.shots) == 3


def test_canvas_rest_api_layout_persistence_and_mutate_roundtrip(tmp_path: Path) -> None:
    shutil.copy2(PROJECT_ROOT / "config.json", tmp_path / "config.json")
    for sub in ("registry", "motions", "characters", "environments", "props", "thumbnails"):
        src = PROJECT_ROOT / "assets" / sub
        if src.is_dir():
            shutil.copytree(src, tmp_path / "assets" / sub)
    shutil.copytree(PROJECT_ROOT / "frontend", tmp_path / "frontend")

    app = create_app(project_root=tmp_path)
    repo = StudioRepository(tmp_path / "output" / "canvas_test.db")
    router, shutdown = create_v1_router(tmp_path, repo=repo)
    app.router.routes = [r for r in app.router.routes if not getattr(r, "path", "").startswith("/v1")]
    app.include_router(router)

    try:
        with TestClient(app) as client:
            c_res = client.post(
                "/v1/projects",
                json={
                    "title": "Canvas API Test",
                    "project_id": "canvas_demo_01",
                    "brief": {
                        "title": "Canvas API Test",
                        "prompt": "要塞门前重甲骑士拔剑守卫。",
                        "duration_frames": 360,
                        "fps": 24,
                        "resolution": [1920, 1080],
                        "preferred_character": "iron_knight_006",
                        "preferred_environment": "fortress_gate_011",
                    },
                },
            )
            assert c_res.status_code == 200
            p_res = client.post("/v1/projects/canvas_demo_01/plan", json={"render_mode": "preview"})
            assert p_res.status_code == 200

            g1 = client.get("/v1/projects/canvas_demo_01/canvas")
            assert g1.status_code == 200
            g1_data = g1.json()
            assert len(g1_data["nodes"]) >= 5

            # Save dragged positions & director sticky note
            put_res = client.put(
                "/v1/projects/canvas_demo_01/canvas",
                json={
                    "positions": {"story:root": [88.0, 144.0]},
                    "notes": [{"x": 520, "y": 40, "color": "teal", "text": "此处加入丁达尔神光推进"}],
                    "viewport": {"panX": 42, "panY": 38, "zoom": 0.8},
                },
            )
            assert put_res.status_code == 200

            g2 = client.get("/v1/projects/canvas_demo_01/canvas").json()
            root_node = next(n for n in g2["nodes"] if n["id"] == "story:root")
            assert [root_node["x"], root_node["y"]] == [88.0, 144.0]
            assert len(g2["notes"]) == 1

            # Mutate storyboard directly from canvas API
            m_res = client.post(
                "/v1/projects/canvas_demo_01/canvas/mutate",
                json={"op": "add_scene", "params": {"title": "第 2 场 · 哨塔决战", "environment_asset_id": "stone_watchtower_003"}},
            )
            assert m_res.status_code == 200
            m_data = m_res.json()
            assert any(n["kind"] == "scene" and "哨塔决战" in n["title"] for n in m_data["canvas"]["nodes"])
    finally:
        shutdown()
