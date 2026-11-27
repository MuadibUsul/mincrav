"""P3 Verification Suite: `/v1` Control Plane REST API, Idempotency, Shot Review Diff, Asset Swap & Bundle Export."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend.ber.worker import BuildExecutionResult, ShotExecutionRecord
from backend.config import PROJECT_ROOT
from backend.main import create_app
from backend.api_v1.router import create_v1_router
from backend.workflow.job_manager import StudioRepository


def _stub_worker_factory(root: Path):
    class _StubBERWorker:
        def build_project(self, doc, build_dir: Path, vsdl_source_text=None, on_progress=None):
            build_dir.mkdir(parents=True, exist_ok=True)
            if vsdl_source_text:
                (build_dir / "scene.vsdl.yaml").write_text(vsdl_source_text, encoding="utf-8")
            (build_dir / "film.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42stubvideo")
            (build_dir / "preview.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42stubprev")
            (build_dir / "project.lock.json").write_text('{"ok": true}', encoding="utf-8")
            (build_dir / "qa_report.json").write_text('{"qa_passed": true}', encoding="utf-8")
            (build_dir / "license_manifest.json").write_text('{"all_commercial_safe": true}', encoding="utf-8")
            shots_dir = build_dir / "shots"
            shots_dir.mkdir(exist_ok=True)
            recs = []
            for s in doc.shots:
                bp = shots_dir / f"{s.id}.blend"
                bp.write_bytes(b"BLENDER-v503")
                recs.append(
                    ShotExecutionRecord(
                        shot_id=s.id,
                        shot_hash="stub_hash_" + s.id,
                        cache_status="CACHE_MISS",
                        rebuilt=True,
                        frame_count=s.range[1] - s.range[0],
                        elapsed_sec=0.1,
                        blend_path=str(bp),
                        frames_dir=str(build_dir / "frames" / s.id),
                        inspection_path=str(shots_dir / f"{s.id}.inspection.json"),
                    )
                )
            if on_progress:
                on_progress("Done", 100.0)
            return BuildExecutionResult(
                project_id=doc.project_id,
                build_dir=str(build_dir),
                film_mp4=str(build_dir / "film.mp4"),
                preview_mp4=str(build_dir / "preview.mp4"),
                cache_hits=[],
                cache_misses=[s.id for s in doc.shots],
                shots=recs,
                qa_passed=True,
                qa_checks=[],
            )

    return _StubBERWorker()


class TestStudioV1ControlPlaneAPI:
    def test_full_v1_project_lifecycle_idempotency_review_diff_swap_and_export(self, tmp_path: Path) -> None:
        # Symlink or reference real assets/schemas into isolated tmp workspace for clean DB/output
        shutil.copy2(PROJECT_ROOT / "config.json", tmp_path / "config.json")
        shutil.copytree(PROJECT_ROOT / "assets" / "registry", tmp_path / "assets" / "registry")
        shutil.copytree(PROJECT_ROOT / "assets" / "motions", tmp_path / "assets" / "motions")
        shutil.copytree(PROJECT_ROOT / "assets" / "characters", tmp_path / "assets" / "characters")
        shutil.copytree(PROJECT_ROOT / "assets" / "environments", tmp_path / "assets" / "environments")
        shutil.copytree(PROJECT_ROOT / "assets" / "props", tmp_path / "assets" / "props")
        shutil.copytree(PROJECT_ROOT / "frontend", tmp_path / "frontend")

        app = create_app(project_root=tmp_path)
        # Mount stubbed worker router for fast API contract test
        repo = StudioRepository(tmp_path / "output" / "test_v1.db")
        router, shutdown = create_v1_router(tmp_path, repo=repo, worker_factory=_stub_worker_factory)
        # Replace default /v1 routes with isolated test router
        app.router.routes = [r for r in app.router.routes if not getattr(r, "path", "").startswith("/v1")]
        app.include_router(router)

        try:
            with TestClient(app) as client:
                # 1. Serve Studio UI index
                ui = client.get("/")
                assert ui.status_code == 200
                assert "vasStudioShell" in ui.text

                # 2. Idempotent project creation
                headers = {"Idempotency-Key": "idem-create-001"}
                body = {
                    "title": "Red Door Studio Test",
                    "project_id": "studio_e2e_01",
                    "brief": {
                        "title": "Red Door Studio Test",
                        "prompt": "雨夜森林深处，小探险家走向红门木屋。",
                        "duration_frames": 720,
                        "fps": 24,
                        "resolution": [1080, 1920],
                    },
                }
                r1 = client.post("/v1/projects", json=body, headers=headers)
                assert r1.status_code == 200
                r2 = client.post("/v1/projects", json=body, headers=headers)
                assert r2.status_code == 200
                assert r2.json().get("idempotent_replay") is True

                # Conflicting payload on same Idempotency-Key -> 409!
                r_conflict = client.post("/v1/projects", json={**body, "title": "Different"}, headers=headers)
                assert r_conflict.status_code == 409

                # 3. Trigger 7-Agent Plan -> VSDL
                plan_res = client.post("/v1/projects/studio_e2e_01/plan", json={"render_mode": "preview"})
                assert plan_res.status_code == 200
                pdata = plan_res.json()
                assert pdata["status"] == "COMPILED"
                assert pdata["agent_count"] == 7

                # 4. Compile & inspect DAG
                comp_res = client.post("/v1/projects/studio_e2e_01/compile")
                assert comp_res.status_code == 200
                assert comp_res.json()["commercial_safe"] is True

                # 5. Shot Review on ONLY `shot_002` -> proves `changed_shots == ["shot_002"]` & `cached_shots` has 1, 3, 4!
                rev_res = client.post(
                    "/v1/shots/shot_002/review",
                    json={
                        "project_id": "studio_e2e_01",
                        "decision": "request_revision",
                        "notes": "Push camera closer on shot 2",
                        "focal_length_mm": 48.0,
                    },
                )
                assert rev_res.status_code == 200
                rdata = rev_res.json()
                assert rdata["changed_shots"] == ["shot_002"]
                assert set(rdata["cached_shots"]) == {"shot_001", "shot_003", "shot_004"}

                # 6. Asset Browser Search & One-Click Character Swap (`boy_explorer_001` -> `sentinel_guard_005`)
                s_res = client.post("/v1/assets/search", json={"type": "character", "commercial_only": True})
                assert s_res.status_code == 200
                assert s_res.json()["count"] >= 5
                assert s_res.json()["motion_clips_count"] >= 30

                ver_res = client.get("/v1/assets/sentinel_guard_005/versions")
                assert ver_res.status_code == 200
                assert ver_res.json()["license"]["commercial_use"] is True

                swap_res = client.post(
                    "/v1/projects/studio_e2e_01/swap-asset",
                    json={"asset_ref_id": "boy", "new_asset_uri": "asset://characters/sentinel_guard_005@1.0.0"},
                )
                assert swap_res.status_code == 200

                # 7. Preview Render Job + Export ZIP Bundle
                job_res = client.post("/v1/projects/studio_e2e_01/preview", json={"run_synchronously": True})
                assert job_res.status_code == 200
                assert job_res.json()["status"] == "COMPLETED"

                exp_res = client.get("/v1/projects/studio_e2e_01/export.zip")
                assert exp_res.status_code == 200
                zip_tmp = tmp_path / "bundle.zip"
                zip_tmp.write_bytes(exp_res.content)
                with zipfile.ZipFile(zip_tmp, "r") as zf:
                    names = set(zf.namelist())
                assert {"film.mp4", "scene.vsdl.yaml", "project.lock.json", "qa_report.json", "shots/shot_001.blend"}.issubset(names)
        finally:
            shutdown()
