"""Phase 4 verification tests: LLM Director, SQLite Orchestrator, FastAPI REST + WebSocket E2E."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.config import AppConfig, load_config, migrate_legacy_secrets
from backend.main import create_app
from backend.pipeline.audio_engine import AudioEngine
from backend.pipeline.blender_runner import BlenderRenderResult
from backend.pipeline.compositor import CompositorResult
from backend.pipeline.llm_director import LLMDirector, generate_template_script
from backend.pipeline.orchestrator import JobStore, PipelineOrchestrator
from backend.schemas import ProjectScript


class _StubBlenderRunner:
    def render(self, script: ProjectScript, output_dir: Path, output_filename: str = "raw_video.mp4", on_progress=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        for frame in (1, 15, 30):
            if on_progress:
                on_progress(frame, 30, (frame / 30.0) * 100.0)
        raw_mp4 = output_dir / output_filename
        raw_mp4.write_bytes(b"STUB_RAW_VIDEO_BYTES")
        return BlenderRenderResult(
            output_video=raw_mp4,
            total_frames=30,
            rendered_frames=30,
            elapsed_sec=0.1,
            attempts=1,
        )


class _StubCompositor:
    def composite(self, script: ProjectScript, raw_video_path: Path, output_mp4_path: Path, ass_subtitle_path=None):
        assert raw_video_path.is_file()
        assert ass_subtitle_path is not None and ass_subtitle_path.is_file()
        output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        output_mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42STUB_FINAL_MP4")
        return CompositorResult(output_mp4=output_mp4_path, command=["ffmpeg"], warnings=[])


def _setup_temp_project(tmp_path: Path) -> Path:
    (tmp_path / "config.json").write_text(json.dumps(AppConfig().model_dump(), indent=2), encoding="utf-8")
    (tmp_path / "frontend").mkdir(parents=True, exist_ok=True)
    src_html = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
    (tmp_path / "frontend" / "index.html").write_text(src_html.read_text(encoding="utf-8"), encoding="utf-8")
    for name in ("style.css", "app.js"):
        source = src_html.parent / name
        (tmp_path / "frontend" / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "assets" / "scenes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "assets" / "rigs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "assets" / "actions").mkdir(parents=True, exist_ok=True)
    (tmp_path / "assets" / "sfx").mkdir(parents=True, exist_ok=True)
    (tmp_path / "assets" / "fonts").mkdir(parents=True, exist_ok=True)
    return tmp_path


class TestLLMDirector:
    def test_offline_template_director_produces_valid_script(self, tmp_path: Path) -> None:
        cfg = AppConfig()
        director = LLMDirector(config=cfg, project_root=tmp_path)
        script = director.generate_script("Steve builds a redstone trap for a Creeper")
        assert isinstance(script, ProjectScript)
        assert len(script.shots) == 3
        assert script.render_preset == "fast"
        assert script.resolution == (1080, 1920)


class TestFastAPIWorkbenchE2E:
    def test_ui_health_director_job_and_mp4_serving(self, tmp_path: Path) -> None:
        root = _setup_temp_project(tmp_path)

        def _factory(cfg: AppConfig, store: JobStore, project_root: Path, on_event: Any) -> PipelineOrchestrator:
            return PipelineOrchestrator(
                config=cfg,
                store=store,
                project_root=project_root,
                on_event=on_event,
                audio_engine=AudioEngine(config=cfg, project_root=project_root),
                blender_runner=_StubBlenderRunner(),  # type: ignore[arg-type]
                compositor=_StubCompositor(),  # type: ignore[arg-type]
            )

        app = create_app(project_root=root, orchestrator_factory=_factory)

        with TestClient(app) as client:
            # 1. Frontend Web UI loads cleanly
            index_res = client.get("/")
            assert index_res.status_code == 200
            assert "MC-AutoStudio" in index_res.text
            assert client.get("/static/style.css").status_code == 200
            assert client.get("/static/app.js").status_code == 200

            # 2. Health & Assets endpoints
            health = client.get("/api/health").json()
            assert health["status"] == "ok"
            assert "runtimes" in health

            assets = client.get("/api/assets").json()
            assert "actions" in assets

            # 3. Director generates valid ProjectScript
            gen_res = client.post(
                "/api/director/generate",
                json={"idea": "Villager bargains for emeralds", "render_preset": "fast", "resolution": [540, 960]},
            )
            assert gen_res.status_code == 200
            script_payload = gen_res.json()["script"]
            validated = ProjectScript.model_validate(script_payload)
            assert validated.resolution == (540, 960)

            # 4. Submit Job and wait for background orchestrator to complete
            job_res = client.post(
                "/api/jobs",
                json={"script": script_payload, "force_offline_tts": True},
            )
            assert job_res.status_code == 200
            job_id = job_res.json()["job_id"]

            final_job = None
            for _ in range(50):
                poll = client.get(f"/api/jobs/{job_id}").json()
                if poll["status"] in ("completed", "failed"):
                    final_job = poll
                    break
                time.sleep(0.05)

            assert final_job is not None
            assert final_job["status"] == "completed", f"Job failed: {final_job.get('error')}"
            assert final_job["progress"] == 100.0
            assert final_job["output_url"] == f"/output/{job_id}/final.mp4"

            # 5. Playable MP4 is served from /output/<job_id>/final.mp4
            mp4_res = client.get(final_job["output_url"])
            assert mp4_res.status_code == 200
            assert b"ftypmp42" in mp4_res.content

            # 6. WebSocket delivers current completed state on connect
            with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
                msg = ws.receive_json()
                assert msg["job_id"] == job_id
                assert msg["status"] == "completed"

            # 7. Job appears in SQLite history
            history = client.get("/api/jobs").json()
            assert any(j["job_id"] == job_id for j in history)

    def test_config_secrets_are_private_and_can_be_cleared(self, tmp_path: Path) -> None:
        root = _setup_temp_project(tmp_path)
        config_path = root / "config.json"
        config = AppConfig()
        config.llm.api_key = "legacy-secret"
        config_path.write_text(config.model_dump_json(), encoding="utf-8")
        with TestClient(create_app(project_root=root)) as client:
            assert "legacy-secret" not in config_path.read_text(encoding="utf-8")
            shown = client.get("/api/config").json()
            assert shown["config"]["llm"]["api_key"] == ""
            assert shown["secrets"]["OPENAI_API_KEY"] is True
            assert "legacy-secret" not in json.dumps(shown)
            saved = client.post("/api/config", json={"config": shown["config"]})
            assert saved.status_code == 200
            assert "legacy-secret" not in config_path.read_text(encoding="utf-8")
            assert load_config(root=root).llm.api_key == "legacy-secret"
            cleared = client.post("/api/config", json={"config": shown["config"], "clear_secrets": ["OPENAI_API_KEY"]})
            assert cleared.status_code == 200
            assert cleared.json()["secrets"]["OPENAI_API_KEY"] is False
            assert load_config(root=root).llm.api_key == ""
            assert client.get("/output/jobs.db").status_code == 404
        (root / ".env").write_text('OPENAI_API_KEY="newer-secret"\n', encoding="utf-8")
        config.llm.api_key = "old-secret"
        config_path.write_text(config.model_dump_json(), encoding="utf-8")
        migrate_legacy_secrets(root)
        assert load_config(root=root).llm.api_key == "newer-secret"

    def test_jobs_run_one_at_a_time_and_restart_marks_interrupted(self, tmp_path: Path) -> None:
        root = _setup_temp_project(tmp_path)
        started = threading.Event()
        release = threading.Event()
        running = 0
        peak = 0
        lock = threading.Lock()

        class SlowOrchestrator:
            def __init__(self, store: JobStore):
                self.store = store

            def run_job(self, job_id: str, force_offline_tts: bool = False) -> None:
                nonlocal running, peak
                with lock:
                    running += 1
                    peak = max(peak, running)
                started.set()
                release.wait(timeout=5)
                self.store.update_job(job_id, status="completed", progress=100)
                with lock:
                    running -= 1

        def factory(cfg: AppConfig, store: JobStore, project_root: Path, on_event: Any) -> SlowOrchestrator:
            return SlowOrchestrator(store)

        app = create_app(project_root=root, orchestrator_factory=factory)
        with TestClient(app) as client:
            script = client.post("/api/director/generate", json={"idea": "Steve finds a portal"}).json()["script"]
            first = client.post("/api/jobs", json={"script": script}).json()["job_id"]
            assert started.wait(timeout=2)
            second = client.post("/api/jobs", json={"script": script}).json()["job_id"]
            assert client.get(f"/api/jobs/{second}").json()["status"] == "queued"
            release.set()
            for _ in range(100):
                if client.get(f"/api/jobs/{second}").json()["status"] == "completed":
                    break
                time.sleep(0.02)
            assert client.get(f"/api/jobs/{first}").json()["status"] == "completed"
            assert client.get(f"/api/jobs/{second}").json()["status"] == "completed"
            assert peak == 1

        interrupted = JobStore(root / "output" / "jobs.db").create_job(ProjectScript.model_validate(script))
        with TestClient(create_app(project_root=root)) as client:
            assert client.get(f"/api/jobs/{interrupted.job_id}").json()["status"] == "failed"
