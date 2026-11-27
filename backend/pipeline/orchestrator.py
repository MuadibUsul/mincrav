"""State-machine hybrid pipeline orchestrator with SQLite job queue/history.

V2.0 Multi-Engine Routing (RTX 2060S 8GB VRAM Safe):
    queued -> audio -> rendering (strictly serial per-shot via RendererRegistry)
           -> concat -> compositing -> completed | failed
"""

from __future__ import annotations

import asyncio
import gc
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.config import AppConfig, PROJECT_ROOT
from backend.pipeline.audio_engine import AudioEngine
from backend.pipeline.blender_runner import BlenderRunner
from backend.pipeline.compositor import VideoCompositor
from backend.pipeline.renderers import BaseRenderer, BlenderRenderer, RendererRegistry
from backend.schemas import ProjectScript

JobEventCallback = Callable[[Dict[str, Any]], None]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    job_id: str
    project_id: str
    title: str
    status: str
    progress: float
    stage_message: str
    script_json: str
    output_mp4: Optional[str]
    error: Optional[str]
    created_at: str
    updated_at: str

    def to_public_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("script_json")
        data.pop("output_mp4")
        data["output_url"] = (
            f"/output/{self.job_id}/final.mp4" if self.status == "completed" and self.output_mp4 else None
        )
        return data


class JobStore:
    """Thread-safe SQLite persistence for local job queue and render history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL,
                    stage_message TEXT NOT NULL,
                    script_json TEXT NOT NULL,
                    output_mp4 TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def fail_interrupted_jobs(self) -> None:
        """A process restart cannot resume an in-memory render worker."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """UPDATE jobs SET status = 'failed', stage_message = 'Interrupted by restart',
                   error = 'Render interrupted by restart', updated_at = ?
                   WHERE status NOT IN ('completed', 'failed')""",
                (_utc_now_iso(),),
            )
            conn.commit()

    def create_job(self, script: ProjectScript, job_id: Optional[str] = None) -> JobRecord:
        jid = job_id or f"job_{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        record = JobRecord(
            job_id=jid,
            project_id=script.project_id,
            title=script.title,
            status="queued",
            progress=0.0,
            stage_message="Queued for production",
            script_json=script.model_dump_json(),
            output_mp4=None,
            error=None,
            created_at=now,
            updated_at=now,
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, project_id, title, status, progress, stage_message,
                    script_json, output_mp4, error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.job_id,
                    record.project_id,
                    record.title,
                    record.status,
                    record.progress,
                    record.stage_message,
                    record.script_json,
                    record.output_mp4,
                    record.error,
                    record.created_at,
                    record.updated_at,
                ),
            )
            conn.commit()
        return record

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        stage_message: Optional[str] = None,
        script_json: Optional[str] = None,
        output_mp4: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Optional[JobRecord]:
        fields: List[str] = ["updated_at = ?"]
        values: List[Any] = [_utc_now_iso()]

        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if progress is not None:
            fields.append("progress = ?")
            values.append(round(max(0.0, min(100.0, float(progress))), 2))
        if stage_message is not None:
            fields.append("stage_message = ?")
            values.append(stage_message)
        if script_json is not None:
            fields.append("script_json = ?")
            values.append(script_json)
        if output_mp4 is not None:
            fields.append("output_mp4 = ?")
            values.append(output_mp4)
        if error is not None:
            fields.append("error = ?")
            values.append(error)

        values.append(job_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?", values)
            conn.commit()
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return JobRecord(**dict(row)) if row else None

    def list_jobs(self, limit: int = 30) -> List[JobRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [JobRecord(**dict(r)) for r in rows]


class PipelineOrchestrator:
    """Executes Script -> Audio -> Strictly Serial Multi-Engine Rendering -> FFmpeg Compositor."""

    def __init__(
        self,
        config: AppConfig,
        store: JobStore,
        project_root: Path = PROJECT_ROOT,
        on_event: Optional[JobEventCallback] = None,
        audio_engine: Optional[AudioEngine] = None,
        blender_runner: Optional[BlenderRunner] = None,
        compositor: Optional[VideoCompositor] = None,
        renderer_overrides: Optional[Dict[str, BaseRenderer]] = None,
    ) -> None:
        self.config = config
        self.store = store
        self.project_root = project_root.resolve()
        self.on_event = on_event
        self.audio_engine = audio_engine or AudioEngine(config=config, project_root=self.project_root)
        self._custom_blender_runner = blender_runner
        self.blender_runner = blender_runner or BlenderRunner(config=config, project_root=self.project_root)
        self.compositor = compositor or VideoCompositor(config=config, project_root=self.project_root)
        self.renderer_overrides = dict(renderer_overrides or {})
        if self._custom_blender_runner is not None and "blender" not in self.renderer_overrides:
            self.renderer_overrides["blender"] = BlenderRenderer(
                config=config,
                project_root=self.project_root,
                runner=self._custom_blender_runner,
            )

    def _emit(self, record: Optional[JobRecord]) -> None:
        if record is not None and self.on_event is not None:
            self.on_event(record.to_public_dict())

    def _get_renderer(self, engine_name: str) -> BaseRenderer:
        if engine_name in self.renderer_overrides:
            return self.renderer_overrides[engine_name]
        return RendererRegistry.get(engine_name, config=self.config, project_root=self.project_root)

    async def _render_shots_serial(
        self,
        job_id: str,
        script: ProjectScript,
        job_dir: Path,
    ) -> List[Path]:
        """Render each shot strictly serially (never overlapping GPU tasks on 8GB VRAM)."""
        shots_dir = job_dir / "shots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        total_shots = len(script.shots)
        clip_paths: List[Path] = []

        for idx, shot in enumerate(script.shots):
            renderer = self._get_renderer(shot.engine)
            shot_out = shots_dir / f"shot_{shot.shot_id:03d}_{shot.engine}.mp4"
            base_pct = 20.0 + (idx / float(total_shots)) * 65.0
            span_pct = 65.0 / float(total_shots)

            def _shot_progress(local_pct: float, msg: str) -> None:
                overall = base_pct + (max(0.0, min(100.0, local_pct)) / 100.0) * span_pct
                updated = self.store.update_job(
                    job_id,
                    status="rendering",
                    progress=overall,
                    stage_message=f"[{shot.engine}] Shot {idx + 1}/{total_shots}: {msg}",
                )
                self._emit(updated)

            _shot_progress(0.0, "starting")
            clip = await renderer.render_shot(
                shot=shot,
                project=script,
                output_path=shot_out,
                progress_cb=_shot_progress,
            )
            clip_paths.append(clip)
            # Explicit GC between shots to keep RTX 2060S 8GB memory pressure low
            gc.collect()

        return clip_paths

    def run_job(self, job_id: str, force_offline_tts: bool = False) -> JobRecord:
        """Run all pipeline stages strictly serially for `job_id`."""
        record = self.store.get_job(job_id)
        if record is None:
            raise ValueError(f"Job not found: {job_id}")

        script = ProjectScript.model_validate_json(record.script_json)
        job_dir = (self.project_root / "output" / job_id).resolve()
        job_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Stage 1: Audio, Lip-Sync & Subtitles (0% -> 20%) — completes before any GPU render
            rec = self.store.update_job(
                job_id,
                status="audio",
                progress=5.0,
                stage_message="Generating TTS voiceovers, lip-sync frames, and subtitles...",
            )
            self._emit(rec)

            audio_res = self.audio_engine.process_script(
                script=script,
                job_output_dir=job_dir,
                force_offline=force_offline_tts,
            )
            aligned_script = audio_res.script
            (job_dir / "aligned_script.json").write_text(
                aligned_script.model_dump_json(indent=2), encoding="utf-8"
            )
            gc.collect()

            rec = self.store.update_job(
                job_id,
                status="rendering",
                progress=20.0,
                stage_message="Starting serial multi-engine shot rendering...",
                script_json=aligned_script.model_dump_json(),
            )
            self._emit(rec)

            # Stage 2: Shot-Level Hybrid Rendering (20% -> 85%)
            all_blender = all(s.engine == "blender" for s in aligned_script.shots)
            compositor_can_concat = hasattr(self.compositor, "concat_shot_clips") and (
                getattr(self.compositor, "ffmpeg_exe", None) is not None
                and self.compositor.ffmpeg_exe.is_file()
            )
            if all_blender and self._custom_blender_runner is not None and not compositor_can_concat:
                # Fast-path V1.0 compatibility when single-pass Blender stub is injected without FFmpeg
                def _on_blender_progress(cur: int, tot: int, pct: float) -> None:
                    mapped = 20.0 + (pct / 100.0) * 65.0
                    updated = self.store.update_job(
                        job_id,
                        status="rendering",
                        progress=mapped,
                        stage_message=f"Rendering 3D frames ({cur}/{tot})",
                    )
                    self._emit(updated)

                render_res = self.blender_runner.render(
                    script=aligned_script,
                    output_dir=job_dir,
                    output_filename="raw_video.mp4",
                    on_progress=_on_blender_progress,
                )
                raw_video_path = render_res.output_video
            else:
                clip_paths = asyncio.run(
                    self._render_shots_serial(
                        job_id=job_id,
                        script=aligned_script,
                        job_dir=job_dir,
                    )
                )
                rec = self.store.update_job(
                    job_id,
                    status="compositing",
                    progress=86.0,
                    stage_message=f"Stitching {len(clip_paths)} rendered shot clips...",
                )
                self._emit(rec)
                raw_video_path = self.compositor.concat_shot_clips(
                    clip_paths=clip_paths,
                    output_raw_video=job_dir / "raw_video.mp4",
                )

            # Stage 3: FFmpeg Compositing (88% -> 98%)
            rec = self.store.update_job(
                job_id,
                status="compositing",
                progress=90.0,
                stage_message="Compositing audio, SFX, BGM, and subtitles via FFmpeg...",
            )
            self._emit(rec)

            final_mp4 = job_dir / "final.mp4"
            self.compositor.composite(
                script=aligned_script,
                raw_video_path=raw_video_path,
                output_mp4_path=final_mp4,
                ass_subtitle_path=audio_res.ass_path if aligned_script.enable_subtitles else None,
            )

            # Stage 4: Completed (100%)
            final_rec = self.store.update_job(
                job_id,
                status="completed",
                progress=100.0,
                stage_message="Render complete!",
                output_mp4=str(final_mp4),
            )
            self._emit(final_rec)
            assert final_rec is not None
            return final_rec

        except Exception as exc:
            failed_rec = self.store.update_job(
                job_id,
                status="failed",
                stage_message=f"Failed: {exc}",
                error=str(exc),
            )
            self._emit(failed_rec)
            assert failed_rec is not None
            return failed_rec
