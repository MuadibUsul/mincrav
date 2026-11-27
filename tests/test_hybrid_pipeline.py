"""Phase 8 E2E test: Hybrid 3-shot multi-engine pipeline (Blender + AI Ken Burns + MC Bot)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pytest

from backend.config import AppConfig
from backend.pipeline.audio_engine import AudioEngine
from backend.pipeline.blender_runner import BlenderRenderResult
from backend.pipeline.compositor import CompositorResult, VideoCompositor
from backend.pipeline.orchestrator import JobStore, PipelineOrchestrator
from backend.pipeline.renderers import AIVideoRenderer, BlenderRenderer, MCBotRenderer
from backend.schemas import ProjectScript


def make_three_engine_hybrid_script() -> ProjectScript:
    return ProjectScript.model_validate(
        {
            "project_id": "v2_hybrid_3shot",
            "title": "Hybrid Three-Engine Adventure",
            "render_preset": "fast",
            "resolution": [540, 960],
            "fps": 24,
            "scene_asset": "village_square.blend",
            "shots": [
                {
                    "shot_id": 1,
                    "engine": "blender",
                    "duration_sec": 1.5,
                    "dialogue": {
                        "character": "Steve",
                        "text": "Shot one is rendered in local headless Blender!",
                        "emotion": "happy",
                    },
                    "camera": {"preset": "close_up", "target_char": "Steve"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "grid_pos": [0, 0, 0],
                            "facing": "N",
                            "action": "talk",
                        }
                    ],
                },
                {
                    "shot_id": 2,
                    "engine": "ai_video",
                    "duration_sec": 1.5,
                    "dialogue": {
                        "character": "Steve",
                        "text": "Shot two uses AI Video Ken Burns fallback!",
                        "emotion": "surprised",
                    },
                    "camera": {"preset": "slow_push_in", "target_char": "Steve"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "grid_pos": [0, 0, 0],
                            "facing": "N",
                            "action": "idle",
                        }
                    ],
                    "ai_config": {
                        "image_prompt": "Minecraft sunset over emerald mountains, cinematic volumetric light",
                        "motion_prompt": "slow push-in",
                        "mode": "ken_burns_static",
                        "disable_native_audio": True,
                    },
                },
                {
                    "shot_id": 3,
                    "engine": "mc_bot",
                    "duration_sec": 1.5,
                    "dialogue": {
                        "character": "Villager_1",
                        "text": "And shot three runs Mineflayer bot automation!",
                        "emotion": "neutral",
                    },
                    "camera": {"preset": "wide", "target_char": "Villager_1"},
                    "actors": [
                        {
                            "name": "Villager_1",
                            "rig_asset": "villager.blend",
                            "grid_pos": [10, 64, 5],
                            "facing": "W",
                            "action": "walk",
                        }
                    ],
                    "mc_bot_config": {
                        "server_host": "127.0.0.1",
                        "server_port": 25565,
                        "capture_mode": "mock",
                        "bot_actions": [
                            {"bot": "Villager_1", "cmd": "walk_to", "pos": [12, 64, 5]},
                            {"bot": "Villager_1", "cmd": "look_at", "target": "Steve"},
                        ],
                    },
                },
            ],
        }
    )


def test_hybrid_three_shot_pipeline_stitches_synced_subtitled_mp4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stitch Shot 1 (Blender) + Shot 2 (AI Ken Burns) + Shot 3 (MC Bot mock) serially into final.mp4."""
    # Place mock portable ffmpeg binary so Ken Burns, concat, and final composite all run cleanly
    ffmpeg_dir = tmp_path / "runtime" / "ffmpeg"
    ffmpeg_dir.mkdir(parents=True)
    (ffmpeg_dir / "ffmpeg.exe").write_bytes(b"FAKE_PORTABLE_FFMPEG")

    execution_trace: List[str] = []

    class _TracingBlenderRunner:
        def render(self, script: ProjectScript, output_dir: Path, output_filename: str = "raw_video.mp4", on_progress=None):
            execution_trace.append(f"blender:start:{script.shots[0].shot_id}")
            if on_progress:
                on_progress(10, 10, 100.0)
            out = output_dir / output_filename
            out.write_bytes(b"\x00\x00\x00\x18ftypmp42BLENDER_SHOT_1")
            execution_trace.append(f"blender:end:{script.shots[0].shot_id}")
            return BlenderRenderResult(
                output_video=out, total_frames=10, rendered_frames=10, elapsed_sec=0.05, attempts=1
            )

    def _fake_ffmpeg_run(cmd, **kwargs):
        out_file = Path(cmd[-1])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        joined = " ".join(cmd)
        if "zoompan=" in joined:
            execution_trace.append("ai_video:ken_burns")
            out_file.write_bytes(b"\x00\x00\x00\x18ftypmp42AI_KEN_BURNS_SHOT_2")
        elif "drawtext=" in joined:
            execution_trace.append("mc_bot:mock_drawtext")
            out_file.write_bytes(b"\x00\x00\x00\x18ftypmp42MC_BOT_SHOT_3")
        elif "-f concat" in joined:
            execution_trace.append("ffmpeg:concat_3_shots")
            out_file.write_bytes(b"\x00\x00\x00\x18ftypmp42CONCAT_RAW_3SHOTS")
        elif "-filter_complex" in joined:
            execution_trace.append("ffmpeg:final_composite_subtitled")
            out_file.write_bytes(b"\x00\x00\x00\x18ftypmp42FINAL_HYBRID_MP4")
        else:
            # standardize_clip pass
            out_file.write_bytes(b"\x00\x00\x00\x18ftypmp42STANDARDIZED_CLIP")

        class _Proc:
            returncode = 0
            stdout = ""
            stderr = ""

        return _Proc()

    monkeypatch.setattr("backend.pipeline.renderers.base.subprocess.run", _fake_ffmpeg_run)
    monkeypatch.setattr("backend.pipeline.renderers.ai_video_renderer.subprocess.run", _fake_ffmpeg_run)
    monkeypatch.setattr("backend.pipeline.renderers.mc_bot_renderer.subprocess.run", _fake_ffmpeg_run)
    monkeypatch.setattr("backend.pipeline.compositor.subprocess.run", _fake_ffmpeg_run)

    cfg = AppConfig()
    store = JobStore(db_path=tmp_path / "output" / "jobs.db")
    script = make_three_engine_hybrid_script()
    job = store.create_job(script, job_id="job_hybrid_001")

    progress_events: List[Tuple[str, float]] = []
    orchestrator = PipelineOrchestrator(
        config=cfg,
        store=store,
        project_root=tmp_path,
        on_event=lambda ev: progress_events.append((ev["status"], ev["progress"])),
        audio_engine=AudioEngine(config=cfg, project_root=tmp_path),
        compositor=VideoCompositor(config=cfg, project_root=tmp_path),
        renderer_overrides={
            "blender": BlenderRenderer(config=cfg, project_root=tmp_path, runner=_TracingBlenderRunner()),  # type: ignore[arg-type]
            "ai_video": AIVideoRenderer(config=cfg, project_root=tmp_path),
            "mc_bot": MCBotRenderer(config=cfg, project_root=tmp_path),
        },
    )

    final_rec = orchestrator.run_job(job.job_id, force_offline_tts=True)

    assert final_rec.status == "completed", f"Hybrid job failed: {final_rec.error}"
    assert final_rec.progress == 100.0
    assert final_rec.output_mp4 is not None
    final_mp4 = Path(final_rec.output_mp4)
    assert final_mp4.is_file()
    assert b"FINAL_HYBRID_MP4" in final_mp4.read_bytes()

    # Verify strict serial order: Blender -> AI Ken Burns -> MC Bot -> Concat -> Final Composite
    assert execution_trace == [
        "blender:start:1",
        "blender:end:1",
        "ai_video:ken_burns",
        "mc_bot:mock_drawtext",
        "ffmpeg:concat_3_shots",
        "ffmpeg:final_composite_subtitled",
    ]

    # Verify per-shot clips + ASS subtitles were created in job output directory
    job_dir = tmp_path / "output" / job.job_id
    assert (job_dir / "subtitles.ass").is_file()
    assert (job_dir / "shots" / "shot_001_blender.mp4").is_file()
    assert (job_dir / "shots" / "shot_002_ai_video.mp4").is_file()
    assert (job_dir / "shots" / "shot_003_mc_bot.mp4").is_file()
    assert progress_events[-1] == ("completed", 100.0)
