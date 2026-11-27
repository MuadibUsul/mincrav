"""15-second silent Herobrine (HIM) urban-legend test render via MC-AutoStudio V2.0."""

from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import load_config
from backend.pipeline.orchestrator import JobStore, PipelineOrchestrator
from backend.schemas import ProjectScript


def main() -> int:
    script = ProjectScript.model_validate(
        {
            "project_id": "him_legend_15s_v2",
            "title": "HIM Misty Village (15s Rigged + Animated)",
            "render_preset": "fast",
            "resolution": [540, 960],
            "fps": 24,
            "asset_pack": "minecraft_voxel",
            "scene_asset": "misty_village.blend",
            "shots": [
                {
                    "shot_id": 1,
                    "engine": "blender",
                    "duration_sec": 3.5,
                    "dialogue": None,
                    "camera": {"preset": "wide", "target_char": "Steve"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "world_pos": [0.0, 0.0, -0.8],
                            "move_to": [0.0, 0.0, 0.6],
                            "facing": "N",
                            "action": "walk",
                        },
                        {
                            "name": "Herobrine",
                            "rig_asset": "herobrine.blend",
                            "world_pos": [1.6, 0.0, 4.8],
                            "facing": "S",
                            "action": "idle",
                        },
                    ],
                },
                {
                    "shot_id": 2,
                    "engine": "blender",
                    "duration_sec": 4.0,
                    "dialogue": None,
                    "camera": {"preset": "slow_push_in", "target_char": "Herobrine"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "world_pos": [-2.5, 0.0, -2.5],
                            "facing": "N",
                            "action": "idle",
                        },
                        {
                            "name": "Herobrine",
                            "rig_asset": "herobrine.blend",
                            "world_pos": [1.4, 0.0, 4.6],
                            "facing": "S",
                            "action": "idle",
                        },
                    ],
                },
                {
                    "shot_id": 3,
                    "engine": "blender",
                    "duration_sec": 3.5,
                    "dialogue": None,
                    "camera": {"preset": "close_up", "target_char": "Steve"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "world_pos": [0.0, 0.0, 0.6],
                            "move_to": [0.0, 0.0, -0.2],
                            "facing": "N",
                            "action": "shock",
                        },
                        {
                            "name": "Herobrine",
                            "rig_asset": "herobrine.blend",
                            "world_pos": [1.4, 0.0, 4.6],
                            "facing": "S",
                            "action": "idle",
                        },
                    ],
                },
                {
                    "shot_id": 4,
                    "engine": "blender",
                    "duration_sec": 4.0,
                    "dialogue": None,
                    "camera": {"preset": "shake", "target_char": "Herobrine"},
                    "actors": [
                        {
                            "name": "Herobrine",
                            "rig_asset": "herobrine.blend",
                            "world_pos": [1.2, 0.0, 4.4],
                            "move_to": [0.6, 0.0, 2.2],
                            "facing": "S",
                            "action": "walk",
                        },
                    ],
                },
            ],
        }
    )

    cfg = load_config(root=PROJECT_ROOT)
    store = JobStore(db_path=PROJECT_ROOT / "output" / "jobs.db")
    job_id = f"job_him_15s_{uuid.uuid4().hex[:6]}"
    job = store.create_job(script, job_id=job_id)

    last_printed = [-1]

    def _on_event(ev: dict) -> None:
        pct = int(ev["progress"])
        if pct != last_printed[0] and (pct % 10 == 0 or ev["status"] in ("completed", "failed", "compositing")):
            last_printed[0] = pct
            print(f"[{ev['progress']:5.1f}%] {ev['status']}: {ev['stage_message']}", flush=True)

    orch = PipelineOrchestrator(
        config=cfg,
        store=store,
        project_root=PROJECT_ROOT,
        on_event=_on_event,
    )
    res = orch.run_job(job.job_id)
    print(f"JOB_ID: {res.job_id}")
    print(f"FINAL_STATUS: {res.status}")
    if res.error:
        print(f"ERROR: {res.error}")
        return 1

    assert res.output_mp4 is not None
    mp4 = Path(res.output_mp4)
    print(f"OUTPUT_MP4: {mp4} ({mp4.stat().st_size / 1024:.1f} KB)")

    ffprobe = cfg.ffprobe_executable(PROJECT_ROOT)
    if ffprobe.is_file():
        probe = subprocess.run(
            [
                str(ffprobe),
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_name,width,height",
                "-of",
                "compact=p=0",
                str(mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        print("FFPROBE:", probe.stdout.strip().replace("\n", " | "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
