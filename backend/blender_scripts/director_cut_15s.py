"""Director's Cut 15s Showcase using MC-AutoStudio's newly populated digital assets.

Uses:
- Scene: `nether_shrine.blend` (lava channels, blackstone bridge, cyan soul lanterns)
- Rigs: `knight.blend`, `alex.blend`, `herobrine.blend`
- Audio: Edge-TTS voiceovers + lip-sync + `horror_drone.wav` BGM + SFX (`footstep_stone.wav`, `sword_swing.wav`, `impact_boom.wav`, `thunder_crack.wav`)
- Subtitles: `PressStart2P-Regular.ttf` / `Silkscreen-Bold.ttf` pixel ASS subtitles
"""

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
            "project_id": "director_nether_15s",
            "title": "Nether Shrine Ambush (Director Cut)",
            "render_preset": "fast",
            "resolution": [540, 960],
            "fps": 24,
            "asset_pack": "minecraft_voxel",
            "scene_asset": "nether_shrine.blend",
            "bgm_asset": "horror_drone.wav",
            "bgm_volume": 0.22,
            "shots": [
                {
                    "shot_id": 1,
                    "engine": "blender",
                    "duration_sec": 3.5,
                    "dialogue": {
                        "character": "Knight",
                        "text": "Stay sharp, Alex. Something is watching us.",
                        "emotion": "neutral",
                    },
                    "camera": {"preset": "slow_push_in", "target_char": "Knight"},
                    "actors": [
                        {
                            "name": "Knight",
                            "rig_asset": "knight.blend",
                            "world_pos": [-0.4, 0.0, -2.2],
                            "move_to": [-0.4, 0.0, -1.2],
                            "facing": "N",
                            "action": "walk",
                        },
                        {
                            "name": "Alex",
                            "rig_asset": "alex.blend",
                            "world_pos": [0.6, 0.0, -1.8],
                            "facing": "N",
                            "action": "idle",
                        },
                    ],
                    "sfx": [
                        {"name": "footstep_stone.wav", "offset_sec": 0.4, "volume": 0.8},
                        {"name": "footstep_stone.wav", "offset_sec": 1.1, "volume": 0.8},
                    ],
                },
                {
                    "shot_id": 2,
                    "engine": "blender",
                    "duration_sec": 3.5,
                    "dialogue": {
                        "character": "Alex",
                        "text": "Wait! Look between the soul lanterns!",
                        "emotion": "surprised",
                    },
                    "camera": {"preset": "close_up", "target_char": "Alex"},
                    "actors": [
                        {
                            "name": "Knight",
                            "rig_asset": "knight.blend",
                            "world_pos": [-0.4, 0.0, 0.4],
                            "facing": "N",
                            "action": "idle",
                        },
                        {
                            "name": "Alex",
                            "rig_asset": "alex.blend",
                            "world_pos": [0.7, 0.0, -0.2],
                            "facing": "N",
                            "action": "shock",
                        },
                    ],
                    "sfx": [
                        {"name": "heartbeat_tension.wav", "offset_sec": 0.2, "volume": 0.9},
                    ],
                },
                {
                    "shot_id": 3,
                    "engine": "blender",
                    "duration_sec": 3.5,
                    "dialogue": {
                        "character": "Herobrine",
                        "text": "You should never have entered my shrine.",
                        "emotion": "angry",
                    },
                    "camera": {"preset": "slow_push_in", "target_char": "Herobrine"},
                    "actors": [
                        {
                            "name": "Herobrine",
                            "rig_asset": "herobrine.blend",
                            "world_pos": [0.0, 0.0, 4.2],
                            "facing": "S",
                            "action": "idle",
                        },
                    ],
                    "sfx": [
                        {"name": "thunder_crack.wav", "offset_sec": 0.1, "volume": 0.75},
                    ],
                },
                {
                    "shot_id": 4,
                    "engine": "blender",
                    "duration_sec": 3.5,
                    "dialogue": {
                        "character": "Knight",
                        "text": "Draw your blade! Stand your ground!",
                        "emotion": "angry",
                    },
                    "camera": {"preset": "shake", "target_char": "Knight"},
                    "actors": [
                        {
                            "name": "Knight",
                            "rig_asset": "knight.blend",
                            "world_pos": [0.0, 0.0, 0.8],
                            "move_to": [0.0, 0.0, 1.8],
                            "facing": "N",
                            "action": "swing_sword",
                        },
                        {
                            "name": "Herobrine",
                            "rig_asset": "herobrine.blend",
                            "world_pos": [0.0, 0.0, 4.2],
                            "move_to": [0.0, 0.0, 3.0],
                            "facing": "S",
                            "action": "walk",
                        },
                    ],
                    "sfx": [
                        {"name": "sword_swing.wav", "offset_sec": 0.5, "volume": 1.0},
                        {"name": "impact_boom.wav", "offset_sec": 1.2, "volume": 0.9},
                    ],
                },
            ],
        }
    )

    cfg = load_config(root=PROJECT_ROOT)
    store = JobStore(db_path=PROJECT_ROOT / "output" / "jobs.db")
    job_id = f"job_director_{uuid.uuid4().hex[:6]}"
    job = store.create_job(script, job_id=job_id)

    last_printed = [-1]

    def _on_event(ev: dict) -> None:
        pct = int(ev["progress"])
        if pct != last_printed[0] and (pct % 10 == 0 or ev["status"] in ("audio", "completed", "failed", "compositing")):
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
