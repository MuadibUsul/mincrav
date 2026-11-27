"""CLI smoke test for Phase 2: runs a 2-shot sample ProjectScript via BlenderRunner."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import load_config
from backend.pipeline.blender_runner import BlenderRunner
from backend.schemas import ProjectScript


def build_two_shot_sample() -> ProjectScript:
    return ProjectScript.model_validate(
        {
            "project_id": "phase2_smoke_test",
            "title": "Two-Shot Proxy Render Test",
            "render_preset": "fast",
            "resolution": [540, 960],
            "fps": 24,
            "scene_asset": "village_square.blend",
            "shots": [
                {
                    "shot_id": 1,
                    "duration_sec": 1.5,
                    "dialogue": {
                        "character": "Steve",
                        "text": "Watch out for the creeper!",
                        "emotion": "surprised",
                        "lip_sync_frames": [
                            0.0, 0.2, 0.7, 0.9, 0.4, 0.8, 1.0, 0.3, 0.1,
                            0.6, 0.9, 0.5, 0.2, 0.7, 0.8, 0.2, 0.0, 0.0,
                        ] * 2,
                    },
                    "camera": {"preset": "close_up", "target_char": "Steve"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "grid_pos": [0, 0, 0],
                            "facing": "N",
                            "action": "talk",
                        },
                        {
                            "name": "Villager_1",
                            "rig_asset": "villager.blend",
                            "grid_pos": [2, 0, 1],
                            "facing": "W",
                            "action": "idle",
                        },
                    ],
                    "sfx": [],
                },
                {
                    "shot_id": 2,
                    "duration_sec": 1.5,
                    "dialogue": None,
                    "camera": {"preset": "slow_push_in", "target_char": "Villager_1"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "grid_pos": [0, 0, 0],
                            "facing": "E",
                            "action": "shock",
                        },
                        {
                            "name": "Villager_1",
                            "rig_asset": "villager.blend",
                            "grid_pos": [2, 0, 1],
                            "facing": "W",
                            "action": "walk",
                        },
                    ],
                    "sfx": [],
                },
            ],
        }
    )


def main() -> int:
    config = load_config(root=PROJECT_ROOT)
    script = build_two_shot_sample()
    output_dir = PROJECT_ROOT / "output" / script.project_id
    runner = BlenderRunner(config=config, project_root=PROJECT_ROOT)

    def _print_progress(cur: int, tot: int, pct: float) -> None:
        print(f"[Blender] Frame {cur}/{tot} ({pct:.1f}%)", flush=True)

    result = runner.render(script=script, output_dir=output_dir, on_progress=_print_progress)
    print(f"Smoke test passed: {result.output_video} ({result.rendered_frames}/{result.total_frames} frames in {result.elapsed_sec:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
