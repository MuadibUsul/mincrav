"""Phase 2 verification tests for render_scene.py math and BlenderRunner wrapper."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

from backend.blender_scripts.render_scene import (
    actor_palette,
    compute_camera_pose,
    facing_to_yaw,
    parse_cli_args,
    voxel_to_blender_location,
)
from backend.blender_scripts.smoke_test_cli import build_two_shot_sample
from backend.config import AppConfig, PROJECT_ROOT, load_config
from backend.pipeline.blender_runner import (
    BlenderRenderError,
    BlenderRunner,
    parse_progress_line,
)


class TestRenderSceneMath:
    def test_voxel_to_blender_location(self) -> None:
        assert voxel_to_blender_location((3, 2, -5)) == (3.0, -5.0, 2.0)
        assert voxel_to_blender_location((0, 0, 0)) == (0.0, 0.0, 0.0)

    def test_facing_to_yaw_cardinals(self) -> None:
        assert facing_to_yaw("N") == pytest.approx(0.0)
        assert facing_to_yaw("E") == pytest.approx(-math.pi / 2.0)
        assert facing_to_yaw("S") == pytest.approx(math.pi)
        assert facing_to_yaw("W") == pytest.approx(math.pi / 2.0)
        with pytest.raises(ValueError):
            facing_to_yaw("NE")

    @pytest.mark.parametrize("preset", ["wide", "close_up", "over_shoulder", "slow_push_in", "shake"])
    def test_all_five_camera_presets_deterministic(self, preset: str) -> None:
        loc, look_at, lens = compute_camera_pose(
            preset=preset,
            target_origin=(1.0, 2.0, 0.0),
            target_height=1.85,
            facing="N",
            progress=0.5,
            frame_index=10,
        )
        assert len(loc) == 3
        assert len(look_at) == 3
        assert lens > 10.0

    def test_slow_push_in_moves_closer_over_time(self) -> None:
        target = (0.0, 0.0, 0.0)
        loc_start, _, _ = compute_camera_pose("slow_push_in", target, 1.85, "N", progress=0.0)
        loc_end, _, _ = compute_camera_pose("slow_push_in", target, 1.85, "N", progress=1.0)
        dist_start = math.dist(loc_start, target)
        dist_end = math.dist(loc_end, target)
        assert dist_end < dist_start

    def test_shake_varies_by_frame(self) -> None:
        loc1, _, _ = compute_camera_pose("shake", (0.0, 0.0, 0.0), 1.85, "N", frame_index=1)
        loc2, _, _ = compute_camera_pose("shake", (0.0, 0.0, 0.0), 1.85, "N", frame_index=4)
        assert loc1 != loc2

    def test_actor_palette_deterministic(self) -> None:
        assert actor_palette("Steve") == actor_palette("steve")
        assert actor_palette("Steve") != actor_palette("Villager_1")
        assert actor_palette("CustomHero") == actor_palette("CustomHero")

    def test_parse_cli_args_after_blender_double_dash(self) -> None:
        argv = [
            "blender.exe",
            "--background",
            "--python",
            "render_scene.py",
            "--",
            "--script",
            "in.json",
            "--output",
            "out_dir",
            "--assets",
            "assets_dir",
        ]
        ns = parse_cli_args(argv)
        assert ns.script == "in.json"
        assert ns.output == "out_dir"
        assert ns.assets == "assets_dir"
        assert ns.output_filename == "raw_video.mp4"


class TestBlenderRunner:
    def test_progress_line_parser(self) -> None:
        assert parse_progress_line("PROGRESS: 15/60") == (15, 60, pytest.approx(25.0))
        assert parse_progress_line("Fra:12 | PROGRESS: 60/60") == (60, 60, pytest.approx(100.0))
        assert parse_progress_line("INFO: Loading scene") is None

    def test_missing_blender_binary_raises_clear_error(self, tmp_path: Path) -> None:
        cfg = AppConfig()
        runner = BlenderRunner(config=cfg, project_root=tmp_path)
        script = build_two_shot_sample()
        with pytest.raises(BlenderRenderError, match="Portable Blender executable not found"):
            runner.render(script=script, output_dir=tmp_path / "out")

    def test_runner_streams_progress_and_recovers_from_crash(self, tmp_path: Path) -> None:
        """Simulate a portable Blender executable using a Windows .cmd wrapper around Python."""
        fake_blender_dir = tmp_path / "runtime" / "blender"
        fake_blender_dir.mkdir(parents=True)
        fake_script_dir = tmp_path / "backend" / "blender_scripts"
        fake_script_dir.mkdir(parents=True)
        (fake_script_dir / "render_scene.py").write_text("# placeholder for cmd arg", encoding="utf-8")

        marker_file = tmp_path / "attempt_marker.txt"
        worker_py = tmp_path / "fake_blender_worker.py"
        worker_py.write_text(
            "\n".join(
                [
                    "import json, sys",
                    "from pathlib import Path",
                    f"marker = Path({str(marker_file)!r})",
                    "args = sys.argv[sys.argv.index('--') + 1:]",
                    "out_dir = Path(args[args.index('--output') + 1])",
                    "out_name = args[args.index('--output-filename') + 1]",
                    "if not marker.exists():",
                    "    marker.write_text('1')",
                    "    print('Simulated GPU driver crash', flush=True)",
                    "    sys.exit(1)",
                    "for i in range(1, 6):",
                    "    print(f'PROGRESS: {i}/5', flush=True)",
                    "(out_dir / out_name).write_bytes(b'FAKE_MP4_HEADER_BYTES')",
                    "print(f'RENDER_COMPLETE: {out_dir / out_name}', flush=True)",
                ]
            ),
            encoding="utf-8",
        )

        fake_exe = fake_blender_dir / "fake_blender.cmd"
        fake_exe.write_text(f'@echo off\r\n"{sys.executable}" "{worker_py}" %*\r\n', encoding="utf-8")

        cfg = AppConfig.model_validate(
            {
                "paths": {
                    "blender": "./runtime/blender/fake_blender.cmd",
                }
            }
        )
        runner = BlenderRunner(config=cfg, project_root=tmp_path, timeout_sec=30.0, max_retries=1)
        script = build_two_shot_sample()

        progress_events: List[Tuple[int, int, float]] = []
        result = runner.render(
            script=script,
            output_dir=tmp_path / "output",
            on_progress=lambda c, t, p: progress_events.append((c, t, p)),
        )

        assert result.attempts == 2
        assert result.rendered_frames == 5
        assert result.total_frames == 5
        assert result.output_video.is_file()
        assert progress_events[-1] == (5, 5, pytest.approx(100.0))

    def test_runner_timeout_kills_hung_process(self, tmp_path: Path) -> None:
        fake_blender_dir = tmp_path / "runtime" / "blender"
        fake_blender_dir.mkdir(parents=True)
        fake_script_dir = tmp_path / "backend" / "blender_scripts"
        fake_script_dir.mkdir(parents=True)
        (fake_script_dir / "render_scene.py").write_text("# dummy", encoding="utf-8")

        worker_py = tmp_path / "hang_worker.py"
        worker_py.write_text(
            "import time\nfor i in range(20):\n    print(f'PROGRESS: {i}/20', flush=True)\n    time.sleep(0.2)\n",
            encoding="utf-8",
        )
        fake_exe = fake_blender_dir / "hang_blender.cmd"
        fake_exe.write_text(f'@echo off\r\n"{sys.executable}" "{worker_py}" %*\r\n', encoding="utf-8")

        cfg = AppConfig.model_validate({"paths": {"blender": "./runtime/blender/hang_blender.cmd"}})
        runner = BlenderRunner(config=cfg, project_root=tmp_path, timeout_sec=0.5, max_retries=0)
        with pytest.raises(BlenderRenderError, match="timed out"):
            runner.render(script=build_two_shot_sample(), output_dir=tmp_path / "out")


@pytest.mark.slow
@pytest.mark.blender
@pytest.mark.skipif(
    not load_config(root=PROJECT_ROOT).blender_executable(PROJECT_ROOT).is_file(),
    reason="Portable Blender not installed in ./runtime/blender/blender.exe",
)
def test_live_headless_blender_two_shot_smoke(tmp_path: Path) -> None:
    """Runs against real portable Blender 4.2+ LTS when present in ./runtime/blender/."""
    config = load_config(root=PROJECT_ROOT)
    runner = BlenderRunner(config=config, project_root=PROJECT_ROOT, timeout_sec=300.0)
    script = build_two_shot_sample()
    seen: List[Tuple[int, int, float]] = []
    result = runner.render(
        script=script,
        output_dir=tmp_path / "live_smoke",
        on_progress=lambda c, t, p: seen.append((c, t, p)),
    )
    assert result.output_video.is_file()
    assert result.output_video.stat().st_size > 1024
    assert len(seen) >= 2
