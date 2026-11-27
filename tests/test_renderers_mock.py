"""Unit tests for all V2.0 pluggable renderers in mock/dry-run mode."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path
from typing import List, Tuple

import httpx
import pytest

from backend.config import AppConfig, PROJECT_ROOT, load_config
from backend.pipeline.renderers import (
    AIVideoRenderer,
    BlenderRenderer,
    MCBotRenderer,
    RendererError,
    RendererRegistry,
)
from backend.pipeline.renderers.ai_video_renderer import generate_placeholder_png
from backend.pipeline.renderers.mc_bot_renderer import format_bot_actions_overlay
from backend.schemas import AIVideoConfig, MCBotConfig, ProjectScript, Shot


def make_ai_project(mode: str = "i2v_api") -> ProjectScript:
    return ProjectScript.model_validate(
        {
            "project_id": "v2_ai_test",
            "title": "Neon Creeper",
            "render_preset": "fast",
            "resolution": [540, 960],
            "fps": 24,
            "scene_asset": "village_square.blend",
            "shots": [
                {
                    "shot_id": 1,
                    "engine": "ai_video",
                    "duration_sec": 2.5,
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
                        "image_prompt": "Cinematic Minecraft village at dusk, dramatic volumetric rays",
                        "motion_prompt": "slow camera push-in toward Steve",
                        "mode": mode,
                        "disable_native_audio": True,
                    },
                }
            ],
        }
    )


class TestAIVideoRenderer:
    def test_ai_video_mocked_async_polling_and_retry(self, tmp_path: Path) -> None:
        """Verify T2I -> I2V create -> transient 502 retry -> poll pending -> poll completed -> download."""
        sample_png = generate_placeholder_png("test", tmp_path / "seed.png").read_bytes()
        png_b64 = base64.b64encode(sample_png).decode("ascii")
        calls: List[Tuple[str, str]] = []
        poll_count = 0
        create_attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal poll_count, create_attempts
            calls.append((request.method, str(request.url)))

            if str(request.url).endswith("/images/generations"):
                return httpx.Response(200, json={"data": [{"b64_json": png_b64}]})

            if str(request.url).endswith("/videos/generations") and request.method == "POST":
                create_attempts += 1
                body = request.content.decode("utf-8")
                assert '"generate_audio": false' in body or '"generate_audio":false' in body
                if create_attempts == 1:
                    return httpx.Response(502, text="Transient gateway error")
                return httpx.Response(200, json={"id": "task_xyz_123", "status": "queued"})

            if str(request.url).endswith("/videos/generations/task_xyz_123"):
                poll_count += 1
                if poll_count == 1:
                    return httpx.Response(200, json={"id": "task_xyz_123", "status": "processing"})
                return httpx.Response(
                    200,
                    json={
                        "id": "task_xyz_123",
                        "status": "completed",
                        "video_url": "https://cdn.example.test/out.mp4",
                    },
                )

            if str(request.url) == "https://cdn.example.test/out.mp4":
                return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42MOCK_I2V_VIDEO")

            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        cfg = AppConfig.model_validate(
            {
                "i2v": {
                    "t2i_api_base": "https://api.example.test/v1",
                    "t2i_api_key": "test-t2i-key",
                    "i2v_api_base": "https://api.example.test/v1",
                    "i2v_api_key": "test-i2v-key",
                    "i2v_model": "kling-v1.6",
                }
            }
        )
        renderer = AIVideoRenderer(
            config=cfg,
            project_root=tmp_path,
            max_retries=2,
            base_backoff_sec=0.0,
            poll_interval_sec=0.0,
            client_factory=lambda: httpx.AsyncClient(transport=transport),
        )
        project = make_ai_project(mode="i2v_api")
        progress_log: List[Tuple[float, str]] = []

        out_path = asyncio.run(
            renderer.render_shot(
                shot=project.shots[0],
                project=project,
                output_path=tmp_path / "shot_1.mp4",
                progress_cb=lambda pct, msg: progress_log.append((pct, msg)),
            )
        )

        assert out_path.is_file()
        assert b"MOCK_I2V_VIDEO" in out_path.read_bytes()
        assert create_attempts == 2  # Retried once on 502
        assert poll_count == 2       # Polled processing -> completed
        assert progress_log[-1][0] == 100.0

    def test_ai_video_ken_burns_fallback_command_and_mock_ffmpeg(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify zero-cost Ken Burns fallback builds zoompan filter with exact resolution/duration."""
        ffmpeg_dir = tmp_path / "runtime" / "ffmpeg"
        ffmpeg_dir.mkdir(parents=True)
        (ffmpeg_dir / "ffmpeg.exe").write_bytes(b"FAKE_FFMPEG")

        captured_cmd: List[str] = []

        def fake_run(cmd, **kwargs):
            captured_cmd.extend(cmd)
            Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42KEN_BURNS_MP4")

            class _Proc:
                returncode = 0
                stderr = ""
                stdout = ""

            return _Proc()

        monkeypatch.setattr("backend.pipeline.renderers.ai_video_renderer.subprocess.run", fake_run)

        cfg = AppConfig()  # No I2V API key -> automatic Ken Burns fallback
        renderer = RendererRegistry.get("ai_video", config=cfg, project_root=tmp_path)
        assert isinstance(renderer, AIVideoRenderer)

        project = make_ai_project(mode="ken_burns_static")
        out_path = asyncio.run(
            renderer.render_shot(
                shot=project.shots[0],
                project=project,
                output_path=tmp_path / "out" / "shot_kb.mp4",
            )
        )

        assert out_path.is_file()
        assert b"KEN_BURNS_MP4" in out_path.read_bytes()
        joined = " ".join(captured_cmd)
        assert "zoompan=" in joined
        assert "s=540x960:fps=24" in joined
        assert "-t 2.500" in joined

    @pytest.mark.skipif(
        not load_config(root=PROJECT_ROOT).ffmpeg_executable(PROJECT_ROOT).is_file(),
        reason="Portable FFmpeg not installed in ./runtime/ffmpeg/ffmpeg.exe",
    )
    def test_ai_video_live_ffmpeg_ken_burns(self, tmp_path: Path) -> None:
        cfg = load_config(root=PROJECT_ROOT)
        cfg.i2v.t2i_api_key = ""
        cfg.llm.api_key = ""
        renderer = AIVideoRenderer(config=cfg, project_root=PROJECT_ROOT)
        project = make_ai_project(mode="ken_burns_static")
        out = asyncio.run(
            renderer.render_shot(project.shots[0], project, tmp_path / "live_kb.mp4")
        )
        assert out.is_file() and out.stat().st_size > 1024


def make_mc_bot_project(capture_mode: str = "mock") -> ProjectScript:
    return ProjectScript.model_validate(
        {
            "project_id": "v2_mc_bot_test",
            "title": "Mineflayer Bot Choreography",
            "render_preset": "fast",
            "resolution": [540, 960],
            "fps": 30,
            "scene_asset": "village_square.blend",
            "shots": [
                {
                    "shot_id": 1,
                    "engine": "mc_bot",
                    "duration_sec": 2.0,
                    "camera": {"preset": "wide", "target_char": "Steve"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "grid_pos": [10, 64, 5],
                            "facing": "N",
                            "action": "walk",
                        }
                    ],
                    "mc_bot_config": {
                        "server_host": "127.0.0.1",
                        "server_port": 25565,
                        "capture_mode": capture_mode,
                        "bot_actions": [
                            {"bot": "Steve", "cmd": "walk_to", "pos": [10, 64, 5]},
                            {"bot": "Steve", "cmd": "look_at", "target": "Villager_1"},
                        ],
                    },
                }
            ],
        }
    )


class TestMCBotRenderer:
    def test_mc_bot_mock_mode_writes_shot_json_and_dummy_mp4(self, tmp_path: Path) -> None:
        cfg = AppConfig()
        renderer = RendererRegistry.get("mc_bot", config=cfg, project_root=tmp_path)
        assert isinstance(renderer, MCBotRenderer)

        project = make_mc_bot_project(capture_mode="mock")
        events: List[Tuple[float, str]] = []
        out_path = asyncio.run(
            renderer.render_shot(
                shot=project.shots[0],
                project=project,
                output_path=tmp_path / "out" / "shot_bot.mp4",
                progress_cb=lambda p, m: events.append((p, m)),
            )
        )

        assert out_path.is_file()
        assert b"ftypmp42" in out_path.read_bytes()
        assert events[-1][0] == 100.0

        # Shot JSON persisted for director_bot.js
        bot_json = tmp_path / "out" / "mc_bot_shot_001.json"
        assert bot_json.is_file()
        parsed = json.loads(bot_json.read_text(encoding="utf-8"))
        assert len(parsed["bot_actions"]) == 2
        assert parsed["bot_actions"][0]["cmd"] == "walk_to"

    def test_mc_bot_overlay_formatting_and_bot_scripts_exist(self) -> None:
        text = format_bot_actions_overlay(
            [{"bot": "Steve", "cmd": "walk_to", "pos": [10, 64, 5]}], shot_id=2
        )
        assert "Shot #2" in text
        assert "walk_to" in text

        bot_dir = PROJECT_ROOT / "backend" / "pipeline" / "bot_scripts"
        assert (bot_dir / "package.json").is_file()
        assert (bot_dir / "director_bot.js").is_file()
        pkg = json.loads((bot_dir / "package.json").read_text(encoding="utf-8"))
        assert "mineflayer" in pkg["dependencies"]
        assert "mineflayer-pathfinder" in pkg["dependencies"]

    def test_mc_bot_subprocess_timeout_kills_hung_node(self, tmp_path: Path) -> None:
        node_dir = tmp_path / "runtime" / "node"
        node_dir.mkdir(parents=True)
        bot_dir = tmp_path / "backend" / "pipeline" / "bot_scripts"
        bot_dir.mkdir(parents=True)
        (bot_dir / "director_bot.js").write_text("// stub", encoding="utf-8")

        hang_py = tmp_path / "hang_node.py"
        hang_py.write_text(
            "import time\nfor i in range(20):\n    print('BOT_READY', flush=True)\n    time.sleep(0.2)\n",
            encoding="utf-8",
        )
        fake_node = node_dir / "fake_node.cmd"
        fake_node.write_text(f'@echo off\r\n"{sys.executable}" "{hang_py}" %*\r\n', encoding="utf-8")

        cfg = AppConfig.model_validate({"paths": {"node": "./runtime/node/fake_node.cmd"}})
        renderer = MCBotRenderer(
            config=cfg,
            project_root=tmp_path,
            timeout_sec=0.5,
            allow_auto_mock=False,
        )
        project = make_mc_bot_project(capture_mode="replay_mod")
        with pytest.raises(RendererError, match="timed out"):
            asyncio.run(renderer.render_shot(project.shots[0], project, tmp_path / "out" / "hang.mp4"))

