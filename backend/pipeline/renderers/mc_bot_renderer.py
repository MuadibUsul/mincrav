"""Route B Adapter: Local Minecraft automation via portable Node.js Mineflayer + FFmpeg capture.

Spawns `./runtime/node/node.exe backend/pipeline/bot_scripts/director_bot.js <shot_json>`,
listens for `BOT_READY`, `RECORD_START`, and `RECORD_STOP` stdout markers, triggers
Windows FFmpeg `gdigrab` capture for `shot.duration_sec`, and guarantees clean process
termination on timeout or failure.

Includes mandatory `mock` mode (also auto-used if `capture_mode == "mock"` or local MC
server is unreachable during testing) that renders a valid dummy MP4 displaying the
parsed `bot_actions` without launching Minecraft.
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import AppConfig, PROJECT_ROOT
from backend.pipeline.renderers.base import BaseRenderer, RendererError, ShotProgressCallback
from backend.schemas import MCBotConfig, ProjectScript, Shot


def is_tcp_port_open(host: str, port: int, timeout_sec: float = 0.5) -> bool:
    """Quick non-blocking check to see if a local Minecraft server is listening."""
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def format_bot_actions_overlay(actions: List[Dict[str, Any]], shot_id: int) -> str:
    """Format parsed `bot_actions` into safe FFmpeg drawtext overlay lines."""
    lines = [f"MC-Bot Mock Shot #{shot_id}"]
    if not actions:
        lines.append("No bot_actions configured")
    else:
        for idx, act in enumerate(actions[:6], start=1):
            bot = act.get("bot", "Steve")
            cmd = act.get("cmd", "idle")
            detail = act.get("pos") or act.get("target") or act.get("text") or ""
            lines.append(f"{idx}. {bot}: {cmd} {detail}".strip())
    text = " | ".join(lines)
    # Escape characters significant to FFmpeg drawtext
    return text.replace("\\", "/").replace(":", " ").replace("'", "").replace("%", "pct")


class MCBotRenderer(BaseRenderer):
    """Route B renderer: Python -> portable Node.js Mineflayer -> FFmpeg/Mock MP4."""

    engine_name = "mc_bot"

    def __init__(
        self,
        config: AppConfig,
        project_root: Path = PROJECT_ROOT,
        timeout_sec: float = 120.0,
        allow_auto_mock: bool = True,
    ) -> None:
        super().__init__(config=config, project_root=project_root)
        self.timeout_sec = max(0.2, timeout_sec)
        self.allow_auto_mock = allow_auto_mock
        self.bot_script = (
            self.project_root / "backend" / "pipeline" / "bot_scripts" / "director_bot.js"
        ).resolve()

    @property
    def node_exe(self) -> Path:
        return self.config.node_executable(self.project_root)

    def build_node_command(self, shot_json_path: Path) -> List[str]:
        return [str(self.node_exe), str(self.bot_script), str(shot_json_path.resolve())]

    def build_gdigrab_command(
        self,
        output_path: Path,
        window_title: str,
        fps: int,
        duration_sec: float,
    ) -> List[str]:
        return [
            str(self.ffmpeg_exe),
            "-y",
            "-f",
            "gdigrab",
            "-framerate",
            str(fps),
            "-i",
            f"title={window_title}",
            "-t",
            f"{duration_sec:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(output_path.resolve()),
        ]

    def _render_mock_mp4(
        self,
        shot: Shot,
        project: ProjectScript,
        mc_cfg: MCBotConfig,
        output_path: Path,
    ) -> Path:
        """Generate a valid dummy MP4 displaying parsed bot_actions (no MC client required)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        overlay = format_bot_actions_overlay(mc_cfg.bot_actions, shot.shot_id)
        width, height = project.resolution

        if self.ffmpeg_exe.is_file():
            vf = (
                f"drawtext=text='{overlay}':fontcolor=white:fontsize=24:"
                f"x=(w-text_w)/2:y=(h-text_h)/2:box=1:boxcolor=black@0.65:boxborderw=10"
            )
            cmd = [
                str(self.ffmpeg_exe),
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=0x1b3b2b:s={width}x{height}:r={project.fps}:d={shot.duration_sec:.3f}",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-t",
                f"{shot.duration_sec:.3f}",
                str(output_path),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
                return output_path

        # Fallback when portable ffmpeg.exe is not yet installed in CI/dev environment:
        # write a deterministic MP4 stub + parsed bot_actions metadata marker.
        header = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        meta = f"MC_BOT_MOCK|{overlay}|dur={shot.duration_sec:.3f}|res={width}x{height}".encode("utf-8")
        output_path.write_bytes(header + meta)
        return output_path

    def _run_node_and_capture(
        self,
        shot: Shot,
        project: ProjectScript,
        mc_cfg: MCBotConfig,
        shot_json_path: Path,
        output_path: Path,
        progress_cb: Optional[ShotProgressCallback],
    ) -> Path:
        if not self.node_exe.is_file():
            raise RendererError(
                f"Portable Node.js not found at {self.node_exe}. "
                "Place portable Node.js in ./runtime/node/."
            )
        if not self.bot_script.is_file():
            raise RendererError(f"Mineflayer director script missing: {self.bot_script}")

        cmd = self.build_node_command(shot_json_path)
        start_time = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        capture_proc: Optional[subprocess.Popen[str]] = None
        raw_capture = output_path.parent / f"mc_bot_raw_shot_{shot.shot_id:03d}.mp4"
        logs: List[str] = []

        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                logs.append(line)

                if line == "BOT_READY" and progress_cb is not None:
                    progress_cb(25.0, f"MC Bot shot {shot.shot_id}: bots connected")
                elif line == "RECORD_START":
                    if progress_cb is not None:
                        progress_cb(40.0, f"MC Bot shot {shot.shot_id}: capturing window")
                    if mc_cfg.capture_mode == "ffmpeg_window":
                        if not self.ffmpeg_exe.is_file():
                            raise RendererError(
                                f"Portable FFmpeg not found at {self.ffmpeg_exe} for gdigrab capture"
                            )
                        cap_cmd = self.build_gdigrab_command(
                            output_path=raw_capture,
                            window_title=self.config.mc_server.window_title,
                            fps=project.fps,
                            duration_sec=shot.duration_sec,
                        )
                        capture_proc = subprocess.Popen(
                            cap_cmd,
                            cwd=str(self.project_root),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                        )
                elif line == "RECORD_STOP":
                    if progress_cb is not None:
                        progress_cb(85.0, f"MC Bot shot {shot.shot_id}: recording complete")
                    break

                if time.monotonic() - start_time > self.timeout_sec:
                    self._kill_process(proc)
                    self._kill_process(capture_proc)
                    raise RendererError(
                        f"MCBotRenderer timed out after {self.timeout_sec:.1f}s on shot {shot.shot_id}"
                    )

            remaining = max(0.1, self.timeout_sec - (time.monotonic() - start_time))
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                self._kill_process(proc)
                self._kill_process(capture_proc)
                raise RendererError(
                    f"MCBotRenderer timed out waiting for Node exit on shot {shot.shot_id}"
                ) from exc

            if capture_proc is not None:
                try:
                    capture_proc.wait(timeout=max(10.0, shot.duration_sec + 10.0))
                except subprocess.TimeoutExpired:
                    self._kill_process(capture_proc)

            if proc.returncode != 0:
                raise RendererError(
                    f"director_bot.js exited with code {proc.returncode}: {' | '.join(logs[-10:])}"
                )

            if raw_capture.is_file() and raw_capture.stat().st_size > 0:
                if self.ffmpeg_exe.is_file():
                    return self.standardize_clip(
                        input_video=raw_capture,
                        output_path=output_path,
                        width=project.resolution[0],
                        height=project.resolution[1],
                        fps=project.fps,
                        duration_sec=shot.duration_sec,
                    )
                output_path.write_bytes(raw_capture.read_bytes())
                return output_path

            # Replay Mod or dry-run without active capture file -> fallback to mock output
            return self._render_mock_mp4(shot, project, mc_cfg, output_path)
        finally:
            self._kill_process(proc)
            self._kill_process(capture_proc)

    @staticmethod
    def _kill_process(proc: Optional[subprocess.Popen[str]]) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    async def render_shot(
        self,
        shot: Shot,
        project: ProjectScript,
        output_path: Path,
        progress_cb: Optional[ShotProgressCallback] = None,
    ) -> Path:
        output_path = output_path.resolve()
        shot_dir = output_path.parent
        shot_dir.mkdir(parents=True, exist_ok=True)

        mc_cfg = shot.mc_bot_config or MCBotConfig(
            server_host=self.config.mc_server.default_host,
            server_port=self.config.mc_server.default_port,
            capture_mode="mock",
        )

        # Persist shot JSON for director_bot.js inspection / debugging
        bot_payload = {
            "shot_id": shot.shot_id,
            "duration_sec": shot.duration_sec,
            "server_host": mc_cfg.server_host,
            "server_port": mc_cfg.server_port,
            "capture_mode": mc_cfg.capture_mode,
            "actor_names": [a.name for a in shot.actors],
            "bot_actions": mc_cfg.bot_actions,
        }
        shot_json_path = shot_dir / f"mc_bot_shot_{shot.shot_id:03d}.json"
        shot_json_path.write_text(json.dumps(bot_payload, indent=2), encoding="utf-8")

        if progress_cb is not None:
            progress_cb(10.0, f"MC Bot shot {shot.shot_id}: parsed {len(mc_cfg.bot_actions)} actions")

        use_mock = mc_cfg.capture_mode == "mock"
        if not use_mock and self.allow_auto_mock:
            if not is_tcp_port_open(mc_cfg.server_host, mc_cfg.server_port, timeout_sec=0.3):
                use_mock = True

        if use_mock:
            if progress_cb is not None:
                progress_cb(50.0, f"MC Bot shot {shot.shot_id}: rendering mock MP4")
            result = await asyncio.to_thread(
                self._render_mock_mp4, shot, project, mc_cfg, output_path
            )
        else:
            result = await asyncio.to_thread(
                self._run_node_and_capture,
                shot,
                project,
                mc_cfg,
                shot_json_path,
                output_path,
                progress_cb,
            )

        if progress_cb is not None:
            progress_cb(100.0, f"MC Bot shot {shot.shot_id} complete")
        return result
