"""Abstract BaseRenderer interface and shared FFmpeg clip standardization helpers.

Every render engine adapter (Route A: AI Video, Route B: MC Bot, Route C: Blender)
implements `BaseRenderer.render_shot(...)` and outputs a standardized `.mp4` matching
`project.resolution`, `project.fps`, `yuv420p`, and exact `shot.duration_sec`.
"""

from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Optional

from backend.config import AppConfig, PROJECT_ROOT
from backend.schemas import ProjectScript, Shot

ShotProgressCallback = Callable[[float, str], None]


class RendererError(RuntimeError):
    """Raised when a pluggable render engine adapter fails to render a shot."""


class BaseRenderer(ABC):
    """Unified adapter interface for all MC-AutoStudio V2.0 shot render engines."""

    engine_name: str = "base"

    def __init__(self, config: AppConfig, project_root: Path = PROJECT_ROOT) -> None:
        self.config = config
        self.project_root = project_root.resolve()

    @property
    def ffmpeg_exe(self) -> Path:
        return self.config.ffmpeg_executable(self.project_root)

    @abstractmethod
    async def render_shot(
        self,
        shot: Shot,
        project: ProjectScript,
        output_path: Path,
        progress_cb: Optional[ShotProgressCallback] = None,
    ) -> Path:
        """Render a single `shot` into a standardized `.mp4` at `output_path`."""

    def standardize_clip(
        self,
        input_video: Path,
        output_path: Path,
        width: int,
        height: int,
        fps: int,
        duration_sec: float,
    ) -> Path:
        """Normalize resolution, FPS, pixel format, and exact duration via portable FFmpeg.

        Pads the last frame if shorter than `duration_sec` or trims if longer so
        downstream multi-shot audio synchronization never drifts.
        """
        if not self.ffmpeg_exe.is_file():
            raise RendererError(
                f"Portable FFmpeg not found at {self.ffmpeg_exe}; cannot standardize clip."
            )

        output_path = output_path.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
            f"fps={fps},"
            f"tpad=stop_mode=clone:stop_duration={max(0.1, duration_sec):.3f},"
            f"trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS"
        )
        cmd = [
            str(self.ffmpeg_exe),
            "-y",
            "-i",
            str(input_video.resolve()),
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-t",
            f"{duration_sec:.3f}",
            str(output_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )
        if proc.returncode != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
            raise RendererError(
                f"FFmpeg clip standardization failed (code {proc.returncode}): {proc.stderr[-800:]}"
            )
        return output_path
