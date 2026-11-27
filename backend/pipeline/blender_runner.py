"""Headless portable Blender subprocess wrapper with progress parsing & crash recovery.

Invokes ONLY the project-local portable Blender executable (`./runtime/blender/blender.exe`),
parses real-time `PROGRESS: <current>/<total>` lines from stdout, enforces timeouts,
and retries transient crashes cleanly.
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from backend.config import AppConfig, PROJECT_ROOT
from backend.schemas import ProjectScript

PROGRESS_PATTERN = re.compile(r"PROGRESS:\s*(\d+)\s*/\s*(\d+)")
RENDER_COMPLETE_PATTERN = re.compile(r"RENDER_COMPLETE:\s*(.+)")

ProgressCallback = Callable[[int, int, float], None]


class BlenderRenderError(RuntimeError):
    """Raised when headless Blender fails or times out after retries."""

    def __init__(self, message: str, returncode: Optional[int] = None, logs: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.logs = logs or []


@dataclass
class BlenderRenderResult:
    """Outcome metadata from a headless Blender render job."""

    output_video: Path
    total_frames: int
    rendered_frames: int
    elapsed_sec: float
    attempts: int
    logs: List[str] = field(default_factory=list)


def parse_progress_line(line: str) -> Optional[tuple[int, int, float]]:
    """Parse a `PROGRESS: <current>/<total>` stdout line into (current, total, percent)."""
    match = PROGRESS_PATTERN.search(line)
    if not match:
        return None
    current = int(match.group(1))
    total = max(1, int(match.group(2)))
    percent = min(100.0, max(0.0, (current / total) * 100.0))
    return current, total, percent


class BlenderRunner:
    """Portable headless Blender 4.2+ runner with timeout, progress streaming, and retry."""

    def __init__(
        self,
        config: AppConfig,
        project_root: Path = PROJECT_ROOT,
        timeout_sec: float = 1800.0,
        max_retries: int = 1,
    ) -> None:
        self.config = config
        self.project_root = project_root.resolve()
        self.timeout_sec = timeout_sec
        self.max_retries = max(0, max_retries)
        self.render_script = (
            self.project_root / "backend" / "blender_scripts" / "render_scene.py"
        ).resolve()
        self.assets_dir = (self.project_root / "assets").resolve()

    @property
    def blender_exe(self) -> Path:
        return self.config.blender_executable(self.project_root)

    def build_command(
        self,
        script_json_path: Path,
        output_dir: Path,
        output_filename: str = "raw_video.mp4",
    ) -> List[str]:
        return [
            str(self.blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(self.render_script),
            "--",
            "--script",
            str(script_json_path.resolve()),
            "--output",
            str(output_dir.resolve()),
            "--assets",
            str(self.assets_dir),
            "--output-filename",
            output_filename,
        ]

    def render(
        self,
        script: ProjectScript,
        output_dir: Path,
        output_filename: str = "raw_video.mp4",
        on_progress: Optional[ProgressCallback] = None,
    ) -> BlenderRenderResult:
        """Persist `script` JSON and render it via headless portable Blender."""
        if not self.blender_exe.is_file():
            raise BlenderRenderError(
                f"Portable Blender executable not found at {self.blender_exe}. "
                "Place portable Blender 4.2+ LTS in ./runtime/blender/."
            )
        if not self.render_script.is_file():
            raise BlenderRenderError(f"Blender render script missing: {self.render_script}")

        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        script_json_path = output_dir / "render_script.json"
        script_json_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")

        cmd = self.build_command(
            script_json_path=script_json_path,
            output_dir=output_dir,
            output_filename=output_filename,
        )
        expected_video = output_dir / output_filename

        last_error: Optional[BlenderRenderError] = None
        total_attempts = self.max_retries + 1

        for attempt in range(1, total_attempts + 1):
            start_time = time.monotonic()
            logs: List[str] = []
            rendered_frames = 0
            total_frames = script.total_frames

            try:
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
            except OSError as exc:
                last_error = BlenderRenderError(
                    f"Failed to launch Blender (attempt {attempt}/{total_attempts}): {exc}",
                    logs=logs,
                )
                continue

            assert proc.stdout is not None
            timed_out = False

            try:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    logs.append(line)
                    if len(logs) > 500:
                        logs = logs[-500:]

                    parsed = parse_progress_line(line)
                    if parsed is not None:
                        cur, tot, pct = parsed
                        rendered_frames = cur
                        total_frames = tot
                        if on_progress is not None:
                            on_progress(cur, tot, pct)

                    if time.monotonic() - start_time > self.timeout_sec:
                        timed_out = True
                        self._terminate_process(proc)
                        break

                if not timed_out:
                    remaining = max(0.1, self.timeout_sec - (time.monotonic() - start_time))
                    try:
                        proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        self._terminate_process(proc)
            finally:
                if proc.stdout:
                    proc.stdout.close()

            elapsed = time.monotonic() - start_time

            if timed_out:
                last_error = BlenderRenderError(
                    f"Blender render timed out after {self.timeout_sec:.1f}s "
                    f"(attempt {attempt}/{total_attempts})",
                    returncode=-1,
                    logs=logs[-40:],
                )
                continue

            if proc.returncode != 0:
                last_error = BlenderRenderError(
                    f"Blender exited with code {proc.returncode} "
                    f"(attempt {attempt}/{total_attempts})",
                    returncode=proc.returncode,
                    logs=logs[-40:],
                )
                continue

            if not expected_video.is_file() or expected_video.stat().st_size == 0:
                last_error = BlenderRenderError(
                    f"Blender completed but output video is missing or empty: {expected_video}",
                    returncode=proc.returncode,
                    logs=logs[-40:],
                )
                continue

            return BlenderRenderResult(
                output_video=expected_video,
                total_frames=total_frames,
                rendered_frames=rendered_frames,
                elapsed_sec=elapsed,
                attempts=attempt,
                logs=logs[-40:],
            )

        assert last_error is not None
        raise last_error

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
