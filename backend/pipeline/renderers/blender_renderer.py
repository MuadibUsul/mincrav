"""Route C Adapter: Local headless Blender 4.2+ renderer (RTX 2060S 8GB VRAM safe)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from backend.config import AppConfig, PROJECT_ROOT
from backend.pipeline.blender_runner import BlenderRenderError, BlenderRunner
from backend.pipeline.renderers.base import BaseRenderer, RendererError, ShotProgressCallback
from backend.schemas import ProjectScript, Shot


class BlenderRenderer(BaseRenderer):
    """Wraps V1.0 `BlenderRunner` behind the V2.0 `BaseRenderer` shot-level interface."""

    engine_name = "blender"

    def __init__(
        self,
        config: AppConfig,
        project_root: Path = PROJECT_ROOT,
        runner: Optional[BlenderRunner] = None,
    ) -> None:
        super().__init__(config=config, project_root=project_root)
        self.runner = runner or BlenderRunner(config=config, project_root=self.project_root)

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

        # Build a validated 1-shot ProjectScript slice for isolated shot rendering
        single_shot = shot.model_copy(update={"shot_id": 1})
        slice_script = project.model_copy(
            update={
                "project_id": f"{project.project_id}_s{shot.shot_id}",
                "shots": [single_shot],
            }
        )

        def _on_blender_progress(cur: int, tot: int, pct: float) -> None:
            if progress_cb is not None:
                progress_cb(pct, f"Blender shot {shot.shot_id}: frame {cur}/{tot}")

        raw_name = f"blender_raw_shot_{shot.shot_id:03d}.mp4"
        try:
            result = await asyncio.to_thread(
                self.runner.render,
                slice_script,
                shot_dir,
                raw_name,
                _on_blender_progress,
            )
        except BlenderRenderError as exc:
            raise RendererError(f"BlenderRenderer failed on shot {shot.shot_id}: {exc}") from exc

        # If portable FFmpeg is present, enforce exact resolution/fps/duration standardization;
        # otherwise move/rename the Blender H.264 output directly.
        if self.ffmpeg_exe.is_file():
            self.standardize_clip(
                input_video=result.output_video,
                output_path=output_path,
                width=project.resolution[0],
                height=project.resolution[1],
                fps=project.fps,
                duration_sec=shot.duration_sec,
            )
        else:
            if result.output_video.resolve() != output_path:
                output_path.write_bytes(result.output_video.read_bytes())

        if progress_cb is not None:
            progress_cb(100.0, f"Blender shot {shot.shot_id} complete")
        return output_path
