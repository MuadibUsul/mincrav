"""Google Flow (`ffroliva/gflow-cli`) Adapter for Nano Banana Image & Veo 3.1 / Omni Video.

Integrates Google Flow's included Google AI Pro/Ultra benefits cleanly as an optional
`i2v_enhance.provider: "google_flow"` backend alongside Volcengine Ark:
- **Images (0 Flow credits, daily quota)**: Nano Banana Pro / Nano Banana 2.1 / Imagen 4
  for locked 2D anime character reference sheets & composition-guided shot keyframes.
- **Video (Flow credits)**: Veo 3.1 (Lite / Fast / Quality) and Omni Flash (up to 15s &
  up to 7 reference images for rock-solid character consistency!).
- **Built-in Account Safety Guard**: Enforces strict serial execution (`threading.Lock`),
  configurable minimum pacing delay (`min_interval_sec`, default 12s), and per-run shot cap
  (`max_shots_per_run`, default 8) to respect Google account safety guidelines!
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from backend.config import PROJECT_ROOT
from backend.render_cloud.volcengine_ark_i2v import (
    _aspect_ratio_str,
    conform_video_to_shot_frames,
)

DEFAULT_GFLOW_VIDEO_MODEL = "omni-1.2-flash"
DEFAULT_GFLOW_IMAGE_MODEL = "nano-pro"

_VIDEO_MODEL_ALIASES: Dict[str, str] = {
    "veo-3.1-fast": "omni-1.2-flash",
    "veo-3.1-lite": "veo-lite",
    "veo-3.1-quality": "veo-quality",
    "veo-3.1-generate-preview": "omni-1.2-flash",
    "veo-3.1-fast-generate-preview": "omni-1.2-flash",
    "omni-1.2": "omni-1.2-flash",
}
_IMAGE_MODEL_ALIASES: Dict[str, str] = {
    "nano-banana-pro": "nano-pro",
    "nano-banana-2.1": "nano-2.1",
    "nano-banana-2": "nano2",
    "imagen-4": "imagen4",
}


def _discover_gflow_binary(explicit_bin: str = "") -> str:
    if explicit_bin and Path(explicit_bin).is_file():
        return str(Path(explicit_bin).resolve())
    found = shutil.which("gflow")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "gflow.exe",
        Path.home() / ".local" / "bin" / "gflow",
    ):
        if cand.is_file():
            return str(cand.resolve())
    return ""


@dataclass
class GFlowStatus:
    installed: bool
    binary: str
    install_hint: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GFlowShotResult:
    model: str
    raw_video_mp4: str
    conformed_mp4: str
    keyframe_png: Optional[str] = None
    frame_count: int = 0
    elapsed_sec: float = 0.0


def probe_gflow_status(explicit_bin: str = "") -> GFlowStatus:
    """Check whether `gflow` (`gflow-cli`) is installed on PATH, ~/.local/bin, or explicit location."""
    found = _discover_gflow_binary(explicit_bin)
    if found:
        return GFlowStatus(installed=True, binary=found, install_hint="")
    return GFlowStatus(
        installed=False,
        binary="",
        install_hint="uv tool install gflow-cli  # then sign in once via: gflow auth login --browser chrome",
    )


class GoogleFlowCLIAdapter:
    """Rate-limited, serial-safe wrapper around `ffroliva/gflow-cli` (`gflow --json`)."""

    _serial_lock = threading.Lock()
    _last_call_ts: float = 0.0

    def __init__(
        self,
        *,
        gflow_bin: str = "",
        project_id: str = "",
        project_root: Path = PROJECT_ROOT,
        min_interval_sec: float = 12.0,
        max_shots_per_run: int = 8,
        timeout_sec: float = 420.0,
        runner: Optional[Callable[..., Any]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.gflow_bin = _discover_gflow_binary(gflow_bin.strip()) or (gflow_bin.strip() or "gflow")
        self.project_id = project_id.strip()
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_shots_per_run = max(1, int(max_shots_per_run))
        self.timeout_sec = float(timeout_sec)
        self._runner = runner or subprocess.run
        self._sleep = sleep_fn or time.sleep
        self._shots_this_run = 0

    @property
    def is_available(self) -> bool:
        return Path(self.gflow_bin).is_file() or shutil.which(self.gflow_bin) is not None

    def _pace_call(self) -> None:
        now = time.monotonic()
        if GoogleFlowCLIAdapter._last_call_ts > 0.0:
            gap = now - GoogleFlowCLIAdapter._last_call_ts
            if gap < self.min_interval_sec:
                self._sleep(self.min_interval_sec - gap)
        GoogleFlowCLIAdapter._last_call_ts = time.monotonic()

    def _exec_gflow_json(self, args: Sequence[str]) -> Dict[str, Any]:
        with GoogleFlowCLIAdapter._serial_lock:
            self._pace_call()
            cmd = [self.gflow_bin, *list(args), "--json"]
            proc = self._runner(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                check=False,
            )
        rc = int(getattr(proc, "returncode", 1))
        stdout = str(getattr(proc, "stdout", "") or "").strip()
        stderr = str(getattr(proc, "stderr", "") or "").strip()
        if rc != 0:
            raise RuntimeError(f"gflow-cli failed (exit {rc}): {stderr[-500:] or stdout[-500:]}")
        if not stdout:
            return {"status": "ok"}
        try:
            # Take last valid JSON object line if tool printed progress lines before final JSON
            for line in reversed(stdout.splitlines()):
                line_s = line.strip()
                if line_s.startswith("{") and line_s.endswith("}"):
                    return dict(json.loads(line_s))
            return dict(json.loads(stdout))
        except json.JSONDecodeError:
            return {"status": "ok", "raw_stdout": stdout[-600:]}

    def generate_image(
        self,
        *,
        prompt: str,
        out_png: Path,
        model: str = DEFAULT_GFLOW_IMAGE_MODEL,
        aspect: str = "16:9",
        reference_images: Optional[Sequence[Path]] = None,
    ) -> Path:
        """Generate a 0-credit Google Flow image (Nano Banana Pro / 2.1) with optional `--ref` images."""
        out_png = out_png.resolve()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        eff_model = _IMAGE_MODEL_ALIASES.get(model, model)
        valid_refs = [Path(r).resolve() for r in (reference_images or ()) if r and Path(r).is_file()]
        subcmd = "i2i" if valid_refs else "t2i"
        args: List[str] = [
            "image",
            subcmd,
            prompt,
            "--model",
            eff_model,
            "--aspect",
            aspect,
            "--count",
            "1",
            "--out-file",
            str(out_png),
        ]
        for ref in valid_refs:
            args.extend(["--ref", str(ref)])
        if self.project_id:
            args.extend(["--project", self.project_id])
        res = self._exec_gflow_json(args)
        if not out_png.is_file():
            cand = str(res.get("output_path") or res.get("out_file") or res.get("file") or res.get("path") or "")
            if cand and Path(cand).is_file():
                out_png.write_bytes(Path(cand).read_bytes())
        if not out_png.is_file():
            raise RuntimeError(f"gflow image {subcmd} did not produce {out_png}: {res}")
        return out_png

    def generate_video_shot(
        self,
        *,
        prompt: str,
        out_dir: Path,
        frames_dir: Path,
        clip_out: Path,
        ffmpeg_exe: Path,
        target_width: int,
        target_height: int,
        target_fps: int,
        target_frame_count: int,
        first_frame_png: Optional[Path] = None,
        last_frame_png: Optional[Path] = None,
        character_ref_image: Optional[Path] = None,
        stylize_prompt: Optional[str] = None,
        mode: str = "seedream_stylize_to_i2v",
        model: str = DEFAULT_GFLOW_VIDEO_MODEL,
        image_model: str = DEFAULT_GFLOW_IMAGE_MODEL,
        transition_in: str = "cut",
    ) -> GFlowShotResult:
        """Generate a Veo 3.1 / Omni Flash anime shot via `gflow-cli` and conform via FFmpeg."""
        if self._shots_this_run >= self.max_shots_per_run:
            raise RuntimeError(
                f"Google Flow safety cap reached ({self.max_shots_per_run} shots/run). "
                "Raise config.render_cluster.gflow_max_shots_per_run intentionally if needed."
            )
        self._shots_this_run += 1
        t0 = time.monotonic()

        out_dir = out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        aspect = _aspect_ratio_str(target_width, target_height)

        active_first = first_frame_png
        stylized_png: Optional[Path] = None
        if mode == "seedream_stylize_to_i2v":
            stylized_png = out_dir / "gflow_keyframe.png"
            refs: List[Path] = []
            if character_ref_image and character_ref_image.is_file():
                refs.append(character_ref_image)
            if first_frame_png and first_frame_png.is_file():
                refs.append(first_frame_png)
            active_first = self.generate_image(
                prompt=(stylize_prompt or prompt),
                out_png=stylized_png,
                model=image_model,
                aspect=aspect,
                reference_images=refs,
            )

        raw_mp4 = out_dir / "gflow_raw.mp4"
        eff_vid_model = _VIDEO_MODEL_ALIASES.get(model, model)
        proj_args: List[str] = ["--project", self.project_id] if self.project_id else []
        dur_sec = max(3, min(10 if last_frame_png else 15, int(round(target_frame_count / float(max(1, target_fps))))))
        dur_args: List[str] = ["--duration", str(dur_sec)] if eff_vid_model.startswith("omni-") else []
        if active_first and active_first.is_file():
            args: List[str] = [
                "video",
                "i2v",
                "--initial-frame",
                str(active_first.resolve()),
                "--model",
                eff_vid_model,
                *dur_args,
                "--aspect",
                aspect,
                "--count",
                "1",
                "--out-file",
                str(raw_mp4),
                *proj_args,
            ]
            if last_frame_png and last_frame_png.is_file():
                args.extend(["--end-frame", str(last_frame_png.resolve())])
            args.append(prompt)
        elif character_ref_image and character_ref_image.is_file():
            args = [
                "video",
                "r2v",
                "--ref",
                str(character_ref_image.resolve()),
                "--model",
                eff_vid_model,
                "--aspect",
                aspect,
                "--count",
                "1",
                "--out-file",
                str(raw_mp4),
                *proj_args,
                prompt,
            ]
        else:
            args = [
                "video",
                "t2v",
                "--model",
                eff_vid_model,
                "--aspect",
                aspect,
                "--count",
                "1",
                "--out-file",
                str(raw_mp4),
                *proj_args,
                prompt,
            ]

        res = self._exec_gflow_json(args)
        if not raw_mp4.is_file():
            cand = str(res.get("output_path") or res.get("out_file") or res.get("video_path") or res.get("file") or "")
            if cand and Path(cand).is_file():
                raw_mp4.write_bytes(Path(cand).read_bytes())
        if not raw_mp4.is_file():
            raise RuntimeError(f"gflow video generation did not produce {raw_mp4}: {res}")

        extracted = conform_video_to_shot_frames(
            ffmpeg_exe=ffmpeg_exe,
            raw_mp4=raw_mp4,
            frames_dir=frames_dir,
            clip_out=clip_out,
            width=target_width,
            height=target_height,
            fps=target_fps,
            frame_count=target_frame_count,
            transition_in=transition_in,
        )
        return GFlowShotResult(
            model=model,
            raw_video_mp4=str(raw_mp4),
            conformed_mp4=str(clip_out),
            keyframe_png=str(stylized_png) if stylized_png else None,
            frame_count=extracted,
            elapsed_sec=round(time.monotonic() - t0, 3),
        )
