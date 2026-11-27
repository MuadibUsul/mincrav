"""Portable FFmpeg video/audio/SFX/ASS-subtitle compositor for MC-AutoStudio.

Strictly invokes `./runtime/ffmpeg/ffmpeg.exe` (zero reliance on global PATH).
Muxes headless Blender raw video with timed per-shot dialogue WAVs, timed SFX
cues from `assets/sfx/`, and styled Minecraft pixel ASS subtitles.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from backend.config import AppConfig, PROJECT_ROOT
from backend.pipeline.asset_packs import AssetPackRegistry
from backend.schemas import ProjectScript


class CompositorError(RuntimeError):
    """Raised when portable FFmpeg is missing or fails to composite final MP4."""

    def __init__(self, message: str, returncode: Optional[int] = None, stderr: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


@dataclass
class CompositorResult:
    output_mp4: Path
    command: List[str]
    warnings: List[str] = field(default_factory=list)


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a Windows or POSIX path for FFmpeg libass filter arguments."""
    posix = path.resolve().as_posix()
    # Escape drive colon `C:/...` -> `C\:/...` and single quotes
    posix = posix.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    return posix


class VideoCompositor:
    """Composites raw Blender video, dialogue audio, SFX, and ASS subtitles via portable FFmpeg."""

    def __init__(
        self,
        config: AppConfig,
        project_root: Path = PROJECT_ROOT,
        timeout_sec: float = 600.0,
    ) -> None:
        self.config = config
        self.project_root = project_root.resolve()
        self.timeout_sec = timeout_sec

    @property
    def ffmpeg_exe(self) -> Path:
        return self.config.ffmpeg_executable(self.project_root)

    @property
    def sfx_dir(self) -> Path:
        return (self.project_root / "assets" / "sfx").resolve()

    @property
    def fonts_dir(self) -> Path:
        return (self.project_root / "assets" / "fonts").resolve()

    def build_command(
        self,
        script: ProjectScript,
        raw_video_path: Path,
        output_mp4_path: Path,
        ass_subtitle_path: Optional[Path] = None,
    ) -> Tuple[List[str], List[str]]:
        """Build the complete FFmpeg CLI command and return `(cmd, warnings)`."""
        warnings: List[str] = []
        pack = AssetPackRegistry(self.project_root).get_pack(script.asset_pack)
        cmd: List[str] = [str(self.ffmpeg_exe), "-y", "-i", str(raw_video_path.resolve())]

        audio_inputs: List[Tuple[int, int, float, bool]] = []  # (input_idx, delay_ms, volume, is_bgm)
        next_idx = 1
        cursor_sec = 0.0

        # Optional looping background music (pack bgm/ -> assets/bgm/ -> assets/sfx/)
        if script.bgm_asset:
            bgm_path = (
                pack.resolve_file("bgm", script.bgm_asset)
                or pack.resolve_file("sfx", script.bgm_asset)
            )
            if bgm_path is not None:
                cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
                audio_inputs.append((next_idx, 0, script.bgm_volume, True))
                next_idx += 1
            else:
                warnings.append(f"Missing BGM asset: {script.bgm_asset}")

        for shot in script.shots:
            shot_start_ms = max(0, int(round(cursor_sec * 1000.0)))

            # Dialogue audio input
            if shot.dialogue and shot.dialogue.audio_path:
                audio_p = Path(shot.dialogue.audio_path)
                if not audio_p.is_absolute():
                    audio_p = (self.project_root / audio_p).resolve()
                if audio_p.is_file():
                    cmd.extend(["-i", str(audio_p)])
                    audio_inputs.append((next_idx, shot_start_ms, 1.0, False))
                    next_idx += 1
                else:
                    warnings.append(f"Missing dialogue audio for shot {shot.shot_id}: {audio_p}")

            # SFX inputs (pack sfx/ first, then shared assets/sfx/)
            for sfx in shot.sfx:
                sfx_path = pack.resolve_file("sfx", sfx.name)
                if sfx_path is not None:
                    delay_ms = max(0, int(round((cursor_sec + sfx.offset_sec) * 1000.0)))
                    cmd.extend(["-i", str(sfx_path)])
                    audio_inputs.append((next_idx, delay_ms, sfx.volume, False))
                    next_idx += 1
                else:
                    warnings.append(f"Missing SFX asset for shot {shot.shot_id}: {sfx.name}")

            cursor_sec += shot.duration_sec

        filter_parts: List[str] = []

        # Video filter chain: burn ASS subtitles if provided and non-empty
        video_map = "0:v"
        fonts_dir = pack.resolve_fonts_dir()
        if ass_subtitle_path is not None and ass_subtitle_path.is_file():
            escaped_ass = escape_ffmpeg_filter_path(ass_subtitle_path)
            if fonts_dir is not None:
                escaped_fonts = escape_ffmpeg_filter_path(fonts_dir)
                filter_parts.append(f"[0:v]ass='{escaped_ass}':fontsdir='{escaped_fonts}'[vout]")
            else:
                filter_parts.append(f"[0:v]ass='{escaped_ass}'[vout]")
            video_map = "[vout]"

        # Audio filter chain
        total_dur = max(0.5, script.total_duration_sec)
        if audio_inputs:
            mix_labels: List[str] = []
            for idx, (input_idx, delay_ms, volume, is_bgm) in enumerate(audio_inputs):
                lbl = f"[a{idx}]"
                if is_bgm:
                    filter_parts.append(
                        f"[{input_idx}:a]atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,"
                        f"aresample=48000,aformat=channel_layouts=stereo,"
                        f"volume={volume:.3f}{lbl}"
                    )
                else:
                    filter_parts.append(
                        f"[{input_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                        f"volume={volume:.3f},adelay={delay_ms}|{delay_ms}{lbl}"
                    )
                mix_labels.append(lbl)

            if len(mix_labels) == 1:
                filter_parts.append(f"{mix_labels[0]}alimiter=limit=0.95[aout]")
            else:
                joined = "".join(mix_labels)
                filter_parts.append(
                    f"{joined}amix=inputs={len(mix_labels)}:duration=longest:"
                    f"dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
                )
            audio_map = "[aout]"
        else:
            # Synthesize silent stereo track so final MP4 always has a valid audio stream
            dur = max(0.5, script.total_duration_sec)
            filter_parts.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{dur:.3f}[aout]")
            audio_map = "[aout]"

        cmd.extend(["-filter_complex", ";".join(filter_parts)])
        cmd.extend(
            [
                "-map",
                video_map,
                "-map",
                audio_map,
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_mp4_path.resolve()),
            ]
        )

        return cmd, warnings

    def concat_shot_clips(
        self,
        clip_paths: List[Path],
        output_raw_video: Path,
    ) -> Path:
        """Stitch standardized per-shot MP4 clips into a single contiguous raw video."""
        if not clip_paths:
            raise CompositorError("No shot clips provided for concatenation")

        output_raw_video = output_raw_video.resolve()
        output_raw_video.parent.mkdir(parents=True, exist_ok=True)

        if len(clip_paths) == 1:
            output_raw_video.write_bytes(clip_paths[0].read_bytes())
            return output_raw_video

        if not self.ffmpeg_exe.is_file():
            raise CompositorError(
                f"Portable FFmpeg executable not found at {self.ffmpeg_exe}. "
                "Place static ffmpeg.exe in ./runtime/ffmpeg/."
            )

        concat_list = output_raw_video.parent / "concat_shots.txt"
        lines = []
        for clip in clip_paths:
            safe_path = clip.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{safe_path}'")
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            str(self.ffmpeg_exe),
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output_raw_video),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not output_raw_video.is_file() or output_raw_video.stat().st_size == 0:
            raise CompositorError(
                f"FFmpeg shot concat failed with code {proc.returncode}",
                returncode=proc.returncode,
                stderr=proc.stderr[-2000:],
            )
        return output_raw_video

    def composite(
        self,
        script: ProjectScript,
        raw_video_path: Path,
        output_mp4_path: Path,
        ass_subtitle_path: Optional[Path] = None,
    ) -> CompositorResult:
        """Execute portable FFmpeg to produce the final muxed & subtitled MP4."""
        if not self.ffmpeg_exe.is_file():
            raise CompositorError(
                f"Portable FFmpeg executable not found at {self.ffmpeg_exe}. "
                "Place static ffmpeg.exe in ./runtime/ffmpeg/."
            )
        if not raw_video_path.is_file():
            raise CompositorError(f"Raw Blender video not found: {raw_video_path}")

        output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
        cmd, warnings = self.build_command(
            script=script,
            raw_video_path=raw_video_path,
            output_mp4_path=output_mp4_path,
            ass_subtitle_path=ass_subtitle_path,
        )

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CompositorError(
                f"FFmpeg compositing timed out after {self.timeout_sec:.1f}s",
                returncode=-1,
                stderr=str(exc),
            ) from exc

        if proc.returncode != 0:
            raise CompositorError(
                f"FFmpeg failed with exit code {proc.returncode}",
                returncode=proc.returncode,
                stderr=proc.stderr[-2000:],
            )

        if not output_mp4_path.is_file() or output_mp4_path.stat().st_size == 0:
            raise CompositorError(
                f"FFmpeg finished without writing output MP4: {output_mp4_path}",
                returncode=proc.returncode,
                stderr=proc.stderr[-2000:],
            )

        return CompositorResult(
            output_mp4=output_mp4_path.resolve(),
            command=cmd,
            warnings=warnings,
        )
