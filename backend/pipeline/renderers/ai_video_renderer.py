"""Route A Adapter: Cloud Image-to-Video API + zero-cost FFmpeg Ken Burns fallback.

Supports:
1. OpenAI-compatible Text-to-Image (`POST {t2i_api_base}/images/generations`) for first-frame lock.
2. Provider-agnostic async polling Image-to-Video (`POST {i2v_api_base}/videos/generations`
   -> poll `GET {i2v_api_base}/videos/generations/{task_id}`) with `disable_native_audio=True`
   to save API cost and preserve local TTS lip-sync.
3. Zero-cost fallback (`mode == "ken_burns_static"` or unconfigured I2V key): renders a smooth
   cinematic FFmpeg `zoompan` push-in/pan clip of exact `shot.duration_sec` and `project.resolution`.
4. Exponential-backoff retry logic (max 2 retries) on transient HTTP/network failures.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import httpx

from backend.config import AppConfig, PROJECT_ROOT
from backend.pipeline.renderers.base import BaseRenderer, RendererError, ShotProgressCallback
from backend.schemas import AIVideoConfig, ProjectScript, Shot


def generate_placeholder_png(prompt: str, output_png: Path, width: int = 320, height: int = 180) -> Path:
    """Create a deterministic valid RGB PNG (pure stdlib) when no T2I API key is set."""
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    r0, g0, b0 = 30 + digest[0] % 140, 40 + digest[1] % 140, 60 + digest[2] % 150
    r1, g1, b1 = 20 + digest[3] % 100, 30 + digest[4] % 120, 50 + digest[5] % 160

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # PNG filter type 0 (None)
        t = y / float(max(1, height - 1))
        r = int(r0 * (1.0 - t) + r1 * t)
        g = int(g0 * (1.0 - t) + g1 * t)
        b = int(b0 * (1.0 - t) + b1 * t)
        raw_rows.extend(bytes((r, g, b)) * width)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=6))
        + _chunk(b"IEND", b"")
    )
    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_png.write_bytes(png_bytes)
    return output_png


class AIVideoRenderer(BaseRenderer):
    """Route A renderer: Cloud T2I + async polling I2V API with FFmpeg Ken Burns fallback."""

    engine_name = "ai_video"

    def __init__(
        self,
        config: AppConfig,
        project_root: Path = PROJECT_ROOT,
        max_retries: int = 2,
        base_backoff_sec: float = 0.5,
        poll_interval_sec: float = 2.0,
        max_poll_attempts: int = 90,
        client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    ) -> None:
        super().__init__(config=config, project_root=project_root)
        self.max_retries = max(0, max_retries)
        self.base_backoff_sec = max(0.0, base_backoff_sec)
        self.poll_interval_sec = max(0.0, poll_interval_sec)
        self.max_poll_attempts = max(1, max_poll_attempts)
        self._client_factory = client_factory

    def _make_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(timeout=60.0)

    async def _request_with_retry(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> httpx.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.request(method, url, **kwargs)
                resp.raise_for_status()
                return resp
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(self.base_backoff_sec * (2**attempt))
        raise RendererError(
            f"AIVideoRenderer HTTP {method} {url} failed after {self.max_retries + 1} attempts: {last_exc}"
        )

    async def _generate_first_frame(
        self,
        ai_cfg: AIVideoConfig,
        first_frame_path: Path,
        width: int,
        height: int,
    ) -> Path:
        llm_base = self.config.llm.base_url.strip().rstrip("/")
        t2i_base = self.config.i2v.t2i_api_base.strip().rstrip("/")
        same_provider = bool(t2i_base and llm_base and t2i_base == llm_base)
        t2i_key = self.config.i2v.t2i_api_key.strip() or (
            self.config.llm.api_key.strip() if same_provider else ""
        )
        if not t2i_key or not t2i_base:
            return generate_placeholder_png(ai_cfg.image_prompt, first_frame_path)

        headers = {"Authorization": f"Bearer {t2i_key}", "Content-Type": "application/json"}
        size = "1024x1792" if height > width else "1792x1024" if width > height else "1024x1024"
        payload = {
            "model": self.config.i2v.t2i_model,
            "prompt": ai_cfg.image_prompt,
            "size": size,
            "response_format": "b64_json",
        }
        async with self._make_client() as client:
            resp = await self._request_with_retry(
                client, "POST", f"{t2i_base}/images/generations", headers=headers, json=payload
            )
            data = resp.json()
            item = data["data"][0]
            if "b64_json" in item and item["b64_json"]:
                first_frame_path.write_bytes(base64.b64decode(item["b64_json"]))
                return first_frame_path
            if "url" in item and item["url"]:
                img_resp = await self._request_with_retry(client, "GET", str(item["url"]))
                first_frame_path.write_bytes(img_resp.content)
                return first_frame_path

        raise RendererError("T2I API response missing both 'b64_json' and 'url'")

    async def _call_i2v_api(
        self,
        ai_cfg: AIVideoConfig,
        first_frame_path: Path,
        raw_mp4_path: Path,
        duration_sec: float,
        progress_cb: Optional[ShotProgressCallback],
    ) -> Path:
        api_base = self.config.i2v.i2v_api_base.strip().rstrip("/")
        api_key = self.config.i2v.i2v_api_key.strip()
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        img_b64 = base64.b64encode(first_frame_path.read_bytes()).decode("ascii")

        payload: Dict[str, Any] = {
            "model": self.config.i2v.i2v_model,
            "image": f"data:image/png;base64,{img_b64}",
            "prompt": ai_cfg.motion_prompt,
            "duration": round(duration_sec, 2),
            "generate_audio": not ai_cfg.disable_native_audio,
            "audio": not ai_cfg.disable_native_audio,
        }

        async with self._make_client() as client:
            create_resp = await self._request_with_retry(
                client, "POST", f"{api_base}/videos/generations", headers=headers, json=payload
            )
            created = create_resp.json()
            task_id = created.get("id") or created.get("task_id")
            video_url = created.get("video_url")

            if not video_url:
                if not task_id:
                    raise RendererError(f"I2V API did not return task id or video_url: {created}")
                for poll_idx in range(1, self.max_poll_attempts + 1):
                    poll_resp = await self._request_with_retry(
                        client, "GET", f"{api_base}/videos/generations/{task_id}", headers=headers
                    )
                    poll_data = poll_resp.json()
                    status = str(poll_data.get("status", "")).lower()
                    if progress_cb is not None:
                        pct = min(85.0, 25.0 + poll_idx * 5.0)
                        progress_cb(pct, f"I2V polling task {task_id} ({status})")

                    if status in ("completed", "succeeded", "done"):
                        video_url = (
                            poll_data.get("video_url")
                            or (poll_data.get("output") or {}).get("video_url")
                            or (poll_data.get("data") or [{}])[0].get("url")
                        )
                        break
                    if status in ("failed", "error", "canceled", "cancelled"):
                        raise RendererError(
                            f"I2V task {task_id} failed: {poll_data.get('error', poll_data)}"
                        )
                    await asyncio.sleep(self.poll_interval_sec)

            if not video_url:
                raise RendererError(f"I2V polling timed out without video_url for task {task_id}")

            vid_resp = await self._request_with_retry(client, "GET", str(video_url))
            raw_mp4_path.parent.mkdir(parents=True, exist_ok=True)
            raw_mp4_path.write_bytes(vid_resp.content)
            return raw_mp4_path

    def build_ken_burns_command(
        self,
        image_path: Path,
        output_path: Path,
        width: int,
        height: int,
        fps: int,
        duration_sec: float,
    ) -> list[str]:
        """Build portable FFmpeg `zoompan` command for smooth zero-cost Ken Burns motion."""
        total_frames = max(1, round(duration_sec * fps))
        vf = (
            f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase,"
            f"crop={width * 2}:{height * 2},"
            f"zoompan=z='min(zoom+0.0012,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":d={total_frames}:s={width}x{height}:fps={fps},"
            f"trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS"
        )
        return [
            str(self.ffmpeg_exe),
            "-y",
            "-loop",
            "1",
            "-i",
            str(image_path.resolve()),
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
            str(output_path.resolve()),
        ]

    def _render_ken_burns(
        self,
        image_path: Path,
        output_path: Path,
        width: int,
        height: int,
        fps: int,
        duration_sec: float,
    ) -> Path:
        if not self.ffmpeg_exe.is_file():
            raise RendererError(
                f"Portable FFmpeg not found at {self.ffmpeg_exe}; cannot run Ken Burns fallback."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self.build_ken_burns_command(
            image_path=image_path,
            output_path=output_path,
            width=width,
            height=height,
            fps=fps,
            duration_sec=duration_sec,
        )
        proc = subprocess.run(
            cmd,
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
        if proc.returncode != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
            raise RendererError(
                f"FFmpeg Ken Burns failed (code {proc.returncode}): {proc.stderr[-800:]}"
            )
        return output_path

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

        ai_cfg = shot.ai_config or AIVideoConfig(
            image_prompt=f"Minecraft 3D cinematic still of {project.title}, shot {shot.shot_id}",
            mode="ken_burns_static",
        )
        width, height = project.resolution

        if progress_cb is not None:
            progress_cb(10.0, f"AI Video shot {shot.shot_id}: preparing first frame")

        first_frame = await self._generate_first_frame(
            ai_cfg=ai_cfg,
            first_frame_path=shot_dir / f"shot_{shot.shot_id:03d}_frame0.png",
            width=width,
            height=height,
        )

        use_i2v_api = (
            ai_cfg.mode == "i2v_api"
            and bool(self.config.i2v.i2v_api_base.strip())
            and bool(self.config.i2v.i2v_api_key.strip())
        )

        if use_i2v_api:
            if progress_cb is not None:
                progress_cb(25.0, f"AI Video shot {shot.shot_id}: submitting I2V API job")
            raw_mp4 = shot_dir / f"shot_{shot.shot_id:03d}_i2v_raw.mp4"
            await self._call_i2v_api(
                ai_cfg=ai_cfg,
                first_frame_path=first_frame,
                raw_mp4_path=raw_mp4,
                duration_sec=shot.duration_sec,
                progress_cb=progress_cb,
            )
            if self.ffmpeg_exe.is_file():
                await asyncio.to_thread(
                    self.standardize_clip,
                    raw_mp4,
                    output_path,
                    width,
                    height,
                    project.fps,
                    shot.duration_sec,
                )
            else:
                output_path.write_bytes(raw_mp4.read_bytes())
        else:
            if progress_cb is not None:
                progress_cb(45.0, f"AI Video shot {shot.shot_id}: rendering FFmpeg Ken Burns fallback")
            await asyncio.to_thread(
                self._render_ken_burns,
                first_frame,
                output_path,
                width,
                height,
                project.fps,
                shot.duration_sec,
            )

        if progress_cb is not None:
            progress_cb(100.0, f"AI Video shot {shot.shot_id} complete")
        return output_path
