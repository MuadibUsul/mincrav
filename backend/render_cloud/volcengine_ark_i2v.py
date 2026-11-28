"""Volcengine Ark Hybrid Anime Video & Image Engine (`doubao-seedance-2-5` + `doubao-seedream-5-5`).

Enables Scheme A (Hybrid Anime Industrial Pipeline):
1. Blender 5.3 renders an exact 3D Anime Cel composition keyframe (pose, camera angle, framing, lighting).
2. Optional Stage (`seedream_stylize_to_i2v`): Volcengine Ark Seedream 5.5 (`doubao-seedream-5-5-261028`)
   elevates the Blender 3D keyframe into authentic 2D Japanese theatrical anime keyframe art while
   preserving pose, camera framing, and character identity.
3. Volcengine Ark Seedance 2.5 (`doubao-seedance-2-5-flash-261115` / `doubao-seedance-2-5-260628`)
   generates fluid 2D sakuga video from the keyframe(s) + motion prompt.
4. Portable FFmpeg conforms the resulting MP4 into exact VSDL shot resolution, FPS, and `frame_%04d.png`
   frames so `BERWorker` stitches Blender shots + Ark Sakuga shots + `audio_v2` dubbing/SFX/BGM seamlessly.

Strict Secret Hygiene: Reads `VOLCENGINE_ARK_API_KEY` solely from `AppConfig` / `.env` and never logs keys.
"""

from __future__ import annotations

import base64
import mimetypes
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

DEFAULT_ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_SEEDANCE_MODEL = "doubao-seedance-2-5-flash-261115"
DEFAULT_SEEDANCE_PRO_MODEL = "doubao-seedance-2-5-260628"
DEFAULT_SEEDREAM_MODEL = "doubao-seedream-5-5-261028"


@dataclass
class ArkI2VResult:
    task_id: str
    model: str
    status: str
    raw_video_mp4: str
    conformed_mp4: str
    stylized_keyframe_png: Optional[str] = None
    frame_count: int = 0
    elapsed_sec: float = 0.0


def _encode_image_data_uri(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _aspect_ratio_str(width: int, height: int) -> str:
    r = float(width) / float(max(1, height))
    if abs(r - 16.0 / 9.0) < 0.12:
        return "16:9"
    if abs(r - 9.0 / 16.0) < 0.12:
        return "9:16"
    if abs(r - 4.0 / 3.0) < 0.10:
        return "4:3"
    if abs(r - 3.0 / 4.0) < 0.10:
        return "3:4"
    if abs(r - 1.0) < 0.10:
        return "1:1"
    return "16:9" if width >= height else "9:16"


def _seedream_size_str(width: int, height: int) -> str:
    """Seedream 5.x requires >= 3,686,400 pixels or `2K` preset; pick crisp 2K aspect-matched size."""
    if width >= height:
        return "2560x1440"
    return "1440x2560"


class VolcengineArkMediaClient:
    """Typed HTTP client for Volcengine Ark v3 Seedream (T2I/I2I) and Seedance (I2V/T2V)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_ARK_BASE_URL,
        timeout_sec: float = 120.0,
        http_post: Optional[Callable[..., Any]] = None,
        http_get: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self._http_post = http_post
        self._http_get = http_get

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise RuntimeError("VOLCENGINE_ARK_API_KEY is not configured in .env")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        if self._http_post is not None:
            resp = self._http_post(url, headers=self._headers(), json=payload, timeout=self.timeout_sec)
        else:
            resp = httpx.post(url, headers=self._headers(), json=payload, timeout=self.timeout_sec)
        if getattr(resp, "status_code", 200) >= 400:
            body = getattr(resp, "text", "")[:600]
            raise RuntimeError(f"Volcengine Ark POST {path} failed (HTTP {resp.status_code}): {body}")
        return dict(resp.json())

    def _get_json(self, path: str) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        if self._http_get is not None:
            resp = self._http_get(url, headers=self._headers(), timeout=self.timeout_sec)
        else:
            resp = httpx.get(url, headers=self._headers(), timeout=self.timeout_sec)
        if getattr(resp, "status_code", 200) >= 400:
            body = getattr(resp, "text", "")[:600]
            raise RuntimeError(f"Volcengine Ark GET {path} failed (HTTP {resp.status_code}): {body}")
        return dict(resp.json())

    def _download_bytes(self, url: str) -> bytes:
        if self._http_get is not None:
            resp = self._http_get(url, timeout=self.timeout_sec)
        else:
            resp = httpx.get(url, follow_redirects=True, timeout=self.timeout_sec)
        if getattr(resp, "status_code", 200) >= 400:
            raise RuntimeError(f"Volcengine Ark asset download failed (HTTP {resp.status_code})")
        return bytes(resp.content)

    def list_media_models(self) -> List[Dict[str, Any]]:
        """List published VideoGeneration and ImageGeneration models on the active Ark account."""
        data = self._get_json("/models")
        items = data.get("data") or []
        out: List[Dict[str, Any]] = []
        for m in items:
            dom = str(m.get("domain") or "")
            if dom in ("VideoGeneration", "ImageGeneration"):
                out.append(
                    {
                        "id": str(m.get("id") or ""),
                        "domain": dom,
                        "status": str(m.get("status") or ""),
                        "api_supported": m.get("api_supported") or {},
                    }
                )
        return out

    def probe_activated_media_models(self) -> Dict[str, List[str]]:
        """Zero-cost probe checking which published Seedream/Seedance models are activated on this Ark account."""
        img_candidates = [
            "doubao-seedream-5-5-261028",
            "doubao-seedream-5-0-pro-260628",
            "doubao-seedream-5-0-flash-260915",
            "doubao-seedream-4-0-20260415",
        ]
        vid_candidates = [
            "doubao-seedance-2-5-260628",
            "doubao-seedance-2-5-flash-261115",
            "doubao-seedance-2-0-260128",
            "doubao-seedance-2-0-fast-260128",
            "doubao-seedance-2-0-mini-260615",
        ]
        active_img: List[str] = []
        active_vid: List[str] = []
        for m in img_candidates:
            try:
                self._post_json("/images/generations", {"model": m, "prompt": ""})
                active_img.append(m)
            except RuntimeError as exc:
                if "modelnotopen" not in str(exc).lower() and "notfound" not in str(exc).lower():
                    active_img.append(m)
        for m in vid_candidates:
            try:
                self._post_json("/contents/generations/tasks", {"model": m, "content": []})
                active_vid.append(m)
            except RuntimeError as exc:
                if "modelnotopen" not in str(exc).lower() and "notfound" not in str(exc).lower():
                    active_vid.append(m)
        return {"image": active_img, "video": active_vid}

    def generate_anime_image(
        self,
        prompt: str,
        out_png: Path,
        *,
        model: str = DEFAULT_SEEDREAM_MODEL,
        width: int = 1280,
        height: int = 720,
        reference_image: Optional[Path] = None,
        extra_reference_images: Optional[List[Path]] = None,
        watermark: bool = False,
    ) -> Path:
        """Generate or image-to-image stylize a 2D anime keyframe via Volcengine Ark Seedream."""
        out_png = out_png.resolve()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": _seedream_size_str(width, height),
            "response_format": "b64_json",
            "watermark": bool(watermark),
        }
        refs: List[str] = []
        if extra_reference_images:
            for rp in extra_reference_images:
                if rp is not None and rp.is_file():
                    refs.append(_encode_image_data_uri(rp))
        if reference_image is not None and reference_image.is_file():
            refs.append(_encode_image_data_uri(reference_image))
        if len(refs) == 1:
            payload["image"] = refs[0]
        elif len(refs) > 1:
            payload["image"] = refs

        data = self._post_json("/images/generations", payload)
        entries = data.get("data") or []
        if not entries:
            raise RuntimeError(f"Seedream returned no image data: {data}")
        first = entries[0]
        if first.get("b64_json"):
            out_png.write_bytes(base64.b64decode(first["b64_json"]))
        elif first.get("url"):
            out_png.write_bytes(self._download_bytes(str(first["url"])))
        else:
            raise RuntimeError(f"Seedream response missing b64_json/url: {first}")
        return out_png

    def create_i2v_task(
        self,
        prompt: str,
        *,
        first_frame_png: Optional[Path] = None,
        last_frame_png: Optional[Path] = None,
        reference_images: Optional[List[Path]] = None,
        model: str = DEFAULT_SEEDANCE_MODEL,
        duration_sec: int = 5,
        ratio: str = "16:9",
        resolution: str = "1080p",
        generate_audio: bool = False,
        watermark: bool = False,
    ) -> str:
        """Submit an async Seedance video generation task and return its task ID.

        Supports:
        - Single first-frame I2V (`first_frame_png`)
        - First + Last frame directed camera/action transition (`first_frame_png` + `last_frame_png`)
        - Multimodal character/style references (`reference_images` with `role="reference_image"`)
        """
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        has_first = first_frame_png is not None and first_frame_png.is_file()
        has_last = last_frame_png is not None and last_frame_png.is_file()
        valid_refs = [p for p in (reference_images or []) if p is not None and p.is_file()]

        if has_first:
            entry: Dict[str, Any] = {
                "type": "image_url",
                "image_url": {"url": _encode_image_data_uri(first_frame_png)},
                "role": "first_frame",
            }
            content.append(entry)
        if has_last:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _encode_image_data_uri(last_frame_png)},
                    "role": "last_frame",
                }
            )
        for rp in valid_refs:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _encode_image_data_uri(rp)},
                    "role": "reference_image",
                }
            )

        # Seedance 2.5 recommends `ratio="adaptive"` when anchoring strict first/last keyframes
        eff_ratio = "adaptive" if (has_first and has_last and ratio == "adaptive") else ratio
        payload: Dict[str, Any] = {
            "model": model,
            "content": content,
            "ratio": eff_ratio,
            "duration": max(2, min(12, int(duration_sec))),
            "resolution": resolution,
            "generate_audio": bool(generate_audio),
            "watermark": bool(watermark),
        }
        try:
            res = self._post_json("/contents/generations/tasks", payload)
        except RuntimeError as exc:
            err_l = str(exc).lower()
            # Graceful fallback for model tiers that require 720p or explicit 16:9 ratio
            retried = False
            if "1080p" in err_l or "resolution" in err_l:
                payload["resolution"] = "720p"
                retried = True
            if "adaptive" in err_l or "ratio" in err_l:
                payload["ratio"] = "16:9" if eff_ratio == "adaptive" else "adaptive"
                retried = True
            if not retried:
                raise
            res = self._post_json("/contents/generations/tasks", payload)
        task_id = str(res.get("id") or "")
        if not task_id:
            raise RuntimeError(f"Ark Seedance did not return a task id: {res}")
        return task_id

    def poll_i2v_task(
        self,
        task_id: str,
        *,
        poll_interval_sec: float = 3.0,
        max_wait_sec: float = 300.0,
    ) -> Dict[str, Any]:
        """Poll an Ark video generation task until terminal state (`succeeded` / `failed`)."""
        t0 = time.monotonic()
        while True:
            st = self._get_json(f"/contents/generations/tasks/{task_id}")
            status = str(st.get("status") or "").lower()
            if status in ("succeeded", "completed"):
                return st
            if status in ("failed", "canceled", "cancelled", "expired"):
                err = st.get("error") or st
                raise RuntimeError(f"Ark Seedance task {task_id} {status}: {err}")
            if time.monotonic() - t0 > max_wait_sec:
                raise RuntimeError(f"Ark Seedance task {task_id} timed out after {max_wait_sec}s (last status={status})")
            time.sleep(poll_interval_sec)

    def render_hybrid_anime_shot(
        self,
        *,
        first_frame_png: Optional[Path],
        prompt: str,
        out_dir: Path,
        frames_dir: Path,
        clip_out: Path,
        ffmpeg_exe: Path,
        target_width: int,
        target_height: int,
        target_fps: int,
        target_frame_count: int,
        mode: str = "seedream_stylize_to_i2v",
        model: str = DEFAULT_SEEDANCE_MODEL,
        image_model: str = DEFAULT_SEEDREAM_MODEL,
        stylize_prompt: Optional[str] = None,
        character_ref_image: Optional[Path] = None,
        last_frame_png: Optional[Path] = None,
        duration_sec: int = 5,
        transition_in: str = "cut",
    ) -> ArkI2VResult:
        """Execute end-to-end Ark Hybrid Sakuga shot generation & conform to exact VSDL shot specs."""
        t0 = time.monotonic()
        out_dir = out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        frames_dir = frames_dir.resolve()
        frames_dir.mkdir(parents=True, exist_ok=True)
        clip_out = clip_out.resolve()
        clip_out.parent.mkdir(parents=True, exist_ok=True)

        active_first = first_frame_png
        stylized_path: Optional[Path] = None
        if mode == "seedream_stylize_to_i2v":
            stylized_path = out_dir / "seedream_keyframe.png"
            img_prompt = (stylize_prompt or "").strip() or (
                f"{prompt}. Authentic Japanese theatrical shonen anime keyframe art, Naruto Shippuden and "
                "One Piece Wano sakuga cel-shaded linework, crisp hand-inked contours, dramatic warm-cool "
                "chiaroscuro lighting, rich hand-painted anime background, zero 3D CG plastic look."
            )
            extra_refs = [character_ref_image] if (character_ref_image and character_ref_image.is_file()) else None
            active_first = self.generate_anime_image(
                prompt=img_prompt,
                out_png=stylized_path,
                model=image_model,
                width=target_width,
                height=target_height,
                reference_image=first_frame_png if (first_frame_png and first_frame_png.is_file()) else None,
                extra_reference_images=extra_refs,
            )

        ratio = _aspect_ratio_str(target_width, target_height)
        req_dur = max(4, min(10, int(duration_sec)))
        task_id = self.create_i2v_task(
            prompt=prompt,
            first_frame_png=active_first if mode != "t2v_prompt" else None,
            last_frame_png=last_frame_png if (last_frame_png and last_frame_png.is_file()) else None,
            model=model,
            duration_sec=req_dur,
            ratio=ratio,
            resolution="720p",
            generate_audio=False,
            watermark=False,
        )
        task_result = self.poll_i2v_task(task_id)
        content = task_result.get("content") or {}
        video_url = str(content.get("video_url") or "")
        if not video_url:
            raise RuntimeError(f"Ark Seedance task {task_id} succeeded without content.video_url: {task_result}")

        raw_mp4 = out_dir / f"{task_id}_raw.mp4"
        raw_mp4.write_bytes(self._download_bytes(video_url))

        # Conform raw Ark MP4 to exact shot resolution, FPS, frame count & extract `frame_%04d.png`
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
        return ArkI2VResult(
            task_id=task_id,
            model=model,
            status="succeeded",
            raw_video_mp4=str(raw_mp4),
            conformed_mp4=str(clip_out),
            stylized_keyframe_png=str(stylized_path) if stylized_path else None,
            frame_count=extracted,
            elapsed_sec=round(time.monotonic() - t0, 3),
        )


def conform_video_to_shot_frames(
    *,
    ffmpeg_exe: Path,
    raw_mp4: Path,
    frames_dir: Path,
    clip_out: Path,
    width: int,
    height: int,
    fps: int,
    frame_count: int,
    transition_in: str = "cut",
) -> int:
    """Normalize any generated MP4 into exact `(width, height, fps, frame_count)` PNG sequence + shot MP4."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_png in frames_dir.glob("frame_*.png"):
        old_png.unlink(missing_ok=True)

    target_dur = float(frame_count) / float(max(1, fps))
    scale_crop = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps},format=rgb24"
    )
    # 1. Extract exact `frame_count` PNGs (trim or tpad-hold last frame if needed)
    vf_extract = f"{scale_crop},tpad=stop_mode=clone:stop_duration=2.0"
    cmd_ext = [
        str(ffmpeg_exe),
        "-y",
        "-i",
        str(raw_mp4.resolve()),
        "-vf",
        vf_extract,
        "-frames:v",
        str(int(frame_count)),
        "-t",
        f"{target_dur + 0.5:.3f}",
        str((frames_dir / "frame_%04d.png").resolve()),
    ]
    res = subprocess.run(cmd_ext, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg frame extraction failed: {res.stderr[-500:]}")

    # Guarantee exact frame_0001..frame_{N} existence
    extracted_pngs = sorted(frames_dir.glob("frame_*.png"))
    if not extracted_pngs:
        raise RuntimeError(f"FFmpeg extracted 0 frames from {raw_mp4}")
    last_good = extracted_pngs[-1].read_bytes()
    for idx in range(1, int(frame_count) + 1):
        p = frames_dir / f"frame_{idx:04d}.png"
        if not p.is_file() or p.stat().st_size < 256:
            p.write_bytes(last_good)

    # 2. Encode broadcast-ready shot clip from the exact PNG frames
    vf_args: List[str] = []
    if transition_in == "fade_in":
        vf_args = ["-vf", "fade=t=in:st=0:d=0.45"]
    elif transition_in == "dissolve":
        vf_args = ["-vf", "fade=t=in:st=0:d=0.25"]
    cmd_enc = [
        str(ffmpeg_exe),
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str((frames_dir / "frame_%04d.png").resolve()),
        *vf_args,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(clip_out.resolve()),
    ]
    res2 = subprocess.run(cmd_enc, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res2.returncode != 0:
        raise RuntimeError(f"FFmpeg shot encode failed: {res2.stderr[-500:]}")
    return int(frame_count)
