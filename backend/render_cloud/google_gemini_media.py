"""Google Gemini API Media Client (`backend/render_cloud/google_gemini_media.py`).

Reusable first-class Google Gemini / Veo 3.1 backend for MC-AutoStudio's `KeyframedAnimeCinemaPipeline`:
- **Image Generation / Multi-Reference Keyframe Forging**:
  Gemini Image (`gemini-3-pro-image-preview` / `gemini-2.5-flash-image`) via `POST /v1beta/models/{model}:generateContent`
  supporting multi-image character sheets + scene backdrop references.
- **Video Generation (Veo 3.1)**:
  `veo-3.1-generate-preview` / `veo-3.1-fast-generate-preview` via `POST /v1beta/models/{model}:predictLongRunning`
  supporting:
  1. First-frame I2V (`image`)
  2. First + Last frame cinematic camera/action transitions (`image` + `lastFrame`, 8s)
  3. Up to 3 character/asset reference images (`referenceImages`, `referenceType="asset"`)
  4. Native 1080p / 720p 16:9 / 9:16 video output + async LRO polling & authenticated download.

Strict Secret Hygiene: Reads `GEMINI_API_KEY` / `GOOGLE_API_KEY` solely from environment or `.env`, never logs keys.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
from dotenv import dotenv_values

from backend.config import PROJECT_ROOT

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_IMAGE_MODEL = "gemini-3-pro-image-preview"
DEFAULT_VEO_MODEL = "veo-3.1-generate-preview"
DEFAULT_VEO_FAST_MODEL = "veo-3.1-fast-generate-preview"


def resolve_gemini_api_key(project_root: Path = PROJECT_ROOT) -> str:
    """Resolve `GEMINI_API_KEY` or `GOOGLE_API_KEY` from process env or gitignored `.env`."""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    env_path = project_root.resolve() / ".env"
    if env_path.is_file():
        vals = dotenv_values(env_path)
        for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = str(vals.get(env_name) or "").strip()
            if val:
                return val
    return ""


def _b64_and_mime(path: Path) -> tuple[str, str]:
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return b64, mime


class GoogleGeminiMediaClient:
    """Typed REST client for Google Gemini Image + Veo 3.1 video generation (compatible with `KeyframedAnimeCinemaPipeline`)."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        timeout_sec: float = 120.0,
        http_post: Optional[Callable[..., Any]] = None,
        http_get: Optional[Callable[..., Any]] = None,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.api_key = (api_key or resolve_gemini_api_key(project_root)).strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self._http_post = http_post
        self._http_get = http_get

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not configured in .env or environment.")
        return {
            "x-goog-api-key": self.api_key,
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
            raise RuntimeError(f"Google Gemini POST {path} failed (HTTP {resp.status_code}): {body}")
        return dict(resp.json())

    def _get_json(self, path: str) -> Dict[str, Any]:
        url = path if path.startswith("http") else f"{self.base_url}/{path.lstrip('/')}"
        if self._http_get is not None:
            resp = self._http_get(url, headers=self._headers(), timeout=self.timeout_sec)
        else:
            resp = httpx.get(url, headers=self._headers(), timeout=self.timeout_sec)
        if getattr(resp, "status_code", 200) >= 400:
            body = getattr(resp, "text", "")[:600]
            raise RuntimeError(f"Google Gemini GET {path} failed (HTTP {resp.status_code}): {body}")
        return dict(resp.json())

    def _download_bytes(self, url: str) -> bytes:
        hdr = {"x-goog-api-key": self.api_key} if self.api_key else {}
        if self._http_get is not None:
            resp = self._http_get(url, headers=hdr, timeout=self.timeout_sec)
        else:
            resp = httpx.get(url, headers=hdr, follow_redirects=True, timeout=self.timeout_sec)
        if getattr(resp, "status_code", 200) >= 400:
            raise RuntimeError(f"Google Gemini asset download failed (HTTP {resp.status_code})")
        return bytes(resp.content)

    def generate_anime_image(
        self,
        prompt: str,
        out_png: Path,
        *,
        model: str = DEFAULT_GEMINI_IMAGE_MODEL,
        width: int = 1920,
        height: int = 1080,
        reference_image: Optional[Path] = None,
        extra_reference_images: Optional[List[Path]] = None,
        watermark: bool = False,
    ) -> Path:
        """Generate a multi-reference character-locked 2D anime keyframe via Gemini Image API."""
        _ = watermark
        out_png = out_png.resolve()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        aspect = "16:9" if width >= height else "9:16"

        parts: List[Dict[str, Any]] = []
        refs: List[Path] = []
        if reference_image is not None and reference_image.is_file():
            refs.append(reference_image)
        for rp in extra_reference_images or ():
            if rp is not None and rp.is_file() and rp not in refs:
                refs.append(rp)
        for rp in refs:
            b64, mime = _b64_and_mime(rp)
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        parts.append({"text": prompt})

        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": aspect},
            },
        }
        data = self._post_json(f"/models/{model}:generateContent", payload)
        for cand in data.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    out_png.write_bytes(base64.b64decode(inline["data"]))
                    return out_png
        raise RuntimeError(f"Gemini Image returned no image data: {str(data)[:400]}")

    def create_i2v_task(
        self,
        prompt: str,
        *,
        first_frame_png: Optional[Path] = None,
        last_frame_png: Optional[Path] = None,
        reference_images: Optional[List[Path]] = None,
        model: str = DEFAULT_VEO_MODEL,
        duration_sec: int = 8,
        ratio: str = "16:9",
        resolution: str = "1080p",
        generate_audio: bool = False,
        watermark: bool = False,
    ) -> str:
        """Submit an async Google Veo 3.1 `predictLongRunning` video generation operation."""
        _ = (generate_audio, watermark)
        instance: Dict[str, Any] = {"prompt": prompt}
        has_first = first_frame_png is not None and first_frame_png.is_file()
        has_last = last_frame_png is not None and last_frame_png.is_file()

        if has_first:
            b64, mime = _b64_and_mime(first_frame_png)
            instance["image"] = {"bytesBase64Encoded": b64, "mimeType": mime}
        if has_last:
            b64, mime = _b64_and_mime(last_frame_png)
            instance["lastFrame"] = {"bytesBase64Encoded": b64, "mimeType": mime}

        valid_refs = [p for p in (reference_images or []) if p is not None and p.is_file()][:3]
        if valid_refs and not has_last:
            # Veo 3.1 supports up to 3 `referenceImages` (asset-guided mode)
            instance["referenceImages"] = [
                {
                    "referenceType": "asset",
                    "image": {"bytesBase64Encoded": b64, "mimeType": mime},
                }
                for b64, mime in (_b64_and_mime(rp) for rp in valid_refs)
            ]

        eff_aspect = "16:9" if ratio == "adaptive" else ratio
        # Veo 3.1 requires durationSeconds == 8 when using lastFrame or 1080p
        eff_dur = 8 if (has_last or resolution == "1080p") else max(4, min(8, int(duration_sec)))
        payload: Dict[str, Any] = {
            "instances": [instance],
            "parameters": {
                "sampleCount": 1,
                "aspectRatio": eff_aspect,
                "resolution": resolution,
                "durationSeconds": eff_dur,
            },
        }
        try:
            res = self._post_json(f"/models/{model}:predictLongRunning", payload)
        except RuntimeError as exc:
            if "1080p" in str(exc).lower() or "resolution" in str(exc).lower():
                payload["parameters"]["resolution"] = "720p"
                res = self._post_json(f"/models/{model}:predictLongRunning", payload)
            else:
                raise
        op_name = str(res.get("name") or "")
        if not op_name:
            raise RuntimeError(f"Veo 3.1 predictLongRunning did not return operation name: {res}")
        return op_name

    def poll_i2v_task(
        self,
        task_id: str,
        *,
        poll_interval_sec: float = 8.0,
        max_wait_sec: float = 480.0,
    ) -> Dict[str, Any]:
        """Poll Veo 3.1 LRO until `done=True`, returning unified `{status, content: {video_url}}` dict."""
        t0 = time.monotonic()
        while True:
            st = self._get_json(task_id)
            if st.get("done"):
                if "error" in st:
                    raise RuntimeError(f"Google Veo operation {task_id} failed: {st['error']}")
                resp = st.get("response") or {}
                # Handle both generateVideoResponse.generatedSamples & response.generatedVideos schemas
                gen_resp = resp.get("generateVideoResponse") or {}
                samples = gen_resp.get("generatedSamples") or resp.get("generatedVideos") or []
                if not samples:
                    raise RuntimeError(f"Google Veo operation succeeded without video samples: {st}")
                vid = samples[0].get("video") or {}
                uri = str(vid.get("uri") or "")
                b64_vid = str(vid.get("bytesBase64Encoded") or "")
                return {
                    "id": task_id,
                    "status": "succeeded",
                    "content": {"video_url": uri, "video_b64": b64_vid},
                    "raw": st,
                }
            if time.monotonic() - t0 > max_wait_sec:
                raise RuntimeError(f"Google Veo operation {task_id} timed out after {max_wait_sec}s")
            time.sleep(poll_interval_sec)
