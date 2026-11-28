"""Cloud Image-to-3D Adapter prioritizing Tripo3D v2 OpenAPI (`tripo3d_adapter.py`).

Uploads a 2D character concept portrait, polls generation status, and downloads
a `.glb` mesh ready for automatic `npr_biped_v1` rigging and NPR cel shading.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


class Tripo3DClient:
    """Minimal deterministic client for Tripo3D v2 OpenAPI (`image_to_model` -> `.glb`)."""

    def __init__(
        self,
        api_key: str = "",
        api_base: str = "https://api.tripo3d.ai/v2/openapi",
        model_version: str = "v2.5-20250123",
        http_client: Optional[Any] = None,
    ) -> None:
        self.api_key = (api_key or os.environ.get("TRIPO3D_API_KEY", "")).strip()
        self.api_base = api_base.rstrip("/")
        self.model_version = model_version
        self._http_client = http_client

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def generate_glb_from_image(
        self,
        image_path: Path,
        out_glb: Path,
        poll_interval_sec: float = 3.0,
        timeout_sec: float = 300.0,
    ) -> Dict[str, Any]:
        """Upload `image_path` to Tripo3D, poll task completion, and write `.glb` to `out_glb`."""
        if not self.api_key:
            raise RuntimeError(
                "Tripo3D API key missing. Set `TRIPO3D_API_KEY` in `.env` or pass `api_key`, "
                "or use offline `mode='procedural_organic'` / local `mode='import_glb'`."
            )
        src = Path(image_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Concept image not found: {src}")

        suffix = src.suffix.lower().lstrip(".") or "png"
        if suffix == "jpg":
            suffix = "jpeg"
        mime = f"image/{suffix}"

        client = self._http_client
        own_client = False
        if client is None:
            import httpx

            client = httpx.Client(timeout=60.0)
            own_client = True

        try:
            # 1. Upload concept image -> file_token
            with src.open("rb") as fh:
                up_resp = client.post(
                    f"{self.api_base}/upload",
                    headers=self._headers(),
                    files={"file": (src.name, fh, mime)},
                )
            up_resp.raise_for_status()
            up_data = up_resp.json()
            if up_data.get("code", 0) != 0:
                raise RuntimeError(f"Tripo3D upload failed: {up_data}")
            image_token = (up_data.get("data") or {}).get("image_token")
            if not image_token:
                raise RuntimeError(f"Tripo3D upload response missing image_token: {up_data}")

            # 2. Submit image_to_model task
            task_payload = {
                "type": "image_to_model",
                "model_version": self.model_version,
                "file": {"type": suffix, "file_token": image_token},
            }
            task_resp = client.post(
                f"{self.api_base}/task",
                headers={**self._headers(), "Content-Type": "application/json"},
                json=task_payload,
            )
            task_resp.raise_for_status()
            task_data = task_resp.json()
            if task_data.get("code", 0) != 0:
                raise RuntimeError(f"Tripo3D task creation failed: {task_data}")
            task_id = (task_data.get("data") or {}).get("task_id")
            if not task_id:
                raise RuntimeError(f"Tripo3D task response missing task_id: {task_data}")

            # 3. Poll until success
            t0 = time.monotonic()
            model_url = ""
            final_status = ""
            while True:
                poll_resp = client.get(
                    f"{self.api_base}/task/{task_id}",
                    headers=self._headers(),
                )
                poll_resp.raise_for_status()
                p_json = poll_resp.json()
                tdata = p_json.get("data") or {}
                final_status = str(tdata.get("status", "")).lower()
                if final_status == "success":
                    output = tdata.get("output") or {}
                    model_url = str(output.get("pbr_model") or output.get("model") or "")
                    if not model_url:
                        raise RuntimeError(f"Tripo3D task succeeded without model URL: {p_json}")
                    break
                if final_status in ("failed", "cancelled", "unknown", "banned", "expired"):
                    raise RuntimeError(f"Tripo3D task {task_id} ended with status={final_status!r}: {p_json}")
                if (time.monotonic() - t0) >= timeout_sec:
                    raise TimeoutError(f"Tripo3D task {task_id} timed out after {timeout_sec}s")
                if poll_interval_sec > 0:
                    time.sleep(poll_interval_sec)

            # 4. Download `.glb`
            dl_resp = client.get(model_url)
            dl_resp.raise_for_status()
            out_path = Path(out_glb).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(dl_resp.content)
            return {
                "provider": "tripo3d",
                "task_id": task_id,
                "model_version": self.model_version,
                "glb_path": str(out_path),
                "bytes": len(dl_resp.content),
            }
        finally:
            if own_client:
                client.close()
