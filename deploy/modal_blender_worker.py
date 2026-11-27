"""One-Command Modal Serverless L4 GPU Deployment (`modal deploy deploy/modal_blender_worker.py`).

Provisions an on-demand NVIDIA L4 GPU container ($0/hr when idle, scales 0 -> 16 GPUs in seconds)
with Linux Blender 4.4/5.x + NVIDIA EGL hardware rasterization + FFmpeg!
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import modal

app = modal.App("mc-autostudio-blender-l4")

blender_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "curl",
        "xz-utils",
        "ffmpeg",
        "libegl1",
        "libgl1",
        "libgomp1",
        "libxi6",
        "libxkbcommon0",
        "libxrender1",
        "libsm6",
    )
    .run_commands(
        "mkdir -p /opt/blender && "
        "curl -fsSL https://download.blender.org/release/Blender4.4/blender-4.4.0-linux-x64.tar.xz "
        "| tar -xJ -C /opt/blender --strip-components=1"
    )
    .pip_install("fastapi[standard]")
    .add_local_file("backend/render_cloud/remote_agent.py", remote_path="/root/remote_agent.py")
)


@app.function(
    image=blender_image,
    gpu="L4",
    timeout=900,
    scaledown_window=60,
    max_containers=16,
)
@modal.fastapi_endpoint(method="POST")
def render_shot(body: Dict[str, Any]) -> Dict[str, Any]:
    from remote_agent import execute_cloud_shot_render  # type: ignore[import-not-found]

    expected_token = os.environ.get("MODAL_AUTH_TOKEN", "").strip()
    if expected_token and body.get("auth_token") and body["auth_token"] != expected_token:
        raise PermissionError("Invalid MODAL_AUTH_TOKEN")

    res = execute_cloud_shot_render(
        workspace_root=Path("/tmp/mc_modal_ws"),
        blender_exe=Path("/opt/blender/blender"),
        ffmpeg_exe=Path("/usr/bin/ffmpeg"),
        manifest=body["manifest"],
        transition_in=str(body.get("transition_in") or "cut"),
        files_b64=body.get("files_b64"),
    )
    res["channel"] = "serverless_modal"
    return res
