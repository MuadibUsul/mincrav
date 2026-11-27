"""Universal Cloud GPU Render Worker Agent & RunPod / Modal Serverless Entrypoint (`remote_agent.py`).

Runs identically on:
1. Self-hosted Cloud VMs (AutoDL / Volcengine GPU / Aliyun / LAN):
   `python -m backend.render_cloud.remote_agent --host 0.0.0.0 --port 8900`
2. RunPod Serverless Docker containers (`runpod.serverless.start({"handler": runpod_handler})`)
3. Modal Serverless GPU Web Endpoints (`MODAL_APP_TEMPLATE`)

Automatically enables headless NVIDIA EGL hardware rasterization & raytracing on Linux GPUs!
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_workspace_target(workspace_root: Path, rel_posix: str) -> Path:
    clean = (rel_posix or "").strip().replace("\\", "/").lstrip("/")
    if not clean or ".." in clean.split("/"):
        raise PermissionError(f"Unsafe relative path rejected: {rel_posix!r}")
    if not (clean.startswith("assets/") or clean.startswith("backend/")):
        raise PermissionError(f"Only assets/ and backend/ files may be synced: {rel_posix!r}")
    dest = (workspace_root / clean).resolve()
    dest.relative_to(workspace_root.resolve())
    return dest


def _headless_gpu_env() -> Dict[str, str]:
    env = dict(os.environ)
    if platform.system().lower() == "linux":
        egl_json = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
        if Path(egl_json).is_file():
            env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", egl_json)
    return env


def detect_worker_gpu_info() -> Dict[str, Any]:
    """Query `nvidia-smi` if present so Studio UI displays exact remote GPU model & VRAM."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"gpu_name": platform.processor() or "CPU/Integrated", "vram_mb": 0, "cuda_available": False}
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            return {
                "gpu_name": parts[0],
                "vram_mb": int(float(parts[1])) if len(parts) > 1 else 0,
                "cuda_available": True,
            }
    except Exception:
        pass
    return {"gpu_name": "Unknown GPU", "vram_mb": 0, "cuda_available": False}


def execute_cloud_shot_render(
    workspace_root: Path,
    blender_exe: Path,
    ffmpeg_exe: Path,
    manifest: Dict[str, Any],
    transition_in: str = "cut",
    files_b64: Optional[Dict[str, str]] = None,
    timeout_sec: float = 840.0,
) -> Dict[str, Any]:
    """Execute one `ShotBuildManifest` inside `workspace_root` and return compressed MP4 + inspection + 3 keyframes."""
    workspace_root = workspace_root.resolve()
    workspace_root.mkdir(parents=True, exist_ok=True)

    if files_b64:
        for rel, b64_str in files_b64.items():
            dst = _safe_workspace_target(workspace_root, rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(base64.b64decode(b64_str))

    shot_id = str(manifest["shot_id"])
    shot_hash = str(manifest["shot_hash"])
    fps = int(manifest["fps"])
    n_frames = int(manifest["local_frame_end"])
    executor_py = workspace_root / "backend" / "ber" / "executor.py"
    if not executor_py.is_file():
        raise FileNotFoundError(f"Executor script missing in worker workspace: {executor_py}")

    with tempfile.TemporaryDirectory(prefix=f"ber_{shot_id}_") as tmp_s:
        tmp = Path(tmp_s)
        m_path = tmp / f"{shot_id}.manifest.json"
        b_out = tmp / f"{shot_id}.blend"
        i_out = tmp / f"{shot_id}.inspection.json"
        f_dir = tmp / "frames"
        c_out = tmp / f"{shot_id}.mp4"
        f_dir.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        t0 = time.monotonic()
        cmd = [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(executor_py),
            "--",
            "--manifest",
            str(m_path),
            "--project-root",
            str(workspace_root),
            "--blend-out",
            str(b_out),
            "--frames-dir",
            str(f_dir),
            "--inspection-out",
            str(i_out),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(workspace_root),
            env=_headless_gpu_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not i_out.is_file():
            tail = (proc.stdout + "\n" + proc.stderr)[-900:]
            raise RuntimeError(f"Cloud Blender shot failed (exit {proc.returncode}): {tail}")

        vf_args: List[str] = []
        if transition_in == "fade_in":
            vf_args = ["-vf", "fade=t=in:st=0:d=0.45"]
        elif transition_in == "dissolve":
            vf_args = ["-vf", "fade=t=in:st=0:d=0.25"]

        enc = subprocess.run(
            [
                str(ffmpeg_exe),
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(f_dir / "frame_%04d.png"),
                *vf_args,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "15",
                "-g",
                str(fps),
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                str(fps * 1000),
                str(c_out),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if enc.returncode != 0 or not c_out.is_file():
            raise RuntimeError(f"Cloud FFmpeg encode failed: {enc.stderr[-600:]}")

        mid_f = min(n_frames, max(1, int(n_frames * 0.35) + 1))
        keep_names = {f"frame_{1:04d}.png", f"frame_{mid_f:04d}.png", f"frame_{n_frames:04d}.png"}
        keyframes_b64: Dict[str, str] = {}
        for kn in sorted(keep_names):
            kp = f_dir / kn
            if kp.is_file():
                keyframes_b64[kn] = base64.b64encode(kp.read_bytes()).decode("ascii")

        elapsed = round(time.monotonic() - t0, 3)
        return {
            "shot_id": shot_id,
            "shot_hash": shot_hash,
            "elapsed_sec": elapsed,
            "mp4_b64": base64.b64encode(c_out.read_bytes()).decode("ascii"),
            "inspection": json.loads(i_out.read_text(encoding="utf-8")),
            "keyframes_b64": keyframes_b64,
            "worker_id": platform.node() or "cloud_worker",
        }


def create_remote_worker_app(
    workspace_root: Path,
    blender_exe: Path,
    ffmpeg_exe: Path,
    api_key: str = "",
) -> Any:
    """Create FastAPI app for self-hosted Cloud GPU VMs (AutoDL / Volcengine / Aliyun / LAN)."""
    from fastapi import Depends, FastAPI, Header, HTTPException

    ws_root = workspace_root.resolve()
    ws_root.mkdir(parents=True, exist_ok=True)
    expected_key = (api_key or os.environ.get("RENDER_CLUSTER_API_KEY") or "").strip()

    def _verify_auth(authorization: Optional[str] = Header(default=None)) -> None:
        if not expected_key:
            return
        token = (authorization or "").replace("Bearer ", "").strip()
        if token != expected_key:
            raise HTTPException(status_code=401, detail="Invalid RENDER_CLUSTER_API_KEY")

    app = FastAPI(title="MC-AutoStudio Cloud GPU Render Worker", version="1.0.0")

    @app.get("/health", dependencies=[Depends(_verify_auth)])
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "blender_ready": blender_exe.is_file(),
            "ffmpeg_ready": ffmpeg_exe.is_file(),
            **detect_worker_gpu_info(),
        }

    @app.post("/v1/assets/check", dependencies=[Depends(_verify_auth)])
    def check_assets(body: Dict[str, Any]) -> Dict[str, Any]:
        digests: Dict[str, str] = body.get("digests") or {}
        missing: List[str] = []
        for rel, want_sha in digests.items():
            try:
                p = _safe_workspace_target(ws_root, rel)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            if not p.is_file() or _sha256_bytes(p.read_bytes()) != want_sha:
                missing.append(rel)
        return {"missing": missing, "cached": len(digests) - len(missing)}

    @app.post("/v1/assets/upload", dependencies=[Depends(_verify_auth)])
    def upload_assets(body: Dict[str, Any]) -> Dict[str, Any]:
        files_b64: Dict[str, str] = body.get("files_b64") or {}
        written = 0
        for rel, b64_s in files_b64.items():
            try:
                dst = _safe_workspace_target(ws_root, rel)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(base64.b64decode(b64_s))
            written += 1
        return {"status": "SYNCED", "files_written": written}

    @app.post("/v1/render-shot", dependencies=[Depends(_verify_auth)])
    def render_shot_endpoint(body: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return execute_cloud_shot_render(
                workspace_root=ws_root,
                blender_exe=blender_exe,
                ffmpeg_exe=ffmpeg_exe,
                manifest=body["manifest"],
                transition_in=str(body.get("transition_in") or "cut"),
                files_b64=body.get("files_b64"),
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


def runpod_handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """RunPod Serverless v2 entrypoint (`runpod.serverless.start({'handler': runpod_handler})`)."""
    inp = job.get("input") or {}
    ws = Path(os.environ.get("BER_WORKSPACE", "/tmp/mc_ber_ws"))
    bl = Path(os.environ.get("BLENDER_BIN", "/opt/blender/blender"))
    ff = Path(os.environ.get("FFMPEG_BIN", shutil.which("ffmpeg") or "/usr/bin/ffmpeg"))
    res = execute_cloud_shot_render(
        workspace_root=ws,
        blender_exe=bl,
        ffmpeg_exe=ff,
        manifest=inp["manifest"],
        transition_in=str(inp.get("transition_in") or "cut"),
        files_b64=inp.get("files_b64"),
    )
    res["channel"] = "serverless_runpod"
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="MC-AutoStudio Cloud GPU Render Worker")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8900)
    parser.add_argument("--workspace", default="./cloud_worker_ws")
    parser.add_argument("--blender", default=os.environ.get("BLENDER_BIN", "./runtime/blender/blender.exe"))
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BIN", "./runtime/ffmpeg/ffmpeg.exe"))
    args = parser.parse_args()

    import uvicorn

    app = create_remote_worker_app(
        workspace_root=Path(args.workspace),
        blender_exe=Path(args.blender),
        ffmpeg_exe=Path(args.ffmpeg),
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
