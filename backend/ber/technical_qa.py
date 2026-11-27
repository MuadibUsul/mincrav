"""Modular Deterministic Technical QA Validator (`backend/ber/technical_qa.py`).

Extracted from `worker.py` so shot completeness, exposure range, SceneInspector BVH cleanliness,
and final MP4 H.264 stream validation stay cohesive and unit-testable in isolation.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class QACheckItem:
    check_id: str
    passed: bool
    shot_id: Optional[str]
    details: str


def mean_luma_png(ffmpeg_exe: Path, png_path: Path) -> float:
    """Measure average grayscale luminance (`0..255`) of a rendered frame PNG via FFmpeg."""
    cmd = [
        str(ffmpeg_exe),
        "-v",
        "error",
        "-i",
        str(png_path.resolve()),
        "-vf",
        "scale=32:32",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=15, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return 0.0
    return sum(proc.stdout) / float(len(proc.stdout))


def evaluate_inspection_qa(insp: Dict[str, Any]) -> tuple[bool, str]:
    """Evaluate one shot `.inspection.json` payload against texture, capsule, and BVH gates."""
    missing_tex = insp.get("missing_textures") or []
    active_cam = insp.get("active_camera")
    interpen = insp.get("interpenetration") or {}
    interpen_clean = bool(interpen.get("clean", True))
    bvh = insp.get("bvh_audit") or {}
    env_cnt = int(bvh.get("env_overlap_count", 0))
    cam_obs_cnt = int(bvh.get("camera_obstruction_count", 0))

    passed = (
        len(missing_tex) == 0
        and active_cam is not None
        and interpen_clean
        and env_cnt == 0
        and cam_obs_cnt == 0
    )
    base_det = (
        f"meshes={insp.get('mesh_count')}, tris={insp.get('triangle_count')}, "
        f"missing_tex={len(missing_tex)}, env_bvh={env_cnt}, cam_obs={cam_obs_cnt}"
    )
    if passed:
        return True, base_det

    fail_reasons: List[str] = []
    if len(missing_tex) > 0:
        fail_reasons.append(f"missing_textures={missing_tex[:3]}")
    if active_cam is None:
        fail_reasons.append("missing_active_camera")
    if not interpen_clean:
        fail_reasons.append(f"interpen={interpen.get('violations', [])[:2]}")
    if env_cnt > 0:
        fail_reasons.append(f"bvh_env={bvh.get('env_overlaps', [])[:2]}")
    if cam_obs_cnt > 0:
        fail_reasons.append(f"cam_obs={bvh.get('camera_obstructions', [])[:2]}")
    return False, f"{base_det} | FAIL: {'; '.join(fail_reasons)}"


def run_project_technical_qa(
    comp: Any,
    build_dir: Path,
    film_mp4: Path,
    ffmpeg_exe: Path,
    ffprobe_exe: Path,
) -> List[QACheckItem]:
    """Run full frame-completeness, luma, inspection BVH, and MP4 container checks."""
    checks: List[QACheckItem] = []

    cache_file = build_dir / "cache_index.json"
    cache_info: Dict[str, Any] = (
        json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}
    )

    for sm in comp.shot_manifests:
        fdir = build_dir / "frames" / sm.shot_id
        insp_file = build_dir / "shots" / f"{sm.shot_id}.inspection.json"
        clip_file = build_dir / "shots" / f"{sm.shot_id}.mp4"
        pngs = sorted(fdir.glob("frame_*.png"))
        c_ent = cache_info.get(sm.shot_id) or {}
        if c_ent.get("frames_pruned") and clip_file.is_file():
            ok_count = len(pngs) >= 1 and all(p.stat().st_size > 256 for p in pngs)
            det_str = f"pruned_mode=True, retained_keyframes={len(pngs)}, clip={clip_file.name}"
        else:
            ok_count = len(pngs) == sm.local_frame_end and all(p.stat().st_size > 256 for p in pngs)
            det_str = f"expected={sm.local_frame_end}, actual={len(pngs)}"
        checks.append(
            QACheckItem(
                check_id="QA_FRAME_SEQUENCE_COMPLETE",
                passed=ok_count,
                shot_id=sm.shot_id,
                details=det_str,
            )
        )

        if pngs:
            sample_idx = min(
                len(pngs) - 1,
                max(0, 1 if c_ent.get("frames_pruned") and len(pngs) >= 2 else int(len(pngs) * 0.35)),
            )
            sample_png = pngs[sample_idx]
            luma = mean_luma_png(ffmpeg_exe, sample_png)
            checks.append(
                QACheckItem(
                    check_id="QA_NON_BLACK_EXPOSURE",
                    passed=2.5 < luma < 252.0,
                    shot_id=sm.shot_id,
                    details=f"sample_frame={sample_png.name}, mean_luma={luma:.2f}",
                )
            )

        if insp_file.is_file():
            insp = json.loads(insp_file.read_text(encoding="utf-8"))
            insp_ok, insp_det = evaluate_inspection_qa(insp)
            checks.append(
                QACheckItem(
                    check_id="QA_SCENE_INSPECTOR_CLEAN",
                    passed=insp_ok,
                    shot_id=sm.shot_id,
                    details=insp_det,
                )
            )

    if ffprobe_exe.is_file() and film_mp4.is_file():
        probe = subprocess.run(
            [
                str(ffprobe_exe),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,nb_read_frames",
                "-of",
                "json",
                str(film_mp4.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        p_data = json.loads(probe.stdout or "{}")
        stream = (p_data.get("streams") or [{}])[0]
        w, h = int(stream.get("width", 0)), int(stream.get("height", 0))
        n_frames = int(stream.get("nb_read_frames", 0))
        exp_w, exp_h = comp.timeline_ir.resolution
        mp4_ok = (
            stream.get("codec_name") == "h264"
            and (w, h) == (exp_w, exp_h)
            and abs(n_frames - comp.timeline_ir.duration_frames) <= 1
        )
        checks.append(
            QACheckItem(
                check_id="QA_FINAL_MP4_PROBE",
                passed=mp4_ok,
                shot_id=None,
                details=f"codec={stream.get('codec_name')}, res={w}x{h}, frames={n_frames}/{comp.timeline_ir.duration_frames}",
            )
        )

    return checks
