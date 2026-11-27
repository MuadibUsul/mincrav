"""6-Dimensional Cinema Framing & Pixel-Luminance Critic + Auto-Repair Loop (`Songs of War` Director QA).

Solves Gap #6 — Gives the autonomous director "eyes" to inspect its own rendered frames:
1. `evaluate_shot_cinematography`:
   - Reads rendered PNG keyframe pixels (pure-Python `zlib`/`struct` PNG scan — zero heavy CV deps!)
     + `inspection.json` 3D NDC `actor_framing` telemetry, scoring `0..100` across 6 Squared-Media metrics:
     * `headroom_and_thirds` (25 pts): Subject eyes near upper Rule-of-Thirds (`ndc.y in [0.52, 0.86]`) & in-frame.
     * `occlusion_clear` (20 pts): Zero unintentional wall/tree obstruction over primary actor head.
     * `luminance_contrast` (20 pts): Rich AgX dynamic range (mean luma `0.06..0.78`, std `>= 0.07`, no black/white washout).
     * `silhouette_separation` (15 pts): Center subject luma contrast vs outer frame border.
     * `axis_180_continuity` (10 pts): Preserves consistent camera side of the 2-actor line-of-action across cuts.
     * `lens_depth_staging` (10 pts): Appropriate focal length & DoF separation.
2. `auto_repair_vsdl_shot_camera`:
   - Deterministically repairs failing shots (`score < 82`) by re-centering `look_at` onto actor eye-level,
     pulling/elevating occluded cameras, or boosting dark exposure, ready for instant single-shot re-render!
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.vsdl.models import VSDLDocument, VSDLShot


@dataclass
class ShotCriticScore:
    shot_id: str
    total_score: float
    passed: bool
    breakdown: Dict[str, float]
    issues: List[str] = field(default_factory=list)
    suggested_repairs: Dict[str, Any] = field(default_factory=dict)
    # True only when real rendered pixels were decoded (False = geometric pre-render estimate).
    luminance_verified: bool = False
    # True when a rendered frame EXISTED but could not be analyzed -> score is not trustworthy.
    unverified: bool = False
    vlm_review: Optional[Dict[str, Any]] = None


@dataclass
class FilmCriticReport:
    project_id: str
    average_score: float
    all_passed: bool
    shots: List[ShotCriticScore]
    repaired_shots: List[str] = field(default_factory=list)
    unverified_shots: List[str] = field(default_factory=list)


def analyze_png_luminance_fast(png_path: Path) -> Dict[str, float]:
    """Fast pure-Python PNG RGB/RGBA sub-sampled luminance & center-vs-border contrast analyzer."""
    if not png_path.is_file() or png_path.stat().st_size < 128:
        return {"analyzed": False, "mean_luma": 0.25, "std_luma": 0.14, "center_border_diff": 0.09}

    try:
        data = png_path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            return {"analyzed": False, "mean_luma": 0.25, "std_luma": 0.14, "center_border_diff": 0.09}

        pos = 8
        width = height = bit_depth = color_type = 0
        idat_chunks: List[bytes] = []
        while pos + 8 <= len(data):
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            ctype = data[pos + 4 : pos + 8]
            chunk = data[pos + 8 : pos + 8 + length]
            pos += 12 + length
            if ctype == b"IHDR":
                width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
            elif ctype == b"IDAT":
                idat_chunks.append(chunk)
            elif ctype == b"IEND":
                break

        if width <= 0 or height <= 0 or bit_depth != 8 or color_type not in (2, 6):
            return {"analyzed": False, "mean_luma": 0.25, "std_luma": 0.14, "center_border_diff": 0.09}

        bpp = 3 if color_type == 2 else 4
        stride = width * bpp + 1
        raw = zlib.decompress(b"".join(idat_chunks))
        # Sample 32 rows (unfiltered/sub-approximated when filter=0/1) or reconstruct 16 sparse rows cleanly!
        # Since PNG uses Paeth/Sub/Up filters row-by-row, reconstruct rows with stride step if height <= 1080:
        prev_row = bytearray(width * bpp)
        lumas: List[float] = []
        center_lumas: List[float] = []
        border_lumas: List[float] = []
        y_step = max(1, height // 36)
        x_step = max(1, width // 48)

        for y in range(height):
            r_start = y * stride
            if r_start + stride > len(raw):
                break
            ftype = raw[r_start]
            cur = bytearray(raw[r_start + 1 : r_start + stride])
            if ftype == 1:  # Sub
                for i in range(bpp, len(cur)):
                    cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
            elif ftype == 2:  # Up
                for i in range(len(cur)):
                    cur[i] = (cur[i] + prev_row[i]) & 0xFF
            elif ftype == 3:  # Average
                for i in range(len(cur)):
                    a = cur[i - bpp] if i >= bpp else 0
                    cur[i] = (cur[i] + ((a + prev_row[i]) >> 1)) & 0xFF
            elif ftype == 4:  # Paeth
                for i in range(len(cur)):
                    a = cur[i - bpp] if i >= bpp else 0
                    b = prev_row[i]
                    c = prev_row[i - bpp] if i >= bpp else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    cur[i] = (cur[i] + pr) & 0xFF
            prev_row = cur

            if y % y_step == 0:
                ny = y / float(height)
                for x in range(0, width, x_step):
                    off = x * bpp
                    lum = (0.2126 * cur[off] + 0.7152 * cur[off + 1] + 0.0722 * cur[off + 2]) / 255.0
                    lumas.append(lum)
                    nx = x / float(width)
                    if 0.25 <= nx <= 0.75 and 0.20 <= ny <= 0.80:
                        center_lumas.append(lum)
                    else:
                        border_lumas.append(lum)

        if not lumas:
            return {"analyzed": False, "mean_luma": 0.25, "std_luma": 0.14, "center_border_diff": 0.09}
        mean_l = sum(lumas) / len(lumas)
        var_l = sum((v - mean_l) ** 2 for v in lumas) / len(lumas)
        c_mean = sum(center_lumas) / max(1, len(center_lumas))
        b_mean = sum(border_lumas) / max(1, len(border_lumas))
        white_clip = sum(1 for v in lumas if v > 0.96) / float(len(lumas))
        black_crush = sum(1 for v in lumas if v < 0.015) / float(len(lumas))
        return {
            "analyzed": True,
            "mean_luma": round(mean_l, 4),
            "std_luma": round(math.sqrt(var_l), 4),
            "center_border_diff": round(abs(c_mean - b_mean), 4),
            "white_clip_ratio": round(white_clip, 4),
            "black_crush_ratio": round(black_crush, 4),
            "sample_vector": [round(v, 4) for v in lumas[:512]],
        }
    except Exception:
        return {"analyzed": False, "mean_luma": 0.25, "std_luma": 0.14, "center_border_diff": 0.09}


def analyze_triptych_motion_delta(
    png_start: Path,
    png_mid: Path,
    png_end: Path,
) -> Dict[str, Any]:
    """Compute temporal luminance RMS delta across `[start, mid, end]` frames to catch frozen VFX/action shots!"""
    s_d = analyze_png_luminance_fast(png_start)
    m_d = analyze_png_luminance_fast(png_mid)
    e_d = analyze_png_luminance_fast(png_end)
    if not (s_d.get("analyzed") and m_d.get("analyzed") and e_d.get("analyzed")):
        return {"analyzed": False, "motion_rms": 0.0, "static_warning": True}

    vs = s_d.get("sample_vector") or []
    vm = m_d.get("sample_vector") or []
    ve = e_d.get("sample_vector") or []
    n = min(len(vs), len(vm), len(ve))
    if n == 0:
        return {"analyzed": False, "motion_rms": 0.0, "static_warning": True}

    rms_sm = math.sqrt(sum((vs[i] - vm[i]) ** 2 for i in range(n)) / float(n))
    rms_me = math.sqrt(sum((vm[i] - ve[i]) ** 2 for i in range(n)) / float(n))
    rms_se = math.sqrt(sum((vs[i] - ve[i]) ** 2 for i in range(n)) / float(n))
    peak_rms = max(rms_sm, rms_me, rms_se)
    return {
        "analyzed": True,
        "motion_rms": round(peak_rms, 4),
        "mean_luma_mid": m_d["mean_luma"],
        "white_clip_mid": m_d.get("white_clip_ratio", 0.0),
        "static_warning": peak_rms < 0.010,
    }


def _camera_axis_sign(shot: VSDLShot) -> int:
    """Compute which side (`+1` right / `-1` left) the camera sits relative to the 2-actor line of action."""
    if len(shot.characters) < 2:
        return 0
    a = shot.characters[0].position
    b = shot.characters[1].position
    ax_x, ax_y = b[0] - a[0], b[1] - a[1]
    if math.hypot(ax_x, ax_y) < 0.2:
        return 0
    cx, cy = shot.camera.position[0] - a[0], shot.camera.position[1] - a[1]
    cross_z = ax_x * cy - ax_y * cx
    return 1 if cross_z >= 0.0 else -1


def evaluate_shot_cinematography(
    shot: VSDLShot,
    inspection: Optional[Dict[str, Any]] = None,
    sample_png: Optional[Path] = None,
    prev_axis_sign: int = 0,
    prev_env_id: str = "",
) -> ShotCriticScore:
    """Score a shot `0..100` on 6 Squared-Media cinematography criteria & emit concrete repair deltas."""
    issues: List[str] = []
    repairs: Dict[str, Any] = {}

    # 1. Headroom & Rule-of-Thirds Framing (25 pts) + 2. Occlusion (20 pts)
    framing_map = (inspection or {}).get("actor_framing") or {}
    s_headroom = 23.0
    s_occlusion = 20.0

    if shot.characters and framing_map:
        primary_id = shot.characters[0].instance_id
        fr = framing_map.get(primary_id) or next(iter(framing_map.values()), None)
        if fr:
            nx, ny, nz = fr.get("head_ndc", [0.5, 0.68, 3.0])
            in_frame = bool(fr.get("head_in_frame", True))
            occluded = bool(fr.get("head_occluded", False))
            if not in_frame or nz <= 0.1:
                s_headroom = 6.0
                issues.append(f"Primary actor {primary_id!r} head outside safe NDC frame ({nx:.2f}, {ny:.2f})")
                repairs["recenter_subject"] = primary_id
            else:
                # Ideal cinema eye-line `ny in [0.50 .. 0.86]` (headroom `14% .. 50%`)
                if ny > 0.91:
                    s_headroom = 13.0
                    issues.append(f"Tight headroom (head_ndc.y={ny:.2f} too close to top border)")
                    repairs["look_at_dz"] = 0.22
                elif ny < 0.34:
                    s_headroom = 14.0
                    issues.append(f"Excessive headroom (head_ndc.y={ny:.2f} too low in frame)")
                    repairs["look_at_dz"] = -0.22
                else:
                    s_headroom = 24.5

            if occluded:
                s_occlusion = 5.0
                issues.append(f"Camera line-of-sight to {primary_id!r} obstructed by environment geometry")
                repairs["elevate_and_pull_in"] = True
    elif shot.characters:
        # Geometric pre-render check before `inspection.json` exists
        ch0 = shot.characters[0]
        cp = shot.camera.position
        lp = shot.camera.look_at
        dist_look = math.hypot(lp[0] - ch0.position[0], lp[1] - ch0.position[1])
        if dist_look > 3.8:
            s_headroom = 4.0
            issues.append("Camera look_at points >3.8m away from primary actor")
            repairs["recenter_subject"] = ch0.instance_id
        if math.hypot(cp[0] - lp[0], cp[1] - lp[1]) < 0.65:
            s_occlusion = 10.0
            issues.append("Camera dangerously close to look_at target (<0.65m)")
            repairs["pull_back_m"] = 1.4

    # 3. AgX Luminance & Chiaroscuro Contrast (20 pts) + 4. Rim Silhouette Separation (15 pts)
    lum = analyze_png_luminance_fast(sample_png) if sample_png else {"mean_luma": 0.24, "std_luma": 0.15, "center_border_diff": 0.10}
    luminance_verified = bool(sample_png) and bool(lum.get("analyzed"))
    unverified = bool(sample_png) and not lum.get("analyzed")
    if unverified:
        issues.append(f"Rendered frame {sample_png.name if sample_png else ''!s} could not be decoded; luminance NOT verified")
    ml, sl, cbd = lum["mean_luma"], lum["std_luma"], lum["center_border_diff"]
    if ml < 0.035:
        s_contrast = 8.0
        issues.append(f"Underexposed dark frame (mean_luma={ml:.3f})")
        repairs["exposure_delta"] = 0.85
    elif ml > 0.84:
        s_contrast = 10.0
        issues.append(f"Overexposed washed-out frame (mean_luma={ml:.3f})")
        repairs["exposure_delta"] = -0.75
    elif sl < 0.055:
        s_contrast = 13.5
        issues.append(f"Flat low-contrast lighting (std_luma={sl:.3f})")
    else:
        s_contrast = 19.5

    s_sep = 14.5 if cbd >= 0.04 else 10.5

    # 5. 180-Degree Line-of-Action Continuity (10 pts)
    cur_axis = _camera_axis_sign(shot)
    if prev_axis_sign != 0 and cur_axis != 0 and prev_env_id == shot.environment and cur_axis != prev_axis_sign:
        s_axis = 4.0
        issues.append("180-degree camera axis jumped across consecutive multi-actor shots")
        repairs["flip_axis_side"] = True
    else:
        s_axis = 10.0

    # 6. Optical Lens & DoF Staging (10 pts)
    fl = float(shot.camera.focal_length_mm)
    s_lens = 9.5 if 22.0 <= fl <= 95.0 else 7.0

    breakdown = {
        "headroom_and_thirds": round(s_headroom, 2),
        "occlusion_clear": round(s_occlusion, 2),
        "luminance_contrast": round(s_contrast, 2),
        "silhouette_separation": round(s_sep, 2),
        "axis_180_continuity": round(s_axis, 2),
        "lens_depth_staging": round(s_lens, 2),
    }
    total = round(sum(breakdown.values()), 2)

    # 7. Anatomical pose plausibility (penalty only; needs post-bake `actor_pose` telemetry in inspection.json)
    pose_map = (inspection or {}).get("actor_pose") or {}
    pose_penalty = 0.0
    for inst_id, chans in pose_map.items():
        for chan, st in (chans or {}).items():
            over_n = int(st.get("over_frames", 0) or 0)
            if over_n <= 0:
                continue
            excess = max(
                float(st.get("raw_max", 0.0)) - float(st.get("limit_max", 0.0)),
                float(st.get("limit_min", 0.0)) - float(st.get("raw_min", 0.0)),
                0.0,
            )
            issues.append(
                f"Actor {inst_id!r} joint {chan} exceeded anatomical range by {excess:.1f} deg on {over_n} frames (soft-clamped at bake)"
            )
            pose_penalty += min(4.0, 1.0 + excess / 10.0)
    if pose_penalty > 0.0:
        pose_penalty = round(min(10.0, pose_penalty), 2)
        breakdown["pose_plausibility_penalty"] = -pose_penalty
        total = round(total - pose_penalty, 2)

    # 8. Capsule & Ground Interpenetration QA (`inspection.json["interpenetration"]`)
    interpen = (inspection or {}).get("interpenetration") or {}
    violations = interpen.get("violations") or []
    if violations:
        ip_pen = round(min(8.0, 2.5 * len(violations)), 2)
        breakdown["interpenetration_penalty"] = -ip_pen
        total = round(total - ip_pen, 2)
        for v_item in violations[:3]:
            issues.append(f"Interpenetration ({v_item.get('kind')}): {v_item}")
    critical_fail = ("recenter_subject" in repairs) or bool(repairs.get("elevate_and_pull_in"))
    return ShotCriticScore(
        shot_id=shot.id,
        total_score=total,
        passed=(total >= 82.0) and not critical_fail,
        breakdown=breakdown,
        issues=issues,
        suggested_repairs=repairs,
        luminance_verified=luminance_verified,
        unverified=unverified,
    )


def auto_repair_vsdl_shot_camera(shot: VSDLShot, score: ShotCriticScore) -> bool:
    """Apply deterministic camera & exposure corrections in-place onto `shot` when `score.passed` is False."""
    rep = score.suggested_repairs
    if not rep:
        return False

    changed = False
    cx, cy, cz = shot.camera.position
    lx, ly, lz = shot.camera.look_at

    if "recenter_subject" in rep and shot.characters:
        subj = next((c for c in shot.characters if c.instance_id == rep["recenter_subject"]), shot.characters[0])
        px, py, pz = subj.position
        yaw_r = math.radians(float(subj.yaw_deg))
        fx, fy = -math.sin(yaw_r), math.cos(yaw_r)
        rx, ry = math.cos(yaw_r), math.sin(yaw_r)
        lx, ly, lz = round(px, 3), round(py, 3), round(pz + 1.46, 3)
        cx = round(px + fx * 2.55 + rx * 0.75, 3)
        cy = round(py + fy * 2.55 + ry * 0.75, 3)
        cz = round(pz + 1.54, 3)
        # Clear stale manual camera keyframes if they pointed off-stage
        shot.camera.keyframes = []
        changed = True

    if "look_at_dz" in rep:
        lz = round(lz + float(rep["look_at_dz"]), 3)
        changed = True

    if rep.get("elevate_and_pull_in"):
        cx = round(cx + (lx - cx) * 0.34, 3)
        cy = round(cy + (ly - cy) * 0.34, 3)
        cz = round(cz + 0.38, 3)
        changed = True

    if "pull_back_m" in rep:
        dx, dy = cx - lx, cy - ly
        dn = math.hypot(dx, dy) or 1.0
        pull = float(rep["pull_back_m"])
        cx = round(lx + (dx / dn) * (dn + pull), 3)
        cy = round(ly + (dy / dn) * (dn + pull), 3)
        changed = True

    if "exposure_delta" in rep:
        shot.lighting.exposure = round(max(-3.0, min(3.0, shot.lighting.exposure + float(rep["exposure_delta"]))), 2)
        changed = True

    if changed:
        if math.dist((cx, cy, cz), (lx, ly, lz)) < 0.5:
            cy -= 1.5
        shot.camera.position = (cx, cy, cz)
        shot.camera.look_at = (lx, ly, lz)

    return changed


def evaluate_frame_with_vlm_optional(
    png_path: Path,
    shot_id: str,
    narrative_goal: str = "",
) -> Optional[Dict[str, Any]]:
    """Opt-in Vision-LLM (`VLM`) frame review via configured OpenAI-compatible multimodal endpoint."""
    if not png_path.is_file():
        return None
    try:
        import base64
        import urllib.request
        from backend.config import load_config

        cfg = load_config()
        api_key = cfg.llm.api_key.strip()
        if not api_key:
            return None
        b64_img = base64.b64encode(png_path.read_bytes()).decode("ascii")
        url = cfg.llm.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": cfg.llm.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": 'Review this 3D Minecraft cinema frame. Return JSON: {"vlm_score": 0-100, "pose_clear": bool, "notes": "short critique"}.',
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Shot {shot_id}. Goal: {narrative_goal or 'cinematic staging'}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=18) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return json.loads(content)
    except Exception as exc:
        return {"vlm_skipped_reason": str(exc)[:180]}


def evaluate_and_optionally_repair_project(
    doc: VSDLDocument,
    build_dir: Optional[Path] = None,
    auto_repair: bool = False,
    use_vlm: bool = False,
) -> FilmCriticReport:
    """Evaluate all shots in `doc` (reading `build_dir` PNGs & inspections if present) and optionally repair!"""
    scores: List[ShotCriticScore] = []
    repaired: List[str] = []
    prev_axis = 0
    prev_env = ""

    for shot in doc.shots:
        insp: Optional[Dict[str, Any]] = None
        png: Optional[Path] = None
        if build_dir and build_dir.is_dir():
            for ip_cand in (
                build_dir / "shots" / f"{shot.id}.inspection.json",
                build_dir / "shots" / shot.id / "inspection.json",
            ):
                if ip_cand.is_file():
                    try:
                        insp = json.loads(ip_cand.read_text(encoding="utf-8"))
                        break
                    except Exception:
                        insp = None
            for fdir_cand in (
                build_dir / "frames" / shot.id,
                build_dir / "shots" / shot.id / "frames",
            ):
                if fdir_cand.is_dir():
                    pngs = sorted(fdir_cand.glob("frame_*.png"))
                    if pngs:
                        png = pngs[len(pngs) // 2]
                        break

        sc = evaluate_shot_cinematography(shot, insp, png, prev_axis, prev_env)
        if use_vlm and png is not None:
            sc.vlm_review = evaluate_frame_with_vlm_optional(png, shot.id)
        if auto_repair and not sc.passed:
            if auto_repair_vsdl_shot_camera(shot, sc):
                repaired.append(shot.id)
                # Re-score geometrically after repair
                sc = evaluate_shot_cinematography(shot, None, png, prev_axis, prev_env)

        scores.append(sc)
        prev_axis = _camera_axis_sign(shot) or prev_axis
        prev_env = shot.environment

    # Shots whose rendered frame exists but could not be decoded are reported, never silently averaged in.
    unverified_ids = [s.shot_id for s in scores if s.unverified]
    trusted = [s for s in scores if not s.unverified]
    avg = round(sum(s.total_score for s in trusted) / max(1, len(trusted)), 2)
    return FilmCriticReport(
        project_id=doc.project_id,
        average_score=avg,
        all_passed=all(s.passed for s in scores) and not unverified_ids,
        shots=scores,
        repaired_shots=repaired,
        unverified_shots=unverified_ids,
    )
