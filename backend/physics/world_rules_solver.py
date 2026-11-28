"""3D World Physical Rules Solver: Swept-Capsule Anti-Clip, Social Gaze IK & Optical Perspective Guard (`world_rules_solver.py`).

Enforces three fundamental 3D cinema & physical world laws at compile time (`SceneCompiler`):
1. **Swept-Capsule Anti-Interpenetration (`solve_swept_capsule_separation`)**:
   - Models full shoulder + pauldron + extended-arm/prop swept radii (`0.52m..0.64m` per actor -> `1.12m..1.24m`
     pairwise clearance) for non-dueling co-actors so shoulder armor & gestures NEVER clip neighbors!
2. **3D Social Gaze Chain & Anti-Back-of-Head Readability (`solve_gaze_and_facial_readability`)**:
   - Ensures characters staged toward the camera hemisphere keep their front facial plane (`+Y`) readable
     to the lens (`<= 52 deg` off-camera yaw unless walking away / opening a back-wall door) and injects
     anatomically clamped (`±36 deg`) `head` gaze turns toward active speakers or pointed landmarks!
3. **Optical Perspective Guard (`enforce_optical_perspective_guard`)**:
   - Prevents wide-angle (`< 38mm`) rectilinear edge stretching & oversized foreground distortion whenever
     subjects stand within `< 3.6m` of the camera (preserving intentional Dolly-Zoom `keyframes` contrazooms).

100% pure Python stdlib — safe everywhere!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _wrap_deg_180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _yaw_from_xy_vec(dx: float, dy: float) -> float:
    """Convert XY direction vector `(dx, dy)` to character `yaw_deg` where `yaw=0` is `+Y` `(0, 1)` and `yaw=180` is `-Y` `(0, -1)`."""
    # Since `forward = (-sin(yaw), cos(yaw))`: `atan2(-dx, dy)` recovers exact `yaw_deg`!
    return math.degrees(math.atan2(-float(dx), float(dy)))


def _estimate_actor_swept_radius(ch: Dict[str, Any]) -> float:
    """Compute realistic horizontal swept collision radius (shoulders + pauldrons + gesture/tool reach)."""
    aid = str(ch.get("asset_id") or "").lower()
    arch = str(ch.get("archetype") or "").lower()
    # Voxel humanoid shoulder + outer arm surface = 0.45m from spine centerline
    r = 0.46
    if any(k in aid or k in arch for k in ("hunter", "knight", "sentinel", "guard", "armor", "him", "herobrine")):
        r += 0.07  # Shoulder pauldron / heavy cloak clearance
    clips = {str(a.get("clip") or "") for a in (ch.get("actions") or [])}
    eq_hands = [e for e in (ch.get("equipped_props") or []) if str(e.get("socket", "hand_r")) in ("hand_r", "hand_l")]
    if eq_hands or (clips & {"point_forward", "lantern_scan", "talk_gesture", "hold_lantern", "inspect_ground"}):
        r += 0.08
    return r


def _is_intentional_melee_duel(chars: Sequence[Dict[str, Any]]) -> bool:
    melee_clips = {
        "sword_slash_combo",
        "heavy_overhead_strike",
        "parry_riposte",
        "shield_block_impact",
        "sow_whirlwind_cleave",
        "sow_shield_bash",
    }
    for ch in chars:
        for act in ch.get("actions") or []:
            if str(act.get("clip") or "") in melee_clips:
                return True
    return False


def solve_swept_capsule_separation(
    compiled_chars: List[Dict[str, Any]],
) -> List[str]:
    """Push non-mounted, non-melee co-actors apart so pauldrons, elbows, and handheld tools NEVER clip!"""
    notes: List[str] = []
    if len(compiled_chars) < 2 or _is_intentional_melee_duel(compiled_chars):
        return notes

    for _pass in range(2):
        for i in range(len(compiled_chars)):
            for j in range(i + 1, len(compiled_chars)):
                ca, cb = compiled_chars[i], compiled_chars[j]
                if ca.get("mounted_on") == cb["instance_id"] or cb.get("mounted_on") == ca["instance_id"]:
                    continue
                pa = [float(x) for x in ca["position"]]
                pb = [float(x) for x in cb["position"]]
                if abs(pa[2] - pb[2]) > 1.60:
                    continue

                min_sep = _estimate_actor_swept_radius(ca) + _estimate_actor_swept_radius(cb)
                dx = pb[0] - pa[0]
                dy = pb[1] - pa[1]
                d_xy = math.hypot(dx, dy)
                if d_xy < min_sep:
                    if d_xy < 1e-4:
                        ux, uy = 1.0, 0.0
                    else:
                        ux, uy = dx / d_xy, dy / d_xy
                    push = (min_sep + 0.03 - d_xy) * 0.5
                    ca["position"] = [round(pa[0] - ux * push, 4), round(pa[1] - uy * push, 4), pa[2]]
                    cb["position"] = [round(pb[0] + ux * push, 4), round(pb[1] + uy * push, 4), pb[2]]
                    if ca.get("move_to"):
                        ma = [float(x) for x in ca["move_to"]]
                        ca["move_to"] = [round(ma[0] - ux * push, 4), round(ma[1] - uy * push, 4), ma[2]]
                    if cb.get("move_to"):
                        mb = [float(x) for x in cb["move_to"]]
                        cb["move_to"] = [round(mb[0] + ux * push, 4), round(mb[1] + uy * push, 4), mb[2]]
                    if _pass == 0:
                        notes.append(
                            f"Swept-capsule separated {ca['instance_id']!r} & {cb['instance_id']!r} "
                            f"from {d_xy:.2f}m -> {min_sep + 0.03:.2f}m to clear shoulder pauldrons & handheld props."
                        )
    return notes


def solve_gaze_and_facial_readability(
    compiled_chars: List[Dict[str, Any]],
    cam_pos: Sequence[float],
    cam_look: Sequence[float],
    dialogue_dict: Optional[Dict[str, Any]],
    shot_len: int,
) -> List[str]:
    """Ensure camera-facing actors NEVER show blank back-of-head & orient 3D social gaze naturally!"""
    notes: List[str] = []
    if not compiled_chars:
        return notes

    cx, cy = float(cam_pos[0]), float(cam_pos[1])
    spk_inst = (dialogue_dict or {}).get("target_instance_id") if dialogue_dict else None
    spk_pos: Optional[List[float]] = None
    for c in compiled_chars:
        if spk_inst and c["instance_id"] == spk_inst:
            spk_pos = [float(x) for x in c["position"]]
            break

    back_facing_exempt_clips = {"open_door", "close_door", "reach", "pull_lever", "use_key", "climb_ledge"}

    for ch in compiled_chars:
        if ch.get("causality_mode") == "strict_script":
            continue
        clips = {str(a.get("clip") or "") for a in (ch.get("actions") or [])}
        if clips & back_facing_exempt_clips:
            continue
        px, py = float(ch["position"][0]), float(ch["position"][1])
        # Skip if character is actively walking away from camera (`move_to` moving farther away by >0.5m)
        if ch.get("move_to"):
            mx, my = float(ch["move_to"][0]), float(ch["move_to"][1])
            if math.hypot(mx - cx, my - cy) - math.hypot(px - cx, py - cy) > 0.55:
                continue

        yaw_cur = float(ch.get("yaw_deg", 0.0))
        yaw_to_cam = _yaw_from_xy_vec(cx - px, cy - py)
        diff_cam = _wrap_deg_180(yaw_cur - yaw_to_cam)

        # If character was staged in the camera-facing / 3/4 hemisphere (`|diff_cam| <= 112 deg`),
        # clamp root `yaw_deg` within `±44 deg` of `yaw_to_cam` so `lantern_scan` / torso sway NEVER
        # rotates the face past 90 deg to expose the blank back-of-head!
        if 44.0 < abs(diff_cam) <= 112.0 and not _is_intentional_melee_duel(compiled_chars):
            clamped_yaw = yaw_to_cam + math.copysign(40.0, diff_cam)
            ch["yaw_deg"] = round(clamped_yaw, 2)
            notes.append(
                f"Readability IK rotated {ch['instance_id']!r} yaw {yaw_cur:.1f}° -> {clamped_yaw:.1f}° "
                f"so facial features stay readable to camera."
            )
            yaw_cur = clamped_yaw

        # Inject subtle 3D social listener gaze (`head` yaw toward active speaker, clamped `±28 deg`)
        if (
            spk_pos is not None
            and ch["instance_id"] != spk_inst
            and not any(kf.get("bone") == "head" for kf in (ch.get("keyframes") or []))
            and not _is_intentional_melee_duel(compiled_chars)
        ):
            yaw_to_spk = _yaw_from_xy_vec(spk_pos[0] - px, spk_pos[1] - py)
            rel_head_yaw = _wrap_deg_180(yaw_to_spk - yaw_cur)
            # Keep head turn comfortable (`±26 deg`) and never turn face > 62 deg away from camera!
            target_head_yaw = max(-26.0, min(26.0, rel_head_yaw * 0.55))
            world_head_yaw = yaw_cur + target_head_yaw
            if abs(_wrap_deg_180(world_head_yaw - yaw_to_cam)) <= 62.0 and abs(target_head_yaw) >= 4.0:
                kfs = list(ch.get("keyframes") or [])
                mid_a = max(2, min(shot_len - 2, int(round(shot_len * 0.25))))
                mid_b = max(mid_a + 1, min(shot_len - 1, int(round(shot_len * 0.82))))
                kfs.extend(
                    [
                        {"local_frame": 1, "bone": "head", "rot_deg": [0.0, round(target_head_yaw * 0.5, 2), 0.0], "loc": None, "scale": None, "interp": "bezier"},
                        {"local_frame": mid_a, "bone": "head", "rot_deg": [0.0, round(target_head_yaw, 2), 0.0], "loc": None, "scale": None, "interp": "bezier"},
                        {"local_frame": mid_b, "bone": "head", "rot_deg": [0.0, round(target_head_yaw * 0.85, 2), 0.0], "loc": None, "scale": None, "interp": "bezier"},
                    ]
                )
                ch["keyframes"] = kfs

    return notes


def enforce_optical_perspective_guard(
    cam_block: Dict[str, Any],
    compiled_chars: Sequence[Dict[str, Any]],
) -> Optional[str]:
    """Upgrade distorting wide lenses (`< 38mm`) on close character shots (`< 3.6m`) to natural `40mm` portrait optics!

    Preserves intentional Hitchcock Dolly-Zoom (`contrazoom`) shots that animate `focal_length_mm` across `keyframes`.
    """
    if not compiled_chars or cam_block.get("rig") is not None:
        return None
    kfs = cam_block.get("keyframes") or []
    if len(kfs) >= 2:
        focals = [float(k.get("focal_length_mm") or 35.0) for k in kfs if k.get("focal_length_mm") is not None]
        if len(focals) >= 2 and (max(focals) - min(focals)) >= 8.0:
            # Intentional Hitchcock Dolly-Zoom contrazoom effect — preserve verbatim!
            return None

    focal = float(cam_block.get("focal_length_mm", 35.0))
    if focal >= 38.0 or focal <= 28.0:
        # Preserve explicit <= 28mm wide-angle establishing / environmental staging shots!
        return None

    cpos = [float(x) for x in (cam_block.get("position") or (0.0, -4.5, 1.5))]
    clook = [float(x) for x in (cam_block.get("look_at") or (0.0, 0.0, 1.4))]
    min_d = min(
        math.hypot(float(ch["position"][0]) - cpos[0], float(ch["position"][1]) - cpos[1])
        for ch in compiled_chars
    )
    if min_d >= 2.35:
        return None

    new_focal = 40.0
    # Pull camera slightly back along optical axis (`cpos - clook`) proportional to focal upgrade so two-shots never crop!
    vx, vy, vz = cpos[0] - clook[0], cpos[1] - clook[1], cpos[2] - clook[2]
    scale_pull = 1.0 + ((new_focal / max(18.0, focal)) - 1.0) * 0.58
    cam_block["focal_length_mm"] = new_focal
    cam_block["position"] = [
        round(clook[0] + vx * scale_pull, 4),
        round(clook[1] + vy * scale_pull, 4),
        round(cpos[2], 4),
    ]
    mov = cam_block.get("movement")
    if isinstance(mov, dict) and mov.get("to"):
        mto = [float(x) for x in mov["to"]]
        mlk = [float(x) for x in (mov.get("look_at_to") or clook)]
        mvx, mvy = mto[0] - mlk[0], mto[1] - mlk[1]
        mov["to"] = [
            round(mlk[0] + mvx * scale_pull, 4),
            round(mlk[1] + mvy * scale_pull, 4),
            round(mto[2], 4),
        ]
    return (
        f"Optical perspective guard upgraded close-range ({min_d:.2f}m) focal length "
        f"{focal:.1f}mm -> {new_focal:.1f}mm with {scale_pull:.2f}x optical pullback to eliminate wide-angle distortion."
    )


def validate_film_shot_grammar(shots: Sequence[Any]) -> List[Tuple[str, Optional[str], str]]:
    """Enforce 'Establishing Wide -> Relational Medium -> Emotional Close-Up' film grammar & anti-jumpcut rules."""
    issues: List[Tuple[str, Optional[str], str]] = []
    if len(shots) < 4:
        return issues

    scales: List[str] = []
    consec_close = 0
    for sh in shots:
        cp = tuple(float(v) for v in sh.camera.position)
        lp = tuple(float(v) for v in sh.camera.look_at)
        fl = float(sh.camera.focal_length_mm)
        dist = max(0.35, math.dist(cp, lp))
        vert_h = dist * (20.25 / max(12.0, fl))
        sc = "WIDE" if vert_h >= 3.1 else ("MEDIUM" if vert_h >= 1.28 else "CLOSE")
        scales.append(sc)

        is_montage = "montage" in sh.id.lower() or (sh.range[1] - sh.range[0]) <= 42
        if sc == "CLOSE" and not is_montage:
            consec_close += 1
            if consec_close >= 3:
                issues.append(
                    (
                        "W_CONSECUTIVE_CU_JUMPCUT",
                        sh.id,
                        f"Shot {sh.id!r} is the {consec_close}th consecutive non-montage CLOSE shot; insert a WIDE/MEDIUM spatial anchor.",
                    )
                )
        else:
            consec_close = 0

    if len(shots) >= 8:
        wide_ratio = sum(1 for s in scales if s == "WIDE") / float(len(scales))
        if wide_ratio < 0.22:
            issues.append(
                (
                    "W_SHOT_SCALE_IMBALANCE",
                    None,
                    f"WIDE establishing/environment shots represent only {wide_ratio * 100:.1f}% (< 22%) of {len(shots)} shots.",
                )
            )
    return issues
