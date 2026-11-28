"""Universal 2D Articulated Acting, Gait Cycle, Facial & Lip-Sync Animator (`backend/moho/acting_animator.py`).

Operates on ANY Moho 14 `BoneLayer` matching our universal biped or quadruped templates (`rig_templates.py`),
bringing real Disney 12-Principles 2D animation to Moho 14:
1. `drive_facial_performance(...)`: Real 5-vowel `Mouth_Switch` lip-sync (`UniversalPerformanceTrack`),
   masked `Pupil` gaze tracking + micro-saccades, `Upper_Eyelid`/`Lower_Eyelid` organic blinks & squints,
   `Brow_L/R` emotional slants, and `ear_L/R` expressive poses (airplane ears `飞机耳`, perk, droop!).
2. `animate_tail_slap(...)`: 3-bone overlapping follow-through wave whip & floor slap!
3. `animate_biped_walk(...)` & `animate_quadruped_walk(...)`: Genuine articulated multi-joint leg/arm walk cycles!
4. `animate_jump_and_crash(...)`: Anticipation crouch -> stretch launch -> tumble -> butt-plant squash -> recoil!
5. `animate_acting_gestures(...)`: Emphatic speaking gestures, paw-flailing rage, strategist pointing, panic & bow!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.audio.performance_driver import UniversalPerformanceTrack, build_moho_switch_keys
from backend.moho.document import (
    INTERP_EASE_IN_OUT,
    INTERP_LINEAR,
    INTERP_SMOOTH,
    INTERP_STEP,
    string_channel,
    val_channel,
    vec3_channel,
)


def _find_bone(rig_layer: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    target = name.lower()
    for b in (rig_layer.get("skeleton") or {}).get("bones") or []:
        if str(b.get("name") or "").lower() == target:
            return b
    return None


def _find_layer(root: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    target = name.lower()
    if str(root.get("name") or "").lower() == target:
        return root
    for c in root.get("layers") or []:
        hit = _find_layer(c, name)
        if hit is not None:
            return hit
    return None


def _find_layers_matching(root: Dict[str, Any], predicate) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if predicate(root):
        out.append(root)
    for c in root.get("layers") or []:
        out.extend(_find_layers_matching(c, predicate))
    return out


def set_bone_angle_delta(
    rig_layer: Dict[str, Any],
    bone_name: str,
    frame: int,
    delta_deg: float,
    interp: int = INTERP_SMOOTH,
) -> bool:
    """Add an incremental rotation keyframe (degrees relative to Frame-0 rest pose) to a named bone."""
    bone = _find_bone(rig_layer, bone_name)
    if bone is None:
        return False
    ch = bone.setdefault("anim_angle", val_channel(0.0))
    base_rad = float(ch["val"][0]) if ch.get("val") else 0.0
    target_rad = round(base_rad + math.radians(float(delta_deg)), 6)

    whens: List[int] = list(ch.get("when") or [0])
    vals: List[float] = list(ch.get("val") or [base_rad])
    interps: List[Dict[str, Any]] = list(ch.get("interp") or [])
    if len(interps) < len(whens):
        interps = [{"im": INTERP_SMOOTH, "v1": 0.1, "v2": 0.5, "in": 1, "h": 0, "s": False, "t": 0} for _ in whens]

    fr = int(frame)
    if fr in whens:
        idx = whens.index(fr)
        vals[idx] = target_rad
        interps[idx]["im"] = int(interp)
    else:
        whens.append(fr)
        vals.append(target_rad)
        interps.append({"im": int(interp), "v1": 0.1, "v2": 0.5, "in": 1, "h": 0, "s": False, "t": 0})
    pairs = sorted(zip(whens, vals, interps), key=lambda x: x[0])
    ch["when"] = [p[0] for p in pairs]
    ch["val"] = [p[1] for p in pairs]
    ch["interp"] = [p[2] for p in pairs]
    return True


def _set_layer_vec3_keys(
    layer: Dict[str, Any],
    channel_name: str,
    keys: Sequence[Tuple[int, Tuple[float, float, float], int]],
    relative_to_base: bool = True,
) -> None:
    tr = layer.setdefault("transforms", {})
    ch = tr.get(channel_name)
    base = (0.0, 0.0, 0.0) if channel_name == "translation" else (1.0, 1.0, 1.0)
    if ch and ch.get("val"):
        v0 = ch["val"][0]
        base = (float(v0.get("x", base[0])), float(v0.get("y", base[1])), float(v0.get("z", base[2])))
    abs_keys: List[Tuple[int, Tuple[float, float, float], int]] = []
    for fr, (x, y, z), im in keys:
        if relative_to_base and channel_name == "translation":
            abs_keys.append((int(fr), (round(base[0] + x, 6), round(base[1] + y, 6), round(base[2] + z, 6)), int(im)))
        elif relative_to_base and channel_name == "scale":
            abs_keys.append((int(fr), (round(base[0] * x, 6), round(base[1] * y, 6), round(base[2] * z, 6)), int(im)))
        else:
            abs_keys.append((int(fr), (round(x, 6), round(y, 6), round(z, 6)), int(im)))
    tr[channel_name] = vec3_channel(base, abs_keys)


def _set_layer_rot_keys(layer: Dict[str, Any], keys_deg: Sequence[Tuple[int, float, int]]) -> None:
    tr = layer.setdefault("transforms", {})
    rad_keys = [(int(fr), round(math.radians(float(deg)), 6), int(im)) for fr, deg, im in keys_deg]
    tr["rotation_z"] = val_channel(0.0, rad_keys)


def set_rig_placement(
    rig_layer: Dict[str, Any],
    *,
    pos_keys: Sequence[Tuple[int, Tuple[float, float, float], int]],
    scale_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    rot_keys_deg: Sequence[Tuple[int, float, int]] = (),
    flip_h: bool = False,
) -> None:
    """Position, flip, squash/stretch, or rotate a character rig on the 2D stage."""
    base_sx = -1.0 if flip_h else 1.0
    if pos_keys:
        p0 = pos_keys[0][1]
        rig_layer.setdefault("transforms", {})["translation"] = vec3_channel(p0, pos_keys)
    if scale_keys:
        sc_adj = [(fr, (sx * base_sx, sy, sz), im) for fr, (sx, sy, sz), im in scale_keys]
        rig_layer.setdefault("transforms", {})["scale"] = vec3_channel(sc_adj[0][1], sc_adj)
    elif flip_h:
        rig_layer.setdefault("transforms", {})["scale"] = vec3_channel((base_sx, 1.0, 1.0))
    if rot_keys_deg:
        _set_layer_rot_keys(rig_layer, rot_keys_deg)


def drive_facial_performance(
    rig_layer: Dict[str, Any],
    *,
    performance_track: Optional[UniversalPerformanceTrack | Dict[str, Any]] = None,
    frame_offset: int = 1,
    end_frame: int = 180,
    gaze_keys: Sequence[Tuple[int, Tuple[float, float]]] = (),
    emotion_keys: Sequence[Tuple[int, str]] = (),
    ear_mood_keys: Sequence[Tuple[int, str]] = (),
    roar_frames: Sequence[int] = (),
) -> Dict[str, int]:
    """Drive true 2D facial acting on ANY rig: Mouth_Switch lip-sync, masked Pupil gaze, Eyelids, Brows & Ears!"""
    stats = {"mouth_keys": 0, "blink_keys": 0, "pupil_keys": 0, "ear_keys": 0}
    tr = None
    if performance_track is not None:
        tr = performance_track if isinstance(performance_track, UniversalPerformanceTrack) else UniversalPerformanceTrack.from_dict(performance_track)

    # 1. Drive real `Mouth_Switch` with 5-vowel A/I/U/E/O visemes + roar override!
    mouth_sw = _find_layer(rig_layer, "Mouth_Switch")
    if mouth_sw is not None and tr is not None:
        opts = [str(c.get("name") or "") for c in (mouth_sw.get("layers") or []) if c.get("name")]
        sw_map = build_moho_switch_keys(tr, mouth_options=opts, frame_offset=frame_offset)
        roar_set = set(int(f) for f in roar_frames)
        events: List[Tuple[int, str, int]] = [(1, "mouth_rest", INTERP_STEP)]
        for fr, m_name in sw_map["mouth"]:
            if 1 <= fr <= end_frame:
                eff = "mouth_roar" if (fr in roar_set and "mouth_roar" in opts and m_name != "mouth_rest") else m_name
                events.append((fr, eff, INTERP_STEP))
        # Close mouth cleanly right after speech ends
        end_speech_f = frame_offset + tr.frame_count
        if end_speech_f <= end_frame:
            events.append((end_speech_f, "mouth_rest", INTERP_STEP))
        mouth_sw["switch_keys"] = string_channel("mouth_rest", events)
        stats["mouth_keys"] = len(events)

    # 2. Drive Masked Eye Pupils (smooth gaze tracking + micro-saccades from performance_track!)
    eye_groups = _find_layers_matching(rig_layer, lambda l: l.get("type") == "GroupLayer" and str(l.get("name") or "").lower().startswith("eye_"))
    for eg in eye_groups:
        side = "L" if eg["name"].endswith("_L") else "R"
        sgn = -1.0 if side == "L" else 1.0
        pupil = _find_layer(eg, "Pupil")
        ulid = _find_layer(eg, "Upper_Eyelid")
        llid = _find_layer(eg, "Lower_Eyelid")

        # Measure actual eye radius from `Sclera_Mask` so eyelid travel & gaze scale automatically for ANY rig size!
        eye_ry = 0.028
        sclera = _find_layer(eg, "Sclera_Mask")
        if sclera is not None:
            pts = ((sclera.get("mesh") or {}).get("points") or [])
            ys = [float(p["pos"]["val"][0]["y"]) for p in pts if p.get("pos", {}).get("val")]
            if len(ys) >= 2:
                eye_ry = max(0.008, (max(ys) - min(ys)) * 0.5)
        e_sc = eye_ry / 0.028

        if pupil is not None:
            p_keys: List[Tuple[int, Tuple[float, float, float], int]] = []
            max_px = eye_ry * 0.42
            max_py = eye_ry * 0.36
            if gaze_keys:
                for fr, (gx, gy) in gaze_keys:
                    cx = max(-max_px, min(max_px, gx * e_sc))
                    cy = max(-max_py, min(max_py, gy * e_sc))
                    p_keys.append((fr, (round(cx, 5), round(cy, 5), 0.0), INTERP_SMOOTH))
            elif tr is not None and tr.eye_saccade_xy:
                for fi in range(0, min(tr.frame_count, end_frame), 12):
                    sx, sy = tr.eye_saccade_xy[fi]
                    cx = max(-max_px, min(max_px, sx * 0.022 * e_sc))
                    cy = max(-max_py, min(max_py, sy * 0.018 * e_sc))
                    p_keys.append((frame_offset + fi, (round(cx, 5), round(cy, 5), 0.0), INTERP_SMOOTH))
            if p_keys:
                _set_layer_vec3_keys(pupil, "translation", p_keys, relative_to_base=True)
                stats["pupil_keys"] += len(p_keys)

        # Upper/Lower Eyelids: blend emotion squint + physiological blink dips (proportionally scaled!)
        if ulid is not None:
            u_pos: List[Tuple[int, Tuple[float, float, float], int]] = []
            u_rot: List[Tuple[int, float, int]] = []
            l_pos: List[Tuple[int, Tuple[float, float, float], int]] = []

            def _emotion_lid(em: str) -> Tuple[float, float, float]:
                e = em.lower()
                if e in ("angry", "fierce", "roar"):
                    return (-0.013 * e_sc, 18.0 * sgn, 0.010 * e_sc)   # Sharp V-shaped fierce glare!
                if e in ("smug", "tsundere", "bored"):
                    return (-0.012 * e_sc, -3.0 * sgn, 0.009 * e_sc)   # Half-lidded unimpressed look!
                if e in ("gentle", "happy", "warm"):
                    return (-0.004 * e_sc, -7.0 * sgn, 0.015 * e_sc)   # Warm smiling lower-lid lift!
                if e in ("shock", "panic"):
                    return (0.011 * e_sc, -6.0 * sgn, -0.004 * e_sc)   # Wide open startled eyes!
                if e in ("dazed", "dizzy"):
                    return (-0.014 * e_sc, -12.0 * sgn, 0.012 * e_sc)  # Groggy dazed eyelids!
                return (0.0, 0.0, 0.0)

            for fr, em in (emotion_keys or [(1, "neutral")]):
                uy, ur, ly = _emotion_lid(em)
                u_pos.append((fr, (0.0, uy, 0.0), INTERP_SMOOTH))
                u_rot.append((fr, ur, INTERP_SMOOTH))
                l_pos.append((fr, (0.0, ly, 0.0), INTERP_SMOOTH))

            # Overlay natural blinks from performance_track
            if tr is not None and tr.blink_weight:
                in_blink = False
                for fi, bw in enumerate(tr.blink_weight):
                    fr = frame_offset + fi
                    if fr > end_frame:
                        break
                    if bw >= 0.70 and not in_blink:
                        u_pos.append((max(1, fr - 1), (0.0, 0.0, 0.0), INTERP_LINEAR))
                        u_pos.append((fr, (0.0, -eye_ry * 1.95, 0.0), INTERP_LINEAR))
                        u_pos.append((min(end_frame, fr + 3), (0.0, 0.0, 0.0), INTERP_SMOOTH))
                        in_blink = True
                        stats["blink_keys"] += 1
                    elif bw < 0.2:
                        in_blink = False

            if u_pos:
                _set_layer_vec3_keys(ulid, "translation", u_pos, relative_to_base=True)
            if u_rot:
                _set_layer_rot_keys(ulid, u_rot)
            if llid is not None and l_pos:
                _set_layer_vec3_keys(llid, "translation", l_pos, relative_to_base=True)

    # 3. Drive Independent Eyebrows (`Brow_L`, `Brow_R`)
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        brow = _find_layer(rig_layer, f"Brow_{side}")
        if brow is None or not emotion_keys:
            continue
        b_pos: List[Tuple[int, Tuple[float, float, float], int]] = []
        b_rot: List[Tuple[int, float, int]] = []
        for fr, em in emotion_keys:
            e = em.lower()
            if e in ("angry", "fierce", "roar"):
                b_pos.append((fr, (0.0, -0.012, 0.0), INTERP_SMOOTH))
                b_rot.append((fr, 24.0 * sgn, INTERP_SMOOTH))   # Inner brow drops sharply into V glare!
            elif e in ("shock", "panic"):
                b_pos.append((fr, (0.0, 0.016, 0.0), INTERP_SMOOTH))
                b_rot.append((fr, -14.0 * sgn, INTERP_SMOOTH))
            elif e in ("gentle", "sad", "warm"):
                b_pos.append((fr, (0.0, 0.008, 0.0), INTERP_SMOOTH))
                b_rot.append((fr, -10.0 * sgn, INTERP_SMOOTH))
            else:
                b_pos.append((fr, (0.0, 0.0, 0.0), INTERP_SMOOTH))
                b_rot.append((fr, 0.0, INTERP_SMOOTH))
        _set_layer_vec3_keys(brow, "translation", b_pos, relative_to_base=True)
        _set_layer_rot_keys(brow, b_rot)

    # 4. Drive Independent Ears (`ear_L`, `ear_R` — e.g. 飞机耳 flatten!)
    for fr, mood in ear_mood_keys:
        m = mood.lower()
        if m in ("airplane", "angry", "flatten"):
            l_deg, r_deg = 52.0, -52.0  # Flatten outward/down into iconic 飞机耳!
        elif m in ("perk", "alert", "shock"):
            l_deg, r_deg = -14.0, 14.0  # Snap upright!
        elif m in ("droop", "sad", "guilty"):
            l_deg, r_deg = 32.0, -32.0
        else:
            l_deg, r_deg = 0.0, 0.0
        set_bone_angle_delta(rig_layer, "ear_L", fr, l_deg, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "ear_R", fr, r_deg, INTERP_SMOOTH)
        stats["ear_keys"] += 1

    return stats


def animate_tail_slap(
    rig_layer: Dict[str, Any],
    hit_frames: Sequence[int],
    *,
    intensity: float = 1.0,
) -> None:
    """Animate 3-bone overlapping follow-through wave tail whip & floor slap (`啪！啪！`)."""
    g = float(intensity)
    for hf in hit_frames:
        f = int(hf)
        # Anticipation lift -> whip down -> floor impact rebound with 2-frame overlapping lag per segment!
        set_bone_angle_delta(rig_layer, "tail_1", max(1, f - 9), -38.0 * g, INTERP_EASE_IN_OUT)
        set_bone_angle_delta(rig_layer, "tail_2", max(1, f - 7), -28.0 * g, INTERP_EASE_IN_OUT)
        set_bone_angle_delta(rig_layer, "tail_3", max(1, f - 5), -24.0 * g, INTERP_EASE_IN_OUT)

        set_bone_angle_delta(rig_layer, "tail_1", f, 32.0 * g, INTERP_LINEAR)
        set_bone_angle_delta(rig_layer, "tail_2", f + 2, 36.0 * g, INTERP_LINEAR)
        set_bone_angle_delta(rig_layer, "tail_3", f + 4, 40.0 * g, INTERP_LINEAR)

        set_bone_angle_delta(rig_layer, "tail_1", f + 7, 12.0 * g, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "tail_2", f + 9, -10.0 * g, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "tail_3", f + 11, -18.0 * g, INTERP_SMOOTH)


def animate_quadruped_walk(
    rig_layer: Dict[str, Any],
    *,
    start_f: int,
    end_f: int,
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    step_frames: int = 18,
    flip_h: bool = False,
) -> None:
    """Genuine articulated 4-leg diagonal quadruped walk cycle with knee bend & smooth noble glide!"""
    pos_keys: List[Tuple[int, Tuple[float, float, float], int]] = []
    span = max(1, end_f - start_f)
    half = max(4, step_frames // 2)

    for fr in range(start_f, end_f + 1, max(3, half // 2)):
        u = min(1.0, max(0.0, (fr - start_f) / float(span)))
        phase = ((fr - start_f) / float(step_frames)) * 2.0 * math.pi
        x = start_xy[0] + (end_xy[0] - start_xy[0]) * u
        bob = 0.014 * abs(math.sin(phase))
        pos_keys.append((fr, (round(x, 5), round(start_xy[1] + bob, 5), 0.0), INTERP_SMOOTH))

        # Diagonal gait: (front_R + back_L) in phase, (front_L + back_R) opposite phase!
        s1 = math.sin(phase)
        s2 = math.sin(phase + math.pi)
        set_bone_angle_delta(rig_layer, "front_leg_R", fr, 22.0 * s1, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "front_shin_R", fr, -26.0 * max(0.0, s1), INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "back_leg_L", fr, 20.0 * s1, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "back_shin_L", fr, 22.0 * max(0.0, -s1), INTERP_SMOOTH)

        set_bone_angle_delta(rig_layer, "front_leg_L", fr, 22.0 * s2, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "front_shin_L", fr, -26.0 * max(0.0, s2), INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "back_leg_R", fr, 20.0 * s2, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "back_shin_R", fr, 22.0 * max(0.0, -s2), INTERP_SMOOTH)

        # Gentle noble head stabilization & subtle chest sway
        set_bone_angle_delta(rig_layer, "neck", fr, -3.5 * math.sin(phase * 2.0), INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "head", fr, 3.0 * math.sin(phase * 2.0), INTERP_SMOOTH)

    # Settle cleanly into poised standing posture at `end_f`
    for b in ("front_leg_L", "front_shin_L", "front_leg_R", "front_shin_R", "back_leg_L", "back_shin_L", "back_leg_R", "back_shin_R"):
        set_bone_angle_delta(rig_layer, b, end_f + 4, 0.0, INTERP_EASE_IN_OUT)
    set_rig_placement(rig_layer, pos_keys=pos_keys, flip_h=flip_h)


def animate_acting_gestures(
    rig_layer: Dict[str, Any],
    *,
    start_f: int,
    end_f: int,
    style: str = "fierce",
) -> None:
    """Layer expressive articulated body acting (spine lean, head nod, arms/forearms, tail) onto ANY biped."""
    st = style.lower()
    if st == "fierce":
        # Lean forward aggressively, clench fists & pump arms on emphasis!
        for idx, fr in enumerate(range(start_f, end_f + 1, 14)):
            sgn = 1.0 if idx % 2 == 0 else -1.0
            set_bone_angle_delta(rig_layer, "torso_upper", fr, -7.0 + sgn * 4.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "head", fr, 12.0 - sgn * 4.5, INTERP_SMOOTH)  # Looking UP at cabinet!
            set_bone_angle_delta(rig_layer, "arm_R", fr, 58.0 + sgn * 24.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "forearm_R", fr, 38.0 + sgn * 18.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "arm_L", fr, -42.0 - sgn * 16.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "forearm_L", fr, -34.0, INTERP_SMOOTH)
    elif st == "paw_flail":
        # Fast comedic rage paw-flailing after falling!
        for idx, fr in enumerate(range(start_f, end_f + 1, 6)):
            sgn = 1.0 if idx % 2 == 0 else -1.0
            set_bone_angle_delta(rig_layer, "torso_upper", fr, sgn * 9.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "head", fr, 14.0 - sgn * 6.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "arm_R", fr, 96.0 + sgn * 36.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "forearm_R", fr, 32.0 + sgn * 28.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "arm_L", fr, -96.0 + sgn * 36.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "forearm_L", fr, -32.0 + sgn * 28.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "tail_1", fr, -26.0 + sgn * 20.0, INTERP_LINEAR)
    elif st == "strategist":
        # Mouse Knight commanding & pointing rapier toward high cabinet & stool!
        for idx, fr in enumerate(range(start_f, end_f + 1, 16)):
            sgn = 1.0 if idx % 2 == 0 else -1.0
            set_bone_angle_delta(rig_layer, "torso_upper", fr, -4.0 + sgn * 3.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "head", fr, 6.0 - sgn * 4.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "arm_R", fr, 74.0 + sgn * 18.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "forearm_R", fr, 22.0 + sgn * 10.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "arm_L", fr, -28.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "forearm_L", fr, -52.0, INTERP_SMOOTH)  # Hand on hip / adjusting hat!
            set_bone_angle_delta(rig_layer, "tail_1", fr, 14.0 * sgn, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "tail_2", fr, 18.0 * sgn, INTERP_SMOOTH)
    elif st == "panic":
        # Arms flung wide overhead waving frantically!
        for idx, fr in enumerate(range(start_f, end_f + 1, 5)):
            sgn = 1.0 if idx % 2 == 0 else -1.0
            set_bone_angle_delta(rig_layer, "torso_upper", fr, sgn * 8.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "head", fr, -sgn * 8.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "arm_R", fr, 118.0 + sgn * 24.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "forearm_R", fr, 20.0 + sgn * 16.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "arm_L", fr, -118.0 - sgn * 24.0, INTERP_LINEAR)
            set_bone_angle_delta(rig_layer, "forearm_L", fr, -20.0 - sgn * 16.0, INTERP_LINEAR)
    elif st == "bow":
        # Deep respectful knight's bow (torso bends forward, right arm sweeps to chest!)
        mid = start_f + 14
        hold_end = max(mid + 12, end_f - 14)
        for f_b, ang_t, ang_h, ang_ar in [
            (start_f, 0.0, 0.0, 0.0),
            (mid, -42.0, -14.0, 88.0),
            (hold_end, -42.0, -14.0, 88.0),
            (end_f, 0.0, 0.0, 0.0),
        ]:
            set_bone_angle_delta(rig_layer, "torso_upper", f_b, ang_t, INTERP_EASE_IN_OUT)
            set_bone_angle_delta(rig_layer, "head", f_b, ang_h, INTERP_EASE_IN_OUT)
            set_bone_angle_delta(rig_layer, "arm_R", f_b, ang_ar, INTERP_EASE_IN_OUT)
            set_bone_angle_delta(rig_layer, "forearm_R", f_b, ang_ar * 0.6, INTERP_EASE_IN_OUT)
    else:
        # Organic breathing idle
        for idx, fr in enumerate(range(start_f, end_f + 1, 18)):
            sgn = 1.0 if idx % 2 == 0 else -1.0
            set_bone_angle_delta(rig_layer, "torso_upper", fr, sgn * 2.5, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "head", fr, -sgn * 2.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "tail_1", fr, sgn * 12.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "tail_2", fr, sgn * 16.0, INTERP_SMOOTH)
            set_bone_angle_delta(rig_layer, "tail_3", fr, sgn * 22.0, INTERP_SMOOTH)


def animate_biped_walk(
    rig_layer: Dict[str, Any],
    *,
    start_f: int,
    end_f: int,
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    step_frames: int = 14,
    flip_h: bool = False,
) -> None:
    """Genuine articulated biped walk cycle: alternating leg/shin stride, opposite arm swing & hip bob."""
    pos_keys: List[Tuple[int, Tuple[float, float, float], int]] = []
    span = max(1, end_f - start_f)
    step = max(3, step_frames // 4)

    for fr in range(start_f, end_f + 1, step):
        u = min(1.0, max(0.0, (fr - start_f) / float(span)))
        phase = ((fr - start_f) / float(step_frames)) * 2.0 * math.pi
        x = start_xy[0] + (end_xy[0] - start_xy[0]) * u
        y = start_xy[1] + (end_xy[1] - start_xy[1]) * u + 0.018 * abs(math.sin(phase))
        pos_keys.append((fr, (round(x, 5), round(y, 5), 0.0), INTERP_SMOOTH))

        s1 = math.sin(phase)
        set_bone_angle_delta(rig_layer, "leg_L", fr, 28.0 * s1, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "shin_L", fr, -26.0 * max(0.0, s1), INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "leg_R", fr, -28.0 * s1, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "shin_R", fr, -26.0 * max(0.0, -s1), INTERP_SMOOTH)

        set_bone_angle_delta(rig_layer, "arm_L", fr, -30.0 * s1, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "forearm_L", fr, -18.0 * max(0.0, -s1), INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "arm_R", fr, 30.0 * s1, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "forearm_R", fr, 18.0 * max(0.0, s1), INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "torso_upper", fr, -4.0 + 3.0 * math.cos(phase * 2.0), INTERP_SMOOTH)

    for b in ("leg_L", "shin_L", "leg_R", "shin_R", "arm_L", "forearm_L", "arm_R", "forearm_R", "torso_upper"):
        set_bone_angle_delta(rig_layer, b, end_f + 4, 0.0, INTERP_EASE_IN_OUT)
    set_rig_placement(rig_layer, pos_keys=pos_keys, flip_h=flip_h)


def animate_jump_and_crash(
    rig_layer: Dict[str, Any],
    *,
    start_xy: Tuple[float, float],
    peak_xy: Tuple[float, float],
    land_xy: Tuple[float, float],
    crouch_f: int,
    launch_f: int,
    peak_f: int,
    impact_f: int,
    rebound_f: int,
    flip_h: bool = False,
) -> None:
    """Disney 12-Principles Jump & Comedic Crash:
    Deep knee-bend crouch anticipation -> stretched launch -> mid-air paw scrabble -> heavy butt-plant squash -> recoil!
    """
    sx, sy = start_xy
    px, py = peak_xy
    lx, ly = land_xy

    pos_keys = [
        (1, (sx, sy, 0.0), INTERP_SMOOTH),
        (crouch_f, (sx, sy - 0.025, 0.0), INTERP_EASE_IN_OUT),
        (launch_f, (sx + (px - sx) * 0.25, sy + 0.14, 0.0), INTERP_LINEAR),
        (peak_f, (px, py, 0.0), INTERP_EASE_IN_OUT),
        (peak_f + 6, (px + 0.02, py - 0.04, 0.0), INTERP_LINEAR),
        (impact_f, (lx, ly - 0.02, 0.0), INTERP_LINEAR),
        (impact_f + 5, (lx - 0.03, ly + 0.05, 0.0), INTERP_SMOOTH),
        (rebound_f, (lx - 0.05, ly, 0.0), INTERP_EASE_IN_OUT),
    ]
    scale_keys = [
        (1, (1.0, 1.0, 1.0), INTERP_SMOOTH),
        (crouch_f, (1.16, 0.80, 1.0), INTERP_EASE_IN_OUT),      # Heavy anticipation squash!
        (launch_f, (0.86, 1.22, 1.0), INTERP_LINEAR),           # Explosive upward stretch!
        (peak_f, (0.94, 1.08, 1.0), INTERP_SMOOTH),
        (impact_f, (1.28, 0.70, 1.0), INTERP_LINEAR),           # Massive butt-plant impact squash!
        (impact_f + 6, (0.92, 1.12, 1.0), INTERP_SMOOTH),       # Elastic rebound overshoot!
        (rebound_f, (1.0, 1.0, 1.0), INTERP_EASE_IN_OUT),
    ]
    rot_keys = [
        (1, 0.0, INTERP_SMOOTH),
        (crouch_f, -6.0, INTERP_SMOOTH),
        (launch_f, -14.0, INTERP_LINEAR),
        (peak_f, -22.0, INTERP_SMOOTH),
        (peak_f + 6, 16.0, INTERP_LINEAR),                      # Slipping backwards!
        (impact_f, 34.0, INTERP_LINEAR),                        # Heavy butt-plant tilt!
        (rebound_f, 0.0, INTERP_EASE_IN_OUT),
    ]
    set_rig_placement(rig_layer, pos_keys=pos_keys, scale_keys=scale_keys, rot_keys_deg=rot_keys, flip_h=flip_h)

    # Articulated skeletal choreography matching every phase!
    # 1. Deep crouch anticipation
    set_bone_angle_delta(rig_layer, "torso_upper", crouch_f, -22.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "head", crouch_f, 24.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "arm_R", crouch_f, -45.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "arm_L", crouch_f, 45.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "leg_L", crouch_f, 35.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "leg_R", crouch_f, -35.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "tail_1", crouch_f, -42.0, INTERP_EASE_IN_OUT)

    # 2. Explosive stretched launch reaching arms UP!
    set_bone_angle_delta(rig_layer, "torso_upper", launch_f, 10.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "head", launch_f, 14.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "arm_R", launch_f, 132.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "forearm_R", launch_f, 15.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "arm_L", launch_f, -132.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "forearm_L", launch_f, -15.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "leg_L", launch_f, -18.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "leg_R", launch_f, 18.0, INTERP_LINEAR)

    # 3. Desperate mid-air claw scrabble on cabinet door!
    for idx, sf in enumerate(range(peak_f - 2, peak_f + 8, 2)):
        sgn = 1.0 if idx % 2 == 0 else -1.0
        set_bone_angle_delta(rig_layer, "arm_R", sf, 124.0 + sgn * 28.0, INTERP_LINEAR)
        set_bone_angle_delta(rig_layer, "arm_L", sf, -124.0 + sgn * 28.0, INTERP_LINEAR)
        set_bone_angle_delta(rig_layer, "leg_L", sf, 28.0 * sgn, INTERP_LINEAR)
        set_bone_angle_delta(rig_layer, "leg_R", sf, -28.0 * sgn, INTERP_LINEAR)

    # 4. Butt-plant crash & tail shockwave!
    set_bone_angle_delta(rig_layer, "torso_upper", impact_f, -26.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "head", impact_f, -18.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "arm_R", impact_f, 75.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "arm_L", impact_f, -75.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "leg_L", impact_f, -55.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "leg_R", impact_f, 55.0, INTERP_LINEAR)
    set_bone_angle_delta(rig_layer, "tail_1", impact_f, 55.0, INTERP_LINEAR)

    # 5. Spring back upright!
    for b in ("torso_upper", "head", "leg_L", "leg_R", "shin_L", "shin_R", "tail_1"):
        set_bone_angle_delta(rig_layer, b, rebound_f, 0.0, INTERP_EASE_IN_OUT)


def animate_quadruped_reach_and_lower(
    rig_layer: Dict[str, Any],
    *,
    reach_start_f: int,
    grip_f: int,
    lower_done_f: int,
) -> None:
    """Effortless tall quadruped reach-up to high cabinet shelf, smooth mouth grip, and gentle lower down!"""
    # Rest before reach
    for b in ("pelvis", "spine_mid", "chest", "neck", "head", "front_leg_L", "front_leg_R"):
        set_bone_angle_delta(rig_layer, b, reach_start_f, 0.0, INTERP_EASE_IN_OUT)

    # Graceful rear-up / tall reach toward high shelf (front paws lightly rest on counter edge!)
    set_bone_angle_delta(rig_layer, "pelvis", grip_f, 18.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "spine_mid", grip_f, 14.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "chest", grip_f, 8.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "neck", grip_f, 12.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "head", grip_f, -14.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "front_leg_L", grip_f, 36.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "front_shin_L", grip_f, -44.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "front_leg_R", grip_f, 42.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "front_shin_R", grip_f, -48.0, INTERP_EASE_IN_OUT)

    # Hold grip briefly, then smoothly lower down to floor!
    hold_f = grip_f + 10
    for b, deg in [
        ("pelvis", 18.0), ("spine_mid", 14.0), ("chest", 8.0), ("neck", 12.0), ("head", -14.0),
        ("front_leg_L", 36.0), ("front_shin_L", -44.0), ("front_leg_R", 42.0), ("front_shin_R", -48.0),
    ]:
        set_bone_angle_delta(rig_layer, b, hold_f, deg, INTERP_SMOOTH)

    for b in ("pelvis", "spine_mid", "chest", "neck", "head", "front_leg_L", "front_shin_L", "front_leg_R", "front_shin_R"):
        set_bone_angle_delta(rig_layer, b, lower_done_f, 0.0, INTERP_EASE_IN_OUT)

    # Open mouth cleanly to grip jar at `grip_f`, hold closed around lid!
    mouth_sw = _find_layer(rig_layer, "Mouth_Switch")
    if mouth_sw is not None:
        mouth_sw["switch_keys"] = string_channel(
            "mouth_rest",
            [
                (1, "mouth_rest", INTERP_STEP),
                (max(1, grip_f - 6), "mouth_a", INTERP_STEP),
                (grip_f + 2, "mouth_u", INTERP_STEP),
                (lower_done_f, "mouth_rest", INTERP_STEP),
            ],
        )


def animate_quadruped_sit(
    rig_layer: Dict[str, Any],
    *,
    start_f: int,
    end_f: int,
    happy_tail_wag: bool = True,
) -> None:
    """Noble poised quadruped bodyguard stance (all 4 paws grounded cleanly!) + subtle happy bobbed-tail wag!"""
    set_bone_angle_delta(rig_layer, "pelvis", start_f, 2.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "spine_mid", start_f, 2.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "chest", start_f, 3.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "neck", start_f, 6.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "head", start_f, -8.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "back_leg_L", start_f, 10.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "back_shin_L", start_f, -12.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "back_leg_R", start_f, 8.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "back_shin_R", start_f, -10.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "front_leg_L", start_f, -4.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "front_shin_L", start_f, 2.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "front_leg_R", start_f, -3.0, INTERP_EASE_IN_OUT)
    set_bone_angle_delta(rig_layer, "front_shin_R", start_f, 2.0, INTERP_EASE_IN_OUT)

    if happy_tail_wag:
        for idx, fr in enumerate(range(start_f, end_f + 1, 6)):
            sgn = 1.0 if idx % 2 == 0 else -1.0
            set_bone_angle_delta(rig_layer, "tail_1", fr, 12.0 + sgn * 16.0, INTERP_SMOOTH)
            if idx % 3 == 0:
                set_bone_angle_delta(rig_layer, "chest", fr, 3.0 + sgn * 1.8, INTERP_SMOOTH)


def animate_chewing(
    rig_layer: Dict[str, Any],
    *,
    start_f: int,
    end_f: int,
    speech_start_f: Optional[int] = None,
    guilty_glance_xy: Optional[Tuple[float, float]] = None,
) -> None:
    """Comedic happy munching animation (mouth chew cycle + head/cheek bob + optional guilty sideways pupil dart!)."""
    chew_until = min(end_f, (speech_start_f - 2) if speech_start_f is not None else end_f)
    mouth_sw = _find_layer(rig_layer, "Mouth_Switch")
    if mouth_sw is not None and speech_start_f is None:
        ev: List[Tuple[int, str, int]] = [(1, "mouth_rest", INTERP_STEP)]
        cycle = ("mouth_u", "mouth_a", "mouth_o", "mouth_u")
        for idx, fr in enumerate(range(start_f, chew_until + 1, 4)):
            ev.append((fr, cycle[idx % len(cycle)], INTERP_STEP))
        mouth_sw["switch_keys"] = string_channel("mouth_rest", ev)

    for idx, fr in enumerate(range(start_f, chew_until + 1, 6)):
        sgn = 1.0 if idx % 2 == 0 else -1.0
        set_bone_angle_delta(rig_layer, "head", fr, -10.0 + sgn * 5.0, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "torso_upper", fr, -8.0 + sgn * 2.5, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "arm_R", fr, 66.0 + sgn * 16.0, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "forearm_R", fr, 46.0 + sgn * 12.0, INTERP_SMOOTH)
        set_bone_angle_delta(rig_layer, "tail_1", fr, 12.0 * sgn, INTERP_SMOOTH)

    if guilty_glance_xy is not None:
        gx, gy = guilty_glance_xy
        eye_groups = _find_layers_matching(rig_layer, lambda l: l.get("type") == "GroupLayer" and str(l.get("name") or "").lower().startswith("eye_"))
        for eg in eye_groups:
            pupil = _find_layer(eg, "Pupil")
            if pupil is not None:
                _set_layer_vec3_keys(
                    pupil,
                    "translation",
                    [
                        (start_f, (0.0, -0.008, 0.0), INTERP_SMOOTH),
                        (start_f + 18, (gx, gy, 0.0), INTERP_SMOOTH),
                        (min(end_f, start_f + 46), (gx, gy, 0.0), INTERP_SMOOTH),
                        (min(end_f, start_f + 56), (0.0, -0.005, 0.0), INTERP_SMOOTH),
                    ],
                    relative_to_base=True,
                )
