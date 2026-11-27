"""Layer 1B & Layer 3: Continuous 24fps Neuromuscular Curve Synthesizer & Kinetic Whip Cascade.

Replaces stiff 3-point linear/auto-bezier tables with continuous per-frame (`24fps`) biomechanical
curves governed by:
1. Minimum-Jerk (`10u^3 - 15u^4 + 6u^5`) neuromuscular transitions.
2. Successive Breaking of Joints (Kinetic Whip Phase-Cascade):
   `pelvis (0f) -> torso (+2f) -> neck (+3.5f) -> head (+5f)` and `torso -> arm (+2.5f) -> forearm (+4.5f)`.
3. Asymmetric Strike Velocity Profiling: slow coil anticipation -> maximum angular velocity RIGHT
   THROUGH impact (zero pre-impact deceleration!) -> under-damped harmonic spring settle!
4. Figure-8 3D Limb Arcs: couples shoulder abduction (`axis 2`) 90-deg out of phase with pitch (`axis 0`)
   so arms and weapons trace living curved arcs rather than flat hinge chops!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.motion.biped_ik_and_com import min_jerk

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _whip_impulse(u: float, u_peak: float = 0.44, anticipation: float = 0.22) -> float:
    """Asymmetric martial-arts strike profile in `[0, 1]`:
    - `0 .. 0.55*u_peak`: slow coil wind-up (`-anticipation`)
    - `0.55*u_peak .. u_peak`: explosive power acceleration (`t^2.4` fast crossing, NO slow-in before hit!)
    - `u_peak .. 1.0`: under-damped harmonic spring overshoot & smooth settle back to guard.
    """
    u = max(0.0, min(1.0, u))
    u_coil = u_peak * 0.56
    if u <= u_coil:
        s = min_jerk(u / max(1e-4, u_coil))
        return -anticipation * s
    if u <= u_peak:
        # Accelerating power stroke (`s^2.15` hits `1.0` at maximum velocity!)
        s = (u - u_coil) / max(1e-4, u_peak - u_coil)
        return -anticipation + (1.0 + anticipation) * (s ** 2.15)
    # Under-damped spring follow-through & recovery
    w = (u - u_peak) / max(1e-4, 1.0 - u_peak)
    overshoot = 0.16 * math.exp(-w * 4.2) * math.sin(w * math.pi * 2.2)
    recover = min_jerk(max(0.0, (w - 0.18) / 0.82))
    return (1.0 + overshoot) * (1.0 - 0.72 * recover)


def _try_load_baked_mocap(clip_name: str, n_frames: int, loop: bool, project_root: Path) -> Optional[Dict[str, Dict[int, List[float]]]]:
    anim_file = project_root / "assets" / "motions" / "mocap_baked" / f"{clip_name}.anim.json"
    if not anim_file.is_file():
        return None
    try:
        data = json.loads(anim_file.read_text(encoding="utf-8"))
        src_count = int(data.get("frame_count", 1))
        raw_bones = data.get("bone_rot_deg") or {}
        out: Dict[str, Dict[int, List[float]]] = {}
        for bname, axes in raw_bones.items():
            out[bname] = {}
            for ax_s, arr in axes.items():
                if not arr:
                    continue
                sampled: List[float] = []
                for i in range(n_frames):
                    if loop:
                        f_src = i % max(1, src_count)
                    else:
                        f_src = (i / float(max(1, n_frames - 1))) * (src_count - 1)
                    i0 = int(math.floor(f_src))
                    i1 = min(len(arr) - 1, i0 + 1)
                    a = f_src - i0
                    sampled.append(float(arr[i0]) * (1.0 - a) + float(arr[i1]) * a)
                out[bname][int(ax_s)] = sampled
        return out
    except Exception:
        return None


def _try_eval_json_clip_profile(
    clip_name: str,
    n_frames: int,
    fps: int,
    seed_offset: float,
    effort_load: float,
    project_root: Path,
) -> Optional[Dict[str, Dict[int, List[float]]]]:
    """Evaluate declarative JSON clip curves from `assets/motions/procedural_profiles.json`."""
    prof_file = project_root / "assets" / "motions" / "procedural_profiles.json"
    if not prof_file.is_file():
        return None
    try:
        raw = json.loads(prof_file.read_text(encoding="utf-8"))
        spec = (raw.get("clips") or {}).get(clip_name)
        if not spec:
            return None
        channels = spec.get("channels") or {}
        dt = 1.0 / float(max(12, fps))
        eff = max(0.04, min(2.50, float(effort_load)))
        coil_mult = 0.52 + 0.52 * eff
        peak_shift = max(-0.07, min(0.11, (eff - 0.50) * 0.075))
        torso_lean = -5.8 * max(0.0, eff - 0.65)

        out: Dict[str, Dict[int, List[float]]] = {
            b: {0: [0.0] * n_frames, 1: [0.0] * n_frames, 2: [0.0] * n_frames}
            for b in ("pelvis", "torso", "neck", "head", "arm_l", "forearm_l", "arm_r", "forearm_r")
        }
        lag_map = {"pelvis": 0.0, "torso": 2.0, "neck": 3.2, "head": 4.2, "arm_l": 3.5, "arm_r": 3.5, "forearm_l": 5.2, "forearm_r": 5.2}

        for chan_key, cfg in channels.items():
            bname, ax_s = chan_key.split(".", 1)
            ax = int(ax_s)
            lag_f = lag_map.get(bname, 0.0)
            arr = out.setdefault(bname, {}).setdefault(ax, [0.0] * n_frames)
            base_v = float(cfg.get("base", 0.0))
            b_gain = float(cfg.get("breath_gain", 0.0))
            s_gain = float(cfg.get("sway_gain", 0.0))
            s_freq = float(cfg.get("sin_freq", 0.0))
            s_amp = float(cfg.get("sin_amp", 0.0))
            s_ph = float(cfg.get("sin_phase", 0.0))
            lean_sc = float(cfg.get("effort_lean_scale", 0.0))
            whip_cfg = cfg.get("whip")

            for i in range(n_frames):
                t_b = max(0.0, (i - lag_f) * dt) + seed_offset
                u_b = max(0.0, (i - lag_f) / float(max(1, n_frames - 1)))
                breath = math.sin(t_b * 1.75) + 0.35 * math.sin(t_b * 3.5 + 0.8)
                sway = math.sin((i * dt + seed_offset) * 1.15 + 0.4)
                val = base_v + b_gain * breath + s_gain * sway + torso_lean * lean_sc
                if abs(s_amp) > 1e-4 and abs(s_freq) > 1e-4:
                    val += s_amp * math.sin(t_b * s_freq * 2.0 * math.pi * 0.25 + s_ph)
                if whip_cfg:
                    pk = max(0.28, min(0.76, float(whip_cfg.get("peak", 0.46)) + peak_shift))
                    ant = float(whip_cfg.get("anticipation", 0.22)) * coil_mult
                    val += float(whip_cfg.get("gain", 0.0)) * _whip_impulse(u_b, u_peak=pk, anticipation=ant)
                arr[i] = round(val, 4)
        return out
    except Exception:
        return None


def synthesize_organic_clip_curves(
    clip_name: str,
    n_frames: int,
    fps: int = 24,
    loop: bool = False,
    cycle_frames: int = 24,
    project_root: Path = PROJECT_ROOT,
    seed_offset: float = 0.0,
    effort_load: float = 0.50,
) -> Dict[str, Dict[int, List[float]]]:
    """Synthesize dense `24fps` upper/full-body rotation curves (deg) with Laban *Weight* effort scaling."""
    n = max(2, int(n_frames))
    eff = max(0.04, min(2.50, float(effort_load)))
    coil_mult = 0.52 + 0.52 * eff
    peak_shift = max(-0.07, min(0.11, (eff - 0.50) * 0.075))
    torso_counter_lean = -5.8 * max(0.0, eff - 0.65)

    mocap_curves = _try_load_baked_mocap(clip_name, n, loop, project_root)
    if mocap_curves is not None:
        if abs(torso_counter_lean) > 1e-3:
            trs_x = mocap_curves.setdefault("torso", {}).setdefault(0, [0.0] * n)
            for idx_m in range(len(trs_x)):
                trs_x[idx_m] = round(trs_x[idx_m] + torso_counter_lean, 4)
        return mocap_curves

    json_curves = _try_eval_json_clip_profile(clip_name, n, fps, seed_offset, eff, project_root)
    if json_curves is not None:
        return json_curves

    rot: Dict[str, Dict[int, List[float]]] = {
        "pelvis": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        "torso": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        "neck": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        "head": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        "arm_l": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        "forearm_l": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        "arm_r": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        "forearm_r": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        "brow_l": {1: [0.0] * n},
        "brow_r": {1: [0.0] * n},
    }

    dt = 1.0 / float(max(12, fps))

    for i in range(n):
        t = i * dt + seed_offset
        # Phase-lagged evaluation times (`Successive Breaking of Joints`!)
        t_pelvis = t
        t_torso = max(0.0, t - 2.0 * dt)
        t_shldr = max(0.0, t - 3.6 * dt)
        t_elbow = max(0.0, t - 5.2 * dt)
        t_head = max(0.0, t - 4.2 * dt)

        u_pelvis = i / float(max(1, n - 1))
        u_torso = max(0.0, (i - 2.0) / float(max(1, n - 1)))
        u_shldr = max(0.0, (i - 3.5) / float(max(1, n - 1)))
        u_elbow = max(0.0, (i - 5.2) / float(max(1, n - 1)))

        # Multi-harmonic alive baseline (present subtly in ALL clips so posture is never robotic!)
        breath = math.sin(t_torso * 1.75) + 0.35 * math.sin(t_torso * 3.5 + 0.8)
        sway_h = math.sin(t_pelvis * 1.15 + 0.4)

        if clip_name == "sword_slash_combo":
            # Two-beat fluid martial-arts diagonal cleave + backhand cross-slash (scaled by Held-Tool Effort `eff`!)
            p1 = max(0.36, min(0.72, 0.52 + peak_shift))
            if u_shldr < 0.58:
                s_hip = _whip_impulse(u_pelvis / 0.58, u_peak=p1, anticipation=0.28 * coil_mult)
                s_trs = _whip_impulse(u_torso / 0.58, u_peak=p1, anticipation=0.26 * coil_mult)
                s_arm = _whip_impulse(u_shldr / 0.58, u_peak=p1, anticipation=0.24 * coil_mult)
                s_elb = _whip_impulse(u_elbow / 0.58, u_peak=p1, anticipation=0.20 * coil_mult)
                rot["pelvis"][1][i] = -14.0 + 34.0 * s_hip
                rot["pelvis"][2][i] = -3.0 * s_hip
                rot["torso"][0][i] = 8.0 - 26.0 * s_trs + torso_counter_lean
                rot["torso"][1][i] = -22.0 + 54.0 * s_trs
                rot["torso"][2][i] = 4.5 * s_trs
                rot["arm_r"][0][i] = 112.0 - 70.0 * s_arm
                rot["arm_r"][2][i] = -28.0 + 50.0 * s_arm
                rot["forearm_r"][0][i] = 52.0 - 36.0 * s_elb
            else:
                p2 = max(0.34, min(0.68, 0.48 + peak_shift))
                u2_p = (u_pelvis - 0.58) / 0.42
                u2_t = max(0.0, (u_torso - 0.58) / 0.42)
                u2_a = max(0.0, (u_shldr - 0.58) / 0.42)
                u2_e = max(0.0, (u_elbow - 0.58) / 0.42)
                b_hip = _whip_impulse(u2_p, u_peak=p2, anticipation=0.18 * coil_mult)
                b_trs = _whip_impulse(u2_t, u_peak=p2, anticipation=0.18 * coil_mult)
                b_arm = _whip_impulse(u2_a, u_peak=p2, anticipation=0.16 * coil_mult)
                b_elb = _whip_impulse(u2_e, u_peak=p2, anticipation=0.15 * coil_mult)
                rot["pelvis"][1][i] = 12.0 - 28.0 * b_hip
                rot["torso"][0][i] = -12.0 - 8.0 * b_trs + torso_counter_lean
                rot["torso"][1][i] = 18.0 - 42.0 * b_trs
                rot["arm_r"][0][i] = 48.0 + 46.0 * b_arm
                rot["arm_r"][2][i] = 18.0 - 44.0 * b_arm
                rot["forearm_r"][0][i] = 22.0 + 24.0 * (1.0 - abs(b_elb))
            rot["arm_l"][0][i] = 36.0 + 14.0 * math.sin(u_shldr * math.pi)
            rot["arm_l"][2][i] = 12.0
            rot["forearm_l"][0][i] = 34.0
            rot["head"][1][i] = -rot["torso"][1][i] * 0.48
            rot["head"][0][i] = -rot["torso"][0][i] * 0.45

        elif clip_name == "heavy_overhead_strike":
            p_ov = max(0.34, min(0.68, 0.46 + peak_shift))
            s_hip = _whip_impulse(u_pelvis, u_peak=p_ov, anticipation=0.32 * coil_mult)
            s_trs = _whip_impulse(u_torso, u_peak=p_ov, anticipation=0.30 * coil_mult)
            s_arm = _whip_impulse(u_shldr, u_peak=p_ov, anticipation=0.28 * coil_mult)
            s_elb = _whip_impulse(u_elbow, u_peak=p_ov, anticipation=0.24 * coil_mult)
            rot["pelvis"][0][i] = 8.0 - 18.0 * s_hip
            rot["pelvis"][1][i] = -10.0 + 22.0 * s_hip
            rot["torso"][0][i] = 16.0 - 44.0 * s_trs + torso_counter_lean
            rot["torso"][1][i] = -12.0 + 26.0 * s_trs
            rot["arm_r"][0][i] = 142.0 - 108.0 * s_arm
            rot["arm_r"][2][i] = -14.0 + 22.0 * math.sin(u_shldr * math.pi)
            rot["forearm_r"][0][i] = 48.0 - 34.0 * s_elb
            rot["arm_l"][0][i] = 118.0 - 76.0 * s_arm
            rot["arm_l"][2][i] = 14.0
            rot["forearm_l"][0][i] = 38.0 - 18.0 * s_elb
            rot["head"][0][i] = -10.0 + 18.0 * s_trs

        elif clip_name == "shield_block_impact":
            # Authentic medieval shield-wall guard: left forearm tucked firmly across chest (`42..56°` pitch, `-20°` inward),
            # never flailing above the helmet!
            brace = min_jerk(min(1.0, u_torso / 0.36))
            shudder = math.exp(-max(0.0, u_shldr - 0.42) * 5.2) * math.sin(max(0.0, u_shldr - 0.42) * 24.0)
            rot["pelvis"][1][i] = -14.0 * brace - 5.0 * shudder
            rot["torso"][0][i] = -10.0 * brace + 12.0 * shudder
            rot["torso"][1][i] = -16.0 * brace - 6.0 * shudder
            rot["arm_l"][0][i] = 38.0 + 18.0 * brace - 8.0 * shudder
            rot["arm_l"][2][i] = -16.0 - 8.0 * brace
            rot["forearm_l"][0][i] = 28.0 + 14.0 * brace + 6.0 * shudder
            rot["arm_r"][0][i] = 24.0 + 16.0 * brace
            rot["arm_r"][2][i] = -12.0
            rot["forearm_r"][0][i] = 28.0
            rot["head"][1][i] = 16.0 * brace
            rot["head"][0][i] = 4.0 * brace - 6.0 * shudder

        elif clip_name in ("draw_bow_aim", "shoot_arrow"):
            if clip_name == "draw_bow_aim":
                # Classic sideways archer stance: torso yaws `-26°` right while left bow-arm extends straight downrange (`+84°`)
                # and right draw-hand pulls straight back to right cheek anchor!
                draw = min_jerk(min(1.0, u_shldr / 0.65))
                tremor = 0.5 * math.sin(t * 9.0) * draw
                rot["pelvis"][1][i] = -24.0 * draw
                rot["torso"][1][i] = -26.0 * draw
                rot["torso"][0][i] = -3.0 * draw
                rot["head"][1][i] = 26.0 * draw
                rot["head"][2][i] = -3.0 * draw
                rot["arm_l"][0][i] = 24.0 + 60.0 * draw + tremor
                rot["arm_l"][2][i] = -6.0 * draw
                rot["forearm_l"][0][i] = 12.0 - 6.0 * draw
                rot["arm_r"][0][i] = 24.0 + 66.0 * draw
                rot["arm_r"][2][i] = -6.0 - 16.0 * draw
                rot["forearm_r"][0][i] = 22.0 + 84.0 * draw
            else:
                rel = min_jerk(min(1.0, u_shldr / 0.22))
                rec = min_jerk(max(0.0, (u_shldr - 0.35) / 0.65))
                kick = math.exp(-max(0.0, u_elbow - 0.15) * 6.0) * math.sin(max(0.0, u_elbow - 0.15) * 18.0)
                rot["pelvis"][1][i] = -24.0 * (1.0 - 0.5 * rec)
                rot["torso"][1][i] = -26.0 * (1.0 - 0.5 * rec) + 4.0 * kick
                rot["head"][1][i] = 26.0 * (1.0 - 0.5 * rec)
                rot["arm_l"][0][i] = 84.0 + 5.0 * kick - 34.0 * rec
                rot["arm_l"][2][i] = -6.0 * (1.0 - rec)
                rot["forearm_l"][0][i] = 6.0 + 10.0 * rec
                rot["arm_r"][0][i] = 90.0 - 12.0 * rel - 46.0 * rec
                rot["arm_r"][2][i] = -22.0 - 10.0 * rel + 20.0 * rec
                rot["forearm_r"][0][i] = 106.0 - 70.0 * rel - 14.0 * rec

        elif clip_name == "cast_arcane_spell":
            surge = _whip_impulse(u_shldr, u_peak=0.42, anticipation=0.25)
            rot["torso"][0][i] = 8.0 - 20.0 * surge
            rot["arm_l"][0][i] = 35.0 + 68.0 * surge
            rot["arm_l"][2][i] = 12.0 + 18.0 * math.sin(u_shldr * math.pi)
            rot["forearm_l"][0][i] = 32.0 - 18.0 * surge
            rot["arm_r"][0][i] = 35.0 + 68.0 * surge
            rot["arm_r"][2][i] = -12.0 - 18.0 * math.sin(u_shldr * math.pi)
            rot["forearm_r"][0][i] = 32.0 - 18.0 * surge
            rot["head"][0][i] = 8.0 * surge

        elif clip_name == "ride_mount_gallop":
            # Synchronized to 16-frame horse gallop stride with flexible rider hip/spine absorption!
            g_phase = (i / 16.0) * 2.0 * math.pi
            g_lag = ((i - 2.2) / 16.0) * 2.0 * math.pi
            rot["pelvis"][0][i] = -6.0 + 5.5 * math.sin(g_phase)
            rot["torso"][0][i] = -14.0 - 6.5 * math.sin(g_lag)
            rot["torso"][1][i] = 3.5 * math.cos(g_lag * 0.5)
            rot["neck"][0][i] = 4.0 + 3.0 * math.sin(g_lag)
            rot["head"][0][i] = 8.0 + 3.5 * math.sin(g_lag - 0.4)
            rot["arm_l"][0][i] = 48.0 + 8.0 * math.sin(g_lag)
            rot["arm_l"][2][i] = 10.0
            rot["forearm_l"][0][i] = 38.0 + 7.0 * math.cos(g_lag)
            rot["arm_r"][0][i] = 36.0 + 10.0 * math.sin(g_lag + 0.3)
            rot["arm_r"][2][i] = -12.0
            rot["forearm_r"][0][i] = 28.0 + 6.0 * math.cos(g_lag)

        elif clip_name in ("talk_gesture", "point_forward", "brace_wind", "hesitate"):
            # Expressive multi-phrase human conversation / acting (never repetitive!)
            g1 = math.sin(t_shldr * 2.4) * 0.65 + math.sin(t_shldr * 1.15 + 0.7) * 0.35
            g2 = math.sin(t_elbow * 2.4 - 0.55)
            is_pt = clip_name == "point_forward"
            rot["pelvis"][1][i] = 3.5 * sway_h
            rot["pelvis"][2][i] = -2.2 * sway_h
            rot["torso"][0][i] = -4.5 - 2.5 * breath - (4.0 if clip_name == "brace_wind" else 0.0)
            rot["torso"][1][i] = -5.5 * sway_h + 4.5 * g1
            rot["torso"][2][i] = 1.8 * sway_h
            rot["neck"][0][i] = -1.5 * breath
            rot["head"][0][i] = -2.5 + 3.8 * math.sin(t_head * 2.1 + 0.3)
            rot["head"][1][i] = 6.5 * math.sin(t_head * 1.05)
            rot["head"][2][i] = 3.2 * math.sin(t_head * 1.35 + 1.1)  # Natural inquisitive head tilt!
            rot["arm_r"][0][i] = (76.0 if is_pt else 32.0) + (10.0 if is_pt else 22.0) * max(-0.3, g1)
            rot["arm_r"][2][i] = -7.0 - 9.5 * (0.5 + 0.5 * g2)
            rot["forearm_r"][0][i] = (12.0 if is_pt else 34.0) + 18.0 * (0.5 + 0.5 * g2)
            rot["arm_l"][0][i] = 14.0 + 12.0 * math.sin(t_shldr * 1.65 + 1.9)
            rot["arm_l"][2][i] = 6.5 + 3.5 * math.cos(t_shldr * 1.65)
            rot["forearm_l"][0][i] = 20.0 + 10.0 * math.sin(t_elbow * 1.65 + 1.4)

        elif clip_name in ("reach", "use_key", "pull_lever", "open_door", "close_door"):
            is_door = clip_name in ("open_door", "close_door")
            r_u = min_jerk(min(1.0, u_shldr / (0.48 if is_door else 0.72)))
            rel_u = min_jerk(max(0.0, (u_shldr - 0.62) / 0.38)) if is_door else 0.0
            eff = r_u * (1.0 - 0.78 * rel_u)
            rot["pelvis"][1][i] = 8.0 * eff
            rot["torso"][0][i] = -4.0 - 11.0 * eff
            rot["torso"][1][i] = 12.0 * eff
            rot["head"][0][i] = -5.0 * eff + 3.0 * rel_u
            rot["head"][1][i] = -9.0 * eff
            rot["arm_r"][0][i] = 16.0 + (72.0 if is_door else 58.0) * eff
            rot["arm_r"][2][i] = -5.0 + 11.0 * eff
            rot["forearm_r"][0][i] = 18.0 + 16.0 * math.sin(r_u * math.pi)
            rot["arm_l"][0][i] = 8.0 - 12.0 * eff
            rot["arm_l"][2][i] = 6.5
            rot["forearm_l"][0][i] = 16.0

        elif clip_name in ("turn", "look_back", "look_at", "nod", "shake_head", "startle", "sigh", "cheer", "wave"):
            env = math.sin(u_torso * math.pi)
            if clip_name in ("turn", "look_back"):
                # Eyes & Head lead the turn (`i`), Torso & Pelvis follow (`u_torso`)!
                lead_u = math.sin(min(1.0, u_pelvis * 1.12) * math.pi)
                rot["pelvis"][1][i] = 12.0 * env
                rot["torso"][1][i] = 18.0 * env
                rot["head"][1][i] = (32.0 if clip_name == "look_back" else 24.0) * lead_u
                rot["head"][2][i] = 4.0 * lead_u
                rot["arm_l"][2][i] = 6.0 + 6.0 * env
                rot["arm_r"][2][i] = -6.0 - 6.0 * env
                rot["forearm_l"][0][i] = 18.0 + 8.0 * env
                rot["forearm_r"][0][i] = 18.0 + 8.0 * env
            elif clip_name == "nod":
                nod_w = math.sin(u_pelvis * math.pi * 3.0) * math.sin(u_pelvis * math.pi)
                rot["torso"][0][i] = -3.0 - 3.5 * abs(nod_w)
                rot["neck"][0][i] = -5.0 * nod_w
                rot["head"][0][i] = -14.0 * nod_w
                rot["arm_l"][2][i] = 5.5
                rot["arm_r"][2][i] = -5.5
                rot["forearm_l"][0][i] = 16.0
                rot["forearm_r"][0][i] = 16.0
            elif clip_name == "shake_head":
                shk_w = math.sin(u_pelvis * math.pi * 3.5) * math.sin(u_pelvis * math.pi)
                rot["head"][1][i] = 22.0 * shk_w
                rot["head"][2][i] = -3.5 * shk_w
                rot["torso"][1][i] = 4.5 * shk_w
            elif clip_name in ("cheer", "wave"):
                lift = min_jerk(min(1.0, u_shldr / 0.25)) * (1.0 - min_jerk(max(0.0, (u_shldr - 0.78) / 0.22)))
                wv = math.sin(t_elbow * 7.5) * lift
                rot["torso"][0][i] = -3.0 + 8.0 * lift
                rot["arm_r"][0][i] = 12.0 + 132.0 * lift
                rot["arm_r"][2][i] = -8.0 - 14.0 * lift + 12.0 * wv
                rot["forearm_r"][0][i] = 18.0 + 16.0 * lift
                rot["forearm_r"][2][i] = 18.0 * wv
                if clip_name == "cheer":
                    rot["arm_l"][0][i] = 12.0 + 130.0 * lift
                    rot["arm_l"][2][i] = 8.0 + 14.0 * lift - 10.0 * wv
                    rot["forearm_l"][0][i] = 20.0
            elif clip_name == "startle":
                jolt = _whip_impulse(u_torso, u_peak=0.24, anticipation=0.05)
                rot["torso"][0][i] = 16.0 * jolt
                rot["arm_l"][0][i] = 10.0 + 48.0 * max(0.0, jolt)
                rot["arm_l"][2][i] = 6.0 + 18.0 * max(0.0, jolt)
                rot["arm_r"][0][i] = 10.0 + 48.0 * max(0.0, jolt)
                rot["arm_r"][2][i] = -6.0 - 18.0 * max(0.0, jolt)
                rot["head"][0][i] = 12.0 * jolt
            else:
                # `look_at` / `sigh`
                rot["pelvis"][1][i] = 2.5 * sway_h
                rot["torso"][0][i] = -3.5 - (9.0 * env if clip_name == "sigh" else 2.5 * breath)
                rot["head"][0][i] = (-14.0 if clip_name == "sigh" else -5.0) * env
                rot["head"][1][i] = -12.0 * env if clip_name == "look_at" else 2.5 * sway_h
                rot["head"][2][i] = 3.8 * env
                rot["arm_l"][2][i] = 5.5
                rot["arm_r"][2][i] = -5.5
                rot["forearm_l"][0][i] = 15.0
                rot["forearm_r"][0][i] = 15.0

        else:
            # Default Organic Contrapposto Idle (`idle`, `hold_lantern`, etc.):
            # Smooth weight shift between hips, opposing chest balance, clavicular breathing & soft gaze!
            rot["pelvis"][1][i] = 3.2 * sway_h
            rot["pelvis"][2][i] = -2.8 * sway_h
            rot["torso"][0][i] = -2.6 - 2.1 * breath + torso_counter_lean * 0.65
            rot["torso"][1][i] = -3.8 * sway_h
            rot["torso"][2][i] = 2.2 * sway_h
            rot["neck"][0][i] = 0.8 * breath
            rot["head"][0][i] = 1.2 * math.sin(t_head * 1.45 + 0.5)
            rot["head"][1][i] = 4.2 * math.sin(t_head * 0.82 + 0.2)
            rot["head"][2][i] = 2.0 * math.sin(t_head * 0.65 + 1.3)
            rot["arm_l"][0][i] = 5.5 + 3.2 * math.sin(t_shldr * 1.75 + math.pi)
            rot["arm_l"][2][i] = 5.8 + 1.4 * math.maximum(0.0, breath) if hasattr(math, "maximum") else (5.8 + 1.4 * max(0.0, breath))
            rot["forearm_l"][0][i] = 15.5 + 3.5 * math.sin(t_elbow * 1.75 + 0.6)
            if clip_name == "hold_lantern":
                rot["arm_r"][0][i] = 68.0 + 3.0 * math.sin(t_shldr * 1.75)
                rot["arm_r"][2][i] = -4.0
                rot["forearm_r"][0][i] = 26.0 + 3.0 * math.cos(t_elbow * 1.75)
            else:
                rot["arm_r"][0][i] = 4.0 + 3.4 * math.sin(t_shldr * 1.75 + 0.3)
                rot["arm_r"][2][i] = -5.8 - 1.4 * max(0.0, breath)
                rot["forearm_r"][0][i] = 14.5 + 3.5 * math.sin(t_elbow * 1.75 + 0.9)

    return rot
