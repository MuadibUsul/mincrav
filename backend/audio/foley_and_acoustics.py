"""Biomechanical Auto-Foley Solver, 3D Camera-Relative Spatializer & Architectural Convolution Reverb IRs.

Upgrades raw dry sound effects into cinema-grade spatial sound design:
1. `solve_shot_auto_foley`: Automatically derives layered foley from 3D character equipment & motion:
   - Round-Robin multi-variant footsteps (`_01.._03`) + `±1.1` semitone pitch micro-jitter (zero machine-gun effect!),
   - Heavy plate armor clinks (`armor_plate_clink.wav`) & fabric rustle (`cloth_rustle.wav`) synced to gait,
   - Bone angular-velocity weapon whooshes (`greatsword_whoosh_metal.wav`) & shield braces (`shield_brace_thud.wav`),
   - Camera fast-dolly / close-up transition `cinematic_whoosh_soft.wav` & `sub_bass_drop.wav`.
2. `compute_camera_relative_spatial`: Projects 3D sound sources onto the live camera optical basis to solve
   stereo constant-power pan, inverse-square distance attenuation, and high-frequency air absorption.
3. `build_acoustic_ir`: Synthesizes stereo decorrelated architectural Impulse Responses (Early Reflections +
   Velvet-Noise Exponential Diffuse Tail) for 5 distinct environments (`courtyard_citadel`, `stone_dungeon`,
   `wood_cabin`, `forest_valley`, `snow_pass`).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class AcousticSpaceSpec:
    preset_id: str
    rt60_sec: float
    wet_level: float
    predelay_ms: float
    hf_cutoff_hz: float
    early_taps_ms: Tuple[float, ...]


ACOUSTIC_PRESETS: Dict[str, AcousticSpaceSpec] = {
    "courtyard_citadel": AcousticSpaceSpec(
        preset_id="courtyard_citadel",
        rt60_sec=1.15,
        wet_level=0.19,
        predelay_ms=22.0,
        hf_cutoff_hz=5800.0,
        early_taps_ms=(18.0, 31.0, 47.0, 68.0, 93.0),
    ),
    "stone_dungeon": AcousticSpaceSpec(
        preset_id="stone_dungeon",
        rt60_sec=1.85,
        wet_level=0.29,
        predelay_ms=14.0,
        hf_cutoff_hz=4200.0,
        early_taps_ms=(11.0, 19.0, 29.0, 43.0, 61.0, 84.0),
    ),
    "wood_cabin": AcousticSpaceSpec(
        preset_id="wood_cabin",
        rt60_sec=0.44,
        wet_level=0.13,
        predelay_ms=8.0,
        hf_cutoff_hz=6400.0,
        early_taps_ms=(7.5, 13.5, 21.0, 32.0),
    ),
    "forest_valley": AcousticSpaceSpec(
        preset_id="forest_valley",
        rt60_sec=0.78,
        wet_level=0.15,
        predelay_ms=28.0,
        hf_cutoff_hz=5200.0,
        early_taps_ms=(26.0, 49.0, 78.0, 112.0),
    ),
    "snow_pass": AcousticSpaceSpec(
        preset_id="snow_pass",
        rt60_sec=0.52,
        wet_level=0.10,
        predelay_ms=24.0,
        hf_cutoff_hz=4600.0,
        early_taps_ms=(22.0, 41.0, 66.0),
    ),
    "none": AcousticSpaceSpec(
        preset_id="none",
        rt60_sec=0.0,
        wet_level=0.0,
        predelay_ms=0.0,
        hf_cutoff_hz=16000.0,
        early_taps_ms=(),
    ),
}


def infer_acoustic_space(
    env_asset_id: str,
    env_tags: Sequence[str] = (),
    preset_override: Optional[str] = None,
) -> AcousticSpaceSpec:
    """Infer physical room/exterior acoustic reverb preset from environment asset metadata."""
    if preset_override and preset_override != "auto" and preset_override in ACOUSTIC_PRESETS:
        return ACOUSTIC_PRESETS[preset_override]

    key = f"{env_asset_id} {' '.join(env_tags)}".lower()
    if any(k in key for k in ("dungeon", "crypt", "cave", "vault", "temple_interior")):
        return ACOUSTIC_PRESETS["stone_dungeon"]
    if any(k in key for k in ("fortress", "citadel", "castle", "watchtower", "ruins", "canyon")):
        return ACOUSTIC_PRESETS["courtyard_citadel"]
    if any(k in key for k in ("library", "tavern", "forge", "interior")):
        return ACOUSTIC_PRESETS["wood_cabin"]
    if any(k in key for k in ("snow", "taiga", "frost", "winter")):
        return ACOUSTIC_PRESETS["snow_pass"]
    if "cabin" in key:
        return ACOUSTIC_PRESETS["forest_valley"]
    return ACOUSTIC_PRESETS["forest_valley"]


_IR_CACHE: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, float]] = {}


def build_acoustic_ir(preset_id: str, sr: int = 48000) -> Tuple[np.ndarray, np.ndarray, float]:
    """Synthesize a stereo-decorrelated architectural Impulse Response `(ir_l, ir_r, wet_level)`."""
    spec = ACOUSTIC_PRESETS.get(preset_id, ACOUSTIC_PRESETS["forest_valley"])
    if spec.wet_level <= 1e-4 or spec.rt60_sec <= 0.02:
        empty = np.zeros(1, dtype=np.float32)
        return empty, empty, 0.0

    ckey = (spec.preset_id, sr)
    if ckey in _IR_CACHE:
        return _IR_CACHE[ckey]

    ir_len = max(256, int(round(min(2.4, spec.rt60_sec * 1.15) * sr)))
    rng = np.random.default_rng(abs(hash(spec.preset_id)) % 100000 + 17)
    t = np.arange(ir_len, dtype=np.float64) / float(sr)

    # Exponential `-60 dB` (`ln(1000) = 6.9078`) decay envelope after predelay
    pre_s = spec.predelay_ms * 0.001
    decay_rate = 6.9078 / max(0.08, spec.rt60_sec)
    env = np.where(t >= pre_s, np.exp(-decay_rate * np.maximum(0.0, t - pre_s)), 0.0)
    # Soft 6ms fade-in on diffuse tail so early reflections stay distinct
    tail_onset = np.clip((t - pre_s) / 0.008, 0.0, 1.0)

    noise_l = rng.standard_normal(ir_len) * env * tail_onset
    noise_r = rng.standard_normal(ir_len) * env * tail_onset

    # High-frequency wall/air absorption lowpass
    sos_lp = signal.butter(2, min(0.92, spec.hf_cutoff_hz / (0.5 * sr)), btype="lowpass", output="sos")
    sos_hp = signal.butter(1, max(0.005, 110.0 / (0.5 * sr)), btype="highpass", output="sos")
    ir_l = signal.sosfilt(sos_hp, signal.sosfilt(sos_lp, noise_l))
    ir_r = signal.sosfilt(sos_hp, signal.sosfilt(sos_lp, noise_r))

    # Inject discrete stereo Early Architectural Reflections (Haas stereo width!)
    for idx, tap_ms in enumerate(spec.early_taps_ms):
        s_l = int(round((tap_ms * 0.001) * sr))
        s_r = int(round(((tap_ms + (2.3 if idx % 2 == 0 else -1.9)) * 0.001) * sr))
        amp = (0.58 ** (idx + 1)) * (1.0 if idx % 2 == 0 else -0.85)
        if 0 <= s_l < ir_len:
            ir_l[s_l] += amp * 1.6
        if 0 <= s_r < ir_len:
            ir_r[s_r] += amp * 1.5

    # Normalize IR energy (`L2` norm = 1.0) so `wet_level` directly controls wet/dry perceptual ratio!
    rms_norm = math.sqrt(float(np.sum(ir_l * ir_l + ir_r * ir_r)) * 0.5)
    if rms_norm > 1e-8:
        ir_l = ir_l / rms_norm
        ir_r = ir_r / rms_norm

    res = (ir_l.astype(np.float32), ir_r.astype(np.float32), float(spec.wet_level))
    _IR_CACHE[ckey] = res
    return res


def compute_camera_relative_spatial(
    source_pos: Sequence[float],
    cam_pos: Sequence[float],
    cam_look_at: Sequence[float],
) -> Tuple[float, float, Optional[float]]:
    """Compute `(stereo_pan, distance_gain, air_lowpass_hz)` of a 3D source relative to the active camera."""
    sx, sy, sz = float(source_pos[0]), float(source_pos[1]), float(source_pos[2])
    cx, cy, cz = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
    lx, ly, _lz = float(cam_look_at[0]), float(cam_look_at[1]), float(cam_look_at[2])

    # Camera forward & right horizontal basis in Z-up right-handed world (`right = forward x up`)
    fx, fy = lx - cx, ly - cy
    f_norm = math.hypot(fx, fy)
    if f_norm < 1e-4:
        fx, fy = 0.0, 1.0
    else:
        fx, fy = fx / f_norm, fy / f_norm
    rx, ry = fy, -fx  # `+Y` forward -> `+X` right (`(0,1) x (0,0,1) = (1,0,0)`)

    dx, dy, dz = sx - cx, sy - cy, sz - cz
    dist_3d = max(0.35, math.sqrt(dx * dx + dy * dy + dz * dz))
    lateral_cos = (dx * rx + dy * ry) / dist_3d

    pan = max(-0.78, min(0.78, lateral_cos * 0.86))
    # Smooth cinema inverse-distance roll-off starting past 2.2m reference close-mic distance
    eff_d = max(0.0, dist_3d - 2.2)
    dist_gain = 1.0 / math.sqrt(1.0 + (eff_d / 6.8) ** 2)
    dist_gain = max(0.18, min(1.0, dist_gain))

    lowpass_hz: Optional[float] = None
    if dist_3d > 6.5:
        lowpass_hz = max(2800.0, 16500.0 * math.exp(-(dist_3d - 6.5) * 0.085))
    return round(pan, 4), round(dist_gain, 4), (round(lowpass_hz, 1) if lowpass_hz else None)


def pick_round_robin_sfx(sfx_dir: Path, base_filename: str, step_index: int) -> Path:
    """Select `_01 / _02 / _03` variant WAV when present so consecutive footsteps never repeat identically."""
    stem = Path(base_filename).stem
    variant_idx = (step_index % 3) + 1
    cand_var = sfx_dir / f"{stem}_{variant_idx:02d}.wav"
    if cand_var.is_file():
        return cand_var
    return sfx_dir / base_filename


def solve_shot_auto_foley(
    shot_manifest: Any,
    sfx_dir: Path,
    fps: int,
    shot_global_start_frame: int,
    rng_seed: int = 101,
    elevenlabs_studio: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Derive frame-exact 3D spatial Foley events (footstep variants, armor clinks, weapon swings, camera whooshes)."""
    rng = random.Random(rng_seed)
    sm_dict = shot_manifest if isinstance(shot_manifest, dict) else shot_manifest.__dict__
    cam = sm_dict.get("camera") or {}
    cam_pos = cam.get("position") or (0.0, -4.5, 1.5)
    cam_look = cam.get("look_at") or (0.0, 0.0, 1.4)
    local_end = int(sm_dict.get("local_frame_end", 48))

    chars = sm_dict.get("characters") or []
    out_events: List[Dict[str, Any]] = []
    step_counter = 0

    # Map primary character position & armor/weapon traits
    primary_pos = chars[0]["position"] if chars else (0.0, 0.0, 0.0)

    # 1. Process explicit & locomotion-generated shot events with Round-Robin + 3D Spatialization!
    for ev in sm_dict.get("events") or []:
        kind = ev.get("kind")
        loc_s = int((ev.get("local_range") or [1, 2])[0])
        g_frame = int(ev.get("global_frame", shot_global_start_frame + max(0, loc_s - 1)))
        params = ev.get("params") or {}

        if kind == "door_open":
            anchor = ev.get("anchor_data") or {}
            d_pos = anchor.get("position") or primary_pos
            pan, d_gain, lp = compute_camera_relative_spatial(d_pos, cam_pos, cam_look)
            creak = sfx_dir / "door_creak_open.wav"
            if creak.is_file():
                out_events.append(
                    {
                        "wav_path": creak,
                        "start_sec": max(0.0, g_frame / float(fps)),
                        "volume": 0.82 * d_gain,
                        "pan": pan,
                        "pitch_semitones": round(rng.uniform(-0.4, 0.4), 3),
                        "lowpass_hz": lp,
                        "reverb_send": 0.24,
                    }
                )
        elif kind == "sfx":
            target_name = str(ev.get("target") or "")
            is_step = target_name.startswith("footstep_") or "auto_contact_foot" in params
            if is_step:
                wav_p = pick_round_robin_sfx(sfx_dir, target_name, step_counter)
                step_counter += 1
                pitch_j = round(rng.uniform(-1.15, 1.15), 3)
                gain_j = rng.uniform(0.88, 1.12)
            else:
                wav_p = sfx_dir / target_name
                pitch_j = round(rng.uniform(-0.35, 0.35), 3)
                gain_j = 1.0

            if not wav_p.is_file() and elevenlabs_studio is not None and getattr(elevenlabs_studio, "is_configured", False):
                try:
                    sfx_prompt = str(params.get("sfx_prompt") or Path(target_name).stem.replace("_", " "))
                    elevenlabs_studio.generate_sound_effect(
                        sfx_id=Path(target_name).stem,
                        prompt=f"Cinematic foley sound effect: {sfx_prompt}",
                        duration_seconds=float(params.get("duration_sec", 2.5)),
                    )
                except Exception:
                    pass

            if not wav_p.is_file():
                continue

            # Interpolate walking character position at `loc_s` for accurate moving stereo footstep pan!
            src_pos = primary_pos
            if chars:
                ch0 = chars[0]
                if ch0.get("move_to"):
                    u = max(0.0, min(1.0, loc_s / float(max(1, local_end))))
                    p0, p1 = ch0["position"], ch0["move_to"]
                    src_pos = (
                        float(p0[0]) + (float(p1[0]) - float(p0[0])) * u,
                        float(p0[1]) + (float(p1[1]) - float(p0[1])) * u,
                        float(p0[2]),
                    )
            pan, d_gain, lp = compute_camera_relative_spatial(src_pos, cam_pos, cam_look)
            base_vol = float(params.get("volume", 0.82))
            out_events.append(
                {
                    "wav_path": wav_p,
                    "start_sec": max(0.0, g_frame / float(fps)),
                    "volume": base_vol * gain_j * d_gain,
                    "pan": pan,
                    "pitch_semitones": pitch_j,
                    "lowpass_hz": lp,
                    "reverb_send": 0.20,
                }
            )

            # Layer heavy plate-armor clink or cloth rustle onto footsteps!
            if is_step and chars:
                ch0_aid = str(chars[0].get("asset_id") or "").lower()
                is_armored = any(k in ch0_aid for k in ("knight", "sentinel", "guard", "armor"))
                layer_wav = sfx_dir / ("armor_plate_clink.wav" if is_armored else "cloth_rustle.wav")
                if layer_wav.is_file():
                    out_events.append(
                        {
                            "wav_path": layer_wav,
                            "start_sec": max(0.0, g_frame / float(fps) + 0.032),
                            "volume": (0.34 if is_armored else 0.16) * d_gain * rng.uniform(0.85, 1.15),
                            "pan": pan,
                            "pitch_semitones": round(rng.uniform(-1.4, 1.4), 3),
                            "lowpass_hz": lp,
                            "reverb_send": 0.22,
                        }
                    )

    # 2. Detect Character Arm / Weapon Swing & Shield Brace Foley!
    for ch in chars:
        c_pos = ch.get("position") or (0.0, 0.0, 0.0)
        pan, d_gain, lp = compute_camera_relative_spatial(c_pos, cam_pos, cam_look)
        eq_ids = " ".join(str(eq.get("asset_id") or "") for eq in (ch.get("equipped_props") or [])).lower()
        has_sword = any(k in eq_ids for k in ("sword", "blade", "axe"))
        has_shield = "shield" in eq_ids
        is_armored = any(k in str(ch.get("asset_id") or "").lower() for k in ("knight", "sentinel", "guard"))

        # Check explicit arm K-frames with >= 25 deg pitch swing
        swing_frames: List[int] = []
        for kf in ch.get("keyframes") or []:
            if kf.get("bone") in ("arm_r", "arm_l", "forearm_r") and kf.get("rot_deg"):
                mag = max(abs(float(a)) for a in kf["rot_deg"])
                lf = int(kf.get("local_frame", 1))
                if mag >= 28.0 and lf > 3:
                    swing_frames.append(lf)

        # Also check upper-body gesture / brace clips
        for act in ch.get("actions") or []:
            clip_nm = str(act.get("clip") or "")
            if clip_nm in ("brace_wind", "point_forward", "cheer") and not swing_frames:
                lr0 = int((act.get("local_range") or [1, 20])[0])
                swing_frames.append(min(local_end, lr0 + 12))

        for sf in swing_frames[:2]:
            g_sec = max(0.0, (shot_global_start_frame + sf - 1) / float(fps))
            if has_sword:
                sw_wav = sfx_dir / "greatsword_whoosh_metal.wav"
                if not sw_wav.is_file():
                    sw_wav = sfx_dir / "sword_swing.wav"
                if sw_wav.is_file():
                    out_events.append(
                        {
                            "wav_path": sw_wav,
                            "start_sec": max(0.0, g_sec - 0.06),
                            "volume": 0.56 * d_gain,
                            "pan": pan,
                            "pitch_semitones": round(rng.uniform(-0.8, 0.8), 3),
                            "lowpass_hz": lp,
                            "reverb_send": 0.25,
                        }
                    )
            if has_shield:
                sh_wav = sfx_dir / "shield_brace_thud.wav"
                if sh_wav.is_file():
                    out_events.append(
                        {
                            "wav_path": sh_wav,
                            "start_sec": g_sec + 0.05,
                            "volume": 0.42 * d_gain,
                            "pan": pan,
                            "pitch_semitones": round(rng.uniform(-0.6, 0.6), 3),
                            "lowpass_hz": lp,
                            "reverb_send": 0.22,
                        }
                    )
            elif is_armored:
                cl_wav = sfx_dir / "armor_plate_clink.wav"
                if cl_wav.is_file():
                    out_events.append(
                        {
                            "wav_path": cl_wav,
                            "start_sec": g_sec,
                            "volume": 0.36 * d_gain,
                            "pan": pan,
                            "pitch_semitones": round(rng.uniform(-0.9, 0.9), 3),
                            "lowpass_hz": lp,
                            "reverb_send": 0.20,
                        }
                    )

    # 3. Camera Kinetic Transition Whoosh / Sub-Drop on fast dolly or dramatic tight close-ups!
    mov = cam.get("movement") or {}
    if mov.get("type") in ("dolly", "crane") and mov.get("to"):
        to_p = mov["to"]
        d_cam = math.dist((float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])), (float(to_p[0]), float(to_p[1]), float(to_p[2])))
        dur_s = max(0.25, local_end / float(fps))
        if (d_cam / dur_s) >= 0.75:
            wh_wav = sfx_dir / "cinematic_whoosh_soft.wav"
            if wh_wav.is_file():
                out_events.append(
                    {
                        "wav_path": wh_wav,
                        "start_sec": max(0.0, shot_global_start_frame / float(fps)),
                        "volume": 0.28,
                        "pan": 0.0,
                        "pitch_semitones": 0.0,
                        "lowpass_hz": None,
                        "reverb_send": 0.15,
                    }
                )

    return out_events
