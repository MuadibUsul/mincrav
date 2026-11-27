"""3D Object-Based Spatial Soundstage & Acoustic Propagation Engine (`spatial_soundstage.py`).

Replaces flat 1D volume/pan constants with physical 3D cinema acoustics evaluated at 24fps
along moving camera & emitter trajectories and rendered sample-accurately at 48kHz:
1. **Perspective-Locked Cinema Listener**: Blends 75% live camera optical pose + 25% focal look-at
   anchor so close-ups stay intelligible while dollies, whip-pans, and walking actors breathe in 3D.
2. **4-Factor Physical Distance Law**: Simultaneously couples inverse-distance perceptual roll-off,
   close-up proximity warmth (`<1.5m` +2.5dB @ 160Hz) vs far-field bass thinning (`>4.5m` HPF),
   ISO-9613 atmospheric/fog high-frequency absorption, and dynamic Direct-to-Reverb (`D/R`) ratio
   + stereo Early Reflections (`7ms / 15ms / 26ms` Haas taps).
3. **Binaural ITD + ILD + Head-Shadowing**: Combines screen-projected constant-power ILD with
   fractional-sample Interaural Time Difference (`0..0.58ms` delay on contralateral ear) so multiple
   voices/SFX at different 3D positions separate cleanly via human Cocktail-Party unmasking.
4. **Cardioid Vocal Directivity, Portal Door Occlusion & Doppler Shift**: Attenuates >3kHz vocal
   harmonics when a speaker turns away from the camera, muffles sources behind closed doors (opening
   smoothly as `door_open` angle increases), and applies radial-velocity Doppler shift on projectiles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

SAMPLE_RATE_HZ = 48000
SPEED_OF_SOUND_M_S = 343.0


@dataclass
class SpatialControlFrame:
    """24Hz physical acoustic state between moving 3D Emitter and Cinema Listener."""

    time_sec: float
    distance_m: float
    azimuth_sin: float       # -1.0 (hard left) .. 0.0 (center) .. +1.0 (hard right)
    pan: float               # Clamped cinema pan [-0.95, +0.95]
    itd_sec: float           # Signed interaural delay: >0 delays Right ear (sound on Left), <0 delays Left
    direct_gain: float       # Perceptual distance * occlusion * directivity gain
    lowpass_hz: float        # Combined air/fog absorption + back-facing directivity + door occlusion cutoff
    highpass_hz: float       # Far-field proximity thinning high-pass cutoff
    proximity_boost: float   # 0.0 .. 1.0 close-mic chest warmth (< 1.55m)
    early_send: float        # Discrete early wall/tree reflection send
    reverb_send: float       # Diffuse architectural tail send (D/R ratio)
    doppler_ratio: float = 1.0


@dataclass
class SpatialAudioTrajectory:
    """Time-varying 3D acoustic envelope attached to an `AudioClipPlacement`."""

    frames: List[SpatialControlFrame] = field(default_factory=list)
    is_dialogue: bool = False
    control_fps: float = 24.0

    @property
    def mean_distance_m(self) -> float:
        if not self.frames:
            return 2.0
        return sum(f.distance_m for f in self.frames) / float(len(self.frames))

    @property
    def mean_pan(self) -> float:
        if not self.frames:
            return 0.0
        return sum(f.pan for f in self.frames) / float(len(self.frames))

    @property
    def mean_direct_gain(self) -> float:
        if not self.frames:
            return 1.0
        return sum(f.direct_gain for f in self.frames) / float(len(self.frames))

    @property
    def mean_reverb_send(self) -> float:
        if not self.frames:
            return 0.18
        return sum(f.reverb_send for f in self.frames) / float(len(self.frames))


def compute_3d_acoustic_frame(
    time_sec: float,
    source_pos: Sequence[float],
    cam_pos: Sequence[float],
    cam_look_at: Sequence[float],
    source_forward: Optional[Sequence[float]] = None,
    is_dialogue: bool = False,
    weather: str = "clear",
    door_occlusion: float = 0.0,  # 0.0 = unobstructed / open door, 1.0 = solid closed stone/wood door
    radial_vel_m_s: float = 0.0,  # >0 receding, <0 approaching listener
) -> SpatialControlFrame:
    """Evaluate exact 3D physical acoustic parameters at instant `time_sec`."""
    sx, sy, sz = float(source_pos[0]), float(source_pos[1]), float(source_pos[2])
    cx, cy, cz = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
    lx, ly, lz = float(cam_look_at[0]), float(cam_look_at[1]), float(cam_look_at[2])

    # Perspective-locked cinema microphone: 80% camera lens + 20% optical focus anchor for dialogue
    blend_f = 0.20 if is_dialogue else 0.08
    mic_x = cx * (1.0 - blend_f) + lx * blend_f
    mic_y = cy * (1.0 - blend_f) + ly * blend_f
    mic_z = cz * (1.0 - blend_f) + lz * blend_f

    # Camera horizontal orthonormal basis (`+Y` world forward -> `+X` right: `right = forward x up`)
    fx, fy = lx - cx, ly - cy
    f_norm = math.hypot(fx, fy)
    if f_norm < 1e-4:
        fx, fy = 0.0, 1.0
    else:
        fx, fy = fx / f_norm, fy / f_norm
    rx, ry = fy, -fx

    # True 3D camera-to-source distance (measured from camera lens so close-ups vs wide shots scale truthfully!)
    dx_c, dy_c, dz_c = sx - cx, sy - cy, sz - cz
    dist_cam = max(0.35, math.sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c))

    # Direction vector from Listener Mic -> Source
    dx_m, dy_m, dz_m = sx - mic_x, sy - mic_y, sz - mic_z
    dist_mic = max(0.35, math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m))
    az_sin = max(-1.0, min(1.0, (dx_m * rx + dy_m * ry) / dist_mic))

    # 1. Screen-space stereo pan + Binaural ITD (`Woodworth` spherical head model, radius `a = 0.0875m`)
    pan_cap = 0.56 if is_dialogue else 0.92
    pan_scale = 0.72 if is_dialogue else 0.95
    pan = max(-pan_cap, min(pan_cap, az_sin * pan_scale))
    theta = math.asin(az_sin)
    # Positive `az_sin` (source on Right) -> Left ear is farther -> negative `itd_sec` delays Left ear!
    itd_mag = (0.0875 / SPEED_OF_SOUND_M_S) * (abs(theta) + abs(math.sin(theta)))  # max ~0.65ms at 90 deg
    if is_dialogue:
        itd_mag *= 0.68  # Keep phantom center vocal image tight & phase-coherent
    itd_sec = -math.copysign(min(0.00062, itd_mag), az_sin)

    # 2. Two-Regime Cinema Boom + Physical Far-Field Distance Law
    # - Near/Medium staging (`<= 5.2m`): smooth cinema boom plateau `[0.76, 1.02]` so close-ups & two-shots stay full and matched.
    # - True Far-Field (`> 5.2m`, e.g. 12m away across fog): natural inverse-distance roll-off (`~0.28` at 11.8m).
    if is_dialogue:
        if dist_cam <= 5.2:
            u_mid = max(0.0, (dist_cam - 1.3) / 3.9)
            dist_gain = 1.02 - 0.24 * (u_mid ** 0.85)
        else:
            far_d = dist_cam - 5.2
            dist_gain = 0.78 / (1.0 + 0.27 * (far_d ** 1.05))
        dist_gain = max(0.18, min(1.03, dist_gain))
    else:
        d_ref = 1.50
        eff_d = max(0.0, dist_cam - d_ref)
        dist_gain = 1.0 / math.sqrt(1.0 + (eff_d / 3.6) ** 2)
        dist_gain = max(0.10, min(1.05, dist_gain))

    # 3. Atmospheric / Fog High-Frequency Absorption
    # Crisp air (`>= 15kHz`) inside 5.2m conversational zone; genuine atmospheric mist absorption in far-field (`> 5.2m`)!
    fog_alpha = {"fog": 0.195, "rain": 0.125, "snow": 0.140, "embers": 0.095}.get(weather, 0.075)
    if is_dialogue:
        if dist_cam <= 5.2:
            air_lp = 19200.0 - 3400.0 * max(0.0, (dist_cam - 1.3) / 3.9)
        else:
            air_lp = 15800.0 * math.exp(-fog_alpha * (dist_cam - 5.2))
        air_lp = max(3200.0, air_lp)
    else:
        air_lp = 19000.0 * math.exp(-fog_alpha * 0.65 * max(0.0, dist_cam - 1.4))

    # 4. Human Mouth Cardioid Radiation Directivity (`+Y` character head forward)
    dir_gain = 1.0
    dir_lp = 19500.0
    if source_forward is not None:
        sfx_v, sfy_v = float(source_forward[0]), float(source_forward[1])
        sf_n = math.hypot(sfx_v, sfy_v)
        if sf_n > 1e-4:
            sfx_v, sfy_v = sfx_v / sf_n, sfy_v / sf_n
            # Unit vector from Source -> Camera in XY
            to_cam_x, to_cam_y = -dx_c / max(0.2, math.hypot(dx_c, dy_c)), -dy_c / max(0.2, math.hypot(dx_c, dy_c))
            cos_face = max(-1.0, min(1.0, sfx_v * to_cam_x + sfy_v * to_cam_y))
            # Cardioid `0.76 + 0.24 * cos(phi)`: 1.0 front, 0.76 side, 0.52 completely turned away
            dir_gain = 0.78 + 0.22 * cos_face
            if cos_face < 0.15:
                back_t = min(1.0, (0.15 - cos_face) / 1.15)
                dir_lp = 18000.0 - 13800.0 * (back_t ** 1.25)  # Drops to ~4.2kHz when turned fully away!

    # 5. Dynamic Door / Wall Portal Occlusion (`0.0` open -> `1.0` sealed)
    occ = max(0.0, min(1.0, float(door_occlusion)))
    occ_gain = 1.0 - 0.58 * occ
    occ_lp = 19000.0 * ((920.0 / 19000.0) ** occ) if occ > 1e-3 else 19500.0

    lowpass_hz = max(750.0, min(air_lp, dir_lp, occ_lp))
    direct_gain = max(0.06, dist_gain * dir_gain * occ_gain)

    # 6. Proximity Chest Warmth (< 1.65m) vs Far-Field Thinning (> 4.2m)
    proximity_boost = max(0.0, min(1.0, (1.65 - dist_cam) / 0.95)) if is_dialogue else 0.0
    highpass_hz = 65.0 + max(0.0, min(185.0, (dist_cam - 3.6) * 22.0))

    # 7. Dynamic Direct-to-Reverb (`D/R`) & Early Reflections scaling with 3D distance!
    # Keep near/medium dialogue phase-pure (`early_send <= 0.015` = `-36 dB`), rising naturally in true far-field (`> 5.2m`)!
    norm_d = max(0.0, min(1.0, (dist_cam - 1.2) / 10.5))
    if is_dialogue:
        far_ratio = max(0.0, min(1.0, (dist_cam - 5.2) / 6.6))
        early_send = 0.008 + 0.007 * min(1.0, norm_d * 2.0) + 0.060 * (far_ratio ** 1.1)
        reverb_send = 0.042 + 0.048 * min(1.0, norm_d * 2.0) + 0.165 * (far_ratio ** 1.05)
    else:
        early_send = 0.06 + 0.28 * norm_d
        reverb_send = 0.12 + 0.46 * norm_d

    doppler = SPEED_OF_SOUND_M_S / max(240.0, min(460.0, SPEED_OF_SOUND_M_S + float(radial_vel_m_s)))
    return SpatialControlFrame(
        time_sec=round(time_sec, 4),
        distance_m=round(dist_cam, 3),
        azimuth_sin=round(az_sin, 4),
        pan=round(pan, 4),
        itd_sec=round(itd_sec, 6),
        direct_gain=round(direct_gain, 4),
        lowpass_hz=round(lowpass_hz, 1),
        highpass_hz=round(highpass_hz, 1),
        proximity_boost=round(proximity_boost, 3),
        early_send=round(early_send, 4),
        reverb_send=round(reverb_send, 4),
        doppler_ratio=round(doppler, 5),
    )


def _eval_vec3_lerp(p0: Sequence[float], p1: Sequence[float], u: float) -> Tuple[float, float, float]:
    u_c = max(0.0, min(1.0, u))
    return (
        float(p0[0]) + (float(p1[0]) - float(p0[0])) * u_c,
        float(p0[1]) + (float(p1[1]) - float(p0[1])) * u_c,
        float(p0[2]) + (float(p1[2]) - float(p0[2])) * u_c,
    )


def build_shot_camera_pose_table(shot_manifest: Any) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """Reconstruct per-frame `(cam_pos, cam_look_at)` in world space across `1..local_frame_end`."""
    sm = shot_manifest if isinstance(shot_manifest, dict) else shot_manifest.__dict__
    n_f = max(1, int(sm.get("local_frame_end", 48)))
    cam = sm.get("camera") or {}

    rig_track = cam.get("solved_rig_track")
    if rig_track and len(rig_track) >= n_f:
        return [
            (tuple(float(x) for x in rig_track[i]["position"]), tuple(float(x) for x in rig_track[i]["look_at"]))  # type: ignore[misc]
            for i in range(n_f)
        ]

    p0 = tuple(float(x) for x in (cam.get("position") or (0.0, -4.5, 1.5)))
    l0 = tuple(float(x) for x in (cam.get("look_at") or (0.0, 0.0, 1.4)))
    mov = cam.get("movement") or {}
    p1 = tuple(float(x) for x in mov["to"]) if mov.get("to") else p0
    l1 = tuple(float(x) for x in mov["look_at_to"]) if mov.get("look_at_to") else l0
    kfs = sorted(cam.get("keyframes") or [], key=lambda k: int(k.get("local_frame", k.get("frame", 1))))

    poses: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = []
    for f_i in range(1, n_f + 1):
        if len(kfs) >= 2:
            if f_i <= int(kfs[0].get("local_frame", kfs[0].get("frame", 1))):
                cp = tuple(float(x) for x in kfs[0]["position"])
                cl = tuple(float(x) for x in kfs[0]["look_at"])
            elif f_i >= int(kfs[-1].get("local_frame", kfs[-1].get("frame", n_f))):
                cp = tuple(float(x) for x in kfs[-1]["position"])
                cl = tuple(float(x) for x in kfs[-1]["look_at"])
            else:
                cp, cl = p0, l0
                for ki in range(len(kfs) - 1):
                    fa = int(kfs[ki].get("local_frame", kfs[ki].get("frame", 1)))
                    fb = int(kfs[ki + 1].get("local_frame", kfs[ki + 1].get("frame", n_f)))
                    if fa <= f_i <= fb:
                        u = (f_i - fa) / float(max(1, fb - fa))
                        cp = _eval_vec3_lerp(kfs[ki]["position"], kfs[ki + 1]["position"], u)
                        cl = _eval_vec3_lerp(kfs[ki]["look_at"], kfs[ki + 1]["look_at"], u)
                        break
        else:
            u = (f_i - 1) / float(max(1, n_f - 1))
            cp = _eval_vec3_lerp(p0, p1, u)
            cl = _eval_vec3_lerp(l0, l1, u)
        poses.append((cp, cl))  # type: ignore[arg-type]
    return poses


def build_character_mouth_trajectory(
    shot_manifest: Any,
    char_dict: Dict[str, Any],
    clip_start_local_frame: int,
    clip_duration_sec: float,
) -> SpatialAudioTrajectory:
    """Build frame-accurate 3D mouth-to-camera `SpatialAudioTrajectory` for a speaking character!"""
    sm = shot_manifest if isinstance(shot_manifest, dict) else shot_manifest.__dict__
    fps = float(max(12, int(sm.get("fps", 24))))
    n_shot = max(1, int(sm.get("local_frame_end", 48)))
    weather = str((sm.get("lighting") or {}).get("weather") or "clear")
    cam_poses = build_shot_camera_pose_table(sm)

    # Reconstruct character root position & yaw trajectory (`locomotion_physics` or `move_to` or static)
    base_p = tuple(float(x) for x in (char_dict.get("position") or (0.0, 0.0, 0.0)))
    end_p = tuple(float(x) for x in char_dict["move_to"]) if char_dict.get("move_to") else base_p
    base_yaw = float(char_dict.get("yaw_deg", 0.0))
    loco = char_dict.get("locomotion_physics") or {}
    loco_pos_map = {int(r[0]): (float(r[1]), float(r[2]), float(r[3])) for r in (loco.get("root_positions") or [])}
    loco_yaw_map = {int(r[0]): float(r[1]) for r in (loco.get("yaw_curve") or [])}

    # Check if a `door_open` event sits between speaker and camera
    door_open_By_f = [1.0] * (n_shot + 2)
    for ev in sm.get("events") or []:
        if ev.get("kind") == "door_open":
            anc = (ev.get("anchor_data") or {}).get("position")
            if anc:
                # Only occlude if camera & speaker sit on opposite sides of door Y plane!
                cam_y0 = cam_poses[0][0][1]
                if (base_p[1] - float(anc[1])) * (cam_y0 - float(anc[1])) < -0.25:
                    ls, le = int(ev["local_range"][0]), int(ev["local_range"][1])
                    for fi in range(1, n_shot + 1):
                        if fi < ls:
                            door_open_By_f[fi] = 0.0
                        elif fi >= le:
                            door_open_By_f[fi] = 1.0
                        else:
                            door_open_By_f[fi] = (fi - ls) / float(max(1, le - ls))

    n_ctrl = max(2, int(math.ceil(clip_duration_sec * fps)) + 1)
    ctrl_frames: List[SpatialControlFrame] = []
    prev_dist: Optional[float] = None

    for k in range(n_ctrl):
        t_rel = k / fps
        f_shot = max(1, min(n_shot, clip_start_local_frame + k))
        cp, cl = cam_poses[f_shot - 1]
        if f_shot in loco_pos_map:
            rp = loco_pos_map[f_shot]
        else:
            u_m = (f_shot - 1) / float(max(1, n_shot - 1))
            rp = _eval_vec3_lerp(base_p, end_p, u_m)
        yaw_d = loco_yaw_map.get(f_shot, base_yaw)
        yaw_r = math.radians(yaw_d)
        # Mouth is at `z + 1.48m` and `+0.20m` along character `+Y` forward `(-sin(yaw), cos(yaw))`
        fwd_xy = (-math.sin(yaw_r), math.cos(yaw_r), 0.0)
        mouth_pos = (rp[0] + fwd_xy[0] * 0.18, rp[1] + fwd_xy[1] * 0.18, rp[2] + 1.48)

        d_cur = math.dist(mouth_pos, cp)
        v_rad = ((d_cur - prev_dist) * fps) if prev_dist is not None else 0.0
        prev_dist = d_cur
        occ_val = 1.0 - door_open_By_f[f_shot]

        ctrl_frames.append(
            compute_3d_acoustic_frame(
                time_sec=t_rel,
                source_pos=mouth_pos,
                cam_pos=cp,
                cam_look_at=cl,
                source_forward=fwd_xy,
                is_dialogue=True,
                weather=weather,
                door_occlusion=occ_val,
                radial_vel_m_s=v_rad,
            )
        )

    return SpatialAudioTrajectory(frames=ctrl_frames, is_dialogue=True, control_fps=fps)


def build_projectile_or_sfx_trajectory(
    shot_manifest: Any,
    samples_xyz: Sequence[Sequence[float]],
    fps: int = 24,
) -> SpatialAudioTrajectory:
    """Build dynamic 3D trajectory (with real Doppler shift!) for flying arrows, thrown bottles & moving SFX."""
    sm = shot_manifest if isinstance(shot_manifest, dict) else shot_manifest.__dict__
    weather = str((sm.get("lighting") or {}).get("weather") or "clear")
    cam_poses = build_shot_camera_pose_table(sm)
    n_shot = len(cam_poses)
    ctrl_frames: List[SpatialControlFrame] = []
    prev_d: Optional[float] = None

    for k, row in enumerate(samples_xyz):
        f_idx = int(row[0]) if len(row) >= 4 else (k + 1)
        pos = (float(row[-3]), float(row[-2]), float(row[-1])) if len(row) >= 4 else (float(row[0]), float(row[1]), float(row[2]))
        cp, cl = cam_poses[max(0, min(n_shot - 1, f_idx - 1))]
        d_cur = math.dist(pos, cp)
        v_rad = ((d_cur - prev_d) * fps) if prev_d is not None else 0.0
        prev_d = d_cur
        ctrl_frames.append(
            compute_3d_acoustic_frame(
                time_sec=k / float(max(12, fps)),
                source_pos=pos,
                cam_pos=cp,
                cam_look_at=cl,
                is_dialogue=False,
                weather=weather,
                radial_vel_m_s=v_rad,
            )
        )
    return SpatialAudioTrajectory(frames=ctrl_frames, is_dialogue=False, control_fps=float(fps))


def render_spatial_trajectory_stereo_48k(
    src_l: np.ndarray,
    src_r: np.ndarray,
    traj: SpatialAudioTrajectory,
    base_volume: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render `(dry_l, dry_r, wet_send_l, wet_send_r)` at 48kHz through a time-varying 3D `SpatialAudioTrajectory`!"""
    n_in = len(src_l)
    if n_in == 0 or not traj.frames:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, z

    mono = 0.5 * (src_l.astype(np.float64) + src_r.astype(np.float64))

    # 1. Optional Doppler time-warping when radial speed causes >0.4% pitch shift
    dopplers = np.array([f.doppler_ratio for f in traj.frames], dtype=np.float64)
    if float(np.max(np.abs(dopplers - 1.0))) > 0.004 and len(traj.frames) >= 2:
        t_ctrl = np.linspace(0.0, 1.0, len(traj.frames), dtype=np.float64)
        u_grid = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
        inst_rate = np.interp(u_grid, t_ctrl, dopplers)
        phase = np.cumsum(inst_rate)
        phase = (phase - phase[0]) / max(1e-9, phase[-1]) * (n_in - 1)
        mono = np.interp(phase, np.arange(n_in, dtype=np.float64), mono)

    n = len(mono)
    ctrl_idx = np.array([f.time_sec * SAMPLE_RATE_HZ for f in traj.frames], dtype=np.float64)
    if ctrl_idx[-1] < n - 1:
        ctrl_idx = np.linspace(0.0, float(n - 1), len(traj.frames), dtype=np.float64)
    s_grid = np.arange(n, dtype=np.float64)

    # 2. Spectral shaping: Proximity Warmth (<180Hz) + Far-Field HPF + Time-Varying Air/Occlusion Low-Pass Blend!
    mean_hp = float(np.mean([f.highpass_hz for f in traj.frames]))
    mean_prox = float(np.mean([f.proximity_boost for f in traj.frames]))
    sig_bright = mono
    if mean_hp > 75.0 and n > 32:
        sos_hp = signal.butter(2, min(0.45, mean_hp / (0.5 * SAMPLE_RATE_HZ)), btype="highpass", output="sos")
        sig_bright = signal.sosfilt(sos_hp, sig_bright)
    elif mean_prox > 0.12 and n > 32:
        # Warm close-mic chest boost around 155Hz (`+2.6 dB * mean_prox`)
        sos_low = signal.butter(2, 185.0 / (0.5 * SAMPLE_RATE_HZ), btype="lowpass", output="sos")
        sig_bright = sig_bright + (0.34 * mean_prox) * signal.sosfilt(sos_low, sig_bright)

    # Smooth continuous crossfade between Bright (`18kHz`), Mid-Air (`4.8kHz`), and Occluded/Far (`1.1kHz`) bands
    # so moving cameras & opening stone doors sweep filter cutoff seamlessly with zero zipper noise!
    lps = np.interp(s_grid, ctrl_idx, np.array([f.lowpass_hz for f in traj.frames], dtype=np.float64))
    if float(np.min(lps)) < 15500.0 and n > 32:
        sos_mid = signal.butter(2, 4800.0 / (0.5 * SAMPLE_RATE_HZ), btype="lowpass", output="sos")
        sos_occ = signal.butter(2, 1100.0 / (0.5 * SAMPLE_RATE_HZ), btype="lowpass", output="sos")
        sig_mid = signal.sosfilt(sos_mid, sig_bright)
        sig_occ = signal.sosfilt(sos_occ, sig_bright)

        w_bright = np.clip((lps - 4800.0) / (16500.0 - 4800.0), 0.0, 1.0)
        w_occ = np.clip((4800.0 - lps) / (4800.0 - 1100.0), 0.0, 1.0)
        w_mid = np.maximum(0.0, 1.0 - w_bright - w_occ)
        shaped = w_bright * sig_bright + w_mid * sig_mid + w_occ * sig_occ
    else:
        shaped = sig_bright

    # 3. Time-Varying Distance Gain + Constant-Power ILD Pan + Fractional-Sample Binaural ITD!
    gains = np.interp(s_grid, ctrl_idx, np.array([f.direct_gain for f in traj.frames], dtype=np.float64)) * float(base_volume)
    pans = np.interp(s_grid, ctrl_idx, np.array([f.pan for f in traj.frames], dtype=np.float64))
    itds = np.interp(s_grid, ctrl_idx, np.array([f.itd_sec for f in traj.frames], dtype=np.float64)) * SAMPLE_RATE_HZ

    angles = (np.clip(pans, -1.0, 1.0) + 1.0) * (math.pi * 0.25)
    gain_l = gains * np.cos(angles) * 1.41421356
    gain_r = gains * np.sin(angles) * 1.41421356

    # Delay Left ear when `itds < 0` (source on Right); delay Right ear when `itds > 0` (source on Left)
    delay_l = np.maximum(0.0, -itds)
    delay_r = np.maximum(0.0, itds)
    sig_l = np.interp(np.clip(s_grid - delay_l, 0.0, n - 1.0), s_grid, shaped) * gain_l
    sig_r = np.interp(np.clip(s_grid - delay_r, 0.0, n - 1.0), s_grid, shaped) * gain_r

    # Subtle contralateral Pinna/Head-Shadow damping (`>3.5kHz` drops up to 22% on shadowed ear)
    if n > 32 and float(np.max(np.abs(pans))) > 0.18:
        sos_hs = signal.butter(1, 3400.0 / (0.5 * SAMPLE_RATE_HZ), btype="lowpass", output="sos")
        hs_l = np.clip(pans, 0.0, 1.0) * 0.24   # Source on Right -> Left ear shadowed
        hs_r = np.clip(-pans, 0.0, 1.0) * 0.24  # Source on Left -> Right ear shadowed
        sig_l = sig_l * (1.0 - hs_l) + signal.sosfilt(sos_hs, sig_l) * hs_l
        sig_r = sig_r * (1.0 - hs_r) + signal.sosfilt(sos_hs, sig_r) * hs_r

    # 4. Discrete Stereo Early Architectural Reflections (`7.5ms / 15.5ms / 26.5ms` Haas decorrelated taps!)
    early_env = np.interp(s_grid, ctrl_idx, np.array([f.early_send for f in traj.frames], dtype=np.float64))
    rev_env = np.interp(s_grid, ctrl_idx, np.array([f.reverb_send for f in traj.frames], dtype=np.float64))

    er_l = np.zeros(n, dtype=np.float64)
    er_r = np.zeros(n, dtype=np.float64)
    if float(np.max(early_env)) > 0.01 and n > 1600:
        src_er = shaped * gains * early_env
        for tap_ms_l, tap_ms_r, g_tap in ((7.8, 10.4, 0.46), (16.2, 13.7, -0.32), (27.5, 31.0, 0.21)):
            dl = int(round(tap_ms_l * 0.001 * SAMPLE_RATE_HZ))
            dr = int(round(tap_ms_r * 0.001 * SAMPLE_RATE_HZ))
            if dl < n:
                er_l[dl:] += src_er[: n - dl] * g_tap
            if dr < n:
                er_r[dr:] += src_er[: n - dr] * (g_tap * 0.92)

    dry_l = (sig_l + er_l).astype(np.float32)
    dry_r = (sig_r + er_r).astype(np.float32)
    wet_l = (sig_l * rev_env).astype(np.float32)
    wet_r = (sig_r * rev_env).astype(np.float32)
    return dry_l, dry_r, wet_l, wet_r
