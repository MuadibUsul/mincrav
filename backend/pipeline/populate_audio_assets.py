"""Synthesize 100% royalty-free 48kHz Stereo Cinema SFX, Round-Robin Foley & 4-Stem Adaptive Scores.

Builds a comprehensive, zero-external-copyright Studio Audio Library:
- `assets/sfx/` (34 WAVs):
  * 5 surface types × 3 Round-Robin variants (`footstep_{stone,wood,grass,snow,stone_wet}_{01..03}.wav`) + base files,
  * Equipment & Combat Foley (`armor_plate_clink.wav`, `cloth_rustle.wav`, `greatsword_whoosh_metal.wav`,
    `shield_brace_thud.wav`, `sword_swing.wav`, `chain_sway_creak.wav`),
  * Environmental Loops (`rain_ambience.wav`, `snow_wind_ambience.wav`, `fire_brazier_loop.wav`,
    `forest_breeze_birds.wav`),
  * Cinema Transitions & Impacts (`cinematic_whoosh_soft.wav`, `sub_bass_drop.wav`, `impact_braaam_hit.wav`,
    `impact_boom.wav`, `door_creak_open.wav`, `thunder_crack.wav`, `heartbeat_tension.wav`, `creeper_fuse.wav`).
- `assets/bgm/stems/` (3 Themes × 4 Phase-Locked Stereo Stems = 12 WAVs, `16.0s` seamless loops):
  * `epic_vanguard_{pad,ostinato,taiko,brass}.wav` (D-minor Heroic Citadel Score, 90 BPM),
  * `mystery_red_door_{pad,ostinato,taiko,brass}.wav` (C-minor Suspense Thriller Score, 75 BPM),
  * `frost_alliance_{pad,ostinato,taiko,brass}.wav` (A-minor Adventure Journey Score, 90 BPM).
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SFX_DIR = PROJECT_ROOT / "assets" / "sfx"
BGM_DIR = PROJECT_ROOT / "assets" / "bgm"
STEMS_DIR = BGM_DIR / "stems"
SR = 48000


def _save_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray | None = None, peak_target: float = 0.88) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    l_f = np.asarray(left, dtype=np.float64)
    r_f = np.asarray(left if right is None else right, dtype=np.float64)
    pk = max(float(np.max(np.abs(l_f))), float(np.max(np.abs(r_f))), 1e-8)
    scale = peak_target / pk if pk > peak_target or pk > 0.05 else 1.0
    interleaved = np.empty(len(l_f) * 2, dtype="<i2")
    interleaved[0::2] = np.clip(l_f * scale * 32767.0, -32767.0, 32767.0).astype("<i2")
    interleaved[1::2] = np.clip(r_f * scale * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(interleaved.tobytes())


def _bp(x: np.ndarray, lo_hz: float, hi_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    sos = signal.butter(order, [max(15.0, lo_hz) / nyq, min(nyq * 0.95, hi_hz) / nyq], btype="bandpass", output="sos")
    return signal.sosfilt(sos, x)


def _lp(x: np.ndarray, fc_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    sos = signal.butter(order, min(nyq * 0.95, max(20.0, fc_hz)) / nyq, btype="lowpass", output="sos")
    return signal.sosfilt(sos, x)


def _seam_loop(sig: np.ndarray, xfade_sec: float = 0.65) -> np.ndarray:
    """Crossfade tail into head so looping regions have zero boundary click."""
    xf = min(len(sig) // 4, int(round(xfade_sec * SR)))
    if xf < 16:
        return sig
    out = sig.copy()
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(xf) / float(xf)))
    out[:xf] = out[:xf] * w + out[-xf:] * (1.0 - w)
    return out


def populate_sfx() -> None:
    rng = np.random.default_rng(2026)
    SFX_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Multi-Variant Surface Footsteps (`_01`, `_02`, `_03` + base file)
    surfaces = [
        ("stone", 125.0, 1800.0, 4200.0, 0.24),
        ("stone_wet", 118.0, 2400.0, 7800.0, 0.26),
        ("wood", 92.0, 420.0, 1650.0, 0.23),
        ("grass", 78.0, 1200.0, 5600.0, 0.25),
        ("snow", 85.0, 950.0, 3800.0, 0.28),
    ]
    for surf, heel_hz, grit_lo, grit_hi, dur in surfaces:
        for var_i in range(1, 4):
            t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
            f_mult = 0.92 + 0.08 * var_i
            heel = np.sin(2.0 * np.pi * (heel_hz * f_mult * np.exp(-t * 16.0)) * t) * np.exp(-t * 24.0)
            grit = _bp(rng.standard_normal(len(t)), grit_lo * f_mult, grit_hi, order=2) * np.exp(-t * (18.0 + var_i * 2.5))
            if surf == "snow":
                crunch = _bp(rng.standard_normal(len(t)), 1400.0, 4800.0) * (np.sin(np.pi * np.minimum(1.0, t / 0.14)) ** 2) * 0.55
                sig = heel * 0.45 + grit * 0.45 + crunch
            elif surf == "stone_wet":
                splash = _bp(rng.standard_normal(len(t)), 3200.0, 9500.0) * np.exp(-np.maximum(0.0, t - 0.025) * 20.0) * 0.48
                sig = heel * 0.75 + grit * 0.50 + splash
            elif surf == "wood":
                hollow = np.sin(2.0 * np.pi * (186.0 * f_mult) * t) * np.exp(-t * 19.0) * 0.45
                sig = heel * 0.80 + hollow + grit * 0.35
            else:
                sig = heel * 0.80 + grit * 0.55

            v_path = SFX_DIR / f"footstep_{surf}_{var_i:02d}.wav"
            _save_stereo_wav(v_path, sig, sig * 0.97, peak_target=0.82)
            if var_i == 1:
                _save_stereo_wav(SFX_DIR / f"footstep_{surf}.wav", sig, sig * 0.97, peak_target=0.82)

    # 2. Heavy Forged Plate-Armor Clink (`armor_plate_clink.wav`) & Cloth Rustle (`cloth_rustle.wav`)
    t_ar = np.linspace(0.0, 0.22, int(SR * 0.22), endpoint=False)
    modes = [1180.0, 1740.0, 2630.0, 3890.0, 5120.0]
    clink_l = sum(
        (0.45 / (i + 1)) * np.sin(2.0 * np.pi * f * t_ar + i * 0.4) * np.exp(-t_ar * (26.0 + i * 6.0))
        for i, f in enumerate(modes)
    )
    scrape = _bp(rng.standard_normal(len(t_ar)), 2200.0, 6800.0) * np.exp(-t_ar * 32.0) * 0.28
    leather = _bp(rng.standard_normal(len(t_ar)), 350.0, 1100.0) * np.exp(-t_ar * 20.0) * 0.30
    _save_stereo_wav(SFX_DIR / "armor_plate_clink.wav", clink_l + scrape + leather, clink_l * 0.92 + scrape + leather, 0.78)

    t_cl = np.linspace(0.0, 0.20, int(SR * 0.20), endpoint=False)
    rustle = _bp(rng.standard_normal(len(t_cl)), 900.0, 4600.0) * (np.sin(np.pi * (t_cl / 0.20)) ** 1.4)
    _save_stereo_wav(SFX_DIR / "cloth_rustle.wav", rustle, rustle * 0.94, 0.55)

    # 3. Heroic Broad Greatsword Whoosh + Steel Ring (`greatsword_whoosh_metal.wav` & `sword_swing.wav`)
    t_sw = np.linspace(0.0, 0.56, int(SR * 0.56), endpoint=False)
    sw_env = (np.sin(np.pi * np.minimum(1.0, t_sw / 0.46)) ** 1.8) * np.exp(-t_sw * 1.4)
    air_cut = _bp(rng.standard_normal(len(t_sw)), 280.0, 2600.0) * sw_env * 0.95
    low_weight = np.sin(2.0 * np.pi * (145.0 - 65.0 * (t_sw / 0.56)) * t_sw) * sw_env * 0.45
    blade_sing = (
        0.20 * np.sin(2.0 * np.pi * 1480.0 * t_sw) * np.exp(-t_sw * 6.5)
        + 0.12 * np.sin(2.0 * np.pi * 2975.0 * t_sw) * np.exp(-t_sw * 8.5)
    )
    _save_stereo_wav(
        SFX_DIR / "greatsword_whoosh_metal.wav",
        air_cut + low_weight + blade_sing,
        air_cut * 0.90 + low_weight + blade_sing * 1.08,
        0.86,
    )
    _save_stereo_wav(SFX_DIR / "sword_swing.wav", air_cut + blade_sing, air_cut * 0.94 + blade_sing, 0.84)

    # 4. Tower Shield Brace Thud (`shield_brace_thud.wav`) & Hanging Iron Chain Creak (`chain_sway_creak.wav`)
    t_sh = np.linspace(0.0, 0.36, int(SR * 0.36), endpoint=False)
    oak_body = np.sin(2.0 * np.pi * (96.0 * np.exp(-t_sh * 8.0) + 48.0) * t_sh) * np.exp(-t_sh * 13.0)
    bronze_rim = np.sin(2.0 * np.pi * 840.0 * t_sh) * np.exp(-t_sh * 22.0) * 0.25
    grit_thud = _lp(rng.standard_normal(len(t_sh)), 900.0) * np.exp(-t_sh * 25.0) * 0.45
    _save_stereo_wav(SFX_DIR / "shield_brace_thud.wav", oak_body + bronze_rim + grit_thud, None, 0.84)

    t_ch = np.linspace(0.0, 0.65, int(SR * 0.65), endpoint=False)
    ch_sig = sum(
        0.35 * np.sin(2.0 * np.pi * (1620.0 + k * 430.0) * np.maximum(0.0, t_ch - k * 0.14))
        * np.exp(-np.maximum(0.0, t_ch - k * 0.14) * 28.0)
        * (t_ch >= k * 0.14)
        for k in range(3)
    )
    _save_stereo_wav(SFX_DIR / "chain_sway_creak.wav", ch_sig, ch_sig * 0.88, 0.68)

    # 5. Hinged Wooden/Iron Door Creak + Latch Click (`door_creak_open.wav`)
    t_dr = np.linspace(0.0, 1.15, int(SR * 1.15), endpoint=False)
    latch = _bp(rng.standard_normal(len(t_dr)), 800.0, 3500.0) * np.exp(-t_dr * 36.0) * 0.7
    creak_f = 235.0 + 68.0 * np.sin(2.0 * np.pi * 1.6 * t_dr)
    creak_ph = 2.0 * np.pi * np.cumsum(creak_f) / SR
    creak_body = (
        0.55 * np.sin(creak_ph) + 0.28 * np.sin(2.0 * creak_ph) + 0.16 * np.sin(3.0 * creak_ph)
    ) * (np.sin(np.pi * np.clip((t_dr - 0.08) / 0.95, 0.0, 1.0)) ** 1.3)
    _save_stereo_wav(SFX_DIR / "door_creak_open.wav", latch + creak_body * 0.65, latch * 0.9 + creak_body * 0.60, 0.82)

    # 6. Cinema Transitions & Climax Impacts (`cinematic_whoosh_soft`, `sub_bass_drop`, `impact_braaam_hit`, `impact_boom`)
    t_wh = np.linspace(0.0, 0.85, int(SR * 0.85), endpoint=False)
    wh_env = np.sin(np.pi * (t_wh / 0.85)) ** 2.2
    wh_l = _bp(rng.standard_normal(len(t_wh)), 120.0, 1450.0) * wh_env
    wh_r = _bp(rng.standard_normal(len(t_wh)), 130.0, 1550.0) * wh_env
    _save_stereo_wav(SFX_DIR / "cinematic_whoosh_soft.wav", wh_l, wh_r, 0.72)

    t_sb = np.linspace(0.0, 1.6, int(SR * 1.6), endpoint=False)
    sb_ph = 2.0 * np.pi * np.cumsum(78.0 * np.exp(-t_sb * 2.1) + 29.0) / SR
    sb_sig = np.sin(sb_ph) * np.exp(-t_sb * 2.2)
    _save_stereo_wav(SFX_DIR / "sub_bass_drop.wav", sb_sig, sb_sig, 0.88)

    # Zimmer-style Low Brass + Taiko Climax Hit (`impact_braaam_hit.wav`)
    t_br = np.linspace(0.0, 2.4, int(SR * 2.4), endpoint=False)
    taiko_hit = np.sin(2.0 * np.pi * np.cumsum(105.0 * np.exp(-t_br * 5.0) + 36.0) / SR) * np.exp(-t_br * 2.6)
    brass_env = np.minimum(1.0, t_br / 0.06) * np.exp(-t_br * 1.15)
    brass_stack = sum(
        w * np.tanh(2.4 * (0.65 * np.sin(2.0 * np.pi * f * t_br) + 0.35 * signal.sawtooth(2.0 * np.pi * f * t_br)))
        for f, w in ((36.71, 0.45), (73.42, 0.38), (110.0, 0.24), (146.83, 0.20))
    )
    braaam_l = taiko_hit * 0.75 + _lp(brass_stack, 1850.0) * brass_env * 0.65
    braaam_r = taiko_hit * 0.75 + _lp(np.roll(brass_stack, 38), 1950.0) * brass_env * 0.65
    _save_stereo_wav(SFX_DIR / "impact_braaam_hit.wav", braaam_l, braaam_r, 0.90)
    _save_stereo_wav(SFX_DIR / "impact_boom.wav", taiko_hit + _lp(rng.standard_normal(len(t_br)), 450.0) * np.exp(-t_br * 11.0) * 0.5, None, 0.88)

    # 7. Classic Tension & Thunder SFX (`thunder_crack`, `heartbeat_tension`, `creeper_fuse`)
    t_th = np.linspace(0.0, 2.6, int(SR * 2.6), endpoint=False)
    crack_l = _bp(rng.standard_normal(len(t_th)), 400.0, 6500.0) * np.exp(-t_th * 8.5) * 0.85
    rumble_l = _lp(rng.standard_normal(len(t_th)), 210.0) * np.exp(-t_th * 1.05) * 1.6
    rumble_r = _lp(rng.standard_normal(len(t_th)), 220.0) * np.exp(-t_th * 1.05) * 1.6
    _save_stereo_wav(SFX_DIR / "thunder_crack.wav", crack_l + rumble_l, crack_l * 0.85 + rumble_r, 0.90)

    t_hb = np.linspace(0.0, 1.2, int(SR * 1.2), endpoint=False)
    hb = (
        np.sin(2.0 * np.pi * 56.0 * t_hb) * np.exp(-((t_hb - 0.14) ** 2) / 0.0022)
        + np.sin(2.0 * np.pi * 46.0 * t_hb) * np.exp(-((t_hb - 0.36) ** 2) / 0.0032) * 0.78
    )
    _save_stereo_wav(SFX_DIR / "heartbeat_tension.wav", hb, hb, 0.85)

    t_cf = np.linspace(0.0, 1.4, int(SR * 1.4), endpoint=False)
    cf = _bp(rng.standard_normal(len(t_cf)), 1800.0, 9500.0) * (0.2 + 0.8 * (t_cf / 1.4)) * np.exp(-np.maximum(0.0, t_cf - 1.25) * 18.0)
    _save_stereo_wav(SFX_DIR / "creeper_fuse.wav", cf, cf * 0.95, 0.78)

    # 8. Seamless Stereo Environmental Ambience Loops (`rain`, `snow_wind`, `fire_brazier`, `forest_breeze_birds`)
    dur_amb = 8.0
    n_amb = int(SR * dur_amb)
    t_amb = np.linspace(0.0, dur_amb, n_amb, endpoint=False)

    rain_l = _seam_loop(_bp(rng.standard_normal(n_amb), 650.0, 7200.0) * 0.55 + _lp(rng.standard_normal(n_amb), 380.0) * 0.35)
    rain_r = _seam_loop(_bp(rng.standard_normal(n_amb), 680.0, 7400.0) * 0.55 + _lp(rng.standard_normal(n_amb), 390.0) * 0.35)
    _save_stereo_wav(SFX_DIR / "rain_ambience.wav", rain_l, rain_r, 0.65)

    lfo_w = 0.55 + 0.45 * np.sin(2.0 * np.pi * (2.0 / dur_amb) * t_amb)
    wind_l = _seam_loop(_bp(rng.standard_normal(n_amb), 180.0, 1150.0) * lfo_w)
    wind_r = _seam_loop(_bp(rng.standard_normal(n_amb), 195.0, 1220.0) * (0.55 + 0.45 * np.cos(2.0 * np.pi * (2.0 / dur_amb) * t_amb)))
    _save_stereo_wav(SFX_DIR / "snow_wind_ambience.wav", wind_l, wind_r, 0.62)

    # Warm Torch / Brazier Fire Crackle Loop (`fire_brazier_loop.wav`)
    roar_l = _lp(rng.standard_normal(n_amb), 280.0) * (0.65 + 0.35 * np.sin(2.0 * np.pi * 0.75 * t_amb))
    roar_r = _lp(rng.standard_normal(n_amb), 290.0) * (0.65 + 0.35 * np.cos(2.0 * np.pi * 0.75 * t_amb))
    pops_l = np.zeros(n_amb)
    pops_r = np.zeros(n_amb)
    for _ in range(55):
        idx = int(rng.integers(0, n_amb - 900))
        pop_len = int(rng.integers(240, 750))
        pop_w = _bp(rng.standard_normal(pop_len), 1600.0, 7800.0) * np.exp(-np.linspace(0.0, 5.0, pop_len)) * rng.uniform(0.3, 0.9)
        if rng.random() < 0.5:
            pops_l[idx : idx + pop_len] += pop_w
            pops_r[idx : idx + pop_len] += pop_w * 0.45
        else:
            pops_r[idx : idx + pop_len] += pop_w
            pops_l[idx : idx + pop_len] += pop_w * 0.45
    _save_stereo_wav(SFX_DIR / "fire_brazier_loop.wav", _seam_loop(roar_l * 0.55 + pops_l), _seam_loop(roar_r * 0.55 + pops_r), 0.62)

    # Forest Breeze + Distant Woodland Chimes/Birds (`forest_breeze_birds.wav`)
    breeze_l = _bp(rng.standard_normal(n_amb), 320.0, 2100.0) * (0.45 + 0.25 * np.sin(2.0 * np.pi * 0.25 * t_amb))
    breeze_r = _bp(rng.standard_normal(n_amb), 340.0, 2200.0) * (0.45 + 0.25 * np.cos(2.0 * np.pi * 0.25 * t_amb))
    for chirp_t, f_base in ((1.2, 2650.0), (1.42, 3120.0), (4.6, 2480.0), (4.85, 2940.0)):
        c_i = int(chirp_t * SR)
        c_n = int(0.14 * SR)
        ct = np.linspace(0.0, 0.14, c_n, endpoint=False)
        chirp = np.sin(2.0 * np.pi * (f_base + 420.0 * np.sin(2.0 * np.pi * 14.0 * ct)) * ct) * (np.sin(np.pi * (ct / 0.14)) ** 2) * 0.16
        breeze_l[c_i : c_i + c_n] += chirp * 0.8
        breeze_r[c_i : c_i + c_n] += chirp * 0.4
    _save_stereo_wav(SFX_DIR / "forest_breeze_birds.wav", _seam_loop(breeze_l), _seam_loop(breeze_r), 0.55)

    # 9. P0 Combat Clash Sparks, Bow Release Twang, Arcane Blast & Warhorse Gallop Hooves!
    t_cl = np.linspace(0.0, 0.72, int(SR * 0.72), endpoint=False)
    anvil_modes = [985.0, 1612.0, 2418.0, 3690.0, 5240.0, 6810.0]
    clash_ring = sum(
        (0.50 / (i + 1)) * np.sin(2.0 * np.pi * (f * (1.0 + 0.008 * np.exp(-t_cl * 14.0))) * t_cl) * np.exp(-t_cl * (7.5 + i * 2.8))
        for i, f in enumerate(anvil_modes)
    )
    clash_transient = _bp(rng.standard_normal(len(t_cl)), 1800.0, 9600.0) * np.exp(-t_cl * 38.0) * 0.85
    clash_thud = np.sin(2.0 * np.pi * (120.0 * np.exp(-t_cl * 12.0) + 45.0) * t_cl) * np.exp(-t_cl * 18.0) * 0.65
    _save_stereo_wav(
        SFX_DIR / "sword_clash_sparks.wav",
        clash_ring + clash_transient + clash_thud,
        np.roll(clash_ring, 22) * 0.96 + clash_transient * 0.90 + clash_thud,
        0.92,
    )

    t_bw = np.linspace(0.0, 0.42, int(SR * 0.42), endpoint=False)
    string_twang = (
        0.60 * np.sin(2.0 * np.pi * (168.0 * np.exp(-t_bw * 3.2)) * t_bw)
        + 0.30 * np.sin(2.0 * np.pi * 336.0 * t_bw)
    ) * np.exp(-t_bw * 11.0)
    arrow_zip = _bp(rng.standard_normal(len(t_bw)), 2200.0, 8200.0) * np.exp(-np.maximum(0.0, t_bw - 0.03) * 18.0) * 0.65
    _save_stereo_wav(SFX_DIR / "bow_release_twang.wav", string_twang + arrow_zip, string_twang * 0.92 + arrow_zip * 1.05, 0.86)

    t_arc = np.linspace(0.0, 1.35, int(SR * 1.35), endpoint=False)
    arc_sweep = np.sin(2.0 * np.pi * np.cumsum(180.0 + 620.0 * np.sin(np.pi * np.minimum(1.0, t_arc / 0.85))) / SR)
    arc_shimmer = _bp(rng.standard_normal(len(t_arc)), 1400.0, 6500.0) * np.exp(-t_arc * 2.5) * 0.45
    _save_stereo_wav(SFX_DIR / "arcane_blast_surge.wav", arc_sweep * np.exp(-t_arc * 2.1) * 0.65 + arc_shimmer, None, 0.88)

    t_hf = np.linspace(0.0, 0.52, int(SR * 0.52), endpoint=False)
    hoof = np.zeros_like(t_hf)
    for beat_t, f_h in ((0.0, 155.0), (0.11, 172.0), (0.23, 142.0)):
        m_h = t_hf >= beat_t
        lt = t_hf[m_h] - beat_t
        hoof[m_h] += (
            np.sin(2.0 * np.pi * (f_h * np.exp(-lt * 16.0)) * lt) * np.exp(-lt * 26.0) * 0.8
            + _bp(rng.standard_normal(int(np.sum(m_h))), 600.0, 2800.0) * np.exp(-lt * 32.0) * 0.45
        )
    _save_stereo_wav(SFX_DIR / "horse_gallop_hooves.wav", hoof, hoof * 0.95, 0.85)


def _render_theme_stems(
    theme_id: str,
    dur_sec: float,
    bpm: float,
    chord_prog_hz: List[List[float]],
    melody_notes: List[Tuple[float, float, float]],  # (beat_start, dur_beats, freq_hz)
) -> None:
    """Synthesize 4 strictly phase-locked stereo stems (`pad`, `ostinato`, `taiko`, `brass`) for `theme_id`."""
    n = int(round(dur_sec * SR))
    t = np.arange(n, dtype=np.float64) / float(SR)
    beat_sec = 60.0 / bpm
    total_beats = dur_sec / beat_sec
    beats_per_chord = total_beats / len(chord_prog_hz)

    # 1. STEM 1: Lush Stereo Strings / Cello Drone Pad (`_pad.wav`)
    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    for c_i, chord in enumerate(chord_prog_hz):
        cs = c_i * beats_per_chord * beat_sec
        ce = (c_i + 1) * beats_per_chord * beat_sec
        mask = (t >= max(0.0, cs - 0.35)) & (t < min(dur_sec, ce + 0.35))
        lt = t[mask] - cs
        c_dur = ce - cs
        env = np.clip((lt + 0.35) / 0.70, 0.0, 1.0) * np.clip((c_dur + 0.35 - lt) / 0.70, 0.0, 1.0)
        sig_l = np.zeros_like(lt)
        sig_r = np.zeros_like(lt)
        for f in chord:
            # Detuned chorus strings (`-4 cents` left, `+4 cents` right) for rich stereo orchestra width!
            fl, fr = f * 0.9977, f * 1.0023
            sig_l += 0.55 * np.sin(2.0 * np.pi * fl * lt) + 0.22 * signal.sawtooth(2.0 * np.pi * fl * lt, width=0.5)
            sig_r += 0.55 * np.sin(2.0 * np.pi * fr * lt + 0.4) + 0.22 * signal.sawtooth(2.0 * np.pi * fr * lt + 0.4, width=0.5)
        pad_l[mask] += (sig_l / len(chord)) * env
        pad_r[mask] += (sig_r / len(chord)) * env
    pad_l = _seam_loop(_lp(pad_l, 1150.0))
    pad_r = _seam_loop(_lp(pad_r, 1180.0))
    _save_stereo_wav(STEMS_DIR / f"{theme_id}_pad.wav", pad_l, pad_r, 0.76)

    # 2. STEM 2: Spiccato Strings / Harp Arpeggio Ostinato (`_ostinato.wav`)
    ost_l = np.zeros(n, dtype=np.float64)
    ost_r = np.zeros(n, dtype=np.float64)
    sub_step = beat_sec * 0.5  # 8th-note driving pulse!
    n_steps = int(round(dur_sec / sub_step))
    arp_pattern = (0, 1, 2, 1, 3, 2, 1, 2)
    for st_i in range(n_steps):
        s0 = st_i * sub_step
        c_idx = min(len(chord_prog_hz) - 1, int((s0 / dur_sec) * len(chord_prog_hz)))
        chord = chord_prog_hz[c_idx]
        note_f = chord[arp_pattern[st_i % len(arp_pattern)] % len(chord)] * 2.0
        s_idx = int(round(s0 * SR))
        note_n = min(int(sub_step * 1.35 * SR), n - s_idx)
        if note_n < 32:
            continue
        nt = np.arange(note_n, dtype=np.float64) / float(SR)
        accent = 1.0 if (st_i % 4 == 0) else (0.78 if st_i % 2 == 0 else 0.62)
        pluck = (
            0.60 * np.sin(2.0 * np.pi * note_f * nt)
            + 0.28 * np.sin(4.0 * np.pi * note_f * nt)
            + 0.12 * np.sin(6.0 * np.pi * note_f * nt)
        ) * np.minimum(1.0, nt / 0.008) * np.exp(-nt * 6.8) * accent
        pan_w = 0.65 if (st_i % 2 == 0) else 0.35
        ost_l[s_idx : s_idx + note_n] += pluck * pan_w
        ost_r[s_idx : s_idx + note_n] += pluck * (1.0 - pan_w + 0.2)
    _save_stereo_wav(STEMS_DIR / f"{theme_id}_ostinato.wav", _seam_loop(ost_l, 0.25), _seam_loop(ost_r, 0.25), 0.78)

    # 3. STEM 3: War Taiko & Cinema Percussion (`_taiko.wav`)
    tk_l = np.zeros(n, dtype=np.float64)
    tk_r = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(abs(hash(theme_id)) % 9999)
    n_beats = int(round(total_beats))
    for b_i in range(n_beats):
        b_in_bar = b_i % 4
        # Downbeat heavy Taiko (`0`), syncopated mid-tom (`1.5`, `2`), rim pulse (`3`)
        sub_hits = [(0.0, 1.0, 68.0)] if b_in_bar == 0 else ([(0.0, 0.72, 82.0), (0.5, 0.48, 105.0)] if b_in_bar == 2 else [(0.0, 0.36, 130.0)])
        for sub_off, vel, f_drum in sub_hits:
            h_sec = (b_i + sub_off) * beat_sec
            h_idx = int(round(h_sec * SR))
            h_n = min(int(0.48 * SR), n - h_idx)
            if h_n < 32:
                continue
            ht = np.arange(h_n, dtype=np.float64) / float(SR)
            ph = 2.0 * np.pi * np.cumsum(f_drum * np.exp(-ht * 9.0) + f_drum * 0.48) / SR
            body = np.sin(ph) * np.exp(-ht * 7.2) * vel
            skin = _bp(rng.standard_normal(h_n), 400.0, 2800.0) * np.exp(-ht * 26.0) * 0.32 * vel
            tk_l[h_idx : h_idx + h_n] += body + skin
            tk_r[h_idx : h_idx + h_n] += body + skin * 0.90
    _save_stereo_wav(STEMS_DIR / f"{theme_id}_taiko.wav", _seam_loop(tk_l, 0.20), _seam_loop(tk_r, 0.20), 0.84)

    # 4. STEM 4: Heroic French Horns / Brass & Soaring Strings Lead (`_brass.wav`)
    br_l = np.zeros(n, dtype=np.float64)
    br_r = np.zeros(n, dtype=np.float64)
    for b_start, b_dur, f_lead in melody_notes:
        ms = int(round(b_start * beat_sec * SR))
        mn = min(int(round(b_dur * beat_sec * SR)), n - ms)
        if mn < 64 or ms >= n:
            continue
        mt = np.arange(mn, dtype=np.float64) / float(SR)
        dur_m = mn / float(SR)
        vib = 1.0 + 0.0045 * np.sin(2.0 * np.pi * 5.2 * mt) * np.clip(mt / 0.35, 0.0, 1.0)
        ph_l = 2.0 * np.pi * np.cumsum(f_lead * vib * 0.9985) / SR
        ph_r = 2.0 * np.pi * np.cumsum(f_lead * vib * 1.0015) / SR
        env_m = np.clip(mt / 0.09, 0.0, 1.0) * np.clip((dur_m - mt) / 0.16, 0.0, 1.0)
        horn_l = _lp(0.55 * np.sin(ph_l) + 0.35 * signal.sawtooth(ph_l) + 0.20 * np.sin(0.5 * ph_l), 2100.0) * env_m
        horn_r = _lp(0.55 * np.sin(ph_r) + 0.35 * signal.sawtooth(ph_r) + 0.20 * np.sin(0.5 * ph_r), 2200.0) * env_m
        br_l[ms : ms + mn] += horn_l
        br_r[ms : ms + mn] += horn_r
    _save_stereo_wav(STEMS_DIR / f"{theme_id}_brass.wav", _seam_loop(br_l, 0.30), _seam_loop(br_r, 0.30), 0.80)


def populate_bgm() -> None:
    BGM_DIR.mkdir(parents=True, exist_ok=True)
    STEMS_DIR.mkdir(parents=True, exist_ok=True)

    # Theme 1: `epic_vanguard` — D minor (Dm -> Bb -> F -> C, 90 BPM = 16.0s for 24 beats)
    _render_theme_stems(
        theme_id="epic_vanguard",
        dur_sec=16.0,
        bpm=90.0,
        chord_prog_hz=[
            [73.42, 146.83, 174.61, 220.00],  # Dm
            [58.27, 116.54, 174.61, 233.08],  # Bb
            [87.31, 130.81, 174.61, 261.63],  # F
            [65.41, 130.81, 196.00, 246.94],  # C / Cmaj7
        ],
        melody_notes=[
            (0.0, 3.0, 293.66), (3.0, 1.5, 349.23), (4.5, 1.5, 440.00),
            (6.0, 4.5, 392.00), (10.5, 1.5, 349.23),
            (12.0, 3.5, 329.63), (15.5, 2.5, 293.66),
            (18.0, 3.5, 392.00), (21.5, 2.5, 329.63),
        ],
    )

    # Theme 2: `mystery_red_door` — C harmonic minor suspense (Cm -> Abmaj7 -> Fm -> G7, 75 BPM = 19.2s for 24 beats)
    _render_theme_stems(
        theme_id="mystery_red_door",
        dur_sec=19.2,
        bpm=75.0,
        chord_prog_hz=[
            [65.41, 130.81, 155.56, 196.00],  # Cm
            [51.91, 103.83, 155.56, 196.00],  # Abmaj7
            [43.65, 87.31, 130.81, 174.61],   # Fm
            [49.00, 98.00, 146.83, 246.94],   # G7(b9)
        ],
        melody_notes=[
            (0.0, 4.0, 261.63), (4.0, 2.0, 311.13),
            (6.0, 5.0, 293.66), (12.0, 4.0, 349.23),
            (16.0, 2.0, 311.13), (18.0, 5.5, 246.94),
        ],
    )

    # Theme 3: `frost_alliance` — A minor / C major sweeping journey (Am -> F -> C -> G, 90 BPM = 16.0s for 24 beats)
    _render_theme_stems(
        theme_id="frost_alliance",
        dur_sec=16.0,
        bpm=90.0,
        chord_prog_hz=[
            [110.00, 164.81, 220.00, 261.63],  # Am
            [87.31, 130.81, 174.61, 261.63],   # F
            [130.81, 164.81, 196.00, 261.63],  # C
            [98.00, 146.83, 196.00, 246.94],   # G
        ],
        melody_notes=[
            (0.0, 2.5, 440.00), (2.5, 1.5, 392.00), (4.0, 2.0, 329.63),
            (6.0, 4.0, 349.23), (10.0, 2.0, 392.00),
            (12.0, 4.0, 523.25), (16.0, 2.0, 493.88),
            (18.0, 5.5, 392.00),
        ],
    )

    # Also keep upgraded full-mix legacy filenames (`adventure_chime.wav`, `horror_drone.wav`, `cyber_pulse.wav`)
    # so every existing VSDL referencing `bgm_asset: "adventure_chime.wav"` immediately sounds rich & stereo!
    for legacy_name, th_id, weights in (
        ("adventure_chime.wav", "frost_alliance", (0.85, 0.75, 0.25, 0.45)),
        ("horror_drone.wav", "mystery_red_door", (0.95, 0.55, 0.25, 0.20)),
        ("cyber_pulse.wav", "epic_vanguard", (0.75, 0.90, 0.80, 0.55)),
    ):
        acc_l: np.ndarray | None = None
        acc_r: np.ndarray | None = None
        for st, w in zip(("pad", "ostinato", "taiko", "brass"), weights):
            with wave.open(str(STEMS_DIR / f"{th_id}_{st}.wav"), "rb") as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
                sl, sr_c = pcm[0::2] * w, pcm[1::2] * w
                acc_l = sl if acc_l is None else (acc_l + sl)
                acc_r = sr_c if acc_r is None else (acc_r + sr_c)
        assert acc_l is not None and acc_r is not None
        _save_stereo_wav(BGM_DIR / legacy_name, acc_l, acc_r, 0.78)


def main() -> int:
    populate_sfx()
    populate_bgm()
    print(f"AUDIO_LIBRARY_READY: sfx={len(list(SFX_DIR.glob('*.wav')))} stems={len(list(STEMS_DIR.glob('*.wav')))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
