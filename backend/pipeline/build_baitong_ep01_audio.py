"""Synthesize Bespoke 48kHz Stereo Sound Effects, Scores & Neural/Mechanical Voiceovers for Episode 1.

Covers every explicit audio cue in 《白瞳逆命录》第一集《死档逃生：白瞳初醒》:
1. Bespoke SFX (`assets/sfx/`):
   - `ep01_hdd_grind_drone.wav`: Teeth-gritting HDD head seek/scrape noise + 42Hz oppressive electronic drone.
   - `ep01_chunk_collapse.wav`: Distant chunk collapse sub-bass rumble + disintegrating pixel dust.
   - `ep01_scavenger_sweep.wav`: Piercing electric arc + digital shred as entities dissolve into green streams.
   - `ep01_null_pointer_screech.wav`: DELETE ray hitting purple-black glitch block -> glass-on-metal screech + stutter.
   - `ep01_eye_gouge_crunch.wav`: Crystalline render-filter data shards ripped out & crushed.
   - `ep01_tinnitus_drop_cello.wav`: Piercing 8.8kHz tinnitus -> sudden vacuum silence -> colossal dark C1/C2 Cello slam!
   - `ep01_halo_obliterate.wav`: Purge halo crash + dimensional version-rift breach.
   - `ep01_wood_punch_mc.wav`: Cheerful rhythmic wooden trunk punching `"咚、咚、咚"` in New Era oak forest.
   - `ep01_error_detuned_piano.wav`: Crisp Windows/system error chime -> eerie detuned descending solo piano notes.
2. Bespoke Episodic Scores (`assets/bgm/`):
   - `ep01_alpha_dread_score.wav`: Oppressive cold industrial Alpha drone & sparse dark pulse (Scenes 1–2).
   - `ep01_awakening_cello_score.wav`: Deep bowed cello & cyber-demonic electronic pulse (Scenes 3–4).
"""

from __future__ import annotations

import math
import sys
import wave
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SFX_DIR = PROJECT_ROOT / "assets" / "sfx"
BGM_DIR = PROJECT_ROOT / "assets" / "bgm"
SR = 48000


def _save_stereo_wav(path: Path, left: np.ndarray, right: Optional[np.ndarray] = None, peak: float = 0.86) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    l_f = np.asarray(left, dtype=np.float64)
    r_f = np.asarray(left if right is None else right, dtype=np.float64)
    pk = max(float(np.max(np.abs(l_f))), float(np.max(np.abs(r_f))), 1e-8)
    sc = peak / pk if pk > 1e-5 else 1.0
    inter = np.empty(len(l_f) * 2, dtype="<i2")
    inter[0::2] = np.clip(l_f * sc * 32767.0, -32767.0, 32767.0).astype("<i2")
    inter[1::2] = np.clip(r_f * sc * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(inter.tobytes())
    return path


def _bp(x: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    sos = signal.butter(order, [max(18.0, lo) / nyq, min(nyq * 0.95, hi) / nyq], btype="bandpass", output="sos")
    return signal.sosfilt(sos, x)


def _lp(x: np.ndarray, fc: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    sos = signal.butter(order, min(nyq * 0.95, max(20.0, fc)) / nyq, btype="lowpass", output="sos")
    return signal.sosfilt(sos, x)


def apply_scavenger_robotic_dsp(wav_path: Path) -> None:
    """Transform Scavenger dialogue WAV into an icy, emotionless mechanical system kernel voice!"""
    if not wav_path.is_file():
        return
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    mono = arr.reshape(-1, nch).mean(axis=1) if nch > 1 else arr
    t = np.arange(len(mono)) / float(sr)

    # Ring modulation (78Hz carrier) + subtle sample-rate crush + dual metallic comb resonance (`9.2ms` & `14.8ms`)
    ring = mono * (0.68 + 0.32 * np.cos(2.0 * np.pi * 82.0 * t))
    step_hold = 2
    crushed = np.repeat(ring[::step_hold], step_hold)[: len(mono)]
    nyq = 0.5 * sr
    sos = signal.butter(2, [280.0 / nyq, min(0.94, 4600.0 / nyq)], btype="bandpass", output="sos")
    band = signal.sosfilt(sos, 0.55 * mono + 0.45 * crushed)

    comb = band.copy()
    for d_ms, gain in ((0.0088, 0.32), (0.0145, -0.22), (0.0230, 0.14)):
        d_n = max(1, int(round(d_ms * sr)))
        if d_n < len(comb):
            comb[d_n:] += gain * band[:-d_n]

    y = np.tanh(comb * 1.45)
    pk = max(float(np.max(np.abs(y))), 1e-6)
    y = (y / pk) * 0.84
    pcm = np.clip(y * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wfo:
        wfo.setnchannels(1)
        wfo.setsampwidth(2)
        wfo.setframerate(sr)
        wfo.writeframes(pcm.tobytes())


def apply_glitch_bitcrush_dsp(wav_path: Path, crush_mix: float = 0.09) -> None:
    """Apply `3d.md` 五.3 Stage-2 `5% - 10%` subtle Bitcrusher electronic erosion to S12 retort."""
    if not wav_path.is_file():
        return
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    mono = arr.reshape(-1, nch).mean(axis=1) if nch > 1 else arr
    # 5-bit amplitude quantization + 3x sample hold mixed at 9%
    held = np.repeat(mono[::3], 3)[: len(mono)]
    quant = np.round(held * 24.0) / 24.0
    y = (1.0 - crush_mix) * mono + crush_mix * np.tanh(quant * 1.6)
    pk = max(float(np.max(np.abs(y))), 1e-6)
    pcm = np.clip((y / pk) * 0.86 * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wfo:
        wfo.setnchannels(1)
        wfo.setsampwidth(2)
        wfo.setframerate(sr)
        wfo.writeframes(pcm.tobytes())


def apply_awakened_him_void_dsp(wav_path: Path, epilogue_whisper: bool = False) -> None:
    """Apply `3d.md` 五.3 Stage-3 proximity chest warmth (`-0.5` semitone feel) + cold hall/void reverb."""
    if not wav_path.is_file():
        return
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    mono = arr.reshape(-1, nch).mean(axis=1) if nch > 1 else arr
    # Subtle -3% pitch/formant deepen via linear resample + low-mid proximity boost + cold Schroeder taps
    n_out = int(round(len(mono) * 1.028))
    x_old = np.linspace(0.0, 1.0, len(mono))
    x_new = np.linspace(0.0, 1.0, n_out)
    deep = np.interp(x_new, x_old, mono)
    nyq = 0.5 * sr
    low_boost = signal.sosfilt(signal.butter(2, min(0.9, 240.0 / nyq), btype="lowpass", output="sos"), deep)
    base = deep + 0.28 * low_boost
    tail_pad = np.zeros(int(sr * (0.65 if epilogue_whisper else 0.32)), dtype=np.float64)
    wet = np.concatenate([base, tail_pad])
    taps = ((0.037, 0.16), (0.071, 0.12), (0.119, 0.09), (0.193, 0.07)) if epilogue_whisper else ((0.031, 0.11), (0.067, 0.08), (0.113, 0.05))
    for d_s, g in taps:
        dn = int(round(d_s * sr))
        if dn < len(wet):
            wet[dn : dn + len(base)] += g * base
    pk = max(float(np.max(np.abs(wet))), 1e-6)
    pcm = np.clip((wet / pk) * 0.86 * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wfo:
        wfo.setnchannels(1)
        wfo.setsampwidth(2)
        wfo.setframerate(sr)
        wfo.writeframes(pcm.tobytes())


def build_ep01_sfx_and_bgm() -> None:
    rng = np.random.default_rng(1001)
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    BGM_DIR.mkdir(parents=True, exist_ok=True)

    # 1. `ep01_hdd_grind_drone.wav` (7.5s): HDD seek/scrape clicks + oppressive 44Hz low hum
    dur = 7.5
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    drone = 0.38 * np.sin(2 * np.pi * 43.65 * t) + 0.20 * np.sin(2 * np.pi * 87.3 * t + 0.4 * np.sin(2 * np.pi * 0.35 * t))
    hdd_l = np.zeros_like(t)
    hdd_r = np.zeros_like(t)
    for seek_t in np.arange(0.18, dur - 0.2, 0.23):
        if rng.random() < 0.78:
            i0 = int(seek_t * SR)
            slen = int(rng.uniform(0.018, 0.065) * SR)
            i1 = min(len(t), i0 + slen)
            lt = np.arange(i1 - i0) / float(SR)
            f_seek = rng.uniform(1650.0, 3600.0)
            burst = np.sign(np.sin(2 * np.pi * f_seek * lt)) * np.exp(-lt * 48.0) * 0.42
            scrape = _bp(rng.standard_normal(i1 - i0), 2200.0, 6800.0) * 0.30
            hdd_l[i0:i1] += burst + scrape
            hdd_r[i0:i1] += burst * 0.85 - scrape * 0.9
    env = np.minimum(1.0, t / 0.3) * np.minimum(1.0, (dur - t) / 0.5)
    _save_stereo_wav(SFX_DIR / "ep01_hdd_grind_drone.wav", (drone + hdd_l) * env, (drone + hdd_r) * env, 0.78)

    # 2. `ep01_chunk_collapse.wav` (4.2s): Distant tectonic chunk collapse + pixel dust
    dur = 4.2
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    sub_boom = np.sin(2 * np.pi * (58.0 * np.exp(-t * 0.45) + 26.0) * t) * np.exp(-t * 0.85) * 0.75
    rumble = _lp(rng.standard_normal(len(t)), 145.0) * np.exp(-t * 0.65) * 0.85
    dust_shimmer = _bp(rng.standard_normal(len(t)), 2800.0, 8400.0) * np.exp(-np.maximum(0.0, t - 0.3) * 1.1) * 0.24
    _save_stereo_wav(SFX_DIR / "ep01_chunk_collapse.wav", sub_boom + rumble + dust_shimmer, sub_boom + rumble * 0.94 - dust_shimmer * 0.8, 0.85)

    # 3. `ep01_scavenger_sweep.wav` (3.6s): Piercing electric arc + digital shred
    dur = 3.6
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    zap = np.tanh(2.4 * np.sin(2 * np.pi * (420.0 + 1800.0 * np.exp(-t * 3.2)) * t + 3.5 * np.sin(2 * np.pi * 64.0 * t))) * np.exp(-t * 1.35) * 0.52
    shred = _bp(rng.standard_normal(len(t)), 1600.0, 9200.0) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 28.0 * t))) * np.exp(-t * 0.95) * 0.42
    _save_stereo_wav(SFX_DIR / "ep01_scavenger_sweep.wav", zap + shred, zap * 0.9 - shred, 0.84)

    # 4. `ep01_null_pointer_screech.wav` (3.5s): Glass-on-metal FM screech + glitch stutter!
    dur = 3.5
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    inharm = sum(
        (0.32 / (k + 1)) * np.sin(2 * np.pi * f0 * t + 4.2 * np.sin(2 * np.pi * (f0 * 1.414) * t) * np.exp(-t * 1.6))
        for k, f0 in enumerate((1480.0, 2390.0, 3710.0, 5240.0))
    )
    stutter_gate = np.where((np.sin(2 * np.pi * 19.0 * t) > -0.35) | (t > 1.35), 1.0, 0.08)
    sub_hit = np.sin(2 * np.pi * 62.0 * np.exp(-t * 3.0) * t) * np.exp(-t * 2.8) * 0.65
    sig_sc = (inharm * np.exp(-t * 1.15) * stutter_gate) + sub_hit
    _save_stereo_wav(SFX_DIR / "ep01_null_pointer_screech.wav", sig_sc, np.roll(sig_sc, 42) * 0.95, 0.86)

    # 5. `ep01_eye_gouge_crunch.wav` (2.2s): Data-filter rip & crystalline crush
    dur = 2.2
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    rip = _bp(rng.standard_normal(len(t)), 900.0, 5800.0) * np.exp(-((t - 0.25) ** 2) / 0.018) * 0.70
    crunch = np.zeros_like(t)
    for ct, cf in ((0.62, 3200.0), (0.68, 4650.0), (0.76, 2780.0), (0.85, 5400.0)):
        i0 = int(ct * SR)
        lt = np.arange(len(t) - i0) / float(SR)
        crunch[i0:] += (np.sin(2 * np.pi * cf * lt) * np.exp(-lt * 36.0) + _bp(rng.standard_normal(len(lt)), 2400.0, 9800.0) * np.exp(-lt * 45.0)) * 0.48
    _save_stereo_wav(SFX_DIR / "ep01_eye_gouge_crunch.wav", rip + crunch, rip * 0.92 + np.roll(crunch, 25), 0.86)

    # 6. `ep01_tinnitus_drop_cello.wav` (6.8s): Piercing tinnitus -> 1.05s dead silence -> Colossal C1/C2 Cello Slam + Cold Pulse!
    dur = 6.8
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    tin_env = np.where(t < 1.45, np.minimum(1.0, t / 0.08) * np.minimum(1.0, (1.45 - t) / 0.12), 0.0)
    tinnitus = 0.28 * np.sin(2 * np.pi * 8650.0 * t) * tin_env
    # Absolute dead silence in `[1.45s .. 2.50s]`, then massive C1 (`32.7Hz`) + C2 (`65.4Hz`) + G2 (`98.0Hz`) bowed cello + sub slam!
    tc = np.maximum(0.0, t - 2.50)
    on = (t >= 2.50).astype(np.float64)
    cello_bow_env = on * np.minimum(1.0, tc / 0.045) * np.exp(-tc * 0.34)
    cello = sum(
        amp * np.sin(2 * np.pi * freq * tc + 0.08 * np.sin(2 * np.pi * 5.2 * tc))
        for freq, amp in ((32.70, 0.55), (65.41, 0.62), (98.00, 0.34), (130.81, 0.28), (196.00, 0.16), (261.63, 0.09))
    )
    rosin = _bp(rng.standard_normal(len(t)), 400.0, 2100.0) * on * np.exp(-tc * 3.5) * 0.20
    slam = on * np.sin(2 * np.pi * (82.0 * np.exp(-tc * 6.5) + 32.7) * tc) * np.exp(-tc * 3.8) * 0.72
    pulse_gate = 0.65 + 0.35 * np.cos(2 * np.pi * 2.0 * tc)
    tot_l = tinnitus + (np.tanh(cello * 1.35) * pulse_gate + rosin) * cello_bow_env + slam
    tot_r = tinnitus + (np.tanh(cello * 1.35) * pulse_gate - rosin * 0.7) * cello_bow_env + slam
    _save_stereo_wav(SFX_DIR / "ep01_tinnitus_drop_cello.wav", tot_l, tot_r, 0.90)

    # 7. `ep01_halo_obliterate.wav` (3.8s): Halo slam + rift warp
    dur = 3.8
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    boom = np.sin(2 * np.pi * (110.0 * np.exp(-t * 3.8) + 28.0) * t) * np.exp(-t * 1.2) * 0.85
    warp = np.sin(2 * np.pi * (220.0 + 980.0 * (t / dur) ** 2) * t) * np.exp(-((t - 1.8) ** 2) / 0.35) * 0.45
    noise_blast = _lp(rng.standard_normal(len(t)), 2400.0) * np.exp(-t * 1.5) * 0.55
    _save_stereo_wav(SFX_DIR / "ep01_halo_obliterate.wav", boom + warp + noise_blast, boom - warp * 0.8 + noise_blast * 0.9, 0.88)

    # 8. `ep01_wood_punch_mc.wav` (3.2s): Cheerful rhythmic oak wood punching `"咚、咚、咚"`
    dur = 3.2
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    wood_sig = np.zeros_like(t)
    for pt in (0.18, 0.58, 0.98, 1.38, 1.78, 2.22, 2.64):
        i0 = int(pt * SR)
        lt = np.arange(min(int(0.24 * SR), len(t) - i0)) / float(SR)
        knock = (
            0.65 * np.sin(2 * np.pi * 142.0 * np.exp(-lt * 12.0) * lt) * np.exp(-lt * 24.0)
            + 0.42 * np.sin(2 * np.pi * 285.0 * lt) * np.exp(-lt * 32.0)
            + 0.28 * _bp(rng.standard_normal(len(lt)), 550.0, 2400.0) * np.exp(-lt * 36.0)
        )
        wood_sig[i0 : i0 + len(lt)] += knock
    _save_stereo_wav(SFX_DIR / "ep01_wood_punch_mc.wav", wood_sig, wood_sig * 0.96, 0.80)

    # 9. `ep01_error_detuned_piano.wav` (5.0s): Crisp system error chime -> eerie detuned descending piano notes!
    dur = 5.0
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    err_l = np.zeros_like(t)
    # Crisp 2-tone system error chord at `t = 0.08s`
    te = np.maximum(0.0, t - 0.08)
    on_e = (t >= 0.08).astype(np.float64)
    err_l += on_e * (0.42 * np.sin(2 * np.pi * 880.0 * te) + 0.36 * np.sin(2 * np.pi * 622.25 * te)) * np.exp(-te * 9.5)
    # Eerie descending detuned piano single notes (`Eb5 -> D5(flat) -> Bb4 -> E4(detuned)`)
    piano_notes = [(0.85, 622.25, -4.0), (1.62, 581.0, -18.0), (2.42, 466.16, +14.0), (3.25, 324.5, -26.0)]
    p_l = err_l.copy()
    p_r = err_l.copy()
    for nt_s, f_base, cents in piano_notes:
        i0 = int(nt_s * SR)
        lt = np.arange(len(t) - i0) / float(SR)
        f_det = f_base * (2.0 ** (cents / 1200.0))
        note = (
            0.48 * np.sin(2 * np.pi * f_base * lt) * np.exp(-lt * 1.9)
            + 0.36 * np.sin(2 * np.pi * f_det * lt) * np.exp(-lt * 1.7)
            + 0.16 * np.sin(2 * np.pi * f_det * 2.003 * lt) * np.exp(-lt * 3.4)
        )
        p_l[i0:] += note
        p_r[i0:] += np.roll(note, 18) * 0.94
    _save_stereo_wav(SFX_DIR / "ep01_error_detuned_piano.wav", p_l, p_r, 0.84)

    # 10. Bespoke Episodic Scores (`ep01_alpha_dread_score.wav` & `ep01_awakening_cello_score.wav`)
    d1 = 48.0
    t1 = np.linspace(0.0, d1, int(SR * d1), endpoint=False)
    pad_l = 0.28 * np.sin(2 * np.pi * 55.0 * t1) + 0.18 * np.sin(2 * np.pi * 82.41 * t1 + 0.3 * np.sin(2 * np.pi * 0.12 * t1))
    pad_r = 0.28 * np.sin(2 * np.pi * 55.2 * t1) + 0.18 * np.sin(2 * np.pi * 98.00 * t1 + 0.3 * np.cos(2 * np.pi * 0.11 * t1))
    pulse1 = 0.14 * np.sin(2 * np.pi * 110.0 * t1) * (np.maximum(0.0, np.sin(2 * np.pi * 0.75 * t1)) ** 6)
    air1 = _bp(rng.standard_normal(len(t1)), 320.0, 1400.0) * 0.045
    fade1 = np.minimum(1.0, t1 / 1.5) * np.minimum(1.0, (d1 - t1) / 1.5)
    _save_stereo_wav(BGM_DIR / "ep01_alpha_dread_score.wav", (pad_l + pulse1 + air1) * fade1, (pad_r + pulse1 - air1) * fade1, 0.72)

    d2 = 64.0
    t2 = np.linspace(0.0, d2, int(SR * d2), endpoint=False)
    # Dark C-minor bowed cello + driving 120 BPM cold electronic pulse
    root_f = np.where((t2 % 16.0) < 8.0, 65.41, np.where((t2 % 16.0) < 12.0, 51.91, 58.27))
    ph = 2 * np.pi * np.cumsum(root_f) / float(SR)
    c_lead = 0.34 * np.tanh(1.6 * (np.sin(ph) + 0.55 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph)))
    arp_gate = (np.sin(2 * np.pi * 4.0 * t2) > 0.2).astype(np.float64) * np.exp(-((t2 * 4.0) % 1.0) * 3.5)
    cyber_pulse = 0.22 * np.sin(2 * np.pi * 196.0 * t2) * arp_gate
    sub_beat = 0.32 * np.sin(2 * np.pi * 32.7 * t2) * (0.6 + 0.4 * np.cos(2 * np.pi * 1.0 * t2))
    fade2 = np.minimum(1.0, t2 / 1.2) * np.minimum(1.0, (d2 - t2) / 2.0)
    _save_stereo_wav(BGM_DIR / "ep01_awakening_cello_score.wav", (c_lead + cyber_pulse + sub_beat) * fade2, (c_lead * 0.96 + np.roll(cyber_pulse, 120) + sub_beat) * fade2, 0.78)

    # 11. Additional `3d.md` Cue SFX: `ep01_pig_shriek_dissolve.wav`, `ep01_lockon_beep.wav`, `ep01_cold_laugh_breath.wav`, `ep01_sys_error_chime.wav`
    t_pig = np.linspace(0.0, 2.2, int(SR * 2.2), endpoint=False)
    squeal = np.sin(2 * np.pi * (620.0 + 340.0 * np.sin(2 * np.pi * 6.5 * t_pig)) * t_pig) * (t_pig < 0.42) * np.exp(-t_pig * 2.8) * 0.48
    shred = _bp(rng.standard_normal(len(t_pig)), 1800.0, 7600.0) * (t_pig >= 0.36) * np.exp(-np.maximum(0.0, t_pig - 0.36) * 2.4) * 0.65
    _save_stereo_wav(SFX_DIR / "ep01_pig_shriek_dissolve.wav", squeal + shred, squeal * 0.9 - shred * 0.85, 0.82)

    t_lk = np.linspace(0.0, 1.6, int(SR * 1.6), endpoint=False)
    beep = (
        ((t_lk < 0.14) | ((t_lk >= 0.24) & (t_lk < 0.38))) * np.sin(2 * np.pi * 1760.0 * t_lk) * 0.55
        + ((t_lk >= 0.48) & (t_lk < 1.25)) * np.sin(2 * np.pi * 2637.0 * t_lk) * np.exp(-np.maximum(0.0, t_lk - 0.48) * 2.2) * 0.62
    )
    _save_stereo_wav(SFX_DIR / "ep01_lockon_beep.wav", beep, beep * 0.95, 0.80)

    t_lg = np.linspace(0.0, 1.5, int(SR * 1.5), endpoint=False)
    exhale = _bp(rng.standard_normal(len(t_lg)), 240.0, 1450.0) * np.exp(-((t_lg - 0.32) ** 2) / 0.045) * 0.45
    vocal_hum = (0.35 * np.sin(2 * np.pi * 124.0 * t_lg) + 0.18 * np.sin(2 * np.pi * 248.0 * t_lg)) * np.exp(-((t_lg - 0.28) ** 2) / 0.022)
    _save_stereo_wav(SFX_DIR / "ep01_cold_laugh_breath.wav", exhale + vocal_hum, (exhale + vocal_hum) * 0.94, 0.72)

    t_ch = np.linspace(0.0, 1.4, int(SR * 1.4), endpoint=False)
    chime = (0.55 * np.sin(2 * np.pi * 987.77 * t_ch) + 0.48 * np.sin(2 * np.pi * 659.25 * t_ch)) * np.exp(-t_ch * 5.2)
    _save_stereo_wav(SFX_DIR / "ep01_sys_error_chime.wav", chime, chime * 0.96, 0.84)
    print("BAITONG_EP01_SFX_AND_BGM_READY", flush=True)


if __name__ == "__main__":
    build_ep01_sfx_and_bgm()
