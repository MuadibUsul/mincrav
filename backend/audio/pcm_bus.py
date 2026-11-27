"""Sample-Accurate 48kHz Vectorized Stereo Streaming PCM Bus with Convolution Reverb & -14 LUFS Mastering.

Supports arbitrarily long feature films (`86,400+` frames / `10,000+` spatial foley events) in bounded
`60.0s` chunks while delivering full cinema post-production DSP:
1. Constant-power 3D stereo panning, per-event `pitch_semitones` Round-Robin micro-jitter, and distance
   air-absorption low-pass filtering (`lowpass_hz`).
2. Overlap-Add Stereo FFT Convolution Reverb Bus (`reverb_preset` -> architectural Impulse Response).
3. Sidechain dialogue ducking (`-6.5 dB`) + `SilenceDropInterval` dramatic pre-reveal score drops.
4. ITU-R BS.1770-4 K-Weighted gated loudness measurement (`-14.0 LUFS` target) + `-1.0 dBTP` soft-knee limiter.
"""

from __future__ import annotations

import math
import struct
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from backend.audio.adaptive_score import SilenceDropInterval
from backend.audio.foley_and_acoustics import build_acoustic_ir
from backend.audio.spatial_soundstage import (
    SpatialAudioTrajectory,
    render_spatial_trajectory_stereo_48k,
)

SAMPLE_RATE_HZ = 48000
CHUNK_DURATION_SEC = 60.0

# Exact ITU-R BS.1770-4 48kHz K-Weighting biquad coefficients
_KW_B1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
_KW_A1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
_KW_B2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
_KW_A2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)


@dataclass(frozen=True)
class AudioClipPlacement:
    wav_path: Path
    start_sec: float
    volume: float = 1.0
    pan: float = 0.0  # -1.0 full left .. 0.0 center .. +1.0 full right
    is_dialogue: bool = False
    pitch_semitones: float = 0.0
    lowpass_hz: Optional[float] = None
    reverb_send: float = 0.18
    spatial_trajectory: Optional[SpatialAudioTrajectory] = None


@dataclass(frozen=True)
class BGMRegion:
    wav_path: Path
    start_sec: float
    end_sec: float
    volume: float = 0.20
    fade_sec: float = 1.6
    phase_locked: bool = False  # When True, loops from `g_pos` (`t=0`) so 4 stems stay 100% beat-locked!


@dataclass(frozen=True)
class AmbienceRegion:
    wav_path: Path
    start_sec: float
    end_sec: float
    volume: float = 0.22
    fade_sec: float = 1.5


def _decode_wav_to_48k_stereo_f32(wav_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Decode any 8/16/24/32-bit PCM WAV (mono or stereo, any sample rate) into float32 `[-1, 1]` at 48kHz."""
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if nframes <= 0 or sr <= 0 or len(raw) == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty

    if sw == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        step = sw
        vals = [
            struct.unpack_from("<h", raw, off + (sw - 2))[0]
            for off in range(0, len(raw) - sw + 1, step)
        ]
        pcm = np.asarray(vals, dtype=np.float32) / 32768.0

    if nch <= 1:
        src_l = pcm
        src_r = pcm.copy()
    else:
        usable = (len(pcm) // nch) * nch
        reshaped = pcm[:usable].reshape(-1, nch)
        src_l = np.ascontiguousarray(reshaped[:, 0])
        src_r = np.ascontiguousarray(reshaped[:, 1])

    if len(src_l) == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty

    if sr != SAMPLE_RATE_HZ:
        out_len = max(1, int(round(len(src_l) * (SAMPLE_RATE_HZ / float(sr)))))
        x_old = np.linspace(0.0, 1.0, len(src_l), dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, out_len, dtype=np.float64)
        src_l = np.interp(x_new, x_old, src_l).astype(np.float32)
        src_r = np.interp(x_new, x_old, src_r).astype(np.float32)

    return src_l, src_r


def _pan_gains(volume: float, pan: float) -> Tuple[float, float]:
    """Constant-power stereo pan law (`pan in [-1, +1]`)."""
    p = max(-1.0, min(1.0, float(pan)))
    angle = (p + 1.0) * (math.pi * 0.25)
    return (volume * math.cos(angle) * 1.41421356, volume * math.sin(angle) * 1.41421356)


def measure_integrated_lufs(stereo_chunks: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    """Measure ITU-R BS.1770-4 gated Integrated Loudness (LUFS) across 48kHz stereo float32 chunks."""
    block_samples = int(0.400 * SAMPLE_RATE_HZ)  # 400ms gating window
    hop_samples = int(0.100 * SAMPLE_RATE_HZ)    # 75% overlap (100ms hop)
    block_energies: List[float] = []

    zi1_l = signal.lfilter_zi(_KW_B1, _KW_A1) * 0.0
    zi2_l = signal.lfilter_zi(_KW_B2, _KW_A2) * 0.0
    zi1_r = signal.lfilter_zi(_KW_B1, _KW_A1) * 0.0
    zi2_r = signal.lfilter_zi(_KW_B2, _KW_A2) * 0.0

    rem_l = np.zeros(0, dtype=np.float64)
    rem_r = np.zeros(0, dtype=np.float64)

    for ch_l, ch_r in stereo_chunks:
        if len(ch_l) == 0:
            continue
        s1_l, zi1_l = signal.lfilter(_KW_B1, _KW_A1, ch_l.astype(np.float64), zi=zi1_l)
        kw_l, zi2_l = signal.lfilter(_KW_B2, _KW_A2, s1_l, zi=zi2_l)
        s1_r, zi1_r = signal.lfilter(_KW_B1, _KW_A1, ch_r.astype(np.float64), zi=zi1_r)
        kw_r, zi2_r = signal.lfilter(_KW_B2, _KW_A2, s1_r, zi=zi2_r)

        buf_l = np.concatenate([rem_l, kw_l]) if len(rem_l) else kw_l
        buf_r = np.concatenate([rem_r, kw_r]) if len(rem_r) else kw_r
        n = len(buf_l)
        pos = 0
        while pos + block_samples <= n:
            e = float(np.mean(buf_l[pos : pos + block_samples] ** 2) + np.mean(buf_r[pos : pos + block_samples] ** 2))
            block_energies.append(e)
            pos += hop_samples
        rem_l = buf_l[pos:]
        rem_r = buf_r[pos:]

    # Short clips `< 400ms`: evaluate whole clip energy
    if not block_energies and len(rem_l) > 0:
        block_energies.append(float(np.mean(rem_l ** 2) + np.mean(rem_r ** 2)))

    if not block_energies:
        return -70.0

    # Absolute `-70 LUFS` gate
    abs_gate_e = 10.0 ** ((-70.0 + 0.691) / 10.0)
    gated_1 = [e for e in block_energies if e > abs_gate_e]
    if not gated_1:
        return -70.0

    # Relative `-10 LU` gate
    rel_gate_e = (sum(gated_1) / len(gated_1)) * 0.1
    gated_2 = [e for e in gated_1 if e >= rel_gate_e]
    mean_e = sum(gated_2) / max(1, len(gated_2))
    if mean_e <= 1e-12:
        return -70.0
    return -0.691 + 10.0 * math.log10(mean_e)


def _soft_true_peak_limit(arr: np.ndarray, knee: float = 0.76, ceiling: float = 0.891) -> np.ndarray:
    """Smooth `C^1` soft-knee saturator asymptotically bounded strictly below `ceiling` (`0.891 = -1.0 dBFS`)."""
    headroom = max(0.02, ceiling - knee)
    abs_x = np.abs(arr)
    over = abs_x > knee
    if not np.any(over):
        return arr
    out = arr.copy()
    sign_o = np.sign(out[over])
    excess = abs_x[over] - knee
    out[over] = sign_o * (knee + headroom * np.tanh(excess / headroom))
    return out


class StreamingPCMAudioBus:
    """Constant-memory 48kHz stereo streaming mixer with Convolution Reverb & -14 LUFS Mastering."""

    def __init__(self, chunk_duration_sec: float = CHUNK_DURATION_SEC) -> None:
        self.chunk_samples = max(4800, int(round(chunk_duration_sec * SAMPLE_RATE_HZ)))
        self._clip_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._variant_dsp_cache: Dict[Tuple[str, int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def _get_decoded(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        key = str(path.resolve())
        cached = self._clip_cache.get(key)
        if cached is not None:
            return cached
        if not path.is_file() or path.stat().st_size < 48:
            empty = (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))
            self._clip_cache[key] = empty
            return empty
        decoded = _decode_wav_to_48k_stereo_f32(path)
        self._clip_cache[key] = decoded
        return decoded

    def _get_pitched_and_filtered(
        self,
        path: Path,
        pitch_semitones: float,
        lowpass_hz: Optional[float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        l_base, r_base = self._get_decoded(path)
        if len(l_base) == 0:
            return l_base, r_base

        # Quantize pitch (0.25 semitone grid) & lowpass (400Hz grid) so cache hits stay >90% across 10k footsteps!
        p_q = int(round(max(-6.0, min(6.0, float(pitch_semitones))) * 4.0))
        lp_q = int(round(lowpass_hz / 400.0)) if (lowpass_hz and lowpass_hz < 15500.0) else 0
        if p_q == 0 and lp_q == 0:
            return l_base, r_base

        vkey = (str(path.resolve()), p_q, lp_q)
        if vkey in self._variant_dsp_cache:
            return self._variant_dsp_cache[vkey]

        l_out, r_out = l_base, r_base
        if p_q != 0 and len(l_out) > 16:
            ratio = 2.0 ** ((p_q * 0.25) / 12.0)
            new_n = max(8, int(round(len(l_out) / ratio)))
            x_old = np.linspace(0.0, 1.0, len(l_out), dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, new_n, dtype=np.float64)
            l_out = np.interp(x_new, x_old, l_out).astype(np.float32)
            r_out = np.interp(x_new, x_old, r_out).astype(np.float32)

        if lp_q > 0 and len(l_out) > 16:
            fc = max(800.0, min(16000.0, lp_q * 400.0))
            sos = signal.butter(2, fc / (0.5 * SAMPLE_RATE_HZ), btype="lowpass", output="sos")
            l_out = signal.sosfilt(sos, l_out).astype(np.float32)
            r_out = signal.sosfilt(sos, r_out).astype(np.float32)

        self._variant_dsp_cache[vkey] = (l_out, r_out)
        return l_out, r_out

    def render_master_wav(
        self,
        output_wav: Path,
        total_duration_sec: float,
        placements: Sequence[AudioClipPlacement],
        bgm_regions: Sequence[BGMRegion] = (),
        ambience_regions: Sequence[AmbienceRegion] = (),
        silence_drops: Sequence[SilenceDropInterval] = (),
        reverb_preset: str = "none",
        target_lufs: Optional[float] = -14.0,
        ducking_gain: float = 0.44,
    ) -> Path:
        """Stream-mix all buses with Convolution Reverb, Silence Drops & `-14 LUFS` Broadcast Mastering."""
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        total_samples = max(480, int(round(max(0.1, total_duration_sec) * SAMPLE_RATE_HZ)))
        num_chunks = (total_samples + self.chunk_samples - 1) // self.chunk_samples

        # Pre-index discrete placements into chunk buckets -> O(1) per chunk even for 50,000 footsteps!
        buckets: List[List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]]] = [
            [] for _ in range(num_chunks)
        ]
        speech_intervals: List[Tuple[int, int]] = []

        for pl in placements:
            if pl.volume <= 1e-4:
                continue
            if pl.spatial_trajectory is not None and pl.spatial_trajectory.frames:
                raw_l, raw_r = self._get_decoded(pl.wav_path)
                if len(raw_l) == 0:
                    continue
                dry_l, dry_r, wet_l, wet_r = render_spatial_trajectory_stereo_48k(
                    raw_l, raw_r, pl.spatial_trajectory, base_volume=pl.volume
                )
            else:
                l_arr, r_arr = self._get_pitched_and_filtered(pl.wav_path, pl.pitch_semitones, pl.lowpass_hz)
                if len(l_arr) == 0:
                    continue
                gl, gr = _pan_gains(pl.volume, pl.pan)
                rev_s = max(0.0, min(0.85, float(pl.reverb_send)))
                dry_l = (l_arr * gl).astype(np.float32)
                dry_r = (r_arr * gr).astype(np.float32)
                wet_l = (dry_l * rev_s).astype(np.float32)
                wet_r = (dry_r * rev_s).astype(np.float32)

            clip_len = len(dry_l)
            if clip_len == 0:
                continue
            start_idx = max(0, int(round(pl.start_sec * SAMPLE_RATE_HZ)))
            if start_idx >= total_samples:
                continue
            end_idx = min(total_samples, start_idx + clip_len)
            c_first = start_idx // self.chunk_samples
            c_last = min(num_chunks - 1, (end_idx - 1) // self.chunk_samples)
            item = (start_idx, dry_l, dry_r, wet_l, wet_r, bool(pl.is_dialogue))
            for c_i in range(c_first, c_last + 1):
                buckets[c_i].append(item)
            if pl.is_dialogue:
                speech_intervals.append((start_idx, end_idx))

        speech_intervals.sort(key=lambda iv: iv[0])
        merged_speech: List[Tuple[int, int]] = []
        for s_a, s_b in speech_intervals:
            if merged_speech and s_a <= merged_speech[-1][1] + int(0.25 * SAMPLE_RATE_HZ):
                merged_speech[-1] = (merged_speech[-1][0], max(merged_speech[-1][1], s_b))
            else:
                merged_speech.append((s_a, s_b))

        drop_samples = [
            (
                max(0, int(round(d.start_sec * SAMPLE_RATE_HZ))),
                min(total_samples, int(round(d.end_sec * SAMPLE_RATE_HZ))),
                float(d.floor_gain),
            )
            for d in silence_drops
            if d.end_sec > d.start_sec
        ]

        ir_l, ir_r, ir_wet = build_acoustic_ir(reverb_preset, sr=SAMPLE_RATE_HZ)
        use_reverb = ir_wet > 1e-4 and len(ir_l) > 8
        rev_tail_l = np.zeros(0, dtype=np.float32)
        rev_tail_r = np.zeros(0, dtype=np.float32)

        attack_s = int(0.12 * SAMPLE_RATE_HZ)
        release_s = int(0.45 * SAMPLE_RATE_HZ)

        # Keep chunks in memory for <= 3 min films, or spill float32 chunks to temp file for 1-hour+ films!
        use_spill = total_samples > (180 * SAMPLE_RATE_HZ)
        mem_chunks: List[Tuple[np.ndarray, np.ndarray]] = []
        spill_file = tempfile.TemporaryFile() if use_spill else None
        chunk_lengths: List[int] = []

        # Online K-weighting state for Pass 1 LUFS measurement
        zi1_l = signal.lfilter_zi(_KW_B1, _KW_A1) * 0.0
        zi2_l = signal.lfilter_zi(_KW_B2, _KW_A2) * 0.0
        zi1_r = signal.lfilter_zi(_KW_B1, _KW_A1) * 0.0
        zi2_r = signal.lfilter_zi(_KW_B2, _KW_A2) * 0.0
        kw_rem_l = np.zeros(0, dtype=np.float64)
        kw_rem_r = np.zeros(0, dtype=np.float64)
        kw_block_energies: List[float] = []
        kw_win = int(0.400 * SAMPLE_RATE_HZ)
        kw_hop = int(0.100 * SAMPLE_RATE_HZ)

        try:
            for c_idx in range(num_chunks):
                c_start = c_idx * self.chunk_samples
                c_end = min(total_samples, c_start + self.chunk_samples)
                c_len = c_end - c_start
                chunk_lengths.append(c_len)

                mix_l = np.zeros(c_len, dtype=np.float32)
                mix_r = np.zeros(c_len, dtype=np.float32)
                wet_send_l = np.zeros(c_len, dtype=np.float32)
                wet_send_r = np.zeros(c_len, dtype=np.float32)

                # 1. Vectorized Continuous Looping Regions (Ambience + Score Stems with Ducking & Silence Drops)
                for is_bgm, regions in ((False, ambience_regions), (True, bgm_regions)):
                    for reg in regions:
                        r_start = max(0, int(round(reg.start_sec * SAMPLE_RATE_HZ)))
                        r_end = min(total_samples, int(round(reg.end_sec * SAMPLE_RATE_HZ)))
                        ov_s = max(c_start, r_start)
                        ov_e = min(c_end, r_end)
                        if ov_e <= ov_s or reg.volume <= 1e-4:
                            continue
                        loop_l, loop_r = self._get_decoded(reg.wav_path)
                        loop_n = len(loop_l)
                        if loop_n == 0:
                            continue

                        seg_len = ov_e - ov_s
                        g_idx = np.arange(ov_s, ov_e, dtype=np.int64)
                        phase_locked = bool(getattr(reg, "phase_locked", False))
                        lp_idx = (g_idx if phase_locked else (g_idx - r_start)) % loop_n

                        # Evaluate smooth region envelope on 5ms (`240`-sample) control grid & interpolate!
                        ctrl_g = np.arange(ov_s, ov_e, 240, dtype=np.float64)
                        if ctrl_g[-1] != ov_e - 1:
                            ctrl_g = np.append(ctrl_g, float(ov_e - 1))
                        env_c = np.ones_like(ctrl_g)
                        fade_n = max(1.0, round(reg.fade_sec * SAMPLE_RATE_HZ))

                        in_mask = (ctrl_g - r_start) < fade_n
                        if np.any(in_mask):
                            env_c[in_mask] *= 0.5 * (1.0 - np.cos(np.pi * (ctrl_g[in_mask] - r_start) / fade_n))
                        out_mask = (r_end - ctrl_g) < fade_n
                        if np.any(out_mask):
                            env_c[out_mask] *= 0.5 * (1.0 - np.cos(np.pi * (r_end - ctrl_g[out_mask]) / fade_n))

                        # Duck both BGM (`0.44`) and continuous Weather/Ambience (`0.48`) under active human speech!
                        eff_duck = ducking_gain if is_bgm else max(0.42, min(0.65, ducking_gain * 1.12))
                        for sp_s, sp_e in merged_speech:
                            if sp_e + release_s < ov_s or sp_s - attack_s > ov_e:
                                continue
                            m_full = (ctrl_g >= sp_s) & (ctrl_g <= sp_e)
                            m_att = (ctrl_g >= sp_s - attack_s) & (ctrl_g < sp_s)
                            m_rel = (ctrl_g > sp_e) & (ctrl_g <= sp_e + release_s)
                            env_c[m_full] *= eff_duck
                            if np.any(m_att):
                                ua = (ctrl_g[m_att] - (sp_s - attack_s)) / max(1.0, float(attack_s))
                                env_c[m_att] *= 1.0 - (1.0 - eff_duck) * ua
                            if np.any(m_rel):
                                ur = (ctrl_g[m_rel] - sp_e) / max(1.0, float(release_s))
                                env_c[m_rel] *= eff_duck + (1.0 - eff_duck) * ur

                        if is_bgm:

                            # Dramatic Pre-Reveal Silence Drops!
                            drop_fade = max(1.0, 0.06 * SAMPLE_RATE_HZ)
                            for ds_s, ds_e, d_floor in drop_samples:
                                if ds_e + drop_fade < ov_s or ds_s - drop_fade > ov_e:
                                    continue
                                md_core = (ctrl_g >= ds_s) & (ctrl_g <= ds_e)
                                env_c[md_core] *= d_floor
                                md_in = (ctrl_g >= ds_s - drop_fade) & (ctrl_g < ds_s)
                                if np.any(md_in):
                                    ui = (ctrl_g[md_in] - (ds_s - drop_fade)) / drop_fade
                                    env_c[md_in] *= 1.0 - (1.0 - d_floor) * ui
                        else:
                            # Also pull continuous ambience down during Anime Silence Drops (`无音演出`)!
                            drop_fade = max(1.0, 0.06 * SAMPLE_RATE_HZ)
                            for ds_s, ds_e, d_floor in drop_samples:
                                if ds_e + drop_fade < ov_s or ds_s - drop_fade > ov_e:
                                    continue
                                amb_floor = min(0.22, d_floor * 2.5)
                                md_core = (ctrl_g >= ds_s) & (ctrl_g <= ds_e)
                                env_c[md_core] *= amb_floor
                                md_in = (ctrl_g >= ds_s - drop_fade) & (ctrl_g < ds_s)
                                if np.any(md_in):
                                    ui = (ctrl_g[md_in] - (ds_s - drop_fade)) / drop_fade
                                    env_c[md_in] *= 1.0 - (1.0 - amb_floor) * ui

                        full_env = (
                            np.interp(g_idx.astype(np.float64), ctrl_g, env_c).astype(np.float32)
                            * float(reg.volume)
                        )
                        loc_s = ov_s - c_start
                        seg_l = loop_l[lp_idx]
                        seg_r = loop_r[lp_idx]
                        # Mid/Side Spectral Unmasking: during active speech, carve 800Hz-3.6kHz out of BGM Mid channel
                        # while keeping stereo Side width & sub-bass drums full and cinematic!
                        if is_bgm and merged_speech and seg_len > 64:
                            sp_mask = np.zeros_like(ctrl_g)
                            for sp_s, sp_e in merged_speech:
                                if sp_e >= ov_s and sp_s <= ov_e:
                                    sp_mask = np.maximum(sp_mask, ((ctrl_g >= sp_s) & (ctrl_g <= sp_e)).astype(np.float64))
                            if np.any(sp_mask > 0.5):
                                ms_carve = np.interp(g_idx.astype(np.float64), ctrl_g, sp_mask).astype(np.float32)
                                mid = 0.5 * (seg_l + seg_r)
                                side = 0.5 * (seg_l - seg_r)
                                sos_voc = signal.butter(
                                    2,
                                    [780.0 / (0.5 * SAMPLE_RATE_HZ), 3600.0 / (0.5 * SAMPLE_RATE_HZ)],
                                    btype="bandpass",
                                    output="sos",
                                )
                                voc_band = signal.sosfilt(sos_voc, mid).astype(np.float32)
                                mid_unmasked = mid - voc_band * (0.52 * ms_carve)
                                seg_l = mid_unmasked + side
                                seg_r = mid_unmasked - side

                        mix_l[loc_s : loc_s + seg_len] += seg_l * full_env
                        mix_r[loc_s : loc_s + seg_len] += seg_r * full_env

                # 2. Vectorized Discrete 3D Spatial Dialogue & Foley Placements + Dynamic Wet Reverb Send
                for start_idx, dry_l, dry_r, wet_l, wet_r, is_dlg_pl in buckets[c_idx]:
                    clip_n = len(dry_l)
                    ov_s = max(c_start, start_idx)
                    ov_e = min(c_end, start_idx + clip_n)
                    if ov_e <= ov_s:
                        continue
                    loc_s = ov_s - c_start
                    src_s = ov_s - start_idx
                    n_add = ov_e - ov_s
                    dl_seg = dry_l[src_s : src_s + n_add]
                    dr_seg = dry_r[src_s : src_s + n_add]
                    wl_seg = wet_l[src_s : src_s + n_add]
                    wr_seg = wet_r[src_s : src_s + n_add]

                    # Duck ALL non-dialogue SFX & foley placements (`0.18x` = `-15 dB`) during active human speech so footsteps/blasts NEVER mask dialogue!
                    if (not is_dlg_pl) and merged_speech:
                        sfx_duck = 0.18
                        g_seg = np.arange(ov_s, ov_e, 240, dtype=np.float64)
                        if g_seg[-1] != ov_e - 1:
                            g_seg = np.append(g_seg, float(ov_e - 1))
                        s_env = np.ones_like(g_seg)
                        for sp_s, sp_e in merged_speech:
                            if sp_e + release_s < ov_s or sp_s - attack_s > ov_e:
                                continue
                            m_f = (g_seg >= sp_s) & (g_seg <= sp_e)
                            m_a = (g_seg >= sp_s - attack_s) & (g_seg < sp_s)
                            m_r = (g_seg > sp_e) & (g_seg <= sp_e + release_s)
                            s_env[m_f] *= sfx_duck
                            if np.any(m_a):
                                s_env[m_a] *= 1.0 - (1.0 - sfx_duck) * ((g_seg[m_a] - (sp_s - attack_s)) / max(1.0, float(attack_s)))
                            if np.any(m_r):
                                s_env[m_r] *= sfx_duck + (1.0 - sfx_duck) * ((g_seg[m_r] - sp_e) / max(1.0, float(release_s)))
                        if np.any(s_env < 0.99):
                            f_duck = np.interp(np.arange(ov_s, ov_e, dtype=np.float64), g_seg, s_env).astype(np.float32)
                            dl_seg = dl_seg * f_duck
                            dr_seg = dr_seg * f_duck
                            wl_seg = wl_seg * f_duck
                            wr_seg = wr_seg * f_duck

                    mix_l[loc_s : loc_s + n_add] += dl_seg
                    mix_r[loc_s : loc_s + n_add] += dr_seg
                    if use_reverb:
                        wet_send_l[loc_s : loc_s + n_add] += wl_seg
                        wet_send_r[loc_s : loc_s + n_add] += wr_seg

                # 3. Overlap-Add Stereo FFT Architectural Convolution Reverb!
                if use_reverb:
                    if len(rev_tail_l) > 0:
                        t_add = min(c_len, len(rev_tail_l))
                        mix_l[:t_add] += rev_tail_l[:t_add]
                        mix_r[:t_add] += rev_tail_r[:t_add]
                        rev_tail_l = rev_tail_l[t_add:] if len(rev_tail_l) > t_add else np.zeros(0, dtype=np.float32)
                        rev_tail_r = rev_tail_r[t_add:] if len(rev_tail_r) > t_add else np.zeros(0, dtype=np.float32)

                    if float(np.max(np.abs(wet_send_l))) > 1e-6 or float(np.max(np.abs(wet_send_r))) > 1e-6:
                        conv_l = signal.fftconvolve(wet_send_l, ir_l * ir_wet, mode="full").astype(np.float32)
                        conv_r = signal.fftconvolve(wet_send_r, ir_r * ir_wet, mode="full").astype(np.float32)
                        mix_l += conv_l[:c_len]
                        mix_r += conv_r[:c_len]
                        rem_conv_l = conv_l[c_len:]
                        rem_conv_r = conv_r[c_len:]
                        if len(rev_tail_l) < len(rem_conv_l):
                            rev_tail_l = np.pad(rev_tail_l, (0, len(rem_conv_l) - len(rev_tail_l)))
                            rev_tail_r = np.pad(rev_tail_r, (0, len(rem_conv_r) - len(rev_tail_r)))
                        rev_tail_l[: len(rem_conv_l)] += rem_conv_l
                        rev_tail_r[: len(rem_conv_r)] += rem_conv_r

                # 4. Online ITU-R BS.1770 K-Weighting Block Energy Accumulation
                if target_lufs is not None:
                    s1_l, zi1_l = signal.lfilter(_KW_B1, _KW_A1, mix_l.astype(np.float64), zi=zi1_l)
                    kw_l, zi2_l = signal.lfilter(_KW_B2, _KW_A2, s1_l, zi=zi2_l)
                    s1_r, zi1_r = signal.lfilter(_KW_B1, _KW_A1, mix_r.astype(np.float64), zi=zi1_r)
                    kw_r, zi2_r = signal.lfilter(_KW_B2, _KW_A2, s1_r, zi=zi2_r)
                    bl = np.concatenate([kw_rem_l, kw_l]) if len(kw_rem_l) else kw_l
                    br = np.concatenate([kw_rem_r, kw_r]) if len(kw_rem_r) else kw_r
                    pos = 0
                    while pos + kw_win <= len(bl):
                        kw_block_energies.append(
                            float(np.mean(bl[pos : pos + kw_win] ** 2) + np.mean(br[pos : pos + kw_win] ** 2))
                        )
                        pos += kw_hop
                    kw_rem_l = bl[pos:]
                    kw_rem_r = br[pos:]

                if spill_file is not None:
                    spill_file.write(mix_l.tobytes())
                    spill_file.write(mix_r.tobytes())
                else:
                    mem_chunks.append((mix_l, mix_r))

            # Compute Master Loudness Normalization Gain (`-14.0 LUFS` standard)
            master_gain = 1.0
            if target_lufs is not None:
                if not kw_block_energies and len(kw_rem_l) > 0:
                    kw_block_energies.append(float(np.mean(kw_rem_l ** 2) + np.mean(kw_rem_r ** 2)))
                abs_gate = 10.0 ** ((-70.0 + 0.691) / 10.0)
                g1 = [e for e in kw_block_energies if e > abs_gate]
                if g1:
                    rel_gate = (sum(g1) / len(g1)) * 0.1
                    g2 = [e for e in g1 if e >= rel_gate]
                    mean_e = sum(g2) / max(1, len(g2))
                    if mean_e > 1e-10:
                        measured_lufs = -0.691 + 10.0 * math.log10(mean_e)
                        # Only normalize active program material (`> -48 LUFS`), clamping gain to `[-14, +15] dB`
                        if measured_lufs > -48.0:
                            diff_db = max(-14.0, min(15.0, float(target_lufs) - measured_lufs))
                            master_gain = 10.0 ** (diff_db / 20.0)

            # Pass 2: Apply Master Gain + `-1.0 dBTP` Soft-Knee True-Peak Limiter & Write 48kHz Stereo WAV
            if spill_file is not None:
                spill_file.seek(0)

            with wave.open(str(output_wav), "wb") as out_wf:
                out_wf.setnchannels(2)
                out_wf.setsampwidth(2)
                out_wf.setframerate(SAMPLE_RATE_HZ)

                for c_idx, c_len in enumerate(chunk_lengths):
                    if spill_file is not None:
                        byte_n = c_len * 4
                        ch_l = np.frombuffer(spill_file.read(byte_n), dtype=np.float32)
                        ch_r = np.frombuffer(spill_file.read(byte_n), dtype=np.float32)
                    else:
                        ch_l, ch_r = mem_chunks[c_idx]

                    lim_l = _soft_true_peak_limit(ch_l * master_gain)
                    lim_r = _soft_true_peak_limit(ch_r * master_gain)

                    interleaved = np.empty(c_len * 2, dtype="<i2")
                    interleaved[0::2] = np.clip(lim_l * 32767.0, -32767.0, 32767.0).astype("<i2")
                    interleaved[1::2] = np.clip(lim_r * 32767.0, -32767.0, 32767.0).astype("<i2")
                    out_wf.writeframes(interleaved.tobytes())
        finally:
            if spill_file is not None:
                spill_file.close()

        return output_wav
