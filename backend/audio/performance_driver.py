"""Universal Audio-to-Performance Driver (`backend/audio/performance_driver.py`).

100% pure Python standard library (safe to import inside BOTH host Python and isolated Blender 5.3!).
Consumes ANY mono/stereo 16-bit PCM WAV (e.g. local IndexTTS-2, Doubao-Seed-TTS-3.0, or real actor recordings)
and emits a character-agnostic `UniversalPerformanceTrack` driving:
- 5-vowel acoustic visemes (`a`, `i`, `u`, `e`, `o`) + scalar `mouth_open`
- Dominant discrete viseme (`rest`, `a`, `i`, `u`, `e`, `o`) for 2D Moho/Cutout SwitchLayers
- Non-uniform organic physiological blink schedule (with phrase-boundary micro-blinks)
- Subtle micro-saccade eye darts (`eye_saccade_xy`)
- Prosody-coupled brow/expression intensity modulation (`brow_intensity`)

Works identically across ALL character rigs: 3D VRM Anime, 3D Voxel, 2D Moho, and Blender 2.5D Cutouts.
"""

from __future__ import annotations

import math
import random
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

VISEME_KEYS: Tuple[str, ...] = ("a", "i", "u", "e", "o")


@dataclass
class UniversalPerformanceTrack:
    """Character-agnostic per-frame facial performance curves derived from dialogue audio."""

    fps: int
    frame_count: int
    emotion: str = "neutral"
    mouth_open: List[float] = field(default_factory=list)
    visemes: List[Dict[str, float]] = field(default_factory=list)
    dominant_viseme: List[str] = field(default_factory=list)
    blink_weight: List[float] = field(default_factory=list)
    eye_saccade_xy: List[Tuple[float, float]] = field(default_factory=list)
    brow_intensity: List[float] = field(default_factory=list)
    source_wav: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fps": int(self.fps),
            "frame_count": int(self.frame_count),
            "emotion": str(self.emotion),
            "source_wav": str(self.source_wav),
            "mouth_open": [round(float(v), 4) for v in self.mouth_open],
            "visemes": [
                {k: round(float(vw.get(k, 0.0)), 4) for k in VISEME_KEYS}
                for vw in self.visemes
            ],
            "dominant_viseme": list(self.dominant_viseme),
            "blink_weight": [round(float(v), 4) for v in self.blink_weight],
            "eye_saccade_xy": [[round(float(x), 4), round(float(y), 4)] for x, y in self.eye_saccade_xy],
            "brow_intensity": [round(float(v), 4) for v in self.brow_intensity],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UniversalPerformanceTrack":
        raw_sacc = data.get("eye_saccade_xy") or []
        sacc = [(float(p[0]), float(p[1])) for p in raw_sacc if isinstance(p, (list, tuple)) and len(p) >= 2]
        return cls(
            fps=int(data.get("fps", 24)),
            frame_count=int(data.get("frame_count", len(data.get("mouth_open") or []))),
            emotion=str(data.get("emotion", "neutral")),
            mouth_open=[float(v) for v in (data.get("mouth_open") or [])],
            visemes=[
                {k: float(vw.get(k, 0.0)) for k in VISEME_KEYS}
                for vw in (data.get("visemes") or [])
            ],
            dominant_viseme=[str(v) for v in (data.get("dominant_viseme") or [])],
            blink_weight=[float(v) for v in (data.get("blink_weight") or [])],
            eye_saccade_xy=sacc,
            brow_intensity=[float(v) for v in (data.get("brow_intensity") or [])],
            source_wav=str(data.get("source_wav", "")),
        )


def _read_pcm16_mono(wav_path: Path) -> Tuple[List[float], int]:
    """Pure-stdlib 16-bit PCM WAV reader returning normalized mono samples in [-1.0, 1.0]."""
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nf = wf.getnframes()
        raw = wf.readframes(nf)
    if sw != 2 or nf <= 0:
        return [], max(8000, sr)
    total_vals = nf * nch
    ints = struct.unpack(f"<{total_vals}h", raw[: total_vals * 2])
    if nch == 1:
        samples = [v / 32768.0 for v in ints]
    else:
        inv = 1.0 / (32768.0 * float(nch))
        samples = [sum(ints[i : i + nch]) * inv for i in range(0, total_vals, nch)]
    return samples, sr


def _goertzel_power(samples: Sequence[float], sample_rate: int, target_hz: float) -> float:
    """Fast O(N) pure-Python single-frequency Goertzel energy estimator for vowel formant bands."""
    n = len(samples)
    if n < 8:
        return 0.0
    # Downsample step for high sample rates (48kHz -> ~16kHz effective) to stay blazing fast
    step = max(1, sample_rate // 16000)
    eff_sr = float(sample_rate) / float(step)
    if target_hz >= eff_sr * 0.48:
        return 0.0
    omega = 2.0 * math.pi * target_hz / eff_sr
    coeff = 2.0 * math.cos(omega)
    s0 = s1 = s2 = 0.0
    count = 0
    for idx in range(0, n, step):
        s0 = samples[idx] + coeff * s1 - s2
        s2 = s1
        s1 = s0
        count += 1
    power = s1 * s1 + s2 * s2 - coeff * s1 * s2
    return max(0.0, power) / float(max(1, count * count))


def _frame_viseme_weights(
    frame_samples: Sequence[float],
    sr: int,
    norm_open: float,
) -> Dict[str, float]:
    """Estimate 5-vowel viseme weights (`a`, `i`, `u`, `e`, `o`) from acoustic formant proxies."""
    if norm_open <= 0.06 or len(frame_samples) < 16:
        return {k: 0.0 for k in VISEME_KEYS}

    # Probe 4 vowel-discriminative formant zones (Hz):
    # - 320 Hz: F1 low (closed/rounded vowels `u`, `i`)
    # - 620 Hz: F1 mid (`o`, `e`)
    # - 920 Hz: F1 high (`a` wide open jaw)
    # - 2150 Hz: F2 high (`i`, `e` bright front spread)
    e_low = math.sqrt(_goertzel_power(frame_samples, sr, 320.0)) + 1e-6
    e_mid = math.sqrt(_goertzel_power(frame_samples, sr, 620.0)) + 1e-6
    e_open = math.sqrt(_goertzel_power(frame_samples, sr, 920.0)) + 1e-6
    e_bright = math.sqrt(_goertzel_power(frame_samples, sr, 2150.0)) + 1e-6

    # Zero-crossing rate proxy for bright front vowels (`i`/`e`) & sibilants
    zcr_count = 0
    prev = frame_samples[0]
    step = max(1, sr // 16000)
    total_pts = 0
    for idx in range(step, len(frame_samples), step):
        cur = frame_samples[idx]
        if (prev >= 0.0 and cur < 0.0) or (prev < 0.0 and cur >= 0.0):
            zcr_count += 1
        prev = cur
        total_pts += 1
    zcr = zcr_count / float(max(1, total_pts))

    # Combine formant ratios into smooth vowel affinities
    total = e_low + e_mid + e_open + e_bright
    r_low = e_low / total
    r_mid = e_mid / total
    r_open = e_open / total
    r_bright = e_bright / total

    raw = {
        "a": max(0.0, 1.55 * r_open + 0.55 * r_mid + 0.25 * norm_open),
        "o": max(0.0, 1.35 * r_mid + 0.65 * r_low - 0.30 * r_bright),
        "u": max(0.0, 1.55 * r_low + 0.25 * r_mid - 0.55 * r_bright - 0.40 * zcr),
        "e": max(0.0, 1.15 * r_bright + 0.70 * r_mid + 0.45 * zcr),
        "i": max(0.0, 1.45 * r_bright + 0.40 * r_low + 0.85 * zcr - 0.30 * r_open),
    }
    peak = max(raw.values())
    if peak <= 1e-6:
        return {"a": norm_open, "i": 0.0, "u": 0.0, "e": 0.0, "o": 0.0}

    # Sharpen winner slightly so mouth shapes read crisply on camera (anime style!)
    sharp = {k: (v / peak) ** 1.8 for k, v in raw.items()}
    s_sum = sum(sharp.values()) or 1.0
    # Scale by mouth openness so loud open vowels push to ~0.95 while soft vowels stay subtle
    return {k: min(1.0, (v / s_sum) * norm_open * 1.45) for k, v in sharp.items()}


def _generate_organic_blinks(
    frame_count: int,
    fps: int,
    mouth_open: Sequence[float],
    seed: int = 0,
) -> List[float]:
    """Generate natural non-uniform anime blink schedule (2.4–4.4s intervals + phrase pauses)."""
    blinks = [0.0] * frame_count
    if frame_count < 8:
        return blinks
    rng = random.Random(seed + 1337)
    cursor = rng.randint(max(6, int(fps * 0.6)), max(12, int(fps * 2.1)))
    while cursor < frame_count - 4:
        # Prefer nudging blink onto a nearby breath/silence frame if one exists within ±6 frames
        best = cursor
        for offset in range(-6, 7):
            cand = cursor + offset
            if 2 <= cand < frame_count - 4 and cand < len(mouth_open) and mouth_open[cand] < 0.07:
                best = cand
                break
        # 4-frame anime blink envelope: fast close, crisp hold, smooth open
        for di, val in ((0, 0.55), (1, 1.0), (2, 0.92), (3, 0.35)):
            if 0 <= best + di < frame_count:
                blinks[best + di] = max(blinks[best + di], val)
        cursor = best + rng.randint(max(24, int(fps * 2.4)), max(48, int(fps * 4.4)))
    return blinks


def _generate_eye_saccades(frame_count: int, fps: int, seed: int = 0) -> List[Tuple[float, float]]:
    """Generate subtle stepped micro-saccades (tiny eye darts every 1.2–2.6s) for lifelike gaze."""
    out: List[Tuple[float, float]] = [(0.0, 0.0)] * frame_count
    if frame_count <= 0:
        return out
    rng = random.Random(seed + 4242)
    cur_x, cur_y = 0.0, 0.0
    next_shift = rng.randint(max(10, int(fps * 0.8)), max(20, int(fps * 2.0)))
    for i in range(frame_count):
        if i >= next_shift:
            # 65% return near center, 35% subtle micro-glance
            if rng.random() < 0.65:
                cur_x, cur_y = rng.uniform(-0.08, 0.08), rng.uniform(-0.04, 0.04)
            else:
                cur_x, cur_y = rng.uniform(-0.28, 0.28), rng.uniform(-0.14, 0.12)
            next_shift = i + rng.randint(max(18, int(fps * 1.1)), max(42, int(fps * 2.6)))
        out[i] = (round(cur_x, 4), round(cur_y, 4))
    return out


def extract_performance_track_from_wav(
    wav_path: Path | str,
    *,
    fps: int = 24,
    emotion: str = "neutral",
    target_frames: Optional[int] = None,
    seed: int = 0,
) -> UniversalPerformanceTrack:
    """Analyze a dialogue WAV into a character-agnostic `UniversalPerformanceTrack`."""
    p = Path(wav_path)
    fps = max(12, int(fps))
    if not p.is_file():
        n = max(1, int(target_frames or fps))
        return UniversalPerformanceTrack(
            fps=fps,
            frame_count=n,
            emotion=emotion,
            mouth_open=[0.0] * n,
            visemes=[{k: 0.0 for k in VISEME_KEYS} for _ in range(n)],
            dominant_viseme=["rest"] * n,
            blink_weight=_generate_organic_blinks(n, fps, [0.0] * n, seed=seed),
            eye_saccade_xy=_generate_eye_saccades(n, fps, seed=seed),
            brow_intensity=[0.0] * n,
            source_wav=str(p),
        )

    samples, sr = _read_pcm16_mono(p)
    if not samples:
        n = max(1, int(target_frames or fps))
        return UniversalPerformanceTrack(
            fps=fps,
            frame_count=n,
            emotion=emotion,
            mouth_open=[0.0] * n,
            visemes=[{k: 0.0 for k in VISEME_KEYS} for _ in range(n)],
            dominant_viseme=["rest"] * n,
            blink_weight=_generate_organic_blinks(n, fps, [0.0] * n, seed=seed),
            eye_saccade_xy=_generate_eye_saccades(n, fps, seed=seed),
            brow_intensity=[0.0] * n,
            source_wav=str(p),
        )

    spf = max(1, int(round(sr / float(fps))))
    nat_frames = max(1, int(math.ceil(len(samples) / float(spf))))
    frame_count = max(1, int(target_frames)) if target_frames is not None else nat_frames

    # Pass 1: Frame RMS envelope for adaptive loudness normalization
    raw_rms: List[float] = []
    for fi in range(frame_count):
        s0 = fi * spf
        s1 = min(len(samples), s0 + spf)
        if s0 >= len(samples) or s1 <= s0:
            raw_rms.append(0.0)
        else:
            seg = samples[s0:s1]
            acc = 0.0
            for v in seg:
                acc += v * v
            raw_rms.append(math.sqrt(acc / float(len(seg))))

    sorted_nz = sorted(r for r in raw_rms if r > 1e-5)
    p92 = sorted_nz[int(len(sorted_nz) * 0.92)] if sorted_nz else 0.1
    noise_floor = max(0.008, p92 * 0.09)
    denom = max(1e-4, p92 - noise_floor)

    # Smooth openness with fast attack (0.72) and natural release (0.42)
    mouth_open: List[float] = []
    prev_open = 0.0
    for r in raw_rms:
        raw_o = max(0.0, min(1.0, (r - noise_floor) / denom))
        # Subtle gamma lift so conversational speech opens mouth clearly without shouting
        raw_o = raw_o ** 0.78 if raw_o > 0.0 else 0.0
        alpha = 0.75 if raw_o > prev_open else 0.44
        cur_o = prev_open + alpha * (raw_o - prev_open)
        if cur_o < 0.04:
            cur_o = 0.0
        mouth_open.append(round(cur_o, 4))
        prev_open = cur_o

    # Pass 2: 5-vowel visemes & dominant viseme per frame
    visemes: List[Dict[str, float]] = []
    dominant: List[str] = []
    prev_vw = {k: 0.0 for k in VISEME_KEYS}
    for fi in range(frame_count):
        s0 = fi * spf
        s1 = min(len(samples), s0 + spf)
        seg = samples[s0:s1] if s0 < len(samples) else ()
        cur_vw = _frame_viseme_weights(seg, sr, mouth_open[fi])
        # Temporal blend to avoid jittery single-frame mouth flicker
        blended = {k: round(0.68 * cur_vw[k] + 0.32 * prev_vw[k], 4) for k in VISEME_KEYS}
        prev_vw = blended
        visemes.append(blended)
        if mouth_open[fi] < 0.08:
            dominant.append("rest")
        else:
            best_k = max(VISEME_KEYS, key=lambda k: blended[k])
            dominant.append(best_k if blended[best_k] >= 0.06 else "rest")

    # Pass 3: Prosody-coupled brow/expression modulation (lags speech peaks by ~1 frame)
    brow: List[float] = []
    prev_b = 0.25
    for fi in range(frame_count):
        target_b = min(1.0, 0.22 + 0.78 * mouth_open[fi])
        cur_b = prev_b + 0.24 * (target_b - prev_b)
        brow.append(round(cur_b, 4))
        prev_b = cur_b

    blinks = _generate_organic_blinks(frame_count, fps, mouth_open, seed=seed)
    saccades = _generate_eye_saccades(frame_count, fps, seed=seed)

    return UniversalPerformanceTrack(
        fps=fps,
        frame_count=frame_count,
        emotion=emotion,
        mouth_open=mouth_open,
        visemes=visemes,
        dominant_viseme=dominant,
        blink_weight=blinks,
        eye_saccade_xy=saccades,
        brow_intensity=brow,
        source_wav=str(p),
    )


def build_moho_switch_keys(
    track: UniversalPerformanceTrack | Dict[str, Any],
    *,
    mouth_options: Sequence[str] = ("mouth_rest", "mouth_a", "mouth_i", "mouth_u", "mouth_e", "mouth_o"),
    eye_options: Sequence[str] = ("eye_open", "eye_half", "eye_blink"),
    frame_offset: int = 1,
) -> Dict[str, List[Tuple[int, str]]]:
    """Convert a `UniversalPerformanceTrack` into deduplicated Moho `SwitchLayer` keyframe tuples."""
    tr = track if isinstance(track, UniversalPerformanceTrack) else UniversalPerformanceTrack.from_dict(track)
    mouth_low = {m.lower(): m for m in mouth_options}
    eye_low = {e.lower(): e for e in eye_options}

    def _pick_mouth(vis: str) -> str:
        for cand in (f"mouth_{vis}", vis, "mouth_a" if vis != "rest" else "mouth_rest", "face_talk" if vis != "rest" else "face_glare"):
            if cand.lower() in mouth_low:
                return mouth_low[cand.lower()]
        return mouth_options[0] if mouth_options else f"mouth_{vis}"

    def _pick_eye(b_val: float) -> str:
        if b_val >= 0.75:
            cands = ("eye_blink", "blink", "eye_closed", "face_blink")
        elif b_val >= 0.30:
            cands = ("eye_half", "half", "eye_blink", "eye_open")
        else:
            cands = (f"eye_{tr.emotion.lower()}", "eye_open", "open", "face_glare")
        for c in cands:
            if c.lower() in eye_low:
                return eye_low[c.lower()]
        return eye_options[0] if eye_options else "eye_open"

    mouth_keys: List[Tuple[int, str]] = []
    eye_keys: List[Tuple[int, str]] = []
    last_m: Optional[str] = None
    last_e: Optional[str] = None

    for idx in range(tr.frame_count):
        fr = frame_offset + idx
        vis = tr.dominant_viseme[idx] if idx < len(tr.dominant_viseme) else "rest"
        m_name = _pick_mouth(vis)
        if m_name != last_m:
            mouth_keys.append((fr, m_name))
            last_m = m_name

        bw = tr.blink_weight[idx] if idx < len(tr.blink_weight) else 0.0
        e_name = _pick_eye(bw)
        if e_name != last_e:
            eye_keys.append((fr, e_name))
            last_e = e_name

    return {"mouth": mouth_keys, "eye": eye_keys}
