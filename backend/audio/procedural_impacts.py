"""Deterministic Procedural Impact Foley Synthesizer (zero cost, zero network).

Generates original CC0 impact sounds the material table needs but the library lacked:
- `glass_shatter.wav`: broadband crack transient + ~44 inharmonic high-frequency tinkle grains
  scattering over ~0.6 s with random stereo placement (shards hitting stone).
- `arrow_thunk_wood.wav`: dull low-body thump with fast pitch drop + wooden resonance + short click
  (broadhead biting into a planked shield).

Output matches the existing library format: 48 kHz, 16-bit, stereo. Pure Python stdlib.
"""

from __future__ import annotations

import math
import random
import struct
import wave
from pathlib import Path
from typing import List, Tuple

SR = 48000


def _write_stereo(path: Path, left: List[float], right: List[float], peak: float = 0.82) -> Path:
    m = max(1e-9, max(max(abs(v) for v in left), max(abs(v) for v in right)))
    g = peak / m
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        frames = bytearray()
        for lv, rv in zip(left, right):
            frames += struct.pack("<hh", int(max(-1.0, min(1.0, lv * g)) * 32767), int(max(-1.0, min(1.0, rv * g)) * 32767))
        wf.writeframes(bytes(frames))
    return path


def synth_glass_shatter(seed: int = 4242) -> Tuple[List[float], List[float]]:
    rng = random.Random(seed)
    n = int(SR * 0.95)
    left = [0.0] * n
    right = [0.0] * n

    # 1. Initial crack: 14 ms high-passed noise burst (difference filter emphasizes highs)
    prev = 0.0
    for i in range(int(SR * 0.014)):
        w = rng.uniform(-1.0, 1.0)
        hp = w - prev
        prev = w
        env = math.exp(-i / (SR * 0.0035))
        left[i] += 0.9 * hp * env
        right[i] += 0.9 * hp * env

    # 2. Tinkle grains: inharmonic partials with fast exponential decay, sparser & quieter over time
    for _g in range(44):
        onset = int(SR * (rng.random() ** 1.7) * 0.62)
        f0 = rng.uniform(2300.0, 7400.0)
        tau = rng.uniform(0.018, 0.075)
        amp = rng.uniform(0.18, 0.5) * math.exp(-onset / (SR * 0.35))
        pan = rng.uniform(-0.8, 0.8)
        gl, gr = math.sqrt(0.5 * (1.0 - pan)), math.sqrt(0.5 * (1.0 + pan))
        partials = [(f0, 1.0), (f0 * rng.uniform(1.47, 1.62), 0.55), (f0 * rng.uniform(2.3, 2.75), 0.3)]
        length = min(n - onset, int(SR * tau * 5.0))
        for k in range(length):
            t = k / SR
            env = math.exp(-t / tau)
            s = sum(a * math.sin(2.0 * math.pi * f * t) for f, a in partials) * amp * env
            left[onset + k] += s * gl
            right[onset + k] += s * gr
    return left, right


def synth_arrow_thunk_wood(seed: int = 1717) -> Tuple[List[float], List[float]]:
    rng = random.Random(seed)
    n = int(SR * 0.5)
    mono = [0.0] * n
    phase_b = 0.0
    lp = 0.0
    for i in range(n):
        t = i / SR
        # Low body thump: 150 Hz -> 85 Hz pitch drop, 75 ms decay
        fb = 85.0 + 65.0 * math.exp(-t / 0.02)
        phase_b += 2.0 * math.pi * fb / SR
        body = math.sin(phase_b) * math.exp(-t / 0.075)
        # Wooden plank resonance
        wood = 0.45 * math.sin(2.0 * math.pi * 410.0 * t) * math.exp(-t / 0.038)
        wood += 0.22 * math.sin(2.0 * math.pi * 1180.0 * t) * math.exp(-t / 0.016)
        # Bite click: low-passed noise, 5 ms
        lp += 0.35 * (rng.uniform(-1.0, 1.0) - lp)
        click = 0.6 * lp * math.exp(-t / 0.0045)
        mono[i] = body + wood + click
    return mono[:], mono[:]


def write_procedural_impact_library(sfx_dir: Path, overwrite: bool = False) -> List[Path]:
    """Write missing procedural impact sounds into `sfx_dir`; returns paths written."""
    written: List[Path] = []
    for name, fn in (("glass_shatter.wav", synth_glass_shatter), ("arrow_thunk_wood.wav", synth_arrow_thunk_wood)):
        p = sfx_dir / name
        if p.is_file() and not overwrite:
            continue
        lch, rch = fn()
        written.append(_write_stereo(p, lch, rch))
    return written


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    for out in write_procedural_impact_library(root / "assets" / "sfx", overwrite=True):
        print(f"wrote {out}")
