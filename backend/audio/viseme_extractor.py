"""Hybrid Acoustic Formant/ZCR + Bilingual Syllable-to-Viseme Lip-Sync & Micro-Expression Extractor.

Generates 24fps Cinema Viseme (`viseme_MM`, `viseme_AA`, `viseme_EE`, `viseme_IH`, `viseme_OH`, `viseme_OU`)
and Emotional Expression (`expr_smirk_asym`, `expr_angry_snarl`, `expr_sorrow`, `expr_shock`,
`expr_grit`, `expr_wince`) ShapeKey weight curves from spoken `.wav` audio + dialogue text.

Pure Python stdlib implementation (`math`, `re`, `struct`, `wave`) — zero external cloud or pip
dependencies required, safe in both host FastAPI and isolated Blender 5.3 Python runtimes!
"""

from __future__ import annotations

import math
import re
import struct
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

VISEME_KEYS: Tuple[str, ...] = (
    "viseme_MM",  # Pressed bilabials: m, b, p
    "viseme_AA",  # Wide open low vowel: a, ah, ang, ai
    "viseme_EE",  # Spread smile/dental: i, e, yi, s, sh, z, x, j, q
    "viseme_IH",  # Neutral mid-open: en, in, er, schwa
    "viseme_OH",  # Rounded back mid vowel: o, ao, ong, ou
    "viseme_OU",  # Tightly pursed high rounded: u, wu, yu, w
)

EXPRESSION_KEYS: Tuple[str, ...] = (
    "expr_smirk_asym",
    "expr_angry_snarl",
    "expr_sorrow",
    "expr_shock",
    "expr_grit",
    "expr_wince",
)

EMOTION_TO_SHAPEKEY: Dict[str, Tuple[str, float]] = {
    "neutral": ("", 0.0),
    "calm": ("", 0.0),
    "smirk": ("expr_smirk_asym", 0.85),
    "confident": ("expr_smirk_asym", 0.65),
    "angry": ("expr_angry_snarl", 0.88),
    "climax": ("expr_grit", 0.78),
    "determined": ("expr_grit", 0.62),
    "cautious": ("expr_grit", 0.35),
    "sad": ("expr_sorrow", 0.85),
    "whisper": ("expr_sorrow", 0.42),
    "startled": ("expr_shock", 0.90),
    "surprised": ("expr_shock", 0.86),
    "pain": ("expr_wince", 0.90),
}

# Common Mandarin character -> dominant viseme class (`MM`, `AA`, `EE`, `IH`, `OH`, `OU`)
_CN_CHAR_VISEME_HINTS: Dict[str, str] = {
    # Bilabial onset + closed/pursed
    "不": "OU", "破": "OH", "把": "AA", "们": "MM", "吗": "MM", "木": "OU", "门": "MM", "慢": "MM",
    "兵": "EE", "北": "EE", "白": "AA", "暗": "AA", "战": "AA", "杀": "AA", "大": "AA", "他": "AA",
    "那": "AA", "看": "AA", "山": "AA", "剑": "EE", "天": "EE", "先": "EE", "见": "EE", "前": "EE",
    "你": "EE", "里": "EE", "起": "EE", "一": "EE", "之": "IH", "是": "IH", "时": "IH", "死": "EE",
    "城": "IH", "人": "IH", "神": "IH", "深": "IH", "风": "OH", "火": "OH", "我": "OH", "破": "OH",
    "歌": "IH", "光": "OU", "王": "OU", "无": "OU", "主": "OU", "出": "OU", "路": "OU", "怒": "OU",
    "守": "OH", "走": "OH", "头": "OH", "后": "OH", "夜": "EE", "血": "EE", "铁": "EE", "雪": "OU",
    "要": "OH", "塞": "AA", "晓": "OH", "黎": "EE", "明": "MM", "命": "MM", "名": "MM", "盟": "MM",
    "誓": "IH", "盾": "OU", "弓": "OH", "箭": "EE", "退": "OU", "步": "OU", "来": "AA", "开": "AA",
}


def classify_text_syllable_visemes(text: str) -> List[str]:
    """Tokenize mixed Chinese/English dialogue text into an ordered sequence of target visemes."""
    if not text or not text.strip():
        return []

    tokens = re.findall(r"[A-Za-z']+|[0-9]+|[\u4e00-\u9fff]", text)
    seq: List[str] = []
    for tok in tokens:
        if "\u4e00" <= tok[0] <= "\u9fff":
            ch = tok[0]
            if ch in _CN_CHAR_VISEME_HINTS:
                seq.append(f"viseme_{_CN_CHAR_VISEME_HINTS[ch]}")
            else:
                # Deterministic Unicode bucket so unknown Hanzi still vary mouth shapes naturally
                bucket = ("viseme_AA", "viseme_EE", "viseme_IH", "viseme_OH", "viseme_OU", "viseme_MM")[ord(ch) % 6]
                seq.append(bucket)
            continue

        w = tok.lower()
        # Split English word into rough vowel/bilabial clusters
        i = 0
        made = False
        while i < len(w):
            c = w[i]
            nxt = w[i + 1] if i + 1 < len(w) else ""
            if c in ("m", "b", "p"):
                seq.append("viseme_MM")
                made = True
                i += 1
            elif c == "o" and nxt in ("o", "u", "w"):
                seq.append("viseme_OU")
                made = True
                i += 2
            elif c in ("u", "w"):
                seq.append("viseme_OU")
                made = True
                i += 1
            elif c == "o" or (c == "a" and nxt in ("w", "u")):
                seq.append("viseme_OH")
                made = True
                i += 2 if nxt in ("w", "u") else 1
            elif c == "a":
                seq.append("viseme_AA")
                made = True
                i += 1
            elif c in ("e", "i", "y"):
                seq.append("viseme_EE")
                made = True
                i += 1
            else:
                i += 1
        if not made:
            seq.append("viseme_IH")
    return seq


def _read_mono_pcm_float(wav_path: Path) -> Tuple[List[float], int]:
    """Read 16-bit/8-bit/32-bit PCM `.wav` into mono float `[-1, 1]` using stdlib `wave`."""
    with wave.open(str(wav_path), "rb") as wf:
        n_ch = max(1, wf.getnchannels())
        sampw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0 or not raw:
        return [], sr

    out: List[float] = []
    if sampw == 2:
        total = len(raw) // 2
        ints = struct.unpack(f"<{total}h", raw[: total * 2])
        step = n_ch
        inv = 1.0 / 32768.0
        for idx in range(0, total, step):
            out.append(ints[idx] * inv)
    elif sampw == 1:
        step = n_ch
        for idx in range(0, len(raw), step):
            out.append((raw[idx] - 128) / 128.0)
    elif sampw == 4:
        total = len(raw) // 4
        ints = struct.unpack(f"<{total}i", raw[: total * 4])
        step = n_ch
        inv = 1.0 / 2147483648.0
        for idx in range(0, total, step):
            out.append(ints[idx] * inv)
    return out, sr


def extract_viseme_and_expression_curves(
    wav_path: Optional[Path],
    text: str = "",
    emotion: str = "neutral",
    fps: int = 24,
    total_frames: Optional[int] = None,
    lead_frames: int = 6,
) -> Dict[str, List[float]]:
    """Extract smooth `24fps` ShapeKey curves (`viseme_*` + `expr_*`) aligned to spoken audio.

    Combines:
    1. Per-frame RMS loudness envelope + 1st-order RC low-pass (`fc = 580 Hz`) low/high spectral energy ratio
       + Zero-Crossing Rate (`ZCR` sibilant detector),
    2. Bilingual syllable viseme sequence mapped onto voiced islands,
    3. Co-articulation smoothing so lip shapes morph organically without 1-frame chattering!
    """
    samples: List[float] = []
    sr = 48000
    if wav_path is not None and wav_path.is_file():
        try:
            samples, sr = _read_mono_pcm_float(wav_path)
        except Exception:
            samples = []

    win = max(1, int(round(sr / float(max(12, fps)))))
    n_audio_frames = (len(samples) + win - 1) // win if samples else 0
    n_out = total_frames if total_frames is not None else max(1, n_audio_frames + lead_frames)

    rms_arr = [0.0] * n_audio_frames
    low_ratio_arr = [0.5] * n_audio_frames
    zcr_arr = [0.0] * n_audio_frames

    # One-pole RC low-pass coefficient at `fc = 560 Hz` (`alpha = dt / (RC + dt)`)
    dt_s = 1.0 / float(max(8000, sr))
    rc = 1.0 / (2.0 * math.pi * 560.0)
    alpha_lp = dt_s / (rc + dt_s)

    for f_i in range(n_audio_frames):
        s0 = f_i * win
        s1 = min(len(samples), s0 + win)
        cnt = s1 - s0
        if cnt <= 1:
            continue
        # Subsample by 2 when `sr >= 44100` for ultra-fast (<2ms) pure-Python acoustic scan
        stride = 2 if sr >= 32000 else 1
        e_tot = 0.0
        e_low = 0.0
        lp_state = samples[s0]
        zc = 0
        prev = samples[s0]
        n_sub = 0
        a_eff = min(0.95, alpha_lp * stride)
        for k in range(s0, s1, stride):
            x = samples[k]
            lp_state = lp_state + a_eff * (x - lp_state)
            e_tot += x * x
            e_low += lp_state * lp_state
            if (x >= 0.0 and prev < 0.0) or (x < 0.0 and prev >= 0.0):
                zc += 1
            prev = x
            n_sub += 1
        rms_arr[f_i] = math.sqrt(e_tot / max(1, n_sub))
        low_ratio_arr[f_i] = min(1.0, e_low / max(1e-8, e_tot))
        zcr_arr[f_i] = zc / float(max(1, n_sub))

    peak_rms = max(rms_arr) if rms_arr else 0.0
    if peak_rms > 1e-5:
        rms_arr = [min(1.0, (v / peak_rms) ** 0.82) for v in rms_arr]

    syllable_visemes = classify_text_syllable_visemes(text)
    voiced_indices = [i for i, v in enumerate(rms_arr) if v > 0.11]

    raw_curves: Dict[str, List[float]] = {k: [0.0] * n_out for k in (*VISEME_KEYS, *EXPRESSION_KEYS)}

    for idx_audio in range(n_audio_frames):
        out_f = idx_audio + lead_frames
        if out_f < 0 or out_f >= n_out:
            continue
        amp = rms_arr[idx_audio]
        if amp < 0.05:
            # Brief bilabial closure right before a sudden voiced burst!
            if idx_audio + 1 < n_audio_frames and rms_arr[idx_audio + 1] > 0.28:
                raw_curves["viseme_MM"][out_f] = 0.45
            continue

        # 1. Acoustic viseme prior
        lr = low_ratio_arr[idx_audio]
        zcr = zcr_arr[idx_audio]
        if zcr > 0.24:
            ac_vis = "viseme_EE"
        elif lr > 0.76:
            ac_vis = "viseme_OU" if amp < 0.55 else "viseme_OH"
        elif amp > 0.62 and lr < 0.64:
            ac_vis = "viseme_AA"
        elif lr < 0.48:
            ac_vis = "viseme_EE"
        else:
            ac_vis = "viseme_IH"

        # 2. Align text syllable viseme across active voiced duration
        txt_vis = ac_vis
        if syllable_visemes and voiced_indices:
            v_start = voiced_indices[0]
            v_span = max(1, voiced_indices[-1] - v_start + 1)
            u_prog = max(0.0, min(0.9999, (idx_audio - v_start) / float(v_span)))
            txt_vis = syllable_visemes[int(u_prog * len(syllable_visemes))]

        if txt_vis == "viseme_MM":
            # Bilabial consonant closure dips jaw briefly while pressing lips
            raw_curves["viseme_MM"][out_f] = min(1.0, 0.55 + 0.45 * (1.0 - amp * 0.4))
            raw_curves[ac_vis][out_f] = round(amp * 0.25, 4)
        elif txt_vis == ac_vis:
            raw_curves[txt_vis][out_f] = min(1.0, amp * 1.05)
        else:
            # Co-articulated 65% text phoneme + 35% live acoustic formant shape
            raw_curves[txt_vis][out_f] = min(1.0, amp * 0.72)
            raw_curves[ac_vis][out_f] = min(1.0, amp * 0.38)

    # 3-frame Hanning co-articulation filter (`[0.22, 0.56, 0.22]`) for silky mouth transitions
    smoothed: Dict[str, List[float]] = {}
    for v_key in VISEME_KEYS:
        src = raw_curves[v_key]
        dst = [0.0] * n_out
        for i in range(n_out):
            v0 = src[i - 1] if i > 0 else src[i]
            v1 = src[i]
            v2 = src[i + 1] if i + 1 < n_out else src[i]
            dst[i] = round(0.22 * v0 + 0.56 * v1 + 0.22 * v2, 4)
        smoothed[v_key] = dst

    # Emotional facial expression curve (ramps in smoothly and breathes subtly with speech emphasis)
    emo_key, emo_w = EMOTION_TO_SHAPEKEY.get((emotion or "neutral").lower(), ("", 0.0))
    for e_key in EXPRESSION_KEYS:
        if e_key != emo_key or emo_w <= 0.01:
            smoothed[e_key] = [0.0] * n_out
            continue
        arr_e = [0.0] * n_out
        for i in range(n_out):
            ramp = min(1.0, (i + 1) / 6.0)
            idx_a = i - lead_frames
            speech_mod = rms_arr[idx_a] * 0.16 if 0 <= idx_a < len(rms_arr) else 0.0
            # Slightly relax smirk/grit during wide `AA` jaw openings so lips don't over-stretch
            aa_damp = 1.0 - 0.35 * smoothed["viseme_AA"][i]
            arr_e[i] = round(min(1.0, (emo_w + speech_mod) * ramp * aa_damp), 4)
        smoothed[emo_key] = arr_e

    return smoothed
