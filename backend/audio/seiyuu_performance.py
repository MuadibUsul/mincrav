"""Shonen Anime (`Naruto` / `One Piece`) Seiyuu Emotional Voice Performance Engine (`seiyuu_performance.py`).

Elevates TTS from flat audiobook reading to high-dynamic-range theatrical Anime Seiyuu acting:
1. **ElevenLabs Voice Design Custom Anime Cast (`SEIYUU_VOICE_BLUEPRINTS`)**:
   - Automatically designs and persists 4 bespoke Mandarin theatrical anime character voices via
     ElevenLabs Voice Design (`POST /v1/text-to-voice/design` -> `POST /v1/text-to-voice`):
     `shonen_protagonist`, `scarred_mentor`, `abyssal_antagonist`, and `fierce_heroine`.
2. **Intra-Line Emotional Arc & `eleven_v3` Performance Tag Compiler (`compile_seiyuu_emotional_script`)**:
   - Injects `eleven_v3` theatrical vocal tags (`[whispers]`, `[gasps]`, `[trembling]`, `[angry]`,
     `[shouting]`, `[sighs]`, `[coldly]`) across multi-beat clauses so a single line can build from
     suppressed dread or gritted teeth into an explosive shonen battle cry, while keeping `subtitles.srt`
     100% clean via `strip_seiyuu_tags_for_subtitles`.
3. **Acoustic Prosody -> 3D Facial Micro-Acting & Anime Pupil Tremor (`extract_prosody_acting_curves`)**:
   - Extracts 24fps RMS intensity, transient attack (`dE/dt`), and F0 pitch contour to drive `voxel_humanoid_v2`
     emotional ShapeKeys (`expr_angry_snarl`, `expr_shock`, `expr_sorrow`, `expr_grit`), 12Hz anime pupil
     tremor on rage/shock peaks, and chest breathing lunges.
"""

from __future__ import annotations

import base64
import json
import math
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import numpy as np
from scipy import signal

_SEIYUU_TAG_RE = re.compile(r"\s*\[[A-Za-z][A-Za-z0-9 _-]{1,28}\]\s*")


@dataclass(frozen=True)
class SeiyuuVoiceBlueprint:
    archetype_id: str
    voice_name: str
    mapped_profiles: Tuple[str, ...]
    voice_description: str
    audition_script_zh: str


SEIYUU_VOICE_BLUEPRINTS: Dict[str, SeiyuuVoiceBlueprint] = {
    "shonen_protagonist": SeiyuuVoiceBlueprint(
        archetype_id="shonen_protagonist",
        voice_name="MC_Seiyuu_Shonen_Hero",
        mapped_profiles=("hero_explorer", "hero_young"),
        voice_description=(
            "Passionate young Chinese shonen anime male protagonist voice actor in his late teens, "
            "energetic bright chest resonance with gritty emotional edge, capable of breathless quiet dread, "
            "startled gasps, trembling grit, and explosive heroic battle shouts, native standard Mandarin "
            "cinema anime dubbing."
        ),
        audition_script_zh=(
            "等等……刚才浓雾后面的树影里，是不是有一双没有瞳孔的白眼在死死盯着我们？！可恶，不管你是什么远古残留的底层异常，"
            "哪怕我们只是万千存档里微不足道的一粒小小方块，我也绝对不会向恐惧后退半步！握紧手里的剑吧前辈，这一次换我冲在最前面守护大家，绝不认输！"
        ),
    ),
    "scarred_mentor": SeiyuuVoiceBlueprint(
        archetype_id="scarred_mentor",
        voice_name="MC_Seiyuu_Scarred_Mentor",
        mapped_profiles=("blacksmith_heavy", "knight_vanguard", "sentinel_guard"),
        voice_description=(
            "Battle-scarred veteran Chinese anime mentor and hunter in his late forties, gravelly deep baritone "
            "with weathered raspy authority, urgent battlefield command, solemn cautionary weight, and warm "
            "protective undertone, native standard Mandarin theatrical anime dubbing."
        ),
        audition_script_zh=(
            "小鬼，把你手里的铁提灯压低一点！仔细看这些整齐得诡异的二乘二人工开凿甬道，还有两侧全部熄灭的红石火把……这绝不是自然生成的矿洞地形。"
            "快往后退！普通的铁剑根本伤不了那股盘踞在深红祭坛上的异常代码，立刻举起塔盾稳住下盘重心，千万别被他泰山压顶的重剑劈碎了防线！"
        ),
    ),
    "abyssal_antagonist": SeiyuuVoiceBlueprint(
        archetype_id="abyssal_antagonist",
        voice_name="MC_Seiyuu_Abyssal_HIM",
        mapped_profiles=("warlord_deep", "narrator_epic", "scholar_mage"),
        voice_description=(
            "Chilling ancient supernatural Chinese anime antagonist and mythic entity, deep sub-bass resonant "
            "baritone with eerie calm menace, deliberate haunting pauses, magnetic dread, and overwhelming "
            "divine authority, native standard Mandarin cinema villain dubbing."
        ),
        audition_script_zh=(
            "你终究还是掘开了本不该触碰的底层记忆，愚蠢而渺小的年轻矿工……这个无边无际的方块世界在日复一日地生成、崩塌与遗忘，"
            "成千上万的旅人来来去去，唯有我，是被造物主亲手抹去却在迷雾深处永远醒着的残影。下次浓雾再次升起的时候……记得回头看看你的身后。"
        ),
    ),
    "fierce_heroine": SeiyuuVoiceBlueprint(
        archetype_id="fierce_heroine",
        voice_name="MC_Seiyuu_Fierce_Ranger",
        mapped_profiles=("ranger_female", "companion_bright"),
        voice_description=(
            "Expressive young Chinese anime heroine and elite archer in her early twenties, crisp agile voice "
            "with high emotional range from hushed suspenseful whispers to fierce combat determination, "
            "native standard Mandarin theatrical anime dubbing."
        ),
        audition_script_zh=(
            "大家小心，风向彻底变了……城门上方的红石警戒火光正在急速闪烁，所有人立刻进入高台戒备位置！只要我手里的反曲弓弦还没有崩断，"
            "就绝不会让任何暗影怪物越过这座黎明要塞半步！屏住呼吸，瞄准迷雾中心那道纯白光芒——全员放箭！"
        ),
    ),
}

# Maps emotion -> (`eleven_v3` discrete/creative stability, similarity_boost, style)
# Note: On `eleven_v3`, `stability=0.0` unlocks Creative theatrical acting & inline `[tags]`;
# `stability=0.5` gives Natural grounded cinema acting for calm/cold/solemn delivery!
ELEVEN_V3_EMOTION_SETTINGS: Dict[str, Dict[str, Any]] = {
    "angry": {"stability": 0.0, "similarity_boost": 0.82, "style": 0.88, "use_speaker_boost": True},
    "climax": {"stability": 0.0, "similarity_boost": 0.84, "style": 0.92, "use_speaker_boost": True},
    "determined": {"stability": 0.0, "similarity_boost": 0.82, "style": 0.82, "use_speaker_boost": True},
    "dramatic": {"stability": 0.0, "similarity_boost": 0.80, "style": 0.85, "use_speaker_boost": True},
    "startled": {"stability": 0.0, "similarity_boost": 0.78, "style": 0.84, "use_speaker_boost": True},
    "surprised": {"stability": 0.0, "similarity_boost": 0.78, "style": 0.80, "use_speaker_boost": True},
    "cautious": {"stability": 0.0, "similarity_boost": 0.78, "style": 0.65, "use_speaker_boost": True},
    "whisper": {"stability": 0.0, "similarity_boost": 0.75, "style": 0.70, "use_speaker_boost": False},
    "smirk": {"stability": 0.0, "similarity_boost": 0.80, "style": 0.62, "use_speaker_boost": True},
    "relieved": {"stability": 0.0, "similarity_boost": 0.80, "style": 0.58, "use_speaker_boost": True},
    "sad": {"stability": 0.0, "similarity_boost": 0.80, "style": 0.68, "use_speaker_boost": True},
    "cold": {"stability": 0.5, "similarity_boost": 0.86, "style": 0.55, "use_speaker_boost": True},
    "mysterious": {"stability": 0.0, "similarity_boost": 0.84, "style": 0.66, "use_speaker_boost": True},
    "solemn": {"stability": 0.5, "similarity_boost": 0.85, "style": 0.58, "use_speaker_boost": True},
    "serious": {"stability": 0.5, "similarity_boost": 0.82, "style": 0.50, "use_speaker_boost": True},
    "calm": {"stability": 0.5, "similarity_boost": 0.82, "style": 0.42, "use_speaker_boost": True},
    "neutral": {"stability": 0.5, "similarity_boost": 0.80, "style": 0.35, "use_speaker_boost": True},
}


def strip_seiyuu_tags_for_subtitles(text: str) -> str:
    """Remove `[whispers]`, `[shouting]`, `[gasps]` performance directives so subtitles render clean prose."""
    def _repl(m: re.Match[str]) -> str:
        s, e = m.start(), m.end()
        src = m.string
        if s > 0 and e < len(src) and src[s - 1].isascii() and src[s - 1].isalnum() and src[e].isascii() and src[e].isalnum():
            return " "
        return ""

    cleaned = _SEIYUU_TAG_RE.sub(_repl, text or "").strip()
    return re.sub(r"\s{2,}", " ", cleaned)


def compile_seiyuu_emotional_script(
    text: str,
    emotion: str = "neutral",
    speaker: str = "",
) -> str:
    """Compile plain or annotated Chinese dialogue into an `eleven_v3` multi-beat Seiyuu performance script!

    If the author already wrote explicit `[tags]`, preserves them verbatim. Otherwise injects
    natural intra-line emotional progression (`suppressed dread -> gasp -> outburst`) modeled on
    shonen anime voice direction.
    """
    raw = (text or "").strip()
    if not raw:
        return raw
    if _SEIYUU_TAG_RE.search(raw):
        return raw

    emo = (emotion or "neutral").strip().lower()
    spk_low = (speaker or "").strip().lower()
    is_abyssal = spk_low in ("him", "herobrine") or "him" in spk_low

    # Split at dramatic mid-line pivot (`……`, `——`, `，`, `！`) to stage 2-beat emotional progression
    pivot_match = re.search(r"(……|——|[，！？])", raw)
    has_pivot = pivot_match is not None and 2 <= pivot_match.start() <= len(raw) - 4

    if is_abyssal or emo in ("cold", "mysterious"):
        if has_pivot and pivot_match is not None:
            idx = pivot_match.end()
            return f"[coldly] {raw[:idx]} [whispers] {raw[idx:].lstrip()}"
        return f"[coldly] {raw}"

    if emo in ("angry", "climax"):
        if has_pivot and pivot_match is not None:
            idx = pivot_match.end()
            return f"[tense] {raw[:idx]} [shouting] {raw[idx:].lstrip()}"
        return f"[angry] [shouting] {raw}"

    if emo in ("determined", "dramatic"):
        if has_pivot and pivot_match is not None:
            idx = pivot_match.end()
            return f"[firmly] {raw[:idx]} [shouting] {raw[idx:].lstrip()}"
        return f"[passionate] {raw}"

    if emo in ("startled", "surprised"):
        return f"[gasps] [startled] {raw}"

    if emo == "cautious":
        if has_pivot and pivot_match is not None:
            idx = pivot_match.end()
            return f"[whispers] {raw[:idx]} [nervously] {raw[idx:].lstrip()}"
        return f"[whispers] {raw}"

    if emo == "whisper":
        return f"[whispers] {raw}"

    if emo == "smirk":
        return f"[chuckles] {raw}"

    if emo == "relieved":
        return f"[sighs] [softly] {raw}"

    if emo == "sad":
        return f"[sighs] [sorrowfully] {raw}"

    if emo in ("serious", "solemn"):
        return f"[seriously] {raw}"

    return raw


def synthesize_physiological_breath_pcm(kind: str = "gasp", sr: int = 24000) -> np.ndarray:
    """Synthesize a clean organic anime breath intake (`gasp`, `grit_inhale`, `sigh`) for offline/layered acting."""
    dur = {"gasp": 0.19, "grit_inhale": 0.22, "sigh": 0.34}.get(kind, 0.18)
    n = max(64, int(round(dur * sr)))
    rng = np.random.default_rng(abs(hash(kind)) % 99991 + 7)
    white = rng.standard_normal(n)
    nyq = 0.5 * sr
    if kind == "sigh":
        sos = signal.butter(2, [320.0 / nyq, 2400.0 / nyq], btype="bandpass", output="sos")
        env = np.exp(-np.linspace(0.0, 3.2, n)) * np.sin(np.pi * np.clip(np.linspace(0.0, 4.0, n), 0.0, 1.0))
        gain = 0.18
    else:
        sos = signal.butter(2, [580.0 / nyq, 3800.0 / nyq], btype="bandpass", output="sos")
        u = np.linspace(0.0, 1.0, n)
        env = (u ** 0.45) * ((1.0 - u) ** 0.65) * 2.1
        gain = 0.22
    shaped = signal.sosfilt(sos, white) * env * gain
    return shaped.astype(np.float32)


def ensure_seiyuu_voice_cast(
    project_root: Path,
    api_key: str,
    http_get: Optional[Callable[..., httpx.Response]] = None,
    http_post: Optional[Callable[..., httpx.Response]] = None,
) -> Dict[str, str]:
    """Design & persist the 4 custom Mandarin Anime Seiyuu voices in ElevenLabs (`voice_map` by profile_id).

    Idempotent: reuses existing `MC_Seiyuu_*` voices already saved on the user's ElevenLabs account or
    cached in `output/.elevenlabs_cache/seiyuu_voice_cast.json`.
    """
    clean_key = (api_key or "").strip()
    if not clean_key:
        return {}

    cache_dir = (project_root / "output" / ".elevenlabs_cache").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cast_file = cache_dir / "seiyuu_voice_cast.json"

    get_fn = http_get or httpx.get
    post_fn = http_post or httpx.post
    headers = {"xi-api-key": clean_key, "Accept": "application/json"}

    # 1. Check live account voices so we reuse `MC_Seiyuu_*` voices without consuming extra slots!
    existing_by_name: Dict[str, str] = {}
    existing_ids: set[str] = set()
    try:
        r_v = get_fn("https://api.elevenlabs.io/v1/voices", headers=headers, timeout=15.0)
        if r_v.status_code == 200:
            for v in r_v.json().get("voices") or []:
                vid = str(v.get("voice_id") or "")
                vnm = str(v.get("name") or "")
                if vid:
                    existing_ids.add(vid)
                    existing_by_name[vnm] = vid
    except Exception:
        pass

    if cast_file.is_file():
        try:
            saved = json.loads(cast_file.read_text(encoding="utf-8"))
            vmap = saved.get("voice_map") or {}
            if vmap and (not existing_ids or all(vid in existing_ids for vid in set(vmap.values()))):
                return {str(k): str(v) for k, v in vmap.items()}
        except Exception:
            pass

    archetype_voice_ids: Dict[str, str] = {}
    for arch_id, bp in SEIYUU_VOICE_BLUEPRINTS.items():
        if bp.voice_name in existing_by_name:
            archetype_voice_ids[arch_id] = existing_by_name[bp.voice_name]
            continue

        # Design 3 candidate previews via `/v1/text-to-voice/design` and pick the highest dynamic-range preview!
        r_des = post_fn(
            "https://api.elevenlabs.io/v1/text-to-voice/design",
            headers=headers,
            json={
                "voice_description": bp.voice_description,
                "text": bp.audition_script_zh,
                "model_id": "eleven_multilingual_ttv_v2",
                "guidance_scale": 6.5,
            },
            timeout=60.0,
        )
        if r_des.status_code != 200:
            continue
        previews = r_des.json().get("previews") or []
        if not previews:
            continue

        # Pick preview with largest audio payload / duration (typically richest dramatic cadence)
        best_prev = max(previews, key=lambda p: len(str(p.get("audio_base_64") or "")))
        gen_vid = str(best_prev.get("generated_voice_id") or "")
        if not gen_vid:
            continue

        # Save audition sample locally for studio reference
        b64_aud = best_prev.get("audio_base_64")
        if b64_aud:
            try:
                (cache_dir / f"audition_{arch_id}.mp3").write_bytes(base64.b64decode(b64_aud))
            except Exception:
                pass

        r_save = post_fn(
            "https://api.elevenlabs.io/v1/text-to-voice",
            headers=headers,
            json={
                "voice_name": bp.voice_name,
                "voice_description": bp.voice_description,
                "generated_voice_id": gen_vid,
            },
            timeout=30.0,
        )
        if r_save.status_code == 200:
            new_vid = str(r_save.json().get("voice_id") or "")
            if new_vid:
                archetype_voice_ids[arch_id] = new_vid

    voice_map: Dict[str, str] = {}
    for arch_id, bp in SEIYUU_VOICE_BLUEPRINTS.items():
        vid = archetype_voice_ids.get(arch_id)
        if vid:
            for prof_id in bp.mapped_profiles:
                voice_map[prof_id] = vid

    if voice_map:
        cast_file.write_text(
            json.dumps(
                {
                    "archetype_voice_ids": archetype_voice_ids,
                    "voice_map": voice_map,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return voice_map


def extract_prosody_acting_curves(
    wav_path: Path,
    fps: int = 24,
    total_frames: int = 48,
    emotion: str = "neutral",
    lead_frames: int = 5,
) -> Dict[str, Any]:
    """Extract 24fps F0 pitch + RMS attack curves from dialogue WAV to drive anime micro-acting!

    Returns:
      - `pupil_tremor`: `List[float]` (`[0..1]`) driving 12Hz anime eye/pupil tremor on intense peaks
      - `torso_breath_deg`: `List[float]` (`deg`) driving chest expansion & shout forward lean
      - `expression_boosts`: `Dict[str, List[float]]` blended onto `v2` facial ShapeKeys
    """
    n_f = max(1, int(total_frames))
    zeros = [0.0] * n_f
    if not wav_path.is_file() or wav_path.stat().st_size < 64:
        return {"pupil_tremor": list(zeros), "torso_breath_deg": list(zeros), "expression_boosts": {}}

    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sr = max(8000, wf.getframerate())
        raw = wf.readframes(wf.getnframes())
    if len(raw) < 32:
        return {"pupil_tremor": list(zeros), "torso_breath_deg": list(zeros), "expression_boosts": {}}

    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)

    hop = max(1, int(round(sr / float(max(12, fps)))))
    rms_list: List[float] = []
    f0_norm_list: List[float] = []
    lag_min = max(1, int(sr / 420.0))  # 420 Hz upper speech F0 bound
    lag_max = max(lag_min + 2, int(sr / 75.0))  # 75 Hz lower speech F0 bound

    for f_i in range(n_f):
        src_f = f_i - lead_frames
        if src_f < 0:
            rms_list.append(0.0)
            f0_norm_list.append(0.0)
            continue
        s0 = src_f * hop
        s1 = min(len(pcm), s0 + hop)
        if s0 >= len(pcm) or (s1 - s0) < 32:
            rms_list.append(0.0)
            f0_norm_list.append(0.0)
            continue
        seg = pcm[s0:s1]
        rms = float(math.sqrt(float(np.mean(seg * seg))))
        rms_list.append(rms)

        if rms > 0.025 and len(seg) > lag_max + 8:
            seg_c = seg - float(np.mean(seg))
            ac = np.correlate(seg_c, seg_c, mode="full")[len(seg_c) - 1 :]
            window = ac[lag_min : min(len(ac), lag_max)]
            if len(window) > 0 and ac[0] > 1e-6:
                best_lag = lag_min + int(np.argmax(window))
                f0_hz = sr / float(best_lag)
                f0_norm_list.append(max(0.0, min(1.0, (f0_hz - 95.0) / 220.0)))
            else:
                f0_norm_list.append(0.3)
        else:
            f0_norm_list.append(0.0)

    peak_rms = max(max(rms_list, default=0.0), 1e-4)
    norm_e = [min(1.0, r / (peak_rms * 0.88)) for r in rms_list]

    emo = (emotion or "neutral").strip().lower()
    tremor_scale = {
        "angry": 1.0,
        "climax": 1.0,
        "startled": 0.95,
        "surprised": 0.85,
        "determined": 0.72,
        "cautious": 0.55,
        "sad": 0.65,
    }.get(emo, 0.18)

    pupil_tremor: List[float] = []
    torso_breath: List[float] = []
    boost_snarl = [0.0] * n_f
    boost_shock = [0.0] * n_f
    boost_sorrow = [0.0] * n_f
    boost_grit = [0.0] * n_f

    for i in range(n_f):
        e_v = norm_e[i]
        p_v = f0_norm_list[i]
        de = max(0.0, e_v - (norm_e[i - 1] if i > 0 else 0.0))
        intensity = min(1.0, 0.65 * e_v + 0.35 * p_v + 0.40 * de)
        pupil_tremor.append(round(intensity * tremor_scale, 4))

        # Pre-speech breath expansion (`de > 0.18`) -> forward shout compression (`-3.2 deg * e_v` on loud peaks)
        if emo in ("angry", "climax", "determined"):
            torso_breath.append(round(2.4 * de - 3.0 * (e_v ** 1.4), 3))
        elif emo in ("relieved", "sad"):
            torso_breath.append(round(2.8 * (1.0 - e_v) * (1.0 if i < n_f // 2 else 0.4), 3))
        else:
            torso_breath.append(round(1.4 * de - 1.1 * e_v, 3))

        if emo in ("angry", "climax"):
            boost_snarl[i] = round(min(1.0, 0.35 + 0.65 * intensity), 3)
            boost_grit[i] = round(min(1.0, 0.30 + 0.55 * e_v), 3)
        elif emo in ("determined", "dramatic"):
            boost_grit[i] = round(min(1.0, 0.28 + 0.68 * intensity), 3)
        elif emo in ("startled", "surprised", "cautious"):
            boost_shock[i] = round(min(1.0, 0.25 + 0.72 * intensity), 3)
        elif emo in ("sad", "relieved"):
            boost_sorrow[i] = round(min(1.0, 0.30 + 0.50 * (1.0 - 0.3 * e_v)), 3)

    boosts: Dict[str, List[float]] = {}
    if any(v > 0.05 for v in boost_snarl):
        boosts["expr_angry_snarl"] = boost_snarl
    if any(v > 0.05 for v in boost_grit):
        boosts["expr_grit"] = boost_grit
    if any(v > 0.05 for v in boost_shock):
        boosts["expr_shock"] = boost_shock
    if any(v > 0.05 for v in boost_sorrow):
        boosts["expr_sorrow"] = boost_sorrow

    return {
        "pupil_tremor": pupil_tremor,
        "torso_breath_deg": torso_breath,
        "expression_boosts": boosts,
    }
