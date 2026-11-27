"""Multi-Character Neural Voice Casting, Character Acoustic DSP & Elastic Dialogue Timing Engine.

Provides reusable Studio Voice Direction infrastructure:
1. `VOICE_CAST_PROFILES`: 8 distinct Chinese/multilingual neural character voices (`edge-tts` zero-key default,
   BYOK ElevenLabs / Fish-Audio cloud providers, Windows SAPI5, and multi-formant deterministic offline fallback).
2. `apply_character_voice_dsp`: Character-specific acoustic resonators (`helmet_metallic_box` for armored knights,
   `warm_chest` for epic narrators/elders) powered by `scipy.signal`.
3. Content-addressed disk cache (`output/.tts_cache/<sha256>.wav`) so repeated or incremental builds resolve in `0ms`.
4. `align_vsdl_shots_to_dialogue`: Audio-first elastic shot duration expansion ensuring zero clipped syllables.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import math
import subprocess
import sys
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
from scipy import signal

from backend.audio.elevenlabs_studio import (
    ElevenLabsAudioStudio,
    get_elevenlabs_voice_settings,
    resolve_elevenlabs_voice_id,
)
from backend.audio.seiyuu_performance import strip_seiyuu_tags_for_subtitles
from backend.pipeline.audio_engine import extract_lip_sync_from_wav
from backend.vsdl.models import VSDLDocument, VSDLShot


@dataclass(frozen=True)
class VoiceProfile:
    profile_id: str
    edge_voice: str
    base_rate_pct: int
    base_pitch_hz: int
    fallback_f0_hz: float
    dsp_effect: str  # "none" | "helmet_metallic_box" | "warm_chest"
    description: str


VOICE_CAST_PROFILES: Dict[str, VoiceProfile] = {
    "narrator_epic": VoiceProfile(
        profile_id="narrator_epic",
        edge_voice="zh-CN-YunjianNeural",
        base_rate_pct=-5,
        base_pitch_hz=-4,
        fallback_f0_hz=112.0,
        dsp_effect="warm_chest",
        description="Deep authoritative cinema narrator",
    ),
    "knight_vanguard": VoiceProfile(
        profile_id="knight_vanguard",
        edge_voice="zh-CN-YunjianNeural",
        base_rate_pct=-4,
        base_pitch_hz=-8,
        fallback_f0_hz=98.0,
        dsp_effect="helmet_metallic_box",
        description="Heavily armored dark-iron knight with Greathelm metallic cavity resonance",
    ),
    "hero_explorer": VoiceProfile(
        profile_id="hero_explorer",
        edge_voice="zh-CN-YunxiNeural",
        base_rate_pct=2,
        base_pitch_hz=1,
        fallback_f0_hz=148.0,
        dsp_effect="none",
        description="Expressive young male adventurer protagonist",
    ),
    "ranger_female": VoiceProfile(
        profile_id="ranger_female",
        edge_voice="zh-CN-XiaoxiaoNeural",
        base_rate_pct=2,
        base_pitch_hz=2,
        fallback_f0_hz=224.0,
        dsp_effect="none",
        description="Crisp decisive female ranger / archer",
    ),
    "scholar_mage": VoiceProfile(
        profile_id="scholar_mage",
        edge_voice="zh-CN-YunyangNeural",
        base_rate_pct=-3,
        base_pitch_hz=-2,
        fallback_f0_hz=132.0,
        dsp_effect="warm_chest",
        description="Calm composed arcane scholar",
    ),
    "blacksmith_heavy": VoiceProfile(
        profile_id="blacksmith_heavy",
        edge_voice="zh-CN-YunzeNeural",
        base_rate_pct=-4,
        base_pitch_hz=-6,
        fallback_f0_hz=106.0,
        dsp_effect="warm_chest",
        description="Gruff weathered master blacksmith",
    ),
    "sentinel_guard": VoiceProfile(
        profile_id="sentinel_guard",
        edge_voice="zh-CN-YunjianNeural",
        base_rate_pct=-2,
        base_pitch_hz=-5,
        fallback_f0_hz=116.0,
        dsp_effect="helmet_metallic_box",
        description="Stern armored citadel sentinel",
    ),
    "companion_bright": VoiceProfile(
        profile_id="companion_bright",
        edge_voice="zh-CN-XiaoyiNeural",
        base_rate_pct=4,
        base_pitch_hz=4,
        fallback_f0_hz=246.0,
        dsp_effect="none",
        description="Lively agile young companion",
    ),
}

# Legacy alias map from ContinuityLedger `voice_preset` strings
_VOICE_ALIAS_MAP: Dict[str, str] = {
    "hero_male": "hero_explorer",
    "hero_young": "hero_explorer",
    "scholar_calm": "scholar_mage",
    "guard_deep": "sentinel_guard",
    "knight": "knight_vanguard",
    "narrator": "narrator_epic",
    "warlord_deep": "narrator_epic",
    "veteran_elder": "blacksmith_heavy",
}

EMOTION_PROSODY_DELTAS: Dict[str, Tuple[int, int]] = {
    "neutral": (0, 0),
    "calm": (-4, -2),
    "determined": (2, -2),
    "cautious": (-6, -2),
    "whisper": (-8, -4),
    "startled": (10, 7),
    "surprised": (9, 6),
    "climax": (6, 3),
    "angry": (9, -3),
    "sad": (-9, -5),
}


def resolve_voice_profile(
    speaker: str,
    voice_id: Optional[str] = None,
    asset_id: str = "",
    tags: Sequence[str] = (),
) -> VoiceProfile:
    """Deterministically assign a distinct character VoiceProfile from explicit voice_id, speaker, or asset."""
    if voice_id:
        vid = _VOICE_ALIAS_MAP.get(voice_id.strip(), voice_id.strip())
        if vid in VOICE_CAST_PROFILES:
            return VOICE_CAST_PROFILES[vid]

    spk = (speaker or "").strip()
    spk_low = spk.lower()
    aid_low = (asset_id or "").lower()
    tag_set = {str(t).lower() for t in tags}

    if spk in ("旁白", "Narrator", "narrator", "画外音"):
        return VOICE_CAST_PROFILES["narrator_epic"]
    if (
        any(k in spk for k in ("黑铁", "守誓", "骑士", "重甲"))
        or "knight" in spk_low
        or "knight" in aid_low
        or "armor" in tag_set
    ):
        return VOICE_CAST_PROFILES["knight_vanguard"]
    if any(k in spk for k in ("守卫", "卫兵", "哨兵")) or "sentinel" in aid_low or "guard" in spk_low:
        return VOICE_CAST_PROFILES["sentinel_guard"]
    if any(k in spk for k in ("女", "游侠", "弓手")) or any(k in aid_low for k in ("girl", "ranger", "female")):
        return VOICE_CAST_PROFILES["ranger_female"]
    if any(k in spk for k in ("学者", "法师", "智者")) or any(k in aid_low for k in ("scholar", "mage")):
        return VOICE_CAST_PROFILES["scholar_mage"]
    if any(k in spk for k in ("铁匠", "长老")) or "blacksmith" in aid_low:
        return VOICE_CAST_PROFILES["blacksmith_heavy"]
    if any(k in spk for k in ("伙伴", "精灵", "妹妹")):
        return VOICE_CAST_PROFILES["companion_bright"]
    return VOICE_CAST_PROFILES["hero_explorer"]


def apply_character_voice_dsp(
    samples: np.ndarray,
    sr: int,
    dsp_effect: str,
    emotion: str = "neutral",
) -> np.ndarray:
    """Apply subtle, cinema-intelligible character acoustic filtering (`helmet_metallic_box` / `warm_chest`)."""
    if len(samples) < 64:
        return samples

    x = samples.astype(np.float64)
    nyq = 0.5 * float(sr)

    if dsp_effect == "helmet_metallic_box":
        # 1. Visor mid-cavity band emphasis (`260 Hz .. 3200 Hz`)
        lo = max(0.01, min(0.95, 260.0 / nyq))
        hi = max(lo + 0.05, min(0.96, 3200.0 / nyq))
        sos_bp = signal.butter(2, [lo, hi], btype="bandpass", output="sos")
        visor_band = signal.sosfilt(sos_bp, x)

        # 2. Short 11.5ms & 17.3ms forged-iron helm early reflections (metallic resonance without muddiness)
        d1 = max(1, int(round(0.0115 * sr)))
        d2 = max(1, int(round(0.0173 * sr)))
        comb = np.copy(visor_band)
        if d1 < len(comb):
            comb[d1:] += 0.24 * visor_band[:-d1]
        if d2 < len(comb):
            comb[d2:] -= 0.15 * visor_band[:-d2]

        # Blend 58% metallic helm cavity + 42% full-spectrum clarity for 100% crisp diction
        y = 0.42 * x + 0.58 * np.tanh(comb * 1.35)
    elif dsp_effect == "warm_chest":
        # Subtle low-mid chest warmth (`< 240 Hz` +3.5 dB) + clean vocal presence
        lo_c = max(0.01, min(0.90, 240.0 / nyq))
        sos_lp = signal.butter(2, lo_c, btype="lowpass", output="sos")
        chest = signal.sosfilt(sos_lp, x)
        y = x + 0.38 * chest
    else:
        y = x

    if emotion == "whisper":
        hi_w = max(0.05, min(0.92, 420.0 / nyq))
        sos_hp = signal.butter(2, hi_w, btype="highpass", output="sos")
        y = signal.sosfilt(sos_hp, y) * 0.78
    elif emotion in ("climax", "determined", "angry"):
        y = np.tanh(y * 1.22)

    peak = float(np.max(np.abs(y)))
    if peak > 1e-5:
        y = (y / peak) * 0.88
    return y.astype(np.float32)


def _synthesize_voiced_formant_offline(
    text: str,
    f0_hz: float,
    rate_scale: float,
    sr: int = 24000,
) -> np.ndarray:
    """Multi-formant character-pitched offline speech cadence synthesizer (distinct f0 per character!)."""
    chars = [c for c in text.strip() if c.strip() and c not in "，。！？、；：“”‘’…,.!?;:\"'"]
    if not chars:
        chars = ["嗯"]

    lead = np.zeros(int(0.06 * sr), dtype=np.float32)
    segments: List[np.ndarray] = [lead]
    syl_base = max(0.11, min(0.24, 0.165 / max(0.65, rate_scale)))

    for idx, ch in enumerate(chars):
        code = ord(ch)
        dur = syl_base * (0.88 + 0.26 * ((code % 5) / 4.0))
        n = max(64, int(round(dur * sr)))
        t = np.arange(n, dtype=np.float64) / float(sr)
        # Natural Mandarin tone contour per character hash (tones 1..4)
        tone = code % 4
        if tone == 0:
            f_curve = f0_hz * np.ones_like(t) * 1.08
        elif tone == 1:
            f_curve = f0_hz * (0.92 + 0.24 * (t / max(1e-4, dur)))
        elif tone == 2:
            u = t / max(1e-4, dur)
            f_curve = f0_hz * (0.95 - 0.14 * np.sin(np.pi * u) + 0.12 * u)
        else:
            f_curve = f0_hz * (1.18 - 0.34 * (t / max(1e-4, dur)))

        phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sr)
        glottal = (
            0.52 * np.sin(phase)
            + 0.28 * np.sin(2.0 * phase + 0.3)
            + 0.14 * np.sin(3.0 * phase + 0.7)
            + 0.06 * np.sin(5.0 * phase)
        )
        env = (np.sin(np.pi * (np.arange(n) / float(max(1, n - 1)))) ** 0.58).astype(np.float64)
        segments.append((glottal * env * 0.75).astype(np.float32))
        gap_s = 0.09 if idx % 5 == 4 else 0.025
        segments.append(np.zeros(int(gap_s * sr), dtype=np.float32))

    segments.append(np.zeros(int(0.08 * sr), dtype=np.float32))
    return np.concatenate(segments)


def _run_coro_sync(coro: Any) -> Any:
    """Safely execute an async coroutine even when called inside a running FastAPI/pytest event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    box: Dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["res"] = asyncio.run(coro)
        except Exception as exc:  # pragma: no cover - propagated below
            box["err"] = exc

    th = threading.Thread(target=_runner, daemon=True)
    th.start()
    th.join(timeout=35.0)
    if "err" in box:
        raise box["err"]
    return box.get("res")


class VoiceCastingDirector:
    """Reusable Multi-Provider Neural TTS & Character Acoustic Filter Engine with SHA-256 Disk Caching."""

    SAMPLE_RATE = 24000

    def __init__(
        self,
        project_root: Path,
        ffmpeg_exe: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        tts_config: Optional[Any] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.ffmpeg_exe = ffmpeg_exe or (self.project_root / "runtime" / "ffmpeg" / "ffmpeg.exe")
        self.cache_dir = (cache_dir or (self.project_root / "output" / ".tts_cache")).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tts_config = tts_config

    def _read_wav_mono_24k(self, wav_path: Path) -> Tuple[np.ndarray, int]:
        with wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if nch > 1:
            arr = arr.reshape(-1, nch).mean(axis=1)
        if sr != self.SAMPLE_RATE and len(arr) > 8:
            g = math.gcd(sr, self.SAMPLE_RATE)
            arr = signal.resample_poly(arr, self.SAMPLE_RATE // g, sr // g).astype(np.float32)
        return arr, self.SAMPLE_RATE

    def _write_wav_mono_24k(self, wav_path: Path, samples_f32: np.ndarray) -> Path:
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.clip(samples_f32 * 32767.0, -32767.0, 32767.0).astype("<i2")
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())
        return wav_path

    def _decode_mp3_to_wav(self, src_mp3: Path, dst_wav: Path) -> bool:
        if not self.ffmpeg_exe.is_file():
            return False
        proc = subprocess.run(
            [
                str(self.ffmpeg_exe),
                "-y",
                "-i",
                str(src_mp3),
                "-ac",
                "1",
                "-ar",
                str(self.SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(dst_wav),
            ],
            capture_output=True,
            timeout=25,
            check=False,
        )
        return proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 128

    def synthesize_line(
        self,
        text: str,
        speaker: str,
        out_wav: Path,
        emotion: str = "neutral",
        voice_id: Optional[str] = None,
        asset_id: str = "",
        tags: Sequence[str] = (),
        force_offline: bool = False,
        is_preview_draft: bool = False,
    ) -> Tuple[Path, VoiceProfile, float]:
        """Synthesize character voiceover with neural voice selection, prosody, character DSP & SHA-256 cache."""
        clean_text = text.strip()
        plain_text = strip_seiyuu_tags_for_subtitles(clean_text) or clean_text
        emo = (emotion or "neutral").strip().lower()
        profile = resolve_voice_profile(speaker=speaker, voice_id=voice_id, asset_id=asset_id, tags=tags)
        d_rate, d_pitch = EMOTION_PROSODY_DELTAS.get(emo, (0, 0))
        eff_rate = max(-35, min(40, profile.base_rate_pct + d_rate))
        eff_pitch = max(-25, min(25, profile.base_pitch_hz + d_pitch))

        provider = getattr(self.tts_config, "provider", "edge_tts") if self.tts_config else "edge_tts"
        has_el_key = bool(getattr(self.tts_config, "elevenlabs_api_key", "")) if self.tts_config else False
        draft_free = bool(getattr(self.tts_config, "draft_free_tts", True)) if self.tts_config else True
        use_elevenlabs = bool(provider == "elevenlabs" and has_el_key and not (is_preview_draft and draft_free))
        el_voice_id = resolve_elevenlabs_voice_id(profile.profile_id, voice_id, self.tts_config) if use_elevenlabs else ""
        el_model_id = str(getattr(self.tts_config, "elevenlabs_model_id", "eleven_multilingual_v2") or "eleven_multilingual_v2")

        # Check if Cinema Audio v2 native Chinese engine (`seed-audio-1.0` / `seed-tts-2.0`) is configured on disk
        volc_live_token = ""
        volc_live_appid = ""
        is_cjk_line = sum(1 for c in plain_text if "\u4e00" <= c <= "\u9fff") >= 2
        if is_cjk_line and not force_offline and not (is_preview_draft and draft_free):
            try:
                from backend.config import load_config as _load_cfg

                _lcfg = _load_cfg(root=self.project_root)
                # Only auto-route when caller did not inject a synthetic unit-test TTSConfig key
                if not has_el_key or getattr(self.tts_config, "elevenlabs_api_key", "") == _lcfg.tts.elevenlabs_api_key:
                    if _lcfg.audio_v2.enabled and _lcfg.audio_v2.volcengine_access_token:
                        volc_live_token = _lcfg.audio_v2.volcengine_access_token
                        volc_live_appid = _lcfg.audio_v2.volcengine_app_id
            except Exception:
                volc_live_token = ""

        if volc_live_token:
            provider_sig = f"volc_seed_audio:{profile.profile_id}:{hashlib.md5(volc_live_token.encode('utf-8')).hexdigest()[:8]}"
        elif use_elevenlabs:
            provider_sig = f"el:{el_voice_id}:{el_model_id}"
        else:
            provider_sig = f"{provider}:{profile.edge_voice}"
        cache_key = hashlib.sha256(
            f"v3|{provider_sig}|{profile.profile_id}|{eff_rate}|{eff_pitch}|{profile.dsp_effect}|{emo}|{'off' if force_offline else 'net'}|{clean_text}".encode(
                "utf-8"
            )
        ).hexdigest()[:28]
        cached_wav = self.cache_dir / f"{cache_key}.wav"
        if cached_wav.is_file() and cached_wav.stat().st_size > 256:
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            if out_wav.resolve() != cached_wav.resolve():
                out_wav.write_bytes(cached_wav.read_bytes())
            with wave.open(str(cached_wav), "rb") as wf:
                dur = wf.getnframes() / float(max(1, wf.getframerate()))
            return out_wav, profile, dur

        raw_samples: Optional[np.ndarray] = None
        tmp_mp3 = self.cache_dir / f"tmp_{cache_key}.mp3"
        tmp_raw_wav = self.cache_dir / f"tmp_{cache_key}_raw.wav"

        # Tier 1: Cloud BYOK (Cinema Audio v2 Native Chinese Seed-Audio / ElevenLabs / Fish-Audio) or Free `edge-tts`
        if not force_offline:
            try:
                if volc_live_token:
                    from types import SimpleNamespace
                    from backend.audio_v2.acting_director import build_scene_acting_plan
                    from backend.audio_v2.providers import VolcengineSeedTTSProvider

                    _shot_stub = SimpleNamespace(
                        id="shot_live",
                        scene_id="scene_live",
                        dialogue=SimpleNamespace(speaker=speaker, text=plain_text, emotion=emo, speaker_instance_id=None),
                        characters=[SimpleNamespace(instance_id="actor", asset=asset_id)] if asset_id else [],
                    )
                    _beat = build_scene_acting_plan([_shot_stub], language="zh")["shot_live"]
                    _vp = VolcengineSeedTTSProvider(app_id=volc_live_appid, access_token=volc_live_token)
                    mp3_bytes, _ = _vp.synthesize(_beat)
                    tmp_mp3.write_bytes(mp3_bytes)
                elif use_elevenlabs:
                    el_studio = ElevenLabsAudioStudio(
                        project_root=self.project_root,
                        api_key=str(getattr(self.tts_config, "elevenlabs_api_key", "")),
                        ffmpeg_exe=self.ffmpeg_exe,
                    )
                    mp3_bytes = el_studio.synthesize_speech_bytes(
                        text=clean_text,
                        voice_id=el_voice_id,
                        emotion=emo,
                        model_id=el_model_id,
                        speaker=speaker,
                    )
                    tmp_mp3.write_bytes(mp3_bytes)
                elif provider == "fish_audio" and getattr(self.tts_config, "fish_audio_api_key", ""):
                    resp = httpx.post(
                        "https://api.fish.audio/v1/tts",
                        headers={"Authorization": f"Bearer {self.tts_config.fish_audio_api_key}"},
                        json={"text": plain_text, "format": "mp3"},
                        timeout=25.0,
                    )
                    resp.raise_for_status()
                    tmp_mp3.write_bytes(resp.content)
                else:
                    import edge_tts  # type: ignore[import-not-found]

                    rate_str = f"{eff_rate:+d}%"
                    pitch_str = f"{eff_pitch:+d}Hz"

                    async def _fetch_edge() -> bytes:
                        comm = edge_tts.Communicate(
                            text=plain_text,
                            voice=profile.edge_voice,
                            rate=rate_str,
                            pitch=pitch_str,
                        )
                        chunks: List[bytes] = []
                        async for ch_item in comm.stream():
                            if ch_item.get("type") == "audio":
                                chunks.append(ch_item["data"])
                        if not chunks:
                            raise RuntimeError("Empty edge-tts stream")
                        return b"".join(chunks)

                    mp3_bytes = _run_coro_sync(_fetch_edge())
                    tmp_mp3.write_bytes(mp3_bytes)

                if tmp_mp3.is_file() and self._decode_mp3_to_wav(tmp_mp3, tmp_raw_wav):
                    raw_samples, _ = self._read_wav_mono_24k(tmp_raw_wav)
            except Exception:
                raw_samples = None
            finally:
                tmp_mp3.unlink(missing_ok=True)
                tmp_raw_wav.unlink(missing_ok=True)

        # Tier 2: Windows Local SAPI5 with Character Pitch Resampling (when offline & not force_offline)
        if raw_samples is None and not force_offline and sys.platform == "win32":
            try:
                safe_txt = plain_text.replace("'", "''")
                safe_out = str(tmp_raw_wav.resolve()).replace("'", "''")
                sapi_rate = max(-3, min(3, int(round(eff_rate / 8.0))))
                ps_code = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$zh = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1; "
                    "if ($zh) { $s.SelectVoice($zh.VoiceInfo.Name); "
                    f"$s.Rate = {sapi_rate}; $s.SetOutputToWaveFile('{safe_out}'); $s.Speak('{safe_txt}'); $s.Dispose(); exit 0 }} else {{ exit 2 }}"
                )
                enc = base64.b64encode(ps_code.encode("utf-16le")).decode("ascii")
                s_res = subprocess.run(
                    ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
                if s_res.returncode == 0 and tmp_raw_wav.is_file() and tmp_raw_wav.stat().st_size > 512:
                    sapi_arr, _ = self._read_wav_mono_24k(tmp_raw_wav)
                    # Shift pitch slightly by profile so male/knight voices sound noticeably deeper than female!
                    semi_shift = (profile.fallback_f0_hz - 175.0) / 18.0
                    p_ratio = 2.0 ** (max(-4.5, min(3.5, semi_shift)) / 12.0)
                    if abs(p_ratio - 1.0) > 0.03 and len(sapi_arr) > 64:
                        new_len = max(32, int(round(len(sapi_arr) / p_ratio)))
                        x_old = np.linspace(0.0, 1.0, len(sapi_arr))
                        x_new = np.linspace(0.0, 1.0, new_len)
                        sapi_arr = np.interp(x_new, x_old, sapi_arr).astype(np.float32)
                    raw_samples = sapi_arr
            except Exception:
                raw_samples = None
            finally:
                tmp_raw_wav.unlink(missing_ok=True)

        # Tier 3: Deterministic Multi-Formant Character-Pitched Offline Synthesizer
        if raw_samples is None or len(raw_samples) < 64:
            rate_scale = 1.0 + eff_rate / 100.0
            raw_samples = _synthesize_voiced_formant_offline(
                clean_text,
                f0_hz=profile.fallback_f0_hz,
                rate_scale=rate_scale,
                sr=self.SAMPLE_RATE,
            )

        processed = apply_character_voice_dsp(raw_samples, self.SAMPLE_RATE, profile.dsp_effect, emotion=emo)
        self._write_wav_mono_24k(cached_wav, processed)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        if out_wav.resolve() != cached_wav.resolve():
            out_wav.write_bytes(cached_wav.read_bytes())
        dur_sec = len(processed) / float(self.SAMPLE_RATE)
        return out_wav, profile, dur_sec


def extract_expressive_lip_and_brow_curves(
    wav_path: Path,
    fps: int,
    total_duration_sec: float,
    lead_offset_frames: int = 5,
) -> Tuple[List[float], List[int], float]:
    """Extract frame-aligned jaw lip-sync curve (padded by `lead_offset_frames`) + speech accent peak frames."""
    raw_amps, actual_dur = extract_lip_sync_from_wav(wav_path, fps=fps, total_duration_sec=total_duration_sec)
    total_frames = max(1, int(round(total_duration_sec * fps)))
    padded = ([0.0] * max(0, lead_offset_frames)) + list(raw_amps)
    if len(padded) < total_frames:
        padded.extend([0.0] * (total_frames - len(padded)))
    else:
        padded = padded[:total_frames]

    # Detect up to 3 syllabic energy peaks (`> 0.62`) spaced >= 10 frames apart for natural brow/head accents
    accent_frames: List[int] = []
    for f_i in range(2, len(padded) - 2):
        v = padded[f_i]
        if v >= 0.62 and v >= padded[f_i - 1] and v >= padded[f_i + 1]:
            if not accent_frames or (f_i - accent_frames[-1]) >= 10:
                accent_frames.append(f_i + 1)
            if len(accent_frames) >= 3:
                break
    return padded, accent_frames, actual_dur


def align_vsdl_shots_to_dialogue(
    doc: VSDLDocument,
    director: VoiceCastingDirector,
    pad_lead_sec: float = 0.21,
    pad_tail_sec: float = 0.36,
    force_offline: bool = False,
) -> VSDLDocument:
    """Audio-First Elastic Shot Timing: expand any spoken shot shorter than its synthesized voiceover + breath!

    Preserves 100% shot contiguity, scales/shifts local & global character actions, keyframes, events,
    scene `frame_range`s, and `film.duration_frames`.
    """
    raw = doc.model_dump(mode="json")
    fps = int(raw["film"]["fps"])
    asset_map = {a["id"]: a["uri"].split("/")[-1].split("@")[0] for a in raw.get("assets", [])}

    tmp_dir = director.cache_dir / "align_probe"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Track old -> new shot boundaries so `scenes[].frame_range` update cleanly
    old_to_new_end: Dict[int, int] = {0: 0}
    cursor = 0

    for idx, shot in enumerate(raw["shots"]):
        old_s, old_e = int(shot["range"][0]), int(shot["range"][1])
        old_len = max(1, old_e - old_s)
        new_len = old_len

        dlg = shot.get("dialogue")
        if dlg and str(dlg.get("text") or "").strip():
            spk = str(dlg["speaker"])
            chars = shot.get("characters") or []
            spk_asset_id = ""
            if chars:
                spk_asset_id = asset_map.get(chars[0]["asset"], "")
            _, _, speech_dur = director.synthesize_line(
                text=str(dlg["text"]),
                speaker=spk,
                out_wav=tmp_dir / f"probe_{idx:04d}.wav",
                emotion=str(dlg.get("emotion") or "neutral"),
                voice_id=dlg.get("voice_id"),
                asset_id=spk_asset_id,
                force_offline=force_offline,
            )
            needed_frames = int(math.ceil((pad_lead_sec + speech_dur + pad_tail_sec) * fps))
            if needed_frames > old_len:
                new_len = min(720, needed_frames)

        new_s = cursor
        new_e = cursor + new_len
        shot["range"] = [new_s, new_e]
        old_to_new_end[old_e] = new_e

        # Update character actions & keyframes (whether authored in local `[0..old_len]` or global `[old_s..old_e]`)
        for ch in shot.get("characters") or []:
            for act in ch.get("actions") or []:
                as0, ae0 = int(act["range"][0]), int(act["range"][1])
                if as0 >= old_s and ae0 <= old_e and old_s > 0:
                    loc_as, loc_ae = as0 - old_s, ae0 - old_s
                else:
                    loc_as, loc_ae = as0, ae0
                # Stretch full-shot base action clips (`ae == old_len`) to cover the expanded spoken shot!
                if loc_ae >= old_len - 1 and new_len > old_len:
                    loc_ae = new_len
                act["range"] = [max(0, min(new_len - 1, loc_as)), max(1, min(new_len, loc_ae))]

            for kf in ch.get("keyframes") or []:
                kf_f = int(kf["frame"])
                if kf_f >= old_s and old_s > 0:
                    kf_f = kf_f - old_s
                kf["frame"] = max(0, min(new_len - 1, kf_f))

        for ev in shot.get("events") or []:
            ef = int(ev["frame"])
            loc_ef = (ef - old_s) if (ef >= old_s and old_s > 0) else ef
            ev["frame"] = max(0, min(new_len - 1, loc_ef))
            if ev.get("end_frame") is not None:
                ee = int(ev["end_frame"])
                loc_ee = (ee - old_s) if (ee >= old_s and old_s > 0) else ee
                if loc_ee >= old_len - 1 and new_len > old_len and ev.get("kind") == "fade_out":
                    loc_ee = new_len
                    ev["frame"] = max(0, new_len - (old_len - loc_ef))
                ev["end_frame"] = max(ev["frame"] + 1, min(new_len, loc_ee))

        cursor = new_e

    raw["film"]["duration_frames"] = cursor
    for sc in raw.get("scenes") or []:
        sr0, sr1 = int(sc["frame_range"][0]), int(sc["frame_range"][1])
        sc["frame_range"] = [old_to_new_end.get(sr0, sr0), old_to_new_end.get(sr1, cursor)]

    return VSDLDocument.model_validate(raw)
