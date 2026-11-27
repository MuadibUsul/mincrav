"""ElevenLabs Full-Stack Cinema Audio Integration (Multi-Voice Emotional TTS, Text-to-SFX & AI Music).

Covers all three audio pillars via official `api.elevenlabs.io/v1` REST endpoints:
1. Dramatic Multi-Character TTS (`POST /v1/text-to-speech/{voice_id}`) with per-character voice casting
   (`DEFAULT_ELEVENLABS_VOICE_MAP` + custom user overrides) and per-emotion `stability` / `style` tuning.
2. Custom Cinema Sound Effects & Looping Ambience (`POST /v1/sound-generation`) decoded to `48kHz` stereo
   WAV into `assets/sfx/` with permanent SHA-256 content-addressed caching (`output/.elevenlabs_cache/`).
3. Original Commercial-Safe Instrumental Film Score (`POST /v1/music`) decoded to `48kHz` stereo WAV into
   `assets/bgm/` with permanent SHA-256 caching, ready for `-14.0 LUFS` master bus & sidechain ducking.
4. Account Voice Catalog & Quota Inspector (`GET /v1/voices`, `GET /v1/user/subscription`).
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

from backend.config import PROJECT_ROOT

_SAFE_FILE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")

# Out-of-the-box ElevenLabs premade character voices (works immediately on any ElevenLabs account!)
DEFAULT_ELEVENLABS_VOICE_MAP: Dict[str, str] = {
    "narrator_epic": "nPczCjzI2devNBz1zQrb",     # Brian: deep resonant authoritative narrator / HIM
    "warlord_deep": "pNInz6obpgDQGcFmaJgB",      # Adam: dominant firm ominous entity / Herobrine
    "knight_vanguard": "SOYHLrjzK2X1ezoPC6cr",   # Harry: fierce warrior / armored knight
    "hero_explorer": "TX3LPaxmHKxFdv7VOQHJ",     # Liam: energetic young male adventurer
    "hero_young": "TX3LPaxmHKxFdv7VOQHJ",        # Liam: young miner Steve
    "ranger_female": "pFZP5JQG7iQjIQuC4Bku",     # Lily: confident velvety actress / ranger
    "scholar_mage": "onwK4e9ZLuTAKqWW03F9",      # Daniel: articulate composed arcane scholar
    "blacksmith_heavy": "pqHfZKP75CvOlQylNhV4",  # Bill: wise mature weathered elder / veteran hunter
    "sentinel_guard": "N2lVS1w4EtoT3dr4eOWO",    # Callum: husky stern citadel sentinel
    "companion_bright": "EXAVITQu4vr4xnSDxMaL",  # Sarah: bright confident young companion
}

# Maps VSDL shot `emotion` -> ElevenLabs `voice_settings` (`stability`, `similarity_boost`, `style`)
EMOTION_ELEVENLABS_SETTINGS: Dict[str, Dict[str, Any]] = {
    "neutral": {"stability": 0.52, "similarity_boost": 0.78, "style": 0.15, "use_speaker_boost": True},
    "calm": {"stability": 0.68, "similarity_boost": 0.80, "style": 0.10, "use_speaker_boost": True},
    "relieved": {"stability": 0.60, "similarity_boost": 0.80, "style": 0.22, "use_speaker_boost": True},
    "smirk": {"stability": 0.48, "similarity_boost": 0.78, "style": 0.36, "use_speaker_boost": True},
    "cold": {"stability": 0.72, "similarity_boost": 0.85, "style": 0.24, "use_speaker_boost": True},
    "solemn": {"stability": 0.66, "similarity_boost": 0.84, "style": 0.34, "use_speaker_boost": True},
    "mysterious": {"stability": 0.64, "similarity_boost": 0.82, "style": 0.36, "use_speaker_boost": True},
    "serious": {"stability": 0.56, "similarity_boost": 0.80, "style": 0.28, "use_speaker_boost": True},
    "determined": {"stability": 0.42, "similarity_boost": 0.80, "style": 0.52, "use_speaker_boost": True},
    "dramatic": {"stability": 0.36, "similarity_boost": 0.78, "style": 0.58, "use_speaker_boost": True},
    "cautious": {"stability": 0.58, "similarity_boost": 0.76, "style": 0.25, "use_speaker_boost": True},
    "whisper": {"stability": 0.62, "similarity_boost": 0.74, "style": 0.32, "use_speaker_boost": False},
    "startled": {"stability": 0.30, "similarity_boost": 0.75, "style": 0.64, "use_speaker_boost": True},
    "surprised": {"stability": 0.32, "similarity_boost": 0.75, "style": 0.58, "use_speaker_boost": True},
    "climax": {"stability": 0.28, "similarity_boost": 0.82, "style": 0.72, "use_speaker_boost": True},
    "angry": {"stability": 0.28, "similarity_boost": 0.80, "style": 0.68, "use_speaker_boost": True},
    "sad": {"stability": 0.58, "similarity_boost": 0.78, "style": 0.38, "use_speaker_boost": True},
}


def resolve_elevenlabs_voice_id(
    profile_id: str,
    explicit_voice_id: Optional[str] = None,
    tts_config: Optional[Any] = None,
) -> str:
    """Resolve the exact ElevenLabs `voice_id` for a character profile with full override priority."""
    # 1. Explicit raw ElevenLabs voice_id passed on the VSDL dialogue line (e.g. `JBFqnCBsd6RMkjVDRZzb`)
    if explicit_voice_id:
        ev = explicit_voice_id.strip()
        if ev not in DEFAULT_ELEVENLABS_VOICE_MAP and len(ev) >= 15 and " " not in ev:
            return ev

    # 2. Per-character custom mapping configured by user in `tts.elevenlabs_voice_map`
    if tts_config is not None:
        vmap = getattr(tts_config, "elevenlabs_voice_map", None) or {}
        if isinstance(vmap, dict) and vmap.get(profile_id):
            return str(vmap[profile_id]).strip()

    # 3. Default dramatic multi-character casting table (unless user forced a single global override)
    if profile_id in DEFAULT_ELEVENLABS_VOICE_MAP:
        return DEFAULT_ELEVENLABS_VOICE_MAP[profile_id]

    if tts_config is not None and getattr(tts_config, "elevenlabs_voice_id", ""):
        return str(tts_config.elevenlabs_voice_id).strip()

    return DEFAULT_ELEVENLABS_VOICE_MAP["hero_explorer"]


def get_elevenlabs_voice_settings(emotion: str = "neutral") -> Dict[str, Any]:
    emo = (emotion or "neutral").strip().lower()
    return dict(EMOTION_ELEVENLABS_SETTINGS.get(emo, EMOTION_ELEVENLABS_SETTINGS["neutral"]))


class ElevenLabsAudioStudio:
    """Unified ElevenLabs API client with permanent SHA-256 disk caching & 48kHz stereo WAV conversion."""

    BASE_URL = "https://api.elevenlabs.io/v1"

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        api_key: str = "",
        ffmpeg_exe: Optional[Path] = None,
        http_post: Optional[Callable[..., httpx.Response]] = None,
        http_get: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.api_key = (api_key or "").strip()
        self.ffmpeg_exe = ffmpeg_exe or (self.project_root / "runtime" / "ffmpeg" / "ffmpeg.exe")
        self.cache_dir = self.project_root / "output" / ".elevenlabs_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._post = http_post or httpx.post
        self._get = http_get or httpx.get

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _require_key(self) -> str:
        if not self.api_key:
            raise ValueError("尚未配置 ElevenLabs API 密钥（请在「系统设置 → 02 · 角色配音与 ElevenLabs 音频中心」填写保存）")
        return self.api_key

    def _decode_audio_to_wav48k(self, audio_bytes: bytes, dst_wav: Path, channels: int = 2, sample_rate: int = 48000) -> Path:
        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        # If mock/WAV bytes were returned directly (`RIFF....WAVE`), inspect or transcode via FFmpeg
        tmp_in = self.cache_dir / f"_tmp_decode_{hashlib.md5(audio_bytes[:256]).hexdigest()[:12]}.bin"
        tmp_in.write_bytes(audio_bytes)
        try:
            if self.ffmpeg_exe.is_file():
                proc = subprocess.run(
                    [
                        str(self.ffmpeg_exe),
                        "-y",
                        "-i",
                        str(tmp_in),
                        "-ac",
                        str(channels),
                        "-ar",
                        str(sample_rate),
                        "-c:a",
                        "pcm_s16le",
                        str(dst_wav),
                    ],
                    capture_output=True,
                    timeout=45,
                    check=False,
                )
                if proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 256:
                    return dst_wav
            if audio_bytes.startswith(b"RIFF"):
                dst_wav.write_bytes(audio_bytes)
                return dst_wav
            raise RuntimeError("Failed to decode ElevenLabs audio stream to PCM WAV")
        finally:
            tmp_in.unlink(missing_ok=True)

    def fetch_voices_and_quota(self) -> Dict[str, Any]:
        """Fetch account voice library (`/v1/voices`) and subscription character quota (`/v1/user/subscription`)."""
        key = self._require_key()
        headers = {"xi-api-key": key, "Accept": "application/json"}

        voices_resp = self._get(f"{self.BASE_URL}/voices", headers=headers, timeout=15.0)
        voices_resp.raise_for_status()
        raw_voices = voices_resp.json().get("voices") or []
        voices_clean: List[Dict[str, Any]] = [
            {
                "voice_id": str(v.get("voice_id", "")),
                "name": str(v.get("name", "")),
                "category": str(v.get("category", "premade")),
                "labels": v.get("labels") or {},
                "preview_url": v.get("preview_url") or "",
            }
            for v in raw_voices
            if v.get("voice_id")
        ]

        quota: Dict[str, Any] = {}
        try:
            sub_resp = self._get(f"{self.BASE_URL}/user/subscription", headers=headers, timeout=10.0)
            if sub_resp.status_code == 200:
                sd = sub_resp.json()
                quota = {
                    "tier": sd.get("tier", "unknown"),
                    "character_count": int(sd.get("character_count", 0)),
                    "character_limit": int(sd.get("character_limit", 0)),
                    "remaining_characters": max(0, int(sd.get("character_limit", 0)) - int(sd.get("character_count", 0))),
                }
        except Exception:
            quota = {}

        return {
            "voices": voices_clean,
            "count": len(voices_clean),
            "subscription": quota,
            "default_role_map": DEFAULT_ELEVENLABS_VOICE_MAP,
        }

    def synthesize_speech_bytes(
        self,
        text: str,
        voice_id: str,
        emotion: str = "neutral",
        model_id: str = "eleven_v3",
        speaker: str = "",
    ) -> bytes:
        """Synthesize expressive character dialogue via `POST /v1/text-to-speech/{voice_id}` (`eleven_v3` Seiyuu acting)."""
        from backend.audio.seiyuu_performance import (
            ELEVEN_V3_EMOTION_SETTINGS,
            compile_seiyuu_emotional_script,
            strip_seiyuu_tags_for_subtitles,
        )

        key = self._require_key()
        eff_model = (model_id or "eleven_v3").strip()
        emo = (emotion or "neutral").strip().lower()
        if eff_model.startswith(("eleven_v3", "eleven_v4")):
            perf_text = compile_seiyuu_emotional_script(text, emotion=emo, speaker=speaker)
            v_settings = dict(ELEVEN_V3_EMOTION_SETTINGS.get(emo, ELEVEN_V3_EMOTION_SETTINGS["neutral"]))
        else:
            perf_text = strip_seiyuu_tags_for_subtitles(text)
            v_settings = get_elevenlabs_voice_settings(emo)

        resp = self._post(
            f"{self.BASE_URL}/text-to-speech/{voice_id}",
            headers={"xi-api-key": key, "Accept": "audio/mpeg"},
            json={
                "text": perf_text,
                "model_id": eff_model,
                "voice_settings": v_settings,
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        return resp.content

    def generate_sound_effect(
        self,
        sfx_id: str,
        prompt: str,
        duration_seconds: Optional[float] = None,
        prompt_influence: float = 0.45,
        loop: bool = False,
        model_id: str = "eleven_text_to_sound_v2",
    ) -> Dict[str, Any]:
        """Generate or retrieve cached 48kHz stereo SFX WAV (`POST /v1/sound-generation` -> `assets/sfx/<sfx_id>.wav`)."""
        clean_id = sfx_id[:-4] if sfx_id.lower().endswith(".wav") else sfx_id
        if not _SAFE_FILE_ID_RE.match(clean_id):
            raise ValueError(f"Invalid sfx_id: {sfx_id!r}")
        clean_prompt = prompt.strip()
        if len(clean_prompt) < 3:
            raise ValueError("SFX prompt must be at least 3 characters")

        dur_clamped = round(max(0.5, min(30.0, float(duration_seconds))), 2) if duration_seconds is not None else None
        inf_clamped = round(max(0.0, min(1.0, float(prompt_influence))), 2)

        cache_sig = f"sfx_v1|{model_id}|{dur_clamped}|{inf_clamped}|{bool(loop)}|{clean_prompt}"
        cache_hash = hashlib.sha256(cache_sig.encode("utf-8")).hexdigest()[:28]
        cached_wav = self.cache_dir / f"sfx_{cache_hash}.wav"
        dst_wav = self.project_root / "assets" / "sfx" / f"{clean_id}.wav"
        dst_wav.parent.mkdir(parents=True, exist_ok=True)

        if cached_wav.is_file() and cached_wav.stat().st_size > 512:
            dst_wav.write_bytes(cached_wav.read_bytes())
            return {
                "sfx_id": f"{clean_id}.wav",
                "wav_path": str(dst_wav.relative_to(self.project_root).as_posix()),
                "cached": True,
                "prompt": clean_prompt,
                "loop": loop,
            }

        key = self._require_key()
        payload: Dict[str, Any] = {
            "text": clean_prompt,
            "prompt_influence": inf_clamped,
            "loop": bool(loop),
            "model_id": model_id,
        }
        if dur_clamped is not None:
            payload["duration_seconds"] = dur_clamped

        resp = self._post(
            f"{self.BASE_URL}/sound-generation",
            headers={"xi-api-key": key, "Accept": "audio/mpeg"},
            json=payload,
            timeout=60.0,
        )
        resp.raise_for_status()
        self._decode_audio_to_wav48k(resp.content, cached_wav, channels=2, sample_rate=48000)
        dst_wav.write_bytes(cached_wav.read_bytes())
        return {
            "sfx_id": f"{clean_id}.wav",
            "wav_path": str(dst_wav.relative_to(self.project_root).as_posix()),
            "cached": False,
            "prompt": clean_prompt,
            "loop": loop,
        }

    def generate_music_score(
        self,
        track_id: str,
        prompt: str,
        duration_sec: float = 30.0,
        force_instrumental: bool = True,
        model_id: str = "music_v1",
    ) -> Dict[str, Any]:
        """Compose original commercial-safe film score (`POST /v1/music` -> `assets/bgm/<track_id>.wav`)."""
        clean_id = track_id[:-4] if track_id.lower().endswith(".wav") else track_id
        if not _SAFE_FILE_ID_RE.match(clean_id):
            raise ValueError(f"Invalid track_id: {track_id!r}")
        clean_prompt = prompt.strip()
        if len(clean_prompt) < 4:
            raise ValueError("Music prompt must be at least 4 characters")

        length_ms = int(round(max(3.0, min(600.0, float(duration_sec))) * 1000.0))
        cache_sig = f"music_v1|{model_id}|{length_ms}|{bool(force_instrumental)}|{clean_prompt}"
        cache_hash = hashlib.sha256(cache_sig.encode("utf-8")).hexdigest()[:28]
        cached_wav = self.cache_dir / f"music_{cache_hash}.wav"
        dst_wav = self.project_root / "assets" / "bgm" / f"{clean_id}.wav"
        dst_wav.parent.mkdir(parents=True, exist_ok=True)

        if cached_wav.is_file() and cached_wav.stat().st_size > 1024:
            dst_wav.write_bytes(cached_wav.read_bytes())
            return {
                "track_id": f"{clean_id}.wav",
                "wav_path": str(dst_wav.relative_to(self.project_root).as_posix()),
                "duration_sec": round(length_ms / 1000.0, 2),
                "cached": True,
                "prompt": clean_prompt,
            }

        key = self._require_key()
        resp = self._post(
            f"{self.BASE_URL}/music",
            headers={"xi-api-key": key, "Accept": "audio/mpeg"},
            json={
                "prompt": clean_prompt,
                "music_length_ms": length_ms,
                "model_id": model_id,
                "force_instrumental": bool(force_instrumental),
            },
            timeout=150.0,
        )
        resp.raise_for_status()
        self._decode_audio_to_wav48k(resp.content, cached_wav, channels=2, sample_rate=48000)
        dst_wav.write_bytes(cached_wav.read_bytes())
        return {
            "track_id": f"{clean_id}.wav",
            "wav_path": str(dst_wav.relative_to(self.project_root).as_posix()),
            "duration_sec": round(length_ms / 1000.0, 2),
            "cached": False,
            "prompt": clean_prompt,
        }
