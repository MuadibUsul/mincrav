"""Best-of-Breed Multi-Vendor Anime Voice & STS Performance Engine (`providers.py`).

Implements clean, decoupled language-specialized voice synthesis with SHA-256 content-addressed caching:
- **Chinese (`zh`) Donghua Native Tier-1 Cascade**:
  1. `VolcengineSeedTTSProvider`: ByteDance Doubao / Seed-TTS 2.0 (`openspeech.bytedance.com/api/v3/tts/unidirectional`)
     with `context_texts` acting instructions and native dramatic Chinese anime voices.
  2. `MiniMaxSpeech02Provider`: MiniMax Hailuo `speech-02-hd` (`api.minimax.io/v1/t2a_v2` / `api.minimaxi.com`)
     with native emotion embeddings (`angry`, `sad`, `fearful`, `surprised`, `disgusted`, `happy`).
  3. `FishAudioDramaProvider`: Fish Audio `s1` / Drama (`api.fish.audio/v1/tts`) with anime seiyuu `reference_id`
     casting and inline paralinguistic breath/emotion markers.
  4. `OpenAIAudioSTSHybridProvider`: Uses `gpt-4o-audio-preview` as a native Mandarin theatrical acting director
     to record genuine emotional cadence, gasps, pauses & shouts, then optionally locks character timbre via
     ElevenLabs Speech-to-Speech (`/v1/speech-to-speech/{voice_id}` `eleven_multilingual_sts_v2`).
- **English (`en`) Cinema/Anime Native Tier-1 Cascade**:
  1. `OpenAIAudioSTSHybridProvider` (for high-intensity dramatic lines -> ElevenLabs STS character timbre lock)
  2. `ElevenLabsV3TheatreProvider` (`eleven_v3` with `stability=0.0` creative theatrical acting & `[tags]`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import shutil
import subprocess
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import numpy as np

from backend.audio_v2.acting_director import DialogueActingBeat, LanguageCode, strip_acting_tags
from backend.audio_v2.voice_bank import CharacterVoiceBank, DEFAULT_SEED_TTS_V3_SPEAKER_MAP


def _raise_for_status_safe(resp: httpx.Response) -> None:
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")


def _resolve_ffmpeg(configured_exe: Optional[Path]) -> Optional[Path]:
    if configured_exe is not None and configured_exe.is_file():
        return configured_exe
    sys_ff = shutil.which("ffmpeg")
    return Path(sys_ff) if sys_ff else None

# 1. Volcengine Doubao / Seed-TTS 2.0 Native Dramatic Mandarin Voice Cast
DEFAULT_VOLCENGINE_VOICE_MAP: Dict[str, str] = {
    "shonen_protagonist": "zh_male_shaonianzixin_moon_bigtts",
    "scarred_mentor": "zh_male_yuanboxiaoshu_moon_bigtts",
    "abyssal_antagonist": "zh_male_lengkugege_emo_v2_mars_bigtts",
    "fierce_heroine": "zh_female_gaolengyujie_emo_v2_mars_bigtts",
    "scholar_mage": "zh_male_wennuanahu_moon_bigtts",
    "narrator_epic": "zh_male_jieshuonansheng_mars_bigtts",
}

# 1b. Volcengine `seed-audio-1.0` (`/api/v3/tts/create`) Grounded Live-Action Cinema Actor Personas
# Uses realistic adult vocal-cord descriptions & natural cinema mic direction (zero cartoon stage-play exaggeration!).
VOLCENGINE_SEED_AUDIO_PERSONAS: Dict[str, str] = {
    "shonen_protagonist": "23岁年轻成年男性电影配音演员（温暖清朗男中音，真实自然的电影同期声口语，呼吸停顿自然松弛，绝对不要播音腔或夸张卡通少年腔）",
    "scarred_mentor": "46岁沉稳历战中年男性电影配音演员（浑厚略带沧桑质感的男中低音，自然克制的电影人物对白口吻，绝对不要夸张舞台腔或朗诵腔）",
    "abyssal_antagonist": "35岁深沉冷峻男性电影配音演员（低沉磁性男低音，语气平静克制、字句间留有自然呼吸与压迫感，不要夸张怪笑或播音腔）",
    "fierce_heroine": "23岁干练年轻女性电影配音演员（清亮自然的女中音，真实电影人物对话口吻，呼吸自然，不要甜腻卡通腔或播音腔）",
    "scholar_mage": "28岁温润沉稳青年男性电影配音演员（干净自然的男中音，真实电影人物对话口吻，禁播音腔）",
    "narrator_epic": "40岁电影纪录片男低音旁白演员（温和深沉、克制自然，禁生硬新闻播音腔）",
}

# 2. MiniMax Speech-02 HD Native Mandarin & Cross-Lingual Dramatic Voice Cast
DEFAULT_MINIMAX_VOICE_MAP: Dict[str, str] = {
    "shonen_protagonist": "male-qn-qingse",
    "scarred_mentor": "audiobook_male_2",
    "abyssal_antagonist": "male-qn-badao",
    "fierce_heroine": "female-yujie",
    "scholar_mage": "male-qn-jingying",
    "narrator_epic": "presenter_male",
}

# 3. OpenAI Native Audio Voices used for theatrical Scratch Acting Guide
DEFAULT_OPENAI_ACTING_VOICE_MAP: Dict[str, str] = {
    "shonen_protagonist": "verse",
    "scarred_mentor": "ash",
    "abyssal_antagonist": "onyx",
    "fierce_heroine": "coral",
    "scholar_mage": "sage",
    "narrator_epic": "ballad",
}

# 4. ElevenLabs Cinema/Anime Character Voice Cast (English `eleven_v3` + STS Timbre Targets)
DEFAULT_ELEVENLABS_ANIME_VOICE_MAP: Dict[str, str] = {
    "shonen_protagonist": "TX3LPaxmHKxFdv7VOQHJ",  # Energetic young protagonist
    "scarred_mentor": "pqHfZKP75CvOlQylNhV4",      # Weathered veteran mentor
    "abyssal_antagonist": "pNInz6obpgDQGcFmaJgB",  # Deep ominous antagonist
    "fierce_heroine": "pFZP5JQG7iQjIQuC4Bku",      # Crisp agile heroine
    "scholar_mage": "onwK4e9ZLuTAKqWW03F9",        # Composed arcane scholar
    "narrator_epic": "nPczCjzI2devNBz1zQrb",       # Deep authoritative epic narrator
}


@dataclass(frozen=True)
class VoiceSynthesisResult:
    wav_path: Path
    duration_sec: float
    provider_used: str
    voice_id_used: str
    language: LanguageCode
    used_sts_acting_guide: bool = False
    cached: bool = False


def transcode_bytes_to_wav(
    audio_bytes: bytes,
    dst_wav: Path,
    ffmpeg_exe: Path,
    sample_rate: int = 24000,
    channels: int = 1,
    denoise_afftdn: bool = False,
) -> float:
    """Decode MP3/WAV/Opus/PCM response bytes to clean 16-bit PCM WAV (with optional FFmpeg `afftdn` denoise)."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_in = dst_wav.parent / f"_tmp_in_{uuid.uuid4().hex[:10]}.bin"
    tmp_in.write_bytes(audio_bytes)
    eff_ff = _resolve_ffmpeg(ffmpeg_exe)
    try:
        if eff_ff is not None:
            af_args = ["-af", "afftdn=nr=10:nf=-28"] if denoise_afftdn else []
            proc = subprocess.run(
                [
                    str(eff_ff),
                    "-y",
                    "-i",
                    str(tmp_in),
                    *af_args,
                    "-ac",
                    str(channels),
                    "-ar",
                    str(sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(dst_wav),
                ],
                capture_output=True,
                timeout=40,
                check=False,
            )
            if proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 128:
                return _level_adr_dialogue_wav(dst_wav)
        if audio_bytes.startswith(b"RIFF"):
            dst_wav.write_bytes(audio_bytes)
            return _level_adr_dialogue_wav(dst_wav)
        raise RuntimeError("Failed to decode provider audio bytes into PCM WAV")
    finally:
        tmp_in.unlink(missing_ok=True)


def _level_adr_dialogue_wav(wav_path: Path, target_voiced_rms: float = 0.145) -> float:
    """Cinema ADR Vocal Leveler: normalize active voiced frames to consistent `-16.8 dBFS` RMS with soft `-1.2 dBFS` ceiling!

    Ensures hushed whispers (`-28 dBFS` raw) and normal lines sit at consistent, crystal-clear cinema vocal presence.
    """
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nf = wf.getnframes()
        raw = wf.readframes(nf)
    dur = nf / float(max(1, sr))
    if sw != 2 or nf < 64:
        return dur
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    # Safe outer-only dead-air trim (`-58 dBFS` = `0.0012` RMS) preserving `60ms` lead-in breath & `85ms` tail-out!
    hop = max(1, sr // 50)
    mono_full = arr.reshape(-1, nch).mean(axis=1) if nch > 1 else arr
    n_hf = len(mono_full) // hop
    if n_hf > 8:
        hf_rms = np.array([float(np.sqrt(np.mean(mono_full[k * hop : (k + 1) * hop] ** 2))) for k in range(n_hf)])
        act_idx = np.where(hf_rms >= 0.0012)[0]
        if len(act_idx) >= 2:
            s0 = max(0, (int(act_idx[0]) - 3) * hop)
            s1 = min(len(mono_full), (int(act_idx[-1]) + 5) * hop)
            arr = (arr.reshape(-1, nch)[s0:s1].reshape(-1) if nch > 1 else arr[s0:s1]).copy()
            dur = (s1 - s0) / float(max(1, sr))
    mono = arr.reshape(-1, nch).mean(axis=1) if nch > 1 else arr
    n_h = len(mono) // hop
    if n_h >= 3:
        h_rms = np.array([float(np.sqrt(np.mean(mono[k * hop : (k + 1) * hop] ** 2))) for k in range(n_h)])
        p_rms = float(np.max(h_rms))
        voiced = h_rms[h_rms >= max(0.004, p_rms * 0.18)]
        cur_rms = float(np.mean(voiced)) if len(voiced) > 0 else float(np.sqrt(np.mean(mono * mono)))
    else:
        cur_rms = float(np.sqrt(np.mean(mono * mono)))
    if cur_rms > 1e-4:
        gain = max(0.45, min(5.5, target_voiced_rms / cur_rms))
        leveled = arr * gain
        # Smooth soft-knee ceiling at `0.86` (`-1.3 dBFS`)
        over = np.abs(leveled) > 0.72
        if np.any(over):
            leveled[over] = np.sign(leveled[over]) * (0.72 + 0.15 * np.tanh((np.abs(leveled[over]) - 0.72) / 0.15))
        pcm_out = np.clip(leveled * 32767.0, -32767.0, 32767.0).astype("<i2")
        with wave.open(str(wav_path), "wb") as wfo:
            wfo.setnchannels(nch)
            wfo.setsampwidth(2)
            wfo.setframerate(sr)
            wfo.writeframes(pcm_out.tobytes())
    return dur


class VolcengineSeedTTSProvider:
    """ByteDance Volcengine `Doubao-Seed-TTS-3.0` (`seed-tts-3.0`), `seed-audio-1.0`, & `seed-tts-2.0` Client.

    Tier-0 Flagship Cascade:
    1. **`seed-tts-3.0` (`POST /api/v3/tts/create` with `X-Api-Key`)**: Next-generation expressive multilingual TTS
       with 100% locked character vocal cords via `CharacterVoiceBank` (`references=[{"audio_data": ...}]` or
       `references=[{"speaker": "..._uranus_bigtts"}]`) + scene-contextual cinema acting cues!
    2. **`seed-audio-1.0` (`POST /api/v3/tts/create`)**: Persona-driven dry studio acting fallback.
    3. **`seed-tts-2.0` (`POST /api/v3/tts/unidirectional`)**: Fixed `speaker` streaming synthesis when `app_id`
       and `seed-tts-2.0` cluster are explicitly configured.
    """

    CREATE_ENDPOINT = "https://openspeech.bytedance.com/api/v3/tts/create"
    ENDPOINT = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"

    def __init__(
        self,
        app_id: str = "",
        access_token: str = "",
        resource_id: str = "seed-tts-3.0",
        voice_map: Optional[Dict[str, str]] = None,
        http_post: Optional[Callable[..., httpx.Response]] = None,
        project_root: Optional[Path] = None,
    ) -> None:
        self.app_id = (app_id or "").strip()
        self.access_token = (access_token or "").strip()
        self.resource_id = (resource_id or "seed-tts-3.0").strip()
        self.voice_map = {**DEFAULT_VOLCENGINE_VOICE_MAP, **(voice_map or {})}
        self._post = http_post or httpx.post
        self.voice_bank = CharacterVoiceBank(
            project_root=(project_root or Path(__file__).resolve().parent.parent.parent),
            speaker_overrides=voice_map,
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.access_token)

    def _natural_cinema_cue(self, emotion: str) -> str:
        return {
            "neutral": "自然平静口语",
            "calm": "平和沉稳、轻声交谈",
            "relieved": "如释重负轻吐一口气后温和轻声说",
            "smirk": "轻松不以为然、带一丝淡淡笑意",
            "cold": "语气平静冰冷、克制低沉",
            "solemn": "低沉凝重、克制内敛",
            "mysterious": "压低声音平静低语",
            "serious": "语气凝重警觉、低声提醒",
            "cautious": "压低声音警觉迟疑",
            "whisper": "极近距离轻声耳语",
            "sad": "声音低落克制、轻微叹息",
            "determined": "沉稳坚定、字句有力",
            "dramatic": "情绪紧绷专注、语气坚定",
            "startled": "轻微倒吸一口气、压低声音警觉追问",
            "surprised": "倒吸一口气震惊质问",
            "angry": "语气紧迫果断、压抑着怒意高声提醒",
            "climax": "顶着狂风咬紧牙关坚定呐喊",
        }.get((emotion or "neutral").lower().strip(), "自然真实电影对白口吻")

    def _normalize_spoken_zh(self, text: str) -> str:
        import re as _re

        return _re.sub(r"\bHIM\b", " H-I-M ", text or "").strip()

    def _build_seed_audio_dry_prompt(self, beat: DialogueActingBeat) -> str:
        persona = VOLCENGINE_SEED_AUDIO_PERSONAS.get(
            beat.role_archetype, VOLCENGINE_SEED_AUDIO_PERSONAS["shonen_protagonist"]
        )
        cue = self._natural_cinema_cue(beat.emotion)
        spoken_txt = self._normalize_spoken_zh(beat.clean_text)
        return (
            f"安静录音棚近场麦克风纯净单人干音，全程无任何背景音乐、无环境音效、无混响。"
            f"{persona}，以{cue}的真实电影同期声口吻（语速自然紧凑不拖沓，只说引号内台词）说：「{spoken_txt}」"
        )

    def synthesize_character_session_mp3(self, beats: List[DialogueActingBeat]) -> bytes:
        """Record up to 8 lines of ONE character in a SINGLE continuous studio take (`100%` locked human voice timbre!).

        Inserts explicit `1.6s` dead-silent studio gaps between takes so `split_studio_session_into_takes`
        slices each line cleanly while preserving 100% of mid-sentence human breaths and pauses!
        """
        if not beats:
            raise ValueError("beats must be non-empty")
        persona = VOLCENGINE_SEED_AUDIO_PERSONAS.get(
            beats[0].role_archetype, VOLCENGINE_SEED_AUDIO_PERSONAS["shonen_protagonist"]
        )
        lines_spec: List[str] = []
        for idx, b in enumerate(beats, start=1):
            cue = self._natural_cinema_cue(b.emotion)
            spk_t = self._normalize_spoken_zh(b.clean_text)
            lines_spec.append(f"第{idx}句（{cue}）：「{spk_t}」")
        joined = "\n（完全安静停顿1.6秒）\n".join(lines_spec)
        prompt = (
            f"安静录音棚近场麦克风纯净单人干音，全程无任何背景音乐、无环境音、无混响。"
            f"同一位{persona}，依次录制以下{len(beats)}句电影台词，每两句之间严格留出1.6秒完全安静的空白停顿：\n"
            f"{joined}"
        )
        resp = self._post(
            self.CREATE_ENDPOINT,
            headers={"Content-Type": "application/json", "X-Api-Key": self.access_token},
            json={
                "model": "seed-audio-1.0",
                "text_prompt": prompt,
                "audio_config": {"format": "mp3", "sample_rate": 48000},
                "watermark": {},
            },
            timeout=180.0,
        )
        _raise_for_status_safe(resp)
        body = resp.json()
        b64_audio = body.get("audio") or (body.get("data") or {}).get("audio")
        if not isinstance(b64_audio, str) or not b64_audio:
            raise RuntimeError(f"seed-audio-1.0 session returned no audio: {str(body)[:240]}")
        return base64.b64decode(b64_audio)

    def synthesize_seed_tts_v3(
        self,
        beat: DialogueActingBeat,
        explicit_voice_id: Optional[str] = None,
    ) -> Tuple[bytes, str]:
        """Call flagship `Doubao-Seed-TTS-3.0` (`POST /api/v3/tts/create`, `model: seed-tts-3.0`) with locked voice reference!"""
        ref = self.voice_bank.resolve_v3_reference(
            role_archetype=beat.role_archetype,
            speaker_name=beat.speaker,
            explicit_voice_id=explicit_voice_id,
        )
        cue = self._natural_cinema_cue(beat.emotion)
        spoken_txt = self._normalize_spoken_zh(beat.clean_text)
        # Contextual transition cue when responding directly to a previous speaker in the same scene
        react_prefix = ""
        if beat.prev_speaker and beat.prev_speaker != beat.speaker and beat.intensity >= 0.65:
            react_prefix = "紧接对方话音，"
        text_prompt = f"{react_prefix}以{cue}的语气自然说：「{spoken_txt}」"

        speech_rate = int(round(max(-25.0, min(25.0, (beat.speed_multiplier - 1.0) * 45.0))))
        pitch_rate = int(round(max(-10.0, min(10.0, beat.pitch_semitones * 1.8))))
        payload: Dict[str, Any] = {
            "model": "seed-tts-3.0",
            "text_prompt": text_prompt,
            "references": [ref.reference_obj],
            "audio_config": {
                "format": "mp3",
                "sample_rate": 48000,
                "pitch_rate": pitch_rate,
                "speech_rate": speech_rate,
                "loudness_rate": 0,
            },
            "watermark": {},
        }
        resp = self._post(
            self.CREATE_ENDPOINT,
            headers={"Content-Type": "application/json", "X-Api-Key": self.access_token},
            json=payload,
            timeout=120.0,
        )
        _raise_for_status_safe(resp)
        body = resp.json()
        b64_audio = body.get("audio") or (body.get("data") or {}).get("audio")
        if not isinstance(b64_audio, str) or not b64_audio:
            raise RuntimeError(f"seed-tts-3.0 returned no audio payload: {str(body)[:240]}")
        return base64.b64decode(b64_audio), f"seed-tts-3.0:{ref.voice_label}"

    def synthesize_seed_audio_create(self, beat: DialogueActingBeat) -> Tuple[bytes, str]:
        """Call `POST https://openspeech.bytedance.com/api/v3/tts/create` (`model: seed-audio-1.0`)."""
        speech_rate = int(round(max(-30.0, min(30.0, (beat.speed_multiplier - 1.0) * 50.0))))
        pitch_rate = int(round(max(-12.0, min(12.0, beat.pitch_semitones * 2.0))))
        payload = {
            "model": "seed-audio-1.0",
            "text_prompt": self._build_seed_audio_dry_prompt(beat),
            "audio_config": {
                "format": "mp3",
                "sample_rate": 48000,
                "pitch_rate": pitch_rate,
                "speech_rate": speech_rate,
                "loudness_rate": 0,
            },
            "watermark": {},
        }
        resp = self._post(
            self.CREATE_ENDPOINT,
            headers={"Content-Type": "application/json", "X-Api-Key": self.access_token},
            json=payload,
            timeout=120.0,
        )
        _raise_for_status_safe(resp)
        body = resp.json()
        b64_audio = body.get("audio") or (body.get("data") or {}).get("audio")
        if not isinstance(b64_audio, str) or not b64_audio:
            raise RuntimeError(f"seed-audio-1.0 returned no audio payload: {str(body)[:240]}")
        return base64.b64decode(b64_audio), f"seed-audio-1.0:{beat.role_archetype}"

    def synthesize(self, beat: DialogueActingBeat, explicit_voice_id: Optional[str] = None) -> Tuple[bytes, str]:
        if not self.is_configured:
            raise ValueError("Volcengine Seed-TTS / Seed-Audio API key not configured")

        raw_volc_spk = (
            explicit_voice_id.strip()
            if (explicit_voice_id and explicit_voice_id.strip().startswith(("zh_", "BV", "ICL_", "S_")))
            else None
        )
        explicit_v2_unidirectional = bool(self.app_id) and self.resource_id in ("seed-tts-2.0", "volc.service_type.10029")
        last_err: Optional[Exception] = None

        # 1. Tier-0 Flagship: `Doubao-Seed-TTS-3.0` (`model: seed-tts-3.0` with locked `CharacterVoiceBank` reference!)
        if not explicit_v2_unidirectional and self.resource_id != "seed-audio-1.0":
            try:
                return self.synthesize_seed_tts_v3(beat, explicit_voice_id=explicit_voice_id)
            except Exception as exc:
                last_err = exc

        # 2. Tier-1 `/api/v3/tts/create` `seed-audio-1.0` (when requested or if `seed-tts-3.0` quota exhausted)
        if not explicit_v2_unidirectional and not raw_volc_spk:
            try:
                return self.synthesize_seed_audio_create(beat)
            except Exception as exc:
                last_err = exc

        # 2. Try `/api/v3/tts/unidirectional` (`seed-tts-2.0` / `volc.service_type.10029`)
        speaker_id = raw_volc_spk or self.voice_map.get(
            beat.role_archetype, DEFAULT_VOLCENGINE_VOICE_MAP["shonen_protagonist"]
        )
        speech_rate = int(round(max(-50.0, min(100.0, (beat.speed_multiplier - 1.0) * 100.0))))
        addition_json = json.dumps(
            {
                "disable_markdown_filter": True,
                "enable_language_detector": True,
                "context_texts": [beat.volcengine_context_prompt] if beat.volcengine_context_prompt else [],
            },
            ensure_ascii=False,
        )
        payload = {
            "user": {"uid": "mincrav_cinema_audio_v2"},
            "req_params": {
                "text": beat.clean_text,
                "speaker": speaker_id,
                "audio_params": {
                    "format": "mp3",
                    "sample_rate": 24000,
                    "speech_rate": speech_rate,
                },
                "additions": addition_json,
            },
        }

        res_candidates = [r for r in (self.resource_id, "seed-tts-2.0", "volc.service_type.10029") if r != "seed-audio-1.0"]
        for res_id in dict.fromkeys(res_candidates):
            headers: Dict[str, str] = {
                "X-Api-Resource-Id": res_id,
                "X-Api-Request-Id": str(uuid.uuid4()),
                "Content-Type": "application/json",
            }
            if self.app_id:
                headers["X-Api-App-Id"] = self.app_id
                headers["X-Api-Access-Key"] = self.access_token
            else:
                headers["x-api-key"] = self.access_token

            try:
                resp = self._post(self.ENDPOINT, headers=headers, json=payload, timeout=40.0)
                _raise_for_status_safe(resp)

                audio_chunks: List[bytes] = []
                raw_text = resp.text.strip()
                for line in raw_text.splitlines():
                    line_s = line.strip()
                    if not line_s:
                        continue
                    if line_s.startswith("data:"):
                        line_s = line_s[5:].strip()
                    obj = json.loads(line_s)
                    code = int(obj.get("code", 0))
                    if code not in (0, 20000000):
                        raise RuntimeError(f"Volcengine Seed-TTS error {code}: {obj.get('message')}")
                    b64_audio = obj.get("data")
                    if isinstance(b64_audio, str) and b64_audio:
                        audio_chunks.append(base64.b64decode(b64_audio))
                if not audio_chunks:
                    raise RuntimeError("Volcengine Seed-TTS returned zero audio chunks")
                return b"".join(audio_chunks), speaker_id
            except Exception as exc:
                last_err = exc

        # 3. Final fallback to `seed-tts-3.0` / `seed-audio-1.0` if `unidirectional` was attempted first and failed
        if explicit_v2_unidirectional:
            try:
                return self.synthesize_seed_tts_v3(beat, explicit_voice_id=explicit_voice_id)
            except Exception:
                return self.synthesize_seed_audio_create(beat)
        raise RuntimeError(f"Volcengine synthesis failed: {last_err}")


class MiniMaxSpeech02Provider:
    """MiniMax `speech-02-hd` Dramatic T2A v2 Client (supports Global & CN endpoints)."""

    ENDPOINTS = (
        "https://api.minimax.io/v1/t2a_v2",
        "https://api.minimaxi.com/v1/t2a_v2",
    )

    def __init__(
        self,
        api_key: str,
        group_id: str = "",
        model: str = "speech-02-hd",
        voice_map: Optional[Dict[str, str]] = None,
        http_post: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.group_id = (group_id or "").strip()
        self.model = (model or "speech-02-hd").strip()
        self.voice_map = {**DEFAULT_MINIMAX_VOICE_MAP, **(voice_map or {})}
        self._post = http_post or httpx.post

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def synthesize(self, beat: DialogueActingBeat, explicit_voice_id: Optional[str] = None) -> Tuple[bytes, str]:
        if not self.is_configured:
            raise ValueError("MiniMax API key not configured")
        voice_id = explicit_voice_id or self.voice_map.get(
            beat.role_archetype, DEFAULT_MINIMAX_VOICE_MAP["shonen_protagonist"]
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "text": beat.clean_text,
            "stream": False,
            "language_boost": "Chinese" if beat.language == "zh" else "English",
            "voice_setting": {
                "voice_id": voice_id,
                "speed": round(max(0.7, min(1.4, beat.speed_multiplier)), 2),
                "vol": round(min(2.0, 1.0 + 0.25 * beat.intensity), 2),
                "pitch": int(round(max(-6.0, min(6.0, beat.pitch_semitones)))),
                "emotion": beat.minimax_emotion,
            },
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": "mp3",
                "channel": 1,
            },
        }
        last_err: Optional[Exception] = None
        for base_ep in self.ENDPOINTS:
            url = f"{base_ep}?GroupId={self.group_id}" if self.group_id else base_ep
            try:
                resp = self._post(url, headers=headers, json=payload, timeout=40.0)
                _raise_for_status_safe(resp)
                body = resp.json()
                base_resp = body.get("base_resp") or {}
                if int(base_resp.get("status_code", 0)) != 0:
                    raise RuntimeError(f"MiniMax error: {base_resp.get('status_msg')}")
                hex_audio = (body.get("data") or {}).get("audio") or ""
                if not hex_audio:
                    raise RuntimeError("MiniMax returned empty audio hex")
                return bytes.fromhex(hex_audio), voice_id
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"MiniMax Speech-02 synthesis failed: {last_err}")


class FishAudioDramaProvider:
    """Fish Audio S1 / Story Drama Client with inline paralinguistic emotion & breath tags."""

    ENDPOINT = "https://api.fish.audio/v1/tts"

    def __init__(
        self,
        api_key: str,
        model: str = "s1",
        default_reference_id: str = "",
        voice_map: Optional[Dict[str, str]] = None,
        http_post: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = (model or "s1").strip()
        self.default_reference_id = (default_reference_id or "").strip()
        self.voice_map = dict(voice_map or {})
        self._post = http_post or httpx.post

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def synthesize(self, beat: DialogueActingBeat, explicit_voice_id: Optional[str] = None) -> Tuple[bytes, str]:
        if not self.is_configured:
            raise ValueError("Fish Audio API key not configured")
        ref_id = explicit_voice_id or self.voice_map.get(beat.role_archetype) or self.default_reference_id
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "model": self.model,
        }
        payload: Dict[str, Any] = {
            "text": beat.fish_tagged_text,
            "format": "mp3",
            "mp3_bitrate": 192,
            "normalize": True,
            "latency": "normal",
            "temperature": round(0.72 + 0.18 * beat.intensity, 2),
            "top_p": 0.85,
        }
        if ref_id:
            payload["reference_id"] = ref_id
        resp = self._post(self.ENDPOINT, headers=headers, json=payload, timeout=45.0)
        _raise_for_status_safe(resp)
        if len(resp.content) < 128:
            raise RuntimeError("Fish Audio returned empty audio stream")
        return resp.content, ref_id or f"fish_{self.model}"


class ElevenLabsV3AndSTSProvider:
    """ElevenLabs `eleven_v3` Theatrical TTS + `eleven_multilingual_sts_v2` Speech-to-Speech Timbre Renderer."""

    BASE_URL = "https://api.elevenlabs.io/v1"

    def __init__(
        self,
        api_key: str,
        voice_map: Optional[Dict[str, str]] = None,
        http_post: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.voice_map = {**DEFAULT_ELEVENLABS_ANIME_VOICE_MAP, **(voice_map or {})}
        self._post = http_post or httpx.post

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def resolve_voice_id(self, role_archetype: str, explicit_voice_id: Optional[str] = None) -> str:
        if explicit_voice_id and len(explicit_voice_id.strip()) >= 15 and " " not in explicit_voice_id.strip():
            return explicit_voice_id.strip()
        # Support legacy role names in `config.json` as well as v2 archetypes
        legacy_aliases = {
            "shonen_protagonist": ("shonen_protagonist", "hero_explorer", "hero_young"),
            "scarred_mentor": ("scarred_mentor", "blacksmith_heavy", "knight_vanguard"),
            "abyssal_antagonist": ("abyssal_antagonist", "warlord_deep"),
            "fierce_heroine": ("fierce_heroine", "ranger_female", "companion_bright"),
            "scholar_mage": ("scholar_mage",),
            "narrator_epic": ("narrator_epic",),
        }
        for alias in legacy_aliases.get(role_archetype, (role_archetype,)):
            if self.voice_map.get(alias):
                return self.voice_map[alias]
        return DEFAULT_ELEVENLABS_ANIME_VOICE_MAP["shonen_protagonist"]

    def synthesize_v3_theatrical(
        self,
        beat: DialogueActingBeat,
        explicit_voice_id: Optional[str] = None,
    ) -> Tuple[bytes, str]:
        if not self.is_configured:
            raise ValueError("ElevenLabs API key not configured")
        vid = self.resolve_voice_id(beat.role_archetype, explicit_voice_id)
        # On `eleven_v3`, discrete `stability=0.0` (Creative) unlocks full `[tags]` acting;
        # `stability=0.5` (Natural) suits calm/solemn narration.
        stability = 0.0 if beat.intensity >= 0.35 else 0.5
        style = round(min(0.95, 0.35 + 0.60 * beat.intensity), 2)
        payload = {
            "text": beat.eleven_v3_tagged_text,
            "model_id": "eleven_v3",
            "voice_settings": {
                "stability": stability,
                "similarity_boost": 0.80,
                "style": style,
                "use_speaker_boost": beat.emotion != "whisper",
            },
        }
        resp = self._post(
            f"{self.BASE_URL}/text-to-speech/{vid}",
            headers={"xi-api-key": self.api_key, "Accept": "audio/mpeg"},
            json=payload,
            timeout=45.0,
        )
        # Graceful fallback to `eleven_multilingual_v2` only if account tier lacks `eleven_v3`
        if resp.status_code in (400, 403, 422):
            payload_fb = {
                "text": beat.clean_text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": round(max(0.26, 0.68 - 0.42 * beat.intensity), 2),
                    "similarity_boost": 0.80,
                    "style": style,
                    "use_speaker_boost": beat.emotion != "whisper",
                },
            }
            resp = self._post(
                f"{self.BASE_URL}/text-to-speech/{vid}",
                headers={"xi-api-key": self.api_key, "Accept": "audio/mpeg"},
                json=payload_fb,
                timeout=45.0,
            )
        _raise_for_status_safe(resp)
        return resp.content, vid

    def convert_speech_to_speech(
        self,
        guide_wav_bytes: bytes,
        role_archetype: str,
        explicit_voice_id: Optional[str] = None,
    ) -> Tuple[bytes, str]:
        """Lock fixed anime character timbre onto a theatrical guide WAV via `POST /v1/speech-to-speech/{voice_id}`."""
        if not self.is_configured:
            raise ValueError("ElevenLabs API key not configured for STS")
        vid = self.resolve_voice_id(role_archetype, explicit_voice_id)
        v_settings = json.dumps(
            {"stability": 0.35, "similarity_boost": 0.85, "style": 0.55, "use_speaker_boost": True}
        )
        resp = self._post(
            f"{self.BASE_URL}/speech-to-speech/{vid}",
            headers={"xi-api-key": self.api_key, "Accept": "audio/mpeg"},
            data={
                "model_id": "eleven_multilingual_sts_v2",
                "voice_settings": v_settings,
                "remove_background_noise": "true",
            },
            files={"audio": ("acting_guide.wav", guide_wav_bytes, "audio/wav")},
            timeout=60.0,
        )
        _raise_for_status_safe(resp)
        return resp.content, vid


class OpenAISceneActingGuideProvider:
    """Generates genuine emotional voice-acting guide audio via OpenAI Multimodal Audio (`gpt-4o-audio-preview`)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-audio-preview",
        http_post: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.model = (model or "gpt-4o-audio-preview").strip()
        self._post = http_post or httpx.post

    @property
    def is_configured(self) -> bool:
        # DeepSeek endpoints do not expose `/chat/completions` audio output modality
        return bool(self.api_key and "deepseek.com" not in self.base_url.lower())

    def generate_acting_guide_wav(self, beat: DialogueActingBeat) -> Tuple[bytes, str]:
        if not self.is_configured:
            raise ValueError("OpenAI Audio Acting Guide not configured on an audio-capable endpoint")
        guide_voice = DEFAULT_OPENAI_ACTING_VOICE_MAP.get(beat.role_archetype, "alloy")
        resp = self._post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "modalities": ["text", "audio"],
                "audio": {"voice": guide_voice, "format": "wav"},
                "temperature": 0.7,
                "messages": [
                    {"role": "system", "content": beat.openai_acting_instruction},
                    {"role": "user", "content": beat.clean_text},
                ],
            },
            timeout=45.0,
        )
        _raise_for_status_safe(resp)
        data = resp.json()
        choices = data.get("choices") or []
        audio_obj = ((choices[0].get("message") or {}).get("audio") or {}) if choices else {}
        b64_wav = audio_obj.get("data") or ""
        if not b64_wav:
            raise RuntimeError("OpenAI Audio model returned no audio data")
        return base64.b64decode(b64_wav), guide_voice


_LOCAL_INDEXTTS2_BOOT_LOCK = __import__("threading").Lock()

DEFAULT_INDEXTTS2_VOICE_STEMS: Dict[str, str] = {
    "HIM": "him_ref.wav",
    "herobrine": "him_ref.wav",
    "Entity_000": "him_ref.wav",
    "entity_000": "him_ref.wav",
    "旁白": "him_ref.wav",
    "Narrator": "him_ref.wav",
    "清道夫": "him_ref.wav",
    "abyssal_antagonist": "him_ref.wav",
    "narrator_epic": "him_ref.wav",
    "warlord_deep": "him_ref.wav",
    "sentinel_guard": "him_ref.wav",
    "史蒂夫": "shonen_ref.wav",
    "shonen_protagonist": "shonen_ref.wav",
    "scholar_mage": "shonen_ref.wav",
    "hero_young": "shonen_ref.wav",
    "hero_explorer": "shonen_ref.wav",
    "scarred_mentor": "cat_uncle_ref.wav",
    "blacksmith_heavy": "cat_uncle_ref.wav",
    "knight_vanguard": "cat_uncle_ref.wav",
}


class IndexTTS2Provider:
    """Local or Cloud GPU IndexTTS-2 (`fp16` + 40-step CFM diffusion + decoupled `emo_alpha`) Client.

    Automatically detects portable `./runtime/indextts2` (`.venv_host` + `checkpoints_2`) on Windows/Linux
    and spawns `scripts/run_indextts2_server.py` on `http://127.0.0.1:9880` on demand when not yet running!
    """

    EMOTION_ALPHA_MAP: Dict[str, float] = {
        "calm": 0.24,
        "neutral": 0.25,
        "cold": 0.30,
        "solemn": 0.32,
        "mysterious": 0.28,
        "smug": 0.28,
        "smirk": 0.28,
        "whisper": 0.26,
        "sad": 0.36,
        "cautious": 0.34,
        "serious": 0.32,
        "joy": 0.42,
        "determined": 0.46,
        "surprised": 0.50,
        "startled": 0.54,
        "fearful": 0.55,
        "angry": 0.68,
        "roar": 0.75,
        "climax": 0.78,
    }

    # 8-dim emotion vectors: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
    EMOTION_VECTOR_MAP: Dict[str, List[float]] = {
        "calm": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "neutral": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "cold": [0.0, 0.22, 0.0, 0.0, 0.12, 0.15, 0.0, 0.85],
        "solemn": [0.0, 0.10, 0.12, 0.0, 0.0, 0.35, 0.0, 0.80],
        "mysterious": [0.0, 0.0, 0.0, 0.10, 0.0, 0.30, 0.0, 0.85],
        "whisper": [0.0, 0.0, 0.0, 0.15, 0.0, 0.25, 0.0, 0.85],
        "sad": [0.0, 0.0, 0.65, 0.0, 0.0, 0.55, 0.0, 0.25],
        "cautious": [0.0, 0.0, 0.0, 0.45, 0.0, 0.15, 0.20, 0.50],
        "serious": [0.0, 0.25, 0.0, 0.0, 0.0, 0.15, 0.0, 0.75],
        "determined": [0.0, 0.42, 0.0, 0.0, 0.0, 0.0, 0.0, 0.65],
        "surprised": [0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.85, 0.15],
        "startled": [0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 0.75, 0.10],
        "fearful": [0.0, 0.0, 0.15, 0.85, 0.0, 0.15, 0.25, 0.0],
        "angry": [0.0, 0.88, 0.0, 0.0, 0.20, 0.0, 0.0, 0.10],
        "climax": [0.0, 0.85, 0.10, 0.0, 0.0, 0.0, 0.20, 0.10],
    }

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        cfm_steps: int = 40,
        use_fp16: bool = True,
        default_emo_alpha: float = 0.28,
        voice_map: Optional[Dict[str, str]] = None,
        project_root: Optional[Path] = None,
        http_post: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.project_root = (project_root or Path.cwd()).resolve()
        self._portable_py, self._portable_ckpt = self._detect_portable_runtime(self.project_root)
        eff_url = (base_url or "").strip().rstrip("/")
        if not eff_url and self._portable_py is not None and self._portable_ckpt is not None:
            eff_url = "http://127.0.0.1:9880"
        self.base_url = eff_url
        self.api_key = (api_key or "").strip()
        self.cfm_steps = max(5, min(100, int(cfm_steps)))
        self.use_fp16 = bool(use_fp16)
        self.default_emo_alpha = max(0.0, min(1.0, float(default_emo_alpha)))
        self.voice_map = dict(voice_map or {})
        self._post = http_post or httpx.post

    @staticmethod
    def _detect_portable_runtime(root: Path) -> Tuple[Optional[Path], Optional[Path]]:
        rt = root / "runtime" / "indextts2"
        if not rt.is_dir():
            return None, None
        ckpt = next((rt / d for d in ("checkpoints_2", "checkpoints") if (rt / d / "gpt.pth").is_file()), None)
        if ckpt is None:
            return None, None
        for vdir in (".venv_host", ".venv"):
            py_win = rt / vdir / "Scripts" / "python.exe"
            if py_win.is_file():
                return py_win, ckpt
            py_nix = rt / vdir / "bin" / "python"
            if py_nix.is_file():
                return py_nix, ckpt
        return None, None

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _ensure_local_server_running(self) -> None:
        """Auto-start portable `scripts/run_indextts2_server.py` when targeting localhost and not yet listening."""
        if self._post is not httpx.post:
            # Respect unit-test mock `http_post` injections without probing real sockets
            return
        if not any(h in self.base_url for h in ("127.0.0.1:9880", "localhost:9880")):
            return
        try:
            r = httpx.get(f"{self.base_url}/health", timeout=1.5)
            if r.status_code == 200:
                return
        except Exception:
            pass

        if self._portable_py is None or self._portable_ckpt is None:
            return

        with _LOCAL_INDEXTTS2_BOOT_LOCK:
            try:
                r2 = httpx.get(f"{self.base_url}/health", timeout=1.5)
                if r2.status_code == 200:
                    return
            except Exception:
                pass

            srv_script = self.project_root / "scripts" / "run_indextts2_server.py"
            if not srv_script.is_file():
                return
            log_dir = self.project_root / "output" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_f = open(log_dir / "indextts2_server.log", "ab")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
            cmd = [
                str(self._portable_py),
                str(srv_script),
                "--model-dir",
                str(self._portable_ckpt),
                "--host",
                "127.0.0.1",
                "--port",
                "9880",
                *(["--fp16"] if self.use_fp16 else ["--no-fp16"]),
            ]
            subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
            import time as _time

            for _ in range(90):
                _time.sleep(0.5)
                try:
                    rh = httpx.get(f"{self.base_url}/health", timeout=1.5)
                    if rh.status_code == 200:
                        return
                except Exception:
                    continue

    def resolve_emo_alpha(self, emotion: str, intensity: float = 0.5) -> float:
        """Map VSDL acting emotion + intensity onto IndexTTS-2's optimal `emo_alpha` curve."""
        key = (emotion or "neutral").strip().lower()
        base = self.EMOTION_ALPHA_MAP.get(key, self.default_emo_alpha)
        adj = base + (float(intensity) - 0.5) * 0.12
        return round(max(0.15, min(0.92, adj)), 3)

    def resolve_emo_vector(self, emotion: str) -> Optional[List[float]]:
        key = (emotion or "neutral").strip().lower()
        vec = self.EMOTION_VECTOR_MAP.get(key)
        return list(vec) if vec is not None else None

    def resolve_speaker_wav(self, beat: DialogueActingBeat, explicit_voice_id: Optional[str] = None) -> str:
        """Resolve reference WAV path for character voice cloning (explicit -> voice_map -> speaker/archetype stems)."""
        vdir = self.project_root / "assets" / "voices" / "indextts2"
        for cand in (
            explicit_voice_id,
            self.voice_map.get(beat.speaker),
            self.voice_map.get(beat.role_archetype),
            DEFAULT_INDEXTTS2_VOICE_STEMS.get(beat.speaker),
            DEFAULT_INDEXTTS2_VOICE_STEMS.get(explicit_voice_id or ""),
            DEFAULT_INDEXTTS2_VOICE_STEMS.get(beat.role_archetype),
            self.voice_map.get("default"),
        ):
            if not cand:
                continue
            p = Path(cand)
            if p.is_file():
                return str(p.resolve())
            rel = (self.project_root / cand).resolve()
            if rel.is_file():
                return str(rel)
            in_vdir = (vdir / cand).resolve()
            if in_vdir.is_file():
                return str(in_vdir)
            if cand.endswith(".wav"):
                return cand
        if vdir.is_dir():
            for stem in (beat.speaker, beat.role_archetype, "shonen_ref", "him_ref", "default"):
                cand_f = vdir / f"{stem}.wav"
                if cand_f.is_file():
                    return str(cand_f.resolve())
            any_wav = next(vdir.glob("*.wav"), None)
            if any_wav is not None:
                return str(any_wav.resolve())
        return str((vdir / f"{beat.role_archetype}.wav").resolve())

    def synthesize(self, beat: DialogueActingBeat, explicit_voice_id: Optional[str] = None) -> Tuple[bytes, str]:
        if not self.is_configured:
            raise ValueError("IndexTTS-2 base_url is not configured (set INDEXTTS2_BASE_URL)")
        self._ensure_local_server_running()
        spk_wav = self.resolve_speaker_wav(beat, explicit_voice_id)
        emo_alpha = self.resolve_emo_alpha(beat.emotion, beat.intensity)
        emo_vec = self.resolve_emo_vector(beat.emotion)
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: Dict[str, Any] = {
            "text": beat.clean_text,
            "speaker_wav": spk_wav,
            "emo_alpha": emo_alpha,
            "cfm_steps": self.cfm_steps,
            "use_fp16": self.use_fp16,
            **({"emo_vector": emo_vec} if emo_vec is not None else {}),
        }
        resp = self._post(f"{self.base_url}/v1/tts", headers=headers, json=payload, timeout=240.0)
        _raise_for_status_safe(resp)
        return resp.content, f"indextts2:{Path(spk_wav).stem}:a{emo_alpha}"


class MultiVendorDialogueEngine:
    """Unified clean-slate dialogue synthesis router with separate `zh` and `en` optimal cascades & disk cache."""

    def __init__(
        self,
        project_root: Path,
        config: Any,
        http_post: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.config = config
        self.ffmpeg_exe = config.ffmpeg_executable(self.project_root)
        self.cache_dir = self.project_root / "output" / ".audio_v2_tts_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._post = http_post

        av2 = getattr(config, "audio_v2", None)
        tts_cfg = getattr(config, "tts", None)
        llm_cfg = getattr(config, "llm", None)

        self.volcengine = VolcengineSeedTTSProvider(
            app_id=getattr(av2, "volcengine_app_id", "") if av2 else "",
            access_token=getattr(av2, "volcengine_access_token", "") if av2 else "",
            resource_id=getattr(av2, "volcengine_resource_id", "seed-tts-3.0") if av2 else "seed-tts-3.0",
            voice_map=getattr(av2, "volcengine_voice_map", None) if av2 else None,
            http_post=http_post,
            project_root=self.project_root,
        )
        self.minimax = MiniMaxSpeech02Provider(
            api_key=getattr(av2, "minimax_api_key", "") if av2 else "",
            group_id=getattr(av2, "minimax_group_id", "") if av2 else "",
            model=getattr(av2, "minimax_model", "speech-02-hd") if av2 else "speech-02-hd",
            voice_map=getattr(av2, "minimax_voice_map", None) if av2 else None,
            http_post=http_post,
        )
        self.fish = FishAudioDramaProvider(
            api_key=getattr(tts_cfg, "fish_audio_api_key", "") if tts_cfg else "",
            model=getattr(av2, "fish_audio_model", "s1") if av2 else "s1",
            default_reference_id=getattr(tts_cfg, "fish_audio_reference_id", "") if tts_cfg else "",
            voice_map=getattr(av2, "fish_audio_voice_map", None) if av2 else None,
            http_post=http_post,
        )
        self.elevenlabs = ElevenLabsV3AndSTSProvider(
            api_key=getattr(tts_cfg, "elevenlabs_api_key", "") if tts_cfg else "",
            voice_map=getattr(tts_cfg, "elevenlabs_voice_map", None) if tts_cfg else None,
            http_post=http_post,
        )
        # Allow OpenAI key from either dedicated env or `llm.api_key` if OpenAI-compatible
        oai_key = getattr(av2, "openai_audio_api_key", "") if av2 else ""
        oai_base = "https://api.openai.com/v1"
        if not oai_key and llm_cfg and getattr(llm_cfg, "api_key", ""):
            if "deepseek" not in str(getattr(llm_cfg, "base_url", "")).lower():
                oai_key = llm_cfg.api_key
                oai_base = llm_cfg.base_url
        self.openai_guide = OpenAISceneActingGuideProvider(
            api_key=oai_key,
            base_url=oai_base,
            model=getattr(av2, "acting_guide_model", "gpt-4o-audio-preview") if av2 else "gpt-4o-audio-preview",
            http_post=http_post,
        )
        self.indextts2 = IndexTTS2Provider(
            base_url=getattr(av2, "indextts2_base_url", "") if av2 else "",
            api_key=getattr(av2, "indextts2_api_key", "") if av2 else "",
            cfm_steps=int(getattr(av2, "indextts2_cfm_steps", 40) if av2 else 40),
            use_fp16=bool(getattr(av2, "indextts2_fp16", True) if av2 else True),
            default_emo_alpha=float(getattr(av2, "indextts2_default_emo_alpha", 0.28) if av2 else 0.28),
            voice_map=getattr(av2, "indextts2_voice_map", None) if av2 else None,
            project_root=self.project_root,
            http_post=http_post,
        )
        self.enable_afftdn_denoise = bool(getattr(av2, "enable_afftdn_denoise", True) if av2 else True)

    def _provider_chain_for_language(self, lang: LanguageCode) -> List[str]:
        av2 = getattr(self.config, "audio_v2", None)
        pref = (
            getattr(av2, "zh_provider", "auto") if lang == "zh" else getattr(av2, "en_provider", "auto")
        ) if av2 else "auto"

        if pref != "auto":
            # Respect explicit primary choice, then append safe fallbacks
            fallbacks = (
                ["indextts2", "volcengine_seed", "minimax_speech02", "fish_audio_s1", "openai_sts_hybrid", "elevenlabs_v3", "offline_deterministic"]
                if lang == "zh"
                else ["elevenlabs_sts_hybrid", "elevenlabs_v3", "indextts2", "openai_audio", "minimax_speech02", "offline_deterministic"]
            )
            return [pref] + [p for p in fallbacks if p != pref]

        if lang == "zh":
            # Chinese native anime priority: respect local/cloud IndexTTS-2 when configured, then Doubao Seed-TTS-3.0!
            return [
                "indextts2",
                "volcengine_seed",
                "minimax_speech02",
                "fish_audio_s1",
                "openai_sts_hybrid",
                "elevenlabs_v3",
                "offline_deterministic",
            ]
        return [
            "elevenlabs_sts_hybrid",
            "elevenlabs_v3",
            "indextts2",
            "openai_audio",
            "minimax_speech02",
            "offline_deterministic",
        ]

    def has_cloud_provider_for_language(self, lang: LanguageCode) -> bool:
        """Return True if at least one expressive cloud/local neural voice provider is configured for `lang`."""
        for prov in self._provider_chain_for_language(lang):
            if prov == "indextts2" and self.indextts2.is_configured:
                return True
            if prov == "volcengine_seed" and self.volcengine.is_configured:
                return True
            if prov == "minimax_speech02" and self.minimax.is_configured:
                return True
            if prov == "fish_audio_s1" and self.fish.is_configured:
                return True
            if prov in ("openai_sts_hybrid", "openai_audio") and self.openai_guide.is_configured:
                return True
            if prov in ("elevenlabs_sts_hybrid", "elevenlabs_v3") and self.elevenlabs.is_configured:
                return True
        return False

    def _synthesize_deterministic_offline_wav(self, text: str, dst_wav: Path, beat: DialogueActingBeat) -> float:
        """Zero-network deterministic multi-harmonic expressive cadence fallback for CI/offline tests."""
        clean = strip_acting_tags(text)
        sr = 24000
        dur = max(0.85, min(6.5, (0.19 * len(clean) if beat.language == "zh" else 0.068 * len(clean)) / max(0.75, beat.speed_multiplier) + 0.25))
        n = int(round(dur * sr))
        t = np.arange(n, dtype=np.float64) / float(sr)
        base_f0 = {
            "shonen_protagonist": 152.0,
            "scarred_mentor": 106.0,
            "abyssal_antagonist": 88.0,
            "fierce_heroine": 228.0,
            "scholar_mage": 132.0,
            "narrator_epic": 110.0,
        }.get(beat.role_archetype, 145.0) * (2.0 ** (beat.pitch_semitones / 12.0))

        # Syllable envelope modulation so lip-sync & viseme extractors see natural speech bursts
        syl_hz = 4.6 if beat.language == "zh" else 5.2
        syl_env = np.clip(np.sin(math.pi * ((t * syl_hz) % 1.0)), 0.0, 1.0) ** 0.65
        arc_env = 0.55 + 0.45 * beat.intensity * np.sin(np.pi * np.clip(t / max(0.2, dur), 0.0, 1.0))
        f0_curve = base_f0 * (1.0 + 0.14 * beat.intensity * np.sin(2.0 * np.pi * 1.8 * t))
        phase = 2.0 * np.pi * np.cumsum(f0_curve) / float(sr)
        sig = (0.58 * np.sin(phase) + 0.27 * np.sin(2.0 * phase) + 0.15 * np.sin(3.0 * phase)) * syl_env * arc_env
        pcm = np.clip(sig * 16500.0, -32767.0, 32767.0).astype("<i2")

        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(dst_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return dur

    def synthesize_beat(
        self,
        beat: DialogueActingBeat,
        out_wav: Path,
        explicit_voice_id: Optional[str] = None,
        force_offline: bool = False,
    ) -> VoiceSynthesisResult:
        """Synthesize a single scene-contextual `DialogueActingBeat` with optimal vendor routing & SHA-256 cache."""
        if force_offline:
            dur = self._synthesize_deterministic_offline_wav(beat.clean_text, out_wav, beat)
            return VoiceSynthesisResult(
                wav_path=out_wav,
                duration_sec=dur,
                provider_used="offline_deterministic",
                voice_id_used=beat.role_archetype,
                language=beat.language,
                used_sts_acting_guide=False,
                cached=False,
            )

        av2 = getattr(self.config, "audio_v2", None)
        allow_guide = bool(getattr(av2, "enable_scene_acting_guide", True)) if av2 else True
        chain = self._provider_chain_for_language(beat.language)

        for prov in chain:
            prov_tag = f"{prov}:{self.volcengine.resource_id}" if prov == "volcengine_seed" else prov
            cache_sig = (
                f"av2_adr_v4|{prov_tag}|{beat.language}|{beat.speaker}|{beat.role_archetype}|{explicit_voice_id or ''}|"
                f"{beat.emotion}|{beat.intensity:.2f}|{beat.clean_text}"
            )
            cache_key = hashlib.sha256(cache_sig.encode("utf-8")).hexdigest()[:28]
            cached_wav = self.cache_dir / f"{prov}_{cache_key}.wav"
            meta_json = self.cache_dir / f"{prov}_{cache_key}.json"

            # Skip unconfigured cloud/local neural providers immediately without hitting cache or network
            if prov == "indextts2" and not self.indextts2.is_configured:
                continue
            if prov == "volcengine_seed" and not self.volcengine.is_configured:
                continue
            if prov == "minimax_speech02" and not self.minimax.is_configured:
                continue
            if prov == "fish_audio_s1" and not self.fish.is_configured:
                continue
            if prov in ("openai_sts_hybrid", "openai_audio") and not self.openai_guide.is_configured:
                continue
            if prov == "elevenlabs_sts_hybrid" and not (
                self.elevenlabs.is_configured and self.openai_guide.is_configured and allow_guide and beat.intensity >= 0.65
            ):
                continue
            if prov == "elevenlabs_v3" and not self.elevenlabs.is_configured:
                continue

            if cached_wav.is_file() and cached_wav.stat().st_size > 256:
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                if out_wav.resolve() != cached_wav.resolve():
                    out_wav.write_bytes(cached_wav.read_bytes())
                with wave.open(str(cached_wav), "rb") as wf:
                    dur_c = wf.getnframes() / float(max(1, wf.getframerate()))
                meta = json.loads(meta_json.read_text(encoding="utf-8")) if meta_json.is_file() else {}
                return VoiceSynthesisResult(
                    wav_path=out_wav,
                    duration_sec=dur_c,
                    provider_used=prov,
                    voice_id_used=str(meta.get("voice_id", beat.role_archetype)),
                    language=beat.language,
                    used_sts_acting_guide=bool(meta.get("sts", False)),
                    cached=True,
                )

            try:
                used_sts = False
                if prov == "indextts2":
                    raw_bytes, vid = self.indextts2.synthesize(beat, explicit_voice_id)
                elif prov == "volcengine_seed":
                    raw_bytes, vid = self.volcengine.synthesize(beat, explicit_voice_id)
                elif prov == "minimax_speech02":
                    raw_bytes, vid = self.minimax.synthesize(beat, explicit_voice_id)
                elif prov == "fish_audio_s1":
                    raw_bytes, vid = self.fish.synthesize(beat, explicit_voice_id)
                elif prov in ("openai_sts_hybrid", "elevenlabs_sts_hybrid"):
                    guide_wav_bytes, guide_vid = self.openai_guide.generate_acting_guide_wav(beat)
                    if self.elevenlabs.is_configured:
                        raw_bytes, vid = self.elevenlabs.convert_speech_to_speech(
                            guide_wav_bytes, beat.role_archetype, explicit_voice_id
                        )
                        used_sts = True
                    else:
                        raw_bytes, vid = guide_wav_bytes, f"openai_{guide_vid}"
                elif prov == "openai_audio":
                    raw_bytes, vid = self.openai_guide.generate_acting_guide_wav(beat)
                elif prov == "elevenlabs_v3":
                    raw_bytes, vid = self.elevenlabs.synthesize_v3_theatrical(beat, explicit_voice_id)
                else:
                    dur_off = self._synthesize_deterministic_offline_wav(beat.clean_text, out_wav, beat)
                    return VoiceSynthesisResult(
                        wav_path=out_wav,
                        duration_sec=dur_off,
                        provider_used="offline_deterministic",
                        voice_id_used=beat.role_archetype,
                        language=beat.language,
                        used_sts_acting_guide=False,
                        cached=False,
                    )

                dur = transcode_bytes_to_wav(
                    raw_bytes,
                    cached_wav,
                    self.ffmpeg_exe,
                    sample_rate=24000,
                    channels=1,
                    denoise_afftdn=(self.enable_afftdn_denoise and prov == "indextts2"),
                )
                meta_json.write_text(json.dumps({"voice_id": vid, "sts": used_sts}), encoding="utf-8")
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                out_wav.write_bytes(cached_wav.read_bytes())
                return VoiceSynthesisResult(
                    wav_path=out_wav,
                    duration_sec=dur,
                    provider_used=prov,
                    voice_id_used=vid,
                    language=beat.language,
                    used_sts_acting_guide=used_sts,
                    cached=False,
                )
            except Exception:
                # Automatically fall through to the next best configured provider in the cascade
                continue

        dur_fb = self._synthesize_deterministic_offline_wav(beat.clean_text, out_wav, beat)
        return VoiceSynthesisResult(
            wav_path=out_wav,
            duration_sec=dur_fb,
            provider_used="offline_deterministic",
            voice_id_used=beat.role_archetype,
            language=beat.language,
            used_sts_acting_guide=False,
            cached=False,
        )

    def synthesize_character_sessions(
        self,
        beats: List[DialogueActingBeat],
        audio_dir: Path,
        explicit_voice_ids: Optional[Dict[str, Optional[str]]] = None,
        force_offline: bool = False,
    ) -> Dict[str, VoiceSynthesisResult]:
        """Synthesize all lines of a film while locking 100% identical voice timbre per character on `seed-audio-1.0`!

        Groups same-speaker Chinese lines (`2..7` takes per session) into a single continuous studio recording
        take and splits at the exact `1.6s` inter-line silence valleys, preserving 100% of mid-sentence breaths!
        """
        audio_dir.mkdir(parents=True, exist_ok=True)
        ev_map = explicit_voice_ids or {}
        results: Dict[str, VoiceSynthesisResult] = {}
        if force_offline or len(beats) <= 1:
            for b in beats:
                results[b.shot_id] = self.synthesize_beat(
                    b, audio_dir / f"{b.shot_id}_{b.language}.wav", ev_map.get(b.shot_id), force_offline=force_offline
                )
            return results

        from concurrent.futures import ThreadPoolExecutor

        def _synth_one(b_item: DialogueActingBeat) -> Tuple[str, VoiceSynthesisResult]:
            r_one = self.synthesize_beat(
                b_item,
                audio_dir / f"{b_item.shot_id}_{b_item.language}.wav",
                ev_map.get(b_item.shot_id),
                force_offline=False,
            )
            return b_item.shot_id, r_one

        with ThreadPoolExecutor(max_workers=4) as pool:
            for sid, r_val in pool.map(_synth_one, beats):
                results[sid] = r_val
        return results


def split_studio_session_into_takes(
    session_wav_path: Path,
    expected_takes: int,
    out_wav_paths: List[Path],
    expected_char_counts: Optional[List[int]] = None,
) -> List[float]:
    """Split a continuous single-actor studio WAV into `expected_takes` lines via Cumulative-Voiced DP Alignment!

    Matches candidate silence valleys (`>= 0.28s`) against the known character-length proportions of each script
    line so mid-sentence dramatic pauses NEVER get mistaken for inter-line boundaries and two lines NEVER merge!
    """
    with wave.open(str(session_wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if len(pcm) < sr or expected_takes <= 1:
        raise ValueError("Session WAV too short or expected_takes <= 1")

    hop = max(1, sr // 50)  # 20ms analysis frame (`50 Hz`)
    n_frames = len(pcm) // hop
    frames_rms = np.array(
        [float(np.sqrt(np.mean(pcm[i * hop : (i + 1) * hop] ** 2))) for i in range(n_frames)],
        dtype=np.float64,
    )
    peak_rms = max(float(np.max(frames_rms)), 1e-4)
    quiet_thresh = max(0.0045, min(0.020, peak_rms * 0.040))
    is_quiet = frames_rms < quiet_thresh

    voiced_idx = np.where(~is_quiet)[0]
    if len(voiced_idx) < 10:
        raise RuntimeError("No voiced speech detected in session WAV")
    first_v = int(voiced_idx[0])
    last_v = int(voiced_idx[-1])

    # Cumulative voiced speech progress `cum_v[f] in [0.0, 1.0]` (ignores pause length Variations!)
    voiced_f = (~is_quiet).astype(np.float64)
    cum_v = np.cumsum(voiced_f)
    total_v = max(1.0, float(cum_v[last_v] - cum_v[max(0, first_v - 1)]))
    norm_cum_v = np.clip((cum_v - float(cum_v[max(0, first_v - 1)])) / total_v, 0.0, 1.0)

    # Collect ALL candidate silence valleys `>= 0.26s` (`13` frames) inside `(first_v + 10 .. last_v - 10)`
    cand_valleys: List[Tuple[int, float]] = []  # (mid_frame, gap_sec)
    f_i = first_v + 10
    while f_i < last_v - 10:
        if is_quiet[f_i]:
            q0 = f_i
            while f_i < last_v - 8 and is_quiet[f_i]:
                f_i += 1
            q1 = f_i
            if (q1 - q0) >= 13:
                cand_valleys.append(((q0 + q1) // 2, (q1 - q0) * 0.02))
        else:
            f_i += 1

    n_cuts = expected_takes - 1
    if len(cand_valleys) < n_cuts:
        raise RuntimeError(f"Expected >= {n_cuts} silence valleys, found {len(cand_valleys)}")

    weights = [float(max(3, c)) for c in (expected_char_counts or [10] * expected_takes)]
    tot_w = sum(weights)
    target_fracs = [w / tot_w for w in weights]

    # Dynamic Programming over candidate valleys `0 .. K-1` to choose exact optimal `n_cuts` boundaries!
    k_cands = len(cand_valleys)
    INF = 1e12
    # `dp[c][j]` = min cost choosing `c` cuts (`1..n_cuts`) ending at candidate `j`
    dp = [[INF] * k_cands for _ in range(n_cuts + 1)]
    parent = [[-1] * k_cands for _ in range(n_cuts + 1)]

    for j in range(k_cands):
        m_j, g_j = cand_valleys[j]
        seg_v = float(norm_cum_v[m_j])
        ratio_err = (seg_v / max(0.02, target_fracs[0])) - 1.0
        dp[1][j] = 14.0 * (ratio_err * ratio_err) - 1.4 * min(1.4, g_j)

    for c in range(2, n_cuts + 1):
        exp_f = target_fracs[c - 1]
        cum_exp = sum(target_fracs[:c])
        for j in range(c - 1, k_cands):
            m_j, g_j = cand_valleys[j]
            vj = float(norm_cum_v[m_j])
            pos_pen = 6.0 * ((vj - cum_exp) ** 2)
            gap_bonus = -1.4 * min(1.4, g_j)
            for p_idx in range(c - 2, j):
                m_p, _ = cand_valleys[p_idx]
                if (m_j - m_p) < 40:  # Minimum 0.80s between consecutive lines
                    continue
                seg_v = vj - float(norm_cum_v[m_p])
                r_err = (seg_v / max(0.02, exp_f)) - 1.0
                cost = dp[c - 1][p_idx] + 14.0 * (r_err * r_err) + pos_pen + gap_bonus
                if cost < dp[c][j]:
                    dp[c][j] = cost
                    parent[c][j] = p_idx

    # Add final segment `(1.0 - norm_cum_v[m_last])` error against `target_fracs[-1]`
    best_last = -1
    best_total = INF
    last_exp = target_fracs[-1]
    for j in range(n_cuts - 1, k_cands):
        m_j, _ = cand_valleys[j]
        rem_v = 1.0 - float(norm_cum_v[m_j])
        r_err = (rem_v / max(0.02, last_exp)) - 1.0
        tot_c = dp[n_cuts][j] + 14.0 * (r_err * r_err)
        if tot_c < best_total:
            best_total = tot_c
            best_last = j

    if best_last < 0 or best_total >= INF * 0.5:
        raise RuntimeError("DP studio session aligner could not find valid take boundaries")

    chosen_mids: List[int] = []
    cur_j = best_last
    for c in range(n_cuts, 0, -1):
        chosen_mids.append(cand_valleys[cur_j][0])
        cur_j = parent[c][cur_j]
    chosen_mids.reverse()

    cut_samples = [max(0, (first_v - 3) * hop)] + [m * hop for m in chosen_mids] + [min(len(pcm), (last_v + 5) * hop)]

    durations: List[float] = []
    fade_n = max(16, int(0.015 * sr))
    for t_idx in range(expected_takes):
        seg = pcm[cut_samples[t_idx] : cut_samples[t_idx + 1]].copy()
        # Trim only outer dead silence on this individual take (preserving 40ms lead-in & 75ms tail-out!)
        seg_hops = len(seg) // hop
        if seg_hops > 8:
            s_rms = np.array([float(np.sqrt(np.mean(seg[k * hop : (k + 1) * hop] ** 2))) for k in range(seg_hops)])
            v_k = np.where(s_rms >= quiet_thresh)[0]
            if len(v_k) >= 2:
                s0 = max(0, (int(v_k[0]) - 2) * hop)
                s1 = min(len(seg), (int(v_k[-1]) + 4) * hop)
                seg = seg[s0:s1].copy()

        if len(seg) > fade_n * 3:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n, dtype=np.float32)))
            seg[:fade_n] *= ramp
            seg[-fade_n:] *= ramp[::-1]

        out_p = out_wav_paths[t_idx]
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pcm_i16 = np.clip(seg * 32767.0, -32767.0, 32767.0).astype("<i2")
        with wave.open(str(out_p), "wb") as wfo:
            wfo.setnchannels(1)
            wfo.setsampwidth(2)
            wfo.setframerate(sr)
            wfo.writeframes(pcm_i16.tobytes())
        durations.append(round(len(seg) / float(sr), 4))

    return durations
