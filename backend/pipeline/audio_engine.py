"""TTS voiceover, lip-sync amplitude extraction, and ASS/SRT subtitle engine.

Supports:
- Free zero-config `edge-tts` (default, with word-level boundary timestamps)
- BYOK `elevenlabs` and `fish_audio` REST APIs (auto-fallback to `edge_tts` if keys missing)
- Deterministic offline WAV synthesizer fallback when network TTS is unavailable

Strictly overwrites each spoken shot's `duration_sec` based on actual audio duration
plus padding, and populates `dialogue.audio_path` and `dialogue.lip_sync_frames`.
"""

from __future__ import annotations

import asyncio
import math
import struct
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.config import AppConfig, PROJECT_ROOT
from backend.pipeline.asset_packs import AssetPackRegistry
from backend.schemas import ProjectScript, Shot

EMOTION_VOICE_RATE: Dict[str, str] = {
    "neutral": "+0%",
    "happy": "+8%",
    "angry": "+12%",
    "surprised": "+10%",
    "sad": "-10%",
}

EMOTION_VOICE_PITCH: Dict[str, str] = {
    "neutral": "+0Hz",
    "happy": "+6Hz",
    "angry": "-4Hz",
    "surprised": "+10Hz",
    "sad": "-6Hz",
}


@dataclass
class WordTiming:
    text: str
    start_sec: float
    end_sec: float


@dataclass
class ShotAudioTrack:
    shot_id: int
    start_offset_sec: float
    duration_sec: float
    audio_path: Optional[Path]
    word_timings: List[WordTiming] = field(default_factory=list)


@dataclass
class AudioPipelineResult:
    script: ProjectScript
    tracks: List[ShotAudioTrack]
    ass_path: Path
    srt_path: Path


def extract_lip_sync_from_wav(wav_path: Path, fps: int, total_duration_sec: Optional[float] = None) -> Tuple[List[float], float]:
    """Extract normalized [0.0, 1.0] per-frame RMS amplitude envelope from a PCM WAV file.

    Returns `(lip_sync_frames, actual_wav_duration_sec)`.
    """
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw_bytes = wf.readframes(nframes)

    if framerate <= 0 or nframes <= 0:
        return ([0.0], 0.0)

    actual_duration = nframes / float(framerate)
    target_duration = max(actual_duration, total_duration_sec or actual_duration)
    total_video_frames = max(1, round(target_duration * fps))

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}")

    total_samples = len(raw_bytes) // 2
    samples = struct.unpack(f"<{total_samples}h", raw_bytes)
    if channels > 1:
        mono = [
            sum(samples[i : i + channels]) / float(channels)
            for i in range(0, len(samples), channels)
        ]
    else:
        mono = [float(s) for s in samples]

    samples_per_frame = max(1, int(round(framerate / float(fps))))
    rms_values: List[float] = []

    for frame_idx in range(total_video_frames):
        start_s = frame_idx * samples_per_frame
        end_s = min(len(mono), start_s + samples_per_frame)
        if start_s >= len(mono) or end_s <= start_s:
            rms_values.append(0.0)
            continue
        window = mono[start_s:end_s]
        mean_sq = sum(x * x for x in window) / float(len(window))
        rms_values.append(math.sqrt(mean_sq))

    peak = max(rms_values) if rms_values else 0.0
    if peak < 1e-6:
        return ([0.0] * total_video_frames, actual_duration)

    # Normalize with light noise gate and 3-tap smoothing for natural blocky jaw motion
    normalized: List[float] = []
    for val in rms_values:
        ratio = val / peak
        if ratio < 0.06:
            ratio = 0.0
        normalized.append(min(1.0, max(0.0, ratio)))

    smoothed: List[float] = []
    for i, val in enumerate(normalized):
        prev_v = normalized[i - 1] if i > 0 else val
        next_v = normalized[i + 1] if i + 1 < len(normalized) else val
        s_val = round(min(1.0, max(0.0, 0.2 * prev_v + 0.6 * val + 0.2 * next_v)), 4)
        smoothed.append(s_val)

    return smoothed, actual_duration


def synthesize_fallback_wav(text: str, out_wav: Path, sample_rate: int = 24000) -> Tuple[float, List[WordTiming]]:
    """Generate a deterministic spoken-cadence PCM WAV when offline/no network TTS."""
    words = [w for w in text.strip().split() if w]
    if not words:
        words = ["..."]

    word_timings: List[WordTiming] = []
    frames_pcm: List[int] = []
    cursor_sec = 0.05

    # Leading 50ms silence
    frames_pcm.extend([0] * int(sample_rate * 0.05))

    for idx, word in enumerate(words):
        dur = max(0.18, min(0.65, 0.065 * len(word) + 0.12))
        n_samples = int(sample_rate * dur)
        base_freq = 165.0 + (idx % 5) * 18.0
        for s in range(n_samples):
            t = s / float(sample_rate)
            env = math.sin(math.pi * (s / float(max(1, n_samples - 1)))) ** 0.7
            # Voiced formant-like harmonic blend
            val = (
                0.55 * math.sin(2.0 * math.pi * base_freq * t)
                + 0.30 * math.sin(2.0 * math.pi * (base_freq * 2.1) * t)
                + 0.15 * math.sin(2.0 * math.pi * (base_freq * 3.4) * t)
            )
            frames_pcm.append(int(max(-32767, min(32767, val * env * 14000.0))))

        word_timings.append(WordTiming(text=word, start_sec=cursor_sec, end_sec=cursor_sec + dur))
        cursor_sec += dur

        gap = 0.06
        frames_pcm.extend([0] * int(sample_rate * gap))
        cursor_sec += gap

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(frames_pcm)}h", *frames_pcm))

    actual_duration = len(frames_pcm) / float(sample_rate)
    return actual_duration, word_timings


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100.0)))
    hrs, rem = divmod(cs_total, 360_000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hrs:d}:{mins:02d}:{secs:02d}.{cs:02d}"


def build_srt_content(script: ProjectScript, tracks: List[ShotAudioTrack]) -> str:
    lines: List[str] = []
    cue_idx = 1
    track_map = {t.shot_id: t for t in tracks}
    for shot in script.shots:
        if not shot.dialogue:
            continue
        track = track_map[shot.shot_id]
        start_s = track.start_offset_sec
        end_s = start_s + max(0.2, track.duration_sec - 0.1)
        lines.append(str(cue_idx))
        lines.append(f"{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}")
        lines.append(f"{shot.dialogue.character}: {shot.dialogue.text}")
        lines.append("")
        cue_idx += 1
    return "\n".join(lines)


def build_ass_content(
    script: ProjectScript,
    tracks: List[ShotAudioTrack],
    font_name: str = "Mojangles",
    primary_color: str = "&H00FFFFFF",
) -> str:
    width, height = script.resolution
    font_size = max(28, int(round(min(width, height) * 0.052)))
    margin_v = max(48, int(round(height * 0.12)))

    header = [
        "[Script Info]",
        f"Title: {script.title}",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font_name},{font_size},{primary_color},&H0000D7FF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,4,2,2,40,40,{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    track_map = {t.shot_id: t for t in tracks}
    events: List[str] = []
    for shot in script.shots:
        if not shot.dialogue:
            continue
        track = track_map[shot.shot_id]
        start_s = track.start_offset_sec
        end_s = start_s + max(0.2, track.duration_sec - 0.1)
        safe_text = shot.dialogue.text.replace("\n", "\\N")
        events.append(
            f"Dialogue: 0,{format_ass_timestamp(start_s)},{format_ass_timestamp(end_s)},"
            f"Default,{shot.dialogue.character},0,0,0,,{{\\b1}}{safe_text}"
        )

    return "\n".join(header + events) + "\n"


class AudioEngine:
    """Generates voiceovers, aligns lip-sync frames, updates shot durations, and writes subtitles."""

    def __init__(
        self,
        config: AppConfig,
        project_root: Path = PROJECT_ROOT,
        shot_padding_sec: float = 0.35,
        allow_offline_fallback: bool = True,
    ) -> None:
        self.config = config
        self.project_root = project_root.resolve()
        self.shot_padding_sec = max(0.0, shot_padding_sec)
        self.allow_offline_fallback = allow_offline_fallback

    @property
    def ffmpeg_exe(self) -> Path:
        return self.config.ffmpeg_executable(self.project_root)

    def _detect_font_name(self) -> str:
        fonts_dir = self.project_root / "assets" / "fonts"
        if fonts_dir.is_dir():
            for ttf in sorted(fonts_dir.glob("*.ttf")):
                return ttf.stem
        return "Arial"

    def _convert_to_wav(self, src_audio: Path, dst_wav: Path) -> bool:
        if not self.ffmpeg_exe.is_file():
            return False
        cmd = [
            str(self.ffmpeg_exe),
            "-y",
            "-i",
            str(src_audio),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        return proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 44

    async def _synthesize_edge_tts(
        self,
        text: str,
        emotion: str,
        out_mp3: Path,
    ) -> List[WordTiming]:
        import edge_tts  # type: ignore[import-not-found]

        voice = self.config.tts.edge_voice
        rate = EMOTION_VOICE_RATE.get(emotion, "+0%")
        pitch = EMOTION_VOICE_PITCH.get(emotion, "+0Hz")
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)

        word_timings: List[WordTiming] = []
        audio_chunks: List[bytes] = []
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_chunks.append(chunk["data"])
            elif ctype == "WordBoundary":
                start_s = float(chunk["offset"]) / 10_000_000.0
                dur_s = float(chunk["duration"]) / 10_000_000.0
                word_timings.append(WordTiming(text=str(chunk["text"]), start_sec=start_s, end_sec=start_s + dur_s))

        if not audio_chunks:
            raise RuntimeError("edge-tts returned empty audio stream")
        out_mp3.write_bytes(b"".join(audio_chunks))
        return word_timings

    def _synthesize_elevenlabs(self, text: str, out_mp3: Path) -> None:
        api_key = self.config.tts.elevenlabs_api_key
        voice_id = self.config.tts.elevenlabs_voice_id
        if not api_key or not voice_id:
            raise RuntimeError("ElevenLabs API key or voice_id not configured")
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        headers = {"xi-api-key": api_key, "Accept": "audio/mpeg", "Content-Type": "application/json"}
        payload = {"text": text, "model_id": "eleven_multilingual_v2"}
        resp = httpx.post(url, headers=headers, json=payload, timeout=45.0)
        resp.raise_for_status()
        out_mp3.write_bytes(resp.content)

    def _synthesize_fish_audio(self, text: str, out_mp3: Path) -> None:
        api_key = self.config.tts.fish_audio_api_key
        ref_id = self.config.tts.fish_audio_reference_id
        if not api_key:
            raise RuntimeError("Fish Audio API key not configured")
        url = "https://api.fish.audio/v1/tts"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload: Dict[str, Any] = {"text": text, "format": "mp3"}
        if ref_id:
            payload["reference_id"] = ref_id
        resp = httpx.post(url, headers=headers, json=payload, timeout=45.0)
        resp.raise_for_status()
        out_mp3.write_bytes(resp.content)

    def _generate_shot_wav(
        self,
        shot: Shot,
        audio_dir: Path,
        force_offline: bool = False,
    ) -> Tuple[Path, float, List[WordTiming]]:
        assert shot.dialogue is not None
        wav_path = audio_dir / f"shot_{shot.shot_id:03d}.wav"
        mp3_path = audio_dir / f"shot_{shot.shot_id:03d}.mp3"

        if force_offline:
            dur, timings = synthesize_fallback_wav(shot.dialogue.text, wav_path)
            return wav_path, dur, timings

        provider = self.config.tts.provider
        word_timings: List[WordTiming] = []
        tts_succeeded = False

        try:
            if provider == "elevenlabs" and self.config.tts.elevenlabs_api_key:
                self._synthesize_elevenlabs(shot.dialogue.text, mp3_path)
                tts_succeeded = True
            elif provider == "fish_audio" and self.config.tts.fish_audio_api_key:
                self._synthesize_fish_audio(shot.dialogue.text, mp3_path)
                tts_succeeded = True
            else:
                word_timings = asyncio.run(
                    self._synthesize_edge_tts(shot.dialogue.text, shot.dialogue.emotion, mp3_path)
                )
                tts_succeeded = True
        except Exception:
            if not self.allow_offline_fallback:
                raise

        if tts_succeeded and mp3_path.is_file():
            if self._convert_to_wav(mp3_path, wav_path):
                with wave.open(str(wav_path), "rb") as wf:
                    dur = wf.getnframes() / float(wf.getframerate())
                return wav_path, dur, word_timings

        if self.allow_offline_fallback:
            dur, timings = synthesize_fallback_wav(shot.dialogue.text, wav_path)
            return wav_path, dur, timings

        raise RuntimeError(
            f"Unable to produce WAV for shot {shot.shot_id}: portable ffmpeg missing at {self.ffmpeg_exe}"
        )

    def process_script(
        self,
        script: ProjectScript,
        job_output_dir: Path,
        force_offline: bool = False,
    ) -> AudioPipelineResult:
        """Synthesize dialogue, update shot durations & lip-sync frames, and write ASS/SRT."""
        audio_dir = (job_output_dir / "audio").resolve()
        audio_dir.mkdir(parents=True, exist_ok=True)

        updated_script = script.model_copy(deep=True)
        tracks: List[ShotAudioTrack] = []
        cursor_sec = 0.0

        for shot in updated_script.shots:
            if shot.dialogue is not None:
                wav_path, actual_dur, timings = self._generate_shot_wav(
                    shot=shot,
                    audio_dir=audio_dir,
                    force_offline=force_offline,
                )
                new_duration = round(max(0.5, actual_dur + self.shot_padding_sec), 3)
                # Ensure any existing SFX offsets remain valid within updated shot duration
                if shot.sfx:
                    max_sfx = max(ev.offset_sec for ev in shot.sfx)
                    if max_sfx > new_duration:
                        new_duration = round(max_sfx + 0.25, 3)

                lip_sync_frames, _ = extract_lip_sync_from_wav(
                    wav_path=wav_path,
                    fps=updated_script.fps,
                    total_duration_sec=new_duration,
                )
                shot.duration_sec = new_duration
                shot.dialogue.audio_path = str(wav_path)
                shot.dialogue.lip_sync_frames = lip_sync_frames

                tracks.append(
                    ShotAudioTrack(
                        shot_id=shot.shot_id,
                        start_offset_sec=cursor_sec,
                        duration_sec=new_duration,
                        audio_path=wav_path,
                        word_timings=timings,
                    )
                )
                cursor_sec += new_duration
            else:
                tracks.append(
                    ShotAudioTrack(
                        shot_id=shot.shot_id,
                        start_offset_sec=cursor_sec,
                        duration_sec=shot.duration_sec,
                        audio_path=None,
                    )
                )
                cursor_sec += shot.duration_sec

        # Re-validate updated script against Pydantic v2 contract
        validated_script = ProjectScript.model_validate(updated_script.model_dump())

        pack = AssetPackRegistry(self.project_root).get_pack(validated_script.asset_pack)
        srt_path = job_output_dir.resolve() / "subtitles.srt"
        ass_path = job_output_dir.resolve() / "subtitles.ass"
        srt_path.write_text(build_srt_content(validated_script, tracks), encoding="utf-8")
        ass_path.write_text(
            build_ass_content(
                validated_script,
                tracks,
                font_name=pack.detect_font_name(),
                primary_color=pack.manifest.subtitle_color,
            ),
            encoding="utf-8",
        )

        return AudioPipelineResult(
            script=validated_script,
            tracks=tracks,
            ass_path=ass_path,
            srt_path=srt_path,
        )
