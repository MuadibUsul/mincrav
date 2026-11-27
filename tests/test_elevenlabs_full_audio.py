"""Integration Test Suite for ElevenLabs Full-Stack Cinema Audio (`TTS + SFX + Music + Quota + Smart Cache`)."""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path
from typing import Any, Dict

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api_v1.router import create_v1_router
from backend.audio import (
    DEFAULT_ELEVENLABS_VOICE_MAP,
    ElevenLabsAudioStudio,
    VoiceCastingDirector,
    get_elevenlabs_voice_settings,
    resolve_elevenlabs_voice_id,
    solve_shot_auto_foley,
)
from backend.config import PROJECT_ROOT, TTSConfig
from backend.workflow.job_manager import StudioRepository


def _make_mock_wav_bytes(freq_hz: float = 220.0, duration_sec: float = 0.6, sr: int = 24000) -> bytes:
    n = int(sr * duration_sec)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = [int(12000 * math.sin(2.0 * math.pi * freq_hz * (i / float(sr)))) for i in range(n)]
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return buf.getvalue()


def test_elevenlabs_multi_character_voice_resolution_and_emotion_settings() -> None:
    cfg = TTSConfig(
        provider="elevenlabs",
        elevenlabs_api_key="sk_test_123",
        elevenlabs_voice_map={"knight_vanguard": "custom_cloned_knight_voice_999"},
    )
    # 1. Custom map overrides `knight_vanguard`, while `narrator_epic` and `ranger_female` get distinct premade voices
    v_knight = resolve_elevenlabs_voice_id("knight_vanguard", None, cfg)
    v_nar = resolve_elevenlabs_voice_id("narrator_epic", None, cfg)
    v_ranger = resolve_elevenlabs_voice_id("ranger_female", None, cfg)
    assert v_knight == "custom_cloned_knight_voice_999"
    assert v_nar == DEFAULT_ELEVENLABS_VOICE_MAP["narrator_epic"]
    assert v_ranger == DEFAULT_ELEVENLABS_VOICE_MAP["ranger_female"]
    assert len({v_knight, v_nar, v_ranger}) == 3

    # 2. Raw ElevenLabs voice_id on dialogue line takes highest priority
    v_raw = resolve_elevenlabs_voice_id("hero_explorer", "JBFqnCBsd6RMkjVDRZzb", cfg)
    assert v_raw == "JBFqnCBsd6RMkjVDRZzb"

    # 3. Emotion dynamically scales `style` exaggeration & `stability`
    s_calm = get_elevenlabs_voice_settings("calm")
    s_climax = get_elevenlabs_voice_settings("climax")
    assert s_climax["style"] > s_calm["style"]
    assert s_climax["stability"] < s_calm["stability"]


def test_elevenlabs_sfx_music_voices_and_zero_cost_sha256_cache(tmp_path: Path) -> None:
    call_counts = {"voices": 0, "sub": 0, "sfx": 0, "music": 0, "tts": 0}
    wav_payload = _make_mock_wav_bytes(freq_hz=330.0, duration_sec=0.8)

    def _mock_get(url: str, **kwargs: Any) -> httpx.Response:
        if url.endswith("/voices"):
            call_counts["voices"] += 1
            return httpx.Response(
                200,
                json={"voices": [{"voice_id": "v_knight_01", "name": "Lord Iron", "category": "cloned"}]},
                request=httpx.Request("GET", url),
            )
        call_counts["sub"] += 1
        return httpx.Response(
            200,
            json={"tier": "creator", "character_count": 12000, "character_limit": 100000},
            request=httpx.Request("GET", url),
        )

    def _mock_post(url: str, **kwargs: Any) -> httpx.Response:
        if "/sound-generation" in url:
            call_counts["sfx"] += 1
        elif "/music" in url:
            call_counts["music"] += 1
        else:
            call_counts["tts"] += 1
        return httpx.Response(200, content=wav_payload, request=httpx.Request("POST", url))

    # Isolated workspace clone with real portable FFmpeg symlink/path
    studio = ElevenLabsAudioStudio(
        project_root=tmp_path,
        api_key="xi_mock_key_abc",
        ffmpeg_exe=PROJECT_ROOT / "runtime" / "ffmpeg" / "ffmpeg.exe",
        http_post=_mock_post,
        http_get=_mock_get,
    )

    # 1. Voices & subscription quota
    vq = studio.fetch_voices_and_quota()
    assert vq["count"] == 1 and vq["voices"][0]["name"] == "Lord Iron"
    assert vq["subscription"]["remaining_characters"] == 88000

    # 2. Text-to-SFX + SHA-256 cache hit (second call makes ZERO HTTP requests!)
    sfx1 = studio.generate_sound_effect("test_portal_tear", "Arcane portal tearing open", duration_seconds=2.0)
    assert sfx1["cached"] is False
    assert (tmp_path / sfx1["wav_path"]).is_file()
    assert call_counts["sfx"] == 1

    sfx2 = studio.generate_sound_effect("test_portal_tear_copy", "Arcane portal tearing open", duration_seconds=2.0)
    assert sfx2["cached"] is True
    assert call_counts["sfx"] == 1  # Zero duplicate credit spend!

    # 3. AI Instrumental Music Score + SHA-256 cache hit
    mus1 = studio.generate_music_score("test_epic_ost", "Dark fantasy orchestral strings and brass", duration_sec=10.0)
    assert mus1["cached"] is False
    assert (tmp_path / mus1["wav_path"]).is_file()
    assert call_counts["music"] == 1

    mus2 = studio.generate_music_score("test_epic_ost", "Dark fantasy orchestral strings and brass", duration_sec=10.0)
    assert mus2["cached"] is True
    assert call_counts["music"] == 1

    # 4. Auto-Missing-SFX synthesis inside `solve_shot_auto_foley`!
    fake_manifest: Dict[str, Any] = {
        "local_frame_end": 48,
        "camera": {"position": [0.0, -4.0, 1.5], "look_at": [0.0, 0.0, 1.4]},
        "characters": [{"instance_id": "hero", "asset_id": "iron_knight_006", "position": [0.5, 0.0, 0.0]}],
        "events": [
            {
                "kind": "sfx",
                "target": "dragon_wing_gust.wav",
                "local_range": [12, 14],
                "global_frame": 12,
                "params": {"volume": 0.9, "sfx_prompt": "Giant dragon leather wings flapping"},
            }
        ],
    }
    foley = solve_shot_auto_foley(
        shot_manifest=fake_manifest,
        sfx_dir=tmp_path / "assets" / "sfx",
        fps=24,
        shot_global_start_frame=0,
        elevenlabs_studio=studio,
    )
    assert any(Path(item["wav_path"]).name == "dragon_wing_gust.wav" for item in foley)
    assert call_counts["sfx"] == 2


def test_elevenlabs_draft_free_credit_saver_and_v1_routes(tmp_path: Path) -> None:
    # Verify `draft_free_tts=True` skips ElevenLabs during preview drafts!
    cfg = TTSConfig(provider="elevenlabs", elevenlabs_api_key="xi_fake_invalid_key", draft_free_tts=True)
    director = VoiceCastingDirector(
        project_root=tmp_path,
        ffmpeg_exe=PROJECT_ROOT / "runtime" / "ffmpeg" / "ffmpeg.exe",
        tts_config=cfg,
    )
    out_wav, prof, dur = director.synthesize_line(
        text="预览阶段自动省流测试",
        speaker="黑铁守誓者",
        out_wav=tmp_path / "draft_line.wav",
        emotion="determined",
        force_offline=True,
        is_preview_draft=True,
    )
    assert out_wav.is_file() and dur > 0.2 and prof.profile_id == "knight_vanguard"

    # Verify `/v1/audio/elevenlabs/voices` & `/v1/audio/sfx/...` streaming endpoints
    repo = StudioRepository(tmp_path / "el_routes.db")
    router, shutdown = create_v1_router(PROJECT_ROOT, repo=repo)
    app = FastAPI()
    app.include_router(router)
    try:
        with TestClient(app) as client:
            v_res = client.get("/v1/audio/elevenlabs/voices")
            assert v_res.status_code == 200
            assert "default_role_map" in v_res.json()

            wav_res = client.get("/v1/audio/sfx/sword_clash_sparks.wav")
            assert wav_res.status_code == 200
            assert wav_res.headers["content-type"].startswith("audio/")
    finally:
        shutdown()
