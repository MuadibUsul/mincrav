"""Comprehensive test suite for Cinema Audio v2 & Dual-Master (`film_zh.mp4` + `film_en.mp4`) Architecture."""

from __future__ import annotations

import base64
import io
import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
import numpy as np
from fastapi.testclient import TestClient

from backend.audio.adaptive_score import AdaptiveStemComposer
from backend.audio_v2 import (
    DEFAULT_VOLCENGINE_VOICE_MAP,
    BilingualScriptTranscreator,
    DualMasterOrchestrator,
    MultiVendorDialogueEngine,
    V2AFoleySynchronizer,
    build_scene_acting_plan,
    decompose_stereo_track_to_4_stems,
    retime_vsdl_for_spoken_durations,
    strip_acting_tags,
)
from backend.ber.worker import BERWorker
from backend.config import PROJECT_ROOT, AppConfig, load_config
from backend.vsdl.models import parse_vsdl_text


def _make_pcm_wav_bytes(duration_sec: float = 1.2, freq_hz: float = 220.0, sr: int = 24000, channels: int = 1) -> bytes:
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.55 * np.sin(2.0 * math.pi * freq_hz * t) * (np.sin(math.pi * ((t * 4.5) % 1.0)) ** 2)
    pcm = np.clip(sig * 22000.0, -32767.0, 32767.0).astype("<i2")
    if channels == 2:
        pcm = np.column_stack([pcm, pcm]).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_scene_acting_director_context_and_tags() -> None:
    sample_yaml = (PROJECT_ROOT / "examples" / "iron-vanguard" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    doc = parse_vsdl_text(sample_yaml, fmt="yaml")
    # Inject two consecutive spoken shots in the same scene to verify contextual momentum
    raw = doc.model_dump(mode="python")
    raw["shots"][0]["scene_id"] = "sc_gate"
    raw["shots"][0]["dialogue"] = {
        "speaker": "老猎人",
        "text": "小心……前面浓雾里有东西在盯着我们！",
        "emotion": "cautious",
    }
    if len(raw["shots"]) > 1:
        raw["shots"][1]["scene_id"] = "sc_gate"
        raw["shots"][1]["dialogue"] = {
            "speaker": "史蒂夫",
            "text": "可恶，不管你是什么怪物，握紧手里的剑绝不后退半步！",
            "emotion": "climax",
        }
    doc2 = parse_vsdl_text(json.dumps(raw), fmt="json")
    plan = build_scene_acting_plan(doc2.shots, language="zh")

    s0_id = doc2.shots[0].id
    assert s0_id in plan
    assert plan[s0_id].role_archetype == "scarred_mentor"
    assert "(whispering)" in plan[s0_id].fish_tagged_text
    assert strip_acting_tags(plan[s0_id].fish_tagged_text) == "小心……前面浓雾里有东西在盯着我们！"

    if len(doc2.shots) > 1:
        s1_id = doc2.shots[1].id
        beat1 = plan[s1_id]
        assert beat1.prev_speaker == "老猎人"
        assert "老猎人" in beat1.volcengine_context_prompt
        assert "(shouting)" in beat1.fish_tagged_text
        assert "[shouting]" in beat1.eleven_v3_tagged_text
        assert beat1.minimax_emotion == "angry"


def test_multi_vendor_protocols_volcengine_minimax_and_sts(tmp_path: Path) -> None:
    sample_wav = _make_pcm_wav_bytes(duration_sec=1.35, freq_hz=185.0)
    calls: List[str] = []

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        calls.append(url)
        if "openspeech.bytedance.com/api/v3/tts/create" in url:
            assert kwargs["json"]["model"] in ("seed-tts-3.0", "seed-audio-1.0")
            if kwargs["json"]["model"] == "seed-tts-3.0":
                assert isinstance(kwargs["json"].get("references"), list) and len(kwargs["json"]["references"]) == 1
            return httpx.Response(200, json={"audio": base64.b64encode(sample_wav).decode("ascii"), "duration": 1.35})
        if "openspeech.bytedance.com/api/v3/tts/unidirectional" in url:
            body_json = kwargs["json"]
            additions = json.loads(body_json["req_params"]["additions"])
            assert len(additions["context_texts"]) == 1
            line1 = json.dumps({"code": 0, "data": base64.b64encode(sample_wav).decode("ascii")})
            line2 = json.dumps({"code": 20000000, "message": "ok"})
            return httpx.Response(200, text=f"{line1}\n{line2}\n")
        if "minimax" in url:
            assert kwargs["json"]["model"] == "speech-02-hd"
            return httpx.Response(
                200,
                json={"base_resp": {"status_code": 0, "status_msg": "success"}, "data": {"audio": sample_wav.hex()}},
            )
        if "chat/completions" in url:
            b64 = base64.b64encode(sample_wav).decode("ascii")
            return httpx.Response(200, json={"choices": [{"message": {"audio": {"data": b64}}}]})
        if "speech-to-speech" in url:
            return httpx.Response(200, content=sample_wav, headers={"content-type": "audio/wav"})
        raise AssertionError(f"Unexpected URL: {url}")

    # 1a. Test Volcengine `seed-audio-1.0` (`/api/v3/tts/create` with single `X-Api-Key`)
    cfg_seed_audio = AppConfig()
    cfg_seed_audio.audio_v2.volcengine_access_token = "x_api_key_seed_audio"
    engine_sa = MultiVendorDialogueEngine(PROJECT_ROOT, cfg_seed_audio, http_post=fake_post)
    engine_sa.cache_dir = tmp_path / "cache_sa"
    engine_sa.cache_dir.mkdir(parents=True, exist_ok=True)

    sample_yaml = (PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    doc = parse_vsdl_text(sample_yaml, fmt="yaml")
    raw = doc.model_dump(mode="python")
    raw["shots"][0]["dialogue"] = {"speaker": "史蒂夫", "text": "这一次换我冲在最前面！", "emotion": "climax"}
    doc_zh = parse_vsdl_text(json.dumps(raw), fmt="json")
    beat_zh = build_scene_acting_plan(doc_zh.shots, language="zh")[doc_zh.shots[0].id]

    res_sa = engine_sa.synthesize_beat(beat_zh, tmp_path / "seed_audio_zh.wav")
    assert res_sa.provider_used == "volcengine_seed"
    assert res_sa.voice_id_used.startswith("seed-tts-3.0:")

    # 1a-fallback. Test explicit `seed-audio-1.0` persona mode
    cfg_sa1 = AppConfig()
    cfg_sa1.audio_v2.volcengine_access_token = "x_api_key_seed_audio"
    cfg_sa1.audio_v2.volcengine_resource_id = "seed-audio-1.0"
    engine_sa1 = MultiVendorDialogueEngine(PROJECT_ROOT, cfg_sa1, http_post=fake_post)
    engine_sa1.cache_dir = tmp_path / "cache_sa1"
    engine_sa1.cache_dir.mkdir(parents=True, exist_ok=True)
    res_sa1 = engine_sa1.synthesize_beat(beat_zh, tmp_path / "seed_audio_v1_zh.wav")
    assert res_sa1.voice_id_used == "seed-audio-1.0:shonen_protagonist"

    # 1b. Test Volcengine Seed-TTS 2.0 (`unidirectional` when `app_id` + `seed-tts-2.0` configured)
    cfg_volc = AppConfig()
    cfg_volc.audio_v2.volcengine_app_id = "app_12345"
    cfg_volc.audio_v2.volcengine_access_token = "tok_secret"
    cfg_volc.audio_v2.volcengine_resource_id = "seed-tts-2.0"
    engine_v = MultiVendorDialogueEngine(PROJECT_ROOT, cfg_volc, http_post=fake_post)
    engine_v.cache_dir = tmp_path / "cache_v"
    engine_v.cache_dir.mkdir(parents=True, exist_ok=True)

    res_v = engine_v.synthesize_beat(beat_zh, tmp_path / "volc_zh.wav")
    assert res_v.provider_used == "volcengine_seed"
    assert res_v.voice_id_used == DEFAULT_VOLCENGINE_VOICE_MAP["shonen_protagonist"]
    assert res_v.duration_sec > 0.5

    # 2. Test OpenAI Scene Acting Guide -> ElevenLabs Speech-to-Speech (`STS`) for English climax!
    cfg_sts = AppConfig()
    cfg_sts.llm.base_url = "https://api.openai.com/v1"
    cfg_sts.llm.api_key = "sk-test-openai"
    cfg_sts.tts.elevenlabs_api_key = "xi-test-el"
    engine_sts = MultiVendorDialogueEngine(PROJECT_ROOT, cfg_sts, http_post=fake_post)
    engine_sts.cache_dir = tmp_path / "cache_sts"
    engine_sts.cache_dir.mkdir(parents=True, exist_ok=True)

    raw["shots"][0]["dialogue"] = {"speaker": "Steve", "text": "Hold the gate—do not yield a single step!", "emotion": "climax"}
    doc_en = parse_vsdl_text(json.dumps(raw), fmt="json")
    beat_en = build_scene_acting_plan(doc_en.shots, language="en")[doc_en.shots[0].id]

    res_en = engine_sts.synthesize_beat(beat_en, tmp_path / "sts_en.wav")
    assert res_en.provider_used == "elevenlabs_sts_hybrid"
    assert res_en.used_sts_acting_guide is True
    assert any("speech-to-speech" in u for u in calls)


def test_v2a_foley_and_4stem_score_splitter(tmp_path: Path) -> None:
    # 1. Create a rich multi-band 48kHz stereo musical test track (sub kick + mid melody + stereo pad)
    sr = 48000
    dur = 3.0
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    kick = 0.45 * np.sin(2.0 * math.pi * 65.0 * t) * ((np.sin(math.pi * ((t * 2.0) % 1.0)) > 0.85).astype(np.float64))
    lead_mid = 0.30 * np.sin(2.0 * math.pi * 880.0 * t)
    pad_l = 0.25 * np.sin(2.0 * math.pi * 261.6 * t)
    pad_r = 0.25 * np.cos(2.0 * math.pi * 329.6 * t)

    left = np.clip((kick + lead_mid + pad_l) * 32767.0, -32767.0, 32767.0).astype("<i2")
    right = np.clip((kick + lead_mid + pad_r) * 32767.0, -32767.0, 32767.0).astype("<i2")
    interleaved = np.column_stack([left, right]).reshape(-1)

    full_bgm = tmp_path / "custom_anime_ost.wav"
    with wave.open(str(full_bgm), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())

    stems_dir = tmp_path / "assets" / "bgm" / "stems"
    stems = decompose_stereo_track_to_4_stems(
        full_track_path=full_bgm,
        stems_dir=stems_dir,
        theme_id="custom_sawano",
        prefer_demucs=False,
    )
    assert set(stems.keys()) == {"pad", "ostinato", "taiko", "brass"}
    for p in stems.values():
        assert p.is_file() and p.stat().st_size > 4096

    composer = AdaptiveStemComposer(tmp_path)
    assert composer.has_theme_stems("custom_sawano") is True

    # 2. Test V2A Foley (`fal.ai MMAudio V2` mock)
    dummy_mp4 = tmp_path / "shot_001.mp4"
    dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42mockvideo")
    foley_wav_bytes = _make_pcm_wav_bytes(duration_sec=2.0, freq_hz=310.0, sr=48000, channels=2)

    cfg = AppConfig()
    cfg.audio_v2.fal_api_key = "fal_test_key"
    v2a = V2AFoleySynchronizer(
        PROJECT_ROOT,
        cfg,
        http_post=lambda u, **kw: httpx.Response(200, json={"audio": {"url": "https://cdn.fal.media/foley.wav"}}),
        http_get=lambda u, **kw: httpx.Response(200, content=foley_wav_bytes),
    )
    v2a.cache_dir = tmp_path / "v2a_cache"
    v2a.cache_dir.mkdir(parents=True, exist_ok=True)
    track = v2a.generate_shot_v2a_foley("shot_001", dummy_mp4, "knight heavy armor footsteps", 2.0)
    assert track is not None
    assert track.provider_used == "fal_mmaudio"
    assert track.wav_path.is_file()


class _FastMockBERWorker(BERWorker):
    """Uses REAL SceneCompiler, REAL Viseme/Prosody injection, REAL 48kHz Audio Bus & REAL FFmpeg muxing,
    while generating fast synthetic PNG frames instead of launching heavy 3D Blender so tests run in ~3s!
    """

    def _run_blender_shot(
        self,
        manifest_path: Path,
        blend_out: Path,
        frames_dir: Path,
        inspection_out: Path,
        clear_existing_frames: bool = True,
    ) -> Tuple[float, List[float], int]:
        m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        n_frames = int(m_data["local_frame_end"])
        w, h = m_data["resolution"]
        frames_dir.mkdir(parents=True, exist_ok=True)
        blend_out.parent.mkdir(parents=True, exist_ok=True)
        blend_out.write_bytes(b"BLENDER-v503mock")

        # Generate 1 tiny valid PNG via FFmpeg and copy across `1..n_frames`
        seed_png = frames_dir / "frame_0001.png"
        subprocess.run(
            [
                str(self.ffmpeg_exe),
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=#1e293b:s={w}x{h}:d=0.04",
                "-frames:v",
                "1",
                str(seed_png),
            ],
            capture_output=True,
            check=True,
        )
        png_bytes = seed_png.read_bytes()
        for idx in range(2, n_frames + 1):
            (frames_dir / f"frame_{idx:04d}.png").write_bytes(png_bytes)

        inspection_out.write_text(
            json.dumps(
                {
                    "mesh_count": 12,
                    "triangle_count": 2400,
                    "missing_textures": [],
                    "active_camera": "ShotCamera",
                }
            ),
            encoding="utf-8",
        )
        return 0.05, [0.002] * n_frames, 0


def test_end_to_end_dual_master_orchestrator_and_api_routes(tmp_path: Path) -> None:
    from fastapi import FastAPI
    from backend.api_v1.router import create_v1_router
    from backend.workflow.job_manager import StudioRepository

    # Build a 2-shot VSDL document: Shot 1 = Spoken Chinese climax line, Shot 2 = Silent establishing shot!
    sample_yaml = (PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    doc = parse_vsdl_text(sample_yaml, fmt="yaml")
    raw = doc.model_dump(mode="python")
    # Keep first 2 shots for fast test execution: shot 0 spoken, shot 1 silent
    raw["shots"] = raw["shots"][:2]
    s0_len = 48
    s1_len = 48
    raw["shots"][0]["range"] = (0, s0_len)
    raw["shots"][0]["dialogue"] = {
        "speaker": "史蒂夫",
        "text": "小心浓雾后面的红石祭坛！握紧手里的剑，绝不后退！",
        "emotion": "climax",
    }
    for ch in raw["shots"][0]["characters"]:
        for act in ch["actions"]:
            act["range"] = (0, s0_len)
    raw["shots"][1]["range"] = (s0_len, s0_len + s1_len)
    raw["shots"][1]["dialogue"] = None
    for ch in raw["shots"][1]["characters"]:
        for act in ch["actions"]:
            act["range"] = (0, s1_len)
    raw["shots"][0]["events"] = []
    raw["shots"][1]["events"] = []
    raw["scenes"] = []
    raw["acts"] = []
    raw["film"]["duration_frames"] = s0_len + s1_len
    doc_2shot = parse_vsdl_text(json.dumps(raw), fmt="json")

    # Verify elastic retiming handles asymmetric `zh` vs `en` durations while keeping Shot 2 bit-identical!
    doc_zh_retimed = retime_vsdl_for_spoken_durations(doc_2shot, {doc_2shot.shots[0].id: 2.2})
    doc_en_retimed = retime_vsdl_for_spoken_durations(doc_2shot, {doc_2shot.shots[0].id: 3.4})
    assert doc_en_retimed.film.duration_frames > doc_zh_retimed.film.duration_frames
    assert (doc_zh_retimed.shots[1].range[1] - doc_zh_retimed.shots[1].range[0]) == s1_len
    assert (doc_en_retimed.shots[1].range[1] - doc_en_retimed.shots[1].range[0]) == s1_len

    # Mount API v1 with isolated repo & `_FastMockBERWorker`
    repo = StudioRepository(tmp_path / "studio_test.db")
    v1_router, shutdown = create_v1_router(
        project_root=PROJECT_ROOT,
        repo=repo,
        worker_factory=lambda r: _FastMockBERWorker(project_root=r),
    )
    app = FastAPI()
    app.include_router(v1_router)
    client = TestClient(app)

    try:
        # 1. Check `/v1/audio-v2/status`
        st = client.get("/v1/audio-v2/status")
        assert st.status_code == 200
        assert st.json()["enabled"] is True

        # 2. Create test project and save 2-shot VSDL
        pid = f"dual_master_test_{tmp_path.name[-6:]}"
        c_res = client.post("/v1/projects", json={"title": "Dual Master Test", "project_id": pid})
        assert c_res.status_code == 200

        import yaml

        vsdl_str = yaml.safe_dump(doc_2shot.model_dump(mode="json", exclude_none=True), sort_keys=False, allow_unicode=True)
        u_res = client.put(f"/v1/projects/{pid}/vsdl", json={"vsdl_yaml": vsdl_str, "summary": "2-shot bilingual test"})
        assert u_res.status_code == 200

        # 3. Preview bilingual transcreation
        tr_res = client.post(f"/v1/projects/{pid}/transcreate-preview?force_offline=true")
        assert tr_res.status_code == 200
        tr_data = tr_res.json()
        assert tr_data["spoken_shots"] == 1
        assert tr_data["zh_dialogue"][0]["speaker"] == "史蒂夫"
        assert tr_data["en_dialogue"][0]["speaker"] == "Steve"

        # 4. Run full synchronous Dual-Master build (`film_zh.mp4` + `film_en.mp4`)!
        r_res = client.post(
            f"/v1/projects/{pid}/render-dual-master",
            json={"mode": "preview", "force_offline": True, "run_synchronously": True},
        )
        assert r_res.status_code == 200
        job_data = r_res.json()
        assert job_data["status"] == "COMPLETED", f"Job failed: {job_data.get('error')}"
        result = job_data["result"]
        assert result["dual_master"] is True
        # Silent Shot 2 MUST be reused from `zh` -> `en` without re-rendering!
        assert result["shared_silent_shots_reused"] >= 1
        assert Path(result["zh"]["film_mp4"]).is_file()
        assert Path(result["en"]["film_mp4"]).is_file()

        # 5. Verify media endpoints serve both independent MP4s and SRTs
        for media_kind in ("film_zh", "film_en", "preview_zh", "preview_en", "subtitles_zh", "subtitles_en"):
            m_resp = client.get(f"/v1/projects/{pid}/media/{media_kind}")
            assert m_resp.status_code == 200
            assert len(m_resp.content) > 32
    finally:
        shutdown()
        # Clean up test project output folder
        import shutil

        shutil.rmtree(PROJECT_ROOT / "output" / "projects" / pid, ignore_errors=True)
