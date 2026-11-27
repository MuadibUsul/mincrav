"""Cinema Audio v2 & Dual-Master (`film_zh.mp4` + `film_en.mp4`) Studio Routes (`audio_v2_routes.py`)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.audio_v2 import (
    CharacterVoiceBank,
    DEFAULT_SEED_TTS_V3_SPEAKER_MAP,
    DualMasterOrchestrator,
    MultiVendorDialogueEngine,
    build_scene_acting_plan,
    decompose_stereo_track_to_4_stems,
    detect_text_language,
    infer_role_archetype,
)
from backend.audio_v2.acting_director import DialogueActingBeat
from backend.config import load_config
from backend.vsdl.models import VSDLDocument, parse_vsdl_text


class PreviewVoiceLineBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker: str = Field(default="史蒂夫", min_length=1, max_length=60)
    text: str = Field(..., min_length=1, max_length=500)
    emotion: str = Field(default="determined", min_length=2, max_length=32)
    voice_id: Optional[str] = Field(default=None, max_length=80)
    force_offline: bool = False


class SplitBGMStemsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_track: str = Field(..., min_length=2, max_length=120, description="Filename under assets/bgm/ (e.g. custom.wav)")
    theme_id: str = Field(..., min_length=2, max_length=60, description="Output 4-stem theme prefix")
    prefer_demucs: bool = True


class RenderDualMasterBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str = Field(default="preview", pattern="^(preview|final)$")
    force_offline: bool = False
    run_synchronously: bool = False
    expected_revision: Optional[int] = None


def register_audio_v2_routes(
    router: APIRouter,
    root: Path,
    store: Any,
    check_safe_id: Callable[[str, str], str],
    project_build_dir: Callable[[str], Path],
    mk_worker: Callable[[Path], Any],
    enqueue_dual_master: Callable[[str, str, bool, bool, Optional[int]], Dict[str, Any]],
) -> None:
    """Mount Cinema Audio v2 status, 4-stem splitter, and Dual-Master endpoints onto `/v1`."""

    @router.get("/audio-v2/status")
    def get_audio_v2_status() -> Dict[str, Any]:
        cfg = load_config(root=root)
        av2 = cfg.audio_v2
        tts = cfg.tts
        curated_dir = root / "assets" / "sfx" / "curated"
        stems_dir = root / "assets" / "bgm" / "stems"
        curated_wavs = sorted(p.name for p in curated_dir.glob("*.wav")) if curated_dir.is_dir() else []
        stem_themes = sorted(
            {
                p.stem[: -len("_pad")]
                for p in (stems_dir.glob("*_pad.wav") if stems_dir.is_dir() else [])
                if all((stems_dir / f"{p.stem[:-len('_pad')]}_{r}.wav").is_file() for r in ("pad", "ostinato", "taiko", "brass"))
            }
        )
        oai_audio_ready = bool(
            av2.openai_audio_api_key
            or (cfg.llm.api_key and "deepseek" not in cfg.llm.base_url.lower())
        )
        vbank = CharacterVoiceBank(root, speaker_overrides=av2.volcengine_voice_map)
        return {
            "enabled": av2.enabled,
            "dual_master_default": av2.dual_master_default,
            "zh_provider_preference": av2.zh_provider,
            "en_provider_preference": av2.en_provider,
            "volcengine_active_model": av2.volcengine_resource_id,
            "providers_configured": {
                "volcengine_seed_tts_3": bool(av2.volcengine_access_token),
                "volcengine_seed_tts_2": bool(av2.volcengine_access_token),
                "minimax_speech_02_hd": bool(av2.minimax_api_key),
                "fish_audio_s1_drama": bool(tts.fish_audio_api_key),
                "elevenlabs_v3_and_sts": bool(tts.elevenlabs_api_key),
                "openai_scene_acting_guide": oai_audio_ready,
                "mirelo_v2a_foley": bool(av2.mirelo_api_key),
                "fal_mmaudio_v2_foley": bool(av2.fal_api_key),
                "epidemic_sound_stems": bool(av2.epidemic_api_key),
                "udio_score": bool(av2.udio_api_key),
            },
            "voice_bank": {
                "seed_tts_v3_speakers": vbank.v3_speaker_map,
                "local_zero_shot_anchors": vbank.list_local_anchors(),
            },
            "curated_sfx_count": len(curated_wavs),
            "available_4stem_themes": stem_themes,
        }

    @router.get("/audio-v2/voices")
    def list_audio_v2_voice_bank() -> Dict[str, Any]:
        """Inspect available `Doubao-Seed-TTS-3.0` speaker bindings & local zero-shot voice anchors (`assets/voices/`)."""
        cfg = load_config(root=root)
        vbank = CharacterVoiceBank(root, speaker_overrides=cfg.audio_v2.volcengine_voice_map)
        return {
            "active_model": cfg.audio_v2.volcengine_resource_id,
            "seed_tts_v3_speakers": vbank.v3_speaker_map,
            "default_seed_tts_v3_speakers": DEFAULT_SEED_TTS_V3_SPEAKER_MAP,
            "local_zero_shot_anchors": vbank.list_local_anchors(),
            "voices_directory": "assets/voices",
        }

    @router.post("/audio-v2/preview-line")
    def preview_audio_v2_line(body: PreviewVoiceLineBody) -> Dict[str, Any]:
        """Audition a single character acting beat on `Doubao-Seed-TTS-3.0` / MultiVendorDialogueEngine."""
        cfg = load_config(root=root)
        lang = detect_text_language(body.text)
        arch = infer_role_archetype(body.speaker, body.voice_id)
        beat = DialogueActingBeat(
            shot_id="audition_001",
            scene_id="audition_scene",
            language=lang,
            speaker=body.speaker,
            role_archetype=arch,
            raw_text=body.text,
            clean_text=body.text.strip(),
            emotion=body.emotion,
            intensity=0.75 if body.emotion in ("climax", "angry", "determined", "startled") else 0.45,
        )
        engine = MultiVendorDialogueEngine(root, cfg)
        out_wav = root / "output" / ".audio_v2_tts_cache" / "audition_latest.wav"
        res = engine.synthesize_beat(
            beat=beat,
            out_wav=out_wav,
            explicit_voice_id=body.voice_id,
            force_offline=body.force_offline,
        )
        return {
            "status": "READY",
            "provider_used": res.provider_used,
            "voice_id_used": res.voice_id_used,
            "language": res.language,
            "duration_sec": round(res.duration_sec, 3),
            "cached": res.cached,
            "wav_path": str(res.wav_path.relative_to(root).as_posix()),
        }

    @router.post("/audio-v2/split-stems")
    def split_bgm_into_four_stems(body: SplitBGMStemsBody) -> Dict[str, Any]:
        check_safe_id(body.theme_id, "theme_id")
        bgm_dir = (root / "assets" / "bgm").resolve()
        src_name = body.source_track if "." in body.source_track else f"{body.source_track}.wav"
        src_path = (bgm_dir / src_name).resolve()
        try:
            src_path.relative_to(bgm_dir)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Blocked audio path") from exc
        if not src_path.is_file():
            raise HTTPException(status_code=404, detail=f"BGM file not found in assets/bgm: {src_name}")

        cfg = load_config(root=root)
        stems = decompose_stereo_track_to_4_stems(
            full_track_path=src_path,
            stems_dir=bgm_dir / "stems",
            theme_id=body.theme_id,
            ffmpeg_exe=cfg.ffmpeg_executable(root),
            prefer_demucs=body.prefer_demucs,
        )
        store.log_audit(None, "AUDIO_V2_STEMS_SPLIT", {"theme_id": body.theme_id, "source": src_name})
        return {
            "status": "READY",
            "theme_id": body.theme_id,
            "stems": {k: str(v.relative_to(root).as_posix()) for k, v in stems.items()},
        }

    @router.post("/projects/{project_id}/render-dual-master")
    def submit_dual_master_render(
        project_id: str,
        body: RenderDualMasterBody = RenderDualMasterBody(),
    ) -> Dict[str, Any]:
        """Render two independent breath-aligned, lip-synced films (`film_zh.mp4` + `film_en.mp4`) in one job!"""
        return enqueue_dual_master(
            project_id,
            body.mode,
            body.run_synchronously,
            body.force_offline,
            body.expected_revision,
        )

    @router.post("/projects/{project_id}/transcreate-preview")
    def preview_bilingual_script(project_id: str, force_offline: bool = False) -> Dict[str, Any]:
        """Preview the localized Chinese (`zh`) and English (`en`) dubbing scripts & acting arcs before rendering."""
        check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        cfg = load_config(root=root)
        doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
        orch = DualMasterOrchestrator(project_root=root, config=cfg)
        doc_zh, doc_en = orch.transcreator.transcreate_bilingual_documents(doc, force_offline=force_offline)
        zh_lines = [
            {"shot_id": s.id, "speaker": s.dialogue.speaker, "emotion": s.dialogue.emotion, "text": s.dialogue.text}
            for s in doc_zh.shots
            if s.dialogue
        ]
        en_lines = [
            {"shot_id": s.id, "speaker": s.dialogue.speaker, "emotion": s.dialogue.emotion, "text": s.dialogue.text}
            for s in doc_en.shots
            if s.dialogue
        ]
        return {
            "project_id": project_id,
            "zh_dialogue": zh_lines,
            "en_dialogue": en_lines,
            "spoken_shots": len(zh_lines),
        }
