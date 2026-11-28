"""Multi-Project Hub, Character Voice Casting, Universal Audio/2D Library Routes (`hub_library_routes.py`).

Provides industrial-grade studio asset, voice & multi-project lifecycle management:
1. **Multi-Project Hub (`/v1/projects-hub`, `PATCH /meta`, `POST /duplicate`, `DELETE`)**:
   - Auto-classifies projects into `3d_voxel` vs `2d_npr` (2D / 2.5D Cel & Multiplane) pipelines,
     aggregates cast speakers, shot counts, cover thumbnails, and disk footprint.
2. **Character Voice Casting (`/v1/voice-casting/*`)**:
   - Binds any 3D/2D character or speaker name to `Doubao-Seed-TTS-3.0` speakers or zero-shot `.wav/.mp3` voice samples.
3. **Universal Audio & 2D Source-Art Library (`/v1/library/audio/*`, `/v1/library/source-art/*`, `/v1/assets/build-npr-prop-card`)**:
   - Browse, stream, upload, transcode (via portable FFmpeg), and bind BGM, SFX, Voice samples, and 2D layered art.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import time
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.audio_v2.voice_bank import (
    CharacterVoiceBank,
    OFFICIAL_SEED_TTS_V3_CATALOG,
    sanitize_voice_key,
)
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import load_config
from backend.vsdl.models import VSDLDocument
from backend.workflow.job_manager import StudioRepository
from backend.world.multiplane_25d_stage import Multiplane25DStageBuilder

_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SAFE_FOLDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_/-]{0,79}$")


def _detect_pipeline_style(raw_vsdl_obj: Optional[Dict[str, Any]], reg_by_id: Dict[str, Dict[str, Any]]) -> str:
    """Classify a project as `'2d_npr'` (2D/2.5D/Cel/VRM) or `'3d_voxel'`."""
    if not isinstance(raw_vsdl_obj, dict):
        return "3d_voxel"
    for a in raw_vsdl_obj.get("assets") or []:
        if not isinstance(a, dict):
            continue
        aid = str(a.get("id") or "")
        uri = str(a.get("uri") or "")
        rig = str(a.get("rig_profile") or "")
        reg_item = reg_by_id.get(aid) or {}
        tags = " ".join(reg_item.get("tags") or []).lower()
        if (
            rig == "npr_biped_v1"
            or reg_item.get("rig_profile") == "npr_biped_v1"
            or any(k in aid.lower() or k in uri.lower() or k in tags for k in ("npr", "25d", "2.5d", "ghibli", "vrm", "anime", "cel_shaded"))
        ):
            return "2d_npr"
    return "3d_voxel"


def _probe_wav_duration(path: Path) -> Optional[float]:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            if rate > 0:
                return round(wf.getnframes() / float(rate), 2)
    except Exception:
        return None
    return None


def _dir_size_mb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    except Exception:
        pass
    return round(total / 1048576.0, 2)


class UpdateProjectMetaBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = Field(default=None, min_length=1, max_length=120)
    archived: Optional[bool] = None
    tags: Optional[List[str]] = None


class DuplicateProjectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_title: Optional[str] = Field(default=None, max_length=120)
    new_project_id: Optional[str] = Field(default=None, max_length=64)


class BindCharacterVoiceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_key: str = Field(..., min_length=1, max_length=64)
    target_voice: str = Field(..., min_length=2, max_length=120)
    default_emotion: str = Field(default="determined", min_length=2, max_length=32)
    character_asset_id: Optional[str] = Field(default=None, max_length=64)
    notes: str = Field(default="", max_length=200)


class UploadVoiceSampleBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voice_id: str = Field(..., min_length=1, max_length=64)
    audio_base64: str = Field(..., min_length=32)
    filename: str = Field(default="sample.wav", max_length=120)


class UploadAudioLibraryBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str = Field(..., pattern="^(bgm|sfx|voices)$")
    item_id: str = Field(..., min_length=2, max_length=64)
    audio_base64: str = Field(..., min_length=32)
    filename: str = Field(default="upload.wav", max_length=120)


class BindProjectBGMBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(..., min_length=2, max_length=64)
    bgm_asset: str = Field(..., min_length=1, max_length=120)


class UploadSourceArtBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str = Field(default="custom_2d", min_length=1, max_length=64)
    filename: str = Field(..., min_length=3, max_length=80)
    file_base64: str = Field(..., min_length=16)


class BuildNPRPropCardBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., min_length=2, max_length=60)
    image_path: Optional[str] = None
    image_base64: Optional[str] = None
    width_m: float = Field(default=0.48, ge=0.05, le=12.0)
    commercial_use: bool = True


def register_hub_and_library_routes(
    router: APIRouter,
    root: Path,
    store: StudioRepository,
    check_safe_id: Callable[[str, str], str],
    project_build_dir: Callable[[str], Path],
) -> None:
    """Mount Multi-Project Hub, Character Voice Casting & Universal 3D/2D/Audio Library endpoints onto `/v1`."""

    def _load_registry_map() -> Dict[str, Dict[str, Any]]:
        reg_f = root / "assets" / "registry" / "index.json"
        if not reg_f.is_file():
            return {}
        try:
            items = json.loads(reg_f.read_text(encoding="utf-8")).get("assets", [])
            return {str(a["asset_id"]): a for a in items if isinstance(a, dict) and a.get("asset_id")}
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # 1. Multi-Project Hub (`/v1/projects-hub`, meta, duplicate, delete)
    # ------------------------------------------------------------------
    @router.get("/projects-hub")
    def list_projects_hub(
        include_archived: bool = False,
        style: str = "all",
        q: str = "",
    ) -> Dict[str, Any]:
        reg_map = _load_registry_map()
        raw_projects = store.list_projects(limit=200, include_archived=include_archived)
        q_norm = q.strip().lower()
        cards: List[Dict[str, Any]] = []

        for p in raw_projects:
            pid = p["project_id"]
            bdir = project_build_dir(pid)
            has_film = any(
                (bdir / fn).is_file()
                for fn in ("film.mp4", "film_zh.mp4", "preview.mp4", "preview_zh.mp4")
            )
            vsdl_obj: Optional[Dict[str, Any]] = None
            if p.get("vsdl_yaml"):
                try:
                    vsdl_obj = yaml.safe_load(p["vsdl_yaml"])
                except Exception:
                    vsdl_obj = None

            p_style = _detect_pipeline_style(vsdl_obj, reg_map)
            if style in ("3d_voxel", "2d_npr") and p_style != style:
                continue

            shots = (vsdl_obj or {}).get("shots") or []
            scenes = (vsdl_obj or {}).get("scenes") or []
            film_cfg = (vsdl_obj or {}).get("film") or {}
            fps = int(film_cfg.get("fps") or 24)
            dur_frames = int(film_cfg.get("duration_frames") or 0)
            dur_sec = round(dur_frames / max(1, fps), 1)
            res = film_cfg.get("resolution") or [1920, 1080]

            speakers: List[str] = []
            for s in shots:
                spk = ((s.get("dialogue") or {}).get("speaker") or "").strip() if isinstance(s, dict) else ""
                if spk and spk not in speakers:
                    speakers.append(spk)

            first_shot_id = shots[0].get("id") if shots and isinstance(shots[0], dict) else None
            assets_list = (vsdl_obj or {}).get("assets") or []
            fallback_asset = assets_list[0].get("id") if assets_list and isinstance(assets_list[0], dict) else None

            if first_shot_id:
                cover_url = f"/v1/projects/{pid}/shots/{first_shot_id}/thumbnail"
            elif fallback_asset:
                cover_url = f"/v1/assets/{fallback_asset}/thumbnail"
            else:
                cover_url = "/v1/assets/steve_miner_v2/thumbnail"

            hay = f"{pid} {p['title']} {' '.join(speakers)} {' '.join(p.get('tags') or [])}".lower()
            if q_norm and q_norm not in hay:
                continue

            cards.append(
                {
                    "project_id": pid,
                    "title": p["title"],
                    "state": p["state"],
                    "pipeline_style": p_style,
                    "current_revision": p["current_revision"],
                    "shots_count": len(shots),
                    "scenes_count": max(len(scenes), len({s.get("scene_id", "s1") for s in shots if isinstance(s, dict)}) if shots else 0),
                    "duration_sec": dur_sec,
                    "resolution": res,
                    "speakers": speakers[:6],
                    "has_rendered_media": has_film,
                    "disk_mb": _dir_size_mb(bdir),
                    "cover_url": cover_url,
                    "archived": bool(p.get("archived", False)),
                    "tags": p.get("tags") or [],
                    "updated_at": p["updated_at"],
                }
            )

        return {
            "count": len(cards),
            "counts_by_style": {
                "3d_voxel": sum(1 for c in cards if c["pipeline_style"] == "3d_voxel"),
                "2d_npr": sum(1 for c in cards if c["pipeline_style"] == "2d_npr"),
                "rendered": sum(1 for c in cards if c["has_rendered_media"]),
            },
            "items": cards,
        }

    @router.patch("/projects/{project_id}/meta")
    def patch_project_meta_route(project_id: str, body: UpdateProjectMetaBody) -> Dict[str, Any]:
        check_safe_id(project_id, "project_id")
        try:
            return store.update_project_meta(
                project_id=project_id,
                title=body.title,
                archived=body.archived,
                tags=body.tags,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/projects/{project_id}/duplicate")
    def duplicate_project_route(project_id: str, body: DuplicateProjectBody) -> Dict[str, Any]:
        check_safe_id(project_id, "project_id")
        if body.new_project_id:
            check_safe_id(body.new_project_id, "new_project_id")
        try:
            return store.duplicate_project(
                source_project_id=project_id,
                new_title=body.new_title,
                new_project_id=body.new_project_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.delete("/projects/{project_id}")
    def delete_project_route(project_id: str, clean_build: bool = False) -> Dict[str, Any]:
        check_safe_id(project_id, "project_id")
        ok = store.delete_project(project_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        if clean_build:
            bdir = project_build_dir(project_id).resolve()
            proj_parent = (root / "output" / "projects").resolve()
            if bdir.parent == proj_parent and bdir.is_dir():
                shutil.rmtree(bdir, ignore_errors=True)
        return {"status": "DELETED", "project_id": project_id, "cleaned_build": clean_build}

    # ------------------------------------------------------------------
    # 2. Character Voice Casting & Binding (`/v1/voice-casting/*`)
    # ------------------------------------------------------------------
    @router.get("/voice-casting")
    def get_voice_casting_board() -> Dict[str, Any]:
        cfg = load_config(root=root)
        vbank = CharacterVoiceBank(root, speaker_overrides=cfg.audio_v2.volcengine_voice_map)
        reg_map = _load_registry_map()
        bindings = vbank.list_bindings()

        character_assets: List[Dict[str, Any]] = []
        for aid, a in sorted(reg_map.items()):
            if a.get("type") != "character":
                continue
            rig = str(a.get("rig_profile") or "voxel_humanoid_v1")
            tags = " ".join(a.get("tags") or []).lower()
            is_2d = rig == "npr_biped_v1" or any(k in aid.lower() or k in tags for k in ("npr", "25d", "2.5d", "vrm", "ghibli"))
            bound = bindings.get(aid)
            character_assets.append(
                {
                    "asset_id": aid,
                    "rig_profile": rig,
                    "pipeline_style": "2d_npr" if is_2d else "3d_voxel",
                    "archetype": a.get("archetype") or "hero",
                    "thumbnail_url": f"/v1/assets/{aid}/thumbnail",
                    "bound_voice": bound.get("target_voice") if bound else None,
                }
            )

        # Discover distinct character speakers across all projects
        speaker_projects: Dict[str, List[str]] = {}
        for p in store.list_projects(limit=200, include_archived=True):
            if not p.get("vsdl_yaml"):
                continue
            try:
                vobj = yaml.safe_load(p["vsdl_yaml"]) or {}
                for s in vobj.get("shots") or []:
                    spk = ((s.get("dialogue") or {}).get("speaker") or "").strip() if isinstance(s, dict) else ""
                    if spk:
                        speaker_projects.setdefault(spk, [])
                        if p["title"] not in speaker_projects[spk]:
                            speaker_projects[spk].append(p["title"])
            except Exception:
                continue

        # Also include any custom bound speaker keys not yet in projects
        for bk in bindings:
            speaker_projects.setdefault(bk, [])

        speakers_roster = [
            {
                "speaker": spk,
                "projects": projs[:4],
                "binding": bindings.get(spk),
                "effective_voice": vbank.resolve_v3_reference("shonen_protagonist", speaker_name=spk).voice_label,
            }
            for spk, projs in sorted(speaker_projects.items())
        ]

        samples: List[Dict[str, Any]] = []
        for d in (root / "assets" / "voices", root / "output" / ".voice_anchors"):
            if not d.is_dir():
                continue
            for ext in ("*.mp3", "*.wav"):
                for fp in sorted(d.glob(ext)):
                    if fp.stat().st_size <= 512:
                        continue
                    samples.append(
                        {
                            "voice_key": f"anchor:{fp.stem}",
                            "stem": fp.stem,
                            "filename": fp.name,
                            "size_kb": round(fp.stat().st_size / 1024.0, 1),
                            "duration_sec": _probe_wav_duration(fp),
                            "stream_url": f"/v1/library/audio/stream/voices/{fp.name}",
                        }
                    )

        return {
            "active_tts_model": cfg.audio_v2.volcengine_resource_id,
            "official_voices": OFFICIAL_SEED_TTS_V3_CATALOG,
            "zero_shot_samples": samples,
            "bindings": bindings,
            "speakers_roster": speakers_roster,
            "character_assets": character_assets,
        }

    @router.put("/voice-casting/bind")
    def put_character_voice_binding(body: BindCharacterVoiceBody) -> Dict[str, Any]:
        cfg = load_config(root=root)
        vbank = CharacterVoiceBank(root, speaker_overrides=cfg.audio_v2.volcengine_voice_map)
        entry = vbank.set_binding(
            character_key=body.character_key,
            target_voice=body.target_voice,
            default_emotion=body.default_emotion,
            character_asset_id=body.character_asset_id,
            notes=body.notes,
        )
        store.log_audit(None, "CHARACTER_VOICE_BOUND", entry)
        return {"status": "BOUND", "binding": entry}

    @router.delete("/voice-casting/bind/{character_key}")
    def delete_character_voice_binding(character_key: str) -> Dict[str, Any]:
        cfg = load_config(root=root)
        vbank = CharacterVoiceBank(root, speaker_overrides=cfg.audio_v2.volcengine_voice_map)
        removed = vbank.delete_binding(character_key)
        return {"status": "REMOVED" if removed else "NOT_FOUND", "character_key": character_key}

    @router.post("/voice-casting/upload-sample")
    def upload_voice_sample_route(body: UploadVoiceSampleBody) -> Dict[str, Any]:
        safe_stem = sanitize_voice_key(body.voice_id)
        raw_bytes = base64.b64decode(body.audio_base64.split(",", 1)[-1])
        voices_dir = root / "assets" / "voices"
        voices_dir.mkdir(parents=True, exist_ok=True)
        cfg = load_config(root=root)
        ff = cfg.ffmpeg_executable(root)
        dst_wav = voices_dir / f"{safe_stem}.wav"
        tmp_src = voices_dir / f"_tmp_{safe_stem}_{int(time.time())}.bin"
        tmp_src.write_bytes(raw_bytes)
        try:
            if ff.is_file():
                proc = subprocess.run(
                    [str(ff), "-y", "-i", str(tmp_src), "-ac", "1", "-ar", "24000", "-t", "25", "-c:a", "pcm_s16le", str(dst_wav)],
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0 or not dst_wav.is_file():
                    dst_wav.write_bytes(raw_bytes)
            else:
                dst_wav.write_bytes(raw_bytes)
        finally:
            tmp_src.unlink(missing_ok=True)

        store.log_audit(None, "VOICE_SAMPLE_UPLOADED", {"voice_key": f"anchor:{safe_stem}", "bytes": dst_wav.stat().st_size})
        return {
            "status": "UPLOADED",
            "voice_key": f"anchor:{safe_stem}",
            "stem": safe_stem,
            "duration_sec": _probe_wav_duration(dst_wav),
            "stream_url": f"/v1/library/audio/stream/voices/{dst_wav.name}",
        }

    # ------------------------------------------------------------------
    # 3. Universal Audio & 2D Source-Art Library (`/v1/library/*`)
    # ------------------------------------------------------------------
    @router.get("/library/audio")
    def list_universal_audio_library(category: str = "all", q: str = "") -> Dict[str, Any]:
        q_norm = q.strip().lower()
        items: List[Dict[str, Any]] = []
        scan_plan = [
            ("bgm", root / "assets" / "bgm"),
            ("sfx", root / "assets" / "sfx"),
            ("voices", root / "assets" / "voices"),
        ]
        for cat, base_d in scan_plan:
            if category != "all" and category != cat:
                continue
            if not base_d.is_dir():
                continue
            for fp in sorted(base_d.rglob("*")):
                if not fp.is_file() or fp.suffix.lower() not in (".wav", ".mp3", ".ogg") or fp.name.startswith("_tmp_"):
                    continue
                rel = fp.relative_to(base_d).as_posix()
                hay = f"{cat} {rel} {fp.stem}".lower()
                if q_norm and q_norm not in hay:
                    continue
                items.append(
                    {
                        "category": cat,
                        "id": fp.stem,
                        "relpath": rel,
                        "is_sub_stem": "/" in rel,
                        "size_kb": round(fp.stat().st_size / 1024.0, 1),
                        "duration_sec": _probe_wav_duration(fp),
                        "stream_url": f"/v1/library/audio/stream/{cat}/{rel}",
                    }
                )
        return {
            "count": len(items),
            "counts": {
                "bgm": sum(1 for x in items if x["category"] == "bgm"),
                "sfx": sum(1 for x in items if x["category"] == "sfx"),
                "voices": sum(1 for x in items if x["category"] == "voices"),
            },
            "items": items,
        }

    @router.get("/library/audio/stream/{category}/{relpath:path}")
    def stream_universal_audio_file(category: str, relpath: str) -> FileResponse:
        if category not in ("bgm", "sfx", "voices"):
            raise HTTPException(status_code=400, detail="Unsupported audio category")
        base_d = (root / "assets" / category).resolve()
        target = (base_d / relpath).resolve()
        try:
            target.relative_to(base_d)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Blocked audio path") from exc
        if not target.is_file() or target.suffix.lower() not in (".wav", ".mp3", ".ogg"):
            raise HTTPException(status_code=404, detail=f"Audio file not found: {relpath}")
        media_map = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg"}
        return FileResponse(str(target), media_type=media_map.get(target.suffix.lower(), "audio/wav"))

    @router.post("/library/audio/upload")
    def upload_universal_audio_item(body: UploadAudioLibraryBody) -> Dict[str, Any]:
        safe_id = check_safe_id(body.item_id, "item_id")
        base_d = (root / "assets" / body.category).resolve()
        base_d.mkdir(parents=True, exist_ok=True)
        raw_bytes = base64.b64decode(body.audio_base64.split(",", 1)[-1])
        cfg = load_config(root=root)
        ff = cfg.ffmpeg_executable(root)
        dst_wav = base_d / f"{safe_id}.wav"
        tmp_in = base_d / f"_tmp_{safe_id}_{int(time.time())}.bin"
        tmp_in.write_bytes(raw_bytes)
        try:
            if ff.is_file():
                sr = "24000" if body.category == "voices" else "48000"
                ch = "1" if body.category == "voices" else "2"
                proc = subprocess.run(
                    [str(ff), "-y", "-i", str(tmp_in), "-ac", ch, "-ar", sr, "-c:a", "pcm_s16le", str(dst_wav)],
                    capture_output=True,
                    timeout=45,
                    check=False,
                )
                if proc.returncode != 0 or not dst_wav.is_file():
                    dst_wav.write_bytes(raw_bytes)
            else:
                dst_wav.write_bytes(raw_bytes)
        finally:
            tmp_in.unlink(missing_ok=True)

        store.log_audit(None, "AUDIO_LIBRARY_UPLOADED", {"category": body.category, "item_id": safe_id})
        return {
            "status": "UPLOADED",
            "category": body.category,
            "id": safe_id,
            "duration_sec": _probe_wav_duration(dst_wav),
            "stream_url": f"/v1/library/audio/stream/{body.category}/{dst_wav.name}",
        }

    @router.post("/library/audio/bind-project-bgm")
    def bind_bgm_to_project_route(body: BindProjectBGMBody) -> Dict[str, Any]:
        check_safe_id(body.project_id, "project_id")
        proj = store.get_project(body.project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail=f"Project not found: {body.project_id}")
        raw_obj = yaml.safe_load(proj["vsdl_yaml"])
        clean_bgm = body.bgm_asset[:-4] if body.bgm_asset.lower().endswith(".wav") else body.bgm_asset
        raw_obj.setdefault("render", {})["bgm_asset"] = clean_bgm
        raw_obj["render"]["score_theme"] = "none"
        doc = VSDLDocument.model_validate(raw_obj)
        comp = SceneCompiler(root).compile(doc)
        new_yaml = yaml.safe_dump(raw_obj, sort_keys=False, allow_unicode=True)
        updated = store.save_revision(
            project_id=body.project_id,
            kind="bind_bgm",
            summary=f"绑定通用音频库配乐: {clean_bgm}",
            vsdl_yaml=new_yaml,
            shot_hashes=comp.project_lock["shot_hashes"],
        )
        return {"status": "BOUND_BGM", "project_id": body.project_id, "bgm_asset": clean_bgm, "revision": updated["current_revision"]}

    @router.get("/library/source-art")
    def list_2d_source_art_library() -> Dict[str, Any]:
        art_root = (root / "assets" / "source_art").resolve()
        art_root.mkdir(parents=True, exist_ok=True)
        items: List[Dict[str, Any]] = []
        folders: set[str] = set()
        for fp in sorted(art_root.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".glb", ".vrm"):
                continue
            rel = fp.relative_to(art_root).as_posix()
            parent_rel = fp.parent.relative_to(art_root).as_posix()
            if parent_rel != ".":
                folders.add(parent_rel)
            is_img = fp.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
            role = "face_atlas" if "/faces/" in f"/{rel}" else ("puppet_part" if "/parts/" in f"/{rel}" else ("mesh_3d" if not is_img else "stage_or_prop"))
            items.append(
                {
                    "relpath": f"assets/source_art/{rel}",
                    "short_rel": rel,
                    "folder": parent_rel,
                    "filename": fp.name,
                    "role": role,
                    "is_image": is_img,
                    "size_kb": round(fp.stat().st_size / 1024.0, 1),
                    "preview_url": f"/v1/library/source-art/preview/{rel}" if is_img else None,
                }
            )
        return {"count": len(items), "folders": sorted(folders), "items": items}

    @router.get("/library/source-art/preview/{relpath:path}")
    def preview_2d_source_art(relpath: str) -> FileResponse:
        art_root = (root / "assets" / "source_art").resolve()
        target = (art_root / relpath).resolve()
        try:
            target.relative_to(art_root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Blocked source_art path") from exc
        if not target.is_file() or target.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            raise HTTPException(status_code=404, detail="Image not found")
        mime = "image/png" if target.suffix.lower() == ".png" else ("image/webp" if target.suffix.lower() == ".webp" else "image/jpeg")
        return FileResponse(str(target), media_type=mime)

    @router.post("/library/source-art/upload")
    def upload_2d_source_art(body: UploadSourceArtBody) -> Dict[str, Any]:
        folder_clean = body.folder.strip().strip("/")
        if not _SAFE_FOLDER_RE.match(folder_clean) or ".." in folder_clean:
            raise HTTPException(status_code=400, detail=f"Invalid folder: {body.folder!r}")
        if not _SAFE_FILE_RE.match(body.filename):
            raise HTTPException(status_code=400, detail=f"Invalid filename: {body.filename!r}")
        art_root = (root / "assets" / "source_art").resolve()
        dst_dir = (art_root / folder_clean).resolve()
        try:
            dst_dir.relative_to(art_root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Blocked path") from exc
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_file = dst_dir / body.filename
        raw = base64.b64decode(body.file_base64.split(",", 1)[-1])
        dst_file.write_bytes(raw)
        rel = dst_file.relative_to(art_root).as_posix()
        store.log_audit(None, "SOURCE_ART_UPLOADED", {"relpath": f"assets/source_art/{rel}", "bytes": len(raw)})
        return {
            "status": "UPLOADED",
            "relpath": f"assets/source_art/{rel}",
            "preview_url": f"/v1/library/source-art/preview/{rel}",
        }

    @router.post("/assets/build-npr-prop-card")
    def build_npr_prop_card_route(body: BuildNPRPropCardBody) -> Dict[str, Any]:
        check_safe_id(body.asset_id, "asset_id")
        cfg = load_config(root=root)
        builder = Multiplane25DStageBuilder(project_root=root, blender_exe=cfg.blender_executable(root))
        if body.image_base64:
            art_dir = root / "assets" / "source_art" / "custom_props"
            art_dir.mkdir(parents=True, exist_ok=True)
            img_p = art_dir / f"{body.asset_id}.png"
            img_p.write_bytes(base64.b64decode(body.image_base64.split(",", 1)[-1]))
        elif body.image_path:
            cand = Path(body.image_path).expanduser()
            img_p = cand if cand.is_absolute() else (root / cand).resolve()
        else:
            img_p = root / "assets" / "source_art" / "boss_cat" / "grilled_fish.png"

        if not img_p.is_file():
            raise HTTPException(status_code=404, detail=f"Prop image not found: {img_p}")
        try:
            res = builder.build_npr_prop_card(
                asset_id=body.asset_id,
                image_path=img_p,
                width_m=body.width_m,
                commercial_use=body.commercial_use,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        store.log_audit(None, "NPR_PROP_CARD_BUILT", {"asset_id": res.asset_id, "uri": res.uri})
        return {**asdict(res), "thumbnail_url": f"/v1/assets/{res.asset_id}/thumbnail?ts={int(time.time() * 1000)}"}
