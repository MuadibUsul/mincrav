"""Modular Asset, Import, Critic, Audio & Telemetry Routes (`asset_and_studio_routes.py`).

Extracted from `backend/api_v1/router.py` to keep API route modules clean and focused.
Also adds P2 `POST /v1/projects/{project_id}/promote-final` for preview-first -> 1080p promotion.
"""

from __future__ import annotations

import base64
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from backend.agents.skills_registry import StudioSkillRegistry
from backend.agents.visual_critic import evaluate_and_optionally_repair_project
from backend.audio import DEFAULT_ELEVENLABS_VOICE_MAP, ElevenLabsAudioStudio
from backend.ber.worker import BERWorker
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import load_config
from backend.motion import BVHMocapRetargeter, write_builtin_sample_bvh
from backend.rig_factory.npr_character_forge import NPRCharacterForge
from backend.rig_factory.skin_to_rig import SkinToRigFactory, create_sample_hero_skin_64x64
from backend.security.auditor import SecurityAndLicenseAuditor
from backend.vsdl.models import VSDLDocument
from backend.workflow.job_manager import StudioRepository
from backend.world.anvil_reader import write_sample_anvil_world
from backend.world.minecraft_importer import ImporterSecurityError, MinecraftWorldImporter
from backend.world.multiplane_25d_stage import Multiplane25DStageBuilder
from backend.world.schematic_importer import OpenSchematicImporter, write_sample_fortress_schem


class PromoteFinalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolution: Optional[List[int]] = None
    run_synchronously: bool = False
    expected_revision: Optional[int] = None


class ImportSchematicBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(default="fortress_schem_demo", min_length=2, max_length=60)
    schematic_path: Optional[str] = None
    use_builtin_demo_schem: bool = False


class GenerateElevenSFXBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sfx_id: str = Field(..., min_length=2, max_length=60)
    prompt: str = Field(..., min_length=3, max_length=600)
    duration_seconds: Optional[float] = Field(default=3.0, ge=0.5, le=30.0)
    prompt_influence: float = Field(default=0.45, ge=0.0, le=1.0)
    loop: bool = False


class GenerateElevenMusicBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    track_id: str = Field(..., min_length=2, max_length=60)
    prompt: str = Field(..., min_length=4, max_length=2000)
    duration_sec: float = Field(default=30.0, ge=3.0, le=600.0)
    force_instrumental: bool = True
    apply_to_project_id: Optional[str] = None


class ImportSkinBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., min_length=2, max_length=48)
    skin_base64: Optional[str] = None
    skin_path: Optional[str] = None
    use_sample_hero_skin: bool = False
    tags: List[str] = Field(default_factory=lambda: ["custom_skin", "dual_layer"])
    commercial_use: bool = True


class ImportBVHBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str = Field(..., min_length=2, max_length=48)
    bvh_text: Optional[str] = None
    bvh_path: Optional[str] = None
    use_sample_bvh: bool = False
    loop: bool = False


class ExtractVideoMotionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip_id: str = Field(..., min_length=2, max_length=48)
    video_base64: Optional[str] = None
    video_path: Optional[str] = None
    max_seconds: float = Field(default=6.0, ge=0.5, le=15.0)


class CriticReviewBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auto_repair: bool = False
    use_vlm: bool = False


class AssetSearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = ""
    type: Optional[str] = None
    rig_profile: Optional[str] = None
    capability: Optional[str] = None
    commercial_only: bool = False
    limit: int = Field(default=100, ge=1, le=200)


class ImportMinecraftBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_path: str = Field(..., min_length=1, max_length=1024)
    asset_id: str = Field(..., min_length=2, max_length=64)
    bbox: tuple[int, int, int, int, int, int] = (0, 64, 0, 15, 75, 15)
    mood: str = Field(default="night_fog", pattern="^(night_fog|daylight)$")
    build_blend: bool = True
    commercial_use: bool = False


class ForgeNPRCharacterBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., min_length=2, max_length=60)
    mode: str = Field(default="procedural_organic", pattern="^(procedural_organic|import_glb|tripo3d|rig_25d_parts)$")
    archetype: str = Field(default="chubby_cat", pattern="^(chubby_cat|stylized_biped)$")
    glb_path: Optional[str] = None
    concept_image_path: Optional[str] = None
    parts_dir: Optional[str] = None
    faces_dir: Optional[str] = None
    height_m: float = Field(default=1.38, ge=0.4, le=4.0)
    outline_thickness: float = Field(default=0.0085, ge=0.0, le=0.05)
    tags: List[str] = Field(default_factory=lambda: ["npr", "cel_shaded"])
    commercial_use: bool = True


class Build25DStageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., min_length=2, max_length=60)
    bg_image_path: Optional[str] = None
    layers: Optional[List[Dict[str, Any]]] = None
    focal_length_mm: float = Field(default=38.0, ge=12.0, le=200.0)
    stage_width_m: float = Field(default=18.0, ge=4.0, le=60.0)
    tags: List[str] = Field(default_factory=lambda: ["2.5d", "watercolor", "ghibli"])
    commercial_use: bool = True


def register_asset_and_studio_routes(
    router: APIRouter,
    root: Path,
    store: StudioRepository,
    cfg_live: Any,
    check_safe_id: Callable[[str, str], str],
    project_build_dir: Callable[[str], Path],
    mk_worker: Callable[[Path], BERWorker],
    enqueue_render_fn: Optional[Callable[[str, str, bool], Dict[str, Any]]] = None,
    **_unused_models: Any,
) -> None:
    """Attach asset search/import, critic review, preview->final promotion, ElevenLabs & telemetry routes."""

    @router.post("/projects/{project_id}/promote-final")
    def promote_preview_to_final_route(project_id: str, body: PromoteFinalBody) -> Dict[str, Any]:
        """P2 Preview-First Workflow: Promote a preview-approved project to `mode: final` HD/1080p!"""
        check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

        raw_obj = yaml.safe_load(proj["vsdl_yaml"])
        raw_obj.setdefault("render", {})["mode"] = "final"
        if body.resolution and len(body.resolution) == 2:
            raw_obj.setdefault("film", {})["resolution"] = [int(body.resolution[0]), int(body.resolution[1])]

        doc = VSDLDocument.model_validate(raw_obj)
        comp = SceneCompiler(root).compile(doc)
        new_yaml = yaml.safe_dump(raw_obj, sort_keys=False, allow_unicode=True)
        updated = store.save_revision(
            project_id=project_id,
            kind="promote_final",
            summary="Promoted project from preview draft to final HD master",
            expected_revision=body.expected_revision,
            vsdl_yaml=new_yaml,
            shot_hashes=comp.project_lock["shot_hashes"],
        )
        store.log_audit(project_id, "PROMOTED_TO_FINAL", {"resolution": list(doc.film.resolution)})
        if body.run_synchronously:
            bdir = project_build_dir(project_id)
            res = mk_worker(root).build_project(doc=doc, build_dir=bdir, vsdl_source_text=new_yaml)
            return {"status": "RENDERED_FINAL", "project": updated, "qa_passed": res.qa_passed, "film_mp4": res.film_mp4}
        return {"status": "PROMOTED", "project": updated, "shot_hashes": comp.project_lock["shot_hashes"]}

    @router.post("/assets/search")
    def search_assets(body: AssetSearchBody) -> Dict[str, Any]:
        reg_file = root / "assets" / "registry" / "index.json"
        mot_file = root / "assets" / "motions" / "catalog.json"
        assets = json.loads(reg_file.read_text(encoding="utf-8")).get("assets", []) if reg_file.is_file() else []
        motions = json.loads(mot_file.read_text(encoding="utf-8")).get("clips", {}) if mot_file.is_file() else {}

        q = body.query.strip().lower()
        matched: List[Dict[str, Any]] = []
        for a in assets:
            if body.type and a.get("type") != body.type:
                continue
            if body.rig_profile and a.get("rig_profile") != body.rig_profile:
                continue
            if body.commercial_only and not a.get("license", {}).get("commercial_use", False):
                continue
            if body.capability and body.capability not in a.get("capabilities", []):
                continue
            hay = " ".join([a.get("asset_id", ""), a.get("type", ""), " ".join(a.get("tags", []))]).lower()
            if q and q not in hay:
                continue
            enriched = dict(a)
            aid_s = str(a.get("asset_id", ""))
            ver_h = str(a.get("content_sha256", ""))[:8]
            enriched["thumbnail_url"] = f"/v1/assets/{aid_s}/thumbnail?v={ver_h}"
            matched.append(enriched)
            if len(matched) >= body.limit:
                break

        return {
            "items": matched,
            "count": len(matched),
            "motion_clips_count": len(motions),
            "motion_clips": list(motions.values()),
        }

    @router.get("/assets/{asset_id}/thumbnail")
    def get_asset_thumbnail(asset_id: str) -> Response:
        check_safe_id(asset_id, "asset_id")
        thumb_png = (root / "assets" / "thumbnails" / f"{asset_id}.png").resolve()
        try:
            thumb_png.relative_to((root / "assets").resolve())
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Invalid thumbnail path") from exc
        if thumb_png.is_file() and thumb_png.stat().st_size > 128:
            return FileResponse(str(thumb_png), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 384 240">'
            '<rect width="384" height="240" fill="#0d171c"/>'
            '<rect x="152" y="72" width="80" height="80" rx="10" fill="#1b2d34" stroke="#c9f27b" stroke-width="2"/>'
            f'<text x="192" y="188" fill="#8ea4ac" font-family="monospace" font-size="13" text-anchor="middle">{asset_id}</text>'
            "</svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")

    @router.post("/assets/import-minecraft")
    def import_minecraft_world(body: ImportMinecraftBody) -> Dict[str, Any]:
        check_safe_id(body.asset_id, "asset_id")
        raw_src = body.source_path.strip()
        src_path = Path(raw_src) if Path(raw_src).is_absolute() else (root / raw_src).resolve()
        if raw_src.replace("\\", "/").rstrip("/") == "examples/mc-anvil-sample" and not (src_path / "region" / "r.0.0.mca").is_file():
            write_sample_anvil_world(src_path)

        importer = MinecraftWorldImporter(root)
        try:
            if src_path.is_dir() or src_path.name.lower() == "level.dat":
                res = importer.import_world_save(
                    world_dir=src_path,
                    asset_id=body.asset_id,
                    bbox=body.bbox,
                    mood=body.mood,
                    build_blend=body.build_blend,
                    commercial_use=body.commercial_use,
                )
            elif src_path.is_file() and src_path.suffix.lower() == ".obj":
                res = importer.import_obj_region(
                    source_obj=src_path,
                    asset_id=body.asset_id,
                    mood=body.mood,
                    build_blend=body.build_blend,
                    commercial_use=body.commercial_use,
                )
            else:
                raise HTTPException(status_code=400, detail=f"Source must be an existing Minecraft save directory or Mineways .obj file: {raw_src}")
        except ImporterSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            cfg = load_config(root=root)
            blender_exe = cfg.blender_executable(root)
            thumb_script = root / "backend" / "ber" / "render_thumbnails.py"
            if blender_exe.is_file() and thumb_script.is_file():
                subprocess.run(
                    [
                        str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(thumb_script), "--", "--asset-id", res.asset_id, "--force",
                    ],
                    cwd=str(root), capture_output=True, timeout=60, check=False,
                )
        except Exception:
            pass

        store.log_audit(None, "MINECRAFT_WORLD_IMPORTED", {"asset_id": res.asset_id, "backend": res.backend_used, "uri": res.uri})
        return asdict(res)

    @router.post("/world/import-schematic")
    def import_open_schematic(body: ImportSchematicBody) -> Dict[str, Any]:
        check_safe_id(body.asset_id, "asset_id")
        importer = OpenSchematicImporter(root)
        if body.use_builtin_demo_schem or not body.schematic_path:
            src_path = root / "output" / "demo_schematics" / "fortress_gatehouse.schem"
            write_sample_fortress_schem(src_path)
        else:
            src_path = Path(body.schematic_path).expanduser().resolve()
            if not src_path.is_file():
                raise HTTPException(status_code=404, detail=f"Schematic file not found: {src_path}")
        try:
            res = importer.import_schematic_to_registry(src_path, asset_id=body.asset_id)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        store.log_audit(None, "OPEN_SCHEMATIC_IMPORTED", {"asset_id": body.asset_id, "uri": res["uri"]})
        return res

    @router.post("/assets/import-skin")
    def import_minecraft_skin_to_rig(body: ImportSkinBody) -> Dict[str, Any]:
        check_safe_id(body.asset_id, "asset_id")
        factory = SkinToRigFactory(project_root=root, blender_exe=cfg_live.blender_executable(root))
        try:
            if body.use_sample_hero_skin or (not body.skin_base64 and not body.skin_path):
                sample_png = root / "output" / "demo_skins" / f"{body.asset_id}_sample64.png"
                create_sample_hero_skin_64x64(sample_png)
                res = factory.import_skin_png(asset_id=body.asset_id, skin_png_path=sample_png, tags=body.tags, commercial_use=body.commercial_use)
            elif body.skin_base64:
                res = factory.import_skin_png(asset_id=body.asset_id, skin_base64=body.skin_base64, tags=body.tags, commercial_use=body.commercial_use)
            else:
                src_p = Path(body.skin_path or "").expanduser()
                if not src_p.is_absolute():
                    src_p = (root / src_p).resolve()
                res = factory.import_skin_png(asset_id=body.asset_id, skin_png_path=src_p, tags=body.tags, commercial_use=body.commercial_use)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        store.log_audit(None, "SKIN_RIGGED_CHARACTER_IMPORTED", {"asset_id": res.asset_id, "uri": res.uri, "outer_shells_built": res.outer_shells_built})
        return {**asdict(res), "thumbnail_url": f"/v1/assets/{res.asset_id}/thumbnail?ts={int(time.time() * 1000)}"}

    @router.post("/assets/forge-npr-character")
    def forge_npr_character_route(body: ForgeNPRCharacterBody) -> Dict[str, Any]:
        check_safe_id(body.asset_id, "asset_id")
        forge = NPRCharacterForge(project_root=root, blender_exe=cfg_live.blender_executable(root))

        def _resolve_opt(p: Optional[str]) -> Optional[Path]:
            if not p:
                return None
            cand = Path(p).expanduser()
            return cand if cand.is_absolute() else (root / cand).resolve()

        try:
            res = forge.forge_character(
                asset_id=body.asset_id,
                mode=body.mode,
                archetype=body.archetype,
                glb_path=_resolve_opt(body.glb_path),
                concept_image=_resolve_opt(body.concept_image_path),
                parts_dir=_resolve_opt(body.parts_dir),
                faces_dir=_resolve_opt(body.faces_dir),
                height_m=body.height_m,
                outline_thickness=body.outline_thickness,
                tags=body.tags,
                commercial_use=body.commercial_use,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        store.log_audit(None, "NPR_CHARACTER_FORGED", {"asset_id": res.asset_id, "uri": res.uri, "mode": res.mode})
        return {**asdict(res), "thumbnail_url": f"/v1/assets/{res.asset_id}/thumbnail?ts={int(time.time() * 1000)}"}

    @router.post("/world/build-25d-stage")
    def build_25d_stage_route(body: Build25DStageBody) -> Dict[str, Any]:
        check_safe_id(body.asset_id, "asset_id")
        builder = Multiplane25DStageBuilder(project_root=root, blender_exe=cfg_live.blender_executable(root))
        bg_p: Optional[Path] = None
        if body.bg_image_path:
            cand = Path(body.bg_image_path).expanduser()
            bg_p = cand if cand.is_absolute() else (root / cand).resolve()
        try:
            res = builder.build_stage(
                asset_id=body.asset_id,
                bg_image_path=bg_p,
                layers=body.layers,
                focal_length_mm=body.focal_length_mm,
                stage_width_m=body.stage_width_m,
                tags=body.tags,
                commercial_use=body.commercial_use,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        store.log_audit(None, "STAGE_25D_BUILT", {"asset_id": res.asset_id, "uri": res.uri, "planes": res.plane_count})
        return {**asdict(res), "thumbnail_url": f"/v1/assets/{res.asset_id}/thumbnail?ts={int(time.time() * 1000)}"}

    @router.post("/assets/import-bvh")
    def import_bvh_mocap_clip(body: ImportBVHBody) -> Dict[str, Any]:
        check_safe_id(body.clip_id, "clip_id")
        retargeter = BVHMocapRetargeter(project_root=root)
        try:
            if body.use_sample_bvh or (not body.bvh_text and not body.bvh_path):
                sample_p = root / "assets" / "motions" / "bvh" / f"{body.clip_id}_sample.bvh"
                write_builtin_sample_bvh(sample_p, style="heroic_slash")
                raw_bvh = sample_p.read_text(encoding="utf-8")
                src_name = sample_p.name
            elif body.bvh_text:
                raw_bvh = body.bvh_text
                src_name = "uploaded.bvh"
            else:
                src_p = Path(body.bvh_path or "").expanduser()
                if not src_p.is_absolute():
                    src_p = (root / src_p).resolve()
                if not src_p.is_file():
                    raise FileNotFoundError(f"BVH file not found: {src_p}")
                raw_bvh = src_p.read_text(encoding="utf-8", errors="replace")
                src_name = src_p.name
            info = retargeter.import_bvh_to_library(bvh_text=raw_bvh, clip_id=body.clip_id, loop=body.loop, source_name=src_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        store.log_audit(None, "BVH_MOCAP_IMPORTED", {"clip_id": body.clip_id, "frames": info["frame_count"]})
        return {"status": "IMPORTED", **info}

    @router.post("/assets/extract-video-motion")
    def extract_video_motion_route(body: ExtractVideoMotionBody) -> Dict[str, Any]:
        from backend.motion.video_pose_extractor import extract_bvh_from_video

        check_safe_id(body.clip_id, "clip_id")
        vbytes = b""
        fname = "reference.mp4"
        if body.video_base64:
            vbytes = base64.b64decode(body.video_base64.split(",", 1)[-1])
        elif body.video_path:
            vp = Path(body.video_path).expanduser().resolve()
            if not vp.is_file():
                raise HTTPException(status_code=404, detail=f"Video file not found: {vp}")
            vbytes = vp.read_bytes()
            fname = vp.name

        res = extract_bvh_from_video(
            video_bytes=vbytes, clip_id=body.clip_id, filename=fname,
            project_root=root, ffmpeg_exe=cfg_live.ffmpeg_executable(root), max_seconds=body.max_seconds,
        )
        store.log_audit(None, "VIDEO_MOCAP_EXTRACTED", {"clip_id": res.clip_id, "frames": res.frame_count})
        return {"status": "EXTRACTED", **asdict(res)}

    @router.post("/projects/{project_id}/critic-review")
    def run_visual_critic_route(project_id: str, body: CriticReviewBody) -> Dict[str, Any]:
        check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

        raw_obj = yaml.safe_load(proj["vsdl_yaml"])
        doc = VSDLDocument.model_validate(raw_obj)
        b_dir = project_build_dir(project_id)
        report = evaluate_and_optionally_repair_project(
            doc,
            build_dir=b_dir,
            auto_repair=body.auto_repair,
            use_vlm=bool(getattr(body, "use_vlm", False)),
        )

        if body.auto_repair and report.repaired_shots:
            new_yaml = yaml.safe_dump(doc.model_dump(mode="json", exclude_none=True), sort_keys=False, allow_unicode=True)
            comp = SceneCompiler(root).compile(doc)
            store.save_revision(
                project_id=project_id,
                kind="visual_critic_repair",
                summary=f"视觉导演自动修正 {len(report.repaired_shots)} 个分镜机位",
                vsdl_yaml=new_yaml,
                shot_hashes=comp.project_lock["shot_hashes"],
            )
            store.log_audit(project_id, "VISUAL_CRITIC_REPAIRED", {"repaired": report.repaired_shots, "avg": report.average_score})

        return asdict(report)

    @router.get("/audio/elevenlabs/voices")
    def list_elevenlabs_voices() -> Dict[str, Any]:
        live_cfg = load_config(root=root)
        el_studio = ElevenLabsAudioStudio(project_root=root, api_key=live_cfg.tts.elevenlabs_api_key, ffmpeg_exe=live_cfg.ffmpeg_executable(root))
        if not el_studio.is_configured:
            return {"configured": False, "voices": [], "count": 0, "subscription": {}, "default_role_map": DEFAULT_ELEVENLABS_VOICE_MAP}
        try:
            return {"configured": True, **el_studio.fetch_voices_and_quota()}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"ElevenLabs API 调用失败: {exc}") from exc

    @router.post("/audio/elevenlabs/generate-sfx")
    def generate_elevenlabs_sfx(body: GenerateElevenSFXBody) -> Dict[str, Any]:
        live_cfg = load_config(root=root)
        el_studio = ElevenLabsAudioStudio(project_root=root, api_key=live_cfg.tts.elevenlabs_api_key, ffmpeg_exe=live_cfg.ffmpeg_executable(root))
        try:
            res = el_studio.generate_sound_effect(
                sfx_id=body.sfx_id, prompt=body.prompt, duration_seconds=body.duration_seconds,
                prompt_influence=body.prompt_influence, loop=body.loop,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"ElevenLabs 文生音效失败: {exc}") from exc

        store.log_audit(None, "ELEVENLABS_SFX_GENERATED", {"sfx_id": res["sfx_id"], "cached": res["cached"]})
        return {"status": "READY", **res, "audio_url": f"/v1/audio/sfx/{res['sfx_id']}?ts={int(time.time() * 1000)}"}

    @router.post("/audio/elevenlabs/generate-music")
    def generate_elevenlabs_music(body: GenerateElevenMusicBody) -> Dict[str, Any]:
        live_cfg = load_config(root=root)
        el_studio = ElevenLabsAudioStudio(project_root=root, api_key=live_cfg.tts.elevenlabs_api_key, ffmpeg_exe=live_cfg.ffmpeg_executable(root))
        try:
            res = el_studio.generate_music_score(
                track_id=body.track_id, prompt=body.prompt, duration_sec=body.duration_sec, force_instrumental=body.force_instrumental,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"ElevenLabs 原创配乐生成失败: {exc}") from exc

        applied_project: Optional[str] = None
        if body.apply_to_project_id:
            check_safe_id(body.apply_to_project_id, "project_id")
            proj = store.get_project(body.apply_to_project_id)
            if proj and proj.get("vsdl_yaml"):
                raw_obj = yaml.safe_load(proj["vsdl_yaml"])
                raw_obj.setdefault("render", {})["bgm_asset"] = res["track_id"]
                raw_obj["render"]["score_theme"] = "none"
                doc = VSDLDocument.model_validate(raw_obj)
                comp = SceneCompiler(root).compile(doc)
                new_yaml = yaml.safe_dump(raw_obj, sort_keys=False, allow_unicode=True)
                store.save_revision(
                    project_id=body.apply_to_project_id, kind="elevenlabs_score",
                    summary=f"绑定 ElevenLabs 原创配乐 {res['track_id']}",
                    vsdl_yaml=new_yaml, shot_hashes=comp.project_lock["shot_hashes"],
                )
                applied_project = body.apply_to_project_id

        store.log_audit(None, "ELEVENLABS_MUSIC_GENERATED", {"track_id": res["track_id"], "cached": res["cached"]})
        return {"status": "READY", **res, "applied_project_id": applied_project, "audio_url": f"/v1/audio/bgm/{res['track_id']}?ts={int(time.time() * 1000)}"}

    @router.get("/audio/{category}/{filename}")
    def serve_audio_library_file(category: str, filename: str) -> FileResponse:
        if category not in ("sfx", "bgm"):
            raise HTTPException(status_code=400, detail="Unsupported audio category")
        clean_stem = filename[:-4] if filename.lower().endswith(".wav") else filename
        check_safe_id(clean_stem, "filename")
        base_dir = (root / "assets" / category).resolve()
        wav_file = (base_dir / f"{clean_stem}.wav").resolve()
        try:
            wav_file.relative_to(base_dir)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Blocked path") from exc
        if not wav_file.is_file():
            raise HTTPException(status_code=404, detail=f"Audio file not found: {filename}")
        return FileResponse(str(wav_file), media_type="audio/wav", filename=wav_file.name)

    @router.get("/assets/{asset_id}/versions")
    def get_asset_versions(asset_id: str) -> Dict[str, Any]:
        check_safe_id(asset_id, "asset_id")
        mf = root / "assets" / "registry" / f"{asset_id}.manifest.json"
        if not mf.is_file():
            raise HTTPException(status_code=404, detail=f"Asset not found: {asset_id}")
        item = json.loads(mf.read_text(encoding="utf-8"))
        return {
            "asset_id": asset_id, "versions": [item], "latest_uri": item["uri"],
            "content_sha256": item["content_sha256"], "license": item["license"], "provenance": item["provenance"],
        }

    @router.get("/skills")
    def list_studio_skills() -> Dict[str, Any]:
        skills = StudioSkillRegistry(root).list_skills()
        return {"items": skills, "count": len(skills)}

    @router.get("/telemetry/summary")
    def get_telemetry_summary() -> Dict[str, Any]:
        auditor = SecurityAndLicenseAuditor(root)
        sec_report = auditor.run_full_audit()
        measured_runs: List[Dict[str, Any]] = []
        out_root = root / "output"
        for rr_path in sorted(out_root.rglob("render_report.json")):
            try:
                rr = json.loads(rr_path.read_text(encoding="utf-8"))
                measured_runs.append(
                    {
                        "build_dir": rr_path.parent.relative_to(root).as_posix(),
                        "project_id": rr.get("project_id"),
                        "resolution": rr.get("resolution", [540, 960]),
                        "duration_frames": rr.get("duration_frames"),
                        "median_frame_sec": rr.get("median_frame_sec", 0.0),
                        "p95_frame_sec": rr.get("p95_frame_sec", 0.0),
                        "total_gpu_sec": rr.get("total_gpu_sec", sum(s.get("elapsed_sec", 0.0) for s in rr.get("shots", []))),
                        "stage_timings_sec": rr.get("stage_timings_sec", {}),
                        "cache_hits": len(rr.get("cache_hits", [])),
                        "cache_misses": len(rr.get("cache_misses", [])),
                        "film_mp4_bytes": rr.get("film_mp4_bytes", 0),
                        "png_sequence_bytes": rr.get("png_sequence_bytes", 0),
                    }
                )
            except Exception:
                continue

        return {
            "security_and_license_audit": asdict(sec_report),
            "measured_render_benchmarks": measured_runs,
            "recent_audit_events": store.list_audit_events(limit=25),
        }
