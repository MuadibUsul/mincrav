"""Voxel Animation Studio `/v1` Control Plane REST API (Master Plan §2.2, P3-01..06, P4-02/05).

Implements all 12 Master Plan §2.2 endpoints plus export bundle, media streaming,
asset replacement, and live cost/throughput/security telemetry:
- `POST /v1/projects` / `GET /v1/projects` / `GET /v1/projects/{id}`
- `PUT /v1/projects/{id}/brief`
- `POST /v1/projects/{id}/plan`
- `GET /v1/projects/{id}/vsdl` / `PUT /v1/projects/{id}/vsdl`
- `POST /v1/projects/{id}/compile`
- `POST /v1/projects/{id}/preview`
- `POST /v1/projects/{id}/render`
- `GET /v1/projects/{id}/revisions`
- `POST /v1/projects/{id}/swap-asset`
- `GET /v1/projects/{id}/export.zip`
- `GET /v1/projects/{id}/media/{kind}`
- `GET /v1/jobs/{job_id}`
- `POST /v1/shots/{shot_id}/review`
- `POST /v1/assets/search` / `GET /v1/assets/{id}/versions`
- `GET /v1/telemetry/summary`
"""

from __future__ import annotations

import hashlib
import json
import queue
import re
import subprocess
import threading
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml
from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from backend.agents.contracts import CreativeBrief
from backend.agents.pipeline import AgentOrchestrationPipeline
from backend.agents.provider import LLMProviderAdapter
from backend.agents.skills_registry import StudioSkillRegistry
from backend.api_v1.agent_routes import register_agent_routes
from backend.api_v1.asset_and_studio_routes import register_asset_and_studio_routes
from backend.api_v1.audio_v2_routes import register_audio_v2_routes
from backend.api_v1.hub_library_routes import register_hub_and_library_routes
from backend.api_v1.render_cloud_routes import register_render_cloud_routes
from backend.audio import DEFAULT_ELEVENLABS_VOICE_MAP, ElevenLabsAudioStudio
from backend.audio_v2 import DualMasterOrchestrator
from backend.ber.worker import BERWorker, classify_worker_failure
from backend.canvas import CanvasAICopilot, CanvasMutationError, InfiniteStoryboardEngine
from backend.compiler.scene_compiler import CompilationError, SceneCompiler
from backend.config import load_config
from backend.episodic import FeatureFilmPlanner
from backend.motion import BVHMocapRetargeter, write_builtin_sample_bvh
from backend.rig_factory.skin_to_rig import SkinToRigFactory, create_sample_hero_skin_64x64
from backend.security.auditor import SecurityAndLicenseAuditor
from backend.vsdl.models import VSDLDocument, parse_vsdl_text
from backend.workflow.job_manager import StudioRepository, WorkflowState
from backend.world.anvil_reader import write_sample_anvil_world
from backend.world.minecraft_importer import ImporterSecurityError, MinecraftWorldImporter
from backend.world.schematic_importer import OpenSchematicImporter, write_sample_fortress_schem

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _check_safe_id(val: str, name: str = "id") -> str:
    if not _SAFE_ID_RE.match(val):
        raise HTTPException(status_code=400, detail=f"Invalid {name}: {val!r}")
    return val


class CreateProjectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=120)
    project_id: Optional[str] = None
    brief: Optional[CreativeBrief] = None


class UpdateBriefBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brief: CreativeBrief
    expected_revision: Optional[int] = None


class PlanProjectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: Optional[int] = None
    render_mode: str = "preview"
    use_live_llm: bool = False


class PlanEpisodicBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: Optional[int] = None
    render_mode: str = "preview"
    use_live_llm: bool = False
    cast_count: int = Field(default=2, ge=1, le=4)
    scene_duration_sec: float = Field(default=30.0, ge=12.0, le=90.0)
    target_duration_frames: Optional[int] = Field(default=None, ge=96, le=216000)


class UpdateVSDLBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vsdl_yaml: str = Field(..., min_length=10)
    summary: str = "Manual VSDL update"
    expected_revision: Optional[int] = None


class SubmitRenderBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: Optional[int] = None
    run_synchronously: bool = False  # Optional test helper; defaults to async non-blocking Job queue
    dual_master: bool = False        # When True, outputs independent breath-synced `film_zh.mp4` + `film_en.mp4`
    force_offline: bool = False
    subtitles_enabled: Optional[bool] = None
    burn_subtitles: Optional[bool] = None


class SubtitleSettingsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subtitles_enabled: bool = False
    burn_subtitles: bool = False
    expected_revision: Optional[int] = None


class RemasterAudioBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score_theme: Optional[str] = None
    reverb_preset: Optional[str] = None
    bgm_asset: Optional[str] = None
    elevenlabs_music_prompt: Optional[str] = None
    force_offline_tts: bool = False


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


class SaveCanvasLayoutBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    positions: Optional[Dict[str, Tuple[float, float]]] = None
    notes: Optional[List[Dict[str, Any]]] = None
    viewport: Optional[Dict[str, float]] = None
    reset_positions: bool = False


class CanvasMutateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: str = Field(..., min_length=2, max_length=40)
    params: Dict[str, Any] = Field(default_factory=dict)
    expected_revision: Optional[int] = None


class CanvasAIExpandBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str = Field(default="split_dialogue_ots", min_length=2, max_length=48)
    target_id: str = Field(..., min_length=1, max_length=80)
    custom_prompt: str = Field(default="", max_length=600)
    expected_revision: Optional[int] = None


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


class ShotReviewBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str
    decision: str = Field(..., pattern="^(approve|request_revision)$")
    notes: str = Field(default="", max_length=1000)
    expected_revision: Optional[int] = None
    camera_position: Optional[Tuple[float, float, float]] = None
    camera_look_at: Optional[Tuple[float, float, float]] = None
    focal_length_mm: Optional[float] = Field(default=None, ge=10.0, le=250.0)
    roll_deg: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    handheld_sway: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    exposure: Optional[float] = Field(default=None, ge=-5.0, le=5.0)
    bone_keyframes: Optional[List[Dict[str, Any]]] = None
    camera_keyframes: Optional[List[Dict[str, Any]]] = None


class AssetSearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = ""
    type: Optional[str] = None
    rig_profile: Optional[str] = None
    capability: Optional[str] = None
    commercial_only: bool = False
    limit: int = Field(default=100, ge=1, le=200)


class SwapAssetBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_ref_id: str
    new_asset_uri: str
    expected_revision: Optional[int] = None


class ImportMinecraftBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_path: str = Field(..., min_length=1, max_length=1024)
    asset_id: str = Field(..., min_length=2, max_length=64)
    bbox: Tuple[int, int, int, int, int, int] = (0, 64, 0, 15, 75, 15)
    mood: str = Field(default="night_fog", pattern="^(night_fog|daylight)$")
    build_blend: bool = True
    commercial_use: bool = False


def create_v1_router(
    project_root: Path,
    repo: Optional[StudioRepository] = None,
    worker_factory: Optional[Callable[[Path], BERWorker]] = None,
) -> Tuple[APIRouter, Callable[[], None]]:
    root = project_root.resolve()
    studio_db = root / "output" / "studio_v1.db"
    store = repo or StudioRepository(studio_db)
    mk_worker = worker_factory or (lambda r: BERWorker(project_root=r))
    cfg_live = load_config(root=root)
    canvas_engine = InfiniteStoryboardEngine(
        project_root=root,
        ffmpeg_exe=cfg_live.ffmpeg_executable(root),
        blender_exe=cfg_live.blender_executable(root),
    )

    job_queue: queue.Queue[Tuple[str, str, str, str]] = queue.Queue()
    stop_evt = threading.Event()

    def _project_build_dir(project_id: str) -> Path:
        _check_safe_id(project_id, "project_id")
        if project_id == "the_red_door_30s" and (root / "output" / "red_door_30s" / "film.mp4").is_file():
            return (root / "output" / "red_door_30s").resolve()
        if project_id == "red_door_p0_slice" and (root / "output" / "p0_vertical_slice" / "film.mp4").is_file():
            return (root / "output" / "p0_vertical_slice").resolve()
        target = (root / "output" / "projects" / project_id).resolve()
        target.relative_to((root / "output").resolve())
        return target

    def _seed_verified_showcases() -> None:
        """Auto-register pre-rendered benchmark films on disk so the Studio opens with rich live data."""
        seeds = [
            (
                "the_red_door_30s",
                "《红门》The Red Door · 30s 基准成片",
                root / "examples" / "red-door" / "scene.vsdl.yaml",
                root / "output" / "red_door_30s",
            ),
            (
                "red_door_p0_slice",
                "《红门》P0 · 15s 垂直技术切片",
                root / "examples" / "vertical-slice" / "scene.vsdl.yaml",
                root / "output" / "p0_vertical_slice",
            ),
            (
                "proj_e1af024234",
                "暴风雪哨所 · Winter Watch (DeepSeek 实机导演)",
                root / "output" / "live_llm_probe.vsdl.yaml",
                root / "output" / "projects" / "proj_e1af024234",
            ),
            (
                "episodic_alliance_60s",
                "《霜火盟约》三场跨地图双主角对手戏样片 (v0.2 长片引擎)",
                root / "output" / "projects" / "episodic_alliance_60s" / "scene.vsdl.yaml",
                root / "output" / "projects" / "episodic_alliance_60s",
            ),
            (
                "iron_vanguard_hd",
                "《黑铁誓言 · Iron Vanguard》1080p 光追体积神光电影样片",
                root / "examples" / "iron-vanguard" / "scene.vsdl.yaml",
                root / "output" / "projects" / "iron_vanguard_hd",
            ),
            (
                "vanguard_clash_hd",
                "《要塞破晓 · Vanguard Clash》1080p 铁骑冲锋与刀剑顿帧特效样片",
                root / "examples" / "vanguard-clash" / "scene.vsdl.yaml",
                root / "output" / "projects" / "vanguard_clash_hd",
            ),
            (
                "organic_motion_hd",
                "《丝滑生物力学基准 · Organic Motion v2》1080p 真IK重心与弹簧惯性样片",
                root / "examples" / "organic-motion-showcase" / "scene.vsdl.yaml",
                root / "output" / "projects" / "organic_motion_hd",
            ),
            (
                "ardonia_dawn_hd",
                "《阿尔多尼亚破晓 · Ardonia Dawn》1080p 战争之歌级多机位武打与内嵌微表情样片",
                root / "examples" / "songs-of-war-ardonia-dawn" / "scene.vsdl.yaml",
                root / "output" / "projects" / "ardonia_dawn_hd",
            ),
        ]
        for pid, title, vsdl_path, out_dir in seeds:
            if store.get_project(pid) is not None or not vsdl_path.is_file() or not (out_dir / "film.mp4").is_file():
                continue
            try:
                vsdl_text = vsdl_path.read_text(encoding="utf-8")
                doc = parse_vsdl_text(vsdl_text, fmt="yaml")
                comp = SceneCompiler(root).compile(doc)
                seed_prompts = {
                    "iron_vanguard_hd": "暮色双塔要塞城门前，丁达尔神光破云而出；重装黑铁守誓者横持阔刃重剑与青铜纹章塔盾驻守石板大道，立下死守城门的千钧誓言。",
                    "episodic_alliance_60s": "三幕跨地图长篇叙事：探险者与精灵女游侠在暴雪哨所结盟，深入古老祭坛遗迹破译符文，最终在暗夜峡谷哨所合力推开绯红秘境大门。",
                }
                store.create_project(
                    title=title,
                    project_id=pid,
                    brief={
                        "title": title,
                        "prompt": seed_prompts.get(pid, "雨夜森林深处，小探险家沿石板路走向木屋，犹豫伸手推开红门，室内深红光芒暴涨。"),
                        "style": "cinematic_voxel_rain_night",
                        "audience": "short_form_vertical",
                        "fps": doc.film.fps,
                        "duration_frames": doc.film.duration_frames,
                        "resolution": list(doc.film.resolution),
                        "preferred_character": "boy_explorer_001",
                        "preferred_environment": "cabin_wood_001",
                    },
                )
                store.transition_state(pid, WorkflowState.COMPILING)
                store.save_revision(
                    project_id=pid,
                    kind="benchmark_seed",
                    summary=f"已加载实机验证成片 ({doc.film.duration_frames} 帧, 全部命中内容寻址缓存)",
                    vsdl_yaml=vsdl_text,
                    shot_hashes=comp.project_lock["shot_hashes"],
                )
                store.transition_state(pid, WorkflowState.FINAL_RENDERING)
                store.transition_state(pid, WorkflowState.COMPLETED)
            except Exception:
                continue

    _seed_verified_showcases()

    def _execute_render_job(job_id: str, project_id: str, vsdl_yaml: str, mode: str) -> None:
        try:
            is_dual = mode.startswith("dual_")
            force_off = mode.endswith("_offline")
            clean_mode = mode.replace("dual_", "").replace("_offline", "")
            store.update_job(
                job_id,
                status="RUNNING",
                progress=4.0,
                message=f"Starting {'Dual-Master (ZH+EN) ' if is_dual else ''}{clean_mode} build",
            )
            doc = parse_vsdl_text(vsdl_yaml, fmt="yaml")
            # Enforce requested render mode (preview=540x960 vs final=film.resolution)
            raw_dict = json.loads(doc.model_dump_json())
            raw_dict["render"]["mode"] = "final" if clean_mode == "final" else "preview"
            doc = VSDLDocument.model_validate(raw_dict)

            target_state = WorkflowState.FINAL_RENDERING if clean_mode == "final" else WorkflowState.PREVIEW_RENDERING
            try:
                store.transition_state(project_id, target_state)
            except ValueError:
                pass

            bdir = _project_build_dir(project_id)
            if is_dual:
                live_cfg = load_config(root=root)
                orch = DualMasterOrchestrator(project_root=root, config=live_cfg)
                dm_rep = orch.build_dual_master(
                    doc=doc,
                    build_dir=bdir,
                    worker_factory=lambda: mk_worker(root),
                    force_offline=force_off,
                    on_progress=lambda msg, pct: store.update_job(
                        job_id, status="RUNNING", progress=round(float(pct) * 100.0, 1), message=msg
                    ),
                )
                end_state = WorkflowState.COMPLETED if clean_mode == "final" else WorkflowState.REVIEW
                try:
                    store.transition_state(project_id, end_state)
                except ValueError:
                    pass
                out_payload = {
                    "dual_master": True,
                    **asdict(dm_rep),
                    "preview_url": f"/v1/projects/{project_id}/media/preview_zh",
                    "film_url": f"/v1/projects/{project_id}/media/film_zh",
                    "film_zh_url": f"/v1/projects/{project_id}/media/film_zh",
                    "film_en_url": f"/v1/projects/{project_id}/media/film_en",
                    "preview_zh_url": f"/v1/projects/{project_id}/media/preview_zh",
                    "preview_en_url": f"/v1/projects/{project_id}/media/preview_en",
                    "export_zip_url": f"/v1/projects/{project_id}/export.zip",
                }
                store.update_job(
                    job_id,
                    status="COMPLETED",
                    progress=100.0,
                    message=f"双母带成片就绪 (ZH {dm_rep.zh.duration_sec}s / EN {dm_rep.en.duration_sec}s · 共享复用 {dm_rep.shared_silent_shots_reused} 镜)",
                    failure_class=None,
                    result=out_payload,
                )
                return

            worker = mk_worker(root)
            res = worker.build_project(
                doc,
                bdir,
                vsdl_source_text=yaml.safe_dump(raw_dict, sort_keys=False, allow_unicode=True),
                on_progress=lambda msg, pct: store.update_job(job_id, status="RUNNING", progress=pct, message=msg),
            )
            end_state = WorkflowState.COMPLETED if clean_mode == "final" else WorkflowState.REVIEW
            try:
                store.transition_state(project_id, end_state)
            except ValueError:
                pass

            out_payload = {
                **asdict(res),
                "preview_url": f"/v1/projects/{project_id}/media/preview",
                "film_url": f"/v1/projects/{project_id}/media/film",
                "export_zip_url": f"/v1/projects/{project_id}/export.zip",
            }
            store.update_job(
                job_id,
                status="COMPLETED" if res.qa_passed else "FAILED",
                progress=100.0,
                message="Render & QA passed" if res.qa_passed else "QA checks failed",
                failure_class=None if res.qa_passed else "QA_GATE_FAILED",
                result=out_payload,
            )
        except Exception as exc:
            f_cls = classify_worker_failure(1, str(exc))
            store.update_job(
                job_id,
                status="FAILED",
                message="Render job failed",
                failure_class=f_cls,
                error=str(exc),
            )
            try:
                store.transition_state(project_id, WorkflowState.FAILED)
            except Exception:
                pass

    def _bg_loop() -> None:
        while not stop_evt.is_set():
            try:
                job_id, pid, vsdl_text, mode = job_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                _execute_render_job(job_id, pid, vsdl_text, mode)
            finally:
                job_queue.task_done()

    bg_thread = threading.Thread(target=_bg_loop, daemon=True, name="vas-v1-worker")
    bg_thread.start()

    def shutdown_worker() -> None:
        stop_evt.set()
        bg_thread.join(timeout=0.5)

    router = APIRouter(prefix="/v1", tags=["Voxel Animation Studio v1"])

    @router.post("/projects")
    def create_project(
        body: CreateProjectBody,
        idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    ) -> Dict[str, Any]:
        if body.project_id:
            _check_safe_id(body.project_id, "project_id")
        try:
            replay = store.check_idempotency(idempotency_key, "POST /v1/projects", body.model_dump())
            if replay is not None:
                return replay
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        proj = store.create_project(
            title=body.title,
            project_id=body.project_id,
            brief=body.brief.model_dump() if body.brief else None,
        )
        store.save_idempotency(idempotency_key, "POST /v1/projects", body.model_dump(), proj)
        return proj

    @router.get("/projects")
    def list_projects() -> Dict[str, Any]:
        items = store.list_projects()
        return {"items": items, "count": len(items)}

    @router.get("/projects/{project_id}")
    def get_project(project_id: str) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        bdir = _project_build_dir(project_id)
        proj["has_preview_mp4"] = (bdir / "preview.mp4").is_file()
        proj["has_film_mp4"] = (bdir / "film.mp4").is_file()
        proj["has_film_zh_mp4"] = (bdir / "film_zh.mp4").is_file()
        proj["has_film_en_mp4"] = (bdir / "film_en.mp4").is_file()
        proj["has_preview_zh_mp4"] = (bdir / "preview_zh.mp4").is_file()
        proj["has_preview_en_mp4"] = (bdir / "preview_en.mp4").is_file()
        dm_rep_f = bdir / "dual_master_report.json"
        if dm_rep_f.is_file():
            try:
                proj["dual_master_report"] = json.loads(dm_rep_f.read_text(encoding="utf-8"))
            except Exception:
                proj["dual_master_report"] = None
        return proj

    @router.put("/projects/{project_id}/brief")
    def update_brief(
        project_id: str,
        body: UpdateBriefBody,
        idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    ) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        try:
            replay = store.check_idempotency(idempotency_key, f"PUT /v1/projects/{project_id}/brief", body.model_dump())
            if replay is not None:
                return replay
            updated = store.save_revision(
                project_id=project_id,
                kind="brief",
                summary=f"Updated CreativeBrief: {body.brief.title}",
                expected_revision=body.expected_revision,
                brief=body.brief.model_dump(),
            )
            store.save_idempotency(idempotency_key, f"PUT /v1/projects/{project_id}/brief", body.model_dump(), updated)
            return updated
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/projects/{project_id}/plan")
    def plan_project(
        project_id: str,
        body: PlanProjectBody,
        idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    ) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        if not proj.get("brief"):
            raise HTTPException(status_code=400, detail="Project has no CreativeBrief; call PUT /brief first")
        if body.expected_revision is not None and proj["current_revision"] != body.expected_revision:
            raise HTTPException(status_code=409, detail="Revision conflict")

        try:
            replay = store.check_idempotency(idempotency_key, f"POST /v1/projects/{project_id}/plan", body.model_dump())
            if replay is not None:
                return replay
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        try:
            store.transition_state(project_id, WorkflowState.PLANNING)
        except ValueError:
            pass

        cfg = load_config(root=root)
        provider = LLMProviderAdapter(config=cfg, allow_live_llm=body.use_live_llm)
        pipeline = AgentOrchestrationPipeline(project_root=root, provider=provider)
        brief_model = CreativeBrief.model_validate(proj["brief"])
        outcome = pipeline.plan_to_vsdl(
            project_id=project_id,
            brief_input=brief_model,
            revision_id=proj["current_revision"] + 1,
            render_mode=body.render_mode,
        )

        if outcome.status == "BLOCKED" or outcome.vsdl_yaml is None or outcome.compilation is None:
            store.transition_state(project_id, WorkflowState.BLOCKED, repair_rounds=outcome.repair_rounds_used)
            resp = {
                "status": "BLOCKED",
                "project_id": project_id,
                "repair_rounds_used": outcome.repair_rounds_used,
                "diagnostics": outcome.blocking_diagnostics,
                "telemetry": outcome.telemetry,
            }
            store.save_idempotency(idempotency_key, f"POST /v1/projects/{project_id}/plan", body.model_dump(), resp)
            return resp

        store.transition_state(project_id, WorkflowState.COMPILING, repair_rounds=outcome.repair_rounds_used)
        updated = store.save_revision(
            project_id=project_id,
            kind="agent_plan",
            summary=f"7-Agent plan compiled (repair_rounds={outcome.repair_rounds_used})",
            vsdl_yaml=outcome.vsdl_yaml,
            shot_hashes=outcome.compilation.project_lock["shot_hashes"],
            agent_trace=outcome.envelopes,
        )
        resp = {
            "status": "COMPILED",
            "project": updated,
            "repair_rounds_used": outcome.repair_rounds_used,
            "shot_hashes": outcome.compilation.project_lock["shot_hashes"],
            "agent_count": len(outcome.envelopes),
            "telemetry": outcome.telemetry,
        }
        store.save_idempotency(idempotency_key, f"POST /v1/projects/{project_id}/plan", body.model_dump(), resp)
        return resp

    @router.post("/projects/{project_id}/plan-episodic")
    def plan_episodic_project(
        project_id: str,
        body: PlanEpisodicBody,
        idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    ) -> Dict[str, Any]:
        """Hierarchical Act -> Scene -> Shot Feature-Film Planner with Multi-Actor Cast & ContinuityLedger."""
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        if not proj.get("brief"):
            raise HTTPException(status_code=400, detail="Project has no CreativeBrief; call PUT /brief first")
        if body.expected_revision is not None and proj["current_revision"] != body.expected_revision:
            raise HTTPException(status_code=409, detail="Revision conflict")

        try:
            replay = store.check_idempotency(
                idempotency_key, f"POST /v1/projects/{project_id}/plan-episodic", body.model_dump()
            )
            if replay is not None:
                return replay
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        try:
            store.transition_state(project_id, WorkflowState.PLANNING)
        except ValueError:
            pass

        cfg = load_config(root=root)
        provider = LLMProviderAdapter(
            config=cfg,
            allow_live_llm=body.use_live_llm,
            max_project_tokens=6_000_000,
        )
        planner = FeatureFilmPlanner(project_root=root, provider=provider)
        brief_dict = dict(proj["brief"])
        if body.target_duration_frames is not None:
            brief_dict["duration_frames"] = int(body.target_duration_frames)
        brief_model = CreativeBrief.model_validate(brief_dict)

        bdir = _project_build_dir(project_id)
        outcome = planner.plan_feature_film(
            project_id=project_id,
            brief=brief_model,
            cast_count=body.cast_count,
            scene_duration_sec=body.scene_duration_sec,
            render_mode=body.render_mode,
            checkpoint_dir=bdir / "scenes",
        )

        store.transition_state(project_id, WorkflowState.COMPILING)
        updated = store.save_revision(
            project_id=project_id,
            kind="episodic_feature_plan",
            summary=(
                f"幕-场-镜三级编排完成 ({len(outcome.vsdl_doc.acts)}幕 · {len(outcome.vsdl_doc.scenes)}场 · "
                f"{len(outcome.vsdl_doc.shots)}镜 · {len(outcome.ledger.cast)}名角色)"
            ),
            brief=brief_dict,
            vsdl_yaml=outcome.vsdl_yaml,
            shot_hashes=outcome.compilation.project_lock["shot_hashes"],
        )
        resp = {
            "status": "COMPILED",
            "project": updated,
            "acts_count": len(outcome.vsdl_doc.acts),
            "scenes_count": len(outcome.vsdl_doc.scenes),
            "shots_count": len(outcome.vsdl_doc.shots),
            "scenes_resumed_from_checkpoint": outcome.scenes_resumed_from_checkpoint,
            "cast_roster": outcome.ledger.to_prompt_context()["cast_roster"],
            "shot_hashes": outcome.compilation.project_lock["shot_hashes"],
            "telemetry": outcome.telemetry,
        }
        store.save_idempotency(
            idempotency_key, f"POST /v1/projects/{project_id}/plan-episodic", body.model_dump(), resp
        )
        return resp

    @router.get("/projects/{project_id}/scenes")
    def get_project_scenes(project_id: str) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
        bdir = _project_build_dir(project_id)
        ledger_file = bdir / "scenes" / "continuity_ledger.json"
        ledger_data = json.loads(ledger_file.read_text(encoding="utf-8")) if ledger_file.is_file() else None
        return {
            "project_id": project_id,
            "acts": [a.model_dump() for a in doc.acts],
            "scenes": [s.model_dump() for s in doc.scenes],
            "shot_count": len(doc.shots),
            "duration_frames": doc.film.duration_frames,
            "continuity_ledger": ledger_data,
        }

    @router.get("/projects/{project_id}/vsdl")
    def get_vsdl(project_id: str) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="VSDL not yet available for project")
        doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
        return {
            "project_id": project_id,
            "revision": proj["current_revision"],
            "vsdl_yaml": proj["vsdl_yaml"],
            "vsdl": json.loads(doc.model_dump_json()),
            "shot_hashes": proj["shot_hashes"],
        }

    @router.put("/projects/{project_id}/vsdl")
    def put_vsdl(project_id: str, body: UpdateVSDLBody) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        try:
            doc = parse_vsdl_text(body.vsdl_yaml, fmt="yaml")
            comp = SceneCompiler(root).compile(doc)
        except CompilationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "diagnostics": [asdict(d) for d in exc.diagnostics]},
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        prev_hashes = proj.get("shot_hashes") or {}
        new_hashes = comp.project_lock["shot_hashes"]
        changed_shots = [sid for sid, h in new_hashes.items() if prev_hashes.get(sid) != h]
        cached_shots = [sid for sid, h in new_hashes.items() if prev_hashes.get(sid) == h]

        try:
            updated = store.save_revision(
                project_id=project_id,
                kind="vsdl_edit",
                summary=body.summary,
                expected_revision=body.expected_revision,
                vsdl_yaml=body.vsdl_yaml,
                shot_hashes=new_hashes,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "project": updated,
            "changed_shots": changed_shots,
            "cached_shots": cached_shots,
            "shot_hashes": new_hashes,
        }

    @router.post("/projects/{project_id}/compile")
    def compile_project(project_id: str) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        try:
            doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
            compiler = SceneCompiler(root)
            comp = compiler.compile(doc)
            bdir = _project_build_dir(project_id)
            paths = compiler.write_build_artifacts(comp, bdir)
        except CompilationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "diagnostics": [asdict(d) for d in exc.diagnostics]},
            ) from exc

        cache_file = bdir / "cache_index.json"
        on_disk_cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}
        forecast = {
            sm.shot_id: (
                "CACHE_HIT"
                if on_disk_cache.get(sm.shot_id, {}).get("shot_hash") == sm.shot_hash
                and on_disk_cache.get(sm.shot_id, {}).get("status") == "COMPLETE"
                else "WILL_RENDER"
            )
            for sm in comp.shot_manifests
        }
        return {
            "project_id": project_id,
            "revision": proj["current_revision"],
            "shot_hashes": comp.project_lock["shot_hashes"],
            "cache_forecast": forecast,
            "dependency_dag": comp.timeline_ir.dependency_dag,
            "commercial_safe": comp.license_manifest["all_commercial_safe"],
            "artifacts": {k: str(v) for k, v in paths.items()},
        }

    def _apply_subtitle_overrides_to_vsdl(
        vsdl_yaml: str,
        subtitles_enabled: Optional[bool],
        burn_subtitles: Optional[bool],
    ) -> str:
        if subtitles_enabled is None and burn_subtitles is None:
            return vsdl_yaml
        doc = parse_vsdl_text(vsdl_yaml, fmt="yaml")
        raw = doc.model_dump(mode="python")
        if subtitles_enabled is not None:
            raw["render"]["subtitles_enabled"] = bool(subtitles_enabled)
            if not subtitles_enabled:
                raw["render"]["burn_subtitles"] = False
        if burn_subtitles is not None:
            raw["render"]["burn_subtitles"] = bool(burn_subtitles)
            if burn_subtitles:
                raw["render"]["subtitles_enabled"] = True
        validated = VSDLDocument.model_validate(raw)
        return yaml.safe_dump(validated.model_dump(mode="json", exclude_none=True), sort_keys=False, allow_unicode=True)

    def _enqueue_dual_master(
        project_id: str,
        stage: str,
        run_sync: bool,
        force_offline: bool = False,
        expected_rev: Optional[int] = None,
        subtitles_enabled: Optional[bool] = None,
        burn_subtitles: Optional[bool] = None,
    ) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        if expected_rev is not None and proj["current_revision"] != expected_rev:
            raise HTTPException(status_code=409, detail="Revision conflict")

        eff_vsdl = _apply_subtitle_overrides_to_vsdl(proj["vsdl_yaml"], subtitles_enabled, burn_subtitles)
        eff_stage = f"dual_{stage}{'_offline' if force_offline else ''}"
        inp_hash = hashlib.sha256(f"{eff_stage}:{eff_vsdl}".encode("utf-8")).hexdigest()
        job, reused = store.create_or_reuse_job(
            project_id=project_id,
            revision=proj["current_revision"],
            stage=eff_stage,
            input_hash=inp_hash,
        )
        if not reused:
            if run_sync:
                _execute_render_job(job["job_id"], project_id, eff_vsdl, eff_stage)
                job = store.get_job(job["job_id"]) or job
            else:
                job_queue.put_nowait((job["job_id"], project_id, eff_vsdl, eff_stage))
        return {**job, "reused_existing_job": reused}

    def _enqueue_render(project_id: str, stage: str, body: SubmitRenderBody) -> Dict[str, Any]:
        if body.dual_master:
            return _enqueue_dual_master(
                project_id,
                stage,
                body.run_synchronously,
                body.force_offline,
                body.expected_revision,
                body.subtitles_enabled,
                body.burn_subtitles,
            )
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        if body.expected_revision is not None and proj["current_revision"] != expected_rev if (expected_rev := body.expected_revision) is not None else False:
            raise HTTPException(status_code=409, detail="Revision conflict")

        eff_vsdl = _apply_subtitle_overrides_to_vsdl(
            proj["vsdl_yaml"], body.subtitles_enabled, body.burn_subtitles
        )
        inp_hash = hashlib.sha256(f"{stage}:{eff_vsdl}".encode("utf-8")).hexdigest()
        job, reused = store.create_or_reuse_job(
            project_id=project_id,
            revision=proj["current_revision"],
            stage=stage,
            input_hash=inp_hash,
        )
        if not reused:
            if body.run_synchronously:
                _execute_render_job(job["job_id"], project_id, eff_vsdl, stage)
                job = store.get_job(job["job_id"]) or job
            else:
                job_queue.put_nowait((job["job_id"], project_id, eff_vsdl, stage))
        return {**job, "reused_existing_job": reused}

    @router.patch("/projects/{project_id}/subtitle-settings")
    def update_subtitle_settings(project_id: str, body: SubtitleSettingsBody) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        eff_vsdl = _apply_subtitle_overrides_to_vsdl(
            proj["vsdl_yaml"], body.subtitles_enabled, body.burn_subtitles
        )
        doc = parse_vsdl_text(eff_vsdl, fmt="yaml")
        comp = SceneCompiler(root).compile(doc)
        try:
            updated = store.save_revision(
                project_id=project_id,
                kind="subtitle_settings",
                summary=f"Updated subtitle settings (enabled={doc.render.subtitles_enabled}, burn={doc.render.burn_subtitles})",
                expected_revision=body.expected_revision,
                vsdl_yaml=eff_vsdl,
                shot_hashes=comp.project_lock["shot_hashes"],
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "project": updated,
            "subtitles_enabled": doc.render.subtitles_enabled,
            "burn_subtitles": doc.render.burn_subtitles,
        }

    @router.post("/projects/{project_id}/preview")
    def submit_preview(project_id: str, body: SubmitRenderBody = SubmitRenderBody()) -> Dict[str, Any]:
        return _enqueue_render(project_id, "preview", body)

    @router.post("/projects/{project_id}/render")
    def submit_final_render(project_id: str, body: SubmitRenderBody = SubmitRenderBody()) -> Dict[str, Any]:
        return _enqueue_render(project_id, "final", body)

    @router.post("/projects/{project_id}/remaster-audio")
    def remaster_audio(project_id: str, body: RemasterAudioBody = RemasterAudioBody()) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        bdir = _project_build_dir(project_id)
        try:
            doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
            bgm_override = body.bgm_asset
            if body.elevenlabs_music_prompt and body.elevenlabs_music_prompt.strip():
                live_cfg = load_config(root=root)
                el_studio = ElevenLabsAudioStudio(
                    project_root=root,
                    api_key=live_cfg.tts.elevenlabs_api_key,
                    ffmpeg_exe=live_cfg.ffmpeg_executable(root),
                )
                dur_s = max(5.0, doc.film.duration_frames / float(doc.film.fps))
                m_res = el_studio.generate_music_score(
                    track_id=f"{project_id}_el_score",
                    prompt=body.elevenlabs_music_prompt.strip(),
                    duration_sec=dur_s,
                    force_instrumental=True,
                )
                bgm_override = m_res["track_id"]

            worker = mk_worker(root)
            res = worker.remaster_project_audio(
                doc=doc,
                build_dir=bdir,
                score_theme=body.score_theme,
                reverb_preset=body.reverb_preset,
                bgm_asset_override=bgm_override,
                force_offline_tts=body.force_offline_tts,
            )
            return {"status": "REMASTERED", **res}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.get("/projects/{project_id}/revisions")
    def get_revisions(project_id: str) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        if store.get_project(project_id) is None:
            raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
        revs = store.list_revisions(project_id)
        return {"project_id": project_id, "revisions": revs, "count": len(revs)}

    def _compute_cache_forecast(comp_out: Any, bdir: Path) -> Dict[str, str]:
        cache_file = bdir / "cache_index.json"
        on_disk_cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}
        return {
            sm.shot_id: (
                "CACHE_HIT"
                if on_disk_cache.get(sm.shot_id, {}).get("shot_hash") == sm.shot_hash
                and on_disk_cache.get(sm.shot_id, {}).get("status") == "COMPLETE"
                else "WILL_RENDER"
            )
            for sm in comp_out.shot_manifests
        }

    @router.get("/projects/{project_id}/canvas")
    def get_project_canvas(project_id: str) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
        bdir = _project_build_dir(project_id)
        forecast: Dict[str, str] = {}
        try:
            comp = SceneCompiler(root).compile(doc)
            forecast = _compute_cache_forecast(comp, bdir)
        except Exception:
            forecast = {}
        return canvas_engine.build_canvas_graph(proj, doc, bdir, cache_forecast=forecast)

    @router.put("/projects/{project_id}/canvas")
    def save_project_canvas_layout(project_id: str, body: SaveCanvasLayoutBody) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail="Project not found")
        bdir = _project_build_dir(project_id)
        if body.reset_positions:
            lf = canvas_engine.layout_file(bdir)
            saved = canvas_engine.load_saved_layout(bdir)
            saved["positions"] = {}
            lf.parent.mkdir(parents=True, exist_ok=True)
            lf.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
            return {"status": "RESET", "layout": saved}
        payload: Dict[str, Any] = {}
        if body.positions is not None:
            payload["positions"] = {k: list(v) for k, v in body.positions.items()}
        if body.notes is not None:
            payload["notes"] = body.notes
        if body.viewport is not None:
            payload["viewport"] = body.viewport
        saved = canvas_engine.save_layout(bdir, payload)
        return {"status": "SAVED", "layout": saved}

    @router.post("/projects/{project_id}/canvas/mutate")
    def mutate_project_canvas(project_id: str, body: CanvasMutateBody) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        if body.expected_revision is not None and proj["current_revision"] != body.expected_revision:
            raise HTTPException(status_code=409, detail="Revision conflict")

        try:
            doc, new_yaml, summary = canvas_engine.apply_mutation(proj["vsdl_yaml"], body.op, body.params)
            comp = SceneCompiler(root).compile(doc)
        except CanvasMutationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CompilationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "diagnostics": [asdict(d) for d in exc.diagnostics]},
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        prev_hashes = proj.get("shot_hashes") or {}
        new_hashes = comp.project_lock["shot_hashes"]
        changed_shots = [sid for sid, h in new_hashes.items() if prev_hashes.get(sid) != h]
        cached_shots = [sid for sid, h in new_hashes.items() if prev_hashes.get(sid) == h]

        new_brief: Optional[Dict[str, Any]] = None
        if body.op == "update_story" and ("prompt" in body.params or "title" in body.params):
            new_brief = dict(proj.get("brief") or {})
            if "prompt" in body.params:
                new_brief["prompt"] = str(body.params["prompt"])[:2000]
            if "title" in body.params and str(body.params["title"]).strip():
                new_brief["title"] = str(body.params["title"]).strip()[:120]

        updated = store.save_revision(
            project_id=project_id,
            kind="canvas_edit",
            summary=summary,
            brief=new_brief,
            vsdl_yaml=new_yaml,
            shot_hashes=new_hashes,
        )
        bdir = _project_build_dir(project_id)
        forecast = _compute_cache_forecast(comp, bdir)
        graph = canvas_engine.build_canvas_graph(updated, doc, bdir, cache_forecast=forecast)
        return {
            "project": updated,
            "canvas": graph,
            "vsdl_yaml": new_yaml,
            "changed_shots": changed_shots,
            "cached_shots": cached_shots,
        }

    @router.post("/projects/{project_id}/canvas/ai-expand")
    def ai_expand_project_canvas_node(project_id: str, body: CanvasAIExpandBody) -> Dict[str, Any]:
        """P3 Infinite Canvas AI Co-Pilot: split dialogue into 180° OTS, inject combat clashes, or fix framing."""
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        if body.expected_revision is not None and proj["current_revision"] != body.expected_revision:
            raise HTTPException(status_code=409, detail="Revision conflict")

        bdir = _project_build_dir(project_id)
        copilot = CanvasAICopilot(root)
        try:
            doc, new_yaml, summary, created_ids = copilot.expand_node(
                vsdl_yaml=proj["vsdl_yaml"],
                mode=body.mode,
                target_id=body.target_id,
                custom_prompt=body.custom_prompt,
                build_dir=bdir,
            )
            comp = SceneCompiler(root).compile(doc)
        except CompilationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "diagnostics": [asdict(d) for d in exc.diagnostics]},
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        prev_hashes = proj.get("shot_hashes") or {}
        new_hashes = comp.project_lock["shot_hashes"]
        changed_shots = [sid for sid, h in new_hashes.items() if prev_hashes.get(sid) != h]
        cached_shots = [sid for sid, h in new_hashes.items() if prev_hashes.get(sid) == h]

        updated = store.save_revision(
            project_id=project_id,
            kind="canvas_ai_expand",
            summary=summary,
            vsdl_yaml=new_yaml,
            shot_hashes=new_hashes,
        )
        forecast = _compute_cache_forecast(comp, bdir)
        graph = canvas_engine.build_canvas_graph(updated, doc, bdir, cache_forecast=forecast)
        return {
            "project": updated,
            "canvas": graph,
            "vsdl_yaml": new_yaml,
            "summary": summary,
            "created_shot_ids": created_ids,
            "changed_shots": changed_shots,
            "cached_shots": cached_shots,
        }

    @router.get("/projects/{project_id}/shots/{shot_id}/thumbnail")
    def serve_shot_storyboard_thumbnail(project_id: str, shot_id: str, phase: str = "mid") -> FileResponse:
        _check_safe_id(project_id, "project_id")
        _check_safe_id(shot_id, "shot_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project not found")
        doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
        sh = next((s for s in doc.shots if s.id == shot_id), None)
        env_aid = ""
        if sh is not None:
            env_ref = next((a for a in doc.assets if a.id == sh.environment), None)
            if env_ref:
                env_aid = env_ref.uri.split("/")[-1].split("@")[0]
        bdir = _project_build_dir(project_id)
        thumb = canvas_engine.resolve_or_extract_shot_thumbnail(bdir, shot_id, env_asset_id=env_aid, phase=phase)
        if thumb is None or not thumb.is_file():
            raise HTTPException(status_code=404, detail=f"No thumbnail available for {shot_id}")
        return FileResponse(str(thumb), media_type="image/png")

    @router.get("/projects/{project_id}/shots/{shot_id}/voice")
    def serve_shot_prebuilt_voice(project_id: str, shot_id: str) -> FileResponse:
        _check_safe_id(project_id, "project_id")
        _check_safe_id(shot_id, "shot_id")
        bdir = _project_build_dir(project_id)
        wav_p = canvas_engine.resolve_prebuilt_shot_voice(bdir, shot_id)
        if wav_p is None or not wav_p.is_file():
            raise HTTPException(status_code=404, detail=f"No prebuilt voice wav for {shot_id}")
        return FileResponse(str(wav_p), media_type="audio/wav", filename=wav_p.name)

    @router.get("/projects/{project_id}/storyboard-gate")
    def get_project_storyboard_gate_report(project_id: str) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        bdir = _project_build_dir(project_id)
        rep_p = bdir / "storyboard_gate" / "storyboard_gate_report.json"
        if not rep_p.is_file():
            return {"available": False}
        try:
            data = json.loads(rep_p.read_text(encoding="utf-8"))
            return {"available": True, **data}
        except Exception:
            return {"available": False}

    @router.post("/projects/{project_id}/shots/{shot_id}/render-frame")
    def render_shot_board_preview_frame(project_id: str, shot_id: str) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        _check_safe_id(shot_id, "shot_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
        bdir = _project_build_dir(project_id)
        try:
            board_png = canvas_engine.render_single_shot_board_frame(doc, bdir, shot_id)
            return {
                "status": "RENDERED",
                "shot_id": shot_id,
                "board_png": str(board_png),
                "thumbnail_url": f"/v1/projects/{project_id}/shots/{shot_id}/thumbnail?ts={int(time.time() * 1000)}",
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.post("/shots/{shot_id}/review")
    def review_shot(shot_id: str, body: ShotReviewBody) -> Dict[str, Any]:
        _check_safe_id(shot_id, "shot_id")
        _check_safe_id(body.project_id, "project_id")
        proj = store.get_project(body.project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        if body.expected_revision is not None and proj["current_revision"] != body.expected_revision:
            raise HTTPException(status_code=409, detail="Revision conflict")

        override: Dict[str, Any] = {}
        if body.camera_position is not None:
            override["position"] = list(body.camera_position)
        if body.camera_look_at is not None:
            override["look_at"] = list(body.camera_look_at)
        if body.focal_length_mm is not None:
            override["focal_length_mm"] = body.focal_length_mm
        if body.roll_deg is not None:
            override["roll_deg"] = body.roll_deg
        if body.handheld_sway is not None:
            override["handheld_sway"] = body.handheld_sway
        if body.exposure is not None:
            override["exposure"] = body.exposure
        if body.bone_keyframes is not None:
            override["bone_keyframes"] = body.bone_keyframes
        if body.camera_keyframes is not None:
            override["camera_keyframes"] = body.camera_keyframes

        review_rec = store.record_shot_review(
            project_id=body.project_id,
            revision=proj["current_revision"],
            shot_id=shot_id,
            decision=body.decision,
            notes=body.notes,
            camera_override=override or None,
        )

        changed_shots: List[str] = []
        cached_shots: List[str] = []
        if body.decision == "request_revision":
            try:
                store.transition_state(body.project_id, WorkflowState.REVISION_REQUESTED)
            except ValueError:
                pass
            if override:
                raw_obj = yaml.safe_load(proj["vsdl_yaml"])
                target = next((s for s in raw_obj.get("shots", []) if s.get("id") == shot_id), None)
                if target is None:
                    raise HTTPException(status_code=404, detail=f"Shot {shot_id!r} not in project VSDL")
                cam_d = target.setdefault("camera", {})
                if "position" in override:
                    old_pos = cam_d.get("position") or [0.0, -4.5, 1.55]
                    pos_delta = sum(abs(float(a) - float(b)) for a, b in zip(override["position"], old_pos))
                    cam_d["position"] = override["position"]
                    if pos_delta > 0.03 and "look_at" in override:
                        cam_d.pop("rig", None)
                if "look_at" in override:
                    cam_d["look_at"] = override["look_at"]
                if "focal_length_mm" in override:
                    cam_d["focal_length_mm"] = override["focal_length_mm"]
                    if isinstance(cam_d.get("rig"), dict):
                        cam_d["rig"]["focal_length_mm"] = override["focal_length_mm"]
                if "roll_deg" in override:
                    cam_d["roll_deg"] = override["roll_deg"]
                if "handheld_sway" in override:
                    cam_d["handheld_sway"] = override["handheld_sway"]
                if "camera_keyframes" in override:
                    cam_d["keyframes"] = override["camera_keyframes"]
                    if override["camera_keyframes"]:
                        cam_d.pop("rig", None)
                if "exposure" in override:
                    target.setdefault("lighting", {})["exposure"] = override["exposure"]
                if "bone_keyframes" in override and target.get("characters"):
                    target["characters"][0]["keyframes"] = override["bone_keyframes"]

                doc = VSDLDocument.model_validate(raw_obj)
                comp = SceneCompiler(root).compile(doc)
                prev_hashes = proj.get("shot_hashes") or {}
                new_hashes = comp.project_lock["shot_hashes"]
                changed_shots = [sid for sid, h in new_hashes.items() if prev_hashes.get(sid) != h]
                cached_shots = [sid for sid, h in new_hashes.items() if prev_hashes.get(sid) == h]
                new_yaml = yaml.safe_dump(raw_obj, sort_keys=False, allow_unicode=True)
                proj = store.save_revision(
                    project_id=body.project_id,
                    kind="shot_review_patch",
                    summary=f"Review revision on {shot_id}: {body.notes or 'parameter tweak'}",
                    vsdl_yaml=new_yaml,
                    shot_hashes=new_hashes,
                )

        return {
            "review": review_rec,
            "project": proj,
            "changed_shots": changed_shots,
            "cached_shots": cached_shots,
        }

    @router.post("/projects/{project_id}/swap-asset")
    def swap_project_asset(project_id: str, body: SwapAssetBody) -> Dict[str, Any]:
        _check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")
        raw_obj = yaml.safe_load(proj["vsdl_yaml"])
        target_asset = next((a for a in raw_obj.get("assets", []) if a.get("id") == body.asset_ref_id), None)
        if target_asset is None:
            raise HTTPException(status_code=404, detail=f"Asset ref {body.asset_ref_id!r} not declared in project")

        target_asset["uri"] = body.new_asset_uri
        try:
            doc = VSDLDocument.model_validate(raw_obj)
            comp = SceneCompiler(root).compile(doc)
        except CompilationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "diagnostics": [asdict(d) for d in exc.diagnostics]},
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        new_yaml = yaml.safe_dump(raw_obj, sort_keys=False, allow_unicode=True)
        updated = store.save_revision(
            project_id=project_id,
            kind="asset_swap",
            summary=f"Swapped {body.asset_ref_id} -> {body.new_asset_uri}",
            expected_revision=body.expected_revision,
            vsdl_yaml=new_yaml,
            shot_hashes=comp.project_lock["shot_hashes"],
        )
        return {"project": updated, "shot_hashes": comp.project_lock["shot_hashes"]}

    @router.get("/projects/{project_id}/media/{kind}")
    def serve_project_media(project_id: str, kind: str) -> FileResponse:
        bdir = _project_build_dir(project_id)
        file_map = {
            "preview": (bdir / "preview.mp4", "video/mp4"),
            "film": (bdir / "film.mp4", "video/mp4"),
            "subtitles": (bdir / "subtitles.srt", "text/plain; charset=utf-8"),
            "film_zh": (bdir / "film_zh.mp4", "video/mp4"),
            "film_en": (bdir / "film_en.mp4", "video/mp4"),
            "preview_zh": (bdir / "preview_zh.mp4", "video/mp4"),
            "preview_en": (bdir / "preview_en.mp4", "video/mp4"),
            "subtitles_zh": (bdir / "subtitles_zh.srt", "text/plain; charset=utf-8"),
            "subtitles_en": (bdir / "subtitles_en.srt", "text/plain; charset=utf-8"),
            "master_zh": (bdir / "master_zh.wav", "audio/wav"),
            "master_en": (bdir / "master_en.wav", "audio/wav"),
        }
        if kind not in file_map:
            raise HTTPException(status_code=400, detail=f"Unsupported media kind: {kind}")
        fpath, mime = file_map[kind]
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail=f"Media {kind} not rendered yet for {project_id}")
        return FileResponse(str(fpath), media_type=mime, filename=fpath.name)

    @router.get("/projects/{project_id}/export.zip")
    def export_production_bundle(project_id: str) -> FileResponse:
        bdir = _project_build_dir(project_id)
        if not bdir.is_dir():
            raise HTTPException(status_code=404, detail=f"Build output not found for {project_id}")
        bundle_zip = bdir / f"{project_id}_production_bundle.zip"
        bundle_candidates = [
            "film.mp4",
            "preview.mp4",
            "film_zh.mp4",
            "film_en.mp4",
            "preview_zh.mp4",
            "preview_en.mp4",
            "subtitles_zh.srt",
            "subtitles_en.srt",
            "dual_master_report.json",
            "scene.vsdl.yaml",
            "project.lock.json",
            "timeline_ir.json",
            "build_manifest.json",
            "render_report.json",
            "qa_report.json",
            "license_manifest.json",
            "subtitles.srt",
            "audit_events.jsonl",
        ]
        with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in bundle_candidates:
                fp = bdir / rel
                if fp.is_file():
                    zf.write(fp, arcname=rel)
            shots_dir = bdir / "shots"
            if shots_dir.is_dir():
                for bf in sorted(shots_dir.glob("*.blend")):
                    zf.write(bf, arcname=f"shots/{bf.name}")
        return FileResponse(str(bundle_zip), media_type="application/zip", filename=bundle_zip.name)

    @router.get("/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        _check_safe_id(job_id, "job_id")
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return job

    register_audio_v2_routes(
        router=router,
        root=root,
        store=store,
        check_safe_id=_check_safe_id,
        project_build_dir=_project_build_dir,
        mk_worker=mk_worker,
        enqueue_dual_master=_enqueue_dual_master,
    )

    register_render_cloud_routes(
        router=router,
        root=root,
        store=store,
        check_safe_id=_check_safe_id,
        project_build_dir=_project_build_dir,
        mk_worker=mk_worker,
    )

    register_agent_routes(
        router=router,
        root=root,
        store=store,
    )

    register_hub_and_library_routes(
        router=router,
        root=root,
        store=store,
        check_safe_id=_check_safe_id,
        project_build_dir=_project_build_dir,
    )

    register_asset_and_studio_routes(
        router=router,
        root=root,
        store=store,
        cfg_live=cfg_live,
        check_safe_id=_check_safe_id,
        project_build_dir=_project_build_dir,
        mk_worker=mk_worker,
        AssetSearchBody=AssetSearchBody,
        ImportMinecraftBody=ImportMinecraftBody,
        ImportSkinBody=ImportSkinBody,
        ImportBVHBody=ImportBVHBody,
        ExtractVideoMotionBody=ExtractVideoMotionBody,
        CriticReviewBody=CriticReviewBody,
        GenerateElevenSFXBody=GenerateElevenSFXBody,
        GenerateElevenMusicBody=GenerateElevenMusicBody,
    )

    return router, shutdown_worker
