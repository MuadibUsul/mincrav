"""MC-AutoStudio FastAPI entrypoint: REST API, WebSocket live progress & static UI."""

from __future__ import annotations

import asyncio
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.api_v1 import create_v1_router
from backend.config import AppConfig, PROJECT_ROOT, load_config, migrate_legacy_secrets, public_config, save_config
from backend.pipeline.asset_packs import AssetPackRegistry
from backend.pipeline.llm_director import DirectorError, LLMDirector, discover_assets
from backend.pipeline.orchestrator import JobStore, PipelineOrchestrator
from backend.pipeline.renderers import RendererRegistry
from backend.schemas import ProjectScript, RenderPreset


class GenerateScriptRequest(BaseModel):
    idea: str = Field(..., min_length=3, max_length=2000)
    asset_pack: str = Field(default="minecraft_voxel")
    render_preset: Optional[RenderPreset] = None
    resolution: Optional[Tuple[int, int]] = None
    fps: Optional[int] = Field(default=None, ge=1, le=120)
    scene_asset: Optional[str] = None


class CreateJobRequest(BaseModel):
    script: ProjectScript
    force_offline_tts: bool = False


class UpdateConfigRequest(BaseModel):
    config: AppConfig
    clear_secrets: List[str] = Field(default_factory=list)


class WebSocketHub:
    """Thread-safe fan-out hub pushing job progress updates to subscribed WebSockets."""

    def __init__(self) -> None:
        self._subscribers: Dict[str, Set[WebSocket]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def subscribe(self, job_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._subscribers.setdefault(job_id, set()).add(ws)

    def unsubscribe(self, job_id: str, ws: WebSocket) -> None:
        subs = self._subscribers.get(job_id)
        if subs and ws in subs:
            subs.remove(ws)
            if not subs:
                self._subscribers.pop(job_id, None)

    def publish_from_thread(self, payload: Dict[str, Any]) -> None:
        job_id = str(payload.get("job_id", ""))
        if not job_id or self._loop is None:
            return
        if not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._broadcast(job_id, payload), self._loop)

    async def _broadcast(self, job_id: str, payload: Dict[str, Any]) -> None:
        subs = list(self._subscribers.get(job_id, ()))
        for ws in subs:
            try:
                await ws.send_json(payload)
            except Exception:
                self.unsubscribe(job_id, ws)


def create_app(
    project_root: Path = PROJECT_ROOT,
    orchestrator_factory: Optional[Any] = None,
) -> FastAPI:
    root = project_root.resolve()
    output_dir = root / "output"
    frontend_dir = root / "frontend"
    output_dir.mkdir(parents=True, exist_ok=True)
    frontend_dir.mkdir(parents=True, exist_ok=True)

    store = JobStore(db_path=output_dir / "jobs.db")
    hub = WebSocketHub()
    pending_jobs: queue.Queue[tuple[str, bool, AppConfig]] = queue.Queue(maxsize=3)
    stop_worker = threading.Event()

    def run_jobs() -> None:
        while not stop_worker.is_set():
            try:
                item = pending_jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            job_id, force_offline_tts, cfg = item
            try:
                if orchestrator_factory is not None:
                    orchestrator = orchestrator_factory(cfg, store, root, hub.publish_from_thread)
                else:
                    orchestrator = PipelineOrchestrator(
                        config=cfg, store=store, project_root=root, on_event=hub.publish_from_thread
                    )
                orchestrator.run_job(job_id=job_id, force_offline_tts=force_offline_tts)
            except Exception as exc:
                failed = store.update_job(job_id, status="failed", stage_message="Render failed", error=str(exc))
                if failed is not None:
                    hub.publish_from_thread(failed.to_public_dict())
            finally:
                pending_jobs.task_done()

    v1_router, shutdown_v1 = create_v1_router(root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        hub.set_loop(asyncio.get_running_loop())
        migrate_legacy_secrets(root)
        store.fail_interrupted_jobs()
        worker = threading.Thread(target=run_jobs, daemon=True, name="mc-render-worker")
        worker.start()
        try:
            yield
        finally:
            stop_worker.set()
            worker.join(timeout=0.5)
            shutdown_v1()

    app = FastAPI(title="MC-AutoStudio / Voxel Animation Studio", version="1.0.0", lifespan=lifespan)
    app.include_router(v1_router)

    app.state.project_root = root
    app.state.store = store
    app.state.hub = hub

    @app.get("/")
    async def serve_index() -> FileResponse:
        index_html = frontend_dir / "index.html"
        if not index_html.is_file():
            raise HTTPException(status_code=404, detail="frontend/index.html not found")
        return FileResponse(str(index_html), headers={"Cache-Control": "no-cache"})

    @app.get("/llms.txt")
    async def serve_llms_txt() -> FileResponse:
        agents_md = root / "AGENTS.md"
        if not agents_md.is_file():
            raise HTTPException(status_code=404, detail="AGENTS.md not found")
        return FileResponse(str(agents_md), media_type="text/plain; charset=utf-8")

    @app.get("/api/health")
    async def api_health() -> Dict[str, Any]:
        cfg = load_config(root=root)
        return {
            "status": "ok",
            "project_root": str(root),
            "render_preset": cfg.render_preset,
            "engines": RendererRegistry.available_engines(),
            "runtimes": {
                "blender": cfg.blender_executable(root).is_file(),
                "ffmpeg": cfg.ffmpeg_executable(root).is_file(),
                "ffprobe": cfg.ffprobe_executable(root).is_file(),
                "python": cfg.python_executable(root).is_file(),
                "node": cfg.node_executable(root).is_file(),
            },
        }

    @app.get("/api/packs")
    async def api_list_packs() -> List[Dict[str, Any]]:
        registry = AssetPackRegistry(root)
        return [pack.to_api_dict() for pack in registry.list_packs()]

    @app.get("/api/assets")
    async def api_assets(pack_id: str = "minecraft_voxel") -> Dict[str, List[str]]:
        return discover_assets(root, pack_id=pack_id)

    @app.get("/api/config")
    async def api_get_config() -> Dict[str, Any]:
        return public_config(load_config(root=root))

    @app.post("/api/config")
    async def api_update_config(req: UpdateConfigRequest) -> Dict[str, Any]:
        try:
            save_config(req.config, root=root, clear_secrets=set(req.clear_secrets))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "saved", **public_config(load_config(root=root))}

    @app.post("/api/director/generate")
    def api_generate_script(req: GenerateScriptRequest) -> Dict[str, Any]:
        cfg = load_config(root=root)
        director = LLMDirector(config=cfg, project_root=root)
        try:
            script = director.generate_script(
                idea=req.idea,
                asset_pack=req.asset_pack,
                render_preset=req.render_preset,
                resolution=req.resolution,
                fps=req.fps,
                scene_asset=req.scene_asset,
                use_template_if_no_key=True,
            )
            return {
                "script": script.model_dump(),
                "used_llm": bool(cfg.llm.api_key.strip()),
            }
        except DirectorError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/jobs")
    async def api_create_job(req: CreateJobRequest) -> Dict[str, Any]:
        if pending_jobs.full():
            raise HTTPException(status_code=429, detail="Render queue is full. Try again after a job finishes.")
        cfg = load_config(root=root)
        record = store.create_job(req.script)
        pending_jobs.put_nowait((record.job_id, req.force_offline_tts, cfg))
        return record.to_public_dict()

    @app.get("/api/jobs")
    async def api_list_jobs() -> List[Dict[str, Any]]:
        return [job.to_public_dict() for job in store.list_jobs(limit=30)]

    @app.get("/api/jobs/{job_id}")
    async def api_get_job(job_id: str) -> Dict[str, Any]:
        rec = store.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return rec.to_public_dict()

    @app.get("/output/{job_id}/final.mp4")
    async def serve_output(job_id: str) -> FileResponse:
        rec = store.get_job(job_id)
        video = output_dir / job_id / "final.mp4"
        if rec is None or rec.status != "completed" or not video.is_file():
            raise HTTPException(status_code=404, detail="Video not found")
        return FileResponse(video, media_type="video/mp4", filename="final.mp4")

    @app.websocket("/ws/jobs/{job_id}")
    async def ws_job_progress(ws: WebSocket, job_id: str) -> None:
        await hub.subscribe(job_id, ws)
        try:
            current = store.get_job(job_id)
            if current is not None:
                await ws.send_json(current.to_public_dict())
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            hub.unsubscribe(job_id, ws)
        except Exception:
            hub.unsubscribe(job_id, ws)

    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")
    return app


app = create_app()
