"""Multi-Channel Cloud, Serverless, Hybrid & Google Colab API Routes (`render_cloud_routes.py`).

Exposes `/v1` endpoints for:
- `GET /v1/render-channels/status`: Live health probe of Local Blender Pool, Remote GPU Workers,
  RunPod/Modal Serverless configuration, and Google Drive Desktop auto-sync workspace.
- `PUT /v1/render-channels/config`: Switch active render channel (`local` / `remote_worker` /
  `serverless` / `hybrid` / `colab_pack`), endpoints, concurrency & Google Drive sync folder.
- `POST /v1/projects/{project_id}/colab/export`: One-click Google Colab Compute-Unit Pack export
  (automatically drops `.zip` + L4 `.ipynb` straight into Google Drive Desktop when mounted!).
- `GET /v1/projects/{project_id}/colab/download/{kind}`: Browser download fallback for `bundle` or `notebook`.
- `POST /v1/projects/{project_id}/colab/import`: One-click or automatic pull from Google Drive Desktop
  `results/` (or uploaded `.zip`) -> `shot_hash` verification -> `< 4s` `-14 LUFS` `1080p` `film.mp4` mux!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.config import load_config, save_config
from backend.render_cloud import ColabComputePackManager, RemoteHTTPWorkerDriver, resolve_colab_sync_workspace
from backend.vsdl.models import parse_vsdl_text
from backend.workflow.job_manager import WorkflowState


class UpdateRenderChannelBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Optional[str] = Field(default=None, pattern="^(local|remote_worker|serverless|hybrid|colab_pack)$")
    fallback_to_local: Optional[bool] = None
    max_cloud_concurrency: Optional[int] = Field(default=None, ge=1, le=64)
    remote_endpoints: Optional[List[str]] = None
    remote_api_key: Optional[str] = None
    serverless_provider: Optional[str] = Field(default=None, pattern="^(none|runpod|modal)$")
    runpod_endpoint_id: Optional[str] = None
    runpod_api_key: Optional[str] = None
    modal_webhook_url: Optional[str] = None
    modal_auth_token: Optional[str] = None
    colab_drive_sync_dir: Optional[str] = None
    colab_auto_unassign_runtime: Optional[bool] = None


class ColabExportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_cached_shots: bool = False
    force_offline_tts: bool = False


class ColabImportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result_zip_base64: Optional[str] = None
    result_zip_path: Optional[str] = None
    force_offline_tts: bool = False


def register_render_cloud_routes(
    router: APIRouter,
    root: Path,
    store: Any,
    check_safe_id: Callable[[str, str], str],
    project_build_dir: Callable[[str], Path],
    mk_worker: Callable[[Path], Any],
) -> None:
    """Mount Multi-Channel Cloud & Google Colab endpoints onto `/v1`."""

    @router.get("/render-channels/status")
    def get_render_channels_status(probe_remote: bool = False) -> Dict[str, Any]:
        cfg = load_config(root=root)
        rc = cfg.render_cluster
        drive = resolve_colab_sync_workspace(root, rc.colab_drive_sync_dir)

        remote_nodes: List[Dict[str, Any]] = []
        if probe_remote and rc.remote_endpoints:
            drv = RemoteHTTPWorkerDriver(root, rc.remote_endpoints, api_key=rc.remote_api_key)
            remote_nodes = drv.probe_workers()

        return {
            "active_mode": rc.mode,
            "fallback_to_local": rc.fallback_to_local,
            "max_cloud_concurrency": rc.max_cloud_concurrency,
            "local_blender_ready": cfg.blender_executable(root).is_file(),
            "remote_worker": {
                "configured": len(rc.remote_endpoints) > 0,
                "endpoints": rc.remote_endpoints,
                "api_key_set": bool(rc.remote_api_key),
                "probed_nodes": remote_nodes,
            },
            "serverless": {
                "provider": rc.serverless_provider,
                "runpod_configured": bool(rc.runpod_endpoint_id and rc.runpod_api_key),
                "runpod_endpoint_id": rc.runpod_endpoint_id,
                "modal_configured": bool(rc.modal_webhook_url),
                "modal_webhook_url": rc.modal_webhook_url,
            },
            "colab_drive": {
                **drive.to_dict(),
                "auto_unassign_runtime": rc.colab_auto_unassign_runtime,
                "configured_sync_dir": rc.colab_drive_sync_dir,
            },
        }

    @router.put("/render-channels/config")
    def update_render_channels_config(body: UpdateRenderChannelBody) -> Dict[str, Any]:
        cfg = load_config(root=root)
        rc = cfg.render_cluster
        if body.mode is not None:
            rc.mode = body.mode  # type: ignore[assignment]
        if body.fallback_to_local is not None:
            rc.fallback_to_local = body.fallback_to_local
        if body.max_cloud_concurrency is not None:
            rc.max_cloud_concurrency = body.max_cloud_concurrency
        if body.remote_endpoints is not None:
            rc.remote_endpoints = [u.strip() for u in body.remote_endpoints if u and u.strip()]
        if body.remote_api_key is not None and body.remote_api_key.strip():
            rc.remote_api_key = body.remote_api_key.strip()
        if body.serverless_provider is not None:
            rc.serverless_provider = body.serverless_provider  # type: ignore[assignment]
        if body.runpod_endpoint_id is not None:
            rc.runpod_endpoint_id = body.runpod_endpoint_id.strip()
        if body.runpod_api_key is not None and body.runpod_api_key.strip():
            rc.runpod_api_key = body.runpod_api_key.strip()
        if body.modal_webhook_url is not None:
            rc.modal_webhook_url = body.modal_webhook_url.strip()
        if body.modal_auth_token is not None and body.modal_auth_token.strip():
            rc.modal_auth_token = body.modal_auth_token.strip()
        if body.colab_drive_sync_dir is not None:
            rc.colab_drive_sync_dir = body.colab_drive_sync_dir.strip()
        if body.colab_auto_unassign_runtime is not None:
            rc.colab_auto_unassign_runtime = body.colab_auto_unassign_runtime

        save_config(cfg, root=root)
        store.log_audit(None, "RENDER_CHANNEL_UPDATED", {"mode": rc.mode, "serverless": rc.serverless_provider})
        return get_render_channels_status(probe_remote=False)

    @router.post("/projects/{project_id}/colab/export")
    def export_project_to_colab(project_id: str, body: ColabExportBody = ColabExportBody()) -> Dict[str, Any]:
        check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")

        cfg = load_config(root=root)
        doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
        bdir = project_build_dir(project_id)
        worker = mk_worker(root)
        mgr = ColabComputePackManager(
            project_root=root,
            configured_drive_dir=cfg.render_cluster.colab_drive_sync_dir,
            auto_unassign=cfg.render_cluster.colab_auto_unassign_runtime,
        )
        rep = mgr.export_project_colab_pack(
            doc=doc,
            build_dir=bdir,
            worker=worker,
            include_cached_shots=body.include_cached_shots,
            force_offline_tts=body.force_offline_tts,
        )
        store.log_audit(project_id, "COLAB_PACK_EXPORTED", {"shots": len(rep.shots_exported), "mb": rep.bundle_size_mb})
        return {
            **rep.to_dict(),
            "download_bundle_url": f"/v1/projects/{project_id}/colab/download/bundle",
            "download_notebook_url": f"/v1/projects/{project_id}/colab/download/notebook",
        }

    @router.get("/projects/{project_id}/colab/download/{kind}")
    def download_colab_artifact(project_id: str, kind: str) -> FileResponse:
        check_safe_id(project_id, "project_id")
        pdir = project_build_dir(project_id) / "colab_pack"
        if kind == "bundle":
            fp = pdir / f"colab_render_bundle_{project_id}.zip"
            mime = "application/zip"
        elif kind == "notebook":
            fp = pdir / f"MC_Colab_Renderer_{project_id}.ipynb"
            mime = "application/x-ipynb+json"
        else:
            raise HTTPException(status_code=400, detail=f"Unknown colab artifact kind: {kind!r}")
        if not fp.is_file():
            raise HTTPException(status_code=404, detail="Colab pack not exported yet; call POST /colab/export first")
        return FileResponse(str(fp), media_type=mime, filename=fp.name)

    @router.post("/projects/{project_id}/colab/import")
    def import_project_from_colab(project_id: str, body: ColabImportBody = ColabImportBody()) -> Dict[str, Any]:
        check_safe_id(project_id, "project_id")
        proj = store.get_project(project_id)
        if proj is None or not proj.get("vsdl_yaml"):
            raise HTTPException(status_code=404, detail="Project or VSDL not found")

        cfg = load_config(root=root)
        doc = parse_vsdl_text(proj["vsdl_yaml"], fmt="yaml")
        bdir = project_build_dir(project_id)
        worker = mk_worker(root)
        mgr = ColabComputePackManager(
            project_root=root,
            configured_drive_dir=cfg.render_cluster.colab_drive_sync_dir,
            auto_unassign=cfg.render_cluster.colab_auto_unassign_runtime,
        )
        explicit_zip: Optional[Path] = Path(body.result_zip_path).resolve() if body.result_zip_path else None
        try:
            res = mgr.import_colab_results_and_finalize(
                doc=doc,
                build_dir=bdir,
                worker=worker,
                result_zip_base64=body.result_zip_base64,
                result_zip_path=explicit_zip,
                force_offline_tts=body.force_offline_tts,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if res.get("finalized_film"):
            try:
                store.transition_state(project_id, WorkflowState.COMPLETED)
            except Exception:
                pass
        store.log_audit(project_id, "COLAB_RESULTS_IMPORTED", {"imported_shots": len(res["imported_shots"])})
        return res
