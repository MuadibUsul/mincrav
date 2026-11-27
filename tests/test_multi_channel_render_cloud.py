"""End-to-End Tests for Multi-Channel Cloud, Serverless, Hybrid & Google Colab Render Architecture."""

from __future__ import annotations

import base64
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
from fastapi.testclient import TestClient

from backend.ber.worker import BERWorker
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT, AppConfig, save_config
from backend.main import create_app
from backend.render_cloud import (
    ColabComputePackManager,
    RemoteHTTPWorkerDriver,
    build_portable_render_bundle,
    collect_executor_python_closure,
    create_remote_worker_app,
    resolve_colab_sync_workspace,
)
from backend.vsdl.models import parse_vsdl_text


def _make_mock_shot_mp4_and_png(ffmpeg_exe: Path, tmp_dir: Path, w: int, h: int, fps: int, n_frames: int) -> Tuple[bytes, bytes]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    png_p = tmp_dir / "frame_0001.png"
    mp4_p = tmp_dir / "mock_shot.mp4"
    dur = max(0.2, n_frames / float(fps))
    subprocess.run(
        [
            str(ffmpeg_exe),
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=#243b55:s={w}x{h}:r={fps}:d={dur:.3f}",
            "-frames:v",
            str(n_frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4_p),
        ],
        capture_output=True,
        check=True,
    )
    subprocess.run(
        [str(ffmpeg_exe), "-y", "-i", str(mp4_p), "-frames:v", "1", str(png_p)],
        capture_output=True,
        check=True,
    )
    return mp4_p.read_bytes(), png_p.read_bytes()


def test_1_portable_render_bundle_ast_closure_and_asset_pruning(tmp_path: Path) -> None:
    py_closure = collect_executor_python_closure(PROJECT_ROOT)
    rel_names = {p.relative_to(PROJECT_ROOT).as_posix() for p in py_closure}
    assert "backend/ber/executor.py" in rel_names
    assert "backend/motion/inertial_mixer.py" in rel_names
    assert "backend/motion/prop_ergonomics.py" in rel_names
    assert "backend/ber/scene_inspector.py" in rel_names

    vsdl_txt = (PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    doc = parse_vsdl_text(vsdl_txt, fmt="yaml")
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    paths = SceneCompiler(PROJECT_ROOT).write_build_artifacts(comp, tmp_path / "build")

    out_zip = tmp_path / "bundle.zip"
    summary = build_portable_render_bundle(
        project_root=PROJECT_ROOT,
        project_id=doc.project_id,
        manifests_dir=paths["manifests_dir"],
        target_shot_ids=[sm.shot_id for sm in comp.shot_manifests],
        out_zip_path=out_zip,
    )
    assert out_zip.is_file()
    # Pruned bundle must be lightweight (< 25 MB) rather than the entire repository!
    assert summary.total_bytes < 25 * 1024 * 1024
    assert summary.asset_count >= 2
    assert summary.executor_module_count >= 10

    with zipfile.ZipFile(out_zip, "r") as zf:
        spec = json.loads(zf.read("job_spec.json").decode("utf-8"))
        assert spec["project_id"] == doc.project_id
        assert len(spec["shots"]) == len(comp.shot_manifests)
        assert "backend/ber/executor.py" in zf.namelist()


def test_2_remote_worker_delta_sync_auth_and_security_confinement(tmp_path: Path) -> None:
    cfg = AppConfig()
    ff_exe = cfg.ffmpeg_executable(PROJECT_ROOT)
    worker_ws = tmp_path / "remote_ws"
    app = create_remote_worker_app(
        workspace_root=worker_ws,
        blender_exe=cfg.blender_executable(PROJECT_ROOT),
        ffmpeg_exe=ff_exe,
        api_key="sec_cluster_token_99",
    )
    client = TestClient(app)

    # 1. Unauthorized call rejected with 401
    assert client.get("/health").status_code == 401
    h = {"Authorization": "Bearer sec_cluster_token_99"}
    h_resp = client.get("/health", headers=h)
    assert h_resp.status_code == 200
    assert h_resp.json()["ffmpeg_ready"] is True

    # 2. Path traversal outside `assets/` / `backend/` strictly blocked with 403
    bad_up = client.post(
        "/v1/assets/upload",
        headers=h,
        json={"files_b64": {"../evil.py": base64.b64encode(b"boom").decode("ascii")}},
    )
    assert bad_up.status_code == 403

    # 3. Delta SHA-256 check -> upload once -> second check reports `0 missing`!
    payload_bytes = b"voxel_mesh_test_v1"
    import hashlib

    sha = hashlib.sha256(payload_bytes).hexdigest()
    c1 = client.post("/v1/assets/check", headers=h, json={"digests": {"assets/props/test_m.obj": sha}})
    assert c1.json()["missing"] == ["assets/props/test_m.obj"]

    u1 = client.post(
        "/v1/assets/upload",
        headers=h,
        json={"files_b64": {"assets/props/test_m.obj": base64.b64encode(payload_bytes).decode("ascii")}},
    )
    assert u1.status_code == 200 and u1.json()["files_written"] == 1

    c2 = client.post("/v1/assets/check", headers=h, json={"digests": {"assets/props/test_m.obj": sha}})
    assert c2.json()["missing"] == [] and c2.json()["cached"] == 1


def test_3_runpod_modal_hybrid_and_local_fallback_in_ber_worker(tmp_path: Path) -> None:
    cfg = AppConfig()
    ff_exe = cfg.ffmpeg_executable(PROJECT_ROOT)
    vsdl_txt = (PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    doc = parse_vsdl_text(vsdl_txt, fmt="yaml")
    raw = doc.model_dump(mode="python")
    raw["film"]["resolution"] = (320, 180)
    raw["shots"] = raw["shots"][:2]
    s_end = raw["shots"][-1]["range"][1]
    raw["film"]["duration_frames"] = s_end
    doc_small = parse_vsdl_text(json.dumps(raw), fmt="json")

    # Pre-build tiny valid MP4 + PNG mock payload
    mp4_b, png_b = _make_mock_shot_mp4_and_png(ff_exe, tmp_path / "seed_media", 320, 180, doc_small.film.fps, 24)
    mp4_b64 = base64.b64encode(mp4_b).decode("ascii")
    png_b64 = base64.b64encode(png_b).decode("ascii")

    # Case A: RunPod Serverless (`IN_QUEUE` -> `/status` poll -> `COMPLETED`)
    cfg_rp = AppConfig()
    cfg_rp.render_cluster.mode = "serverless"
    cfg_rp.render_cluster.serverless_provider = "runpod"
    cfg_rp.render_cluster.runpod_endpoint_id = "ep_l4_fast"
    cfg_rp.render_cluster.runpod_api_key = "rp_secret_123"

    pending_jobs: Dict[str, Dict[str, Any]] = {}

    def fake_rp_post(url: str, **kwargs: Any) -> httpx.Response:
        assert "api.runpod.ai/v2/ep_l4_fast/runsync" in url
        inp = kwargs["json"]["input"]
        jid = f"job_{inp['shot_id']}"
        n_f = int(inp["manifest"]["local_frame_end"])
        mw, mh = int(inp["manifest"]["resolution"][0]), int(inp["manifest"]["resolution"][1])
        mp4_s, png_s = _make_mock_shot_mp4_and_png(ff_exe, tmp_path / f"rp_{jid}", mw, mh, int(inp["manifest"]["fps"]), n_f)
        pending_jobs[jid] = {
            "shot_id": inp["shot_id"],
            "shot_hash": inp["shot_hash"],
            "mp4_b64": base64.b64encode(mp4_s).decode("ascii"),
            "inspection": {"mesh_count": 5, "triangle_count": 120, "missing_textures": [], "active_camera": "ShotCam"},
            "keyframes_b64": {"frame_0001.png": base64.b64encode(png_s).decode("ascii")},
        }
        return httpx.Response(200, json={"id": jid, "status": "IN_QUEUE"})

    def fake_rp_get(url: str, **kwargs: Any) -> httpx.Response:
        jid = url.rsplit("/", 1)[-1]
        return httpx.Response(200, json={"id": jid, "status": "COMPLETED", "output": pending_jobs[jid]})

    worker_rp = BERWorker(config=cfg_rp, project_root=PROJECT_ROOT, http_post=fake_rp_post, http_get=fake_rp_get)
    res_rp = worker_rp.build_project(doc_small, tmp_path / "build_runpod")
    assert res_rp.qa_passed is True
    assert Path(res_rp.film_mp4).is_file()
    cache_rp = json.loads((tmp_path / "build_runpod" / "cache_index.json").read_text(encoding="utf-8"))
    assert all(v.get("channel") == "serverless_runpod" for v in cache_rp.values())

    # Case B: Cloud Failure (`503`) -> Automatic Zero-Downtime Fallback to Local Runner!
    cfg_fb = AppConfig()
    cfg_fb.render_cluster.mode = "serverless"
    cfg_fb.render_cluster.serverless_provider = "modal"
    cfg_fb.render_cluster.modal_webhook_url = "https://modal.run/mc-autostudio-render"
    cfg_fb.render_cluster.fallback_to_local = True

    class _MockLocalFallbackWorker(BERWorker):
        def _run_blender_shot(self, manifest_path: Path, blend_out: Path, frames_dir: Path, inspection_out: Path, clear_existing_frames: bool = True) -> Tuple[float, List[float], int]:
            md = json.loads(manifest_path.read_text(encoding="utf-8"))
            n_f = int(md["local_frame_end"])
            mw, mh = int(md["resolution"][0]), int(md["resolution"][1])
            _, png_loc = _make_mock_shot_mp4_and_png(ff_exe, tmp_path / f"fb_{md['shot_id']}", mw, mh, int(md["fps"]), 2)
            frames_dir.mkdir(parents=True, exist_ok=True)
            blend_out.write_bytes(b"MOCK")
            for fi in range(1, n_f + 1):
                (frames_dir / f"frame_{fi:04d}.png").write_bytes(png_loc)
            inspection_out.write_text(
                json.dumps({"mesh_count": 4, "triangle_count": 80, "missing_textures": [], "active_camera": "Cam"}),
                encoding="utf-8",
            )
            return 0.05, [0.002] * n_f, 0

    worker_fb = _MockLocalFallbackWorker(
        config=cfg_fb,
        project_root=PROJECT_ROOT,
        http_post=lambda u, **kw: httpx.Response(503, text="Modal GPU pool scaling"),
    )
    res_fb = worker_fb.build_project(doc_small, tmp_path / "build_fallback")
    assert res_fb.qa_passed is True
    cache_fb = json.loads((tmp_path / "build_fallback" / "cache_index.json").read_text(encoding="utf-8"))
    assert all("fallback_local" in str(v.get("channel")) for v in cache_fb.values())


def test_4_google_colab_and_google_drive_desktop_auto_sync_roundtrip(tmp_path: Path) -> None:
    # Simulate an active Google Drive Desktop folder (`G:\My Drive\MC_AutoStudio`)!
    fake_gdrive = tmp_path / "My Drive" / "MC_AutoStudio"
    sync_status = resolve_colab_sync_workspace(PROJECT_ROOT, configured_sync_dir=str(fake_gdrive))
    assert sync_status.drive_mounted is True
    assert sync_status.using_local_staging_fallback is False

    # Spin up full FastAPI `/v1` app with isolated project build root under `tmp_path`
    cfg = AppConfig()
    ff_exe = cfg.ffmpeg_executable(PROJECT_ROOT)
    vsdl_txt = (PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    doc = parse_vsdl_text(vsdl_txt, fmt="yaml")
    raw = doc.model_dump(mode="python")
    raw["project_id"] = "colab_drive_test_01"
    raw["film"]["resolution"] = (320, 180)
    raw["shots"] = raw["shots"][:2]
    raw["film"]["duration_frames"] = raw["shots"][-1]["range"][1]
    doc_colab = parse_vsdl_text(json.dumps(raw), fmt="json")

    build_dir = tmp_path / "project_build"
    worker = BERWorker(config=cfg, project_root=PROJECT_ROOT)
    mgr = ColabComputePackManager(
        project_root=PROJECT_ROOT,
        configured_drive_dir=str(fake_gdrive),
        auto_unassign=True,
    )

    # 1. Export Colab Pack -> automatically lands inside Google Drive `jobs/colab_drive_test_01/`!
    exp = mgr.export_project_colab_pack(doc=doc_colab, build_dir=build_dir, worker=worker, force_offline_tts=True)
    assert exp.synced_to_drive_job_dir is not None
    drive_bundle = Path(exp.synced_to_drive_job_dir) / "colab_render_bundle_colab_drive_test_01.zip"
    drive_nb = Path(exp.synced_to_drive_job_dir) / "MC_Colab_Renderer_colab_drive_test_01.ipynb"
    assert drive_bundle.is_file() and drive_nb.is_file()

    nb_data = json.loads(drive_nb.read_text(encoding="utf-8"))
    assert nb_data["metadata"]["colab"]["gpuType"] == "L4"
    nb_src = "\n".join("".join(c["source"]) for c in nb_data["cells"])
    assert "runtime.unassign()" in nb_src
    assert "__EGL_VENDOR_LIBRARY_FILENAMES" in nb_src
    assert "A100" in nb_src

    # 2. Simulate Google Colab L4 finishing the shots and writing `colab_results_colab_drive_test_01.zip` to Google Drive `results/`!
    with zipfile.ZipFile(drive_bundle, "r") as zf_in:
        spec = json.loads(zf_in.read("job_spec.json").decode("utf-8"))

    res_zip = fake_gdrive / "results" / "colab_results_colab_drive_test_01.zip"
    with zipfile.ZipFile(res_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf_out:
        zf_out.writestr("colab_result_manifest.json", json.dumps({"project_id": "colab_drive_test_01", "shots": spec["shots"]}))
        for sh in spec["shots"]:
            sid = sh["shot_id"]
            n_f = int(sh["local_frame_end"])
            sw, sh_h = int(sh["resolution"][0]), int(sh["resolution"][1])
            mp4_b, png_b = _make_mock_shot_mp4_and_png(ff_exe, tmp_path / f"colab_sim_{sid}", sw, sh_h, int(sh["fps"]), n_f)
            zf_out.writestr(f"shots/{sid}.mp4", mp4_b)
            zf_out.writestr(
                f"shots/{sid}.inspection.json",
                json.dumps({"mesh_count": 6, "triangle_count": 140, "missing_textures": [], "active_camera": "ShotCam"}),
            )
            zf_out.writestr(f"frames/{sid}/frame_0001.png", png_b)

    # 3. Auto-Import from Google Drive -> verifies `shot_hash` & muxes final `film.mp4` in < 4s!
    imp = mgr.import_colab_results_and_finalize(doc=doc_colab, build_dir=build_dir, worker=worker, force_offline_tts=True)
    assert imp["status"] == "FINALIZED"
    assert imp["finalized_film"] is True
    assert imp["qa_passed"] is True
    assert Path(imp["film_mp4"]).is_file() and Path(imp["film_mp4"]).stat().st_size > 2048

    # 4. Also verify `/v1/render-channels/status` endpoint via FastAPI TestClient
    v1_app = create_app(project_root=PROJECT_ROOT)
    with TestClient(v1_app) as tc:
        st_r = tc.get("/v1/render-channels/status")
        assert st_r.status_code == 200
        st_json = st_r.json()
        assert st_json["active_mode"] == "local"
        assert "colab_drive" in st_json
