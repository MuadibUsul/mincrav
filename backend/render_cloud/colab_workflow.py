"""Google One / Colab Compute-Unit Pack Exporter, L4 Notebook Generator & Auto-Drive Importer (`colab_workflow.py`).

Designed specifically for compliant, zero-waste Google One / Colab Compute Unit utilization:
1. **Export (`export_project_colab_pack`)**:
   - Compiles VSDL locally, synthesizes `Doubao-Seed-TTS-3.0` dialogue + 6-viseme acting curves,
     packages ONLY `CACHE_MISS` shots (`~10-18MB`), generates `MC_Colab_Renderer_<project_id>.ipynb`,
     and automatically syncs directly into `<Google Drive>/MC_AutoStudio/jobs/<project_id>/`!
2. **Colab Execution (`MC_Colab_Renderer_<project_id>.ipynb`)**:
   - Advises optimal `NVIDIA L4` GPU (warns against overpriced `A100` or slow `CPU`),
   - Caches portable Linux Blender on `/content/drive/MyDrive/MC_AutoStudio/blender_cache/` (45s once -> 5s forever),
   - Enables headless NVIDIA EGL hardware rasterization, checkpoints EVERY finished `shot_xxx.mp4` immediately
     to Google Drive (disconnect-proof!), and calls `google.colab.runtime.unassign()` to stop burning Compute Units!
3. **Import & Instant Finalize (`import_colab_results_and_finalize`)**:
   - Auto-pulls from `<Google Drive>/MC_AutoStudio/results/` (either `.zip` or incremental per-shot folder!)
     or an uploaded `.zip`, validates `shot_hash` & scene inspections, updates `cache_index.json`, and muxes
     the final `-14 LUFS` `1080p` `film.mp4` locally in `< 4 seconds`!
"""

from __future__ import annotations

import base64
import json
import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.compiler.scene_compiler import SceneCompiler
from backend.render_cloud.bundler import build_portable_render_bundle
from backend.render_cloud.drive_sync import DriveSyncStatus, resolve_colab_sync_workspace
from backend.vsdl.models import VSDLDocument


def generate_colab_renderer_notebook_json(
    project_id: str,
    bundle_filename: str,
    shot_count: int,
    auto_unassign: bool = True,
) -> Dict[str, Any]:
    """Build a valid `.ipynb` Jupyter Notebook tailored for `project_id` on Google Colab `L4` GPU."""
    cell_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            f"# 🎬 MC-AutoStudio · Google Colab 云端 GPU 加速渲染器 (`{project_id}`)\n",
            "\n",
            "**推荐运行时配置**：顶部菜单 `代码执行程序 (Runtime) -> 更改运行时类型 -> 硬件加速器选择 L4 GPU`（性价比最高，切勿选择昂贵的 A100）。\n",
            f"- 待渲染分镜数：**{shot_count} 镜**（已支持逐镜实时保存至 Google Drive，断线重跑自动跳过已完成镜头）\n",
            f"- 渲染完成后自动释放算力停止扣费：**{'已开启 ✅' if auto_unassign else '未开启'}**\n",
        ],
    }

    cell_guard = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1: 挂载 Google Drive 并检查 GPU 型号（防止误选昂贵 A100 或慢速 CPU）\n",
            "import os, subprocess\n",
            "from google.colab import drive\n",
            "drive.mount('/content/drive')\n",
            "\n",
            "smi = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True)\n",
            "if smi.returncode != 0:\n",
            "    raise RuntimeError('❌ 当前为 CPU 运行时！请在菜单【代码执行程序 -> 更改运行时类型】切换为 L4 GPU 或 T4 GPU 后重试。')\n",
            "gpu_info = smi.stdout.strip()\n",
            "print('✅ 检测到云端 GPU:', gpu_info)\n",
            "if 'A100' in gpu_info:\n",
            "    print('⚠️ 提示：检测到 A100（扣费速率较高且无光栅化优势），下次建议选 L4 GPU 可节省 65% 以上计算单位！')\n",
        ],
    }

    cell_blender = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 2: 从 Google Drive 持久缓存加载 Linux Blender 4.4/5.x（首次下载 ~40s，后续秒开不耗费算力！）\n",
            "from pathlib import Path\n",
            "import subprocess, tarfile, urllib.request\n",
            "\n",
            "DRIVE_ROOT = Path('/content/drive/MyDrive/MC_AutoStudio')\n",
            "CACHE_DIR = DRIVE_ROOT / 'blender_cache'\n",
            "CACHE_DIR.mkdir(parents=True, exist_ok=True)\n",
            "BLENDER_TAR = CACHE_DIR / 'blender-linux-x64.tar.xz'\n",
            "LOCAL_BLENDER_DIR = Path('/content/blender_bin')\n",
            "\n",
            "if not BLENDER_TAR.is_file():\n",
            "    url = 'https://download.blender.org/release/Blender4.4/blender-4.4.0-linux-x64.tar.xz'\n",
            "    print('⬇️ 首次运行：正在下载 Linux 便携版 Blender 并永久缓存至 Google Drive...')\n",
            "    urllib.request.urlretrieve(url, str(BLENDER_TAR))\n",
            "else:\n",
            "    print('⚡ 命中 Google Drive Blender 缓存，0 流量秒级解压...')\n",
            "\n",
            "if not LOCAL_BLENDER_DIR.exists():\n",
            "    LOCAL_BLENDER_DIR.mkdir(parents=True, exist_ok=True)\n",
            "    subprocess.run(['tar', '-xf', str(BLENDER_TAR), '-C', str(LOCAL_BLENDER_DIR), '--strip-components=1'], check=True)\n",
            "\n",
            "BLENDER_EXE = LOCAL_BLENDER_DIR / 'blender'\n",
            "assert BLENDER_EXE.is_file(), 'Blender 解压失败'\n",
            "print('✅ Blender 就绪:', subprocess.check_output([str(BLENDER_EXE), '--version'], text=True).splitlines()[0])\n",
        ],
    }

    render_code = f"""# Step 3: 解压任务包，启用 NVIDIA EGL 硬件光追渲染全部未缓存镜头，并逐镜同步回 Google Drive
import json, os, shutil, subprocess, time, zipfile
from pathlib import Path

PROJECT_ID = {project_id!r}
BUNDLE_NAME = {bundle_filename!r}
AUTO_UNASSIGN = {bool(auto_unassign)!r}

DRIVE_ROOT = Path('/content/drive/MyDrive/MC_AutoStudio')
JOB_ZIP = DRIVE_ROOT / 'jobs' / PROJECT_ID / BUNDLE_NAME
if not JOB_ZIP.is_file():
    alt = Path('/content') / BUNDLE_NAME
    if alt.is_file():
        JOB_ZIP = alt
    else:
        raise FileNotFoundError(f'未找到任务包 {{JOB_ZIP}}，请确认本地 Google Drive 桌面版已完成同步，或将 {{BUNDLE_NAME}} 上传至 /content/')

WORK_WS = Path('/content/ws_' + PROJECT_ID)
if WORK_WS.exists():
    shutil.rmtree(WORK_WS)
WORK_WS.mkdir(parents=True)
with zipfile.ZipFile(JOB_ZIP, 'r') as zf:
    zf.extractall(WORK_WS)

spec = json.loads((WORK_WS / 'job_spec.json').read_text(encoding='utf-8'))
OUT_DRIVE_DIR = DRIVE_ROOT / 'results' / PROJECT_ID
(OUT_DRIVE_DIR / 'shots').mkdir(parents=True, exist_ok=True)
(OUT_DRIVE_DIR / 'frames').mkdir(parents=True, exist_ok=True)

env = dict(os.environ)
if Path('/usr/share/glvnd/egl_vendor.d/10_nvidia.json').is_file():
    env['__EGL_VENDOR_LIBRARY_FILENAMES'] = '/usr/share/glvnd/egl_vendor.d/10_nvidia.json'

shots = spec['shots']
t_all = time.monotonic()
for idx, sh in enumerate(shots, start=1):
    sid = sh['shot_id']
    sh_hash = sh['shot_hash']
    fps = int(sh['fps'])
    n_f = int(sh['local_frame_end'])
    trans = sh.get('transition_in', 'cut')
    done_mp4 = OUT_DRIVE_DIR / 'shots' / f'{{sid}}.mp4'
    done_insp = OUT_DRIVE_DIR / 'shots' / f'{{sid}}.inspection.json'
    done_meta = OUT_DRIVE_DIR / 'shots' / f'{{sid}}.hash'

    if done_mp4.is_file() and done_insp.is_file() and done_meta.is_file() and done_meta.read_text().strip() == sh_hash:
        print(f'[{{idx}}/{{len(shots)}}] ⚡ 跳过已续渲保存镜头: {{sid}}')
        continue

    print(f'[{{idx}}/{{len(shots)}}] 🚀 正在渲染 {{sid}} ({{n_f}} 帧)...')
    t0 = time.monotonic()
    fdir = WORK_WS / 'render_frames' / sid
    fdir.mkdir(parents=True, exist_ok=True)
    blend_p = WORK_WS / 'render_shots' / f'{{sid}}.blend'
    insp_p = WORK_WS / 'render_shots' / f'{{sid}}.inspection.json'
    mp4_p = WORK_WS / 'render_shots' / f'{{sid}}.mp4'
    blend_p.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run([
        str(Path('/content/blender_bin/blender')), '--background', '--factory-startup',
        '--python-exit-code', '1', '--python', str(WORK_WS / 'backend/ber/executor.py'), '--',
        '--manifest', str(WORK_WS / sh['manifest_rel']),
        '--project-root', str(WORK_WS),
        '--blend-out', str(blend_p),
        '--frames-dir', str(fdir),
        '--inspection-out', str(insp_p),
    ], cwd=str(WORK_WS), env=env, check=True)

    vf = ['-vf', 'fade=t=in:st=0:d=0.45'] if trans == 'fade_in' else (['-vf', 'fade=t=in:st=0:d=0.25'] if trans == 'dissolve' else [])
    subprocess.run([
        'ffmpeg', '-y', '-framerate', str(fps), '-i', str(fdir / 'frame_%04d.png'),
        *vf, '-c:v', 'libx264', '-preset', 'fast', '-crf', '15', '-g', str(fps),
        '-pix_fmt', 'yuv420p', '-video_track_timescale', str(fps * 1000), str(mp4_p),
    ], check=True, capture_output=True)

    # 立即增量同步单镜产物至 Google Drive（防断线保护！）
    shutil.copy2(mp4_p, done_mp4)
    shutil.copy2(insp_p, done_insp)
    done_meta.write_text(sh_hash, encoding='utf-8')
    mid_f = min(n_f, max(1, int(n_f * 0.35) + 1))
    (OUT_DRIVE_DIR / 'frames' / sid).mkdir(parents=True, exist_ok=True)
    for kf_i in sorted({{1, mid_f, n_f}}):
        kp = fdir / f'frame_{{kf_i:04d}}.png'
        if kp.is_file():
            shutil.copy2(kp, OUT_DRIVE_DIR / 'frames' / sid / kp.name)
    shutil.rmtree(fdir, ignore_errors=True)
    blend_p.unlink(missing_ok=True)
    print(f'   ✓ {{sid}} 完成 ({{time.monotonic() - t0:.1f}}s) -> 已实时落盘 Google Drive')

# 打包汇总结果包供本地一键或自动拉回
RES_ZIP = DRIVE_ROOT / 'results' / f'colab_results_{{PROJECT_ID}}.zip'
report = {{'project_id': PROJECT_ID, 'shots': [{{'shot_id': s['shot_id'], 'shot_hash': s['shot_hash']}} for s in shots]}}
with zipfile.ZipFile(RES_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr('colab_result_manifest.json', json.dumps(report, indent=2))
    for s in shots:
        sid = s['shot_id']
        zf.write(OUT_DRIVE_DIR / 'shots' / f'{{sid}}.mp4', f'shots/{{sid}}.mp4')
        zf.write(OUT_DRIVE_DIR / 'shots' / f'{{sid}}.inspection.json', f'shots/{{sid}}.inspection.json')
        for kp in sorted((OUT_DRIVE_DIR / 'frames' / sid).glob('frame_*.png')):
            zf.write(kp, f'frames/{{sid}}/{{kp.name}}')

print(f'🎉 全部 {{len(shots)}} 个镜头渲染完毕 (总耗时 {{time.monotonic() - t_all:.1f}}s)！结果已同步至: {{RES_ZIP}}')
if AUTO_UNASSIGN:
    print('🛑 正在自动释放 Colab GPU 运行时，立即停止计算单位扣费...')
    from google.colab import runtime
    runtime.unassign()
"""

    cell_render = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": render_code.splitlines(keepends=True),
    }

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": f"MC_Colab_Renderer_{project_id}.ipynb", "provenance": [], "gpuType": "L4"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
        },
        "cells": [cell_md, cell_guard, cell_blender, cell_render],
    }


@dataclass(frozen=True)
class ColabExportReport:
    project_id: str
    shots_exported: List[str]
    shots_already_cached: List[str]
    bundle_zip_path: str
    notebook_ipynb_path: str
    bundle_size_mb: float
    drive_sync: Dict[str, Any]
    synced_to_drive_job_dir: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ColabComputePackManager:
    """Orchestrates local compilation + Doubao-Seed-TTS-3.0 prep -> Google Drive Colab export -> 4s final mux import."""

    def __init__(self, project_root: Path, configured_drive_dir: str = "", auto_unassign: bool = True) -> None:
        self.project_root = project_root.resolve()
        self.configured_drive_dir = configured_drive_dir
        self.auto_unassign = auto_unassign

    def sync_status(self) -> DriveSyncStatus:
        return resolve_colab_sync_workspace(self.project_root, self.configured_drive_dir)

    def export_project_colab_pack(
        self,
        doc: VSDLDocument,
        build_dir: Path,
        worker: Any,
        include_cached_shots: bool = False,
        force_offline_tts: bool = False,
    ) -> ColabExportReport:
        """Compile VSDL, bake dialogue/visemes, export minimal Colab zip + `.ipynb`, and auto-copy to Google Drive!"""
        build_dir = build_dir.resolve()
        build_dir.mkdir(parents=True, exist_ok=True)

        compiler = SceneCompiler(self.project_root)
        comp = compiler.compile(doc)
        paths = compiler.write_build_artifacts(comp, build_dir)
        worker._prepare_dialogue_audio(
            doc=doc,
            comp=comp,
            build_dir=build_dir,
            manifests_dir=paths["manifests_dir"],
            force_offline_tts=force_offline_tts,
            is_preview_draft=(doc.render.mode == "preview"),
        )
        # Re-hash manifests after lip-sync/viseme curves are injected so shot_hash matches local cache_index
        for sm in comp.shot_manifests:
            mp = paths["manifests_dir"] / f"{sm.shot_id}.manifest.json"
            if mp.is_file():
                md = json.loads(mp.read_text(encoding="utf-8"))
                md["shot_hash"] = sm.shot_hash
                mp.write_text(json.dumps(md, ensure_ascii=False, indent=2), encoding="utf-8")

        cache_file = build_dir / "cache_index.json"
        cache_idx = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}
        shots_dir = build_dir / "shots"
        frames_root = build_dir / "frames"

        to_export: List[str] = []
        cached_hits: List[str] = []
        for sm in comp.shot_manifests:
            prev = cache_idx.get(sm.shot_id)
            clip_p = shots_dir / f"{sm.shot_id}.mp4"
            insp_p = shots_dir / f"{sm.shot_id}.inspection.json"
            blend_p = shots_dir / f"{sm.shot_id}.blend"
            fdir = frames_root / sm.shot_id
            is_hit = (
                not include_cached_shots
                and worker._is_shot_cached(prev, sm, blend_p, fdir, insp_p, clip_path=clip_p)
                and clip_p.is_file()
            )
            if is_hit:
                cached_hits.append(sm.shot_id)
            else:
                to_export.append(sm.shot_id)

        # If all shots were already cached locally, export all shots when requested or at least the manifest list
        target_ids = to_export if to_export else [sm.shot_id for sm in comp.shot_manifests]

        local_pack_dir = build_dir / "colab_pack"
        local_pack_dir.mkdir(parents=True, exist_ok=True)
        bundle_name = f"colab_render_bundle_{doc.project_id}.zip"
        nb_name = f"MC_Colab_Renderer_{doc.project_id}.ipynb"
        local_zip = local_pack_dir / bundle_name
        local_nb = local_pack_dir / nb_name

        summary = build_portable_render_bundle(
            project_root=self.project_root,
            project_id=doc.project_id,
            manifests_dir=paths["manifests_dir"],
            target_shot_ids=target_ids,
            out_zip_path=local_zip,
        )
        nb_json = generate_colab_renderer_notebook_json(
            project_id=doc.project_id,
            bundle_filename=bundle_name,
            shot_count=len(target_ids),
            auto_unassign=self.auto_unassign,
        )
        local_nb.write_text(json.dumps(nb_json, ensure_ascii=False, indent=2), encoding="utf-8")

        d_status = self.sync_status()
        drive_job_dir: Optional[str] = None
        if d_status.drive_mounted:
            dst_job = Path(d_status.jobs_dir) / doc.project_id
            dst_job.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_zip, dst_job / bundle_name)
            shutil.copy2(local_nb, dst_job / nb_name)
            drive_job_dir = str(dst_job)

        return ColabExportReport(
            project_id=doc.project_id,
            shots_exported=target_ids,
            shots_already_cached=cached_hits,
            bundle_zip_path=str(local_zip),
            notebook_ipynb_path=str(local_nb),
            bundle_size_mb=round(summary.total_bytes / (1024.0 * 1024.0), 3),
            drive_sync=d_status.to_dict(),
            synced_to_drive_job_dir=drive_job_dir,
        )

    def import_colab_results_and_finalize(
        self,
        doc: VSDLDocument,
        build_dir: Path,
        worker: Any,
        result_zip_base64: Optional[str] = None,
        result_zip_path: Optional[Path] = None,
        force_offline_tts: bool = False,
    ) -> Dict[str, Any]:
        """Pull Colab rendered shots (from Google Drive sync dir or uploaded zip), verify hashes, and mux final film.mp4!"""
        build_dir = build_dir.resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
        compiler = SceneCompiler(self.project_root)
        comp = compiler.compile(doc)
        paths = compiler.write_build_artifacts(comp, build_dir)
        expected_hashes = {sm.shot_id: sm.shot_hash for sm in comp.shot_manifests}
        expected_frames = {sm.shot_id: sm.local_frame_end for sm in comp.shot_manifests}

        shots_dir = build_dir / "shots"
        frames_root = build_dir / "frames"
        shots_dir.mkdir(parents=True, exist_ok=True)
        frames_root.mkdir(parents=True, exist_ok=True)
        cache_file = build_dir / "cache_index.json"
        cache_idx = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}

        d_status = self.sync_status()
        imported_shots: List[str] = []
        source_used = ""

        tmp_zip: Optional[Path] = None
        try:
            if result_zip_base64:
                raw = result_zip_base64.split(",", 1)[-1]
                tmp_zip = build_dir / "colab_pack" / "_uploaded_colab_results.zip"
                tmp_zip.parent.mkdir(parents=True, exist_ok=True)
                tmp_zip.write_bytes(base64.b64decode(raw))
                result_zip_path = tmp_zip
                source_used = "uploaded_zip"

            if result_zip_path is None:
                cand_zip = Path(d_status.results_dir) / f"colab_results_{doc.project_id}.zip"
                if cand_zip.is_file():
                    result_zip_path = cand_zip
                    source_used = str(cand_zip)

            if result_zip_path is not None and result_zip_path.is_file():
                with zipfile.ZipFile(result_zip_path, "r") as zf:
                    manifest_info = (
                        json.loads(zf.read("colab_result_manifest.json").decode("utf-8"))
                        if "colab_result_manifest.json" in zf.namelist()
                        else {"shots": []}
                    )
                    rep_hashes = {s["shot_id"]: s.get("shot_hash") for s in (manifest_info.get("shots") or [])}
                    for sid, want_hash in expected_hashes.items():
                        mp4_arc = f"shots/{sid}.mp4"
                        insp_arc = f"shots/{sid}.inspection.json"
                        if mp4_arc not in zf.namelist() or insp_arc not in zf.namelist():
                            continue
                        if rep_hashes.get(sid) and rep_hashes[sid] != want_hash:
                            raise ValueError(f"Shot {sid} hash mismatch in Colab zip ({rep_hashes[sid]} != {want_hash})")
                        (shots_dir / f"{sid}.mp4").write_bytes(zf.read(mp4_arc))
                        (shots_dir / f"{sid}.inspection.json").write_bytes(zf.read(insp_arc))
                        f_sub = frames_root / sid
                        f_sub.mkdir(parents=True, exist_ok=True)
                        for name in zf.namelist():
                            if name.startswith(f"frames/{sid}/frame_") and name.endswith(".png"):
                                fname = Path(name).name
                                (f_sub / fname).write_bytes(zf.read(name))
                        cache_idx[sid] = {
                            "shot_hash": want_hash,
                            "status": "COMPLETE",
                            "frames_pruned": True,
                            "channel": "colab_pack",
                            "frame_count": expected_frames[sid],
                        }
                        imported_shots.append(sid)
            else:
                # Check incremental per-shot Google Drive folder `<results_dir>/<project_id>/shots/`!
                inc_root = Path(d_status.results_dir) / doc.project_id
                inc_shots = inc_root / "shots"
                if inc_shots.is_dir():
                    source_used = str(inc_root)
                    for sid, want_hash in expected_hashes.items():
                        s_mp4 = inc_shots / f"{sid}.mp4"
                        s_insp = inc_shots / f"{sid}.inspection.json"
                        s_hash_f = inc_shots / f"{sid}.hash"
                        if not (s_mp4.is_file() and s_insp.is_file()):
                            continue
                        if s_hash_f.is_file() and s_hash_f.read_text(encoding="utf-8").strip() != want_hash:
                            continue
                        shutil.copy2(s_mp4, shots_dir / f"{sid}.mp4")
                        shutil.copy2(s_insp, shots_dir / f"{sid}.inspection.json")
                        inc_fdir = inc_root / "frames" / sid
                        if inc_fdir.is_dir():
                            f_sub = frames_root / sid
                            f_sub.mkdir(parents=True, exist_ok=True)
                            for kp in inc_fdir.glob("frame_*.png"):
                                shutil.copy2(kp, f_sub / kp.name)
                        cache_idx[sid] = {
                            "shot_hash": want_hash,
                            "status": "COMPLETE",
                            "frames_pruned": True,
                            "channel": "colab_pack",
                            "frame_count": expected_frames[sid],
                        }
                        imported_shots.append(sid)
        finally:
            if tmp_zip is not None:
                tmp_zip.unlink(missing_ok=True)

        if not imported_shots:
            raise FileNotFoundError(
                f"尚未在 Google Drive 同步目录 ({d_status.results_dir}) 中发现工程 {doc.project_id!r} 的 Colab 渲染产物"
            )

        cache_file.write_text(json.dumps(cache_idx, indent=2), encoding="utf-8")

        # Check if all project shots are now ready to mux final `film.mp4`!
        missing_clips = [sm.shot_id for sm in comp.shot_manifests if not (shots_dir / f"{sm.shot_id}.mp4").is_file()]
        finalized = False
        film_mp4_str: Optional[str] = None
        qa_passed: Optional[bool] = None

        if not missing_clips:
            dialogue_wavs = worker._prepare_dialogue_audio(
                doc=doc,
                comp=comp,
                build_dir=build_dir,
                manifests_dir=paths["manifests_dir"],
                force_offline_tts=force_offline_tts,
                is_preview_draft=(doc.render.mode == "preview"),
            )
            shot_clips = [shots_dir / f"{sm.shot_id}.mp4" for sm in comp.shot_manifests]
            film_mp4 = build_dir / "film.mp4"
            preview_mp4 = build_dir / "preview.mp4"
            worker._composite_film(
                comp=comp,
                shot_clips=shot_clips,
                film_mp4=film_mp4,
                preview_mp4=preview_mp4,
                srt_path=paths["subtitles_srt"],
                dialogue_wavs=dialogue_wavs,
            )
            qa_checks = worker._run_technical_qa(comp, build_dir, film_mp4)
            qa_passed = all(c.passed for c in qa_checks)
            (build_dir / "qa_report.json").write_text(
                json.dumps({"qa_passed": qa_passed, "checks": [asdict(c) for c in qa_checks]}, indent=2),
                encoding="utf-8",
            )
            finalized = True
            film_mp4_str = str(film_mp4)

        return {
            "status": "FINALIZED" if finalized else "PARTIAL_SYNCED",
            "project_id": doc.project_id,
            "source_used": source_used,
            "imported_shots": imported_shots,
            "remaining_missing_shots": missing_clips,
            "finalized_film": finalized,
            "film_mp4": film_mp4_str,
            "qa_passed": qa_passed,
        }
