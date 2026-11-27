"""Universal Project-Agnostic CLI for Voxel Animation Studio (`studio_cli.py`).

Usage:
    # 1. Run Storyboard Triptych & Geometric BVH Gate on ANY VSDL script:
    python -m backend.pipeline.studio_cli gate --vsdl examples/my_film/scene.vsdl.yaml

    # 2. Run gated end-to-end build (enforces storyboard gate before GPU rendering unless --skip-gate):
    python -m backend.pipeline.studio_cli build --vsdl examples/my_film/scene.vsdl.yaml --mode preview
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ber.daemon_pool import get_shared_blender_daemon_pool
from backend.ber.worker import BERWorker
from backend.compiler.scene_compiler import SceneCompiler
from backend.pipeline.render_baitong_ep01 import burn_ass_onto_final_mp4
from backend.pipeline.storyboard_gate import run_storyboard_triptych_gate
from backend.ui.mc_console_overlay import build_mc_console_ass_overlay
from backend.vsdl.models import VSDLDocument, load_vsdl_file


def _with_render_options(
    doc: VSDLDocument,
    mode: str | None = None,
    subtitles: str = "vsdl",
) -> VSDLDocument:
    raw = doc.model_dump(mode="python")
    if mode in ("preview", "final"):
        raw["render"]["mode"] = mode
    if subtitles == "off":
        raw["render"]["subtitles_enabled"] = False
        raw["render"]["burn_subtitles"] = False
    elif subtitles == "soft":
        raw["render"]["subtitles_enabled"] = True
        raw["render"]["burn_subtitles"] = False
    elif subtitles == "burn":
        raw["render"]["subtitles_enabled"] = True
        raw["render"]["burn_subtitles"] = True
    return VSDLDocument.model_validate(raw)


def _format_gate_block_msg(report: Dict[str, Any]) -> str:
    return (
        "Storyboard gate FAILED! Fix geometry/camera defects before full render (or pass --allow-gate-warnings):\n"
        f"  bvh_env_shots={report.get('bvh_env_shots', [])}\n"
        f"  bvh_prop_shots={report.get('bvh_prop_shots', [])}\n"
        f"  cam_obstructed_shots={report.get('cam_obstructed_shots', [])}\n"
        f"  occluded_lead_shots={report.get('occluded_lead_shots', [])}\n"
        f"  dead_fx_shots={report.get('dead_fx_shots', [])}"
    )


def cmd_gate(
    vsdl_path: Path,
    out_dir: Path,
    workers: int,
    mode: str = "preview",
    subtitles: str = "vsdl",
) -> Dict[str, Any]:
    raw_doc = load_vsdl_file(vsdl_path)
    doc = _with_render_options(raw_doc, mode=None if mode == "vsdl" else mode, subtitles=subtitles)
    eff_workers = 1 if doc.render.engine == "cycles" else max(1, workers)
    report = run_storyboard_triptych_gate(
        doc=doc,
        build_dir=out_dir,
        max_workers=eff_workers,
        rows_per_sheet=8,
    )
    print(
        "STUDIO_GATE_SUMMARY:",
        json.dumps({k: v for k, v in report.items() if k != "shots"}, ensure_ascii=False, indent=2),
        flush=True,
    )
    return report


def cmd_build(
    vsdl_path: Path,
    out_dir: Path,
    mode: str,
    workers: int,
    skip_gate: bool,
    allow_gate_warnings: bool,
    subtitles: str = "vsdl",
) -> Dict[str, Any]:
    doc = _with_render_options(load_vsdl_file(vsdl_path), mode=mode, subtitles=subtitles)
    eff_workers = 1 if doc.render.engine == "cycles" else max(1, workers)
    if not skip_gate:
        rep = cmd_gate(vsdl_path, out_dir, eff_workers, mode="preview", subtitles=subtitles)
        if not rep.get("gate_passed", False) and not allow_gate_warnings:
            raise SystemExit(_format_gate_block_msg(rep))

    vsdl_yaml = yaml.safe_dump(doc.model_dump(mode="json", exclude_none=True), sort_keys=False, allow_unicode=True)
    pool = get_shared_blender_daemon_pool(PROJECT_ROOT, max_workers=eff_workers)
    worker = BERWorker(project_root=PROJECT_ROOT, max_parallel_shots=eff_workers, use_daemon_pool=True)
    try:
        res = worker.build_project(
            doc=doc,
            build_dir=out_dir,
            vsdl_source_text=vsdl_yaml,
            on_progress=lambda msg, pct: print(f"[{pct:5.1f}%] {msg}", flush=True),
        )
    finally:
        try:
            pool.shutdown()
        except Exception:
            pass

    if any(s.console_events for s in doc.shots):
        comp = SceneCompiler(project_root=PROJECT_ROOT).compile(doc)
        sched = getattr(worker, "_last_dialogue_schedule", []) or []
        clean_mp4 = out_dir / "film_clean_no_hud.mp4"
        film_mp4 = Path(res.film_mp4)
        shutil.copy2(film_mp4, clean_mp4)
        ass_path = build_mc_console_ass_overlay(
            shot_manifests=comp.shot_manifests,
            fps=float(comp.timeline_ir.fps),
            dialogue_schedule=sched,
            ass_path=out_dir / "console_hud.ass",
            include_subtitles=bool(doc.render.subtitles_enabled or doc.render.burn_subtitles),
        )
        burn_ass_onto_final_mp4(
            ffmpeg_exe=worker.ffmpeg_exe,
            clean_mp4=clean_mp4,
            ass_path=ass_path,
            out_mp4=film_mp4,
            preview_mp4=Path(res.preview_mp4),
        )

    out_summary = {
        "project_id": res.project_id,
        "render_mode": mode,
        "film_mp4": res.film_mp4,
        "qa_passed": res.qa_passed,
    }
    print("STUDIO_BUILD_SUMMARY:", json.dumps(out_summary, ensure_ascii=False, indent=2), flush=True)
    return out_summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Universal Voxel Animation Studio CLI")
    sub = ap.add_subparsers(dest="subcommand", required=True)

    ap_gate = sub.add_parser("gate", help="Run storyboard triptych & BVH geometric gate")
    ap_gate.add_argument("--vsdl", required=True)
    ap_gate.add_argument("--out-dir", default="")
    ap_gate.add_argument("--mode", choices=["preview", "final", "vsdl"], default="preview")
    ap_gate.add_argument("--subtitles", choices=["vsdl", "off", "soft", "burn"], default="vsdl")
    ap_gate.add_argument("--no-subtitles", action="store_true", help="Shorthand for --subtitles off")
    ap_gate.add_argument("--workers", type=int, default=3)

    ap_build = sub.add_parser("build", help="Run gated end-to-end production build")
    ap_build.add_argument("--vsdl", required=True)
    ap_build.add_argument("--out-dir", default="")
    ap_build.add_argument("--mode", choices=["preview", "final"], default="preview")
    ap_build.add_argument("--subtitles", choices=["vsdl", "off", "soft", "burn"], default="vsdl")
    ap_build.add_argument("--no-subtitles", action="store_true", help="Shorthand for --subtitles off")
    ap_build.add_argument("--workers", type=int, default=3)
    ap_build.add_argument("--skip-gate", action="store_true")
    ap_build.add_argument("--allow-gate-warnings", action="store_true")

    args = ap.parse_args()
    eff_subs = "off" if getattr(args, "no_subtitles", False) else args.subtitles
    vsdl_p = Path(args.vsdl).resolve()
    doc_tmp = load_vsdl_file(vsdl_p)
    default_out = PROJECT_ROOT / "output" / "projects" / doc_tmp.project_id
    out_dir = Path(args.out_dir).resolve() if args.out_dir else default_out

    if args.subcommand == "gate":
        rep = cmd_gate(vsdl_p, out_dir, args.workers, mode=args.mode, subtitles=eff_subs)
        return 0 if rep.get("gate_passed", False) else 2

    res = cmd_build(
        vsdl_p,
        out_dir,
        mode=args.mode,
        workers=args.workers,
        skip_gate=args.skip_gate,
        allow_gate_warnings=args.allow_gate_warnings,
        subtitles=eff_subs,
    )
    return 0 if res.get("qa_passed", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
