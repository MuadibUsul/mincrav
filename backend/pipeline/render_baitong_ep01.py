"""End-to-End Director Build & Storyboard Gate Pipeline for 《白瞳逆命录》 Episode 1: 《死档逃生：白瞳初醒》.

Usage:
    # 1. Run 15-Second Full-Film Storyboard Triptych Gate (`[Start | Mid | End]` + MC Command Console HUD):
    python backend/pipeline/render_baitong_ep01.py --storyboard-gate

    # 2. Render full 16:9 preview film (`960x540`) + burn MC Command Console, `§k` Scramble & Cinema Subtitles:
    python backend/pipeline/render_baitong_ep01.py --mode preview

    # 3. Upgrade to full 1080p master (`1920x1080`):
    python backend/pipeline/render_baitong_ep01.py --mode final
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.audio_v2.acting_director import DialogueActingBeat, build_scene_acting_plan
from backend.audio_v2.dual_master_orchestrator import (
    inject_acting_visemes_into_manifests,
    retime_vsdl_for_spoken_durations,
)
from backend.audio_v2.providers import MultiVendorDialogueEngine
from backend.ber.worker import BERWorker
from backend.compiler.scene_compiler import CompilationOutput, SceneCompiler
from backend.config import load_config
from backend.pipeline.build_baitong_ep01_audio import apply_scavenger_robotic_dsp
from backend.pipeline.storyboard_gate import run_storyboard_triptych_gate
from backend.ui.mc_console_overlay import ass_ts, build_mc_console_ass_overlay
from backend.vsdl.models import VSDLDocument, load_vsdl_file


def prepare_ep01_voices_and_retimed_doc(
    src_vsdl: Path,
    build_dir: Path,
    render_mode: str = "preview",
) -> Tuple[VSDLDocument, Dict[str, Path]]:
    """Load cached or synthesize locked-timbre HIM voiceovers + robotic Scavenger voice, and elastically retime VSDL."""
    cfg = load_config(root=PROJECT_ROOT)
    doc = load_vsdl_file(src_vsdl)
    raw_d = doc.model_dump(mode="python")
    raw_d["render"]["mode"] = render_mode
    raw_d["render"]["burn_subtitles"] = False
    doc = VSDLDocument.model_validate(raw_d)

    v2_audio_dir = build_dir / "audio_v2"
    v2_audio_dir.mkdir(parents=True, exist_ok=True)

    raw_plan = build_scene_acting_plan(doc.shots, language="zh")
    ordered_beats: List[DialogueActingBeat] = []
    explicit_vids: Dict[str, str | None] = {}

    for shot in doc.shots:
        if shot.id not in raw_plan or not shot.dialogue:
            continue
        b = raw_plan[shot.id]
        if shot.dialogue.speaker == "清道夫":
            b_mod = dataclasses.replace(
                b,
                speaker="清道夫",
                role_archetype="scholar_mage",
                emotion="cold",
                speed_multiplier=0.96,
                pitch_semitones=-1.0,
            )
        else:
            b_mod = dataclasses.replace(
                b,
                speaker="HIM",
                role_archetype="abyssal_antagonist",
            )
        ordered_beats.append(b_mod)
        explicit_vids[shot.id] = None

    engine = MultiVendorDialogueEngine(PROJECT_ROOT, cfg)
    synth_res = engine.synthesize_character_sessions(
        beats=ordered_beats,
        audio_dir=v2_audio_dir,
        explicit_voice_ids=explicit_vids,
        force_offline=False,
    )

    wav_map: Dict[str, Path] = {}
    dur_map: Dict[str, float] = {}
    for sid, res in synth_res.items():
        if sid == "shot_009_scavenger_verdict":
            rob_wav = v2_audio_dir / "shot_009_scavenger_robotic.wav"
            if not rob_wav.is_file():
                shutil.copy2(res.wav_path, rob_wav)
                apply_scavenger_robotic_dsp(rob_wav)
            wav_map[sid] = rob_wav
        else:
            wav_map[sid] = res.wav_path
        dur_map[sid] = res.duration_sec
        print(f"VOICE_READY: {sid} -> provider={res.provider_used} dur={res.duration_sec:.2f}s", flush=True)

    retimed_doc = retime_vsdl_for_spoken_durations(doc, dur_map, lead_pad_sec=0.22, tail_pad_sec=0.38)
    build_dir.mkdir(parents=True, exist_ok=True)
    retimed_yaml = yaml.safe_dump(
        retimed_doc.model_dump(mode="json", exclude_none=True),
        sort_keys=False,
        allow_unicode=True,
    )
    (build_dir / "scene_retimed.vsdl.yaml").write_text(retimed_yaml, encoding="utf-8")
    return retimed_doc, wav_map


def build_ep01_extra_hud_events(comp: CompilationOutput) -> List[str]:
    """Generate global ticking Archive Purge Countdown & Ending Stark-White Warning Card `.ass` lines."""
    fps = float(comp.timeline_ir.fps)
    shot_sec: Dict[str, Tuple[float, float]] = {}
    cur_f = 0
    for sm in comp.shot_manifests:
        s0 = cur_f / fps
        cur_f += sm.local_frame_end
        shot_sec[sm.shot_id] = (s0, cur_f / fps)

    extra: List[str] = []

    # 1. Scene 1–2 Live Ticking Archive Purge Countdown (`00:03:00` ticking down across Shots 1–12)
    t_sc1_start = shot_sec["shot_001_alpha_graveyard_wide"][0] + 0.35
    t_sc2_end = shot_sec["shot_012_entity_cold_retort"][1]
    cur_t = t_sc1_start
    rem_sec = 180
    while cur_t < t_sc2_end - 0.2 and rem_sec >= 60:
        nxt_t = min(t_sc2_end, cur_t + 1.0)
        mm, ss = divmod(rem_sec, 60)
        extra.append(
            f"Dialogue: 3,{ass_ts(cur_t)},{ass_ts(nxt_t)},McBanner,,0,0,0,,"
            f"检测到废弃存档：World_001，正在执行彻底清除（倒计时 00:{mm:02d}:{ss:02d}）"
        )
        cur_t = nxt_t
        rem_sec -= 1

    # 2. Scene 3 Final 30-Second Critical Countdown (`00:00:30` -> `00:00:04` across Shots 13–16)
    s13_0 = shot_sec["shot_013_last_island_halo_merge"][0]
    s16_1 = shot_sec["shot_016_blazing_white_eyes_erupt"][1]
    span_13_16 = max(1.0, s16_1 - s13_0)
    for k_sec in range(30, 4, -1):
        u0 = (30 - k_sec) / 26.0
        u1 = (31 - k_sec) / 26.0
        ts0 = s13_0 + u0 * span_13_16
        ts1 = s13_0 + u1 * span_13_16
        extra.append(
            f"Dialogue: 3,{ass_ts(ts0)},{ass_ts(ts1)},McBanner,,0,0,0,,"
            f"{{\\c&H005858FF&}}检测到废弃存档：World_001，正在执行彻底清除（倒计时 00:00:{k_sec:02d}）"
        )

    # 3. Version Rift Glitch Cut Burst (`shot_020` -> `shot_021` boundary)
    cut_t = shot_sec["shot_020_halo_slam_and_glitch_leap"][1]
    for g0, g1, gtxt in (
        (cut_t - 0.20, cut_t - 0.08, r"{\an5\pos(960,420)\fs44\c&H00F028FF&}0xFF00FF ▒▒ CHUNK_MIGRATE_OVERFLOW :: [ENTITY_NULL -> WORLD_NEW] ▒▒"),
        (cut_t - 0.08, cut_t + 0.06, r"{\an5\pos(960,540)\fs46\c&H0066FF33&}▓▓▓ SYS_MEM_CORRUPT 01001000 01001001 01001101 ▓▓▓"),
        (cut_t + 0.06, cut_t + 0.18, r"{\an5\pos(960,650)\fs42\c&H00FFFFFF&}▒▒ RELOCATING_SECTOR >> SEED_transfer_ok [WARN: UNTRACKED_PTR] ▒▒"),
    ):
        extra.append(f"Dialogue: 8,{ass_ts(g0)},{ass_ts(g1)},McConsole,,0,0,0,,{gtxt}")

    # 4. Ending Black-Screen Stark White Warning Card (`shot_023`)
    s23_0, s23_1 = shot_sec["shot_023_black_screen_white_eyes_epilogue"]
    extra.append(
        f"Dialogue: 8,{ass_ts(s23_0 + 0.35)},{ass_ts(s23_1 - 0.15)},SubDefault,,0,0,0,,"
        r"{\fad(450,600)\an5\pos(960,210)\fs42\b1}警告：未知数据已随区块迁移至当前世界。"
    )
    return extra


def burn_ass_onto_final_mp4(
    ffmpeg_exe: Path,
    clean_mp4: Path,
    ass_path: Path,
    out_mp4: Path,
    preview_mp4: Path,
) -> None:
    cwd = clean_mp4.parent.resolve()
    rel_ass = ass_path.resolve().relative_to(cwd).as_posix()
    tmp_sub_mp4 = cwd / "_tmp_hud_master.mp4"
    cmd = [
        str(ffmpeg_exe),
        "-y",
        "-i",
        str(clean_mp4.resolve()),
        "-vf",
        f"ass={rel_ass}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(tmp_sub_mp4.resolve()),
    ]
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=360, check=False)
    if proc.returncode != 0 or not tmp_sub_mp4.is_file():
        raise RuntimeError(f"FFmpeg ASS HUD burn failed:\n{proc.stderr[-1000:]}")
    shutil.move(str(tmp_sub_mp4), str(out_mp4))
    shutil.copy2(out_mp4, preview_mp4)


def run_full_ep01_build(doc: VSDLDocument, build_dir: Path, wav_map: Dict[str, Path]) -> Dict[str, Any]:
    t0 = time.monotonic()
    vsdl_yaml = yaml.safe_dump(doc.model_dump(mode="json", exclude_none=True), sort_keys=False, allow_unicode=True)

    from backend.ber.daemon_pool import get_shared_blender_daemon_pool

    pool = get_shared_blender_daemon_pool(PROJECT_ROOT, max_workers=3)
    worker = BERWorker(project_root=PROJECT_ROOT, max_parallel_shots=3, use_daemon_pool=True)
    orig_prep = worker._prepare_dialogue_audio

    def _inject_prebuilt_voices(
        _doc: VSDLDocument,
        _comp: CompilationOutput,
        _bdir: Path,
        _mdir: Path,
        **_kw: Any,
    ) -> Dict[str, Path]:
        inject_acting_visemes_into_manifests(_doc, _comp, _mdir, wav_map)
        return dict(wav_map)

    worker._prepare_dialogue_audio = _inject_prebuilt_voices
    try:
        res = worker.build_project(
            doc=doc,
            build_dir=build_dir,
            vsdl_source_text=vsdl_yaml,
            on_progress=lambda msg, pct: print(f"[{pct:5.1f}%] {msg}", flush=True),
        )
    finally:
        worker._prepare_dialogue_audio = orig_prep
        try:
            pool.shutdown()
        except Exception:
            pass

    comp = SceneCompiler(project_root=PROJECT_ROOT).compile(doc)
    sched = getattr(worker, "_last_dialogue_schedule", []) or []
    clean_mp4 = build_dir / "film_clean_no_hud.mp4"
    film_mp4 = Path(res.film_mp4)
    shutil.copy2(film_mp4, clean_mp4)

    ass_path = build_mc_console_ass_overlay(
        shot_manifests=comp.shot_manifests,
        fps=float(comp.timeline_ir.fps),
        dialogue_schedule=sched,
        ass_path=build_dir / "ep01_cinema_hud.ass",
        extra_ass_events=build_ep01_extra_hud_events(comp),
    )
    burn_ass_onto_final_mp4(
        ffmpeg_exe=worker.ffmpeg_exe,
        clean_mp4=clean_mp4,
        ass_path=ass_path,
        out_mp4=film_mp4,
        preview_mp4=Path(res.preview_mp4),
    )

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "project_id": res.project_id,
        "render_mode": doc.render.mode,
        "resolution": list(comp.timeline_ir.resolution),
        "duration_frames": comp.timeline_ir.duration_frames,
        "duration_sec": round(comp.timeline_ir.duration_frames / float(comp.timeline_ir.fps), 2),
        "qa_passed": res.qa_passed,
        "film_mp4": str(film_mp4),
        "ass_hud": str(ass_path),
        "elapsed_sec": elapsed,
    }
    print("EP01_BUILD_SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vsdl", default=str(PROJECT_ROOT / "examples" / "baitong-niminglu-ep01" / "scene.vsdl.yaml"))
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "output" / "projects" / "baitong_niminglu_ep01"))
    ap.add_argument("--mode", choices=["preview", "final"], default="preview")
    ap.add_argument("--storyboard-gate", action="store_true", help="Run 15s full-film [Start|Mid|End] Storyboard Gate")
    ap.add_argument("--allow-gate-warnings", action="store_true", help="Bypass non-passing storyboard gate report")
    args = ap.parse_args()

    src_vsdl = Path(args.vsdl).resolve()
    out_dir = Path(args.out_dir).resolve()
    doc, wav_map = prepare_ep01_voices_and_retimed_doc(src_vsdl, out_dir, render_mode=args.mode)

    if args.storyboard_gate:
        comp_tmp = SceneCompiler(project_root=PROJECT_ROOT).compile(doc)
        extra_ev = build_ep01_extra_hud_events(comp_tmp)
        report = run_storyboard_triptych_gate(
            doc=doc,
            build_dir=out_dir,
            wav_map=wav_map,
            extra_ass_events=extra_ev,
            max_workers=3,
            rows_per_sheet=8,
        )
        print("STORYBOARD_GATE_SUMMARY:", json.dumps({k: v for k, v in report.items() if k != "shots"}, ensure_ascii=False, indent=2), flush=True)
        return 0

    gate_rep_path = out_dir / "storyboard_gate" / "storyboard_gate_report.json"
    if gate_rep_path.is_file() and not args.allow_gate_warnings:
        g_rep = json.loads(gate_rep_path.read_text(encoding="utf-8"))
        if not g_rep.get("gate_passed", False):
            print(
                "STORYBOARD_GATE_BLOCKED:",
                json.dumps(
                    {
                        "bvh_env_shots": g_rep.get("bvh_env_shots", []),
                        "cam_obstructed_shots": g_rep.get("cam_obstructed_shots", []),
                        "occluded_lead_shots": g_rep.get("occluded_lead_shots", []),
                        "dead_fx_shots": g_rep.get("dead_fx_shots", []),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return 2

    run_full_ep01_build(doc, out_dir, wav_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
