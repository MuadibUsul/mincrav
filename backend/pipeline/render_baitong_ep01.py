"""End-to-End Director Build & Storyboard Gate Pipeline for 《白瞳逆命录》 EP01 (`3d.md` 25-Shot Spec).

Guarantees:
1. Synthesizes 3-stage HIM voiceovers (`Awakening S02-S05` -> `Bitcrushed Retort S12` -> `Awakened Void S19/S20/S25`)
   + icy mechanical `System Scavenger` (`S09`), with elastic timeline retiming.
2. Enforces user's visual contract:
   - World-system diegetic UI ENABLED (top centered crimson-bordered delete countdown `00:03:00 -> 00:00:00` shatter,
     `S09` red pixel lock-on reticle, `S13` overlapping `NULL POINTER` popups, `S22` hex crash transition,
     `S25` pure-black typewriter warning).
   - Bottom spoken dialogue subtitles STRICTLY DISABLED (`subtitles_enabled=False`, `include_subtitles=False`).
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
from backend.pipeline.build_baitong_ep01_audio import (
    apply_awakened_him_void_dsp,
    apply_glitch_bitcrush_dsp,
    apply_scavenger_robotic_dsp,
)
from backend.pipeline.storyboard_gate import run_storyboard_triptych_gate
from backend.ui.mc_console_overlay import _ass_rect_draw, ass_ts, build_mc_console_ass_overlay
from backend.vsdl.models import VSDLDocument, load_vsdl_file


def prepare_ep01_voices_and_retimed_doc(
    src_vsdl: Path,
    build_dir: Path,
    render_mode: str = "preview",
) -> Tuple[VSDLDocument, Dict[str, Path]]:
    """Synthesize locked-timbre 3-stage HIM voiceovers + mechanical Scavenger voice, and elastically retime VSDL."""
    cfg = load_config(root=PROJECT_ROOT)
    doc = load_vsdl_file(src_vsdl)
    raw_d = doc.model_dump(mode="python")
    raw_d["render"]["mode"] = render_mode
    raw_d["render"]["subtitles_enabled"] = False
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
                speed_multiplier=0.95,
                pitch_semitones=-1.0,
            )
        elif shot.id in ("s19_pov_sphere_code_peel", "s20_zoom_rift_him_profile", "s25_black_screen_epilogue"):
            b_mod = dataclasses.replace(
                b,
                speaker="HIM",
                role_archetype="abyssal_antagonist",
                emotion="solemn" if shot.id == "s19_pov_sphere_code_peel" else "mysterious",
                speed_multiplier=0.93,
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
        if sid == "s09_scavenger_lockon_verdict":
            rob_wav = v2_audio_dir / f"{sid}_robotic.wav"
            shutil.copy2(res.wav_path, rob_wav)
            apply_scavenger_robotic_dsp(rob_wav)
            wav_map[sid] = rob_wav
        elif sid == "s12_mouth_noise_cold_retort":
            bc_wav = v2_audio_dir / f"{sid}_bitcrush.wav"
            shutil.copy2(res.wav_path, bc_wav)
            apply_glitch_bitcrush_dsp(bc_wav, crush_mix=0.085)
            wav_map[sid] = bc_wav
        elif sid in ("s19_pov_sphere_code_peel", "s20_zoom_rift_him_profile", "s25_black_screen_epilogue"):
            aw_wav = v2_audio_dir / f"{sid}_awakened_void.wav"
            shutil.copy2(res.wav_path, aw_wav)
            apply_awakened_him_void_dsp(aw_wav, epilogue_whisper=(sid == "s25_black_screen_epilogue"))
            wav_map[sid] = aw_wav
        else:
            wav_map[sid] = res.wav_path

        import wave as _wv

        with _wv.open(str(wav_map[sid]), "rb") as _wf:
            dur_map[sid] = round(_wf.getnframes() / float(max(1, _wf.getframerate())), 3)
        print(f"VOICE_READY: {sid} -> provider={res.provider_used} dur={dur_map[sid]:.2f}s", flush=True)

    retimed_doc = retime_vsdl_for_spoken_durations(doc, dur_map, lead_pad_sec=0.22, tail_pad_sec=0.38)
    build_dir.mkdir(parents=True, exist_ok=True)
    retimed_yaml = yaml.safe_dump(
        retimed_doc.model_dump(mode="json", exclude_none=True),
        sort_keys=False,
        allow_unicode=True,
    )
    (build_dir / "scene_retimed.vsdl.yaml").write_text(retimed_yaml, encoding="utf-8")
    return retimed_doc, wav_map


def _append_top_countdown_tick(
    extra: List[str],
    t0: float,
    t1: float,
    rem_sec: int,
    critical_red: bool = False,
) -> None:
    mm, ss = divmod(max(0, rem_sec), 60)
    bx0, by0, bx1, by1 = 445, 22, 1475, 72
    brd_col = "&H1818FF&" if critical_red else "&H2C22CC&"
    extra.append(_ass_rect_draw(bx0 - 2, by0 - 2, bx1 + 2, by1 + 2, brd_col, "16", 3, t0, t1))
    extra.append(_ass_rect_draw(bx0, by0, bx1, by1, "&H08080C&", "38", 4, t0, t1))
    txt_col = r"\c&H004848FF&" if critical_red else r"\c&H00E4ECF8&"
    extra.append(
        f"Dialogue: 5,{ass_ts(t0)},{ass_ts(t1)},McConsole,,0,0,0,,"
        f"{{\\an5\\pos(960,47)\\fs26{txt_col}}}"
        f"检测到废弃存档：World_001，正在执行彻底清除（倒计时 00:{mm:02d}:{ss:02d}）"
    )


def build_ep01_extra_hud_events(comp: CompilationOutput) -> List[str]:
    """Generate `3d.md` 三.3.1 Global Top Archive-Purge Countdown (`S01..S21`) with Exact Checkpoints & `00:00:00` Shatter!"""
    fps = float(comp.timeline_ir.fps)
    shot_sec: Dict[str, Tuple[float, float]] = {}
    cur_f = 0
    for sm in comp.shot_manifests:
        s0 = cur_f / fps
        cur_f += sm.local_frame_end
        shot_sec[sm.shot_id] = (s0, cur_f / fps)

    extra: List[str] = []

    # Segment A (`S01 .. S05`): `00:03:00` (180s) -> `00:02:16` (136s), passing `00:02:52` right at S02!
    if "s01_alpha_graveyard_wide" in shot_sec and "s05_eyes_closeup_stand" in shot_sec:
        ta0 = shot_sec["s01_alpha_graveyard_wide"][0] + 0.25
        ta1 = shot_sec["s05_eyes_closeup_stand"][1]
        n_ticks_a = 45  # 180 -> 136
        dt_a = (ta1 - ta0) / float(n_ticks_a)
        for i in range(n_ticks_a):
            _append_top_countdown_tick(extra, ta0 + i * dt_a, ta0 + (i + 1) * dt_a, 180 - i, critical_red=False)

    # Segment B (`S06 .. S13`): `00:02:15` (135s) -> `00:00:31` (31s)
    if "s06_scavengers_dive_purge" in shot_sec and "s13_jagged_beam_null_popups" in shot_sec:
        tb0 = shot_sec["s06_scavengers_dive_purge"][0]
        tb1 = shot_sec["s13_jagged_beam_null_popups"][1]
        n_steps_b = max(12, int(round(tb1 - tb0)))
        dt_b = (tb1 - tb0) / float(n_steps_b)
        for i in range(n_steps_b):
            rem_b = int(round(135 - (104.0 * i / float(max(1, n_steps_b - 1)))))
            _append_top_countdown_tick(extra, tb0 + i * dt_b, tb0 + (i + 1) * dt_b, rem_b, critical_red=False)

    # Segment C (`S14 .. S20`): Critical Red Flashing `00:00:30` -> `00:00:01` (`S20` hits `00:00:05`)!
    if "s14_void_island_halo_merge" in shot_sec and "s20_zoom_rift_him_profile" in shot_sec:
        tc0 = shot_sec["s14_void_island_halo_merge"][0]
        tc1 = shot_sec["s20_zoom_rift_him_profile"][1]
        dt_c = (tc1 - tc0) / 30.0
        for i in range(30):
            rem_c = 30 - i
            _append_top_countdown_tick(extra, tc0 + i * dt_c, tc0 + (i + 1) * dt_c, rem_c, critical_red=True)

    # Segment D (`S21`): Hits `00:00:00`, holds 0.55s, and SHATTERS into scattered glitch shards!
    if "s21_halo_slam_rift_leap" in shot_sec:
        td0, td1 = shot_sec["s21_halo_slam_rift_leap"]
        t_shatter = min(td1 - 0.4, td0 + 0.65)
        _append_top_countdown_tick(extra, td0, t_shatter, 0, critical_red=True)
        for ox, oy, rot_z, frag in (
            (650, 38, -9, "检测到废弃存档：World_001 ["),
            (980, 62, 11, "00:00:00 :: PURGE_EXEC"),
            (1290, 34, -14, ">> SHATTERED_0xFF]"),
        ):
            extra.append(
                f"Dialogue: 6,{ass_ts(t_shatter)},{ass_ts(min(td1, t_shatter + 1.15))},McConsole,,0,0,0,,"
                f"{{\\an5\\move({ox},48,{ox + rot_z * 4},{oy + 42})\\frz{rot_z}\\fad(0,380)\\fs25\\c&H003838FF&}}{frag}"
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

    pool = get_shared_blender_daemon_pool(PROJECT_ROOT, max_workers=2)
    worker = BERWorker(project_root=PROJECT_ROOT, max_parallel_shots=2, use_daemon_pool=True)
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
        include_subtitles=False,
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
    ap.add_argument("--mode", choices=["preview", "final"], default="final")
    ap.add_argument("--storyboard-gate", action="store_true", help="Run full-film [Start|Mid|End] Storyboard Gate")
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
            max_workers=2,
            rows_per_sheet=9,
        )
        print("STORYBOARD_GATE_SUMMARY:", json.dumps({k: v for k, v in report.items() if k != "shots"}, ensure_ascii=False, indent=2), flush=True)
        return 0

    gate_rep_path = out_dir / "storyboard_gate" / "storyboard_gate_report.json"
    if gate_rep_path.is_file() and not args.allow_gate_warnings:
        g_rep = json.loads(gate_rep_path.read_text(encoding="utf-8"))
        if not g_rep.get("gate_passed", False):
            raise RuntimeError("Storyboard Gate has unresolved warnings; pass --allow-gate-warnings to override.")

    run_full_ep01_build(doc, out_dir, wav_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
