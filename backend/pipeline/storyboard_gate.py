"""15-Second Full-Film Storyboard Triptych Gate (`backend/pipeline/storyboard_gate.py`).

Before committing GPU minutes to full-frame sequence rendering, this gate:
1. Launches `BlenderPersistentDaemonPool` and renders ONLY `[start, mid, end]` frames for every shot;
2. Overlays the exact timestamped Minecraft Command-Line Console (`> /...`, `§k`, `NullPointerException`,
   system banners, and cinema subtitles) onto the rendered frames via FFmpeg + `mc_console_overlay.py`;
3. Computes Optical Shot-Scale Grammar (`WIDE` / `MEDIUM` / `CLOSE`) & Triptych Temporal Motion Delta
   (`motion_rms`), catching frozen VFX or washed-out highlights immediately;
4. Stitches annotated **Storyboard Triptych Sheets (`storyboard_triptych_1.png`, ...)** (`3 columns =
   [首帧 Start | 中帧 Mid | 尾帧 End]` per shot row) + `storyboard_gate_report.json` for instant visual QA!
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.agents.visual_critic import analyze_triptych_motion_delta
from backend.audio_v2.dual_master_orchestrator import inject_acting_visemes_into_manifests
from backend.ber.daemon_pool import BlenderPersistentDaemonPool
from backend.compiler.montage_templates import estimate_shot_optical_scale
from backend.compiler.scene_compiler import CompilationOutput, SceneCompiler
from backend.config import PROJECT_ROOT, load_config
from backend.ui.mc_console_overlay import ass_ts, build_mc_console_ass_overlay
from backend.vsdl.models import VSDLDocument


def run_storyboard_triptych_gate(
    doc: VSDLDocument,
    build_dir: Path,
    wav_map: Optional[Dict[str, Path]] = None,
    extra_ass_events: Optional[Sequence[str]] = None,
    max_workers: int = 2,
    rows_per_sheet: int = 8,
) -> Dict[str, Any]:
    """Render `[start, mid, end]` per shot, burn MC Console HUD, and assemble Storyboard Triptych Sheets!"""
    t0 = time.monotonic()
    cfg = load_config(root=PROJECT_ROOT)
    ffmpeg_exe = cfg.ffmpeg_executable(PROJECT_ROOT)

    compiler = SceneCompiler(project_root=PROJECT_ROOT)
    comp: CompilationOutput = compiler.compile(doc)
    paths = compiler.write_build_artifacts(comp, build_dir)
    if wav_map:
        inject_acting_visemes_into_manifests(doc, comp, paths["manifests_dir"], wav_map)

    gate_dir = build_dir / "storyboard_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in gate_dir.glob("storyboard_triptych_*.png"):
        stale_png.unlink(missing_ok=True)
    burned_prev = gate_dir / "burned_shots"
    if burned_prev.is_dir():
        shutil.rmtree(burned_prev)

    # Build spoken dialogue schedule for exact subtitle & console timing
    fps = float(comp.timeline_ir.fps)
    dialogue_sched: List[Dict[str, Any]] = []
    cur_gf = 0
    for sm in comp.shot_manifests:
        if sm.dialogue:
            st_s = (cur_gf + 6) / fps
            en_s = (cur_gf + sm.local_frame_end - 4) / fps
            dialogue_sched.append(
                {
                    "shot_id": sm.shot_id,
                    "start_sec": round(st_s, 3),
                    "end_sec": round(max(st_s + 0.5, en_s), 3),
                    "speaker": sm.dialogue.get("speaker", ""),
                    "text": sm.dialogue.get("text", ""),
                }
            )
        cur_gf += sm.local_frame_end

    ass_master = build_mc_console_ass_overlay(
        shot_manifests=comp.shot_manifests,
        fps=fps,
        dialogue_schedule=dialogue_sched,
        ass_path=gate_dir / "gate_console_hud.ass",
        extra_ass_events=extra_ass_events,
        include_subtitles=bool(doc.render.subtitles_enabled or doc.render.burn_subtitles),
    )

    # 1. Render `[f_start, f_mid, f_end]` per shot via persistent Blender 5.3 daemon pool!
    pool = BlenderPersistentDaemonPool(project_root=PROJECT_ROOT, max_workers=max_workers)
    triptych_records: List[Dict[str, Any]] = []
    sample_timestamps_sec: List[Tuple[float, str, Path]] = []

    try:
        pool.warmup()
        cur_f_global = 0
        for sm, shot_model in zip(comp.shot_manifests, doc.shots):
            slen = sm.local_frame_end
            f_s = min(slen, max(2, int(round(slen * 0.12))))
            f_m = min(slen, max(f_s + 1, slen // 2))
            f_e = max(f_m + 1, min(slen, slen - max(2, int(round(slen * 0.10)))))
            if f_e > slen:
                f_e = slen

            fdir = gate_dir / "raw_shots" / sm.shot_id
            m_path = paths["manifests_dir"] / f"{sm.shot_id}.manifest.json"
            b_out = gate_dir / "raw_shots" / f"{sm.shot_id}.blend"
            i_out = gate_dir / "raw_shots" / f"{sm.shot_id}.insp.json"
            hash_file = fdir / ".shot_hash"

            expected_pngs = [fdir / f"frame_{fl:04d}.png" for fl in (f_s, f_m, f_e)]
            cache_hit = (
                hash_file.is_file()
                and hash_file.read_text(encoding="utf-8").strip() == sm.shot_hash
                and i_out.is_file()
                and all(ep.is_file() for ep in expected_pngs)
            )
            if not cache_hit and fdir.is_dir():
                shutil.rmtree(fdir)

            tri_pngs: List[Path] = []
            for tag, f_loc in (("start", f_s), ("mid", f_m), ("end", f_e)):
                if not cache_hit:
                    pool.render_shot(
                        manifest_path=m_path,
                        blend_out=b_out,
                        frames_dir=fdir,
                        inspection_out=i_out,
                        only_frame=f_loc,
                    )
                p_rendered = fdir / f"frame_{f_loc:04d}.png"
                t_sec = (cur_f_global + f_loc - 1) / fps
                tri_pngs.append(p_rendered)
                sample_timestamps_sec.append((t_sec, f"{sm.shot_id}_{tag}", p_rendered))
            if not cache_hit:
                fdir.mkdir(parents=True, exist_ok=True)
                hash_file.write_text(sm.shot_hash, encoding="utf-8")

            motion = analyze_triptych_motion_delta(tri_pngs[0], tri_pngs[1], tri_pngs[2])
            scale_lbl = estimate_shot_optical_scale(shot_model.camera.position, shot_model.camera.look_at, shot_model.camera.focal_length_mm)
            has_dyn_event = any(
                ev.kind in ("chunk_collapse", "digital_dissolve", "beam_ray", "world_code_vision")
                for ev in shot_model.events
            )
            dead_fx = bool(has_dyn_event and motion.get("motion_rms", 0.0) < 0.010)
            bvh_env_cnt = 0
            bvh_self_cnt = 0
            bvh_prop_cnt = 0
            cam_obs_cnt = 0
            occluded_actors: List[str] = []
            if i_out.is_file():
                try:
                    insp_d = json.loads(i_out.read_text(encoding="utf-8"))
                    bvh_d = insp_d.get("bvh_audit") or {}
                    bvh_env_cnt = int(bvh_d.get("env_overlap_count", 0))
                    bvh_self_cnt = int(bvh_d.get("self_overlap_count", 0))
                    bvh_prop_cnt = int(bvh_d.get("prop_overlap_count", 0))
                    cam_obs_cnt = int(bvh_d.get("camera_obstruction_count", 0))
                    framing_d = insp_d.get("actor_framing") or {}
                    occluded_actors = [
                        str(aid)
                        for aid, f_info in framing_d.items()
                        if isinstance(f_info, dict) and f_info.get("head_in_frame") and f_info.get("head_occluded")
                    ]
                except (OSError, ValueError):
                    pass

            triptych_records.append(
                {
                    "shot_index": sm.shot_index + 1,
                    "shot_id": sm.shot_id,
                    "time_range_sec": [round(cur_f_global / fps, 2), round((cur_f_global + slen) / fps, 2)],
                    "optical_scale": scale_lbl,
                    "focal_mm": shot_model.camera.focal_length_mm,
                    "motion_rms": motion.get("motion_rms", 0.0),
                    "mean_luma": motion.get("mean_luma_mid", 0.0),
                    "white_clip_ratio": motion.get("white_clip_mid", 0.0),
                    "has_dynamic_world_fx": has_dyn_event,
                    "dead_fx_warning": dead_fx,
                    "bvh_env_overlaps": bvh_env_cnt,
                    "bvh_self_overlaps": bvh_self_cnt,
                    "bvh_prop_overlaps": bvh_prop_cnt,
                    "camera_obstructions": cam_obs_cnt,
                    "head_occluded_actors": occluded_actors,
                    "console_modes": [c.mode for c in shot_model.console_events],
                    "raw_frames": [str(p) for p in tri_pngs],
                }
            )
            print(
                f"GATE_SHOT [{sm.shot_index + 1:02d}/{len(doc.shots):02d}] {sm.shot_id} | "
                f"scale={scale_lbl} motion_rms={motion.get('motion_rms', 0.0):.4f} luma={motion.get('mean_luma_mid', 0.0):.3f} "
                f"env_bvh={bvh_env_cnt} self_bvh={bvh_self_cnt} cam_obs={cam_obs_cnt}",
                flush=True,
            )
            cur_f_global += slen
    finally:
        pool.shutdown()

    # 2. Burn exact timestamped `.ass` MC Console HUD + Shot Header Label onto the `3 * N` sampled frames!
    # Map each sampled PNG into a 1-second slot `[k .. k+1]` in a synthetic timeline, shifting ASS timestamps to match!
    concat_lines: List[str] = []
    hud_frames_dir = gate_dir / "hud_frames"
    hud_frames_dir.mkdir(parents=True, exist_ok=True)

    # Build a shot-header + shifted HUD `.ass` so each 1-frame slot `k` (`t = k + 0.5s`) displays exact movie HUD at `t_sec`!
    orig_ass_lines = ass_master.read_text(encoding="utf-8-sig").splitlines()
    style_prefix: List[str] = []
    diag_lines: List[str] = []
    in_events = False
    for ln in orig_ass_lines:
        if ln.startswith("Dialogue:"):
            diag_lines.append(ln)
        else:
            if ln.strip() == "[Events]":
                in_events = True
            style_prefix.append(ln)
            if in_events and ln.startswith("Format:"):
                pass

    def _parse_ass_sec(ts: str) -> float:
        h_s, m_s, sc_s = ts.strip().split(":")
        return int(h_s) * 3600.0 + int(m_s) * 60.0 + float(sc_s)

    parsed_diags: List[Tuple[float, float, str, str]] = []
    for dl in diag_lines:
        # `Dialogue: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text`
        parts = dl.split(",", 9)
        if len(parts) == 10:
            parsed_diags.append((_parse_ass_sec(parts[1]), _parse_ass_sec(parts[2]), parts[0], ",".join(parts[3:])))

    remapped_events: List[str] = []
    clean_hud_events: List[str] = []
    for slot_i, (movie_t, label_tag, png_p) in enumerate(sample_timestamps_sec):
        concat_lines.append(f"file '{png_p.resolve().as_posix()}'")
        concat_lines.append("duration 1.0")
        s_t0, s_t1 = float(slot_i), float(slot_i + 1)
        for d0, d1, lyr_p, tail_p in parsed_diags:
            if d0 <= movie_t <= d1:
                ev_line = f"{lyr_p},{ass_ts(s_t0)},{ass_ts(s_t1)},{tail_p}"
                remapped_events.append(ev_line)
                clean_hud_events.append(ev_line)

        # Top-left crisp Shot & Timestamp Badge for storyboard sheet review!
        shot_idx = slot_i // 3
        rec = triptych_records[shot_idx]
        col_tag = ["START", "MID", "END"][slot_i % 3]
        warn_tags: List[str] = []
        if rec.get("bvh_env_overlaps", 0) > 0:
            warn_tags.append("[WARN:CLIP]")
        if rec.get("camera_obstructions", 0) > 0:
            warn_tags.append("[WARN:CAM_OBS]")
        if rec.get("head_occluded_actors"):
            warn_tags.append("[WARN:OCCLUDED]")
        if rec.get("dead_fx_warning"):
            warn_tags.append("[WARN:DEAD_FX]")
        warn_suffix = f" {{\\c&H004444FF&}}{' '.join(warn_tags)}" if warn_tags else ""
        badge = (
            f"#{rec['shot_index']:02d} {rec['shot_id'][:28]} [{col_tag} {movie_t:05.1f}s] "
            f"{rec['optical_scale']} dRMS={rec['motion_rms']:.3f}{warn_suffix}"
        )
        remapped_events.append(
            f"Dialogue: 9,{ass_ts(s_t0)},{ass_ts(s_t1)},McConsole,,0,0,0,,"
            f"{{\\an7\\pos(18,14)\\fs21\\bord2\\c&H0098FF98&}}{badge}"
        )

    if sample_timestamps_sec:
        concat_lines.append(f"file '{sample_timestamps_sec[-1][2].resolve().as_posix()}'")

    concat_txt = gate_dir / "concat_samples.txt"
    concat_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    gate_ass = gate_dir / "remapped_gate.ass"
    gate_ass.write_text("\n".join(style_prefix + remapped_events) + "\n", encoding="utf-8-sig")
    clean_ass = gate_dir / "remapped_clean_hud.ass"
    clean_ass.write_text("\n".join(style_prefix + clean_hud_events) + "\n", encoding="utf-8-sig")

    proc_burn = subprocess.run(
        [
            str(ffmpeg_exe),
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt.resolve()),
            "-vf",
            "fps=1,ass=remapped_gate.ass",
            "-frames:v",
            str(len(sample_timestamps_sec)),
            str((hud_frames_dir / "hud_%04d.png").resolve()),
        ],
        cwd=str(gate_dir.resolve()),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc_burn.returncode != 0:
        raise RuntimeError(f"Storyboard Gate HUD burn failed: {proc_burn.stderr[-800:]}")

    # Publish clean diegetic-HUD [Start | Mid | End] frames directly into `shots/` for Web Studio Storyboard!
    clean_dir = gate_dir / "web_board_frames"
    clean_dir.mkdir(parents=True, exist_ok=True)
    proc_clean = subprocess.run(
        [
            str(ffmpeg_exe),
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt.resolve()),
            "-vf",
            "fps=1,ass=remapped_clean_hud.ass",
            "-frames:v",
            str(len(sample_timestamps_sec)),
            str((clean_dir / "web_%04d.png").resolve()),
        ],
        cwd=str(gate_dir.resolve()),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    shots_out_dir = build_dir / "shots"
    shots_out_dir.mkdir(parents=True, exist_ok=True)
    web_pngs = sorted(clean_dir.glob("web_*.png")) if proc_clean.returncode == 0 else sorted(hud_frames_dir.glob("hud_*.png"))
    for s_idx_b, rec_b in enumerate(triptych_records):
        sid_b = rec_b["shot_id"]
        base_k = s_idx_b * 3
        if base_k + 2 < len(web_pngs):
            shutil.copy2(web_pngs[base_k], shots_out_dir / f"{sid_b}_board_start.png")
            shutil.copy2(web_pngs[base_k + 1], shots_out_dir / f"{sid_b}_board_mid.png")
            shutil.copy2(web_pngs[base_k + 1], shots_out_dir / f"{sid_b}_board.png")
            shutil.copy2(web_pngs[base_k + 2], shots_out_dir / f"{sid_b}_board_end.png")

    # 3. Assemble `3 x rows_per_sheet` Storyboard Triptych Sheets (`[Start | Mid | End]` per row)!
    hud_pngs = sorted(hud_frames_dir.glob("hud_*.png"))
    sheet_paths: List[Path] = []
    frames_per_sheet = 3 * rows_per_sheet
    for sh_idx in range(0, len(hud_pngs), frames_per_sheet):
        chunk_pngs = hud_pngs[sh_idx : sh_idx + frames_per_sheet]
        n_rows = (len(chunk_pngs) + 2) // 3
        sheet_list = gate_dir / f"sheet_{sh_idx // frames_per_sheet + 1}_inputs.txt"
        sheet_out = gate_dir / f"storyboard_triptych_{sh_idx // frames_per_sheet + 1}.png"
        sheet_list.write_text(
            "\n".join(f"file '{p.resolve().as_posix()}'\nduration 1.0" for p in chunk_pngs)
            + f"\nfile '{chunk_pngs[-1].resolve().as_posix()}'\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                str(ffmpeg_exe),
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(sheet_list.resolve()),
                "-vf",
                f"fps=1,scale=640:360,tile=3x{n_rows}:padding=6:margin=8:color=0x10141C",
                "-frames:v",
                "1",
                str(sheet_out.resolve()),
            ],
            cwd=str(gate_dir.resolve()),
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        if sheet_out.is_file():
            sheet_paths.append(sheet_out)

    scales_all = [r["optical_scale"] for r in triptych_records]
    scale_dist = {
        k: round(scales_all.count(k) / float(max(1, len(scales_all))), 3)
        for k in ("WIDE", "MEDIUM", "CLOSE")
    }
    dead_shots = [r["shot_id"] for r in triptych_records if r["dead_fx_warning"]]
    bvh_env_shots = [r["shot_id"] for r in triptych_records if r.get("bvh_env_overlaps", 0) > 0]
    bvh_self_shots = [r["shot_id"] for r in triptych_records if r.get("bvh_self_overlaps", 0) > 0]
    bvh_prop_shots = [r["shot_id"] for r in triptych_records if r.get("bvh_prop_overlaps", 0) > 0]
    cam_obstructed_shots = [r["shot_id"] for r in triptych_records if r.get("camera_obstructions", 0) > 0]
    occluded_lead_shots = [r["shot_id"] for r in triptych_records if r.get("head_occluded_actors")]
    diagnostics_out = [
        {"code": d.code, "severity": d.severity, "shot_id": d.shot_id, "message": d.message}
        for d in comp.diagnostics
    ]

    report = {
        "project_id": doc.project_id,
        "shot_count": len(triptych_records),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "scale_distribution": scale_dist,
        "dead_fx_shots": dead_shots,
        "bvh_env_shots": bvh_env_shots,
        "bvh_self_shots": bvh_self_shots,
        "bvh_prop_shots": bvh_prop_shots,
        "cam_obstructed_shots": cam_obstructed_shots,
        "occluded_lead_shots": occluded_lead_shots,
        "gate_passed": (
            len(dead_shots) == 0
            and scale_dist["WIDE"] >= 0.22
            and len(bvh_env_shots) == 0
            and len(bvh_prop_shots) == 0
            and len(cam_obstructed_shots) == 0
            and len(occluded_lead_shots) == 0
        ),
        "triptych_sheets": [str(p) for p in sheet_paths],
        "compiler_diagnostics": diagnostics_out,
        "shots": triptych_records,
    }
    (gate_dir / "storyboard_gate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
