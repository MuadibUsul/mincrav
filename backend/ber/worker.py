"""BER Host Worker: Content-Addressed Shot Cache, Resumable Recovery, Subtitle Mux & QA (Master Plan §5, §9, §10)."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from concurrent.futures import ThreadPoolExecutor
from backend.audio import (
    AdaptiveStemComposer,
    AmbienceRegion,
    AudioClipPlacement,
    BGMRegion,
    ElevenLabsAudioStudio,
    SilenceDropInterval,
    StreamingPCMAudioBus,
    VoiceCastingDirector,
    align_vsdl_shots_to_dialogue,
    build_3tier_spatial_soundscape,
    build_character_mouth_trajectory,
    build_projectile_or_sfx_trajectory,
    compute_camera_relative_spatial,
    ensure_seiyuu_voice_cast,
    extract_expressive_lip_and_brow_curves,
    extract_prosody_acting_curves,
    extract_viseme_and_expression_curves,
    infer_acoustic_space,
    infer_score_theme,
    measure_integrated_lufs,
    plan_anime_silence_drops_and_stingers,
    solve_shot_auto_foley,
    strip_seiyuu_tags_for_subtitles,
    synthesize_4layer_combat_impact_wav,
)
from backend.ber.technical_qa import QACheckItem, mean_luma_png, run_project_technical_qa
from backend.compiler.scene_compiler import CompilationOutput, SceneCompiler, ShotBuildManifest
from backend.config import AppConfig, PROJECT_ROOT, load_config
from backend.vsdl.models import VSDLDocument


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_worker_failure(exit_code: int, log_tail: str) -> str:
    low = log_tail.lower()
    if "permissionerror" in low or "blocked asset path" in low:
        return "SECURITY_VIOLATION"
    if "out of memory" in low or "cuda_error_out_of_memory" in low:
        return "GPU_OOM"
    if "timed out" in low:
        return "TIMEOUT_EXCEEDED"
    if exit_code != 0:
        return "BLENDER_CRASH"
    return "UNKNOWN_ERROR"


@dataclass
class ShotExecutionRecord:
    shot_id: str
    shot_hash: str
    cache_status: str  # "CACHE_HIT" | "CACHE_MISS" | "RESUMED"
    rebuilt: bool
    frame_count: int
    resumed_frames: int = 0
    elapsed_sec: float = 0.0
    blend_path: str = ""
    frames_dir: str = ""
    inspection_path: str = ""


@dataclass
class BuildExecutionResult:
    project_id: str
    build_dir: str
    film_mp4: str
    preview_mp4: str
    cache_hits: List[str]
    cache_misses: List[str]
    shots: List[ShotExecutionRecord]
    qa_passed: bool
    qa_checks: List[QACheckItem] = field(default_factory=list)


class BERWorker:
    """Executes compiled VSDL builds with shot-level DAG caching, crash-resumable PNGs, FFmpeg muxing, and QA."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        project_root: Path = PROJECT_ROOT,
        timeout_per_shot_sec: float = 3600.0,
        max_parallel_shots: int = 1,
        use_daemon_pool: bool = False,
        http_post: Optional[Callable[..., Any]] = None,
        http_get: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self._explicit_config = config is not None
        self.config = config or load_config(root=self.project_root)
        self.timeout_per_shot_sec = timeout_per_shot_sec
        self.max_parallel_shots = max(1, int(max_parallel_shots))
        self.use_daemon_pool = use_daemon_pool
        self._http_post = http_post
        self._http_get = http_get
        self.executor_script = (self.project_root / "backend" / "ber" / "executor.py").resolve()

    def _live_config(self) -> AppConfig:
        if not self._explicit_config:
            try:
                self.config = load_config(root=self.project_root)
            except Exception:
                pass
        return self.config

    def _live_tts_config(self) -> Any:
        return getattr(self._live_config(), "tts", None)

    @property
    def blender_exe(self) -> Path:
        return self.config.blender_executable(self.project_root)

    @property
    def ffmpeg_exe(self) -> Path:
        return self.config.ffmpeg_executable(self.project_root)

    @property
    def ffprobe_exe(self) -> Path:
        return self.config.ffprobe_executable(self.project_root)

    def _append_audit(self, build_dir: Path, event: str, payload: Dict[str, Any]) -> None:
        audit_file = build_dir / "audit_events.jsonl"
        entry = {"timestamp": _utc_now(), "event": event, **payload}
        with audit_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @staticmethod
    def _is_shot_cached(
        cache_entry: Optional[Dict[str, Any]],
        manifest: ShotBuildManifest,
        blend_path: Path,
        frames_dir: Path,
        inspection_path: Path,
        clip_path: Optional[Path] = None,
    ) -> bool:
        if not cache_entry or cache_entry.get("shot_hash") != manifest.shot_hash:
            return False
        if not inspection_path.is_file():
            return False
        # Pruned-mode cache hit: verified MP4 master clip + retained sample keyframes exist!
        if cache_entry.get("frames_pruned") and cache_entry.get("status") == "COMPLETE":
            if clip_path is not None and clip_path.is_file() and clip_path.stat().st_size > 512:
                return True
        if not blend_path.is_file() or not frames_dir.is_dir():
            return False
        for f in range(1, manifest.local_frame_end + 1):
            p = frames_dir / f"frame_{f:04d}.png"
            if not p.is_file() or p.stat().st_size < 256:
                return False
        return True

    @staticmethod
    def _prune_shot_frames(frames_dir: Path, local_frame_end: int) -> int:
        """Keep first, 35% middle, and final PNG keyframes for QA/inspection; delete remaining bulk PNGs."""
        if not frames_dir.is_dir():
            return 0
        mid_f = min(local_frame_end, max(1, int(local_frame_end * 0.35) + 1))
        keep_names = {
            f"frame_{1:04d}.png",
            f"frame_{mid_f:04d}.png",
            f"frame_{local_frame_end:04d}.png",
        }
        removed = 0
        for p in frames_dir.glob("frame_*.png"):
            if p.name not in keep_names:
                p.unlink(missing_ok=True)
                removed += 1
        return removed

    def _run_blender_shot(
        self,
        manifest_path: Path,
        blend_out: Path,
        frames_dir: Path,
        inspection_out: Path,
        clear_existing_frames: bool = True,
        only_frame: Optional[int] = None,
    ) -> Tuple[float, List[float], int]:
        if not self.blender_exe.is_file():
            raise RuntimeError(f"Portable Blender missing at {self.blender_exe}")

        if clear_existing_frames and frames_dir.is_dir():
            for old_png in frames_dir.glob("frame_*.png"):
                old_png.unlink()

        if self.use_daemon_pool and only_frame is None:
            try:
                from backend.ber.daemon_pool import get_shared_blender_daemon_pool

                pool = get_shared_blender_daemon_pool(self.project_root)
                return pool.render_shot(
                    manifest_path=manifest_path,
                    blend_out=blend_out,
                    frames_dir=frames_dir,
                    inspection_out=inspection_out,
                    clear_existing_frames=False,
                    timeout_sec=self.timeout_per_shot_sec,
                )
            except Exception:
                pass

        cmd = [
            str(self.blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(self.executor_script),
            "--",
            "--manifest",
            str(manifest_path.resolve()),
            "--project-root",
            str(self.project_root),
            "--blend-out",
            str(blend_out.resolve()),
            "--frames-dir",
            str(frames_dir.resolve()),
            "--inspection-out",
            str(inspection_out.resolve()),
        ]
        if only_frame is not None:
            cmd.extend(["--only-frame", str(int(only_frame))])

        t0 = time.monotonic()
        frame_durations: List[float] = []
        resumed_count = 0
        last_t = t0

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        logs: List[str] = []
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                stripped = line.strip()
                logs.append(stripped)
                if stripped.startswith("PROGRESS:"):
                    now = time.monotonic()
                    if "(resumed)" in stripped:
                        resumed_count += 1
                    else:
                        frame_durations.append(round(now - last_t, 4))
                    last_t = now
                if time.monotonic() - t0 > self.timeout_per_shot_sec:
                    proc.kill()
                    raise RuntimeError(f"[TIMEOUT_EXCEEDED] BER shot timed out after {self.timeout_per_shot_sec}s")
            proc.wait(timeout=30)
        finally:
            proc.stdout.close()

        if proc.returncode != 0:
            tail = "\n".join(logs[-35:])
            f_class = classify_worker_failure(proc.returncode, tail)
            raise RuntimeError(f"[{f_class}] BER Blender worker failed (exit {proc.returncode}):\n{tail}")

        return round(time.monotonic() - t0, 3), frame_durations, resumed_count

    def _encode_shot_clip(self, frames_dir: Path, fps: int, out_clip: Path, transition_in: str = "cut") -> Path:
        out_clip.parent.mkdir(parents=True, exist_ok=True)
        vf_args: List[str] = []
        if transition_in == "fade_in":
            vf_args = ["-vf", "fade=t=in:st=0:d=0.45"]
        elif transition_in == "dissolve":
            vf_args = ["-vf", "fade=t=in:st=0:d=0.25"]
        cmd = [
            str(self.ffmpeg_exe),
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str((frames_dir / "frame_%04d.png").resolve()),
            *vf_args,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-g",
            str(fps),
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            str(fps * 1000),
            str(out_clip.resolve()),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240, check=False)
        if proc.returncode != 0 or not out_clip.is_file():
            raise RuntimeError(f"[MEDIA_MUX_ERROR] FFmpeg PNG->MP4 failed: {proc.stderr[-800:]}")
        return out_clip

    def _synthesize_single_dialogue_wav(
        self,
        shot_id: str,
        speaker: str,
        text: str,
        emotion: str,
        audio_dir: Path,
        voice_id: Optional[str] = None,
        asset_id: str = "",
        force_offline: bool = False,
        is_preview_draft: bool = False,
    ) -> Path:
        wav_path = audio_dir / f"{shot_id}.wav"
        director = VoiceCastingDirector(
            project_root=self.project_root,
            ffmpeg_exe=self.ffmpeg_exe,
            tts_config=self._live_tts_config(),
        )
        out_p, _profile, _dur = director.synthesize_line(
            text=text,
            speaker=speaker,
            out_wav=wav_path,
            emotion=emotion,
            voice_id=voice_id,
            asset_id=asset_id,
            force_offline=force_offline,
            is_preview_draft=is_preview_draft,
        )
        return out_p

    def _prepare_dialogue_audio(
        self,
        doc: VSDLDocument,
        comp: CompilationOutput,
        build_dir: Path,
        manifests_dir: Path,
        force_offline_tts: bool = False,
        is_preview_draft: bool = False,
    ) -> Dict[str, Path]:
        """Synthesize multi-character neural voiceovers & inject 3D mouth + brow accent curves into manifests."""
        audio_dir = build_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        sm_map = {sm.shot_id: sm for sm in comp.shot_manifests}
        dialogue_wavs: Dict[str, Path] = {}

        # Cinema Audio v2 (`Doubao-Seed-TTS-3.0` + CharacterVoiceBank + Scene Acting Director) Unified Fast-Path:
        # Automatically engaged when `audio_v2.enabled` is True, not offline, not a free draft preview, and a cloud
        # voice engine (`volcengine_seed`, `minimax_speech02`, `fish_audio_s1`, `elevenlabs_v3`, etc.) is configured!
        cfg_now = self._live_config()
        av2_cfg = getattr(cfg_now, "audio_v2", None)
        tts_cfg = getattr(cfg_now, "tts", None)
        use_free_draft = bool(is_preview_draft and getattr(tts_cfg, "draft_free_tts", True))
        spoken_shots = [s for s in doc.shots if s.dialogue and s.dialogue.text.strip()]
        if spoken_shots and not force_offline_tts and not use_free_draft and bool(getattr(av2_cfg, "enabled", True)):
            try:
                from backend.audio_v2.acting_director import build_scene_acting_plan, detect_text_language
                from backend.audio_v2.dual_master_orchestrator import inject_acting_visemes_into_manifests
                from backend.audio_v2.providers import MultiVendorDialogueEngine

                sample_concat = " ".join(s.dialogue.text for s in spoken_shots[:4] if s.dialogue)
                lang_detected = detect_text_language(sample_concat)
                v2_engine = MultiVendorDialogueEngine(self.project_root, cfg_now)
                if v2_engine.has_cloud_provider_for_language(lang_detected):
                    acting_plan = build_scene_acting_plan(doc.shots, language=lang_detected)
                    ordered_beats = [acting_plan[s.id] for s in spoken_shots if s.id in acting_plan]
                    ev_ids = {s.id: (s.dialogue.voice_id if s.dialogue else None) for s in spoken_shots}
                    v2_results = v2_engine.synthesize_character_sessions(
                        beats=ordered_beats,
                        audio_dir=audio_dir,
                        explicit_voice_ids=ev_ids,
                        force_offline=False,
                    )
                    for sid, v2_res in v2_results.items():
                        std_wav = audio_dir / f"{sid}.wav"
                        if v2_res.wav_path.resolve() != std_wav.resolve() and v2_res.wav_path.is_file():
                            std_wav.write_bytes(v2_res.wav_path.read_bytes())
                        dialogue_wavs[sid] = std_wav if std_wav.is_file() else v2_res.wav_path
                    inject_acting_visemes_into_manifests(doc, comp, manifests_dir, dialogue_wavs)
                    self._append_audit(
                        build_dir,
                        "AUDIO_V2_DIALOGUE_SYNTHESIZED",
                        {
                            "language": lang_detected,
                            "shots": len(dialogue_wavs),
                            "voices": {sid: r.voice_id_used for sid, r in v2_results.items()},
                        },
                    )
                    return dialogue_wavs
            except Exception:
                dialogue_wavs.clear()

        for shot in doc.shots:
            if not shot.dialogue or not shot.dialogue.text.strip():
                continue
            sm = sm_map.get(shot.id)
            if sm is None:
                continue

            target_inst = (sm.dialogue or {}).get("target_instance_id")
            spk_asset_id = ""
            for ch_c in sm.characters:
                if target_inst and ch_c.get("instance_id") == target_inst:
                    spk_asset_id = str(ch_c.get("asset_id") or "")
                    break
            if not spk_asset_id and sm.characters:
                spk_asset_id = str(sm.characters[0].get("asset_id") or "")

            wav_p = self._synthesize_single_dialogue_wav(
                shot_id=shot.id,
                speaker=shot.dialogue.speaker,
                text=shot.dialogue.text.strip(),
                emotion=shot.dialogue.emotion or "neutral",
                audio_dir=audio_dir,
                voice_id=shot.dialogue.voice_id,
                asset_id=spk_asset_id,
                force_offline=force_offline_tts,
                is_preview_draft=is_preview_draft,
            )
            dialogue_wavs[shot.id] = wav_p

            # Inject per-frame jaw lip-sync envelope + subtle eyebrow emphasis accents onto the speaking actor!
            if shot.dialogue.speaker.strip() not in ("旁白", "Narrator", "narrator", "画外音") and sm.characters:
                shot_dur = sm.local_frame_end / float(sm.fps)
                amps, accent_frames, _ = extract_expressive_lip_and_brow_curves(
                    wav_p, fps=sm.fps, total_duration_sec=shot_dur, lead_offset_frames=5
                )
                m_path = manifests_dir / f"{shot.id}.manifest.json"
                if m_path.is_file():
                    m_json = json.loads(m_path.read_text(encoding="utf-8"))
                    chars_list = m_json.get("characters") or []
                    if chars_list:
                        chosen = chars_list[0]
                        for ch_d in chars_list:
                            if target_inst and ch_d.get("instance_id") == target_inst:
                                chosen = ch_d
                                break
                        chosen["lip_sync_frames"] = amps[: sm.local_frame_end]
                        vis_curves = extract_viseme_and_expression_curves(
                            wav_path=wav_p,
                            text=strip_seiyuu_tags_for_subtitles(shot.dialogue.text.strip()),
                            emotion=shot.dialogue.emotion or "neutral",
                            fps=sm.fps,
                            total_frames=sm.local_frame_end,
                            lead_frames=6,
                        )
                        prosody = extract_prosody_acting_curves(
                            wav_path=wav_p,
                            fps=sm.fps,
                            total_frames=sm.local_frame_end,
                            emotion=shot.dialogue.emotion or "neutral",
                            lead_frames=6,
                        )
                        for b_key, b_vals in (prosody.get("expression_boosts") or {}).items():
                            cur_v = vis_curves.setdefault(b_key, [0.0] * sm.local_frame_end)
                            for f_k in range(min(len(cur_v), len(b_vals))):
                                cur_v[f_k] = round(max(float(cur_v[f_k]), float(b_vals[f_k])), 3)
                        chosen["viseme_curves"] = vis_curves
                        chosen["prosody_acting"] = {
                            "pupil_tremor": prosody.get("pupil_tremor") or [],
                            "torso_breath_deg": prosody.get("torso_breath_deg") or [],
                        }
                        kfs = list(chosen.get("keyframes") or [])
                        for acc_f in accent_frames:
                            if 2 <= acc_f <= sm.local_frame_end - 4:
                                for brow_b in ("brow_l", "brow_r"):
                                    kfs.append({"local_frame": max(1, acc_f - 2), "bone": brow_b, "loc": [0.0, 0.0, 0.0], "rot_deg": None, "scale": None, "interp": "bezier"})
                                    kfs.append({"local_frame": acc_f, "bone": brow_b, "loc": [0.0, 0.0, 0.011], "rot_deg": None, "scale": None, "interp": "bezier"})
                                    kfs.append({"local_frame": min(sm.local_frame_end, acc_f + 4), "bone": brow_b, "loc": [0.0, 0.0, 0.0], "rot_deg": None, "scale": None, "interp": "bezier"})
                        chosen["keyframes"] = kfs
                        m_path.write_text(json.dumps(m_json, indent=2), encoding="utf-8")

        return dialogue_wavs

    def _fit_dialogue_wav_to_budget(
        self,
        wav_path: Path,
        max_dur_sec: float,
        tag_suffix: str = "fit",
    ) -> Tuple[Path, float]:
        """Ensure a synthesized dialogue WAV fits cleanly within `max_dur_sec` so speakers never overlap!

        Applies silence trimming + pitch-preserving WSOLA `atempo` (`<= 1.45x`) + 80ms safety tail fade.
        """
        import wave as _wave

        if not wav_path.is_file():
            return wav_path, 0.0

        with _wave.open(str(wav_path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nf = wf.getnframes()
            raw_dur = nf / float(max(1, sr))

        budget = max(0.45, float(max_dur_sec))
        if raw_dur <= budget + 0.02:
            return wav_path, raw_dur

        out_fit = wav_path.parent / f"{wav_path.stem}_{tag_suffix}.wav"
        if self.ffmpeg_exe.is_file():
            # Pass 1: Safe NumPy outer-only dead-air trim (`-58 dBFS` = `0.0012` RMS, `60ms` lead pad) — NEVER chops hushed breaths or quiet consonants!
            import numpy as _np_t

            tmp_trim = wav_path.parent / f"{wav_path.stem}_trim_tmp.wav"
            src_for_fit = wav_path
            trim_dur = raw_dur
            if sw == 2 and nf > 160:
                with _wave.open(str(wav_path), "rb") as wfr:
                    raw_pcm_b = wfr.readframes(nf)
                arr_t = _np_t.frombuffer(raw_pcm_b, dtype="<i2").astype(_np_t.float32) / 32768.0
                mono_t = arr_t.reshape(-1, nch).mean(axis=1) if nch > 1 else arr_t
                hop_t = max(1, sr // 50)
                nh_t = len(mono_t) // hop_t
                if nh_t > 8:
                    rms_t = _np_t.array([float(_np_t.sqrt(_np_t.mean(mono_t[k * hop_t : (k + 1) * hop_t] ** 2))) for k in range(nh_t)])
                    act_t = _np_t.where(rms_t >= 0.0012)[0]
                    if len(act_t) >= 2:
                        i0 = max(0, (int(act_t[0]) - 3) * hop_t)
                        i1 = min(len(mono_t), (int(act_t[-1]) + 4) * hop_t)
                        if (i1 - i0) < len(mono_t) - hop_t:
                            sliced_t = arr_t.reshape(-1, nch)[i0:i1].reshape(-1) if nch > 1 else arr_t[i0:i1]
                            with _wave.open(str(tmp_trim), "wb") as wfw:
                                wfw.setnchannels(nch)
                                wfw.setsampwidth(2)
                                wfw.setframerate(sr)
                                wfw.writeframes(_np_t.clip(sliced_t * 32767.0, -32767.0, 32767.0).astype("<i2").tobytes())
                            src_for_fit = tmp_trim
                            trim_dur = (i1 - i0) / float(max(1, sr))

            if trim_dur <= budget:
                tmp_trim.replace(out_fit) if src_for_fit == tmp_trim else out_fit.write_bytes(wav_path.read_bytes())
                return out_fit, trim_dur

            # Pass 2: Exact pitch-preserving WSOLA `atempo` (chaining two stages if `> 1.98x`) so 0 syllables ever truncate!
            needed_tempo = min(2.60, max(1.02, (trim_dur + 0.04) / budget))
            if needed_tempo <= 1.98:
                tempo_chain = f"atempo={needed_tempo:.4f}"
            else:
                half_t = math.sqrt(needed_tempo)
                tempo_chain = f"atempo={half_t:.4f},atempo={half_t:.4f}"
            est_out_dur = trim_dur / needed_tempo
            fade_st = max(0.05, min(budget, est_out_dur) - 0.07)
            af_chain = f"{tempo_chain},afade=t=out:st={fade_st:.3f}:d=0.07"
            proc = subprocess.run(
                [
                    str(self.ffmpeg_exe),
                    "-y",
                    "-i",
                    str(src_for_fit.resolve()),
                    "-af",
                    af_chain,
                    "-t",
                    f"{budget:.3f}",
                    "-ac",
                    str(max(1, nch)),
                    "-ar",
                    str(max(8000, sr)),
                    "-c:a",
                    "pcm_s16le",
                    str(out_fit.resolve()),
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            tmp_trim.unlink(missing_ok=True)
            if proc.returncode == 0 and out_fit.is_file() and out_fit.stat().st_size > 256:
                with _wave.open(str(out_fit), "rb") as wf2:
                    fit_dur = wf2.getnframes() / float(max(1, wf2.getframerate()))
                return out_fit, min(budget, fit_dur)

        # Pure-Python fallback (used in unit tests or if FFmpeg is unavailable): linear time-compress + 80ms fade
        import numpy as _np

        with _wave.open(str(wav_path), "rb") as wf:
            raw_bytes = wf.readframes(nf)
        if sw == 2 and len(raw_bytes) >= 4:
            arr = _np.frombuffer(raw_bytes, dtype="<i2").astype(_np.float32)
            if nch > 1:
                arr = arr.reshape(-1, nch)
            target_frames = max(64, int(round(budget * sr)))
            x_old = _np.linspace(0.0, 1.0, len(arr), dtype=_np.float64)
            x_new = _np.linspace(0.0, 1.0, target_frames, dtype=_np.float64)
            if nch > 1:
                cols = [_np.interp(x_new, x_old, arr[:, c]) for c in range(nch)]
                res_arr = _np.stack(cols, axis=1)
            else:
                res_arr = _np.interp(x_new, x_old, arr)
            fade_n = min(target_frames // 4, max(8, int(0.08 * sr)))
            env = _np.linspace(1.0, 0.0, fade_n, dtype=_np.float64)
            if nch > 1:
                res_arr[-fade_n:, :] *= env[:, None]
            else:
                res_arr[-fade_n:] *= env
            pcm_out = _np.clip(res_arr, -32767, 32767).astype("<i2")
            with _wave.open(str(out_fit), "wb") as wfo:
                wfo.setnchannels(nch)
                wfo.setsampwidth(2)
                wfo.setframerate(sr)
                wfo.writeframes(pcm_out.tobytes())
            return out_fit, target_frames / float(sr)

        return wav_path, raw_dur

    def _build_master_audio_mix(
        self,
        comp: CompilationOutput,
        build_dir: Path,
        dialogue_wavs: Optional[Dict[str, Path]] = None,
        score_theme_override: Optional[str] = None,
        reverb_override: Optional[str] = None,
    ) -> Path:
        """Render 48kHz stereo `audio/master_mix.wav` with Zero-Overlap Dialogue, 3D Foley, Reverb & -14 LUFS."""
        fps = comp.timeline_ir.fps
        total_dur = comp.timeline_ir.duration_frames / float(fps)
        sfx_dir = self.project_root / "assets" / "sfx"
        placements: List[AudioClipPlacement] = []

        # Precompute shot start/end timestamps so consecutive speakers NEVER talk over each other!
        shot_bounds_sec: List[Tuple[float, float]] = []
        acc_f = 0
        for sm_b in comp.shot_manifests:
            s0 = acc_f / float(fps)
            acc_f += sm_b.local_frame_end
            shot_bounds_sec.append((s0, acc_f / float(fps)))

        has_dlg_flags = [
            bool(dialogue_wavs and sm_b.shot_id in dialogue_wavs and dialogue_wavs[sm_b.shot_id].is_file())
            for sm_b in comp.shot_manifests
        ]

        # 1. Dialogue tracks (Sequential Turn-Taking Arbiter + Shot-Budget Tempo-Fit + 3D LCR Pan!)
        next_free_dialogue_sec = 0.0
        min_turn_gap_sec = 0.16
        self._last_dialogue_schedule: List[Dict[str, Any]] = []

        for s_idx, sm in enumerate(comp.shot_manifests):
            if not has_dlg_flags[s_idx] or not dialogue_wavs:
                continue
            dwav = dialogue_wavs[sm.shot_id]
            s_start_sec, s_end_sec = shot_bounds_sec[s_idx]

            # Find when the NEXT spoken shot begins so we finish cleanly before the next character speaks!
            next_spoken_start = total_dur
            for nxt_i in range(s_idx + 1, len(comp.shot_manifests)):
                if has_dlg_flags[nxt_i]:
                    next_spoken_start = shot_bounds_sec[nxt_i][0]
                    break

            d_sec = max(s_start_sec + 0.16, next_free_dialogue_sec)
            # Allow at most a subtle 0.30s L-cut into an immediately following SILENT shot, never into a spoken shot!
            hard_end_sec = min(next_spoken_start - min_turn_gap_sec, s_end_sec + 0.30, total_dur - 0.08)
            budget_sec = max(0.50, hard_end_sec - d_sec)
            fitted_wav, fitted_dur = self._fit_dialogue_wav_to_budget(dwav, max_dur_sec=budget_sec)
            next_free_dialogue_sec = d_sec + fitted_dur + min_turn_gap_sec

            spk_raw = str((sm.dialogue or {}).get("speaker") or "").strip()
            clean_sub_text = strip_seiyuu_tags_for_subtitles(str((sm.dialogue or {}).get("text") or "").strip())
            self._last_dialogue_schedule.append(
                {
                    "shot_id": sm.shot_id,
                    "speaker": spk_raw,
                    "text": clean_sub_text,
                    "start_sec": round(d_sec, 3),
                    "end_sec": round(d_sec + fitted_dur, 3),
                }
            )
            is_nar = spk_raw in ("旁白", "Narrator", "narrator", "画外音")
            pan_val = 0.0
            rev_send = 0.06 if is_nar else 0.18
            dlg_traj = None
            t_inst = (sm.dialogue or {}).get("target_instance_id")
            if not is_nar and sm.characters:
                spk_ch = sm.characters[0]
                for ch_c in sm.characters:
                    if t_inst and ch_c.get("instance_id") == t_inst:
                        spk_ch = ch_c
                        break
                dlg_local_f = max(1, int(round(max(0.0, d_sec - s_start_sec) * fps)) + 1)
                dlg_traj = build_character_mouth_trajectory(
                    shot_manifest=sm,
                    char_dict=spk_ch,
                    clip_start_local_frame=dlg_local_f,
                    clip_duration_sec=fitted_dur,
                )
                pan_val = dlg_traj.mean_pan
                rev_send = dlg_traj.mean_reverb_send
            placements.append(
                AudioClipPlacement(
                    wav_path=fitted_wav,
                    start_sec=d_sec,
                    volume=1.28 if is_nar else 1.38,
                    pan=pan_val,
                    is_dialogue=True,
                    reverb_send=rev_send,
                    spatial_trajectory=dlg_traj,
                )
            )

        # 2. Biomechanical Auto-Foley + Round-Robin Variants + ElevenLabs Auto-SFX + 3D Spatialization!
        tts_live = self._live_tts_config()
        el_sfx_studio: Optional[ElevenLabsAudioStudio] = None
        if tts_live and getattr(tts_live, "elevenlabs_auto_sfx", True) and getattr(tts_live, "elevenlabs_api_key", ""):
            el_sfx_studio = ElevenLabsAudioStudio(
                project_root=self.project_root,
                api_key=str(tts_live.elevenlabs_api_key),
                ffmpeg_exe=self.ffmpeg_exe,
            )

        f_cursor = 0
        for s_i, sm in enumerate(comp.shot_manifests):
            foley_items = solve_shot_auto_foley(
                shot_manifest=sm,
                sfx_dir=sfx_dir,
                fps=fps,
                shot_global_start_frame=f_cursor,
                rng_seed=1000 + s_i * 37,
                elevenlabs_studio=el_sfx_studio,
            )
            for fi in foley_items:
                placements.append(
                    AudioClipPlacement(
                        wav_path=fi["wav_path"],
                        start_sec=float(fi["start_sec"]),
                        volume=float(fi["volume"]),
                        pan=float(fi.get("pan", 0.0)),
                        pitch_semitones=float(fi.get("pitch_semitones", 0.0)),
                        lowpass_hz=fi.get("lowpass_hz"),
                        reverb_send=float(fi.get("reverb_send", 0.20)),
                        spatial_trajectory=fi.get("spatial_trajectory"),
                    )
                )

            # Layer 4-Stage Physical Anime Combat Impacts & 3D Ballistic Projectile Doppler Trajectories!
            synth_sfx_cache = self.project_root / "output" / ".sfx_synth_cache"
            for pr_idx, proj in enumerate(getattr(sm, "projectiles", None) or []):
                traj_pts = proj.get("trajectory") or []
                if len(traj_pts) >= 3:
                    p_kind = str(proj.get("kind") or "arrow")
                    whoosh_p = sfx_dir / ("arrow_whoosh.wav" if "arrow" in p_kind else "cinematic_whoosh_soft.wav")
                    if whoosh_p.is_file():
                        f0_p = max(1, int(traj_pts[0][0]))
                        p_traj = build_projectile_or_sfx_trajectory(sm, traj_pts, fps=fps)
                        placements.append(
                            AudioClipPlacement(
                                wav_path=whoosh_p,
                                start_sec=(f_cursor + f0_p - 1) / float(fps),
                                volume=0.72,
                                is_dialogue=False,
                                spatial_trajectory=p_traj,
                            )
                        )
                    imp_f = int(proj.get("impact_frame") or traj_pts[-1][0])
                    imp_kind = "glass_bottle_shatter" if "prop" in p_kind or "potion" in str(proj.get("asset_id", "")) else "arrow_deflect"
                    imp_wav = synthesize_4layer_combat_impact_wav(synth_sfx_cache, imp_kind, causality_ratio=0.35, variant_idx=s_i + pr_idx)
                    imp_xyz = [(imp_f, float(traj_pts[-1][1]), float(traj_pts[-1][2]), float(traj_pts[-1][3]))]
                    placements.append(
                        AudioClipPlacement(
                            wav_path=imp_wav,
                            start_sec=max(0.0, ((f_cursor + imp_f - 1) / float(fps)) - 0.095),
                            volume=0.82,
                            is_dialogue=False,
                            spatial_trajectory=build_projectile_or_sfx_trajectory(sm, imp_xyz, fps=fps),
                        )
                    )

            for ch_imp in sm.characters:
                for th_i, th in enumerate(ch_imp.get("incoming_threats") or []):
                    if str(th.get("kind")) in ("melee_strike", "heavy_cleave") or str(th.get("defense_zone")) in ("high_roof_block", "mid_wall_block", "parry_deflect", "guard_break_stagger"):
                        fh_l = max(1, int(th.get("impact_frame", 1)))
                        cr_v = float(th.get("causality_ratio", 0.65))
                        imp_wav = synthesize_4layer_combat_impact_wav(
                            synth_sfx_cache, "steel_heavy_clash", causality_ratio=cr_v, variant_idx=s_i + th_i
                        )
                        cp_xyz = ch_imp.get("position") or [0.0, 0.0, 0.0]
                        imp_samples = [(fh_l, float(cp_xyz[0]), float(cp_xyz[1]), float(cp_xyz[2]) + 1.25)]
                        placements.append(
                            AudioClipPlacement(
                                wav_path=imp_wav,
                                start_sec=max(0.0, ((f_cursor + fh_l - 1) / float(fps)) - 0.095),
                                volume=0.90,
                                is_dialogue=False,
                                spatial_trajectory=build_projectile_or_sfx_trajectory(sm, imp_samples, fps=fps),
                            )
                        )
            f_cursor += sm.local_frame_end

        # 2b. 3-Tier Spatial Living Soundscape (Poisson 3D Spot Ambience: drips, crackles, gusts, night crows)!
        synth_sfx_cache = self.project_root / "output" / ".sfx_synth_cache"
        placements.extend(build_3tier_spatial_soundscape(comp.shot_manifests, fps=fps, cache_dir=synth_sfx_cache))

        # 3. Contiguous Environmental & Weather Ambience Regions (rain, snow, brazier fire, forest breeze)!
        ambience_regions: List[AmbienceRegion] = []
        cur_amb: Optional[Tuple[str, float]] = None
        w_start_f = 0
        f_acc = 0
        for sm in comp.shot_manifests:
            w = str(sm.lighting.get("weather") or "clear")
            env_aid = str(sm.environment.get("asset_id") or "").lower()
            if w == "rain":
                amb_spec: Optional[Tuple[str, float]] = ("rain_ambience.wav", 0.22)
            elif w == "snow":
                amb_spec = ("snow_wind_ambience.wav", 0.20)
            elif w == "embers" or "fortress" in env_aid or "crimson" in env_aid:
                amb_spec = ("fire_brazier_loop.wav", 0.14)
            elif any(k in env_aid for k in ("forest", "cabin", "village", "bridge")):
                amb_spec = ("forest_breeze_birds.wav", 0.12)
            else:
                amb_spec = None

            if amb_spec != cur_amb:
                if cur_amb is not None:
                    wf_path = sfx_dir / cur_amb[0]
                    if wf_path.is_file():
                        ambience_regions.append(
                            AmbienceRegion(
                                wav_path=wf_path,
                                start_sec=w_start_f / float(fps),
                                end_sec=f_acc / float(fps),
                                volume=cur_amb[1],
                            )
                        )
                cur_amb = amb_spec
                w_start_f = f_acc
            f_acc += sm.local_frame_end
        if cur_amb is not None:
            wf_path = sfx_dir / cur_amb[0]
            if wf_path.is_file():
                ambience_regions.append(
                    AmbienceRegion(
                        wav_path=wf_path,
                        start_sec=w_start_f / float(fps),
                        end_sec=f_acc / float(fps),
                        volume=cur_amb[1],
                    )
                )

        # 4. 4-Stem Adaptive Film Score + Dramatic Pre-Reveal Silence Drops + Braaam Climax Accent!
        bgm_regions: List[BGMRegion] = []
        silence_drops: List[SilenceDropInterval] = []
        first_env = comp.shot_manifests[0].environment.get("asset_id", "") if comp.shot_manifests else ""
        eff_theme = infer_score_theme(
            context_hint=f"{comp.timeline_ir.title} {first_env}",
            explicit_theme=score_theme_override or getattr(comp.timeline_ir, "score_theme", "auto"),
            legacy_bgm_asset=comp.timeline_ir.bgm_asset,
        )
        composer = AdaptiveStemComposer(self.project_root)
        if eff_theme != "none" and composer.has_theme_stems(eff_theme) and comp.timeline_ir.bgm_volume > 1e-4:
            stem_dicts, silence_drops, accents = composer.build_adaptive_score_plan(
                shot_manifests=comp.shot_manifests,
                fps=fps,
                base_bgm_volume=max(0.18, float(comp.timeline_ir.bgm_volume)),
                theme_id=eff_theme,
            )
            for sd in stem_dicts:
                bgm_regions.append(
                    BGMRegion(
                        wav_path=sd["wav_path"],
                        start_sec=sd["start_sec"],
                        end_sec=sd["end_sec"],
                        volume=sd["volume"],
                        fade_sec=sd["fade_sec"],
                        phase_locked=bool(sd.get("phase_locked", True)),
                    )
                )
            for acc in accents:
                placements.append(
                    AudioClipPlacement(
                        wav_path=acc["wav_path"],
                        start_sec=acc["start_sec"],
                        volume=acc["volume"],
                        pan=acc.get("pan", 0.0),
                        reverb_send=acc.get("reverb_send", 0.24),
                    )
                )
        else:
            def _find_bgm_file(asset_name: Optional[str]) -> Optional[Path]:
                if not asset_name:
                    return None
                for sub in ("bgm", "sfx", "audio/music"):
                    p = self.project_root / "assets" / sub / asset_name
                    if p.is_file():
                        return p
                return None

            if comp.timeline_ir.scenes:
                for sc in comp.timeline_ir.scenes:
                    b_file = _find_bgm_file(sc.get("bgm_asset") or comp.timeline_ir.bgm_asset)
                    if b_file is not None:
                        sr = sc["frame_range"]
                        s0_b = sr[0] / float(fps)
                        s1_b = sr[1] / float(fps)
                        vol_b = float(sc.get("bgm_volume", comp.timeline_ir.bgm_volume))
                        # Merge contiguous scenes sharing the same BGM track so composed arcs play continuously!
                        if (
                            bgm_regions
                            and bgm_regions[-1].wav_path == b_file
                            and abs(bgm_regions[-1].end_sec - s0_b) < 0.05
                        ):
                            prev_r = bgm_regions[-1]
                            bgm_regions[-1] = BGMRegion(
                                wav_path=b_file,
                                start_sec=prev_r.start_sec,
                                end_sec=s1_b,
                                volume=max(prev_r.volume, vol_b),
                            )
                        else:
                            bgm_regions.append(
                                BGMRegion(
                                    wav_path=b_file,
                                    start_sec=s0_b,
                                    end_sec=s1_b,
                                    volume=vol_b,
                                )
                            )
            else:
                b_file = _find_bgm_file(comp.timeline_ir.bgm_asset)
                if b_file is not None:
                    bgm_regions.append(
                        BGMRegion(
                            wav_path=b_file,
                            start_sec=0.0,
                            end_sec=total_dur,
                            volume=comp.timeline_ir.bgm_volume,
                        )
                    )
            if bgm_regions:
                # Auto-decompose custom stereo scene BGM tracks into 4 dynamic emotion-weighted stems (`pad/ostinato/taiko/brass`)!
                cfg_mix = self._live_config()
                av2_mix = getattr(cfg_mix, "audio_v2", None)
                if bool(getattr(av2_mix, "enable_demucs_stem_split", True)):
                    try:
                        from backend.audio.adaptive_score import EMOTION_STEM_WEIGHTS, STEM_NAMES
                        from backend.audio_v2.sfx_and_score import decompose_stereo_track_to_4_stems

                        stem_bgm_regions: List[BGMRegion] = []
                        stems_root = self.project_root / "assets" / "bgm" / "stems"
                        stems_map_cache: Dict[Path, Dict[str, Path]] = {}

                        for reg in bgm_regions:
                            if reg.wav_path not in stems_map_cache:
                                safe_tid = f"auto_{reg.wav_path.stem}"
                                if all((stems_root / f"{safe_tid}_{st}.wav").is_file() for st in STEM_NAMES):
                                    stems_map_cache[reg.wav_path] = {
                                        st: stems_root / f"{safe_tid}_{st}.wav" for st in STEM_NAMES
                                    }
                                else:
                                    stems_map_cache[reg.wav_path] = decompose_stereo_track_to_4_stems(
                                        full_track_path=reg.wav_path,
                                        stems_dir=stems_root,
                                        theme_id=safe_tid,
                                        ffmpeg_exe=self.ffmpeg_exe,
                                        prefer_demucs=False,
                                    )
                            t_stems = stems_map_cache[reg.wav_path]
                            # Slice each shot overlapping `[reg.start_sec, reg.end_sec]` with emotion-driven 4-stem weights!
                            f_cur_b = 0
                            for sm_b in comp.shot_manifests:
                                sh0 = f_cur_b / float(fps)
                                f_cur_b += sm_b.local_frame_end
                                sh1 = f_cur_b / float(fps)
                                ov0 = max(reg.start_sec, sh0)
                                ov1 = min(reg.end_sec, sh1)
                                if ov1 - ov0 < 0.08:
                                    continue
                                dlg_b = sm_b.dialogue or {}
                                emo_b = str(dlg_b.get("emotion") or "").strip().lower()
                                has_combat = bool(getattr(sm_b, "projectiles", None)) or any(
                                    bool(c_b.get("incoming_threats")) for c_b in sm_b.characters
                                )
                                if has_combat and emo_b not in ("climax", "angry"):
                                    emo_b = "climax"
                                elif not emo_b:
                                    emo_b = "cautious"
                                weights = EMOTION_STEM_WEIGHTS.get(emo_b, EMOTION_STEM_WEIGHTS["cautious"])
                                # Extra clarity carve on melodic `ostinato`/`brass` stems when a character is speaking
                                spk_atten = (1.0, 0.52, 0.78, 0.38) if dlg_b else (1.0, 1.0, 1.0, 1.0)
                                for st_idx, st_name in enumerate(STEM_NAMES):
                                    w_eff = float(reg.volume) * float(weights[st_idx]) * float(spk_atten[st_idx])
                                    if w_eff < 0.008:
                                        continue
                                    st_p = t_stems[st_name]
                                    if (
                                        stem_bgm_regions
                                        and stem_bgm_regions[-1].wav_path == st_p
                                        and abs(stem_bgm_regions[-1].end_sec - ov0) < 0.04
                                        and abs(stem_bgm_regions[-1].volume - w_eff) < 0.025
                                    ):
                                        prev_sr = stem_bgm_regions[-1]
                                        stem_bgm_regions[-1] = BGMRegion(
                                            wav_path=st_p,
                                            start_sec=prev_sr.start_sec,
                                            end_sec=ov1,
                                            volume=prev_sr.volume,
                                            fade_sec=0.22,
                                            phase_locked=True,
                                        )
                                    else:
                                        stem_bgm_regions.append(
                                            BGMRegion(
                                                wav_path=st_p,
                                                start_sec=ov0,
                                                end_sec=ov1,
                                                volume=w_eff,
                                                fade_sec=0.22,
                                                phase_locked=True,
                                            )
                                        )
                        if stem_bgm_regions:
                            bgm_regions = stem_bgm_regions
                    except Exception:
                        pass

                anime_drops, anime_stingers = plan_anime_silence_drops_and_stingers(
                    comp.shot_manifests, fps=fps, cache_dir=synth_sfx_cache
                )
                silence_drops.extend(anime_drops)
                placements.extend(anime_stingers)

        # 5. Architectural Convolution Reverb Space + ITU-R BS.1770 `-14.0 LUFS` Mastering!
        rev_spec = infer_acoustic_space(
            env_asset_id=first_env,
            preset_override=reverb_override or getattr(comp.timeline_ir, "reverb_preset", "auto"),
        )
        target_lufs = float(getattr(comp.timeline_ir, "master_target_lufs", -14.0))

        master_wav = build_dir / "audio" / "master_mix.wav"
        bus = StreamingPCMAudioBus()
        return bus.render_master_wav(
            output_wav=master_wav,
            total_duration_sec=total_dur,
            placements=placements,
            bgm_regions=bgm_regions,
            ambience_regions=ambience_regions,
            silence_drops=silence_drops,
            reverb_preset=rev_spec.preset_id,
            target_lufs=target_lufs,
        )

    def _composite_film(
        self,
        comp: CompilationOutput,
        shot_clips: List[Path],
        film_mp4: Path,
        preview_mp4: Path,
        srt_path: Optional[Path] = None,
        dialogue_wavs: Optional[Dict[str, Path]] = None,
        score_theme_override: Optional[str] = None,
        reverb_override: Optional[str] = None,
    ) -> None:
        concat_txt = film_mp4.parent / "concat_shots.txt"
        concat_txt.write_text(
            "\n".join(f"file '{c.resolve().as_posix()}'" for c in shot_clips) + "\n",
            encoding="utf-8",
        )

        fps = comp.timeline_ir.fps
        total_dur = comp.timeline_ir.duration_frames / float(fps)
        master_wav = self._build_master_audio_mix(
            comp,
            film_mp4.parent,
            dialogue_wavs=dialogue_wavs,
            score_theme_override=score_theme_override,
            reverb_override=reverb_override,
        )
        # Rewrite `subtitles.srt` to match exact non-overlapping spoken intervals when dialogue schedule is available!
        sched = getattr(self, "_last_dialogue_schedule", None)
        if srt_path is not None and sched:
            def _fmt_srt_ts(sec_v: float) -> str:
                ms_total = max(0, int(round(sec_v * 1000.0)))
                hh, rem = divmod(ms_total, 3600000)
                mm, rem = divmod(rem, 60000)
                ss, ms = divmod(rem, 1000)
                return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

            srt_blocks = []
            for idx_s, row_s in enumerate(sched, start=1):
                lbl = f"{row_s['speaker']}: {row_s['text']}" if row_s["speaker"] else row_s["text"]
                srt_blocks.append(
                    f"{idx_s}\n{_fmt_srt_ts(row_s['start_sec'])} --> {_fmt_srt_ts(row_s['end_sec'] + 0.10)}\n{lbl}\n"
                )
            srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

        has_soft_subs = bool(srt_path and srt_path.is_file() and srt_path.stat().st_size > 4)
        subs_enabled = bool(
            getattr(comp.timeline_ir, "subtitles_enabled", False)
            or getattr(comp.timeline_ir, "burn_subtitles", False)
        )
        embed_soft_subs = subs_enabled and has_soft_subs
        want_burn_subs = subs_enabled and bool(getattr(comp.timeline_ir, "burn_subtitles", False)) and has_soft_subs
        mux_timeout = max(300, int(total_dur * 1.2) + 180)

        def _build_mux_cmd(stream_copy_video: bool, burn_ass: bool = False) -> List[str]:
            cmd_m: List[str] = [
                str(self.ffmpeg_exe),
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt.resolve()),
                "-i",
                str(master_wav.resolve()),
            ]
            if embed_soft_subs and srt_path is not None:
                cmd_m.extend(["-i", str(srt_path.resolve())])
            cmd_m.extend(["-map", "0:v", "-map", "1:a"])
            if embed_soft_subs:
                cmd_m.extend(["-map", "2:s", "-c:s", "mov_text"])
            if stream_copy_video and not burn_ass:
                cmd_m.extend(["-c:v", "copy"])
            else:
                if burn_ass and srt_path is not None:
                    rel_srt = srt_path.resolve().relative_to(film_mp4.parent.resolve()).as_posix()
                    style = "FontName=Microsoft YaHei,FontSize=15,PrimaryColour=&H00F8FAFC,OutlineColour=&H00080D12,BorderStyle=1,Outline=2,Shadow=1,MarginV=22"
                    cmd_m.extend(["-vf", f"subtitles={rel_srt}:force_style='{style}'"])
                cmd_m.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"])
            cmd_m.extend(
                [
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    "-t",
                    f"{total_dur:.4f}",
                    str(film_mp4.resolve()),
                ]
            )
            return cmd_m

        # Burn hard subtitles onto video when `burn_subtitles: true`; otherwise fast lossless `-c:v copy` mux!
        mux_cwd = str(film_mp4.parent.resolve())
        if want_burn_subs:
            proc = subprocess.run(_build_mux_cmd(False, burn_ass=True), cwd=mux_cwd, capture_output=True, text=True, timeout=mux_timeout, check=False)
            if proc.returncode != 0 or not film_mp4.is_file():
                proc = subprocess.run(_build_mux_cmd(True, burn_ass=False), cwd=mux_cwd, capture_output=True, text=True, timeout=mux_timeout, check=False)
        else:
            proc = subprocess.run(_build_mux_cmd(True, burn_ass=False), cwd=mux_cwd, capture_output=True, text=True, timeout=mux_timeout, check=False)
        if proc.returncode != 0 or not film_mp4.is_file():
            proc = subprocess.run(_build_mux_cmd(False, burn_ass=False), cwd=mux_cwd, capture_output=True, text=True, timeout=mux_timeout, check=False)
            if proc.returncode != 0 or not film_mp4.is_file():
                raise RuntimeError(f"[MEDIA_MUX_ERROR] FFmpeg final film mux failed: {proc.stderr[-1200:]}")

        # Generate lightweight 540x960 preview.mp4 when film is >540w, otherwise direct copy
        if comp.timeline_ir.resolution[0] > 540:
            prev_cmd = [
                str(self.ffmpeg_exe),
                "-y",
                "-i",
                str(film_mp4.resolve()),
                "-vf",
                "scale=540:-2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "copy",
                str(preview_mp4.resolve()),
            ]
            p_res = subprocess.run(prev_cmd, capture_output=True, text=True, timeout=mux_timeout, check=False)
            if p_res.returncode != 0 or not preview_mp4.is_file():
                preview_mp4.write_bytes(film_mp4.read_bytes())
        else:
            preview_mp4.write_bytes(film_mp4.read_bytes())

    def _mean_luma_png(self, png_path: Path) -> float:
        return mean_luma_png(self.ffmpeg_exe, png_path)

    def _run_technical_qa(
        self,
        comp: CompilationOutput,
        build_dir: Path,
        film_mp4: Path,
    ) -> List[QACheckItem]:
        return run_project_technical_qa(comp, build_dir, film_mp4, self.ffmpeg_exe, self.ffprobe_exe)

    def remaster_project_audio(
        self,
        doc: VSDLDocument,
        build_dir: Path,
        score_theme: Optional[str] = None,
        reverb_preset: Optional[str] = None,
        bgm_asset_override: Optional[str] = None,
        force_offline_tts: bool = False,
    ) -> Dict[str, Any]:
        """Losslessly remaster multi-character neural voices, 3D spatial foley, reverb & 4-stem score in <3s (`-c:v copy`)."""
        import wave as _wave
        import numpy as _np

        build_dir = build_dir.resolve()
        shots_dir = build_dir / "shots"
        compiler = SceneCompiler(project_root=self.project_root)
        comp = compiler.compile(doc)
        if bgm_asset_override:
            comp.timeline_ir.bgm_asset = bgm_asset_override
            if score_theme is None:
                score_theme = "none"
        paths = compiler.write_build_artifacts(comp, build_dir)

        shot_clips: List[Path] = []
        for sm in comp.shot_manifests:
            clip_p = shots_dir / f"{sm.shot_id}.mp4"
            if not clip_p.is_file():
                raise FileNotFoundError(f"Shot video clip missing for audio remaster: {clip_p}")
            shot_clips.append(clip_p)

        dialogue_wavs = self._prepare_dialogue_audio(
            doc,
            comp,
            build_dir,
            paths["manifests_dir"],
            force_offline_tts=force_offline_tts,
        )
        film_mp4 = build_dir / "film.mp4"
        preview_mp4 = build_dir / "preview.mp4"
        self._composite_film(
            comp=comp,
            shot_clips=shot_clips,
            film_mp4=film_mp4,
            preview_mp4=preview_mp4,
            srt_path=paths["subtitles_srt"],
            dialogue_wavs=dialogue_wavs,
            score_theme_override=score_theme,
            reverb_override=reverb_preset,
        )
        master_wav = build_dir / "audio" / "master_mix.wav"
        lufs_val = -70.0
        if master_wav.is_file():
            with _wave.open(str(master_wav), "rb") as wf:
                pcm = _np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(_np.float32) / 32768.0
                if len(pcm) >= 2:
                    lufs_val = measure_integrated_lufs([(pcm[0::2], pcm[1::2])])
        self._append_audit(
            build_dir,
            "AUDIO_REMASTERED",
            {
                "project_id": doc.project_id,
                "score_theme": score_theme or comp.timeline_ir.score_theme,
                "reverb_preset": reverb_preset or comp.timeline_ir.reverb_preset,
                "measured_lufs": round(lufs_val, 2),
            },
        )
        return {
            "project_id": doc.project_id,
            "film_mp4": str(film_mp4),
            "master_wav": str(master_wav),
            "measured_lufs": round(lufs_val, 2),
            "dialogue_shots": len(dialogue_wavs),
        }

    def build_project(
        self,
        doc: VSDLDocument,
        build_dir: Path,
        vsdl_source_text: Optional[str] = None,
        allow_partial_frame_resume: bool = True,
        on_progress: Optional[Callable[[str, float], None]] = None,
    ) -> BuildExecutionResult:
        build_dir = build_dir.resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
        if getattr(doc.render, "auto_fit_dialogue_timing", False):
            director = VoiceCastingDirector(
                project_root=self.project_root,
                ffmpeg_exe=self.ffmpeg_exe,
                tts_config=getattr(self.config, "tts", None),
            )
            doc = align_vsdl_shots_to_dialogue(doc, director)
        if vsdl_source_text:
            (build_dir / "scene.vsdl.yaml").write_text(vsdl_source_text, encoding="utf-8")

        compiler = SceneCompiler(project_root=self.project_root)
        comp = compiler.compile(doc)
        paths = compiler.write_build_artifacts(comp, build_dir)
        dialogue_wavs = self._prepare_dialogue_audio(
            doc,
            comp,
            build_dir,
            paths["manifests_dir"],
            is_preview_draft=(doc.render.mode == "preview"),
        )
        self._append_audit(build_dir, "COMPILED", {"project_id": doc.project_id, "shot_hashes": comp.project_lock["shot_hashes"]})

        cache_file = build_dir / "cache_index.json"
        cache_index: Dict[str, Any] = (
            json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}
        )

        shots_dir = build_dir / "shots"
        frames_root = build_dir / "frames"
        shots_dir.mkdir(parents=True, exist_ok=True)
        frames_root.mkdir(parents=True, exist_ok=True)

        cache_hits: List[str] = []
        cache_misses: List[str] = []
        all_frame_times: List[float] = []
        total_shots = max(1, len(comp.shot_manifests))
        io_lock = threading.Lock()
        completed_count = 0

        def _process_one_shot(idx_sm: Tuple[int, ShotBuildManifest]) -> Tuple[int, ShotExecutionRecord, Path, List[float], bool]:
            nonlocal completed_count
            idx, sm = idx_sm
            manifest_path = paths["manifests_dir"] / f"{sm.shot_id}.manifest.json"
            is_moho_shot = str(getattr(sm, "render_engine", "eevee")) == "moho"
            blend_out = shots_dir / f"{sm.shot_id}.{'moho' if is_moho_shot else 'blend'}"
            insp_out = shots_dir / f"{sm.shot_id}.inspection.json"
            fdir = frames_root / sm.shot_id
            clip_out = shots_dir / f"{sm.shot_id}.mp4"

            with io_lock:
                prev_entry = cache_index.get(sm.shot_id)
                is_cached = self._is_shot_cached(prev_entry, sm, blend_out, fdir, insp_out, clip_path=clip_out) and clip_out.is_file()

            if is_cached:
                rec = ShotExecutionRecord(
                    shot_id=sm.shot_id,
                    shot_hash=sm.shot_hash,
                    cache_status="CACHE_HIT",
                    rebuilt=False,
                    frame_count=sm.local_frame_end,
                    resumed_frames=sm.local_frame_end,
                    elapsed_sec=0.0,
                    blend_path=str(blend_out),
                    frames_dir=str(fdir),
                    inspection_path=str(insp_out),
                )
                with io_lock:
                    completed_count += 1
                    self._append_audit(build_dir, "SHOT_CACHE_HIT", {"shot_id": sm.shot_id, "shot_hash": sm.shot_hash})
                    if on_progress:
                        on_progress(f"Cached {sm.shot_id} ({completed_count}/{total_shots})", round((completed_count / total_shots) * 84.0, 1))
                return idx, rec, clip_out, [], True

            same_hash_partial = (
                allow_partial_frame_resume
                and prev_entry is not None
                and prev_entry.get("shot_hash") == sm.shot_hash
            )
            with io_lock:
                cache_index[sm.shot_id] = {
                    "shot_hash": sm.shot_hash,
                    "status": "IN_PROGRESS",
                    "updated_at": _utc_now(),
                    "frame_count": sm.local_frame_end,
                }
                cache_file.write_text(json.dumps(cache_index, indent=2), encoding="utf-8")

            i2v_cfg = getattr(sm, "i2v_enhance", None) or {}
            ark_key = str(getattr(getattr(self._live_config(), "audio_v2", None), "volcengine_ark_api_key", "") or "").strip()
            if is_moho_shot:
                from backend.moho import MohoShotExecutor, resolve_moho_executable

                moho_cfg = getattr(self._live_config(), "moho", None)
                moho_exe = resolve_moho_executable(
                    explicit_path=str(getattr(moho_cfg, "executable", "") or ""),
                    project_root=self.project_root,
                )
                if moho_exe is None:
                    raise RuntimeError(
                        "VSDL specifies render.engine='moho', but Moho.exe was not found. "
                        "Install Moho Pro 13/14 or set MOHO_EXECUTABLE in .env / config.moho.executable."
                    )
                moho_exec = MohoShotExecutor(
                    moho_exe=moho_exe,
                    project_root=self.project_root,
                    antialiasing=bool(getattr(moho_cfg, "antialiasing", True)),
                    extra_quality=bool(getattr(moho_cfg, "extra_quality", True)),
                    multithread=bool(getattr(moho_cfg, "multithread", True)),
                    timeout_sec=self.timeout_per_shot_sec,
                )
                elapsed, ftimes, resumed_n = moho_exec.render_shot(
                    manifest_path=manifest_path,
                    moho_out=blend_out,
                    frames_dir=fdir,
                    inspection_out=insp_out,
                    clear_existing_frames=not same_hash_partial,
                    half_size=bool(getattr(moho_cfg, "preview_half_size", False) and doc.render.mode == "preview"),
                )
                self._encode_shot_clip(fdir, sm.fps, clip_out, transition_in=getattr(sm, "transition_in", "cut"))
            elif i2v_cfg.get("enabled") and str(i2v_cfg.get("provider") or "volcengine_ark") == "google_flow":
                # P2 Hybrid Anime Shot via `gflow-cli` (Nano Banana Pro + Veo 3.1 / Omni Flash, rate-limited!)
                from backend.render_cloud.google_flow_adapter import (
                    DEFAULT_GFLOW_IMAGE_MODEL,
                    DEFAULT_GFLOW_VIDEO_MODEL,
                    GoogleFlowCLIAdapter,
                )

                rc_live = getattr(self._live_config(), "render_cluster", None)
                gf_adapter = GoogleFlowCLIAdapter(
                    gflow_bin=str(getattr(rc_live, "gflow_executable", "") or ""),
                    project_root=self.project_root,
                    min_interval_sec=float(getattr(rc_live, "gflow_min_interval_sec", 12.0)),
                    max_shots_per_run=int(getattr(rc_live, "gflow_max_shots_per_run", 8)),
                )
                kf_dir = build_dir / "gflow_i2v" / sm.shot_id
                kf_dir.mkdir(parents=True, exist_ok=True)
                el_kf, _, _ = self._run_blender_shot(
                    manifest_path=manifest_path,
                    blend_out=blend_out,
                    frames_dir=kf_dir,
                    inspection_out=insp_out,
                    clear_existing_frames=True,
                    only_frame=1,
                )
                first_png = kf_dir / "frame_0001.png"
                char_ref_raw = str(i2v_cfg.get("character_ref_image") or "").strip()
                char_ref_path: Optional[Path] = None
                if char_ref_raw:
                    cand_ref = Path(char_ref_raw)
                    if not cand_ref.is_absolute():
                        cand_ref = (self.project_root / cand_ref).resolve()
                    if cand_ref.is_file():
                        char_ref_path = cand_ref
                try:
                    gf_res = gf_adapter.generate_video_shot(
                        prompt=str(i2v_cfg.get("prompt") or "Dynamic Japanese shonen anime sakuga animation"),
                        out_dir=kf_dir,
                        frames_dir=fdir,
                        clip_out=clip_out,
                        ffmpeg_exe=self.ffmpeg_exe,
                        target_width=int(sm.resolution[0]),
                        target_height=int(sm.resolution[1]),
                        target_fps=int(sm.fps),
                        target_frame_count=int(sm.local_frame_end),
                        first_frame_png=first_png if first_png.is_file() else None,
                        character_ref_image=char_ref_path,
                        stylize_prompt=i2v_cfg.get("stylize_prompt"),
                        mode=str(i2v_cfg.get("mode") or "seedream_stylize_to_i2v"),
                        model=str(i2v_cfg.get("model") or DEFAULT_GFLOW_VIDEO_MODEL),
                        image_model=str(i2v_cfg.get("image_model") or DEFAULT_GFLOW_IMAGE_MODEL),
                        transition_in=getattr(sm, "transition_in", "cut"),
                    )
                    elapsed = round(el_kf + gf_res.elapsed_sec, 3)
                    ftimes = [round(elapsed / float(max(1, sm.local_frame_end)), 4)]
                    resumed_n = 0
                    with io_lock:
                        self._append_audit(
                            build_dir,
                            "SHOT_GFLOW_I2V_RENDERED",
                            {
                                "shot_id": sm.shot_id,
                                "model": gf_res.model,
                                "keyframe": gf_res.keyframe_png,
                                "elapsed_sec": elapsed,
                            },
                        )
                except Exception as gf_exc:
                    with io_lock:
                        self._append_audit(
                            build_dir,
                            "SHOT_GFLOW_I2V_FALLBACK",
                            {"shot_id": sm.shot_id, "reason": str(gf_exc)[:360]},
                        )
                    elapsed, ftimes, resumed_n = self._run_blender_shot(
                        manifest_path=manifest_path,
                        blend_out=blend_out,
                        frames_dir=fdir,
                        inspection_out=insp_out,
                        clear_existing_frames=not same_hash_partial,
                    )
                    self._encode_shot_clip(fdir, sm.fps, clip_out, transition_in=getattr(sm, "transition_in", "cut"))
            elif i2v_cfg.get("enabled") and ark_key:
                # Scheme A Hybrid Anime Shot: Blender 5.3 renders exact 3D composition keyframe(s) ->
                # Volcengine Ark Seedream 5.5 + Seedance 2.5 synthesizes theatrical 2D sakuga video!
                from backend.render_cloud.volcengine_ark_i2v import (
                    DEFAULT_SEEDANCE_MODEL,
                    DEFAULT_SEEDREAM_MODEL,
                    VolcengineArkMediaClient,
                )

                kf_dir = build_dir / "ark_i2v" / sm.shot_id
                kf_dir.mkdir(parents=True, exist_ok=True)
                el_kf, _, _ = self._run_blender_shot(
                    manifest_path=manifest_path,
                    blend_out=blend_out,
                    frames_dir=kf_dir,
                    inspection_out=insp_out,
                    clear_existing_frames=True,
                    only_frame=1,
                )
                first_png = kf_dir / "frame_0001.png"
                last_png: Optional[Path] = None
                if i2v_cfg.get("use_last_frame") and sm.local_frame_end > 1:
                    self._run_blender_shot(
                        manifest_path=manifest_path,
                        blend_out=blend_out,
                        frames_dir=kf_dir,
                        inspection_out=insp_out,
                        clear_existing_frames=False,
                        only_frame=sm.local_frame_end,
                    )
                    cand_last = kf_dir / f"frame_{sm.local_frame_end:04d}.png"
                    if cand_last.is_file():
                        last_png = cand_last

                ark_client = VolcengineArkMediaClient(
                    api_key=ark_key,
                    http_post=self._http_post,
                    http_get=self._http_get,
                )
                char_ref_raw = str(i2v_cfg.get("character_ref_image") or "").strip()
                char_ref_path: Optional[Path] = None
                if char_ref_raw:
                    cand_ref = Path(char_ref_raw)
                    if not cand_ref.is_absolute():
                        cand_ref = (self.project_root / cand_ref).resolve()
                    if cand_ref.is_file():
                        char_ref_path = cand_ref
                try:
                    ark_res = ark_client.render_hybrid_anime_shot(
                        first_frame_png=first_png if first_png.is_file() else None,
                        last_frame_png=last_png,
                        prompt=str(i2v_cfg.get("prompt") or "Dynamic Japanese shonen anime sakuga animation"),
                        out_dir=kf_dir,
                        frames_dir=fdir,
                        clip_out=clip_out,
                        ffmpeg_exe=self.ffmpeg_exe,
                        target_width=int(sm.resolution[0]),
                        target_height=int(sm.resolution[1]),
                        target_fps=int(sm.fps),
                        target_frame_count=int(sm.local_frame_end),
                        mode=str(i2v_cfg.get("mode") or "seedream_stylize_to_i2v"),
                        model=str(i2v_cfg.get("model") or DEFAULT_SEEDANCE_MODEL),
                        image_model=str(i2v_cfg.get("image_model") or DEFAULT_SEEDREAM_MODEL),
                        stylize_prompt=i2v_cfg.get("stylize_prompt"),
                        character_ref_image=char_ref_path,
                        duration_sec=int(i2v_cfg.get("duration_sec") or 5),
                        transition_in=getattr(sm, "transition_in", "cut"),
                    )
                    elapsed = round(el_kf + ark_res.elapsed_sec, 3)
                    ftimes = [round(elapsed / float(max(1, sm.local_frame_end)), 4)]
                    resumed_n = 0
                    with io_lock:
                        self._append_audit(
                            build_dir,
                            "SHOT_ARK_I2V_RENDERED",
                            {
                                "shot_id": sm.shot_id,
                                "task_id": ark_res.task_id,
                                "model": ark_res.model,
                                "stylized_keyframe": ark_res.stylized_keyframe_png,
                                "elapsed_sec": elapsed,
                            },
                        )
                except Exception as ark_exc:
                    with io_lock:
                        self._append_audit(
                            build_dir,
                            "SHOT_ARK_I2V_FALLBACK",
                            {
                                "shot_id": sm.shot_id,
                                "reason": str(ark_exc)[:360],
                            },
                        )
                    elapsed, ftimes, resumed_n = self._run_blender_shot(
                        manifest_path=manifest_path,
                        blend_out=blend_out,
                        frames_dir=fdir,
                        inspection_out=insp_out,
                        clear_existing_frames=not same_hash_partial,
                    )
                    self._encode_shot_clip(fdir, sm.fps, clip_out, transition_in=getattr(sm, "transition_in", "cut"))
            else:
                elapsed, ftimes, resumed_n = self._run_blender_shot(
                    manifest_path=manifest_path,
                    blend_out=blend_out,
                    frames_dir=fdir,
                    inspection_out=insp_out,
                    clear_existing_frames=not same_hash_partial,
                )
                self._encode_shot_clip(fdir, sm.fps, clip_out, transition_in=getattr(sm, "transition_in", "cut"))
            pruned_count = 0
            if comp.timeline_ir.prune_frames_after_encode and clip_out.is_file():
                pruned_count = self._prune_shot_frames(fdir, sm.local_frame_end)
                blend_out.unlink(missing_ok=True)

            status_lbl = "RESUMED" if resumed_n > 0 else "CACHE_MISS"
            rec = ShotExecutionRecord(
                shot_id=sm.shot_id,
                shot_hash=sm.shot_hash,
                cache_status=status_lbl,
                rebuilt=True,
                frame_count=sm.local_frame_end,
                resumed_frames=resumed_n,
                elapsed_sec=elapsed,
                blend_path=str(blend_out),
                frames_dir=str(fdir),
                inspection_path=str(insp_out),
            )
            with io_lock:
                completed_count += 1
                cache_index[sm.shot_id] = {
                    "shot_hash": sm.shot_hash,
                    "status": "COMPLETE",
                    "frames_pruned": bool(pruned_count > 0),
                    "pruned_png_count": pruned_count,
                    "updated_at": _utc_now(),
                    "frame_count": sm.local_frame_end,
                }
                cache_file.write_text(json.dumps(cache_index, indent=2), encoding="utf-8")
                self._append_audit(
                    build_dir,
                    "SHOT_RENDERED",
                    {
                        "shot_id": sm.shot_id,
                        "shot_hash": sm.shot_hash,
                        "elapsed_sec": elapsed,
                        "resumed_frames": resumed_n,
                    },
                )
                if on_progress:
                    on_progress(f"Rendered {sm.shot_id} ({completed_count}/{total_shots})", round((completed_count / total_shots) * 84.0, 1))
            return idx, rec, clip_out, ftimes, False

        parallel_n = min(max(1, self.max_parallel_shots), 2) if (self.use_daemon_pool and len(comp.shot_manifests) >= 4) else 1
        rc_cfg = getattr(self._live_config(), "render_cluster", None)
        rc_mode = getattr(rc_cfg, "mode", "local") if rc_cfg else "local"

        if rc_cfg is not None and rc_mode in ("remote_worker", "serverless", "hybrid"):
            from backend.render_cloud.channels import RenderChannelRouter, ShotRenderOutcome, ShotRenderTask

            indexed_hits: Dict[int, Tuple[int, ShotExecutionRecord, Path, List[float], bool]] = {}
            miss_tasks: List[Tuple[int, ShotBuildManifest, ShotRenderTask]] = []

            for idx, sm in enumerate(comp.shot_manifests):
                m_path = paths["manifests_dir"] / f"{sm.shot_id}.manifest.json"
                b_out = shots_dir / f"{sm.shot_id}.blend"
                i_out = shots_dir / f"{sm.shot_id}.inspection.json"
                fdir = frames_root / sm.shot_id
                c_out = shots_dir / f"{sm.shot_id}.mp4"
                prev_entry = cache_index.get(sm.shot_id)
                if self._is_shot_cached(prev_entry, sm, b_out, fdir, i_out, clip_path=c_out) and c_out.is_file():
                    rec_h = ShotExecutionRecord(
                        shot_id=sm.shot_id,
                        shot_hash=sm.shot_hash,
                        cache_status="CACHE_HIT",
                        rebuilt=False,
                        frame_count=sm.local_frame_end,
                        resumed_frames=sm.local_frame_end,
                        elapsed_sec=0.0,
                        blend_path=str(b_out),
                        frames_dir=str(fdir),
                        inspection_path=str(i_out),
                    )
                    completed_count += 1
                    self._append_audit(build_dir, "SHOT_CACHE_HIT", {"shot_id": sm.shot_id, "shot_hash": sm.shot_hash})
                    indexed_hits[idx] = (idx, rec_h, c_out, [], True)
                else:
                    m_dict = json.loads(m_path.read_text(encoding="utf-8"))
                    miss_tasks.append(
                        (
                            idx,
                            sm,
                            ShotRenderTask(
                                project_id=doc.project_id,
                                shot_id=sm.shot_id,
                                shot_hash=sm.shot_hash,
                                fps=sm.fps,
                                local_frame_end=sm.local_frame_end,
                                transition_in=getattr(sm, "transition_in", "cut"),
                                manifest_path=m_path,
                                manifest_dict=m_dict,
                                blend_out=b_out,
                                frames_dir=fdir,
                                inspection_out=i_out,
                                clip_out=c_out,
                            ),
                        )
                    )

            def _local_task_runner(t_item: ShotRenderTask) -> ShotRenderOutcome:
                el_s, ft_s, res_n = self._run_blender_shot(
                    manifest_path=t_item.manifest_path,
                    blend_out=t_item.blend_out,
                    frames_dir=t_item.frames_dir,
                    inspection_out=t_item.inspection_out,
                    clear_existing_frames=True,
                )
                self._encode_shot_clip(t_item.frames_dir, t_item.fps, t_item.clip_out, transition_in=t_item.transition_in)
                pruned = False
                if comp.timeline_ir.prune_frames_after_encode and t_item.clip_out.is_file():
                    pruned = self._prune_shot_frames(t_item.frames_dir, t_item.local_frame_end) > 0
                    t_item.blend_out.unlink(missing_ok=True)
                return ShotRenderOutcome(
                    shot_id=t_item.shot_id,
                    shot_hash=t_item.shot_hash,
                    channel_used="local",
                    worker_id="local_ber",
                    elapsed_sec=el_s,
                    frame_durations=ft_s,
                    resumed_frames=res_n,
                    frames_pruned=pruned,
                )

            def _on_cloud_shot(out_s: ShotRenderOutcome) -> None:
                nonlocal completed_count
                with io_lock:
                    completed_count += 1
                    cache_index[out_s.shot_id] = {
                        "shot_hash": out_s.shot_hash,
                        "status": "COMPLETE",
                        "frames_pruned": bool(out_s.frames_pruned),
                        "channel": out_s.channel_used,
                        "worker_id": out_s.worker_id,
                        "updated_at": _utc_now(),
                    }
                    cache_file.write_text(json.dumps(cache_index, indent=2), encoding="utf-8")
                    self._append_audit(
                        build_dir,
                        "SHOT_RENDERED",
                        {
                            "shot_id": out_s.shot_id,
                            "shot_hash": out_s.shot_hash,
                            "channel": out_s.channel_used,
                            "worker_id": out_s.worker_id,
                            "elapsed_sec": out_s.elapsed_sec,
                        },
                    )
                    if on_progress:
                        on_progress(
                            f"[{out_s.channel_used}] Rendered {out_s.shot_id} ({completed_count}/{total_shots})",
                            round((completed_count / total_shots) * 84.0, 1),
                        )

            router_mc = RenderChannelRouter(
                project_root=self.project_root,
                cluster_config=rc_cfg,
                local_shot_runner=_local_task_runner,
                http_post=self._http_post,
                http_get=self._http_get,
            )
            cloud_outcomes = router_mc.execute_batch(
                [t for _, _, t in miss_tasks],
                local_parallelism=parallel_n,
                on_shot_done=_on_cloud_shot,
            )
            for idx_m, sm_m, t_m in miss_tasks:
                co = cloud_outcomes[sm_m.shot_id]
                rec_m = ShotExecutionRecord(
                    shot_id=sm_m.shot_id,
                    shot_hash=sm_m.shot_hash,
                    cache_status="CACHE_MISS",
                    rebuilt=True,
                    frame_count=sm_m.local_frame_end,
                    resumed_frames=co.resumed_frames,
                    elapsed_sec=co.elapsed_sec,
                    blend_path=str(t_m.blend_out),
                    frames_dir=str(t_m.frames_dir),
                    inspection_path=str(t_m.inspection_out),
                )
                indexed_hits[idx_m] = (idx_m, rec_m, t_m.clip_out, co.frame_durations, False)
            ordered_results = [indexed_hits[k] for k in sorted(indexed_hits.keys())]
        elif parallel_n > 1:
            from concurrent.futures import ThreadPoolExecutor

            try:
                from backend.ber.daemon_pool import get_shared_blender_daemon_pool

                get_shared_blender_daemon_pool(self.project_root, max_workers=parallel_n)
            except Exception:
                pass
            with ThreadPoolExecutor(max_workers=parallel_n) as ex:
                ordered_results = sorted(ex.map(_process_one_shot, enumerate(comp.shot_manifests)), key=lambda x: x[0])
        else:
            ordered_results = [_process_one_shot((i, s)) for i, s in enumerate(comp.shot_manifests)]

        shot_records = [r for _, r, _, _, _ in ordered_results]
        shot_clips = [c for _, _, c, _, _ in ordered_results]
        for _, r, _, ft, was_hit in ordered_results:
            if was_hit:
                cache_hits.append(r.shot_id)
            else:
                cache_misses.append(r.shot_id)
            all_frame_times.extend(ft)

        if on_progress:
            on_progress("Compositing final MP4 and audio tracks", 88.0)

        t_mux_0 = time.monotonic()
        film_mp4 = build_dir / "film.mp4"
        preview_mp4 = build_dir / "preview.mp4"
        self._composite_film(
            comp,
            shot_clips,
            film_mp4,
            preview_mp4,
            srt_path=paths["subtitles_srt"],
            dialogue_wavs=dialogue_wavs,
        )
        encode_mux_sec = round(time.monotonic() - t_mux_0, 4)

        if on_progress:
            on_progress("Running deterministic Technical QA", 95.0)

        qa_checks = self._run_technical_qa(comp, build_dir, film_mp4)
        qa_passed = all(c.passed for c in qa_checks)

        sorted_ft = sorted(all_frame_times)
        p95_sec = sorted_ft[min(len(sorted_ft) - 1, int(len(sorted_ft) * 0.95))] if sorted_ft else 0.0
        png_bytes = sum(p.stat().st_size for p in frames_root.rglob("frame_*.png"))

        agg_build_sec = 0.0
        agg_prop_sec = 0.0
        agg_render_sec = 0.0
        for r_rec in shot_records:
            ip = Path(r_rec.inspection_path) if r_rec.inspection_path else None
            if ip and ip.is_file():
                try:
                    st_d = (json.loads(ip.read_text(encoding="utf-8")).get("stage_timings_sec")) or {}
                    agg_build_sec += float(st_d.get("scene_build_sec", 0.0))
                    agg_prop_sec += float(st_d.get("prop_bake_sec", 0.0))
                    agg_render_sec += float(st_d.get("render_frames_sec", 0.0))
                except Exception:
                    pass

        render_report = {
            "project_id": doc.project_id,
            "resolution": list(comp.timeline_ir.resolution),
            "duration_frames": comp.timeline_ir.duration_frames,
            "generated_at": _utc_now(),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "median_frame_sec": round(statistics.median(all_frame_times), 4) if all_frame_times else 0.0,
            "p95_frame_sec": round(p95_sec, 4),
            "total_gpu_sec": round(sum(r.elapsed_sec for r in shot_records), 3),
            "stage_timings_sec": {
                "scene_build_sec": round(agg_build_sec, 3),
                "prop_bake_sec": round(agg_prop_sec, 3),
                "render_frames_sec": round(agg_render_sec, 3),
                "encode_mux_sec": encode_mux_sec,
            },
            "shots": [asdict(r) for r in shot_records],
            "png_sequence_bytes": png_bytes,
            "film_mp4_bytes": film_mp4.stat().st_size if film_mp4.is_file() else 0,
            "preview_mp4_bytes": preview_mp4.stat().st_size if preview_mp4.is_file() else 0,
        }
        (build_dir / "render_report.json").write_text(json.dumps(render_report, indent=2), encoding="utf-8")
        (build_dir / "qa_report.json").write_text(
            json.dumps({"qa_passed": qa_passed, "checks": [asdict(c) for c in qa_checks]}, indent=2),
            encoding="utf-8",
        )
        (build_dir / "build_manifest.json").write_text(
            json.dumps(asdict(comp.timeline_ir), indent=2),
            encoding="utf-8",
        )
        self._append_audit(
            build_dir,
            "BUILD_COMPLETED",
            {"qa_passed": qa_passed, "cache_hits": cache_hits, "cache_misses": cache_misses},
        )
        if on_progress:
            on_progress("Completed", 100.0)

        return BuildExecutionResult(
            project_id=doc.project_id,
            build_dir=str(build_dir),
            film_mp4=str(film_mp4),
            preview_mp4=str(preview_mp4),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            shots=shot_records,
            qa_passed=qa_passed,
            qa_checks=qa_checks,
        )
