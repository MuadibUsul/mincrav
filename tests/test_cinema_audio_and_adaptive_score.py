"""Comprehensive Tests for Cinema Audio, Multi-Character Neural Voice, 3D Spatial Foley, Reverb & Adaptive Score."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import yaml

from backend.audio import (
    AdaptiveStemComposer,
    AudioClipPlacement,
    BGMRegion,
    SilenceDropInterval,
    StreamingPCMAudioBus,
    VoiceCastingDirector,
    align_vsdl_shots_to_dialogue,
    build_acoustic_ir,
    compute_camera_relative_spatial,
    infer_acoustic_space,
    infer_score_theme,
    measure_integrated_lufs,
    resolve_voice_profile,
    solve_shot_auto_foley,
)
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.vsdl.models import VSDLDocument


def test_voice_casting_profiles_and_knight_helmet_dsp(tmp_path: Path) -> None:
    p_nar = resolve_voice_profile("旁白")
    p_kni = resolve_voice_profile("黑铁守誓者", asset_id="iron_knight_006")
    p_fem = resolve_voice_profile("精灵游侠", asset_id="girl_ranger_002")
    p_exp = resolve_voice_profile("少年探险家", asset_id="boy_explorer_001")

    assert len({p_nar.profile_id, p_kni.profile_id, p_fem.profile_id, p_exp.profile_id}) == 4
    assert p_kni.dsp_effect == "helmet_metallic_box"
    assert p_fem.edge_voice == "zh-CN-XiaoxiaoNeural"

    director = VoiceCastingDirector(project_root=PROJECT_ROOT, cache_dir=tmp_path / "tts_cache")
    k_wav, prof_k, dur_k = director.synthesize_line(
        "只要这座要塞仍在，黑夜就休想越过城门半步。",
        speaker="黑铁守誓者",
        out_wav=tmp_path / "knight.wav",
        emotion="determined",
        asset_id="iron_knight_006",
        force_offline=True,
    )
    r_wav, prof_r, dur_r = director.synthesize_line(
        "前方林间有异动，跟紧我！",
        speaker="游侠",
        out_wav=tmp_path / "ranger.wav",
        emotion="cautious",
        asset_id="girl_ranger_002",
        force_offline=True,
    )
    assert k_wav.is_file() and r_wav.is_file()
    assert dur_k > 1.2 and dur_r > 0.8
    assert prof_k.profile_id == "knight_vanguard" and prof_r.profile_id == "ranger_female"
    # Verify cached hit returns identical duration
    _, _, dur_k2 = director.synthesize_line(
        "只要这座要塞仍在，黑夜就休想越过城门半步。",
        speaker="黑铁守誓者",
        out_wav=tmp_path / "knight_cached.wav",
        emotion="determined",
        asset_id="iron_knight_006",
        force_offline=True,
    )
    assert abs(dur_k - dur_k2) < 1e-4


def test_elastic_dialogue_timing_expands_short_shot_contiguously(tmp_path: Path) -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "examples" / "iron-vanguard" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
    # Shrink shot_001 artificially to 20 frames (0.83s) with a long spoken line -> must auto-expand!
    raw["shots"][0]["range"] = [0, 20]
    raw["shots"][0]["characters"][0]["actions"][0]["range"] = [0, 20]
    raw["shots"][0]["characters"][0]["keyframes"] = [{"frame": 1, "bone": "head", "rot_deg": [0.0, 0.0, 0.0], "interp": "bezier"}]
    raw["shots"][0]["dialogue"]["text"] = "只要这座古老的黑铁要塞仍然屹立在群山之间，漫漫长夜就休想越过城门半步！"
    raw["shots"][1]["range"] = [20, 60]
    raw["film"]["duration_frames"] = 60

    doc = VSDLDocument.model_validate(raw)
    director = VoiceCastingDirector(project_root=PROJECT_ROOT, cache_dir=tmp_path / "tts_align")
    aligned = align_vsdl_shots_to_dialogue(doc, director, force_offline=True)

    s0_start, s0_end = aligned.shots[0].range
    s1_start, s1_end = aligned.shots[1].range
    assert s0_start == 0
    assert (s0_end - s0_start) > 60  # Expanded well beyond 20 frames to fit spoken line + breath!
    assert s1_start == s0_end
    assert aligned.film.duration_frames == s1_end


def test_3d_spatial_pan_auto_foley_and_reverb_ir() -> None:
    cam_pos = (0.0, -5.0, 1.5)
    cam_look = (0.0, 2.0, 1.5)
    pan_l, g_near, lp_near = compute_camera_relative_spatial((-2.5, -1.0, 1.0), cam_pos, cam_look)
    pan_r, g_far, lp_far = compute_camera_relative_spatial((3.2, 12.0, 1.0), cam_pos, cam_look)
    assert pan_l < -0.25
    assert pan_r > 0.12
    assert g_near > g_far
    assert lp_near is None and (lp_far is not None and lp_far < 12000.0)

    ir_l, ir_r, wet = build_acoustic_ir("stone_dungeon", sr=48000)
    assert len(ir_l) > 48000 and wet > 0.20
    # Decorrelated stereo IR ensures realistic spatial width
    assert not np.allclose(ir_l[:4000], ir_r[:4000])

    raw = yaml.safe_load((PROJECT_ROOT / "examples" / "iron-vanguard" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
    comp = SceneCompiler(PROJECT_ROOT).compile(VSDLDocument.model_validate(raw))
    foley_s2 = solve_shot_auto_foley(comp.shot_manifests[1], PROJECT_ROOT / "assets" / "sfx", fps=24, shot_global_start_frame=56)
    wav_names = {f["wav_path"].name for f in foley_s2}
    assert "greatsword_whoosh_metal.wav" in wav_names
    assert "shield_brace_thud.wav" in wav_names


def test_4stem_adaptive_score_silence_drop_and_minus_14_lufs_mastering(tmp_path: Path) -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "examples" / "iron-vanguard" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
    comp = SceneCompiler(PROJECT_ROOT).compile(VSDLDocument.model_validate(raw))

    theme = infer_score_theme(comp.timeline_ir.title, explicit_theme="auto")
    assert theme == "epic_vanguard"

    composer = AdaptiveStemComposer(PROJECT_ROOT)
    assert composer.has_theme_stems("epic_vanguard")
    stems, drops, accents = composer.build_adaptive_score_plan(comp.shot_manifests, fps=24, base_bgm_volume=0.25, theme_id=theme)
    assert len(stems) >= 6
    assert len(drops) >= 1
    assert len(accents) >= 1 and accents[0]["wav_path"].name == "impact_braaam_hit.wav"

    out_wav = tmp_path / "master_14lufs.wav"
    bus = StreamingPCMAudioBus(chunk_duration_sec=2.0)  # Force multi-chunk Overlap-Add boundary verification!
    bus.render_master_wav(
        output_wav=out_wav,
        total_duration_sec=4.0,
        placements=[
            AudioClipPlacement(
                wav_path=accents[0]["wav_path"],
                start_sec=accents[0]["start_sec"],
                volume=accents[0]["volume"],
                reverb_send=0.25,
            )
        ],
        bgm_regions=[
            BGMRegion(
                wav_path=s["wav_path"],
                start_sec=s["start_sec"],
                end_sec=s["end_sec"],
                volume=s["volume"],
                fade_sec=s["fade_sec"],
                phase_locked=True,
            )
            for s in stems
        ],
        silence_drops=drops,
        reverb_preset=infer_acoustic_space("fortress_gate_011").preset_id,
        target_lufs=-14.0,
    )
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 48000
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    l_ch, r_ch = pcm[0::2], pcm[1::2]
    measured = measure_integrated_lufs([(l_ch, r_ch)])
    assert -15.5 <= measured <= -12.5, f"Expected ~-14 LUFS, got {measured:.2f} LUFS"
    assert float(np.max(np.abs(pcm))) <= 0.91  # Strictly bounded by -1.0 dBTP soft-knee limiter!
