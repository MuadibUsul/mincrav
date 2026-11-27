"""P0 Correctness Fixes: absolute causal poses, ROM safety net, honest visual critic, glass fracture & material foley."""

from __future__ import annotations

import wave
from pathlib import Path

from backend.agents.visual_critic import evaluate_and_optionally_repair_project, evaluate_shot_cinematography
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.motion.inertial_mixer import layer_explicit_kframes
from backend.motion.joint_limits import JOINT_ROM_LIMITS_DEG, apply_joint_limits, soft_limit
from backend.motion.organic_synthesizer import synthesize_organic_clip_curves
from backend.physics.impact_materials import SHATTER_SPEED_M_S, resolve_impact_sfx, should_shatter
from backend.vsdl.models import load_vsdl_file

DEMO = PROJECT_ROOT / "examples" / "causality-contrast-demo" / "scene.vsdl.yaml"
ARDONIA = PROJECT_ROOT / "examples" / "songs-of-war-ardonia-dawn" / "scene.vsdl.yaml"


def _compile(path: Path):
    return SceneCompiler(PROJECT_ROOT).compile(load_vsdl_file(path))


def test_absolute_causal_roof_block_never_hyperextends_shoulder() -> None:
    """Regression for the verified bug: roof-block arm pitch was SUMMED onto the clip (peak 162.9 deg)."""
    out = _compile(DEMO)
    sm = out.shot_manifests[1]
    champ = next(c for c in sm.characters if c["instance_id"] == "stoic_champion")
    assert {k.get("blend") for k in champ["keyframes"]} == {"absolute"}

    rot = synthesize_organic_clip_curves("shield_block_impact", sm.local_frame_end)
    layer_explicit_kframes(rot, {}, {}, champ["keyframes"], sm.local_frame_end, champ.get("polish"))
    arm = rot["arm_l"][0]
    assert max(arm) <= 150.0, f"shoulder pitch {max(arm):.1f} deg exceeds anatomical comfort"

    # At the peak brace key the pose must equal the authored target (replace, not add).
    peak_kf = max((k for k in champ["keyframes"] if k["bone"] == "arm_l"), key=lambda k: k["rot_deg"][0])
    assert abs(arm[int(peak_kf["local_frame"]) - 1] - peak_kf["rot_deg"][0]) < 0.5


def test_additive_keyframes_keep_legacy_semantics_and_absolute_ramps_back() -> None:
    n = 40
    base = {"arm_r": {0: [20.0] * n}}
    layer_explicit_kframes(base, {}, {}, [{"local_frame": 20, "bone": "arm_r", "rot_deg": [10.0, 0.0, 0.0], "interp": "bezier"}], n)
    assert abs(base["arm_r"][0][39] - 30.0) < 1e-6  # additive offset held to shot end (legacy behaviour)

    absd = {"arm_r": {0: [20.0] * n}}
    kfs = [{"local_frame": 18, "bone": "arm_r", "rot_deg": [90.0, 0.0, 0.0], "interp": "bezier", "blend": "absolute"},
           {"local_frame": 22, "bone": "arm_r", "rot_deg": [90.0, 0.0, 0.0], "interp": "bezier", "blend": "absolute"}]
    layer_explicit_kframes(absd, {}, {}, kfs, n)
    a = absd["arm_r"][0]
    assert abs(a[19] - 90.0) < 1e-6           # replaced inside span
    assert abs(a[2] - 20.0) < 1e-6 and abs(a[38] - 20.0) < 1e-6  # clip pose restored outside ramp


def test_joint_limit_soft_clamp_is_identity_for_legit_poses() -> None:
    lo, hi = JOINT_ROM_LIMITS_DEG[("arm_l", 0)]
    assert soft_limit(142.0, lo, hi) == 142.0      # heavy_overhead_strike apex untouched
    assert hi - 1.0 < soft_limit(400.0, lo, hi) < hi
    rot = {"arm_l": {0: [100.0, 200.0, 210.0]}}
    st = apply_joint_limits(rot)
    assert st["arm_l.0"]["over_frames"] == 2 and st["arm_l.0"]["raw_max"] == 210.0
    assert max(rot["arm_l"][0]) < hi


def test_visual_critic_never_silently_passes_undecodable_frames(tmp_path: Path) -> None:
    doc = load_vsdl_file(DEMO)
    bad_dir = tmp_path / "frames" / doc.shots[0].id
    bad_dir.mkdir(parents=True)
    (bad_dir / "frame_0001.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 400)  # valid magic, corrupt body

    rep = evaluate_and_optionally_repair_project(doc, tmp_path, auto_repair=False)
    assert rep.unverified_shots == [doc.shots[0].id]
    assert rep.all_passed is False
    s0, s1 = rep.shots
    assert s0.unverified and not s0.luminance_verified
    assert any("NOT verified" in i for i in s0.issues)
    assert rep.average_score == s1.total_score  # unverified shot excluded from the average


def test_visual_critic_penalizes_over_rom_pose_telemetry() -> None:
    shot = load_vsdl_file(DEMO).shots[1]
    clean = evaluate_shot_cinematography(shot, {"actor_pose": {"stoic_champion": {"arm_l.0": {"raw_max": 120.0, "raw_min": 10.0, "over_frames": 0, "limit_max": 170.0, "limit_min": -80.0}}}})
    bad = evaluate_shot_cinematography(shot, {"actor_pose": {"stoic_champion": {"arm_l.0": {"raw_max": 205.0, "raw_min": 10.0, "over_frames": 9, "limit_max": 170.0, "limit_min": -80.0}}}})
    assert bad.total_score < clean.total_score
    assert any("anatomical range" in i for i in bad.issues)


def test_glass_bottle_shatters_on_armor_with_material_correct_foley() -> None:
    assert should_shatter(True, SHATTER_SPEED_M_S + 0.1) and not should_shatter(True, SHATTER_SPEED_M_S - 0.5)
    assert not should_shatter(False, 50.0)

    out = _compile(DEMO)
    sm = out.shot_manifests[0]
    proj = sm.projectiles[0]
    assert proj["impact_speed_m_s"] >= SHATTER_SPEED_M_S and proj["shatter_at_impact"] is True
    assert any(v["kind"] == "glass_shards" and v["local_frame"] == proj["impact_frame"] for v in sm.vfx_events)
    hit_sfx = [e for e in sm.events if e.get("kind") == "sfx" and e["local_range"][0] == proj["impact_frame"]]
    assert [e["target"] for e in hit_sfx] == ["glass_shatter.wav"]

    for name in ("glass_shatter.wav", "arrow_thunk_wood.wav"):
        p = PROJECT_ROOT / "assets" / "sfx" / name
        with wave.open(str(p)) as wf:
            assert (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) == (48000, 2, 2)
            assert wf.getnframes() > 48000 * 0.3


def test_arrow_into_shield_uses_wood_thunk_not_sword_clash() -> None:
    out = _compile(ARDONIA)
    sm = next(s for s in out.shot_manifests if s.shot_id == "shot_004_bow_ballistic")
    f_hit = sm.projectiles[0]["impact_frame"]
    targets = [e["target"] for e in sm.events if e.get("kind") == "sfx" and e["local_range"][0] == f_hit]
    assert "arrow_thunk_wood.wav" in targets and "sword_clash_sparks.wav" not in targets
    assert resolve_impact_sfx("heavy_2h", "shield")["target"] == "sword_clash_sparks.wav"
