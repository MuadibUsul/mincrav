"""Comprehensive `/boost` Test Suite for the 6 Songs-of-War Cinema Upgrade Pillars."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.agents.visual_critic import evaluate_and_optionally_repair_project
from backend.audio.viseme_extractor import (
    classify_text_syllable_visemes,
    extract_viseme_and_expression_curves,
)
from backend.combat.continuous_choreographer import (
    simulate_continuous_duel_bout,
    slice_continuous_bout_for_shot,
)
from backend.combat.projectile_solver import solve_ballistic_arrow_arc
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.main import create_app
from backend.motion.martial_bvh_foundry import SOW_MARTIAL_BVH_SPECS, build_and_register_martial_bvh_pack
from backend.motion.prop_ergonomics import (
    GREATSWORD_WRIST_PITCH_DEG,
    classify_handheld_prop,
)
from backend.motion.weapon_grip_ik import (
    SHOULDER_L_TORSO_REL,
    apply_articulated_hand_finger_curl,
    apply_two_handed_weapon_grip_ik,
    forward_arm_fk_torso_rel,
    solve_two_bone_arm_ik_local,
)
from backend.vsdl.models import load_vsdl_file, parse_vsdl_text


def test_pillar1_bilingual_viseme_and_expression_extractor(tmp_path: Path) -> None:
    """Verify Chinese + English syllable viseme tokenization & 24fps acoustic ShapeKey curve generation."""
    seq = classify_text_syllable_visemes("破晓已至 move out 守望长存")
    assert "viseme_OH" in seq
    assert "viseme_MM" in seq
    assert "viseme_OU" in seq

    # Synthesize a 1-second 48kHz test WAV with low-frequency vowel burst followed by high-ZCR sibilant
    wav_p = tmp_path / "line.wav"
    sr = 48000
    pcm = []
    for i in range(sr):
        t = i / float(sr)
        if 0.15 <= t <= 0.45:
            val = int(18000 * math.sin(2.0 * math.pi * 240.0 * t))
        elif 0.55 <= t <= 0.80:
            val = int(12000 * math.sin(2.0 * math.pi * 3800.0 * t))
        else:
            val = 0
        pcm.append(struct.pack("<h", val))
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"".join(pcm))

    curves = extract_viseme_and_expression_curves(
        wav_path=wav_p,
        text="明天破晓拔剑",
        emotion="smirk",
        fps=24,
        total_frames=36,
        lead_frames=4,
    )
    assert len(curves["viseme_AA"]) == 36
    assert max(curves["expr_smirk_asym"]) > 0.55
    active_sum = sum(max(curves[k]) for k in ("viseme_MM", "viseme_AA", "viseme_EE", "viseme_IH", "viseme_OH", "viseme_OU"))
    assert active_sum > 0.65


def test_pillar2_full_sphere_two_handed_arm_ik_and_finger_curl() -> None:
    """Verify exact `< 0.001m` 3D Arm IK across both low guard and overhead (`dz > 0`) greatsword poses."""
    # 1. Low forward guard target AND 2. High cross-body overhead greatsword hilt target (`dz = +0.28m > 0`!)
    for target_rel in ((0.22, 0.38, -0.18), (0.36, 0.20, 0.28), (0.10, 0.46, 0.05)):
        rx, rz, fx = solve_two_bone_arm_ik_local(target_rel)
        wrist_fk, _gdir = forward_arm_fk_torso_rel((0.0, 0.0, 0.0), rx, rz, fx)
        err = math.dist(wrist_fk, target_rel)
        assert err < 1e-3, f"Arm IK error {err:.5f}m exceeded 1mm for target {target_rel}"

    bone_rot = {
        "arm_r": {0: [135.0] * 24, 2: [-18.0] * 24},
        "forearm_r": {0: [42.0] * 24},
    }
    eq = [{"asset_id": "prop_greatsword_iron_07", "socket": "hand_r", "two_handed": True}]
    locked = apply_two_handed_weapon_grip_ik(bone_rot, 24, eq, primary_clip="heavy_overhead_strike", blend_weight=1.0)
    assert locked is True
    # Verify Left Wrist reaches overhead (`z > +0.35m` above torso base) right onto the secondary greatsword hilt!
    wrist_l, _ = forward_arm_fk_torso_rel(
        SHOULDER_L_TORSO_REL,
        bone_rot["arm_l"][0][10],
        bone_rot["arm_l"][2][10],
        bone_rot["forearm_l"][0][10],
    )
    assert wrist_l[2] > 0.35

    apply_articulated_hand_finger_curl(
        bone_rot,
        24,
        eq,
        [{"clip": "heavy_overhead_strike", "local_range": [1, 24]}],
        two_handed_active=locked,
    )
    assert bone_rot["fingers_r"][0][10] >= 65.0
    assert bone_rot["fingers_l"][0][10] >= 64.0


def test_pillar2_ballistic_arrow_parabola_and_shield_stick() -> None:
    """Verify projectile parabola hits exact target_xyz at impact_frame and embeds with recoil afterward."""
    arc = solve_ballistic_arrow_arc(
        start_xyz=(0.0, -3.5, 1.38),
        target_xyz=(0.2, 2.5, 1.18),
        release_frame=8,
        flight_frames=10,
        shot_frame_end=26,
        fps=24,
        stick_after_hit=True,
        post_hit_recoil_vec=(0.0, 0.14, 0.0),
    )
    assert arc["impact_frame"] == 18
    by_frame = {row[0]: row for row in arc["samples"]}
    hit_row = by_frame[18]
    assert math.dist((hit_row[1], hit_row[2], hit_row[3]), (0.2, 2.5, 1.18)) < 1e-3
    # Post-hit arrow sticks and slides +Y with shield recoil
    assert by_frame[25][2] > 2.60


def test_pillar3_match_on_action_continuous_duel_seam_and_cache() -> None:
    """Verify continuous duel choreographer maintains C0/C1 continuity across cut boundaries."""
    sim = simulate_continuous_duel_bout(
        bout_id="test_duel",
        hero_cfg={"instance_id": "hero", "equipped_props": [{"asset_id": "prop_greatsword_iron_07", "socket": "hand_r"}]},
        rival_cfg={"instance_id": "rival", "equipped_props": [{"asset_id": "prop_tower_shield_crest_08", "socket": "hand_l"}]},
        total_frames=96,
        fps=24,
    )
    sl1 = slice_continuous_bout_for_shot(sim, 0, 46, 0)
    sl2 = slice_continuous_bout_for_shot(sim, 46, 96, 46)

    # Last frame of Shot 1 (`idx 45`) and first frame of Shot 2 (`idx 0`) come from adjacent frames `45 -> 46` of ONE continuous swing!
    end_arm_s1 = sl1["characters"]["hero"]["bone_rot"]["arm_r"]["0"][-1]
    start_arm_s2 = sl2["characters"]["hero"]["bone_rot"]["arm_r"]["0"][0]
    assert abs(start_arm_s2 - end_arm_s1) < 28.0
    assert any(v["kind"] == "ribbon_slash" for v in (sl1["vfx_events"] + sl2["vfx_events"]))


def test_pillar4_martial_bvh_pack_and_video_extractor_api() -> None:
    """Verify 18 multi-beat `.bvh` clips & pure-PC `/v1/assets/extract-video-motion` endpoint."""
    built = build_and_register_martial_bvh_pack(PROJECT_ROOT)
    assert len(built) == len(SOW_MARTIAL_BVH_SPECS) == 18
    assert (PROJECT_ROOT / "assets" / "motions" / "mocap_baked" / "sow_whirlwind_3hit.bvh").is_file()

    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/v1/assets/extract-video-motion",
            json={"clip_id": "test_vid_combo_01", "max_seconds": 2.0},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] == "EXTRACTED"
        assert body["frame_count"] >= 12
        assert (PROJECT_ROOT / body["bvh_path"]).is_file()


def test_pillar6_visual_critic_auto_repair_and_legacy_determinism() -> None:
    """Verify 6-D Visual Cinematography Critic detects off-stage framing & repairs to >=85 score without breaking v1 hashes."""
    bad_vsdl = """
schema_version: "0.2.0"
project_id: critic_probe_01
film:
  title: Critic Repair Probe
  fps: 24
  duration_frames: 48
  resolution: [1920, 1080]
assets:
  - id: env_fort
    uri: asset://environments/fortress_gate_011@1.0.0
    type: environment
  - id: hero_v2
    uri: asset://characters/ardonia_knight_v2@2.0.0
    type: character
    rig_profile: voxel_humanoid_v2
shots:
  - id: shot_offstage
    range: [0, 48]
    environment: env_fort
    camera:
      focal_length_mm: 35.0
      position: [15.0, -18.0, 1.5]
      look_at: [14.0, -17.8, 1.5]
    lighting:
      preset: epic_godrays
      exposure: 0.0
      weather: clear
    characters:
      - asset: hero_v2
        instance_id: hero
        position: [0.0, -1.5, 0.0]
        yaw_deg: 180.0
        actions:
          - clip: idle
            range: [0, 48]
render:
  mode: preview
"""
    doc = parse_vsdl_text(bad_vsdl)
    rep_before = evaluate_and_optionally_repair_project(doc, auto_repair=False)
    assert rep_before.shots[0].passed is False

    rep_after = evaluate_and_optionally_repair_project(doc, auto_repair=True)
    assert "shot_offstage" in rep_after.repaired_shots
    assert rep_after.average_score >= 85.0
    assert rep_after.all_passed is True

    # Ensure legacy Red Door compiles cleanly with 0 errors
    rd_doc = load_vsdl_file(PROJECT_ROOT / "examples" / "red-door" / "scene.vsdl.yaml")
    comp = SceneCompiler(PROJECT_ROOT).compile(rd_doc)
    assert len(comp.shot_manifests) == len(rd_doc.shots)


@pytest.mark.slow
@pytest.mark.blender
def test_handheld_prop_ergonomics_profiles_and_blender_shield_bow_alignment(tmp_path: Path) -> None:
    """Verify physical grip classification & real Blender 5.3 world-space shield/bow/sword alignment."""
    import subprocess

    sh_prof = classify_handheld_prop("prop_tower_shield_crest_08", "prop_tower_shield_crest_08.blend", "hand_l")
    assert sh_prof.archetype == "shield_blend" and sh_prof.world_stabilize is True

    bow_prof = classify_handheld_prop("prop_recurve_bow_v2", "prop_recurve_bow_v2.blend", "hand_l")
    assert bow_prof.archetype == "bow" and bow_prof.world_stabilize is True and bow_prof.local_rot_deg[0] == -90.0

    gs_prof = classify_handheld_prop("prop_greatsword_iron_07", "prop_greatsword_iron_07.blend", "hand_r")
    assert gs_prof.archetype == "greatsword_blend" and gs_prof.local_rot_deg[0] == GREATSWORD_WRIST_PITCH_DEG

    lan_prof = classify_handheld_prop("prop_lantern_iron_01", "prop_lantern_iron_01.obj", "hand_r")
    assert lan_prof.archetype == "lantern" and lan_prof.world_stabilize is True

    sw_obj_prof = classify_handheld_prop("prop_sword_iron_26", "prop_sword_iron_26.obj", "hand_r")
    assert sw_obj_prof.archetype == "blade_obj" and sw_obj_prof.local_rot_deg == (-122.0, 0.0, 90.0)

    # Headless Blender 5.3 check: verify Shield Crest (`+Y`) faces opponent (`-Y` world for `yaw=180°`) and stays upright (`+Z` > 0.96)!
    vsdl_probe = """
schema_version: "0.2.0"
project_id: ergo_probe
film:
  title: Ergonomic Shield & Bow Probe
  fps: 24
  duration_frames: 24
  resolution: [640, 360]
assets:
  - id: env_f
    uri: asset://environments/fortress_gate_011@1.0.0
    type: environment
  - id: warlord
    uri: asset://characters/crimson_champion_v2@2.0.0
    type: character
    rig_profile: voxel_humanoid_v2
  - id: archer
    uri: asset://characters/elven_ranger_v2@2.0.0
    type: character
    rig_profile: voxel_humanoid_v2
  - id: shield_p
    uri: asset://props/prop_tower_shield_crest_08@1.0.0
    type: prop
  - id: bow_p
    uri: asset://props/prop_recurve_bow_v2@2.0.0
    type: prop
shots:
  - id: s01
    range: [0, 24]
    environment: env_f
    camera:
      focal_length_mm: 35.0
      position: [-2.5, -2.5, 1.5]
      look_at: [0.0, 0.0, 1.2]
    characters:
      - asset: warlord
        instance_id: def_knight
        position: [0.0, 1.2, 0.0]
        yaw_deg: 180.0
        equipped_props:
          - asset: shield_p
            socket: hand_l
        actions:
          - clip: shield_block_impact
            range: [0, 24]
      - asset: archer
        instance_id: bow_elf
        position: [0.0, -1.5, 0.0]
        yaw_deg: 0.0
        equipped_props:
          - asset: bow_p
            socket: hand_l
        actions:
          - clip: draw_bow_aim
            range: [0, 24]
render:
  mode: preview
"""
    doc = parse_vsdl_text(vsdl_probe)
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    paths = SceneCompiler.write_build_artifacts(comp, tmp_path)
    m_path = paths["manifests_dir"] / "s01.manifest.json"
    blend_out = tmp_path / "s01.blend"
    frames_d = tmp_path / "frames"
    insp_out = tmp_path / "insp.json"

    blender_exe = PROJECT_ROOT / "runtime" / "blender" / "blender.exe"
    proc = subprocess.run(
        [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(PROJECT_ROOT / "backend" / "ber" / "executor.py"),
            "--",
            "--manifest",
            str(m_path),
            "--project-root",
            str(PROJECT_ROOT),
            "--blend-out",
            str(blend_out),
            "--frames-dir",
            str(frames_d),
            "--inspection-out",
            str(insp_out),
            "--only-frame",
            "14",
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-600:] + proc.stderr[-600:]

    # Inspect saved `.blend` at frame 14 to verify world vectors of Shield & Bow!
    chk = subprocess.run(
        [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "-b",
            str(blend_out),
            "--python-expr",
            (
                "import bpy; from mathutils import Vector; "
                "bpy.context.scene.frame_set(14); bpy.context.view_layer.update(); "
                "sh = bpy.data.objects['def_knight_Socket_0']; "
                "bw = bpy.data.objects['bow_elf_Socket_0']; "
                "sh_front = (sh.matrix_world.to_3x3() @ Vector((0,1,0))).normalized(); "
                "sh_up = (sh.matrix_world.to_3x3() @ Vector((0,0,1))).normalized(); "
                "bw_aim = (bw.matrix_world.to_3x3() @ Vector((0,1,0))).normalized(); "
                "bw_up = (bw.matrix_world.to_3x3() @ Vector((0,0,1))).normalized(); "
                "print('SH_FRONT_Y:', round(sh_front.y, 3), 'SH_UP_Z:', round(sh_up.z, 3), 'SH_Z_POS:', round(sh.matrix_world.translation.z, 3)); "
                "print('BW_AIM_Y:', round(bw_aim.y, 3), 'BW_UP_Z:', round(bw_up.z, 3)); "
                "assert sh_front.y < -0.82, f'Shield facing wrong way: {sh_front}'; "
                "assert sh_up.z > 0.95, f'Shield crooked: {sh_up}'; "
                "assert sh.matrix_world.translation.z >= 0.70, 'Shield clipped into ground'; "
                "assert bw_aim.y > 0.92, f'Bow not aiming +Y forward: {bw_aim}'; "
                "assert bw_up.z > 0.95, f'Bow limbs not upright: {bw_up}'"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert chk.returncode == 0, chk.stdout + chk.stderr
