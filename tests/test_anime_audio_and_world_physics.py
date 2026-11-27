"""End-to-End Verification Suite for 3D Spatial Soundstage, Anime Seiyuu Audio & 3D World Physics Rules.

Covers all 4 approved infrastructure pillars:
1. 3D Object-Based Spatial Soundstage (`spatial_soundstage.py` + `pcm_bus.py`):
   - 4-factor physical distance law (gain, proximity boost/HPF, fog HF absorption, dynamic D/R reverb & early taps),
   - Woodworth Binaural ITD + constant-power ILD, cardioid vocal directivity, dynamic `door_open` portal occlusion,
   - Mid/Side vocal spectral unmasking & dramatic Silence Drops on `StreamingPCMAudioBus`.
2. Shonen Anime Seiyuu Emotional Acting (`seiyuu_performance.py` + `elevenlabs_studio.py`):
   - `eleven_v3` intra-line performance tag compilation (`[tense] -> [shouting]`, `[coldly] -> [whispers]`),
   - Clean subtitle tag stripping (`strip_seiyuu_tags_for_subtitles`),
   - Acoustic prosody -> 3D `pupil_tremor`, `torso_breath_deg`, and facial `expression_boosts`.
3. Multi-Layer Anime Sound Bus (`anime_sound_bus.py`):
   - 4-layer combat impact synthesizer (`whoosh` + `Hit-Stop vacuum` + `material transient` + `impulse sub-bass`),
   - 3-tier Poisson 3D spatial living soundscape + pre-climax Silence Drops & Taiko/Braaam stingers.
4. 3D World Proportions, Exact `anchors.grip`, Chin-Teeth Containment & Optical Perspective (`prop_normalizer.py`,
   `prop_ergonomics.py`, `world_rules_solver.py`, `interpenetration_qa.py`, and Blender 5.3 scene inspection!).
"""

from __future__ import annotations

import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict

import httpx
import numpy as np

from backend.audio import (
    AudioClipPlacement,
    BGMRegion,
    ElevenLabsAudioStudio,
    SilenceDropInterval,
    StreamingPCMAudioBus,
    build_3tier_spatial_soundscape,
    build_character_mouth_trajectory,
    compile_seiyuu_emotional_script,
    compute_3d_acoustic_frame,
    extract_prosody_acting_curves,
    measure_integrated_lufs,
    plan_anime_silence_drops_and_stingers,
    strip_seiyuu_tags_for_subtitles,
    synthesize_4layer_combat_impact_wav,
)
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.motion.prop_ergonomics import classify_handheld_prop, compute_grip_aligned_socket_offset
from backend.physics.interpenetration_qa import evaluate_scene_interpenetration
from backend.physics.world_rules_solver import (
    enforce_optical_perspective_guard,
    solve_gaze_and_facial_readability,
    solve_swept_capsule_separation,
)
from backend.vsdl.models import parse_vsdl_text
from backend.world.prop_normalizer import validate_handheld_prop_proportions


def _write_test_tone_wav(path: Path, freq_hz: float = 220.0, dur_sec: float = 1.2, sr: int = 24000) -> Path:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Voiced harmonic signal with rising pitch & dynamic burst in second half
    env = np.where(t < dur_sec * 0.45, 0.25, 0.92) * np.sin(np.pi * (t / dur_sec)) ** 0.25
    sig = env * (0.6 * np.sin(2.0 * np.pi * freq_hz * t) + 0.3 * np.sin(4.0 * np.pi * freq_hz * t))
    pcm = np.clip(sig * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_1_spatial_soundstage_distance_itd_directivity_and_door_occlusion(tmp_path: Path) -> None:
    # Close-up speaker (`1.3m` front) vs Far-field fog speaker (`11.8m` away)
    f_close = compute_3d_acoustic_frame(
        time_sec=0.0,
        source_pos=(0.0, -2.2, 1.48),
        cam_pos=(0.0, -3.5, 1.50),
        cam_look_at=(0.0, -2.2, 1.48),
        source_forward=(0.0, -1.0, 0.0),  # Facing straight toward camera (`-Y`)
        is_dialogue=True,
        weather="fog",
    )
    f_far = compute_3d_acoustic_frame(
        time_sec=0.0,
        source_pos=(0.0, 8.3, 1.48),
        cam_pos=(0.0, -3.5, 1.50),
        cam_look_at=(0.0, 2.0, 1.48),
        source_forward=(0.0, -1.0, 0.0),
        is_dialogue=True,
        weather="fog",
    )
    assert f_close.direct_gain > 0.95
    assert f_far.direct_gain < 0.34
    assert f_close.proximity_boost > 0.25 and f_far.proximity_boost == 0.0
    assert f_far.lowpass_hz < 6200.0 and f_close.lowpass_hz > 17500.0
    assert f_far.reverb_send > f_close.reverb_send * 3.0
    assert f_far.early_send > f_close.early_send * 2.5

    # Binaural ITD & Stereo Pan (`Left` vs `Right`)
    f_left = compute_3d_acoustic_frame(0.0, (-2.5, 0.0, 1.5), (0.0, -3.5, 1.5), (0.0, 0.0, 1.5), is_dialogue=False)
    f_right = compute_3d_acoustic_frame(0.0, (2.5, 0.0, 1.5), (0.0, -3.5, 1.5), (0.0, 0.0, 1.5), is_dialogue=False)
    assert f_left.pan < -0.45 and f_right.pan > 0.45
    assert f_left.itd_sec > 0.0002 and f_right.itd_sec < -0.0002  # Opposite ear delayed!

    # Cardioid vocal directivity: speaker turned completely away (`+Y` away from camera at `-Y`)
    f_turned_away = compute_3d_acoustic_frame(
        0.0, (0.0, -1.5, 1.48), (0.0, -3.5, 1.5), (0.0, -1.5, 1.48), source_forward=(0.0, 1.0, 0.0), is_dialogue=True
    )
    assert f_turned_away.lowpass_hz < 5500.0
    assert f_turned_away.direct_gain < f_close.direct_gain * 0.65

    # Dynamic Door Portal Occlusion (`1.0` sealed -> `0.0` open)
    f_sealed = compute_3d_acoustic_frame(
        0.0, (0.0, 1.2, 1.48), (0.0, -3.0, 1.5), (0.0, 0.0, 1.48), is_dialogue=True, door_occlusion=1.0
    )
    assert f_sealed.lowpass_hz <= 980.0
    assert f_sealed.direct_gain < 0.40

    # End-to-end 48kHz StreamingPCMAudioBus mix with 3D trajectory + M/S unmasking + Silence Drop
    vox_wav = _write_test_tone_wav(tmp_path / "vox.wav", freq_hz=195.0, dur_sec=1.4)
    bgm_wav = _write_test_tone_wav(tmp_path / "bgm.wav", freq_hz=440.0, dur_sec=2.5)
    sm_mock = {
        "fps": 24,
        "local_frame_end": 48,
        "camera": {"position": [0.0, -4.5, 1.5], "look_at": [0.0, -1.5, 1.45], "movement": {"to": [0.0, -2.6, 1.5]}},
        "lighting": {"weather": "fog"},
    }
    traj = build_character_mouth_trajectory(sm_mock, {"position": [-0.6, -1.5, 0.0], "yaw_deg": 175.0}, 1, 1.4)
    assert traj.frames[0].distance_m > traj.frames[-1].distance_m  # Camera dollies closer!

    master_out = tmp_path / "master_3d.wav"
    bus = StreamingPCMAudioBus()
    bus.render_master_wav(
        output_wav=master_out,
        total_duration_sec=2.5,
        placements=[AudioClipPlacement(wav_path=vox_wav, start_sec=0.2, volume=1.1, is_dialogue=True, spatial_trajectory=traj)],
        bgm_regions=[BGMRegion(wav_path=bgm_wav, start_sec=0.0, end_sec=2.5, volume=0.25)],
        silence_drops=[SilenceDropInterval(start_sec=1.8, end_sec=2.25, floor_gain=0.05)],
        reverb_preset="stone_dungeon",
        target_lufs=-14.0,
    )
    assert master_out.is_file() and master_out.stat().st_size > 48000
    with wave.open(str(master_out), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32).reshape(-1, 2) / 32768.0
    lufs = measure_integrated_lufs([(pcm[:, 0], pcm[:, 1])])
    assert -15.5 <= lufs <= -12.5


def test_2_seiyuu_performance_script_tags_and_prosody_acting(tmp_path: Path) -> None:
    s_angry = compile_seiyuu_emotional_script("和史蒂夫一模一样的脸……你就是传说里的 HIM？！", emotion="angry", speaker="史蒂夫")
    assert "[tense]" in s_angry and "[shouting]" in s_angry
    assert strip_seiyuu_tags_for_subtitles(s_angry) == "和史蒂夫一模一样的脸……你就是传说里的 HIM？！"

    s_him = compile_seiyuu_emotional_script("下次起雾的时候……回头看看你的身后。", emotion="mysterious", speaker="HIM")
    assert "[coldly]" in s_him and "[whispers]" in s_him

    # Verify ElevenLabsAudioStudio sends `eleven_v3` creative stability + Seiyuu tags
    captured: Dict[str, Any] = {}

    def _mock_post(url: str, **kwargs: Any) -> httpx.Response:
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return httpx.Response(200, content=b"ID3_MOCK_MP3", request=httpx.Request("POST", url))

    studio = ElevenLabsAudioStudio(project_root=PROJECT_ROOT, api_key="sk_test_mock", http_post=_mock_post)
    studio.synthesize_speech_bytes(
        text="哪怕只是万千存档里的一粒方块，我们也绝不会向恐惧低头！",
        voice_id="FbL9LnXSkEMdQzB006pT",
        emotion="determined",
        model_id="eleven_v3",
        speaker="史蒂夫",
    )
    assert captured["json"]["model_id"] == "eleven_v3"
    assert captured["json"]["voice_settings"]["stability"] == 0.0
    assert "[shouting]" in captured["json"]["text"]

    # Prosody -> 3D pupil tremor + expression boosts
    wav_p = _write_test_tone_wav(tmp_path / "roar.wav", freq_hz=265.0, dur_sec=1.5)
    acting = extract_prosody_acting_curves(wav_p, fps=24, total_frames=42, emotion="angry")
    assert max(acting["pupil_tremor"]) > 0.55
    assert "expr_angry_snarl" in acting["expression_boosts"]
    assert max(acting["expression_boosts"]["expr_angry_snarl"]) > 0.70


def test_3_anime_sound_bus_4layer_impacts_and_silence_drops(tmp_path: Path) -> None:
    light_wav = synthesize_4layer_combat_impact_wav(tmp_path, "steel_heavy_clash", causality_ratio=0.15, variant_idx=0)
    heavy_wav = synthesize_4layer_combat_impact_wav(tmp_path, "steel_heavy_clash", causality_ratio=0.95, variant_idx=1)
    assert light_wav.is_file() and heavy_wav.is_file()

    def _decode(p: Path) -> np.ndarray:
        with wave.open(str(p), "rb") as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64).reshape(-1, 2) / 32768.0

    arr_l = _decode(light_wav)
    arr_h = _decode(heavy_wav)
    # Verify Layer 1 anticipation whoosh (`0..65ms`), Layer 2 Hit-Stop vacuum (`72..92ms`), Layer 3/4 peak (`>=95ms`)
    rms_whoosh = float(np.sqrt(np.mean(arr_h[int(0.015 * 48000) : int(0.060 * 48000)] ** 2)))
    rms_vacuum = float(np.sqrt(np.mean(arr_h[int(0.072 * 48000) : int(0.092 * 48000)] ** 2)))
    rms_impact = float(np.sqrt(np.mean(arr_h[int(0.095 * 48000) : int(0.180 * 48000)] ** 2)))
    assert rms_whoosh > 0.015
    assert rms_vacuum < rms_whoosh * 0.25  # Crisp 25ms Hit-Stop silence dip before impact!
    assert rms_impact > rms_whoosh * 2.2
    # Heavy cleave carries stronger sub-bass energy than light tap
    assert float(np.mean(arr_h[int(0.10 * 48000) : int(0.35 * 48000)] ** 2)) > float(
        np.mean(arr_l[int(0.10 * 48000) : int(0.35 * 48000)] ** 2)
    )

    yaml_text = (PROJECT_ROOT / "examples" / "legend-of-herobrine-90s" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    comp = SceneCompiler(PROJECT_ROOT).compile(parse_vsdl_text(yaml_text, fmt="yaml"))
    spots = build_3tier_spatial_soundscape(comp.shot_manifests, fps=24, cache_dir=tmp_path)
    drops, stingers = plan_anime_silence_drops_and_stingers(comp.shot_manifests, fps=24, cache_dir=tmp_path)
    assert len(spots) >= 16 and all(sp.spatial_trajectory is not None for sp in spots)
    assert len(drops) >= 2 and len(stingers) == len(drops)


def test_4_anthropometric_props_and_zero_error_grip_anchor_alignment() -> None:
    idx = json.loads((PROJECT_ROOT / "assets" / "registry" / "index.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in idx["assets"]}

    lan = by_id["prop_lantern_iron_01"]
    pick = by_id["prop_pickaxe_iron_27"]
    pot = by_id["prop_potion_red_31"]
    assert lan["bounds_m"][2] <= 0.30 and lan["bounds_m"][0] <= 0.20
    assert pick["bounds_m"][1] <= 0.06 and pick["bounds_m"][2] <= 0.80
    assert pot["bounds_m"][2] <= 0.20

    for aid in (
        "prop_lantern_iron_01",
        "prop_lantern_brass_02",
        "prop_pickaxe_iron_27",
        "prop_sword_iron_26",
        "prop_torch_wall_07",
        "prop_staff_mage_29",
        "prop_potion_red_31",
        "prop_shield_crest_28",
    ):
        a = by_id[aid]
        assert validate_handheld_prop_proportions(aid, a.get("archetype", ""), a["bounds_m"]) is None

    # Out-of-scale legacy washing-machine lantern `[0.48, 0.48, 0.80]` must be flagged!
    assert validate_handheld_prop_proportions("bad_lantern", "lantern", [0.48, 0.48, 0.80]) is not None

    # Verify `t_holder + R_eff @ grip_anchor == palm_center` to < 0.1mm!
    prof = classify_handheld_prop("prop_pickaxe_iron_27", "assets/props/interactive/prop_pickaxe_iron_27.obj", "hand_r")
    grip = [0.0, 0.0, 0.26]
    t_off = compute_grip_aligned_socket_offset(prof, prof.local_rot_deg, grip_anchor=grip, scale=1.0)
    rx, ry, rz = [math.radians(d) for d in prof.local_rot_deg]
    # Forward apply Rz @ Ry @ Rx to (0, 0, 0.26)
    x1, y1, z1 = 0.0, -0.26 * math.sin(rx), 0.26 * math.cos(rx)
    x2, y2, z2 = x1 * math.cos(ry) + z1 * math.sin(ry), y1, -x1 * math.sin(ry) + z1 * math.cos(ry)
    rg = (x2 * math.cos(rz) - y2 * math.sin(rz), x2 * math.sin(rz) + y2 * math.cos(rz), z2)
    world_grip = (t_off[0] + rg[0], t_off[1] + rg[1], t_off[2] + rg[2])
    assert math.dist(world_grip, prof.local_offset) < 1e-4


def test_5_world_rules_swept_capsule_gaze_ik_and_optical_perspective_guard() -> None:
    chars = [
        {
            "instance_id": "hunter",
            "asset_id": "veteran_hunter_v2",
            "position": [-0.45, -2.0, 0.0],
            "yaw_deg": 165.0,
            "equipped_props": [{"asset_id": "prop_lantern_iron_01", "socket": "hand_r"}],
            "actions": [{"clip": "point_forward"}],
            "keyframes": [],
        },
        {
            "instance_id": "steve",
            "asset_id": "steve_miner_v2",
            "position": [0.42, -1.95, 0.0],
            "yaw_deg": 238.0,  # Turned way too far away from camera (`[-1.2, -4.8, 1.5]`)!
            "equipped_props": [{"asset_id": "prop_pickaxe_iron_27", "socket": "hand_r"}],
            "actions": [{"clip": "lantern_scan"}],
            "keyframes": [],
        },
    ]
    sep_notes = solve_swept_capsule_separation(chars)
    assert len(sep_notes) >= 1
    d_after = math.hypot(chars[0]["position"][0] - chars[1]["position"][0], chars[0]["position"][1] - chars[1]["position"][1])
    assert d_after >= 1.15

    cam_b: Dict[str, Any] = {"focal_length_mm": 32.0, "position": [-0.45, -3.75, 1.5], "look_at": [0.0, -2.0, 1.4]}
    lens_note = enforce_optical_perspective_guard(cam_b, chars)
    assert lens_note is not None and cam_b["focal_length_mm"] >= 38.0

    gaze_notes = solve_gaze_and_facial_readability(
        chars, cam_b["position"], cam_b["look_at"], {"target_instance_id": "hunter"}, shot_len=96
    )
    assert len(gaze_notes) >= 1
    assert abs(chars[1]["yaw_deg"] - 180.0) < 55.0  # Face rotated back toward camera hemisphere!
    assert any(kf.get("bone") == "head" for kf in chars[1]["keyframes"])

    # Intentional Hitchcock Dolly-Zoom (`keyframes` focal rack) MUST NOT be overwritten!
    dolly_zoom_cam: Dict[str, Any] = {
        "focal_length_mm": 28.0,
        "position": [0.0, -4.0, 1.5],
        "look_at": [0.0, -2.0, 1.4],
        "keyframes": [
            {"frame": 0, "position": [0, -4, 1.5], "look_at": [0, -2, 1.4], "focal_length_mm": 28.0},
            {"frame": 48, "position": [0, -5, 1.5], "look_at": [0, -2, 1.4], "focal_length_mm": 46.0},
        ],
    }
    assert enforce_optical_perspective_guard(dolly_zoom_cam, chars) is None
    assert dolly_zoom_cam["focal_length_mm"] == 28.0


def test_6_v2_chin_teeth_containment_in_blender_5_3(tmp_path: Path) -> None:
    # Unit QA check first
    bad = evaluate_scene_interpenetration(actor_roots={"him": (0, 0, 0)}, chin_teeth_clearances={"him": -0.009})
    assert bad["clean"] is False and bad["violations"][0]["kind"] == "facial_shell_pierce"

    # Real Blender 5.3 headless scene inspection with peak `amp = 1.0` speech on `herobrine_him_v2`!
    vsdl = """
schema_version: "0.2.0"
project_id: test_him_chin
film: {title: ChinTest, fps: 24, duration_frames: 24, resolution: [160, 90]}
assets:
  - {id: env_f, uri: "asset://environments/forest_clearing_002@1.0.0", type: environment}
  - {id: him, uri: "asset://characters/herobrine_him_v2@2.0.0", type: character, rig_profile: voxel_humanoid_v2}
shots:
  - id: s_chin
    range: [0, 24]
    environment: env_f
    camera: {focal_length_mm: 42.0, position: [0.0, -3.2, 1.48], look_at: [0.0, -1.0, 1.50]}
    characters:
      - {asset: him, instance_id: herobrine, position: [0.0, -1.0, 0.0], yaw_deg: 180.0, actions: [{clip: stalk_menace, range: [0, 24]}]}
"""
    comp = SceneCompiler(PROJECT_ROOT).compile(parse_vsdl_text(vsdl))
    sm_dict = comp.shot_manifests[0].__dict__.copy()
    # Force maximum mouth amplitude `1.0` across every frame so `mid_f = 12` tests worst-case jaw opening!
    sm_dict["characters"][0]["lip_sync_frames"] = [1.0] * 24
    sm_dict["characters"][0]["viseme_curves"] = {"viseme_AA": [1.0] * 24}

    man_p = tmp_path / "s_chin.manifest.json"
    insp_p = tmp_path / "s_chin.inspection.json"
    blend_p = tmp_path / "s_chin.blend"
    frames_d = tmp_path / "frames"
    man_p.write_text(json.dumps(sm_dict, indent=2), encoding="utf-8")

    blender_exe = PROJECT_ROOT / "runtime" / "blender" / "blender.exe"
    exec_py = PROJECT_ROOT / "backend" / "ber" / "executor.py"
    proc = subprocess.run(
        [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(exec_py),
            "--",
            "--manifest",
            str(man_p),
            "--project-root",
            str(PROJECT_ROOT),
            "--blend-out",
            str(blend_p),
            "--frames-dir",
            str(frames_d),
            "--inspection-out",
            str(insp_p),
            "--only-frame",
            "12",
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-1200:] + proc.stderr[-1200:]
    insp = json.loads(insp_p.read_text(encoding="utf-8"))
    assert insp["interpenetration"]["clean"] is True, insp["interpenetration"]
