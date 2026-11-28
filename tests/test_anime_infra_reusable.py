"""Comprehensive verification tests for all 5 Universal Reusable Anime Infrastructure Modules.

Tests:
1. Module 1: `UniversalPerformanceTrack` acoustic 5-vowel A/I/U/E/O visemes, organic blinks, micro-saccades,
   and Moho SwitchLayer key generation (tested on real synthetic & IndexTTS-2 WAVs).
2. Module 2: Proportion-agnostic BVH retargeting (`voxel` vs `vrm_anime`), `on_twos` & `sakuga_adaptive`
   stepped timing + Hit-Stop freeze frames, and universal auto-discovered hair/cape/skirt secondary springs.
3. Module 3: Anime Photography compositor preset rack + automatic camera DOF math (pure stdlib check).
4. Module 4: `CinemaMixBus` real FFmpeg acoustic room reverb + dialogue-triggered BGM sidechain ducking +
   `-16 LUFS` broadcast mastering.
5. Module 5: `Layered2DCharacterForge` A-Pose T2I prompt builder, white-background removal, joint-overlap
   auto-slicing, mouth/eye switch sprite synthesis, and 14-bone Moho humanoid rig + SwitchLayer lip-sync binding.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from PIL import Image, ImageDraw

from backend.audio.performance_driver import (
    UniversalPerformanceTrack,
    build_moho_switch_keys,
    extract_performance_track_from_wav,
)
from backend.audio_v2.cinema_mix_bus import CinemaMixBus, DialogueCue, FoleyCue, REVERB_PRESETS
from backend.config import PROJECT_ROOT
from backend.lighting.npr_cel_shader import ANIME_PHOTOGRAPHY_PRESETS, setup_anime_camera_dof
from backend.moho.document import inspect_moho_file, load_moho_document
from backend.moho.renderer import _inject_character_animation
from backend.motion.anime_timing_and_physics import (
    apply_anime_stepped_timing,
    apply_universal_secondary_springs,
    discover_secondary_spring_bones,
)
from backend.motion.bvh_retargeter import BVHMocapRetargeter
from backend.rig_factory.layered_2d_character_forge import (
    Layered2DCharacterForge,
    build_apose_t2i_prompt,
)


def _write_test_tone_wav(path: Path, freqs_hz: list[tuple[float, float]], sr: int = 24000) -> Path:
    """Write a deterministic 16-bit PCM mono WAV with alternating vowel-like tones and silence."""
    samples: list[int] = []
    for freq, dur_s in freqs_hz:
        n = int(sr * dur_s)
        for i in range(n):
            if freq <= 0.0:
                val = 0.0
            else:
                t = i / float(sr)
                # Blend fundamental + formant harmonic
                val = 0.45 * math.sin(2.0 * math.pi * freq * t) + 0.20 * math.sin(2.0 * math.pi * (freq * 2.2) * t)
            samples.append(max(-32767, min(32767, int(val * 32767))))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def test_module1_universal_performance_driver(tmp_path: Path) -> None:
    wav = _write_test_tone_wav(
        tmp_path / "speech.wav",
        [(900.0, 0.35), (0.0, 0.25), (320.0, 0.35), (2150.0, 0.35), (0.0, 0.20)],
    )
    track = extract_performance_track_from_wav(wav, fps=24, emotion="excited", seed=7)
    assert track.frame_count >= 35
    assert len(track.visemes) == track.frame_count
    assert len(track.dominant_viseme) == track.frame_count
    assert len(track.blink_weight) == track.frame_count
    assert len(track.eye_saccade_xy) == track.frame_count
    # Must contain both speaking visemes and silence rest frames
    assert "rest" in track.dominant_viseme
    assert any(v in ("a", "i", "u", "e", "o") for v in track.dominant_viseme)

    # Roundtrip JSON dict serialization
    rebuilt = UniversalPerformanceTrack.from_dict(track.to_dict())
    assert rebuilt.frame_count == track.frame_count
    assert rebuilt.emotion == "excited"

    sw = build_moho_switch_keys(track)
    assert len(sw["mouth"]) >= 3
    assert len(sw["eye"]) >= 1

    # Also verify against the real local IndexTTS-2 HIM audition WAV if present
    real_him = PROJECT_ROOT / "output" / "audio_audition" / "him_indextts2_demo.wav"
    if real_him.is_file():
        him_tr = extract_performance_track_from_wav(real_him, fps=24, emotion="dramatic")
        assert him_tr.frame_count >= 160
        assert any(v == "rest" for v in him_tr.dominant_viseme)
        assert len({v for v in him_tr.dominant_viseme if v != "rest"}) >= 2


def test_module2_bvh_proportions_stepped_timing_and_universal_springs() -> None:
    sample_bvh = """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 90.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 15.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Head
    {
      OFFSET 0.0 30.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site { OFFSET 0.0 15.0 0.0 }
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 10.0 0.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {
      OFFSET 0.0 -45.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site { OFFSET 0.0 -45.0 0.0 }
    }
  }
}
MOTION
Frames: 12
Frame Time: 0.041667
""" + "\n".join(
        f"0.0 90.0 {i * 8.0:.2f} 0 0 0  0 {i * 2.0:.1f} 0  0 0 0  0 {i * 3.0:.1f} 0  0 0 0"
        for i in range(12)
    )

    ret = BVHMocapRetargeter(PROJECT_ROOT)
    vox_clip = ret.retarget_bvh(sample_bvh, "walk_vox", rig_profile="voxel_humanoid_v1")
    vrm_clip = ret.retarget_bvh(sample_bvh, "walk_vrm", rig_profile="vrm_anime_v1")
    # VRM anime hero has longer legs (0.90m vs 0.675m), so forward stride scales proportionally (~1.333x)
    assert vrm_clip.rig_profile == "vrm_anime_v1"
    assert vrm_clip.root_offsets[-1][1] > vox_clip.root_offsets[-1][1] * 1.25

    # Stepped On-Twos + Hit-Stop freeze test
    bone_rot = {"arm_r": {0: [float(i * 4.0) for i in range(20)]}, "torso": {0: [float(i) for i in range(20)]}}
    root_pos = [(0.0, float(i) * 0.1, 0.0) for i in range(20)]
    q_bones, q_pos = apply_anime_stepped_timing(
        bone_rot, root_pos, mode="on_twos", hit_stop_frames=[10], hit_stop_hold=3
    )
    assert q_bones["arm_r"][0][0] == q_bones["arm_r"][0][1]
    assert q_bones["arm_r"][0][10] == q_bones["arm_r"][0][11] == q_bones["arm_r"][0][12]
    assert q_pos is not None and len(q_pos) == 20

    # Universal secondary spring auto-discovery on arbitrary VRM/anime bone names
    vrm_bones = ["head", "torso", "J_Sec_Hair_Back_1", "J_Sec_Hair_Back_2", "cape_1", "cape_2", "skirt_back_1", "scarf_1"]
    found = discover_secondary_spring_bones(vrm_bones)
    found_names = [f[0] for f in found]
    assert "J_Sec_Hair_Back_1" in found_names
    assert "cape_1" in found_names
    assert "skirt_back_1" in found_names
    assert "scarf_1" in found_names

    animated = apply_universal_secondary_springs(bone_rot, root_pos, available_bones=vrm_bones, fps=24)
    assert "J_Sec_Hair_Back_2" in animated
    assert len(bone_rot["J_Sec_Hair_Back_2"][0]) == 20


def test_module3_anime_photography_presets_and_dof() -> None:
    for key in ("shonen_sakuga", "dark_epic_him", "ghibli_warm", "makoto_shinkai_sky"):
        assert key in ANIME_PHOTOGRAPHY_PRESETS

    class _FakeDOF:
        use_dof = False
        focus_distance = 0.0
        aperture_fstop = 0.0
        aperture_blades = 0
        aperture_ratio = 1.0

    class _FakeCamData:
        dof = _FakeDOF()

    class _FakeCam:
        location = (0.0, -2.0, 1.5)
        data = _FakeCamData()

    cam = _FakeCam()
    info = setup_anime_camera_dof(None, cam, (0.0, 0.0, 1.5), photography_preset="dark_epic_him")
    assert info["enabled"] is True
    assert abs(info["focus_distance_m"] - 2.0) < 0.05
    assert cam.data.dof.use_dof is True
    assert cam.data.dof.aperture_fstop < 2.2  # Shallow portrait anime bokeh on closeups


def test_module4_cinema_mix_bus_reverb_ducking_and_lufs(tmp_path: Path) -> None:
    dlg_wav = _write_test_tone_wav(tmp_path / "dlg.wav", [(440.0, 1.2)], sr=48000)
    bgm_wav = _write_test_tone_wav(tmp_path / "bgm.wav", [(220.0, 3.0)], sr=48000)
    sfx_wav = _write_test_tone_wav(tmp_path / "whoosh.wav", [(700.0, 0.35)], sr=48000)
    assert "stone_cavern" in REVERB_PRESETS

    bus = CinemaMixBus(project_root=PROJECT_ROOT)
    out_wav = tmp_path / "cinema_master.wav"
    report = bus.master_film_audio(
        dialogue_cues=[DialogueCue(wav_path=dlg_wav, start_sec=0.4, reverb_preset="stone_cavern", j_cut_lead_sec=0.15)],
        bgm_wav=bgm_wav,
        foley_cues=[FoleyCue(time_sec=1.5, category_or_path=str(sfx_wav), gain_db=-3.0)],
        out_wav=out_wav,
        total_duration_sec=2.8,
        target_lufs=-16.0,
    )
    assert out_wav.is_file()
    assert report.sample_rate == 48000
    assert report.channels == 2
    assert report.sidechain_ducking is True
    assert report.foley_count == 1
    assert report.peak_db <= -0.1
    assert report.rms_db > -30.0


def test_module5_layered_2d_puppet_forge_and_moho_lipsync(tmp_path: Path) -> None:
    prompt = build_apose_t2i_prompt("Silver-haired anime swordsman with dark cloak")
    assert "A-pose" in prompt and "#FFFFFF" in prompt

    # Draw a synthetic A-Pose humanoid character on solid white background
    sheet = tmp_path / "hero_sheet.png"
    img = Image.new("RGBA", (512, 768), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    d.ellipse((190, 40, 322, 180), fill=(245, 215, 195, 255), outline=(30, 30, 40, 255), width=4)  # Head
    d.rectangle((185, 185, 327, 430), fill=(48, 62, 95, 255), outline=(25, 25, 35, 255), width=4)   # Torso
    d.polygon([(185, 200), (85, 390), (130, 415), (205, 260)], fill=(55, 70, 108, 255))             # Right arm A-pose
    d.polygon([(327, 200), (427, 390), (382, 415), (307, 260)], fill=(55, 70, 108, 255))            # Left arm A-pose
    d.rectangle((190, 430, 248, 720), fill=(35, 42, 60, 255))                                        # Right leg
    d.rectangle((264, 430, 322, 720), fill=(35, 42, 60, 255))                                        # Left leg
    img.save(sheet)

    forge = Layered2DCharacterForge(project_root=tmp_path)
    res = forge.forge_character(
        asset_id="test_anime_hero_2d",
        mode="sheet_image",
        sheet_image=sheet,
    )
    assert Path(res.moho_path).is_file()
    assert Path(res.puppet_rig_json).is_file()
    assert "mouth_a" in res.parts_created
    assert "eye_blink" in res.parts_created
    assert res.manifest["rig_profile"] == "layered_2d_puppet_v1"

    info = inspect_moho_file(Path(res.moho_path))
    switch_names = {s["name"] for s in info["switch_layers"]}
    assert "Mouth_Switch" in switch_names
    assert "Eye_Switch" in switch_names

    # Verify Module 1 performance_track drives Moho Mouth_Switch & Eye_Switch seamlessly!
    wav = _write_test_tone_wav(tmp_path / "line.wav", [(900.0, 0.4), (0.0, 0.2), (320.0, 0.4)])
    tr = extract_performance_track_from_wav(wav, fps=24, emotion="happy")
    doc = load_moho_document(Path(res.moho_path))
    rig_layer = doc["layers"][0]
    bone_count = _inject_character_animation(
        rig_layer,
        {"actions": [{"clip": "talk_gesture", "local_range": [1, 24]}], "performance_track": tr.to_dict()},
        frame_end=24,
        fps=24,
        anime_step_mode="on_twos",
    )
    assert bone_count == 14
    mouth_layer = next(c for c in rig_layer["layers"] if c.get("name") == "Mouth_Switch")
    assert len(mouth_layer["switch_keys"]["when"]) >= 3
