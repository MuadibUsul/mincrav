"""Unit & integration tests for universal native Moho 14 2D Vector & Acting Infrastructure:
- `backend.moho.vector_layers` (`VectorMeshBuilder`, `build_masked_eye_rig`, `build_viseme_mouth_switch`)
- `backend.moho.rig_templates` (`compile_world_bones_to_moho`, `build_articulated_biped_rig`, `build_articulated_quadruped_rig`)
- `backend.moho.acting_animator` (`drive_facial_performance`, `animate_tail_slap`, `animate_biped_walk`,
  `animate_quadruped_walk`, `animate_jump_and_crash`, `animate_quadruped_reach_and_lower`, `animate_quadruped_sit`, `animate_chewing`)
"""

from __future__ import annotations

import math
from pathlib import Path

from backend.audio.performance_driver import UniversalPerformanceTrack
from backend.moho.acting_animator import (
    animate_acting_gestures,
    animate_biped_walk,
    animate_chewing,
    animate_jump_and_crash,
    animate_quadruped_reach_and_lower,
    animate_quadruped_sit,
    animate_quadruped_walk,
    animate_tail_slap,
    drive_facial_performance,
)
from backend.moho.document import build_moho_document, inspect_moho_file, save_moho_file
from backend.moho.rig_templates import (
    WorldBoneSpec,
    build_articulated_biped_rig,
    build_articulated_quadruped_rig,
    compile_world_bones_to_moho,
    preset_fat_orange_cat_style,
    preset_gentle_doberman_style,
    preset_mouse_knight_style,
)
from backend.moho.vector_layers import VectorMeshBuilder, build_masked_eye_rig, build_viseme_mouth_switch, rgba_u8


def test_vector_mesh_builder_schema_matches_moho14_contract() -> None:
    mb = VectorMeshBuilder()
    mb.add_polygon([(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)], fill_rgba=rgba_u8(220, 140, 60), line_rgba=rgba_u8(40, 24, 16), point_parents=[1, 1, 2, 2])
    mb.add_stroke([(0.0, 0.1), (0.1, 0.12), (0.2, 0.1)], line_rgba=rgba_u8(120, 60, 20), taper_ends=True)
    layer = mb.build("TestMesh", parent_bone=-1)

    assert layer["type"] == "MeshLayer"
    assert isinstance(layer["extra_lines"], int) and not isinstance(layer["extra_lines"], bool)
    assert layer["follow_curve"] == -1
    assert layer["mesh"]["anim_shape_order"] is False
    # Moho 14 strictly requires shape_order to be a String channel!
    assert layer["mesh"]["shape_order"]["type"] == "String"
    assert layer["mesh"]["shape_order"]["val"][0] == "0 1"
    assert len(layer["mesh"]["points"]) == 7
    assert layer["mesh"]["points"][0]["parent"] == 1
    assert layer["mesh"]["points"][2]["parent"] == 2


def test_masked_eye_and_viseme_mouth_switch_layers() -> None:
    eye = build_masked_eye_rig("Eye_L", cx=-0.06, cy=0.1, rx=0.03, ry=0.03, iris_rgba=rgba_u8(230, 170, 40), eyelid_rgba=rgba_u8(230, 140, 60), ink_rgba=rgba_u8(40, 24, 16), parent_bone=5, slit_pupil=True)
    assert eye["type"] == "GroupLayer"
    assert eye["group_mask"] == 2  # Hide All
    names = [c["name"] for c in eye["layers"]]
    assert names == ["Sclera_Mask", "Pupil", "Upper_Eyelid", "Lower_Eyelid", "Eye_Outline"]
    assert eye["layers"][0]["masking"] == 2
    assert eye["layers"][-1]["masking"] == 1

    mouth = build_viseme_mouth_switch("Mouth_Switch", cx=0.0, cy=-0.05, scale=1.0, ink_rgba=rgba_u8(40, 24, 16), parent_bone=5, has_fangs=True)
    assert mouth["type"] == "SwitchLayer"
    m_names = [c["name"] for c in mouth["layers"]]
    for req in ("mouth_rest", "mouth_a", "mouth_i", "mouth_u", "mouth_e", "mouth_o", "mouth_roar", "mouth_smirk"):
        assert req in m_names


def test_compile_world_bones_exact_parent_local_math() -> None:
    specs = [
        WorldBoneSpec("root", None, (0.0, 0.0), (0.0, 0.5)),
        WorldBoneSpec("arm", "root", (0.0, 0.5), (0.5, 0.5)),
    ]
    bones, idx = compile_world_bones_to_moho(specs)
    assert idx == {"root": 0, "arm": 1}
    assert math.isclose(bones[0]["anim_angle"]["val"][0], math.pi / 2.0, abs_tol=1e-4)
    # Child horizontal right (+X) relative to vertical parent (+Y) is -90 deg (-pi/2)
    assert math.isclose(bones[1]["anim_angle"]["val"][0], -math.pi / 2.0, abs_tol=1e-4)
    assert math.isclose(bones[1]["anim_pos"]["val"][0]["x"], 0.5, abs_tol=1e-4)
    assert math.isclose(bones[1]["anim_pos"]["val"][0]["y"], 0.0, abs_tol=1e-4)


def test_biped_and_quadruped_rigs_and_all_acting_primitives(tmp_path: Path) -> None:
    cat, _ = build_articulated_biped_rig("test_cat", preset_fat_orange_cat_style(), save_to_registry=False)
    mouse, _ = build_articulated_biped_rig("test_mouse", preset_mouse_knight_style(), save_to_registry=False)
    dog, _ = build_articulated_quadruped_rig("test_dog", preset_gentle_doberman_style(), save_to_registry=False)

    assert len(cat["skeleton"]["bones"]) == 19
    assert len(mouse["skeleton"]["bones"]) == 21  # includes 2 cloak bones
    assert len(dog["skeleton"]["bones"]) == 17

    # Synthetic 24fps performance track
    doms = ["rest", "A", "O", "E", "I", "U"] * 8
    track = UniversalPerformanceTrack(
        fps=24,
        frame_count=48,
        emotion="angry",
        mouth_open=[0.0, 0.8, 0.7, 0.5, 0.4, 0.6] * 8,
        visemes=[{k: (0.8 if k == d else 0.0) for k in ("A", "I", "U", "E", "O")} for d in doms],
        dominant_viseme=doms,
        blink_weight=[0.0] * 18 + [0.9, 0.9] + [0.0] * 28,
        eye_saccade_xy=[(0.1, 0.05)] * 48,
        brow_intensity=[0.6] * 48,
    )
    st = drive_facial_performance(
        cat,
        performance_track=track,
        frame_offset=5,
        end_frame=120,
        emotion_keys=[(1, "angry"), (30, "roar")],
        ear_mood_keys=[(1, "airplane")],
        roar_frames=[30, 31, 32],
    )
    assert st["mouth_keys"] > 5
    assert st["blink_keys"] >= 1
    assert st["ear_keys"] == 1

    animate_tail_slap(cat, [24, 48])
    animate_jump_and_crash(cat, start_xy=(0.0, -0.8), peak_xy=(0.4, -0.2), land_xy=(0.2, -0.8), crouch_f=10, launch_f=16, peak_f=24, impact_f=34, rebound_f=44)
    animate_biped_walk(mouse, start_f=1, end_f=48, start_xy=(-0.6, -0.8), end_xy=(-0.2, -0.8))
    animate_acting_gestures(mouse, start_f=48, end_f=96, style="bow")
    animate_chewing(cat, start_f=60, end_f=100, guilty_glance_xy=(0.015, 0.005))

    animate_quadruped_walk(dog, start_f=1, end_f=48, start_xy=(-1.0, -0.8), end_xy=(0.2, -0.8))
    animate_quadruped_reach_and_lower(dog, reach_start_f=50, grip_f=72, lower_done_f=96)
    animate_quadruped_sit(dog, start_f=98, end_f=120, happy_tail_wag=True)

    out_moho = tmp_path / "vector_acting_smoke.moho"
    save_moho_file(build_moho_document([cat, mouse, dog], end_frame=120), out_moho)
    info = inspect_moho_file(out_moho)
    assert info["layer_counts"]["BoneLayer"] == 3
    assert info["end_frame"] == 120
