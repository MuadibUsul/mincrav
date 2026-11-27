"""Verification Suite for Reusable Physics, Biomechanics, Weather & Auto-Foley Infrastructure."""

from __future__ import annotations

import yaml

from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.physics import (
    WEATHER_PROFILES,
    infer_surface_type,
    solve_hinged_door_curve,
    solve_locomotion_trajectory,
)
from backend.vsdl.models import VSDLDocument


def test_anti_moonwalk_and_surface_friction_braking() -> None:
    # Even if a script gives 144 frames (6.0s) for a short 1.6m walk, solver walks at natural ~1.04m/s
    # and plants both feet early (~46 frames) instead of moonwalking at 0.27 m/s!
    sol_wet = solve_locomotion_trajectory(
        start_pos=(0.0, -6.1, 0.0),
        end_pos=(0.0, -4.5, 0.0),
        local_start=1,
        local_end=144,
        shot_frame_end=144,
        fps=24,
        clip_id="walk_slow",
        surface="wet_stone",
    )
    assert sol_wet is not None
    assert 0.85 <= sol_wet.cruise_speed_m_s <= 1.25
    assert sol_wet.arrival_frame < 65  # Arrives naturally in ~2s, holds planted idle after!
    # Exact terminal coordinate reached with zero drift
    assert abs(sol_wet.root_positions[-1][2] - (-4.5)) < 1e-4
    # Planted feet return to 0 deg after arrival_frame
    assert abs(sol_wet.bone_rot_curves["leg_l"][0][-1][1]) < 0.01
    assert len(sol_wet.contact_events) >= 2

    # Snow has lower static friction (`mu_s=0.42`) than dry stone (`mu_s=0.84`) -> larger braking micro-slide!
    sol_snow = solve_locomotion_trajectory(
        start_pos=(0.0, -5.0, 0.0),
        end_pos=(0.0, -2.5, 0.0),
        local_start=1,
        local_end=96,
        shot_frame_end=96,
        fps=24,
        clip_id="walk",
        surface="snow",
    )
    sol_stone = solve_locomotion_trajectory(
        start_pos=(0.0, -5.0, 0.0),
        end_pos=(0.0, -2.5, 0.0),
        local_start=1,
        local_end=96,
        shot_frame_end=96,
        fps=24,
        clip_id="walk",
        surface="stone",
    )
    assert sol_snow is not None and sol_stone is not None
    max_snow_slide = max(v for _f, v in sol_snow.bone_loc_curves["pelvis"][1])
    max_stone_slide = max(v for _f, v in sol_stone.bone_loc_curves["pelvis"][1])
    assert max_snow_slide > max_stone_slide * 3.0
    assert all(ev.sfx_target == "footstep_snow.wav" for ev in sol_snow.contact_events)


def test_weather_terminal_velocities_and_hinge_stiction_damping() -> None:
    assert abs(WEATHER_PROFILES["rain"].velocity_xyz_m_s[2]) > 8.0  # Real ~8.8 m/s rain!
    assert 1.0 < abs(WEATHER_PROFILES["snow"].velocity_xyz_m_s[2]) < 1.8
    assert WEATHER_PROFILES["embers"].velocity_xyz_m_s[2] > 0.5

    curve = solve_hinged_door_curve(8, 96, 78.0)
    assert curve[0] == (8, 0.0)
    assert curve[-1][0] == 96 and abs(curve[-1][1] - 78.0) < 0.01
    # Verify stiction hold (frame 12 still < 1.5 deg), impulse surge, and damping coast
    ang_map = dict(curve)
    assert ang_map[14] < 2.5
    assert ang_map[48] > 50.0


def test_compiler_injects_locomotion_physics_and_contact_foley() -> None:
    assert infer_surface_type("snowy_outpost_008", ["snow"], "snow") == "snow"
    assert infer_surface_type("cabin_wood_001", ["cabin"], "rain") == "wet_stone"

    raw = yaml.safe_load((PROJECT_ROOT / "examples" / "red-door" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
    doc = VSDLDocument.model_validate(raw)
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)

    sm1 = comp.shot_manifests[0]
    loco1 = sm1.characters[0]["locomotion_physics"]
    assert loco1 is not None
    assert loco1["surface"] == "wet_stone"
    auto_steps = [e for e in sm1.events if e["kind"] == "sfx" and e["target"] == "footstep_stone_wet.wav"]
    assert len(auto_steps) >= 3

    sm4 = comp.shot_manifests[3]
    door_ev = next(e for e in sm4.events if e["kind"] == "door_open")
    assert len(door_ev["hinge_physics_curve"]) > 40


def test_blender5_slotted_actions_evaluate_weather_root_and_door(tmp_path) -> None:
    """Regression guard for Blender 5.x ActionSlot binding: weather conveyor, actor root, and door hinge MUST move."""
    import json
    import shutil
    import subprocess
    from dataclasses import asdict
    from backend.config import load_config

    cfg = load_config(root=PROJECT_ROOT)
    blender_bin = cfg.blender_executable(PROJECT_ROOT)
    if not blender_bin.is_file():
        return

    raw = yaml.safe_load((PROJECT_ROOT / "examples" / "red-door" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
    doc = VSDLDocument.model_validate(raw)
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)

    # Execute shot_001 (rain + root walk) at frame 25 and shot_004 (door_open + embers) at frame 96
    for idx, check_frame in ((0, 25), (3, 96)):
        sm = comp.shot_manifests[idx]
        m_path = tmp_path / f"{sm.shot_id}.manifest.json"
        b_path = tmp_path / f"{sm.shot_id}.blend"
        f_dir = tmp_path / "frames" / sm.shot_id
        i_path = tmp_path / f"{sm.shot_id}.inspection.json"
        m_path.write_text(json.dumps(asdict(sm), indent=2), encoding="utf-8")
        res = subprocess.run(
            [
                str(blender_bin),
                "--background",
                "--factory-startup",
                "--python",
                str(PROJECT_ROOT / "backend" / "ber" / "executor.py"),
                "--",
                "--manifest",
                str(m_path),
                "--project-root",
                str(PROJECT_ROOT),
                "--blend-out",
                str(b_path),
                "--frames-dir",
                str(f_dir),
                "--inspection-out",
                str(i_path),
                "--only-frame",
                str(check_frame),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"SHOT_COMPLETE: {sm.shot_id}" in res.stdout

    # Open saved `.blend` files and verify evaluated world transforms in Blender 5.x!
    probe_code = (
        "import bpy, json\n"
        f"bpy.ops.wm.open_mainfile(filepath=r'{tmp_path / 'shot_001.blend'}')\n"
        "bpy.context.scene.frame_set(25)\n"
        "conv = bpy.data.objects['Weather_Conveyor_rain']\n"
        "boy = bpy.data.objects['Instance_actor_boy']\n"
        "r1 = {'rain_dz': float(conv.location.z), 'boy_y': float(boy.location.y)}\n"
        f"bpy.ops.wm.open_mainfile(filepath=r'{tmp_path / 'shot_004.blend'}')\n"
        "bpy.context.scene.frame_set(96)\n"
        "door = bpy.data.objects['prop_front_door']\n"
        "r1['door_deg'] = float(door.rotation_euler.z) * 57.2957795\n"
        "print('PROBE_JSON:' + json.dumps(r1))\n"
    )
    p_res = subprocess.run(
        [str(blender_bin), "--background", "--factory-startup", "--python-expr", probe_code],
        capture_output=True,
        text=True,
        check=True,
    )
    line = next(ln for ln in p_res.stdout.splitlines() if ln.startswith("PROBE_JSON:"))
    vals = json.loads(line.split("PROBE_JSON:", 1)[1])
    assert vals["rain_dz"] < -7.5, f"Rain conveyor did not fall at terminal speed: {vals}"
    assert vals["boy_y"] > -6.8, f"Actor root did not advance along trajectory: {vals}"
    assert vals["door_deg"] > 70.0, f"Door hinge did not open in Blender 5.x: {vals}"
    probe_png = PROJECT_ROOT / "output" / "probe_shot004_f0096.png"
    probe_png.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tmp_path / "frames" / "shot_004" / "frame_0096.png", probe_png)

