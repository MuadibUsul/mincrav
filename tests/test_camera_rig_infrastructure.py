"""Verification Suite for Universal Semantic Camera Rig & Physical Gimbal Infrastructure."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict

import yaml

from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT, load_config
from backend.physics import (
    SENSOR_WIDTH_MM,
    compute_fov_rad,
    evaluate_catmull_rom_vec3,
    project_world_to_ndc,
)
from backend.vsdl.models import VSDLDocument


def test_horizontal_36mm_fov_eliminates_portrait_crop_trap() -> None:
    hfov_916, vfov_916 = compute_fov_rad(24.0, (1080, 1920))
    hfov_169, _vfov_169 = compute_fov_rad(24.0, (1920, 1080))
    # Horizontal FOV is locked to Full-Frame 36mm (~73.74 deg) regardless of 9:16 vs 16:9!
    assert abs(math.degrees(hfov_916) - 73.74) < 0.2
    assert abs(hfov_916 - hfov_169) < 1e-6
    assert vfov_916 > hfov_916  # 9:16 portrait has wider vertical FOV than horizontal


def test_catmull_rom_spline_passes_exact_knots_smoothly() -> None:
    pts = [(0.0, -8.0, 2.2), (0.8, -5.0, 1.8), (0.4, -2.0, 1.5), (0.1, -0.8, 1.4)]
    p_start = evaluate_catmull_rom_vec3(pts, 0.0)
    p_end = evaluate_catmull_rom_vec3(pts, 1.0)
    assert math.dist(p_start, pts[0]) < 1e-6
    assert math.dist(p_end, pts[-1]) < 1e-6
    # Verify smooth bounded step velocities (no kinks or spikes)
    samples = [evaluate_catmull_rom_vec3(pts, i / 60.0) for i in range(61)]
    step_dists = [math.dist(samples[i], samples[i + 1]) for i in range(60)]
    assert max(step_dists) < 0.35


def test_semantic_rig_keeps_actor_framed_in_9_16_and_settles_on_arrival() -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "examples" / "red-door" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
    doc = VSDLDocument.model_validate(raw)
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)

    # Every shot 1..3 MUST keep `actor_boy.head` comfortably inside 9:16 NDC safe bounds (never cropped at edge!)
    for s_idx in (0, 1, 2):
        sm = comp.shot_manifests[s_idx]
        track = sm.camera["solved_rig_track"]
        assert len(track) == sm.local_frame_end
        for row in track:
            x_ndc, y_ndc, depth = project_world_to_ndc(
                tuple(row["subject_world"]),
                tuple(row["position"]),
                tuple(row["look_at"]),
                float(row["focal_length_mm"]),
                sm.resolution,
            )
            assert depth > 0.8, f"{sm.shot_id} frame {row['frame']} too close: {depth}"
            assert abs(x_ndc) <= 0.65, f"{sm.shot_id} frame {row['frame']} cropped horizontally: x_ndc={x_ndc:.3f}"
            assert abs(y_ndc) <= 0.72, f"{sm.shot_id} frame {row['frame']} cropped vertically: y_ndc={y_ndc:.3f}"

    # Verify Shot 1 Rack Focus smoothly shifts optical focus distance toward walking hero
    t1 = comp.shot_manifests[0].camera["solved_rig_track"]
    assert abs(t1[0]["focus_distance_m"] - t1[-1]["focus_distance_m"]) > 1.2

    # Verify Shot 2 (`lead_follow`) decelerates smoothly after `arrival_frame` instead of blindly sliding away!
    sm2 = comp.shot_manifests[1]
    arr_f = sm2.characters[0]["locomotion_physics"]["arrival_frame"]
    t2 = sm2.camera["solved_rig_track"]
    v_walking = math.dist(t2[15]["position"], t2[16]["position"])
    v_settled = math.dist(t2[min(len(t2) - 2, arr_f + 35)]["position"], t2[min(len(t2) - 1, arr_f + 36)]["position"])
    assert v_settled < v_walking * 0.25, f"Camera failed to settle with stopped actor: v_walk={v_walking}, v_settle={v_settled}"


def test_blender5_executes_horizontal_sensor_and_rack_focus(tmp_path) -> None:
    cfg = load_config(root=PROJECT_ROOT)
    blender_bin = cfg.blender_executable(PROJECT_ROOT)
    if not blender_bin.is_file():
        return

    raw = yaml.safe_load((PROJECT_ROOT / "examples" / "red-door" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
    doc = VSDLDocument.model_validate(raw)
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    sm = comp.shot_manifests[1]  # Shot 2 `lead_follow`

    m_path = tmp_path / "shot_002.manifest.json"
    b_path = tmp_path / "shot_002.blend"
    f_dir = tmp_path / "frames" / "shot_002"
    i_path = tmp_path / "shot_002.inspection.json"
    m_path.write_text(json.dumps(asdict(sm), indent=2), encoding="utf-8")

    subprocess.run(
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
            "80",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    probe = (
        "import bpy, json\n"
        f"bpy.ops.wm.open_mainfile(filepath=r'{b_path}')\n"
        "bpy.context.scene.frame_set(80)\n"
        "cam = bpy.context.scene.camera\n"
        "d = {'fit': cam.data.sensor_fit, 'sw': round(cam.data.sensor_width, 2), 'fd': round(cam.data.dof.focus_distance, 3)}\n"
        "print('CAM_PROBE:' + json.dumps(d))\n"
    )
    res = subprocess.run(
        [str(blender_bin), "--background", "--factory-startup", "--python-expr", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    ln = next(line for line in res.stdout.splitlines() if line.startswith("CAM_PROBE:"))
    info = json.loads(ln.split("CAM_PROBE:", 1)[1])
    assert info["fit"] == "HORIZONTAL"
    assert info["sw"] == float(SENSOR_WIDTH_MM)
    assert 1.2 < info["fd"] < 3.2
