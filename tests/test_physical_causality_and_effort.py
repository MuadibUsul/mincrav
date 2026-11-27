"""Automated Verification Suite for Physical Causality, 3D Threat-Vector Shield IK & Laban Tool-Effort.

Covers:
1. Stimulus-to-Poise Causality (`Bottle vs Stoic Knight` -> `IGNORE_NUISANCE` bounce & zero flinch
   vs `Bottle vs Timid Civilian` -> `LIGHT_ABSORB_OR_STARTLE` duck/flinch).
2. Headless Blender 5.3 World-Matrix Proof of 3D Threat-Vector Defense:
   - Overhead Greatsword Cleave (`+62 deg`) -> Tower Shield dynamically elevates (`z >= 1.30m`)
     and tilts back `-42 deg` (`world_y.z >= 0.55` Roof-Block) protecting the head!
   - Horizontal Sword Slash (`+8 deg`) -> Upright Chest Shield-Wall (`z <= 1.02m`).
   - Nuisance Thrown Bottle -> Shield stays relaxed (`z <= 0.96m`), bottle bounces to floor (`z <= 0.14m`)!
3. Overwhelming Boss Impulse (`boss_iron_golem_20` slam vs agile `elven_ranger_v2` -> auto `dodge_roll` evasion!).
4. Laban *Weight* & Tool-Effort Biomechanics (`0.22kg` potion vs `4.40kg` greatsword vs `240kg` citadel gate).
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from pathlib import Path

import pytest

from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.motion.organic_synthesizer import synthesize_organic_clip_curves
from backend.motion.spring_secondary import build_mass_spring_profile
from backend.physics.affordance_db import resolve_actor_poise, resolve_door_mass_kg, resolve_prop_physics
from backend.physics.rigidbody_and_weather import solve_hinged_door_curve
from backend.vsdl.models import parse_vsdl_text


def test_1_nuisance_bottle_vs_knight_and_timid_villager() -> None:
    """A 0.22kg thrown bottle bounces harmlessly off a stoic knight (zero flinch) but startles a timid child!"""
    vsdl_knight = """
schema_version: "0.2.0"
project_id: test_causality_bottle_knight
film:
  title: Bottle vs Knight
  fps: 24
  duration_frames: 48
  resolution: [1280, 720]
assets:
  - id: courtyard
    uri: asset://environments/fortress_gate_011@1.0.0
    type: environment
  - id: knight
    uri: asset://characters/ardonia_knight_v2@2.0.0
    type: character
    rig_profile: voxel_humanoid_v2
  - id: kid
    uri: asset://characters/boy_explorer_001@1.0.0
    type: character
    rig_profile: voxel_humanoid_v1
  - id: shield
    uri: asset://props/prop_tower_shield_crest_08@1.0.0
    type: prop
  - id: bottle
    uri: asset://props/prop_potion_red_31@1.0.0
    type: prop
shots:
  - id: shot_001
    range: [0, 48]
    environment: courtyard
    camera:
      focal_length_mm: 35.0
      position: [2.8, -1.6, 1.45]
      look_at: [0.0, 0.0, 1.15]
    characters:
      - asset: kid
        instance_id: thrower_kid
        position: [0.0, -2.8, 0.0]
        yaw_deg: 0.0
        actions:
          - clip: idle
            range: [0, 48]
      - asset: knight
        instance_id: stoic_vanguard
        position: [0.0, 0.2, 0.0]
        yaw_deg: 180.0
        composure: stoic
        equipped_props:
          - asset: shield
            socket: hand_l
        actions:
          - clip: shield_block_impact
            range: [0, 48]
    events:
      - frame: 8
        end_frame: 20
        kind: throw_prop
        target: stoic_vanguard
        params:
          from_actor: thrower_kid
          prop_asset: bottle
          speed_m_s: 6.2
"""
    compiler = SceneCompiler(PROJECT_ROOT)
    out_k = compiler.compile(parse_vsdl_text(vsdl_knight))
    sm_k = out_k.shot_manifests[0]

    assert len(sm_k.projectiles) == 1
    proj_k = sm_k.projectiles[0]
    th_k = proj_k["threat_envelope"]
    assert th_k["causality_ratio"] < 0.08
    assert th_k["tier"] == "IGNORE_NUISANCE"
    assert th_k["defense_zone"] == "glance_only"
    assert proj_k["stick_after_hit"] is False

    # Naive `shield_block_impact` must be auto-downgraded to `idle` with zero root knockback!
    knight_ch = next(c for c in sm_k.characters if c["instance_id"] == "stoic_vanguard")
    assert knight_ch["actions"][0]["clip"] == "idle"
    assert any(d.code == "I_CAUSALITY_ADJUSTED" for d in out_k.diagnostics)
    recoil_pts = knight_ch["combat_recoil_root"]
    assert max(abs(r[2] - 0.2) for r in recoil_pts) == 0.0

    # Bottle must bounce off armor and land on the floor (`z <= 0.12m`) by frame 48!
    final_sample = proj_k["samples"][-1]
    assert final_sample[3] <= 0.12, f"Expected bounced bottle on floor, got z={final_sample[3]}"

    # Contrast: Exact same thrown bottle aimed at a `timid` unarmored child/civilian triggers `startle_duck`!
    vsdl_timid = vsdl_knight.replace("asset: knight", "asset: kid").replace("composure: stoic", "composure: timid").replace(
        """        equipped_props:
          - asset: shield
            socket: hand_l""",
        "        equipped_props: []",
    ).replace("clip: shield_block_impact", "clip: idle")
    out_t = compiler.compile(parse_vsdl_text(vsdl_timid))
    proj_t = out_t.shot_manifests[0].projectiles[0]
    th_t = proj_t["threat_envelope"]
    assert 0.08 <= th_t["causality_ratio"] < 0.35
    assert th_t["defense_zone"] == "startle_duck"
    timid_ch = next(c for c in out_t.shot_manifests[0].characters if c["instance_id"] == "stoic_vanguard")
    assert any(kf["bone"] == "arm_l" and kf["rot_deg"][0] >= 80.0 for kf in timid_ch["keyframes"])


@pytest.mark.slow
@pytest.mark.blender
def test_2_headless_blender_overhead_greatsword_roof_block_vs_horizontal(tmp_path: Path) -> None:
    """Verify inside Blender 5.3 that overhead greatsword cleave lifts shield to Roof-Block (`z >= 1.30m, slope <= -34 deg`)!"""
    cand_blender = PROJECT_ROOT / "runtime" / "blender" / "blender.exe"
    blender_exe = str(cand_blender) if cand_blender.is_file() else None
    if not blender_exe:
        pytest.skip("Portable Blender 5.3 not found")

    def _compile_shot(clip_att: str, extra_event_yaml: str = "") -> Path:
        vsdl = f"""
schema_version: "0.2.0"
project_id: test_roof_block
film:
  title: Directional Shield Proof
  fps: 24
  duration_frames: 40
  resolution: [640, 360]
assets:
  - id: courtyard
    uri: asset://environments/fortress_gate_011@1.0.0
    type: environment
  - id: attacker
    uri: asset://characters/ardonia_knight_v2@2.0.0
    type: character
    rig_profile: voxel_humanoid_v2
  - id: defender
    uri: asset://characters/crimson_champion_v2@2.0.0
    type: character
    rig_profile: voxel_humanoid_v2
  - id: greatsword
    uri: asset://props/prop_greatsword_iron_07@1.0.0
    type: prop
  - id: shield
    uri: asset://props/prop_tower_shield_crest_08@1.0.0
    type: prop
  - id: bottle
    uri: asset://props/prop_potion_red_31@1.0.0
    type: prop
shots:
  - id: shot_001
    range: [0, 40]
    environment: courtyard
    camera:
      focal_length_mm: 35.0
      position: [-2.8, 0.0, 1.45]
      look_at: [0.0, 0.0, 1.25]
    characters:
      - asset: attacker
        instance_id: att_knight
        position: [0.0, -1.42, 0.0]
        yaw_deg: 0.0
        equipped_props:
          - asset: greatsword
            socket: hand_r
            two_handed: true
        actions:
          - clip: {clip_att}
            range: [0, 40]
      - asset: defender
        instance_id: def_champ
        position: [0.0, 0.0, 0.0]
        yaw_deg: 180.0
        composure: stoic
        equipped_props:
          - asset: shield
            socket: hand_l
        actions:
          - clip: shield_block_impact
            range: [0, 40]
{extra_event_yaml}
"""
        comp = SceneCompiler(PROJECT_ROOT)
        out = comp.compile(parse_vsdl_text(vsdl))
        m_path = tmp_path / f"manifest_{clip_att}_{bool(extra_event_yaml)}.json"
        from dataclasses import asdict
        m_path.write_text(json.dumps(asdict(out.shot_manifests[0]), indent=2), encoding="utf-8")
        return m_path

    m_overhead = _compile_shot("heavy_overhead_strike")
    m_horiz = _compile_shot("sword_slash_combo")
    m_bottle = _compile_shot(
        "idle",
        extra_event_yaml="""    events:
      - frame: 6
        end_frame: 18
        kind: throw_prop
        target: def_champ
        params:
          from_actor: att_knight
          prop_asset: bottle
          speed_m_s: 6.0""",
    )

    probe_py = tmp_path / "probe_shield_vectors.py"
    report_json = tmp_path / "shield_report.json"
    probe_py.write_text(
        textwrap.dedent(
            f"""
            import json, sys
            from pathlib import Path
            import bpy
            from mathutils import Vector

            root = Path(r"{str(PROJECT_ROOT)}")
            sys.path.insert(0, str(root))
            from backend.ber.executor import execute_shot_manifest

            results = {{}}
            for label, mp in [
                ("overhead", Path(r"{str(m_overhead)}")),
                ("horiz", Path(r"{str(m_horiz)}")),
                ("bottle", Path(r"{str(m_bottle)}")),
            ]:
                data = json.loads(mp.read_text(encoding="utf-8"))
                out_d = Path(r"{str(tmp_path)}") / f"out_{{label}}"
                frames_d = out_d / "frames"
                frames_d.mkdir(parents=True, exist_ok=True)
                execute_shot_manifest(
                    manifest_path=mp,
                    project_root=root,
                    blend_out=out_d / "shot.blend",
                    frames_dir=frames_d,
                    inspection_out=out_d / "inspection.json",
                    only_frame=1,
                )
                sc = bpy.context.scene
                def_ch = next(c for c in data["characters"] if c["instance_id"] == "def_champ")
                th_list = def_ch.get("incoming_threats") or []
                f_imp = int(th_list[0]["impact_frame"]) if th_list else 18
                sc.frame_set(f_imp)
                bpy.context.view_layer.update()
                sh_mesh = next(o for o in sc.objects if o.name.startswith("def_champ_Eq_0"))
                sh_holder = sh_mesh.parent or sh_mesh
                mw = sh_holder.matrix_world
                pos = mw.translation
                y_dir = (mw.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
                proj_end_z = None
                proj_obj = bpy.data.objects.get("VAS_BallisticArrow_0")
                if proj_obj is not None:
                    sc.frame_set(40)
                    bpy.context.view_layer.update()
                    proj_end_z = float(proj_obj.matrix_world.translation.z)
                results[label] = {{
                    "impact_frame": f_imp,
                    "shield_z": round(float(pos.z), 4),
                    "world_y": [round(float(y_dir.x), 4), round(float(y_dir.y), 4), round(float(y_dir.z), 4)],
                    "proj_end_z": proj_end_z,
                }}

            Path(r"{str(report_json)}").write_text(json.dumps(results, indent=2), encoding="utf-8")
            """
        ).strip(),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(probe_py)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Blender probe failed:\n{proc.stdout}\n{proc.stderr}"
    rep = json.loads(report_json.read_text(encoding="utf-8"))

    # 1. Overhead Greatsword Cleave -> Shield rises high (`z >= 1.30m`) & tilts back (`world_y.z >= 0.55`, i.e. Roof-Block)!
    assert rep["overhead"]["shield_z"] >= 1.30, f"Expected Roof-Block z>=1.30m, got {rep['overhead']}"
    assert rep["overhead"]["world_y"][2] >= 0.55, f"Expected upward-sloped Roof-Block normal, got {rep['overhead']}"

    # 2. Horizontal Slash -> Upright chest-height shield wall (`z <= 1.02m`, `world_y.z <= 0.30`)!
    assert 0.72 <= rep["horiz"]["shield_z"] <= 1.02, f"Expected chest guard z, got {rep['horiz']}"
    assert 0.10 <= rep["horiz"]["world_y"][2] <= 0.32, f"Expected upright wall normal, got {rep['horiz']}"

    # 3. Nuisance Thrown Bottle -> Shield stays completely relaxed (`z <= 0.96m`) and bottle bounces to floor (`<= 0.14m`)!
    assert rep["bottle"]["shield_z"] <= 0.96, f"Knight should NOT raise shield for a bottle: {rep['bottle']}"
    assert rep["bottle"]["proj_end_z"] is not None and rep["bottle"]["proj_end_z"] <= 0.14


def test_3_overwhelming_golem_slam_triggers_agile_evasive_roll() -> None:
    """Colossal Iron Golem slam (`J ~ 148 N*s`) vs agile ranger (`S ~ 21 N*s`) auto-converts static block into lateral dodge_roll!"""
    vsdl_golem = """
schema_version: "0.2.0"
project_id: test_golem_evade
film:
  title: Golem vs Ranger
  fps: 24
  duration_frames: 48
  resolution: [1280, 720]
assets:
  - id: courtyard
    uri: asset://environments/fortress_gate_011@1.0.0
    type: environment
  - id: golem
    uri: asset://characters/iron_golem_boss_009@1.0.0
    type: character
    rig_profile: voxel_giant_boss_v1
  - id: ranger
    uri: asset://characters/elven_ranger_v2@2.0.0
    type: character
    rig_profile: voxel_humanoid_v2
shots:
  - id: shot_001
    range: [0, 48]
    environment: courtyard
    camera:
      focal_length_mm: 32.0
      position: [3.2, -2.0, 1.5]
      look_at: [0.0, 0.0, 1.3]
    characters:
      - asset: golem
        instance_id: iron_golem
        position: [0.0, -1.5, 0.0]
        yaw_deg: 0.0
        actions:
          - clip: heavy_overhead_strike
            range: [0, 48]
      - asset: ranger
        instance_id: agile_ranger
        position: [0.0, 0.0, 0.0]
        yaw_deg: 180.0
        actions:
          - clip: shield_block_impact
            range: [0, 48]
"""
    out = SceneCompiler(PROJECT_ROOT).compile(parse_vsdl_text(vsdl_golem))
    ranger = next(c for c in out.shot_manifests[0].characters if c["instance_id"] == "agile_ranger")
    th = ranger["incoming_threats"][0]
    assert th["causality_ratio"] >= 0.85
    assert th["tier"] == "OVERWHELM_EVADE_OR_CRUSH"
    assert th["defense_zone"] == "evasive_roll"
    assert ranger["actions"][0]["clip"] == "dodge_roll"
    assert any(d.code == "I_CAUSALITY_ADJUSTED" for d in out.diagnostics)

    # Verify lateral displacement > 1.20m perpendicular to Y-axis attack line!
    end_xyz = ranger["combat_recoil_root"][-1]
    assert abs(end_xyz[1]) >= 1.20, f"Expected lateral evasive roll >=1.20m along X, got {end_xyz}"


def test_4_laban_tool_effort_mass_kinematics_and_heavy_door_stiction() -> None:
    """Verify continuous tool-mass scaling across AffordanceDB, 2nd-order Springs, Strike Anticipation & Door Stiction."""
    p_bottle = resolve_prop_physics("prop_potion_red_31")
    p_sword = resolve_prop_physics("prop_sword_iron_26")
    p_gsword = resolve_prop_physics("prop_greatsword_iron_07")
    p_tshield = resolve_prop_physics("prop_tower_shield_crest_08")

    assert p_bottle.mass_kg < 0.35 and p_bottle.effort_load < 0.10
    assert 1.1 <= p_sword.mass_kg <= 1.8 and 0.35 <= p_sword.effort_load <= 0.70
    assert p_gsword.mass_kg >= 4.0 and p_gsword.effort_load >= 1.80
    assert p_tshield.mass_kg >= 7.0

    sp_light = build_mass_spring_profile(p_bottle.mass_kg)
    sp_heavy = build_mass_spring_profile(p_gsword.mass_kg)
    assert sp_light.freq_hz >= 4.0
    assert sp_heavy.freq_hz <= 2.35
    assert sp_heavy.inertia_gain > sp_light.inertia_gain

    c_light = synthesize_organic_clip_curves("heavy_overhead_strike", 32, fps=24, effort_load=p_bottle.effort_load)
    c_heavy = synthesize_organic_clip_curves("heavy_overhead_strike", 32, fps=24, effort_load=p_gsword.effort_load)
    # Heavy greatsword must exhibit stronger counter-balance torso lean and deeper wind-up coil!
    assert min(c_heavy["torso"][0]) < min(c_light["torso"][0]) - 6.0
    assert max(c_heavy["arm_r"][0]) > max(c_light["arm_r"][0]) + 8.0

    # 240kg citadel gate holds static friction longer than 42kg wooden cabin door!
    m_cabin = resolve_door_mass_kg("cabin_wood_001", "cabin.front_door")
    m_citadel = resolve_door_mass_kg("castle_courtyard_004", "citadel.iron_gate")
    assert m_cabin <= 45.0 and m_citadel >= 200.0
    curve_light = solve_hinged_door_curve(1, 41, 80.0, door_mass_kg=m_cabin)
    curve_heavy = solve_hinged_door_curve(1, 41, 80.0, door_mass_kg=m_citadel)
    # At 25% of duration (frame 11), light cabin door has already swung open while 240kg iron gate is still breaking stiction!
    ang_light_f11 = dict(curve_light)[11]
    ang_heavy_f11 = dict(curve_heavy)[11]
    assert ang_light_f11 > ang_heavy_f11 + 6.0
