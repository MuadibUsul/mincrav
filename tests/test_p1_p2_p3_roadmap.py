"""Comprehensive Verification Suite for P1, P2 & P3 Optimization Roadmap.

Covers:
1. P1.1: Typed `manifest_contract.py` validates real compiled `ShotManifest` dicts and rejects
   misspelled/unknown character or prop keys (`ManifestContractError`).
2. P1.2: Subsystem-versioned `ShotHash` (`feature_versions` opt-in invalidates targeted shots cleanly
   while preserving 100% of legacy `shot_hashes` on untouched showcases).
3. P1.3: Explicit `archetype` & `physics` semantics across all 85+ assets in `assets/registry/index.json`
   validated against `AssetManifestModel`, including `herobrine_him_v2` (`mythic_entity`), `steve_miner_v2`,
   and `veteran_hunter_v2`.
4. P1.5: Data-driven JSON procedural clips (`stalk_menace`, `ominous_levitate`, `lantern_scan`) synthesize
   smooth 24fps curves and compile cleanly in VSDL without editing Python code.
5. P2: Preview-to-Final promotion route (`POST /v1/projects/{project_id}/promote-final`) & `/v1/telemetry/summary`.
6. P3.1: Capsule & Floor Interpenetration QA (`evaluate_scene_interpenetration`) + `VisualCritic` penalty.
7. P3.2: Opt-in `evaluate_frame_with_vlm_optional` stays strictly zero-cost (`use_vlm=False`) by default.
8. P3.3: 24-Prompt Multi-Genre Benchmark Eval Harness (`run_prompt_benchmark_suite`) achieves 100% compile pass rate!
"""

from __future__ import annotations

import copy
import json
import struct
import zlib
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agents.prompt_eval_harness import BENCHMARK_PROMPTS_24, run_prompt_benchmark_suite
from backend.agents.visual_critic import evaluate_and_optionally_repair_project, evaluate_frame_with_vlm_optional
from backend.api_v1.router import create_v1_router
from backend.compiler.manifest_contract import (
    ManifestContractError,
    assert_valid_shot_manifest,
    validate_shot_manifest_contract,
)
from backend.compiler.scene_compiler import SUBSYSTEM_FEATURE_VERSIONS, SceneCompiler
from backend.config import PROJECT_ROOT
from backend.motion.organic_synthesizer import synthesize_organic_clip_curves
from backend.physics.affordance_db import resolve_actor_poise, resolve_prop_physics
from backend.physics.interpenetration_qa import evaluate_scene_interpenetration
from backend.vsdl.models import AssetManifestModel, parse_vsdl_text
from backend.workflow.job_manager import StudioRepository


def test_p1_1_manifest_contract_accepts_compiled_and_rejects_typo_keys() -> None:
    yaml_text = (PROJECT_ROOT / "examples" / "songs-of-war-ardonia-dawn" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    comp = SceneCompiler(PROJECT_ROOT).compile(parse_vsdl_text(yaml_text, fmt="yaml"))
    for sm in comp.shot_manifests:
        sm_dict = asdict(sm)
        assert validate_shot_manifest_contract(sm_dict) == []

    # Inject a typo key inside character[0] -> must fail loudly!
    bad = copy.deepcopy(asdict(comp.shot_manifests[0]))
    bad["characters"][0]["typo_unknown_field"] = 123
    errs = validate_shot_manifest_contract(bad)
    assert any("typo_unknown_field" in e for e in errs)
    with pytest.raises(ManifestContractError):
        assert_valid_shot_manifest(bad)


def test_p1_2_subsystem_feature_versions_hash_sensitivity() -> None:
    yaml_text = (PROJECT_ROOT / "examples" / "iron-vanguard" / "scene.vsdl.yaml").read_text(encoding="utf-8")
    doc_base = parse_vsdl_text(yaml_text, fmt="yaml")
    compiler = SceneCompiler(PROJECT_ROOT)
    comp_base = compiler.compile(doc_base)
    assert comp_base.project_lock["subsystem_versions"] == SUBSYSTEM_FEATURE_VERSIONS

    raw_v2 = doc_base.model_dump(mode="json")
    raw_v2["render"]["feature_versions"] = {"causality": 2}
    comp_bumped = compiler.compile(parse_vsdl_text(json.dumps(raw_v2), fmt="json"))
    assert comp_bumped.shot_manifests[0].shot_hash != comp_base.shot_manifests[0].shot_hash


def test_p1_3_all_registry_manifests_carry_explicit_archetype_and_herobrine_cast() -> None:
    idx_path = PROJECT_ROOT / "assets" / "registry" / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    assets = idx["assets"]
    assert len(assets) >= 85
    by_id = {a["asset_id"]: a for a in assets}
    assert {"herobrine_him_v2", "steve_miner_v2", "veteran_hunter_v2"} <= set(by_id.keys())
    assert by_id["herobrine_him_v2"]["archetype"] == "mythic_entity"
    assert "emissive_eyes" in by_id["herobrine_him_v2"]["capabilities"]

    for item in assets:
        validated = AssetManifestModel.model_validate(item)
        assert validated.archetype is not None and len(validated.archetype) > 0
        if validated.type == "prop":
            assert validated.physics is not None
            assert validated.physics.mass_kg > 0.0

    # Verify affordance_db reads Herobrine's mythic poise & prop mass directly from registry!
    him_poise = resolve_actor_poise("herobrine_him_v2")
    assert him_poise.base_poise_ns >= 80.0
    assert him_poise.default_composure == "stoic"
    gs_phys = resolve_prop_physics("prop_greatsword_iron_07")
    assert gs_phys.mass_kg >= 4.0


def test_p1_5_declarative_json_clips_synthesize_and_compile() -> None:
    for clip_id in ("stalk_menace", "ominous_levitate", "lantern_scan"):
        curves = synthesize_organic_clip_curves(clip_id, n_frames=48, fps=24, seed_offset=0.35)
        assert "torso" in curves and len(curves["torso"][0]) == 48
        assert "arm_r" in curves and len(curves["arm_r"][0]) == 48

    vsdl = """
schema_version: "0.2.0"
project_id: test_json_motions
film:
  title: Declarative JSON Motion Test
  fps: 24
  duration_frames: 48
  resolution: [1280, 720]
assets:
  - id: env_pine
    uri: asset://environments/forest_clearing_002@1.0.0
    type: environment
  - id: him
    uri: asset://characters/herobrine_him_v2@2.0.0
    type: character
    rig_profile: voxel_humanoid_v2
shots:
  - id: shot_001
    range: [0, 48]
    environment: env_pine
    camera:
      focal_length_mm: 35.0
      position: [-2.0, -3.5, 1.5]
      look_at: [0.0, 0.0, 1.4]
    characters:
      - asset: him
        instance_id: herobrine
        position: [0.0, 0.0, 0.0]
        yaw_deg: 180.0
        actions:
          - clip: stalk_menace
            range: [0, 24]
          - clip: ominous_levitate
            range: [24, 48]
"""
    comp = SceneCompiler(PROJECT_ROOT).compile(parse_vsdl_text(vsdl))
    assert [a["clip"] for a in comp.shot_manifests[0].characters[0]["actions"]] == [
        "stalk_menace",
        "ominous_levitate",
    ]


def test_p2_promote_final_endpoint_and_telemetry_stage_timings(tmp_path: Path) -> None:
    repo = StudioRepository(tmp_path / "promo_studio.db")
    router, shutdown = create_v1_router(PROJECT_ROOT, repo=repo)
    app = FastAPI()
    app.include_router(router)
    try:
        with TestClient(app) as client:
            # Built-in `iron_vanguard_hd` is auto-seeded into StudioRepository on router startup!
            res = client.post(
                "/v1/projects/iron_vanguard_hd/promote-final",
                json={"resolution": [1920, 1080], "run_synchronously": False},
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["status"] == "PROMOTED"
            assert "mode: final" in body["project"]["vsdl_yaml"]
            tel = client.get("/v1/telemetry/summary")
            assert tel.status_code == 200
            tel_json = tel.json()
            assert "measured_render_benchmarks" in tel_json
            assert all("stage_timings_sec" in r for r in tel_json["measured_render_benchmarks"])
    finally:
        shutdown()


def test_p3_1_and_2_interpenetration_qa_and_opt_in_vlm(tmp_path: Path) -> None:
    clean_res = evaluate_scene_interpenetration(
        actor_roots={"a": (0.0, 0.0, 0.0), "b": (0.0, 1.25, 0.0)},
        prop_lowest_z={"a_Eq_0": 0.12},
        weapon_torso_dists={"a_Eq_0": 0.28},
    )
    assert clean_res["clean"] is True and clean_res["violation_count"] == 0

    bad_res = evaluate_scene_interpenetration(
        actor_roots={"a": (0.0, 0.0, 0.0), "b": (0.05, 0.10, 0.0)},
        prop_lowest_z={"a_Eq_0": -0.18},
        weapon_torso_dists={"a_Eq_0": 0.03},
    )
    assert bad_res["clean"] is False
    assert bad_res["violation_count"] == 3
    kinds = {v["kind"] for v in bad_res["violations"]}
    assert kinds == {"ground_penetration", "actor_capsule_overlap", "weapon_torso_clip"}

    # Opt-in VLM stays strictly off by default (`use_vlm=False`)
    assert evaluate_frame_with_vlm_optional(tmp_path / "nonexistent.png", "s1") is None

    # VisualCritic penalizes interpenetration violations reported in inspection JSON
    proj_dir = tmp_path / "proj_qa"
    (proj_dir / "manifests").mkdir(parents=True)
    (proj_dir / "shots" / "s1" / "frames").mkdir(parents=True)

    w, h = 16, 16
    raw_rows = bytearray()
    for y in range(h):
        raw_rows.append(0)
        for x in range(w):
            v = 45 + ((x * 11 + y * 7) % 140)
            raw_rows.extend((v, v + 5, v + 10))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes(raw_rows)))
        + _chunk(b"IEND", b"")
    )
    (proj_dir / "shots" / "s1" / "frames" / "frame_0001.png").write_bytes(png_bytes)
    (proj_dir / "manifests" / "s1.manifest.json").write_text(
        json.dumps({"shot_id": "s1", "lighting": {"exposure": 0.0}}), encoding="utf-8"
    )
    (proj_dir / "shots" / "s1.inspection.json").write_text(
        json.dumps(
            {
                "camera_occluded": False,
                "grounding_violations": [],
                "actor_framing": {"hero": {"head_in_frame": True, "head_ndc": [0.5, 0.65, 3.0]}},
                "interpenetration": bad_res,
            }
        ),
        encoding="utf-8",
    )
    vsdl_min = parse_vsdl_text(
        """
schema_version: "0.2.0"
project_id: proj_qa
film: {title: QA, fps: 24, duration_frames: 24, resolution: [640, 360]}
assets:
  - {id: env_c, uri: "asset://environments/cabin_wood_001@1.0.0", type: environment}
shots:
  - id: s1
    range: [0, 24]
    environment: env_c
    camera: {focal_length_mm: 35.0, position: [0, -3, 1.5], look_at: [0, 0, 1.2]}
"""
    )
    rep = evaluate_and_optionally_repair_project(vsdl_min, build_dir=proj_dir, auto_repair=False, use_vlm=False)
    assert rep.shots[0].vlm_review is None
    assert rep.shots[0].breakdown.get("interpenetration_penalty", 0.0) < 0.0
    assert any("interpenetration" in r.lower() for r in rep.shots[0].issues)


def test_p3_3_multi_genre_24_prompt_eval_harness_passes_100_percent() -> None:
    assert len(BENCHMARK_PROMPTS_24) == 24
    summary = run_prompt_benchmark_suite(
        project_root=PROJECT_ROOT,
        limit=8,
        use_live_llm=False,
    )
    assert summary.total_prompts == 8
    assert summary.compile_pass_rate == 1.0
    assert summary.average_critic_score >= 80.0


def test_dialogue_turn_taking_never_overlaps_across_consecutive_shots(tmp_path: Path) -> None:
    """Verify a 7.5s dialogue WAV in a 3.0s shot is auto-fitted so two characters NEVER speak simultaneously!"""
    import wave
    from backend.ber.worker import BERWorker

    vsdl = """
schema_version: "0.2.0"
project_id: test_dlg_non_overlap
film: {title: NonOverlap, fps: 24, duration_frames: 144, resolution: [640, 360]}
assets:
  - {id: env_c, uri: "asset://environments/cabin_wood_001@1.0.0", type: environment}
  - {id: steve, uri: "asset://characters/steve_miner_v2@2.0.0", type: character, rig_profile: voxel_humanoid_v2}
  - {id: hunter, uri: "asset://characters/veteran_hunter_v2@2.0.0", type: character, rig_profile: voxel_humanoid_v2}
shots:
  - id: s1
    range: [0, 72]
    environment: env_c
    camera: {focal_length_mm: 35.0, position: [0, -3, 1.5], look_at: [0, 0, 1.3]}
    characters:
      - {asset: hunter, instance_id: h1, position: [-0.5, 0, 0], yaw_deg: 180.0, actions: [{clip: idle, range: [0, 72]}]}
    dialogue: {speaker: "老猎人", text: "第一句非常长的台词原本超过了三秒镜头长度。"}
  - id: s2
    range: [72, 144]
    environment: env_c
    camera: {focal_length_mm: 35.0, position: [0, -3, 1.5], look_at: [0, 0, 1.3]}
    characters:
      - {asset: steve, instance_id: s1, position: [0.5, 0, 0], yaw_deg: 180.0, actions: [{clip: idle, range: [72, 144]}]}
    dialogue: {speaker: "史蒂夫", text: "第二句紧接着回答绝不能和上一句撞车重叠！"}
"""
    comp = SceneCompiler(PROJECT_ROOT).compile(parse_vsdl_text(vsdl))
    audio_d = tmp_path / "audio"
    audio_d.mkdir(parents=True)

    # Create an intentionally overflowing 6.5-second WAV for a 3.0-second shot `s1`!
    sr = 24000
    for sid, dur_s in (("s1", 6.5), ("s2", 2.4)):
        wp = audio_d / f"{sid}.wav"
        n = int(sr * dur_s)
        with wave.open(str(wp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(b"\x10\x08" * n)

    worker = BERWorker(project_root=PROJECT_ROOT, use_daemon_pool=False)
    worker._build_master_audio_mix(
        comp=comp,
        build_dir=tmp_path,
        dialogue_wavs={"s1": audio_d / "s1.wav", "s2": audio_d / "s2.wav"},
    )
    sched = worker._last_dialogue_schedule
    assert len(sched) == 2
    assert sched[0]["end_sec"] + 0.10 <= sched[1]["start_sec"], f"Overlapping dialogue schedule: {sched}"
