"""P0 Verification Suite for VSDL 0.1.0, SceneCompiler, DAG Shot Cache, BER Sandbox & `vas` CLI."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from backend.ber.executor import _safe_asset_path
from backend.cli.vas import run_cli
from backend.compiler.scene_compiler import CompilationError, SceneCompiler
from backend.config import PROJECT_ROOT
from backend.vsdl.models import VSDLDocument, export_json_schemas, load_vsdl_file

SLICE_YAML = PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml"


class TestVSDLSchemaAndNegativeCases:
    def test_export_json_schemas(self, tmp_path: Path) -> None:
        v_s, a_s = export_json_schemas(tmp_path)
        assert v_s.is_file() and a_s.is_file()
        assert "VSDLDocument" in v_s.read_text(encoding="utf-8") or "shots" in v_s.read_text(encoding="utf-8")

    def test_valid_vertical_slice_parses_and_compiles(self) -> None:
        doc = load_vsdl_file(SLICE_YAML)
        assert doc.film.duration_frames == 360
        assert doc.film.fps == 24
        assert len(doc.shots) == 3

        comp = SceneCompiler(PROJECT_ROOT).compile(doc)
        assert len(comp.shot_manifests) == 3
        assert comp.license_manifest["all_commercial_safe"] is True

    def test_reject_duration_over_1440_frames(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["film"]["duration_frames"] = 1441
        raw["shots"][-1]["range"] = [240, 1441]
        with pytest.raises(ValidationError):
            VSDLDocument.model_validate(raw)

    def test_reject_overlapping_or_gapped_shot_ranges(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["shots"][1]["range"] = [110, 240]
        with pytest.raises(ValidationError, match="Non-contiguous"):
            VSDLDocument.model_validate(raw)

    def test_reject_unversioned_asset_uri(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["assets"][0]["uri"] = "asset://characters/boy_explorer_001"
        with pytest.raises(ValidationError, match="lock version"):
            VSDLDocument.model_validate(raw)

    def test_reject_character_without_rig_profile(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["assets"][0]["rig_profile"] = None
        with pytest.raises(ValidationError, match="rig_profile"):
            VSDLDocument.model_validate(raw)

    def test_compiler_rejects_unsupported_motion_clip(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["shots"][0]["characters"][0]["actions"][0]["clip"] = "backflip_triple_spin"
        doc = VSDLDocument.model_validate(raw)
        with pytest.raises(CompilationError) as exc_info:
            SceneCompiler(PROJECT_ROOT).compile(doc)
        assert any(d.code == "E_UNSUPPORTED_MOTION_CLIP" for d in exc_info.value.diagnostics)

    def test_compiler_rejects_unknown_anchor(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["shots"][1]["characters"][0]["actions"][1]["target_anchor"] = "cabin.nonexistent_knob"
        doc = VSDLDocument.model_validate(raw)
        with pytest.raises(CompilationError) as exc_info:
            SceneCompiler(PROJECT_ROOT).compile(doc)
        assert any(d.code == "E_ANCHOR_NOT_FOUND" for d in exc_info.value.diagnostics)

    def test_compiler_rejects_interactive_clip_missing_anchor(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["shots"][2]["characters"][0]["actions"][0]["target_anchor"] = None
        doc = VSDLDocument.model_validate(raw)
        with pytest.raises(CompilationError) as exc_info:
            SceneCompiler(PROJECT_ROOT).compile(doc)
        assert any(d.code == "E_MISSING_REQUIRED_ANCHOR" for d in exc_info.value.diagnostics)

    def test_compiler_rejects_broken_actor_continuity(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["assets"].append(
            {
                "id": "ranger",
                "uri": "asset://characters/ranger_002@1.0.0",
                "type": "character",
                "rig_profile": "voxel_humanoid_v1",
            }
        )
        # Same instance_id `actor_boy` illegally switches asset mid-film
        raw["shots"][2]["characters"][0]["asset"] = "ranger"
        doc = VSDLDocument.model_validate(raw)
        with pytest.raises(CompilationError) as exc_info:
            SceneCompiler(PROJECT_ROOT).compile(doc)
        assert any(d.code == "E_ACTOR_CONTINUITY_BROKEN" for d in exc_info.value.diagnostics)


class TestDeterminismCacheAndCrossRig:
    def test_deterministic_compilation_and_isolated_shot2_hash_invalidation(self) -> None:
        raw_a = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw_b = copy.deepcopy(raw_a)

        comp_1 = SceneCompiler(PROJECT_ROOT).compile(VSDLDocument.model_validate(raw_a))
        comp_2 = SceneCompiler(PROJECT_ROOT).compile(VSDLDocument.model_validate(raw_b))
        assert comp_1.project_lock["shot_hashes"] == comp_2.project_lock["shot_hashes"]

        # Mutate ONLY Shot 2's camera focal length & position
        raw_b["shots"][1]["camera"]["focal_length_mm"] = 42.0
        raw_b["shots"][1]["camera"]["position"] = [1.65, -2.75, 1.62]
        comp_mut = SceneCompiler(PROJECT_ROOT).compile(VSDLDocument.model_validate(raw_b))

        h_orig = comp_1.project_lock["shot_hashes"]
        h_mut = comp_mut.project_lock["shot_hashes"]
        assert h_mut["shot_001"] == h_orig["shot_001"]
        assert h_mut["shot_002"] != h_orig["shot_002"]
        assert h_mut["shot_003"] == h_orig["shot_003"]

    def test_cross_character_motion_reuse_on_ranger_002(self) -> None:
        raw = yaml.safe_load(SLICE_YAML.read_text(encoding="utf-8"))
        raw["assets"][0]["uri"] = "asset://characters/ranger_002@1.0.0"
        comp = SceneCompiler(PROJECT_ROOT).compile(VSDLDocument.model_validate(raw))
        assert comp.project_lock["assets"]["boy"]["asset_id"] == "ranger_002"

    def test_ber_asset_sandbox_blocks_path_traversal(self) -> None:
        with pytest.raises(PermissionError, match="Blocked asset path"):
            _safe_asset_path(PROJECT_ROOT, "config.json")
        with pytest.raises(PermissionError, match="Blocked asset path"):
            _safe_asset_path(PROJECT_ROOT, "assets/../config.json")


class TestVASAgentCLI:
    def test_vas_cli_camera_edit_and_undo_redo_roundtrip(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        temp_vsdl = tmp_path / "scene.vsdl.yaml"
        shutil.copy2(SLICE_YAML, temp_vsdl)

        assert run_cli(["--json", "shot", "list", "--project", str(temp_vsdl)]) == 0
        out_orig = json.loads(capsys.readouterr().out)
        orig_h2 = out_orig["shots"][1]["shot_hash"]

        # Edit shot_002 camera via CLI
        assert run_cli(
            ["--json", "shot", "set-camera", "--project", str(temp_vsdl), "--shot", "shot_002", "--fov", "44.0"]
        ) == 0
        out_upd = json.loads(capsys.readouterr().out)
        assert out_upd["new_shot_hash"] != orig_h2
        assert out_upd["all_shot_hashes"]["shot_001"] == out_orig["shots"][0]["shot_hash"]
        assert out_upd["all_shot_hashes"]["shot_003"] == out_orig["shots"][2]["shot_hash"]

        # Undo restores exact original shot_002 hash!
        assert run_cli(["--json", "session", "undo", "--project", str(temp_vsdl)]) == 0
        capsys.readouterr()
        assert run_cli(["--json", "shot", "list", "--project", str(temp_vsdl)]) == 0
        out_undone = json.loads(capsys.readouterr().out)
        assert out_undone["shots"][1]["shot_hash"] == orig_h2

        # Redo re-applies the camera edit!
        assert run_cli(["--json", "session", "redo", "--project", str(temp_vsdl)]) == 0
        capsys.readouterr()
        assert run_cli(["--json", "shot", "list", "--project", str(temp_vsdl)]) == 0
        out_redone = json.loads(capsys.readouterr().out)
        assert out_redone["shots"][1]["shot_hash"] == out_upd["new_shot_hash"]
