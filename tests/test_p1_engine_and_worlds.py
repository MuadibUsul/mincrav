"""P1 Verification Suite: Native Voxel Generator Greedy Meshing, Minecraft Importer, 30 Motions, DAG & Workflow."""

from __future__ import annotations

import yaml
import pytest
from pathlib import Path

from backend.compiler.scene_compiler import CompilationError, SceneCompiler
from backend.config import PROJECT_ROOT
from backend.vsdl.models import VSDLDocument, load_vsdl_file
from backend.workflow.job_manager import StudioRepository, WorkflowState
from backend.world.minecraft_importer import ImporterSecurityError, MinecraftWorldImporter
from backend.world.voxel_generator import NativeVoxelGenerator, VoxelGrid


class TestNativeVoxelGeneratorAndGreedyMeshing:
    def test_greedy_meshing_reduces_coplanar_faces_substantially(self) -> None:
        grid = VoxelGrid(voxel_size_m=0.25)
        # Solid 8x8x1 slab has 64 top + 64 bottom + 32 side = 160 exposed voxel faces,
        # which greedy meshing merges into exactly 6 quads!
        grid.fill_box(0, 0, 0, 7, 7, 0, "stone_brick")
        res = grid.greedy_mesh()
        assert res.voxel_count == 64
        assert res.raw_exposed_faces == 160
        assert res.merged_quad_count == 6
        assert res.compression_ratio < 0.05

    def test_parametric_cabin_grammar_exports_valid_obj_and_anchors(self, tmp_path: Path) -> None:
        _, mesh = NativeVoxelGenerator.build_from_grammar(
            {
                "voxel_size_m": 0.25,
                "primitives": [
                    {"kind": "ground", "radius_x": 10, "radius_y": 10, "material": "grass"},
                    {"kind": "path", "x0": -1, "y0": -10, "x1": 1, "y1": -1, "material": "cobble"},
                    {"kind": "cabin", "half_width": 4, "depth": 6, "height": 5},
                    {"kind": "tree", "x": -7, "y": -4, "height": 7},
                ],
            }
        )
        assert "front_door" in mesh.anchors
        assert "door_handle" in mesh.anchors
        obj_p, mtl_p = NativeVoxelGenerator.export_obj_mtl(mesh, tmp_path / "gen_cabin.obj")
        assert obj_p.is_file() and mtl_p.is_file()
        assert mesh.merged_quad_count < mesh.raw_exposed_faces


class TestMinecraftWorldImporter:
    def test_minecraft_obj_yup_to_zup_normalization_and_noncommercial_default(self, tmp_path: Path) -> None:
        src_obj = tmp_path / "mineways_chunk.obj"
        mtl_file = tmp_path / "mineways.mtl"
        mtl_file.write_text("newmtl stone\nKd 0.5 0.5 0.5\n", encoding="utf-8")
        # Cube of height Y=2 in Minecraft Y-up space -> becomes Z height=2.0m in VSDL Z-up!
        src_obj.write_text(
            "mtllib mineways.mtl\n"
            "usemtl stone\n"
            "v 0 0 0\nv 1 0 0\nv 1 2 0\nv 0 2 0\n"
            "f 1 2 3 4\n",
            encoding="utf-8",
        )
        proj_copy = tmp_path / "proj"
        (proj_copy / "assets" / "registry").mkdir(parents=True)
        imp = MinecraftWorldImporter(proj_copy)
        res = imp.import_obj_region(
            src_obj,
            asset_id="mc_test_chunk_01",
            anchors={"front_door": {"position": [0.0, -1.0, 0.0]}},
        )
        assert res.bounds_m[2] == pytest.approx(2.0)
        assert res.commercial_use is False
        assert "front_door" in res.anchors

    def test_minecraft_importer_blocks_mtl_path_traversal(self, tmp_path: Path) -> None:
        src_obj = tmp_path / "evil.obj"
        evil_mtl = tmp_path / "evil.mtl"
        evil_mtl.write_text("newmtl bad\nmap_Kd ../../Windows/win.ini\n", encoding="utf-8")
        src_obj.write_text("mtllib evil.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
        imp = MinecraftWorldImporter(tmp_path)
        with pytest.raises(ImporterSecurityError):
            imp.import_obj_region(src_obj, asset_id="evil_chunk")


class TestP1CompilerDAGAndWorkflow:
    def test_red_door_30s_vsdl_compiles_with_props_dialogue_and_dag_closure(self) -> None:
        rd_path = PROJECT_ROOT / "examples" / "red-door" / "scene.vsdl.yaml"
        doc = load_vsdl_file(rd_path)
        assert doc.film.duration_frames == 720
        assert len(doc.shots) == 4
        comp = SceneCompiler(PROJECT_ROOT).compile(doc, require_commercial_safe=True)
        assert len(comp.timeline_ir.subtitles) == 4

        # Mutating only shot_002 invalidates shot_002 + film_composite, NOT shot_001/003/004!
        inv_s2 = comp.invalidated_nodes_for(["shot_002"])
        assert inv_s2 == {"shot_002", "film_composite"}

        # Mutating shared character asset `asset:boy` invalidates ALL 4 shots + film_composite!
        inv_boy = comp.invalidated_nodes_for(["asset:boy"])
        assert {"shot_001", "shot_002", "shot_003", "shot_004", "film_composite"}.issubset(inv_boy)

    def test_cross_environment_and_cross_character_reuse_across_mvp_library(self) -> None:
        rd_raw = yaml.safe_load((PROJECT_ROOT / "examples" / "red-door" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
        rd_raw["assets"][0]["uri"] = "asset://characters/mage_scholar_003@1.0.0"
        rd_raw["assets"][1]["uri"] = "asset://environments/snowy_outpost_008@1.0.0"
        comp = SceneCompiler(PROJECT_ROOT).compile(VSDLDocument.model_validate(rd_raw))
        assert comp.project_lock["assets"]["boy"]["asset_id"] == "mage_scholar_003"
        assert comp.project_lock["assets"]["cabin"]["asset_id"] == "snowy_outpost_008"

    def test_workflow_state_machine_and_idempotent_job_dedup(self, tmp_path: Path) -> None:
        repo = StudioRepository(tmp_path / "studio.db")
        proj = repo.create_project("State Test")
        pid = proj["project_id"]
        assert proj["state"] == WorkflowState.CREATED.value

        repo.transition_state(pid, WorkflowState.PLANNING)
        repo.transition_state(pid, WorkflowState.COMPILING)
        repo.transition_state(pid, WorkflowState.PREVIEW_RENDERING)
        repo.transition_state(pid, WorkflowState.REVIEW)

        with pytest.raises(ValueError, match="Invalid workflow state transition"):
            repo.transition_state(pid, WorkflowState.CREATED)

        j1, reused1 = repo.create_or_reuse_job(pid, 1, "preview", "hash_abc")
        j2, reused2 = repo.create_or_reuse_job(pid, 1, "preview", "hash_abc")
        assert reused1 is False
        assert reused2 is True
        assert j1["job_id"] == j2["job_id"]
