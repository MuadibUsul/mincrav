"""E2E Verification Suite for Minecraft Java Anvil (`.mca`) + Mineways (`.mwscript` / `.obj`) -> Blender `.blend` Workflow."""

from __future__ import annotations

import shutil
from pathlib import Path

from backend.cli.vas import run_cli
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.vsdl.models import VSDLDocument
from backend.world.anvil_reader import MinecraftAnvilReader, write_sample_anvil_world
from backend.world.minecraft_importer import MinecraftWorldImporter


class TestMinecraftAndMinewaysWorkflow:
    def test_anvil_mca_save_reader_extracts_blocks_lights_and_door_anchors(self, tmp_path: Path) -> None:
        sample_save = write_sample_anvil_world(tmp_path / "SampleMCWorld")
        assert (sample_save / "level.dat").is_file()
        assert (sample_save / "region" / "r.0.0.mca").is_file()

        reader = MinecraftAnvilReader(sample_save)
        summary = reader.extract_region_to_mesh(bbox=(0, 64, 0, 15, 75, 15))
        assert summary.non_air_blocks > 100
        assert len(summary.emissive_lights) >= 1
        assert len(summary.door_positions) >= 1
        assert summary.mesh is not None
        assert "front_door" in summary.mesh.anchors
        assert "door_handle" in summary.mesh.anchors
        assert summary.mesh.merged_quad_count < summary.mesh.raw_exposed_faces

    def test_mineways_mwscript_generator_syntax(self, tmp_path: Path) -> None:
        script_txt = MinecraftWorldImporter.build_mwscript(
            world_path=tmp_path / "MyWorld",
            bbox=(-20, 60, -20, 20, 100, 20),
            export_obj_path=tmp_path / "out.obj",
        )
        assert "Set render type: Wavefront OBJ absolute indices" in script_txt
        assert "Selection location: -20, 60, -20 to 20, 100, 20" in script_txt
        assert "Export for rendering:" in script_txt

    def test_full_anvil_save_to_blender_scene_and_vsdl_compilation(self, tmp_path: Path) -> None:
        # Prepare isolated workspace referencing portable Blender + motion/character registry
        shutil.copy2(PROJECT_ROOT / "config.json", tmp_path / "config.json")
        shutil.copytree(PROJECT_ROOT / "assets" / "registry", tmp_path / "assets" / "registry")
        shutil.copytree(PROJECT_ROOT / "assets" / "motions", tmp_path / "assets" / "motions")
        shutil.copytree(PROJECT_ROOT / "assets" / "characters", tmp_path / "assets" / "characters")
        shutil.copytree(PROJECT_ROOT / "backend" / "blender_scripts", tmp_path / "backend" / "blender_scripts")

        # Point config's portable blender check via symlink/junction or use real PROJECT_ROOT importer on isolated asset_id
        sample_save = write_sample_anvil_world(tmp_path / "MyJavaSave")
        imp = MinecraftWorldImporter(PROJECT_ROOT)
        asset_id = "mc_test_anvil_outpost"
        try:
            res = imp.import_world_save(
                world_dir=sample_save,
                asset_id=asset_id,
                bbox=(0, 64, 0, 15, 75, 15),
                mood="night_fog",
                prefer_mineways_cli=False,
                build_blend=True,
                commercial_use=False,
            )
            assert res.backend_used == "native_anvil_mca"
            assert res.blend_path is not None and Path(res.blend_path).is_file()
            assert res.commercial_use is False
            assert "door_handle" in res.anchors

            # Prove a VSDL character (`boy_explorer_001`) can compile an `open_door` scene inside this imported MC map!
            doc = VSDLDocument.model_validate(
                {
                    "schema_version": "0.1.0",
                    "project_id": "mc_imported_film",
                    "film": {"title": "MC Save Film", "fps": 24, "duration_frames": 48, "resolution": [540, 960]},
                    "assets": [
                        {"id": "boy", "uri": "asset://characters/boy_explorer_001@1.0.0", "type": "character", "rig_profile": "voxel_humanoid_v1"},
                        {"id": "mc_world", "uri": res.uri, "type": "environment"},
                    ],
                    "shots": [
                        {
                            "id": "shot_001",
                            "range": [0, 48],
                            "environment": "mc_world",
                            "camera": {"position": [2.5, -6.5, 2.2], "look_at": [0.0, 0.0, 1.2]},
                            "characters": [
                                {
                                    "asset": "boy",
                                    "instance_id": "actor_1",
                                    "position": [0.0, -1.2, 0.0],
                                    "actions": [{"clip": "open_door", "range": [0, 48], "target_anchor": "mc_world.door_handle"}],
                                }
                            ],
                        }
                    ],
                }
            )
            comp = SceneCompiler(PROJECT_ROOT).compile(doc, require_commercial_safe=False)
            assert comp.license_manifest["all_commercial_safe"] is False
            assert len(comp.shot_manifests) == 1
        finally:
            # Clean up temporary test asset from main repo registry so main 65-asset CC0 audit stays 100% clean!
            (PROJECT_ROOT / "assets" / "registry" / f"{asset_id}.manifest.json").unlink(missing_ok=True)
            (PROJECT_ROOT / "assets" / "environments" / "buildings" / f"{asset_id}.blend").unlink(missing_ok=True)
            shutil.rmtree(PROJECT_ROOT / "assets" / "environments" / "terrain" / asset_id, ignore_errors=True)
            idx_p = PROJECT_ROOT / "assets" / "registry" / "index.json"
            import json
            idx_data = json.loads(idx_p.read_text(encoding="utf-8"))
            idx_data["assets"] = [a for a in idx_data["assets"] if a.get("asset_id") != asset_id]
            idx_data["counts"]["environments"] = sum(1 for a in idx_data["assets"] if a.get("type") == "environment")
            idx_data["counts"]["total"] = len(idx_data["assets"])
            idx_p.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")
