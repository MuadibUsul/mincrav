"""Tests for Dedicated Cinematography Lighting Engine, Open Schematic Importer & Heroic Socketed Armor."""

from __future__ import annotations

from pathlib import Path

import yaml

from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.lighting import LIGHTING_PRESETS
from backend.vsdl.models import VSDLDocument
from backend.world.schematic_importer import OpenSchematicImporter, write_sample_fortress_schem


def test_lighting_presets_and_epic_godrays_spec() -> None:
    assert {"epic_godrays", "golden_hour", "daylight_clear", "night_rain", "snow_overcast", "interior_red_glow"} <= set(
        LIGHTING_PRESETS.keys()
    )
    gr = LIGHTING_PRESETS["epic_godrays"]
    assert gr.use_nishita_sky is True
    assert gr.godray_spot_energy >= 20000.0
    assert gr.fog_anisotropy >= 0.65


def test_open_schematic_importer_parses_sponge_schem_and_emissives(tmp_path: Path) -> None:
    schem_file = write_sample_fortress_schem(tmp_path / "gatehouse.schem")
    assert schem_file.is_file()

    importer = OpenSchematicImporter(project_root=tmp_path)
    summary = importer.parse_schematic_file(schem_file)
    assert summary.format_detected == "sponge_schem"
    assert summary.non_air_blocks > 150
    assert len(summary.emissive_lights) >= 2
    assert summary.mesh is not None and len(summary.mesh.quads) > 20

    reg_res = importer.import_schematic_to_registry(schem_file, asset_id="schem_gatehouse_test_01")
    assert reg_res["asset_id"] == "schem_gatehouse_test_01"
    assert (tmp_path / reg_res["file_path"]).is_file()


def test_heroic_knight_equipped_sockets_compile_cleanly() -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "examples" / "iron-vanguard" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
    doc = VSDLDocument.model_validate(raw)
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    assert comp.timeline_ir.resolution == (1920, 1080)
    eq = comp.shot_manifests[0].characters[0]["equipped_props"]
    assert len(eq) == 2
    assert {e["socket"] for e in eq} == {"hand_r", "hand_l"}
