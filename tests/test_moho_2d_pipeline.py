"""Unit & Integration Tests for Native Moho Pro 13/14 2D Animation Module (`backend/moho`).

Covers:
1. Native Moho 13 `.moho` ZIP/JSON serialization (`build_moho_document`, `make_bone`,
   `make_bone_layer`, `make_image_layer`, `make_switch_layer`, `inspect_moho_file`).
2. Strict Moho 13 type invariants (`flexi_bone_elbow` is bool, `target_bone`/`anim_parent`
   `Val` channels store floats, `switch_keys` uses `im=1`, `layer_effects` outside `transforms`).
3. Asset Registry integration (`boss_cat_moho_2d`, `ghibli_veranda_moho`, `grilled_fish_moho`).
4. VSDL `render.engine: moho` compilation, SHA-256 `shot_hash`, and `ShotManifestContract` validation.
5. Headless `MohoShotExecutor` scene compilation + real `Moho.exe -r` single-frame render (when installed).
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import pytest

from backend.ber.manifest_contract import assert_valid_shot_manifest
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.moho import (
    MohoShotExecutor,
    build_moho_document,
    inspect_moho_file,
    load_moho_document,
    make_bone,
    make_bone_layer,
    make_image_layer,
    make_switch_layer,
    resolve_moho_executable,
    save_moho_file,
)
from backend.vsdl.models import AssetManifestModel, load_vsdl_file


def test_moho_document_strict_schema_invariants(tmp_path: Path) -> None:
    """Verify generated `.moho` satisfies Moho 13 strict JSON field types."""
    b_root = make_bone("root", parent=-1, pos=(0.0, -0.3), angle_deg=90.0, length=0.2)
    b_head = make_bone("head", parent=0, pos=(0.2, 0.0), angle_deg=0.0, length=0.25)
    assert isinstance(b_root["target_bone"]["val"][0], float)
    assert isinstance(b_head["anim_parent"]["val"][0], float)
    assert isinstance(b_root["ik_parent_target"], dict) and b_root["ik_parent_target"]["type"] == "Vec2"
    assert isinstance(b_root["ik_global_angle"], dict) and b_root["ik_global_angle"]["type"] == "Val"

    img_a = make_image_layer("face_glare", tmp_path / "a.png", width=0.8, height=0.8)
    img_b = make_image_layer("face_roar", tmp_path / "b.png", width=0.8, height=0.8)
    assert img_a["flexi_bone_elbow"] is False
    assert "visibility" not in img_a["transforms"]
    assert "visibility" in img_a["layer_effects"]

    sw = make_switch_layer("Face_Switch", [img_a, img_b], "face_glare", switch_keys=[(12, "face_roar", 1)], parent_bone=1)
    assert sw["switch_keys"]["interp"][0]["im"] == 1
    assert sw["switch_keys"]["val"] == ["face_glare", "face_roar"]

    rig = make_bone_layer("HeroRig", [b_root, b_head], [sw])
    doc = build_moho_document([rig], width=1280, height=720, fps=24.0, start_frame=1, end_frame=48)
    out_moho = save_moho_file(doc, tmp_path / "hero.moho")
    assert out_moho.is_file() and zipfile.is_zipfile(out_moho)

    info = inspect_moho_file(out_moho)
    assert info["width"] == 1280 and info["height"] == 720
    assert info["bone_layers"][0]["bone_count"] == 2
    assert info["switch_layers"][0]["options"] == ["face_glare", "face_roar"]


def test_moho_boss_cat_assets_and_vsdl_compile_cleanly() -> None:
    """Verify Moho 2D assets in registry and `examples/moho-boss-cat-2d/scene.vsdl.yaml` compilation."""
    reg_dir = PROJECT_ROOT / "assets" / "registry"
    for aid in ("boss_cat_moho_2d", "ghibli_veranda_moho", "grilled_fish_moho"):
        mp = reg_dir / f"{aid}.manifest.json"
        assert mp.is_file(), f"Missing Moho registry manifest: {mp}"
        parsed = AssetManifestModel.model_validate(json.loads(mp.read_text(encoding="utf-8")))
        assert parsed.format == "moho"
        assert (PROJECT_ROOT / parsed.file_path).is_file()

    vsdl_p = PROJECT_ROOT / "examples" / "moho-boss-cat-2d" / "scene.vsdl.yaml"
    doc = load_vsdl_file(vsdl_p)
    assert doc.render.engine == "moho"

    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    assert len(comp.shot_manifests) == 4
    # Zero W_MISSING_UV_FACE_ATLAS warnings for moho_switch_layers characters!
    assert not any(d.code == "W_MISSING_UV_FACE_ATLAS" for d in comp.diagnostics)
    for sm in comp.shot_manifests:
        assert sm.render_engine == "moho"
        assert_valid_shot_manifest(asdict(sm))


def test_moho_shot_executor_compiles_and_renders_frame(tmp_path: Path) -> None:
    """Compile a Moho shot manifest -> `.moho` and verify real `Moho.exe -r` render when installed."""
    vsdl_p = PROJECT_ROOT / "examples" / "moho-boss-cat-2d" / "scene.vsdl.yaml"
    doc = load_vsdl_file(vsdl_p)
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    sm = comp.shot_manifests[1]  # shot_002_angry_swipe

    m_path = tmp_path / "shot.manifest.json"
    m_path.write_text(json.dumps(asdict(sm), indent=2), encoding="utf-8")

    moho_exe = resolve_moho_executable(project_root=PROJECT_ROOT)
    exec_obj = MohoShotExecutor(moho_exe=moho_exe or (tmp_path / "fake_moho.exe"), project_root=PROJECT_ROOT)
    moho_out = tmp_path / "shot_002.moho"
    stats = exec_obj.compile_manifest_to_moho_project(asdict(sm), moho_out)
    assert stats["bone_count"] >= 12
    assert moho_out.is_file()

    loaded = load_moho_document(moho_out)
    assert loaded["project_data"]["end_frame"] == sm.local_frame_end

    if moho_exe is not None:
        frames_dir = tmp_path / "frames"
        insp_out = tmp_path / "shot.insp.json"
        el, ftimes, resumed = exec_obj.render_shot(
            manifest_path=m_path,
            moho_out=moho_out,
            frames_dir=frames_dir,
            inspection_out=insp_out,
            only_frame=24,
        )
        assert el > 0.0 and len(ftimes) == 1 and resumed == 0
        f_png = frames_dir / "frame_0024.png"
        assert f_png.is_file() and f_png.stat().st_size > 20_000
        insp = json.loads(insp_out.read_text(encoding="utf-8"))
        assert insp["engine"] == "moho" and insp["missing_textures"] == []
