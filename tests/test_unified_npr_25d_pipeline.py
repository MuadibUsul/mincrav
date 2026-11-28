"""Integration & unit tests for the Unified Blender 5.3 2D/2.5D/3D NPR & VSDL/CLI pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ber.manifest_contract import assert_valid_shot_manifest
from backend.ber.worker import BERWorker
from backend.cli.vas import run_cli
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import AppConfig, PROJECT_ROOT as CFG_ROOT, SECRET_FIELDS, load_config
from backend.rig_factory.npr_character_forge import NPRCharacterForge
from backend.rig_factory.tripo3d_adapter import Tripo3DClient
from backend.rig_factory.uv_face_atlas import build_uv_face_atlas, resolve_expression_tile
from backend.vsdl.models import VSDLDocument, load_vsdl_file, parse_vsdl_text
from backend.world.multiplane_25d_stage import Multiplane25DStageBuilder


def _create_dummy_png(path: Path, rgba: tuple[int, int, int, int], size: tuple[int, int] = (128, 128)) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", size, rgba)
    img.save(path, format="PNG")
    return path


def test_vsdl_npr_extensions_and_hash_invalidation() -> None:
    """Verify `style_profile`, `outline_thickness_px`, `expression_keyframes`, `cel_vfx`, and `npr_biped_v1`."""
    ex_path = PROJECT_ROOT / "examples" / "ghibli-boss-cat" / "scene.vsdl.yaml"
    doc = load_vsdl_file(ex_path)
    assert doc.render.style_profile == "ghibli_cel_2d"
    assert doc.shots[0].characters[0].expression_keyframes == [(0, "glare")]
    assert any(ev.kind == "cel_vfx" for ev in doc.shots[1].events)

    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    assert len(comp.shot_manifests) == 4
    sm0 = comp.shot_manifests[0]
    assert sm0.style_profile == "ghibli_cel_2d"
    assert sm0.characters[0]["expression_keyframes"] == [[1, "glare"]]
    assert "uv_face_atlas" in sm0.characters[0]["capabilities"]

    # Changing `style_profile` or `expression_keyframes` must deterministically invalidate `shot_hash`
    raw_yaml = ex_path.read_text(encoding="utf-8")
    doc_mod = parse_vsdl_text(raw_yaml.replace("style_profile: ghibli_cel_2d", "style_profile: anime_modern_cel"))
    comp_mod = SceneCompiler(PROJECT_ROOT).compile(doc_mod)
    assert comp_mod.shot_manifests[0].shot_hash != sm0.shot_hash

    doc_expr = parse_vsdl_text(raw_yaml.replace('- [0, "glare"]', '- [0, "shock"]'))
    comp_expr = SceneCompiler(PROJECT_ROOT).compile(doc_expr)
    assert comp_expr.shot_manifests[0].shot_hash != sm0.shot_hash
    assert comp_expr.shot_manifests[1].shot_hash == comp.shot_manifests[1].shot_hash


def test_existing_voxel_vsdl_backward_compatible() -> None:
    """Ensure existing voxel vertical slice still compiles cleanly with default `voxel_cinema` profile."""
    voxel_ex = PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml"
    if not voxel_ex.is_file():
        pytest.skip("vertical-slice example not present")
    doc = load_vsdl_file(voxel_ex)
    assert doc.render.style_profile == "voxel_cinema"
    comp = SceneCompiler(PROJECT_ROOT).compile(doc)
    assert all(sm.style_profile == "voxel_cinema" for sm in comp.shot_manifests)


def test_mesh3d_config_and_tripo3d_mocked_flow(tmp_path: Path) -> None:
    """Verify `Mesh3DConfig`, secret mapping, missing key guard, and mocked Tripo3D GLB download."""
    assert "TRIPO3D_API_KEY" in SECRET_FIELDS
    assert "MESH3D_API_KEY" in SECRET_FIELDS
    cfg = AppConfig()
    assert cfg.mesh3d.provider == "tripo3d"

    img_p = _create_dummy_png(tmp_path / "concept.png", (230, 140, 60, 255))
    out_glb = tmp_path / "out.glb"

    old_env = os.environ.pop("TRIPO3D_API_KEY", None)
    try:
        empty_client = Tripo3DClient(api_key="")
        with pytest.raises(RuntimeError, match="TRIPO3D_API_KEY"):
            empty_client.generate_glb_from_image(img_p, out_glb)
    finally:
        if old_env is not None:
            os.environ["TRIPO3D_API_KEY"] = old_env

    class _FakeResp:
        def __init__(self, json_data: Any = None, content: bytes = b"") -> None:
            self._json = json_data
            self.content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._json

    class _FakeHttp:
        def __init__(self) -> None:
            self.polls = 0

        def post(self, url: str, **_kw: Any) -> _FakeResp:
            if url.endswith("/upload"):
                return _FakeResp({"code": 0, "data": {"image_token": "tok_123"}})
            if url.endswith("/task"):
                return _FakeResp({"code": 0, "data": {"task_id": "task_456"}})
            raise AssertionError(f"Unexpected POST {url}")

        def get(self, url: str, **_kw: Any) -> _FakeResp:
            if url.endswith("/task/task_456"):
                self.polls += 1
                if self.polls == 1:
                    return _FakeResp({"code": 0, "data": {"status": "running"}})
                return _FakeResp({"code": 0, "data": {"status": "success", "output": {"pbr_model": "https://cdn.example/model.glb"}}})
            if url == "https://cdn.example/model.glb":
                return _FakeResp(content=b"glTF_MOCK_BINARY")
            raise AssertionError(f"Unexpected GET {url}")

    client = Tripo3DClient(api_key="tsk_test_key", http_client=_FakeHttp())
    res = client.generate_glb_from_image(img_p, out_glb, poll_interval_sec=0.0, timeout_sec=5.0)
    assert res["task_id"] == "task_456"
    assert out_glb.read_bytes() == b"glTF_MOCK_BINARY"


def test_uv_face_atlas_stitch_and_aliases(tmp_path: Path) -> None:
    faces = {
        "glare": _create_dummy_png(tmp_path / "face_glare.png", (220, 140, 60, 255), (256, 256)),
        "blink": _create_dummy_png(tmp_path / "face_blink.png", (200, 120, 50, 255), (256, 256)),
        "roar": _create_dummy_png(tmp_path / "face_roar.png", (240, 80, 40, 255), (256, 256)),
        "food_love": _create_dummy_png(tmp_path / "face_food_love.png", (255, 210, 120, 255), (256, 256)),
    }
    atlas_png = tmp_path / "atlas.png"
    meta = build_uv_face_atlas(faces, atlas_png, tmp_path / "atlas.json", tile_size=128)
    assert atlas_png.is_file()
    assert meta["atlas_size"] == [512, 256]
    assert resolve_expression_tile("glare", meta["slots"]) == (0, 0)
    assert resolve_expression_tile("angry", meta["slots"]) == (3, 0)
    assert resolve_expression_tile("happy", meta["slots"]) == (1, 1)


def test_forged_boss_cat_and_stage_blender_inspection() -> None:
    """Verify forged `boss_orange_cat` and `ghibli_veranda_stage` `.blend` structures in headless Blender."""
    cat_blend = PROJECT_ROOT / "assets" / "characters" / "npr" / "boss_orange_cat" / "boss_orange_cat.blend"
    stage_blend = PROJECT_ROOT / "assets" / "environments" / "stage_25d" / "ghibli_veranda_stage" / "ghibli_veranda_stage.blend"
    assert cat_blend.is_file()
    assert stage_blend.is_file()

    blender_exe = load_config(root=PROJECT_ROOT).blender_executable(PROJECT_ROOT)
    expr = (
        "import bpy, json;"
        f"bpy.ops.wm.open_mainfile(filepath=r'{cat_blend}');"
        "arm=[o for o in bpy.data.objects if o.type=='ARMATURE'][0];"
        "body=bpy.data.objects['boss_orange_cat_Body'];"
        "decal=bpy.data.objects['boss_orange_cat_FaceAtlas'];"
        "bones=set(arm.data.bones.keys());"
        "mods={m.type: m for m in body.modifiers};"
        "out={'verts':len(body.data.vertices),'has_ear_tail':all(b in bones for b in ('ear_l','ear_r','tail_1','tail_2','tail_3')),"
        "'preserve_vol':mods['ARMATURE'].use_deform_preserve_volume,'has_outline':'SOLIDIFY' in mods,"
        "'decal_atlas':bool(decal.data.materials[0].get('vas_uv_face_atlas'))};"
        "print('CAT_INSPECT:' + json.dumps(out));"
        f"bpy.ops.wm.open_mainfile(filepath=r'{stage_blend}');"
        "roles={o.name: o.get('semantic_role') for o in bpy.data.objects};"
        "fl=bpy.data.objects['Stage25D_ShadowFloor'];"
        "print('STAGE_INSPECT:' + json.dumps({'roles':roles,'shadow_catcher':getattr(fl,'is_shadow_catcher',False)}))"
    )
    proc = subprocess.run(
        [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    cat_line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("CAT_INSPECT:"))
    cat_info = json.loads(cat_line.split("CAT_INSPECT:", 1)[1])
    assert cat_info["verts"] > 1000
    assert cat_info["has_ear_tail"] is True
    assert cat_info["preserve_vol"] is True
    assert cat_info["has_outline"] is True
    assert cat_info["decal_atlas"] is True

    stage_line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("STAGE_INSPECT:"))
    stage_info = json.loads(stage_line.split("STAGE_INSPECT:", 1)[1])
    assert stage_info["roles"]["Stage25D_Backdrop"] == "stage_25d_plane"
    assert stage_info["roles"]["Stage25D_ShadowFloor"] == "stage_25d_floor"
    assert stage_info["shadow_catcher"] is True


def test_import_glb_rigging_pipeline(tmp_path: Path) -> None:
    """Export a temp `.glb` mesh and verify `NPRCharacterForge(mode='import_glb')` auto-rigs & cel-shades it."""
    blender_exe = load_config(root=PROJECT_ROOT).blender_executable(PROJECT_ROOT)
    glb_path = tmp_path / "dummy_biped.glb"
    gen_expr = (
        "import bpy, bmesh;"
        "bpy.ops.wm.read_factory_settings(use_empty=True);"
        "m=bpy.data.meshes.new('Biped'); bm=bmesh.new();"
        "bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.5);"
        "bm.to_mesh(m); bm.free();"
        "o=bpy.data.objects.new('Biped', m); bpy.context.scene.collection.objects.link(o);"
        f"bpy.ops.export_scene.gltf(filepath=r'{glb_path}', export_format='GLB')"
    )
    subprocess.run(
        [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", gen_expr],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert glb_path.is_file()

    forge = NPRCharacterForge(project_root=PROJECT_ROOT, blender_exe=blender_exe)
    test_id = "test_glb_biped_tmp"
    try:
        res = forge.forge_character(
            asset_id=test_id,
            mode="import_glb",
            archetype="stylized_biped",
            glb_path=glb_path,
            height_m=1.65,
            commercial_use=True,
        )
        assert res.manifest["rig_profile"] == "npr_biped_v1"
        assert res.vertex_count > 10
        assert abs(res.manifest["bounds_m"][2] - 1.65) < 0.05
    finally:
        # Clean temporary test asset & registry entry
        import shutil

        shutil.rmtree(PROJECT_ROOT / "assets" / "characters" / "npr" / test_id, ignore_errors=True)
        (PROJECT_ROOT / "assets" / "thumbnails" / f"{test_id}.png").unlink(missing_ok=True)
        (PROJECT_ROOT / "assets" / "registry" / f"{test_id}.manifest.json").unlink(missing_ok=True)
        idx_p = PROJECT_ROOT / "assets" / "registry" / "index.json"
        if idx_p.is_file():
            idx_d = json.loads(idx_p.read_text(encoding="utf-8"))
            idx_d["assets"] = [a for a in idx_d.get("assets", []) if a.get("asset_id") != test_id]
            idx_p.write_text(json.dumps(idx_d, indent=2), encoding="utf-8")


def test_vas_cli_validate_and_compile(tmp_path: Path) -> None:
    ex_path = PROJECT_ROOT / "examples" / "ghibli-boss-cat" / "scene.vsdl.yaml"
    assert run_cli(["--json", "validate", str(ex_path)]) == 0
    assert run_cli(["--json", "compile", str(ex_path), "-o", str(tmp_path / "compiled")]) == 0
    ir = json.loads((tmp_path / "compiled" / "timeline_ir.json").read_text(encoding="utf-8"))
    assert len(ir["shots"]) == 4


def test_e2e_single_shot_npr_render_and_qa(tmp_path: Path) -> None:
    """Render a short 6-frame `ghibli_cel_2d` shot end-to-end through `BERWorker` + QA."""
    vsdl_yaml = """
schema_version: "0.2.0"
project_id: "npr_e2e_smoke"
film:
  title: "NPR E2E Smoke"
  fps: 24
  duration_frames: 6
  resolution: [640, 360]
assets:
  - id: boss_orange_cat
    uri: "asset://characters/boss_orange_cat@1.0.0"
    type: character
    rig_profile: npr_biped_v1
  - id: ghibli_veranda_stage
    uri: "asset://environments/ghibli_veranda_stage@1.0.0"
    type: environment
shots:
  - id: shot_001
    range: [0, 6]
    environment: ghibli_veranda_stage
    camera:
      focal_length_mm: 38.0
      position: [0.0, -4.2, 1.05]
      look_at: [0.0, 0.0, 0.78]
    lighting:
      preset: daylight_clear
      weather: clear
    characters:
      - asset: boss_orange_cat
        instance_id: boss
        position: [0.0, 0.0, 0.0]
        yaw_deg: 180.0
        expression_keyframes:
          - [0, "roar"]
        actions:
          - clip: idle
            range: [0, 6]
    events:
      - frame: 1
        end_frame: 6
        kind: cel_vfx
        target: "boss.head"
        params:
          effect: anger_vein
render:
  mode: preview
  preview_resolution: [640, 360]
  engine: eevee
  style_profile: ghibli_cel_2d
  outline_thickness_px: 2.2
  score_theme: none
"""
    doc = parse_vsdl_text(vsdl_yaml)
    worker = BERWorker(project_root=PROJECT_ROOT)
    res = worker.build_project(doc=doc, build_dir=tmp_path / "npr_smoke_build", vsdl_source_text=vsdl_yaml)
    assert res.qa_passed is True
    assert Path(res.film_mp4).is_file()
    frame1 = Path(res.shots[0].frames_dir) / "frame_0001.png"
    assert frame1.is_file() and frame1.stat().st_size > 10_000


def test_api_forge_and_stage_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FastAPI `/v1/assets/forge-npr-character` & `/v1/world/build-25d-stage` routes."""
    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    from backend.api_v1.asset_and_studio_routes import register_asset_and_studio_routes
    from backend.rig_factory.npr_character_forge import NPRForgeResult
    from backend.world.multiplane_25d_stage import Stage25DResult

    class _FakeStore:
        def __init__(self) -> None:
            self.events: list[tuple[str, Dict[str, Any]]] = []

        def log_audit(self, _proj: Any, event: str, payload: Dict[str, Any]) -> None:
            self.events.append((event, payload))

    monkeypatch.setattr(
        NPRCharacterForge,
        "forge_character",
        lambda self, **kw: NPRForgeResult(
            asset_id=kw["asset_id"],
            uri=f"asset://characters/{kw['asset_id']}@1.0.0",
            mode=kw["mode"],
            archetype=kw["archetype"],
            blend_path=f"assets/characters/npr/{kw['asset_id']}/{kw['asset_id']}.blend",
            thumbnail_path="",
            vertex_count=1200,
            has_uv_face_atlas=False,
            manifest={"asset_id": kw["asset_id"]},
        ),
    )
    monkeypatch.setattr(
        Multiplane25DStageBuilder,
        "build_stage",
        lambda self, **kw: Stage25DResult(
            asset_id=kw["asset_id"],
            uri=f"asset://environments/{kw['asset_id']}@1.0.0",
            blend_path=f"assets/environments/stage_25d/{kw['asset_id']}/{kw['asset_id']}.blend",
            thumbnail_path="",
            plane_count=1,
            manifest={"asset_id": kw["asset_id"]},
        ),
    )

    app = FastAPI()
    router = APIRouter(prefix="/v1")
    store = _FakeStore()
    register_asset_and_studio_routes(
        router=router,
        root=tmp_path,
        store=store,  # type: ignore[arg-type]
        cfg_live=AppConfig(),
        check_safe_id=lambda v, _lbl: v,
        project_build_dir=lambda pid: tmp_path / pid,
        mk_worker=lambda r: BERWorker(project_root=r),
    )
    app.include_router(router)
    client = TestClient(app)

    r1 = client.post("/v1/assets/forge-npr-character", json={"asset_id": "cat_api_demo", "mode": "procedural_organic"})
    assert r1.status_code == 200
    assert r1.json()["uri"] == "asset://characters/cat_api_demo@1.0.0"

    r2 = client.post("/v1/world/build-25d-stage", json={"asset_id": "stage_api_demo", "bg_image_path": "bg.png"})
    assert r2.status_code == 200
    assert r2.json()["uri"] == "asset://environments/stage_api_demo@1.0.0"
    assert [e[0] for e in store.events] == ["NPR_CHARACTER_FORGED", "STAGE_25D_BUILT"]
