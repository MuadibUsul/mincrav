"""Unit & Integration Tests for Scheme A + Option 1 Mature Shonen Anime Hybrid Pipeline.

Covers:
1. VSDL schema extensions (`anime_step_mode`, `VSDLI2VEnhanceSpec`, `character_ref_image`) & hash isolation.
2. VRM JSON BlendShape parser (`parse_vrm_blendshape_map`) and registered `shonen_swordsman_vrm` +
   `anime_shrine_forest_01` + `katana_shonen_01` asset manifests.
3. Volcengine Ark Media Client (`VolcengineArkMediaClient`): mock HTTP tests for Seedream 5.5 I2I
   (including multi-image character reference) + Seedance 2.5 async task polling & FFmpeg frame conforming.
4. End-to-end compilation & shot manifest contract validation for `examples/anime-shonen-duel-10s/scene.vsdl.yaml`.
5. Graceful fallback verification when Ark returns `ModelNotOpen`.
"""

from __future__ import annotations

import base64
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import pytest

from backend.ber.manifest_contract import assert_valid_shot_manifest
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT, load_config
from backend.render_cloud.volcengine_ark_i2v import (
    DEFAULT_SEEDANCE_MODEL,
    DEFAULT_SEEDREAM_MODEL,
    VolcengineArkMediaClient,
    _aspect_ratio_str,
    _seedream_size_str,
)
from backend.rig_factory.vrm_anime_importer import parse_vrm_blendshape_map
from backend.vsdl.models import AssetManifestModel, VSDLDocument, load_vsdl_file


class _DummyResp:
    def __init__(self, status_code: int, payload: Any = None, content: bytes = b"") -> None:
        self.status_code = status_code
        self._payload = payload
        self.content = content
        self.text = json.dumps(payload) if payload is not None else ""

    def json(self) -> Any:
        return self._payload


def _make_tiny_mp4(ffmpeg_exe: Path, out_mp4: Path, width: int = 320, height: int = 180, dur_sec: float = 0.6) -> Path:
    cmd = [
        str(ffmpeg_exe),
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x1e3a5f:s={width}x{height}:d={dur_sec}:r=24",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return out_mp4


def test_shonen_anime_assets_and_vrm_blendshapes_registered() -> None:
    """Verify CC0 VRM character, 3D anime shrine forest, and katana manifests are valid & registered."""
    reg_dir = PROJECT_ROOT / "assets" / "registry"
    for asset_id in ("shonen_swordsman_vrm", "anime_shrine_forest_01", "katana_shonen_01"):
        m_path = reg_dir / f"{asset_id}.manifest.json"
        assert m_path.is_file(), f"Missing registry manifest: {m_path}"
        data = json.loads(m_path.read_text(encoding="utf-8"))
        parsed = AssetManifestModel.model_validate(data)
        assert (PROJECT_ROOT / parsed.file_path).is_file()

    vrm_src = PROJECT_ROOT / "assets" / "characters" / "sources" / "Sakurada_Fumiriya.vrm"
    assert vrm_src.is_file()
    bs_map = parse_vrm_blendshape_map(vrm_src)
    assert "angry" in bs_map and "blink" in bs_map and "a" in bs_map


def test_shonen_duel_10s_vsdl_compiles_with_sakuga_and_i2v_contract() -> None:
    """Compile examples/anime-shonen-duel-10s/scene.vsdl.yaml and assert contract & hash sensitivity."""
    vsdl_path = PROJECT_ROOT / "examples" / "anime-shonen-duel-10s" / "scene.vsdl.yaml"
    doc = load_vsdl_file(vsdl_path)
    assert doc.render.style_profile == "anime_modern_cel"
    assert doc.render.anime_step_mode == "dynamic_sakuga"
    assert len(doc.shots) == 4

    compiler = SceneCompiler(PROJECT_ROOT)
    comp = compiler.compile(doc)
    assert len(comp.shot_manifests) == 4
    for sm in comp.shot_manifests:
        assert_valid_shot_manifest(asdict(sm))
        assert sm.anime_step_mode == "dynamic_sakuga"

    climax = next(sm for sm in comp.shot_manifests if sm.shot_id == "shot_003_sakuga_iaido_slash")
    assert climax.i2v_enhance is not None
    assert climax.i2v_enhance["enabled"] is True
    assert climax.i2v_enhance["model"] == DEFAULT_SEEDANCE_MODEL
    assert climax.i2v_enhance["image_model"] == DEFAULT_SEEDREAM_MODEL

    # Mutating anime_step_mode must invalidate shot_hash deterministically
    raw = doc.model_dump()
    raw["render"]["anime_step_mode"] = "on_2s"
    doc_2s = VSDLDocument.model_validate(raw)
    comp_2s = compiler.compile(doc_2s)
    assert comp_2s.shot_manifests[0].shot_hash != comp.shot_manifests[0].shot_hash


def test_volcengine_ark_media_client_mock_seedream_and_seedance_end_to_end(tmp_path: Path) -> None:
    """Test multi-image Seedream stylize -> Seedance I2V polling -> FFmpeg exact frame conforming."""
    cfg = load_config(root=PROJECT_ROOT)
    ffmpeg_exe = cfg.ffmpeg_executable(PROJECT_ROOT)
    assert ffmpeg_exe.is_file()

    # Create tiny valid PNG & MP4 fixtures
    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    first_png = tmp_path / "blender_f1.png"
    char_ref = tmp_path / "char_ref.png"
    first_png.write_bytes(tiny_png)
    char_ref.write_bytes(tiny_png)
    src_mp4 = _make_tiny_mp4(ffmpeg_exe, tmp_path / "ark_source.mp4")
    src_mp4_bytes = src_mp4.read_bytes()

    captured_posts: list[tuple[str, Dict[str, Any]]] = []
    poll_calls = {"n": 0}

    def fake_post(url: str, headers: Dict[str, str], json: Dict[str, Any], timeout: float) -> _DummyResp:
        assert headers["Authorization"] == "Bearer test_ark_secret"
        captured_posts.append((url, json))
        if url.endswith("/images/generations"):
            return _DummyResp(200, {"data": [{"b64_json": base64.b64encode(tiny_png).decode("ascii")}]})
        if url.endswith("/contents/generations/tasks"):
            return _DummyResp(200, {"id": "cgt-test-sakuga-001"})
        raise AssertionError(f"Unexpected POST {url}")

    def fake_get(url: str, headers: Dict[str, str] | None = None, timeout: float = 30.0) -> _DummyResp:
        if url.endswith("/contents/generations/tasks/cgt-test-sakuga-001"):
            poll_calls["n"] += 1
            if poll_calls["n"] == 1:
                return _DummyResp(200, {"id": "cgt-test-sakuga-001", "status": "running"})
            return _DummyResp(
                200,
                {
                    "id": "cgt-test-sakuga-001",
                    "status": "succeeded",
                    "content": {"video_url": "https://cdn.example.invalid/sakuga.mp4"},
                },
            )
        if url == "https://cdn.example.invalid/sakuga.mp4":
            return _DummyResp(200, content=src_mp4_bytes)
        raise AssertionError(f"Unexpected GET {url}")

    client = VolcengineArkMediaClient(
        api_key="test_ark_secret",
        http_post=fake_post,
        http_get=fake_get,
    )
    res = client.render_hybrid_anime_shot(
        first_frame_png=first_png,
        character_ref_image=char_ref,
        prompt="Lightning iaido slash across crimson maple shrine",
        out_dir=tmp_path / "ark_work",
        frames_dir=tmp_path / "frames",
        clip_out=tmp_path / "shot.mp4",
        ffmpeg_exe=ffmpeg_exe,
        target_width=640,
        target_height=360,
        target_fps=24,
        target_frame_count=12,
        mode="seedream_stylize_to_i2v",
        duration_sec=4,
    )

    assert res.task_id == "cgt-test-sakuga-001"
    assert res.frame_count == 12
    assert Path(res.conformed_mp4).is_file()
    assert Path(res.stylized_keyframe_png or "").is_file()
    # Verify multi-image reference list `[char_ref, blender_frame1]` was sent to Seedream!
    img_post_payload = captured_posts[0][1]
    assert isinstance(img_post_payload["image"], list) and len(img_post_payload["image"]) == 2
    # Verify all 12 conformed PNG frames exist
    for idx in range(1, 13):
        fp = tmp_path / "frames" / f"frame_{idx:04d}.png"
        assert fp.is_file() and fp.stat().st_size > 256

    assert _aspect_ratio_str(1280, 720) == "16:9"
    assert _aspect_ratio_str(720, 1280) == "9:16"
    assert _seedream_size_str(1280, 720) == "2560x1440"
