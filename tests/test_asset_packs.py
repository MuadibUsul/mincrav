"""Tests for Multi-Asset-Pack universal 3D animation workbench support."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.blender_scripts.render_scene import (
    actor_pos_to_blender_location,
    load_pack_manifest_dict,
    resolve_pack_asset,
)
from backend.config import AppConfig, PROJECT_ROOT
from backend.main import create_app
from backend.pipeline.asset_packs import AssetPackRegistry
from backend.pipeline.audio_engine import AudioEngine, synthesize_fallback_wav
from backend.pipeline.compositor import VideoCompositor
from backend.pipeline.llm_director import LLMDirector
from backend.schemas import ProjectScript


class TestAssetPackRegistry:
    def test_all_four_builtin_packs_discover_and_validate(self) -> None:
        registry = AssetPackRegistry(PROJECT_ROOT)
        packs = registry.list_packs()
        pack_ids = {p.manifest.pack_id for p in packs}
        assert {"minecraft_voxel", "cyberpunk_scifi", "anime_cel", "studio_podcast"}.issubset(pack_ids)

    @pytest.mark.parametrize(
        "pack_id,expected_mode",
        [
            ("minecraft_voxel", "voxel_int"),
            ("cyberpunk_scifi", "world_float"),
            ("anime_cel", "world_float"),
            ("studio_podcast", "world_float"),
        ],
    )
    def test_director_generates_valid_pack_specific_scripts(
        self,
        pack_id: str,
        expected_mode: str,
    ) -> None:
        director = LLMDirector(config=AppConfig(), project_root=PROJECT_ROOT)
        script = director.generate_script(
            idea="A dramatic confrontation over the last battery cell",
            asset_pack=pack_id,
        )
        assert isinstance(script, ProjectScript)
        assert script.asset_pack == pack_id
        first_actor = script.shots[0].actors[0]
        if expected_mode == "voxel_int":
            assert first_actor.grid_pos is not None
        else:
            assert first_actor.world_pos is not None

    def test_render_scene_pack_helpers_and_world_pos(self) -> None:
        manifest = load_pack_manifest_dict(PROJECT_ROOT / "assets", "cyberpunk_scifi")
        assert manifest["lighting_mood"] == "neon_night"
        assert manifest["proxy_style"] == "stylized_humanoid"

        loc = actor_pos_to_blender_location({"world_pos": [-1.25, 0.5, 2.75]})
        assert loc == (-1.25, 2.75, 0.5)

    def test_pack_scoped_asset_overrides_shared_asset(self, tmp_path: Path) -> None:
        shared_dir = tmp_path / "assets" / "scenes"
        pack_dir = tmp_path / "assets" / "packs" / "cyberpunk_scifi" / "scenes"
        shared_dir.mkdir(parents=True)
        pack_dir.mkdir(parents=True)
        (shared_dir / "neon_alley.blend").write_bytes(b"SHARED")
        (pack_dir / "neon_alley.blend").write_bytes(b"PACK_SPECIFIC")

        resolved = resolve_pack_asset(tmp_path / "assets", "cyberpunk_scifi", "scenes", "neon_alley.blend")
        assert resolved is not None
        assert resolved.read_bytes() == b"PACK_SPECIFIC"

    def test_compositor_supports_bgm_looping_and_pack_subtitle_color(self, tmp_path: Path) -> None:
        pack_dir = tmp_path / "assets" / "packs" / "cyberpunk_scifi"
        (pack_dir / "bgm").mkdir(parents=True)
        (pack_dir / "pack.json").write_text(
            (PROJECT_ROOT / "assets" / "packs" / "cyberpunk_scifi" / "pack.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        synthesize_fallback_wav("synthwave pulse", pack_dir / "bgm" / "neon_loop.wav")

        director = LLMDirector(config=AppConfig(), project_root=tmp_path)
        script = director.generate_script("Neon heist in Sector 4", asset_pack="cyberpunk_scifi")
        script = script.model_copy(update={"bgm_asset": "neon_loop.wav", "bgm_volume": 0.2})

        audio_res = AudioEngine(config=AppConfig(), project_root=tmp_path).process_script(
            script, tmp_path / "job", force_offline=True
        )
        ass_text = audio_res.ass_path.read_text(encoding="utf-8")
        assert "&H00FFFF66" in ass_text

        raw_video = tmp_path / "job" / "raw_video.mp4"
        raw_video.write_bytes(b"RAW")
        cmd, warnings = VideoCompositor(config=AppConfig(), project_root=tmp_path).build_command(
            script=audio_res.script,
            raw_video_path=raw_video,
            output_mp4_path=tmp_path / "job" / "final.mp4",
            ass_subtitle_path=audio_res.ass_path,
        )
        assert warnings == []
        assert "-stream_loop" in cmd
        assert "-1" in cmd

    def test_api_packs_endpoint_lists_builtin_packs(self) -> None:
        app = create_app(project_root=PROJECT_ROOT)
        with TestClient(app) as client:
            res = client.get("/api/packs")
            assert res.status_code == 200
            packs = res.json()
            ids = {p["manifest"]["pack_id"] for p in packs}
            assert "minecraft_voxel" in ids
            assert "cyberpunk_scifi" in ids
            assert "anime_cel" in ids
            assert "studio_podcast" in ids

            gen = client.post(
                "/api/director/generate",
                json={"idea": "AI agents debate the future of 3D animation", "asset_pack": "studio_podcast"},
            )
            assert gen.status_code == 200
            assert gen.json()["script"]["asset_pack"] == "studio_podcast"
