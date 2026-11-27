"""Phase 1 verification tests for MC-AutoStudio Pydantic v2 schemas and config."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

import pytest
from pydantic import ValidationError

from backend.config import AppConfig, PROJECT_ROOT, load_config
from backend.schemas import ProjectScript


def make_valid_script_dict() -> Dict[str, Any]:
    return {
        "project_id": "mc_short_001",
        "title": "The Diamond Ambush",
        "render_preset": "fast",
        "resolution": [1080, 1920],
        "fps": 30,
        "scene_asset": "village_square.blend",
        "shots": [
            {
                "shot_id": 1,
                "duration_sec": 3.5,
                "dialogue": {
                    "character": "Steve",
                    "text": "Wait... did you hear that creeper?",
                    "emotion": "surprised",
                    "audio_path": "output/mc_short_001/shot_1.wav",
                    "lip_sync_frames": [0.0, 0.25, 0.85, 1.0, 0.4, 0.0],
                },
                "camera": {
                    "preset": "close_up",
                    "target_char": "Steve",
                },
                "actors": [
                    {
                        "name": "Steve",
                        "rig_asset": "steve.blend",
                        "grid_pos": [0, 0, 0],
                        "facing": "N",
                        "action": "shock",
                    },
                    {
                        "name": "Villager_1",
                        "rig_asset": "villager.blend",
                        "grid_pos": [3, 0, 1],
                        "facing": "W",
                        "action": "idle",
                    },
                ],
                "sfx": [
                    {
                        "name": "creeper_fuse.wav",
                        "offset_sec": 1.2,
                        "volume": 0.9,
                    }
                ],
            },
            {
                "shot_id": 2,
                "duration_sec": 2.0,
                "dialogue": None,
                "camera": {
                    "preset": "shake",
                    "target_char": "Villager_1",
                },
                "actors": [
                    {
                        "name": "Villager_1",
                        "rig_asset": "villager.blend",
                        "grid_pos": [3, 0, 1],
                        "facing": "S",
                        "action": "walk",
                    }
                ],
                "sfx": [],
            },
        ],
    }


class TestProjectScriptValid:
    def test_valid_full_script_parses_and_roundtrips(self) -> None:
        raw_json = json.dumps(make_valid_script_dict())
        script = ProjectScript.model_validate_json(raw_json)

        assert script.project_id == "mc_short_001"
        assert script.render_preset == "fast"
        assert script.resolution == (1080, 1920)
        assert script.fps == 30
        assert len(script.shots) == 2
        assert script.shots[0].actors[0].grid_pos == (0, 0, 0)
        assert script.shots[1].dialogue is None
        assert script.total_duration_sec == pytest.approx(5.5)
        assert script.total_frames == 165

        reparsed = ProjectScript.model_validate_json(script.model_dump_json())
        assert reparsed == script

    def test_valid_cinematic_landscape_defaults(self) -> None:
        payload = make_valid_script_dict()
        payload["render_preset"] = "cinematic"
        payload["resolution"] = [1920, 1080]
        del payload["fps"]
        del payload["shots"][0]["dialogue"]["audio_path"]
        del payload["shots"][0]["dialogue"]["lip_sync_frames"]
        del payload["shots"][0]["sfx"]

        script = ProjectScript.model_validate(payload)
        assert script.render_preset == "cinematic"
        assert script.resolution == (1920, 1080)
        assert script.fps == 30
        assert script.shots[0].dialogue is not None
        assert script.shots[0].dialogue.audio_path is None
        assert script.shots[0].dialogue.lip_sync_frames == []
        assert script.shots[0].sfx == []


class TestProjectScriptInvalid:
    @pytest.mark.parametrize("bad_preset", ["ultra", "eevee", "cycles", ""])
    def test_invalid_render_preset_rejected(self, bad_preset: str) -> None:
        payload = make_valid_script_dict()
        payload["render_preset"] = bad_preset
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

    @pytest.mark.parametrize("bad_emotion", ["excited", "scared", ""])
    def test_invalid_emotion_rejected(self, bad_emotion: str) -> None:
        payload = make_valid_script_dict()
        payload["shots"][0]["dialogue"]["emotion"] = bad_emotion
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

    @pytest.mark.parametrize("bad_camera", ["dolly_zoom", "first_person", ""])
    def test_invalid_camera_preset_rejected(self, bad_camera: str) -> None:
        payload = make_valid_script_dict()
        payload["shots"][0]["camera"]["preset"] = bad_camera
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

    @pytest.mark.parametrize("bad_facing", ["NE", "UP", "north", ""])
    def test_invalid_facing_rejected(self, bad_facing: str) -> None:
        payload = make_valid_script_dict()
        payload["shots"][0]["actors"][0]["facing"] = bad_facing
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

    @pytest.mark.parametrize(
        "bad_pos",
        [
            [1.5, 0, 0],
            [1.0, 0, 0],
            [True, 0, 0],
            ["0", 0, 0],
            [0, 0],
            [0, 0, 0, 0],
        ],
    )
    def test_non_integer_voxel_grid_pos_rejected(self, bad_pos: Any) -> None:
        payload = make_valid_script_dict()
        payload["shots"][0]["actors"][0]["grid_pos"] = bad_pos
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

    @pytest.mark.parametrize("bad_res", [[1081, 1920], [1080, 1921], [32, 32], [8000, 1080]])
    def test_invalid_resolution_rejected(self, bad_res: list[int]) -> None:
        payload = make_valid_script_dict()
        payload["resolution"] = bad_res
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

    @pytest.mark.parametrize("bad_path", ["../secret.blend", "C:\\evil.blend", "sub/dir.blend", ""])
    def test_path_traversal_in_assets_rejected(self, bad_path: str) -> None:
        payload = make_valid_script_dict()
        payload["scene_asset"] = bad_path
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

        payload2 = make_valid_script_dict()
        payload2["shots"][0]["actors"][0]["rig_asset"] = bad_path
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload2)

    def test_camera_target_not_in_actors_rejected(self) -> None:
        payload = make_valid_script_dict()
        payload["shots"][0]["camera"]["target_char"] = "Herobrine"
        with pytest.raises(ValidationError, match="target_char"):
            ProjectScript.model_validate(payload)

    def test_duplicate_actor_names_in_shot_rejected(self) -> None:
        payload = make_valid_script_dict()
        dup_actor = copy.deepcopy(payload["shots"][0]["actors"][0])
        payload["shots"][0]["actors"].append(dup_actor)
        with pytest.raises(ValidationError, match="Duplicate actor name"):
            ProjectScript.model_validate(payload)

    def test_duplicate_or_unordered_shot_ids_rejected(self) -> None:
        payload = make_valid_script_dict()
        payload["shots"][1]["shot_id"] = 1
        with pytest.raises(ValidationError, match="Duplicate shot_id"):
            ProjectScript.model_validate(payload)

        payload2 = make_valid_script_dict()
        payload2["shots"][0]["shot_id"] = 3
        payload2["shots"][1]["shot_id"] = 2
        with pytest.raises(ValidationError, match="ascending"):
            ProjectScript.model_validate(payload2)

    def test_sfx_offset_exceeding_duration_rejected(self) -> None:
        payload = make_valid_script_dict()
        payload["shots"][0]["sfx"][0]["offset_sec"] = 5.0
        with pytest.raises(ValidationError, match="exceeds shot"):
            ProjectScript.model_validate(payload)

    @pytest.mark.parametrize("bad_frames", [[-0.1, 0.5], [0.5, 1.01], [float("nan")]])
    def test_invalid_lip_sync_frames_rejected(self, bad_frames: list[float]) -> None:
        payload = make_valid_script_dict()
        payload["shots"][0]["dialogue"]["lip_sync_frames"] = bad_frames
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

    def test_extra_hallucinated_fields_rejected(self) -> None:
        payload = make_valid_script_dict()
        payload["unknown_llm_field"] = "hallucination"
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)

    @pytest.mark.parametrize("bad_id", ["../escape", "has spaces", "", "-starts-with-dash"])
    def test_invalid_project_id_rejected(self, bad_id: str) -> None:
        payload = make_valid_script_dict()
        payload["project_id"] = bad_id
        with pytest.raises(ValidationError):
            ProjectScript.model_validate(payload)


class TestPortableConfig:
    def test_default_config_json_loads_and_resolves_relative_paths(self) -> None:
        config = load_config(root=PROJECT_ROOT)
        assert config.render_preset == "fast"
        assert config.resolution == (1080, 1920)
        assert config.blender_executable(PROJECT_ROOT) == (
            PROJECT_ROOT / "runtime" / "blender" / "blender.exe"
        ).resolve()
        assert config.ffmpeg_executable(PROJECT_ROOT) == (
            PROJECT_ROOT / "runtime" / "ffmpeg" / "ffmpeg.exe"
        ).resolve()

    def test_absolute_runtime_path_rejected(self) -> None:
        raw = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
        raw["paths"]["blender"] = "C:\\Program Files\\Blender Foundation\\blender.exe"
        with pytest.raises(ValidationError, match="relative to project root"):
            AppConfig.model_validate(raw)
