"""Unit tests for the reusable Character-Locked Keyframed 2D Anime Cinema Engine (`keyframed_anime_cinema.py`)."""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from backend.config import PROJECT_ROOT, load_config
from backend.render_cloud.keyframed_anime_cinema import (
    CharacterIdentity,
    CinemaShotSpec,
    KeyframedAnimeCinemaPipeline,
    SceneEnvironmentBible,
)
from backend.render_cloud.volcengine_ark_i2v import VolcengineArkMediaClient


class _FakeResp:
    def __init__(self, status_code: int = 200, json_data: Any = None, content: bytes = b"") -> None:
        self.status_code = status_code
        self._json = json_data
        self.content = content
        self.text = str(json_data or "")

    def json(self) -> Any:
        return self._json


def _make_dummy_png(path: Path, color: tuple[int, int, int] = (240, 180, 90)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 36), color).save(path)
    return path


def _make_dummy_mp4(path: Path) -> bytes:
    cfg = load_config(root=PROJECT_ROOT)
    ff = cfg.ffmpeg_executable(PROJECT_ROOT)
    subprocess.run(
        [
            str(ff), "-y", "-f", "lavfi", "-i", "color=c=orange:s=320x180:d=1.0:r=24",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path), "-loglevel", "error",
        ],
        check=True,
    )
    return path.read_bytes()


def test_keyframed_anime_cinema_first_last_frame_and_caching(tmp_path: Path) -> None:
    scene_ref = _make_dummy_png(tmp_path / "refs" / "kitchen.png", (250, 230, 190))
    cat_ref = _make_dummy_png(tmp_path / "refs" / "cat_sheet.png", (230, 140, 60))
    tiny_png_b64 = base64.b64encode(cat_ref.read_bytes()).decode("ascii")
    mp4_bytes = _make_dummy_mp4(tmp_path / "dummy_src.mp4")

    calls: List[Dict[str, Any]] = []

    def fake_post(url: str, headers: Dict[str, str], json: Dict[str, Any], timeout: float) -> _FakeResp:
        calls.append({"method": "POST", "url": url, "json": json})
        if url.endswith("/images/generations"):
            return _FakeResp(200, {"data": [{"b64_json": tiny_png_b64}]})
        if url.endswith("/contents/generations/tasks"):
            return _FakeResp(200, {"id": "cgt-mock-001"})
        raise AssertionError(f"Unexpected POST: {url}")

    def fake_get(url: str, headers: Dict[str, str] | None = None, timeout: float = 30.0) -> _FakeResp:
        calls.append({"method": "GET", "url": url})
        if url.endswith("/contents/generations/tasks/cgt-mock-001"):
            return _FakeResp(200, {"id": "cgt-mock-001", "status": "succeeded", "content": {"video_url": "https://mock/vid.mp4"}})
        if url == "https://mock/vid.mp4":
            return _FakeResp(200, content=mp4_bytes)
        raise AssertionError(f"Unexpected GET: {url}")

    client = VolcengineArkMediaClient(api_key="test-key", http_post=fake_post, http_get=fake_get)
    pipe = KeyframedAnimeCinemaPipeline(
        scene_bible=SceneEnvironmentBible(
            scene_id="cozy_kitchen",
            reference_image=scene_ref,
            style_bible="2D hand-drawn storybook cel animation",
            lighting_dna="warm golden afternoon sunbeams",
        ),
        characters=[
            CharacterIdentity(
                character_id="cat_uncle",
                display_name="Fat Orange Cat Uncle",
                reference_images=(cat_ref,),
                visual_dna="round tabby orange cat, red bandana with brass medallion, scar under left eye",
            )
        ],
        output_dir=tmp_path / "out",
        client=client,
    )

    shot = CinemaShotSpec(
        shot_id="shot_001_test",
        duration_sec=5,
        characters=("cat_uncle",),
        first_frame_prompt="Low-angle shot looking up at sunlit glass jar of freeze-dried meat on tall oak cabinet.",
        last_frame_prompt="Fat Orange Cat Uncle sitting on oak floor glaring fiercely up with airplane ears.",
        motion_prompt="Fast cinematic whip-pan down from high cabinet jar to Fat Orange Cat Uncle slapping his tail.",
        include_characters_in_first_frame=False,
        include_characters_in_last_frame=True,
        target_width=640,
        target_height=360,
    )

    # First run: calls 2 Seedream keyframes + 1 Seedance video task
    r1 = pipe.render_shot(shot)
    assert r1.first_frame_png.is_file()
    assert r1.last_frame_png is not None and r1.last_frame_png.is_file()
    assert r1.conformed_mp4.is_file()
    assert len(r1.qa_frames) == 5
    assert r1.cache_hit_keyframes is False
    assert r1.cache_hit_video is False

    # Verify Seedance payload sent both first_frame + last_frame roles and adaptive ratio!
    task_posts = [c for c in calls if c["method"] == "POST" and c["url"].endswith("/contents/generations/tasks")]
    assert len(task_posts) == 1
    roles = [item.get("role") for item in task_posts[0]["json"]["content"] if item.get("type") == "image_url"]
    assert roles == ["first_frame", "last_frame"]
    assert task_posts[0]["json"]["ratio"] == "adaptive"

    # Second run: 100% SHA-256 cache hit, ZERO additional API calls!
    call_count_before = len(calls)
    r2 = pipe.render_shot(shot)
    assert r2.cache_hit_keyframes is True
    assert r2.cache_hit_video is True
    assert len(calls) == call_count_before


def test_google_gemini_veo31_first_last_frame_contract(tmp_path: Path) -> None:
    from backend.render_cloud.google_gemini_media import GoogleGeminiMediaClient

    f1 = _make_dummy_png(tmp_path / "f1.png", (250, 220, 160))
    f2 = _make_dummy_png(tmp_path / "f2.png", (230, 140, 60))
    mp4_bytes = _make_dummy_mp4(tmp_path / "veo_src.mp4")
    posts: List[Dict[str, Any]] = []

    def fake_post(url: str, headers: Dict[str, str], json: Dict[str, Any], timeout: float) -> _FakeResp:
        posts.append({"url": url, "json": json})
        assert headers["x-goog-api-key"] == "gem-test-key"
        return _FakeResp(200, {"name": "models/veo-3.1-generate-preview/operations/op-123"})

    def fake_get(url: str, headers: Dict[str, str] | None = None, timeout: float = 30.0) -> _FakeResp:
        if "operations/op-123" in url:
            return _FakeResp(
                200,
                {
                    "done": True,
                    "response": {
                        "generateVideoResponse": {
                            "generatedSamples": [{"video": {"uri": "https://mock.google/veo.mp4"}}]
                        }
                    },
                },
            )
        return _FakeResp(200, content=mp4_bytes)

    client = GoogleGeminiMediaClient(api_key="gem-test-key", http_post=fake_post, http_get=fake_get)
    pipe = KeyframedAnimeCinemaPipeline(
        scene_bible=SceneEnvironmentBible(scene_id="kitchen", style_bible="2D cel anime", lighting_dna="golden"),
        characters=[],
        output_dir=tmp_path / "out_veo",
        client=client,
    )
    shot = CinemaShotSpec(
        shot_id="shot_veo_01",
        duration_sec=8,
        characters=(),
        first_frame_prompt="jar on cabinet",
        last_frame_prompt="cat on floor",
        motion_prompt="fast tilt down",
        target_width=640,
        target_height=360,
    )
    res = pipe.render_shot(shot, first_frame_override=f1, last_frame_override=f2)
    assert res.conformed_mp4.is_file()
    assert len(posts) == 1
    inst = posts[0]["json"]["instances"][0]
    assert "image" in inst and "lastFrame" in inst
    assert posts[0]["json"]["parameters"]["durationSeconds"] == 8
