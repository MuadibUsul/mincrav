"""Phase 3 verification tests for AudioEngine (TTS/lip-sync/subtitles) and VideoCompositor."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from backend.config import AppConfig, PROJECT_ROOT, load_config
from backend.pipeline.audio_engine import (
    AudioEngine,
    extract_lip_sync_from_wav,
    format_ass_timestamp,
    format_srt_timestamp,
    synthesize_fallback_wav,
)
from backend.pipeline.compositor import (
    CompositorError,
    VideoCompositor,
    escape_ffmpeg_filter_path,
)
from backend.schemas import ProjectScript


def make_phase3_script() -> ProjectScript:
    return ProjectScript.model_validate(
        {
            "project_id": "phase3_audio_test",
            "title": "Creeper Behind You",
            "render_preset": "fast",
            "resolution": [1080, 1920],
            "fps": 30,
            "scene_asset": "village_square.blend",
            "shots": [
                {
                    "shot_id": 1,
                    "duration_sec": 1.0,  # Intentionally short; AudioEngine overwrites with real TTS + padding
                    "dialogue": {
                        "character": "Steve",
                        "text": "Hey villager, why is there a green creeper right behind us?",
                        "emotion": "surprised",
                    },
                    "camera": {"preset": "close_up", "target_char": "Steve"},
                    "actors": [
                        {
                            "name": "Steve",
                            "rig_asset": "steve.blend",
                            "grid_pos": [0, 0, 0],
                            "facing": "N",
                            "action": "talk",
                        },
                        {
                            "name": "Villager_1",
                            "rig_asset": "villager.blend",
                            "grid_pos": [2, 0, 0],
                            "facing": "W",
                            "action": "idle",
                        },
                    ],
                    "sfx": [{"name": "creeper_fuse.wav", "offset_sec": 0.5, "volume": 0.85}],
                },
                {
                    "shot_id": 2,
                    "duration_sec": 2.0,
                    "dialogue": None,
                    "camera": {"preset": "shake", "target_char": "Villager_1"},
                    "actors": [
                        {
                            "name": "Villager_1",
                            "rig_asset": "villager.blend",
                            "grid_pos": [2, 0, 0],
                            "facing": "S",
                            "action": "shock",
                        }
                    ],
                    "sfx": [],
                },
                {
                    "shot_id": 3,
                    "duration_sec": 1.0,
                    "dialogue": {
                        "character": "Villager_1",
                        "text": "Hrmm! Run to the oak house right now!",
                        "emotion": "angry",
                    },
                    "camera": {"preset": "wide", "target_char": "Villager_1"},
                    "actors": [
                        {
                            "name": "Villager_1",
                            "rig_asset": "villager.blend",
                            "grid_pos": [2, 0, 0],
                            "facing": "E",
                            "action": "walk",
                        }
                    ],
                    "sfx": [],
                },
            ],
        }
    )


class TestAudioEngine:
    def test_timestamp_formatting(self) -> None:
        assert format_srt_timestamp(0.0) == "00:00:00,000"
        assert format_srt_timestamp(65.432) == "00:01:05,432"
        assert format_ass_timestamp(0.0) == "0:00:00.00"
        assert format_ass_timestamp(65.43) == "0:01:05.43"

    def test_lip_sync_extraction_produces_normalized_envelope(self, tmp_path: Path) -> None:
        wav_path = tmp_path / "sample.wav"
        dur, timings = synthesize_fallback_wav("Diamonds found in the deep cave!", wav_path)
        assert wav_path.is_file()
        assert dur > 1.0
        assert len(timings) == 6

        frames, measured_dur = extract_lip_sync_from_wav(wav_path, fps=30)
        assert measured_dur == pytest.approx(dur, rel=0.01)
        assert len(frames) == max(1, round(dur * 30))
        assert all(0.0 <= v <= 1.0 for v in frames)
        assert max(frames) >= 0.7
        assert min(frames) <= 0.15

    def test_process_script_updates_durations_lipsync_and_subtitles(self, tmp_path: Path) -> None:
        cfg = AppConfig()
        engine = AudioEngine(config=cfg, project_root=tmp_path, shot_padding_sec=0.35)
        script = make_phase3_script()

        result = engine.process_script(script=script, job_output_dir=tmp_path / "job1", force_offline=True)

        # Shot 1 & Shot 3 had dialogue -> duration overwritten to > 1.0s and lip_sync_frames populated
        shot1 = result.script.shots[0]
        shot2 = result.script.shots[1]
        shot3 = result.script.shots[2]

        assert shot1.duration_sec > 1.5
        assert shot1.dialogue is not None
        assert shot1.dialogue.audio_path is not None
        assert Path(shot1.dialogue.audio_path).is_file()
        assert len(shot1.dialogue.lip_sync_frames) == round(shot1.duration_sec * script.fps)

        # Shot 2 had no dialogue -> duration preserved
        assert shot2.duration_sec == pytest.approx(2.0)

        assert shot3.duration_sec > 1.2
        assert shot3.dialogue is not None
        assert Path(shot3.dialogue.audio_path).is_file()

        # Subtitles generated
        assert result.srt_path.is_file()
        assert result.ass_path.is_file()
        srt_text = result.srt_path.read_text(encoding="utf-8")
        ass_text = result.ass_path.read_text(encoding="utf-8")
        assert "Hey villager" in srt_text
        assert "Run to the oak house" in srt_text
        assert "[V4+ Styles]" in ass_text
        assert "Dialogue: 0," in ass_text


class TestVideoCompositor:
    def test_escape_ffmpeg_filter_path_escapes_drive_colon(self) -> None:
        escaped = escape_ffmpeg_filter_path(Path("E:/Codes/mincrav/output/subtitles.ass"))
        assert "E\\:/" in escaped or "e\\:/" in escaped.lower()
        assert "\\" not in escaped.replace("\\:", "")

    def test_build_command_with_dialogue_sfx_and_subtitles(self, tmp_path: Path) -> None:
        cfg = AppConfig()
        sfx_dir = tmp_path / "assets" / "sfx"
        sfx_dir.mkdir(parents=True)
        (tmp_path / "assets" / "fonts").mkdir(parents=True)
        synthesize_fallback_wav("boom", sfx_dir / "creeper_fuse.wav")

        audio_engine = AudioEngine(config=cfg, project_root=tmp_path)
        audio_res = audio_engine.process_script(make_phase3_script(), tmp_path / "job", force_offline=True)

        raw_video = tmp_path / "job" / "raw_video.mp4"
        raw_video.write_bytes(b"FAKE_RAW_VIDEO")

        compositor = VideoCompositor(config=cfg, project_root=tmp_path)
        cmd, warnings = compositor.build_command(
            script=audio_res.script,
            raw_video_path=raw_video,
            output_mp4_path=tmp_path / "job" / "final.mp4",
            ass_subtitle_path=audio_res.ass_path,
        )

        assert warnings == []
        joined = " ".join(cmd)
        assert "amix=inputs=3" in joined  # 2 dialogues + 1 existing SFX
        assert "ass='" in joined
        assert "libx264" in cmd
        assert "aac" in cmd

    def test_missing_ffmpeg_binary_raises_clear_error(self, tmp_path: Path) -> None:
        cfg = AppConfig()
        compositor = VideoCompositor(config=cfg, project_root=tmp_path)
        raw_video = tmp_path / "raw_video.mp4"
        raw_video.write_bytes(b"FAKE")
        with pytest.raises(CompositorError, match="Portable FFmpeg executable not found"):
            compositor.composite(
                script=make_phase3_script(),
                raw_video_path=raw_video,
                output_mp4_path=tmp_path / "final.mp4",
            )

    def test_composite_with_mock_portable_ffmpeg(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ffmpeg_dir = tmp_path / "runtime" / "ffmpeg"
        ffmpeg_dir.mkdir(parents=True)
        fake_ffmpeg = ffmpeg_dir / "ffmpeg.exe"
        fake_ffmpeg.write_bytes(b"MZ_FAKE_PORTABLE_FFMPEG")

        cfg = AppConfig()
        audio_res = AudioEngine(config=cfg, project_root=tmp_path).process_script(
            make_phase3_script(), tmp_path / "job", force_offline=True
        )
        raw_video = tmp_path / "job" / "raw_video.mp4"
        raw_video.write_bytes(b"RAW")

        captured_cmd: list[str] = []

        def fake_run(cmd, **kwargs):
            captured_cmd.extend(cmd)
            Path(cmd[-1]).write_bytes(b"MUXED_MP4_DATA")

            class _Proc:
                returncode = 0
                stderr = ""
                stdout = ""

            return _Proc()

        monkeypatch.setattr("backend.pipeline.compositor.subprocess.run", fake_run)

        result = VideoCompositor(config=cfg, project_root=tmp_path).composite(
            script=audio_res.script,
            raw_video_path=raw_video,
            output_mp4_path=tmp_path / "job" / "final.mp4",
            ass_subtitle_path=audio_res.ass_path,
        )
        assert captured_cmd[0] == str(fake_ffmpeg.resolve())
        assert result.output_mp4.is_file()
        assert result.output_mp4.read_bytes() == b"MUXED_MP4_DATA"
        # creeper_fuse.wav was not created in tmp_path/assets/sfx -> cleanly warned, not crashed
        assert any("creeper_fuse.wav" in w for w in result.warnings)


@pytest.mark.skipif(
    not load_config(root=PROJECT_ROOT).ffmpeg_executable(PROJECT_ROOT).is_file(),
    reason="Portable FFmpeg not installed in ./runtime/ffmpeg/ffmpeg.exe",
)
def test_live_ffmpeg_end_to_end_subtitled_mp4(tmp_path: Path) -> None:
    """Generates a 10-second synthetic test video via portable FFmpeg and composites audio + ASS."""
    import subprocess

    cfg = load_config(root=PROJECT_ROOT)
    ffmpeg_exe = cfg.ffmpeg_executable(PROJECT_ROOT)
    audio_res = AudioEngine(config=cfg, project_root=PROJECT_ROOT).process_script(
        make_phase3_script(), tmp_path / "job", force_offline=True
    )

    raw_video = tmp_path / "job" / "raw_video.mp4"
    dur = audio_res.script.total_duration_sec
    subprocess.run(
        [
            str(ffmpeg_exe),
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x4488cc:s=540x960:r=30:d={dur:.2f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(raw_video),
        ],
        check=True,
        capture_output=True,
    )

    comp_res = VideoCompositor(config=cfg, project_root=PROJECT_ROOT).composite(
        script=audio_res.script,
        raw_video_path=raw_video,
        output_mp4_path=tmp_path / "job" / "final.mp4",
        ass_subtitle_path=audio_res.ass_path,
    )
    assert comp_res.output_mp4.is_file()
    assert comp_res.output_mp4.stat().st_size > 2048
