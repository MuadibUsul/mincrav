"""Unit & Integration Tests for P0 (IndexTTS-2 + afftdn), P1 (WSL2 google-colab-cli), and P2 (gflow-cli)."""

from __future__ import annotations

import io
import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from backend.audio_v2 import (
    DialogueActingBeat,
    IndexTTS2Provider,
    MultiVendorDialogueEngine,
)
from backend.audio_v2.providers import transcode_bytes_to_wav
from backend.config import PROJECT_ROOT, load_config
from backend.render_cloud import (
    ColabCLIRunner,
    GoogleFlowCLIAdapter,
    windows_to_wsl_path,
)
from backend.vsdl.models import VSDLI2VEnhanceSpec


def _make_wav_bytes(dur_sec: float = 0.45, sr: int = 24000) -> bytes:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.25 * np.sin(2.0 * math.pi * 220.0 * t)
    pcm = np.clip(sig * 32767.0, -32767.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_tiny_mp4(ffmpeg_exe: Path, out_mp4: Path) -> Path:
    cmd = [
        str(ffmpeg_exe),
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x224466:s=320x180:d=0.6:r=24",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return out_mp4


class _FakeHTTPResp:
    def __init__(self, status_code: int, content: bytes = b"") -> None:
        self.status_code = status_code
        self.content = content
        self.text = ""


class _FakeProc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_p0_indextts2_provider_emo_alpha_and_afftdn_denoise(tmp_path: Path) -> None:
    """Verify IndexTTS-2 emotion-to-emo_alpha curve, HTTP synthesis, router cascade & FFmpeg `afftdn` denoise."""
    cfg = load_config(root=PROJECT_ROOT)
    ffmpeg_exe = cfg.ffmpeg_executable(PROJECT_ROOT)
    assert ffmpeg_exe.is_file()

    ref_wav = tmp_path / "boss_cat_ref.wav"
    ref_wav.write_bytes(_make_wav_bytes(0.5))
    synth_bytes = _make_wav_bytes(0.6)

    captured: List[Dict[str, Any]] = []

    def fake_post(url: str, headers: Dict[str, str], json: Dict[str, Any], timeout: float) -> _FakeHTTPResp:
        assert url == "http://127.0.0.1:9880/v1/tts"
        assert headers.get("Authorization") == "Bearer local_secret"
        captured.append(json)
        return _FakeHTTPResp(200, content=synth_bytes)

    prov = IndexTTS2Provider(
        base_url="http://127.0.0.1:9880",
        api_key="local_secret",
        cfm_steps=40,
        use_fp16=True,
        voice_map={"胖橘老大": str(ref_wav)},
        project_root=tmp_path,
        http_post=fake_post,
    )
    assert prov.is_configured is True
    # Conversational calm/smug sits right in the 0.24-0.30 subtle-emotion range; climax scales up!
    assert 0.22 <= prov.resolve_emo_alpha("smug", 0.5) <= 0.32
    assert prov.resolve_emo_alpha("climax", 0.9) >= 0.75

    beat = DialogueActingBeat(
        shot_id="shot_001",
        scene_id="scene_01",
        language="zh",
        speaker="胖橘老大",
        role_archetype="scarred_mentor",
        raw_text="哼，当年这条街都是我罩着的。",
        clean_text="哼，当年这条街都是我罩着的。",
        emotion="smug",
        intensity=0.5,
    )

    cfg.audio_v2.zh_provider = "indextts2"
    cfg.audio_v2.indextts2_base_url = "http://127.0.0.1:9880"
    cfg.audio_v2.indextts2_api_key = "local_secret"
    cfg.audio_v2.indextts2_voice_map = {"胖橘老大": str(ref_wav)}
    cfg.audio_v2.indextts2_cfm_steps = 40
    cfg.audio_v2.enable_afftdn_denoise = True

    engine = MultiVendorDialogueEngine(PROJECT_ROOT, cfg, http_post=fake_post)
    engine.cache_dir = tmp_path / "tts_cache"
    engine.cache_dir.mkdir(parents=True, exist_ok=True)
    out_wav = tmp_path / "shot_001_zh.wav"
    res = engine.synthesize_beat(beat, out_wav)

    assert res.provider_used == "indextts2"
    assert res.wav_path.is_file() and res.duration_sec > 0.3
    assert len(captured) == 1
    assert captured[0]["cfm_steps"] == 40
    assert captured[0]["use_fp16"] is True
    assert captured[0]["speaker_wav"] == str(ref_wav.resolve())

    # Direct FFmpeg `afftdn` denoise test
    denoised_wav = tmp_path / "denoised.wav"
    dur_d = transcode_bytes_to_wav(synth_bytes, denoised_wav, ffmpeg_exe, denoise_afftdn=True)
    assert denoised_wav.is_file() and dur_d > 0.3


def test_p1_colab_cli_wsl2_path_and_ephemeral_runner(tmp_path: Path) -> None:
    """Verify Windows->WSL2 path translation and `colab run --gpu L4` command assembly."""
    assert windows_to_wsl_path(r"E:\Codes\mincrav\scripts\run_indextts2_server.py") == "/mnt/e/Codes/mincrav/scripts/run_indextts2_server.py"
    assert windows_to_wsl_path("/mnt/e/already/posix.py") == "/mnt/e/already/posix.py"

    job_py = tmp_path / "batch_job.py"
    job_py.write_text("print('ok')\n", encoding="utf-8")

    cmds: List[List[str]] = []

    def fake_run(cmd: List[str], **kwargs: Any) -> _FakeProc:
        cmds.append(cmd)
        return _FakeProc(0, stdout="Colab L4 job done\n", stderr="")

    runner = ColabCLIRunner(project_root=tmp_path, wsl_distro="Ubuntu", default_gpu="L4", runner=fake_run)
    res = runner.run_ephemeral_script(job_py, ["--batch", str(tmp_path / "in.json")], gpu="L4", use_wsl=True)
    assert res.returncode == 0
    assert res.gpu == "L4"
    assert cmds[0][:4] == ["wsl", "-d", "Ubuntu", "--"]
    assert "colab run --gpu L4" in cmds[0][-1]
    assert "/mnt/" in cmds[0][-1]


def test_p2_gflow_cli_adapter_pacing_and_conform(tmp_path: Path) -> None:
    """Verify gflow-cli image+video generation, safety cap, serial pacing, and FFmpeg frame conforming."""
    cfg = load_config(root=PROJECT_ROOT)
    ffmpeg_exe = cfg.ffmpeg_executable(PROJECT_ROOT)
    sample_mp4 = _make_tiny_mp4(ffmpeg_exe, tmp_path / "sample.mp4")

    # Validate VSDL schema accepts `provider: google_flow`
    spec = VSDLI2VEnhanceSpec(enabled=True, provider="google_flow", model="veo-3.1-fast", prompt="Anime duel")
    assert spec.provider == "google_flow"

    calls: List[List[str]] = []
    slept: List[float] = []

    def fake_run(cmd: List[str], **kwargs: Any) -> _FakeProc:
        calls.append(cmd)
        out_idx = cmd.index("--out-file") + 1
        out_p = Path(cmd[out_idx])
        if cmd[1] == "image":
            out_p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 300)
        else:
            out_p.write_bytes(sample_mp4.read_bytes())
        return _FakeProc(0, stdout=json.dumps({"output_path": str(out_p)}))

    GoogleFlowCLIAdapter._last_call_ts = 0.0
    adapter = GoogleFlowCLIAdapter(
        gflow_bin="gflow",
        project_root=tmp_path,
        min_interval_sec=5.0,
        max_shots_per_run=1,
        runner=fake_run,
        sleep_fn=lambda s: slept.append(s),
    )

    res = adapter.generate_video_shot(
        prompt="Lightning shonen katana slash",
        out_dir=tmp_path / "gflow_work",
        frames_dir=tmp_path / "frames",
        clip_out=tmp_path / "shot.mp4",
        ffmpeg_exe=ffmpeg_exe,
        target_width=640,
        target_height=360,
        target_fps=24,
        target_frame_count=10,
        mode="seedream_stylize_to_i2v",
        model="veo-3.1-fast",
        image_model="nano-banana-pro",
    )

    assert res.frame_count == 10
    assert Path(res.conformed_mp4).is_file()
    assert Path(res.keyframe_png or "").is_file()
    assert len(calls) == 2 and calls[0][1] == "image" and calls[1][1] == "video"
    # Pacing delay enforced between image call and video call
    assert len(slept) == 1 and slept[0] > 0.0

    # Second shot in same run must hit the safety cap (max_shots_per_run=1)
    with pytest.raises(RuntimeError, match="safety cap"):
        adapter.generate_video_shot(
            prompt="Second shot",
            out_dir=tmp_path / "gflow_work2",
            frames_dir=tmp_path / "frames2",
            clip_out=tmp_path / "shot2.mp4",
            ffmpeg_exe=ffmpeg_exe,
            target_width=640,
            target_height=360,
            target_fps=24,
            target_frame_count=10,
        )
