"""Standalone IndexTTS-2 (PyTorch CUDA FP16 + 40-step CFM + emo_alpha) Local & Cloud Microservice.

Run locally on Windows (NVIDIA RTX 2060 SUPER 8GB+) OR on any Linux cloud GPU (Colab L4, Modal, AutoDL):
    python scripts/run_indextts2_server.py --model-dir ./checkpoints/IndexTTS-2 --port 9880 --fp16

Then point MC-AutoStudio to it via `.env`:
    INDEXTTS2_BASE_URL=http://127.0.0.1:9880
and set `audio_v2.zh_provider = "indextts2"` in `config.json`!
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PORTABLE_INDEXTTS_ROOT = PROJECT_ROOT / "runtime" / "indextts2"
if PORTABLE_INDEXTTS_ROOT.is_dir() and str(PORTABLE_INDEXTTS_ROOT) not in sys.path:
    sys.path.insert(0, str(PORTABLE_INDEXTTS_ROOT))


def _default_portable_model_dir() -> Path:
    ckpt2 = PORTABLE_INDEXTTS_ROOT / "checkpoints_2"
    if (ckpt2 / "gpt.pth").is_file():
        return ckpt2
    ckpt1 = PORTABLE_INDEXTTS_ROOT / "checkpoints"
    if (ckpt1 / "gpt.pth").is_file():
        return ckpt1
    return PROJECT_ROOT / "checkpoints" / "IndexTTS-2"


class IndexTTS2Request(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    speaker_wav: str = Field(..., min_length=1)
    emo_audio_prompt: Optional[str] = None
    emo_vector: Optional[list[float]] = None
    emo_alpha: float = Field(default=0.28, ge=0.0, le=1.0)
    cfm_steps: int = Field(default=40, ge=5, le=100)
    use_fp16: bool = True
    target_duration_sec: Optional[float] = Field(default=None, ge=0.3, le=30.0)


def create_indextts2_app(
    model_dir: Path,
    cfg_path: Optional[Path] = None,
    use_fp16: bool = True,
    use_qwen_emo: bool = False,
    api_key: str = "",
) -> FastAPI:
    """Create a FastAPI service wrapping Bilibili's official PyTorch CUDA `IndexTTS2`."""
    app = FastAPI(title="MC-AutoStudio IndexTTS-2 Local/Cloud Server", version="1.0.0")
    state = {
        "engine": None,
        "model_dir": str(model_dir.resolve()),
        "use_fp16": bool(use_fp16),
        "use_qwen_emo": bool(use_qwen_emo),
    }

    gpu_lock = threading.Lock()

    def _get_engine():
        if state["engine"] is None:
            try:
                from indextts.infer_v2 import IndexTTS2  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Official Bilibili `indextts` package is not installed in this Python environment. "
                    "Install from https://github.com/index-tts/index-tts (CUDA PyTorch)."
                ) from exc
            eff_cfg = cfg_path or (model_dir / "config.yaml")
            aux_paths = None
            sibling_ckpt = model_dir.parent / "checkpoints"
            if not (model_dir / "hf_cache").is_dir() and (sibling_ckpt / "hf_cache").is_dir():
                from indextts.utils.model_download import ensure_models_available  # type: ignore[import-not-found]

                aux_paths = ensure_models_available(str(sibling_ckpt))

            init_kwargs = {
                "cfg_path": str(eff_cfg),
                "model_dir": str(model_dir),
                "use_fp16": bool(use_fp16),
                "use_cuda_kernel": False,
                **({"aux_paths": aux_paths} if aux_paths is not None else {}),
            }
            try:
                state["engine"] = IndexTTS2(**init_kwargs, use_qwen_emo=bool(use_qwen_emo))
            except TypeError:
                init_kwargs.pop("aux_paths", None)
                state["engine"] = IndexTTS2(**init_kwargs)
        return state["engine"]

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model_dir": state["model_dir"],
            "use_fp16": state["use_fp16"],
            "loaded": state["engine"] is not None,
        }

    @app.post("/v1/tts")
    def synthesize(req: IndexTTS2Request, authorization: Optional[str] = Header(default=None)):
        if api_key:
            expected = f"Bearer {api_key}"
            if (authorization or "").strip() != expected:
                raise HTTPException(status_code=401, detail="Invalid IndexTTS-2 API token")
        spk_path = Path(req.speaker_wav)
        if not spk_path.is_file():
            raise HTTPException(status_code=400, detail=f"Reference speaker WAV not found: {spk_path}")

        with gpu_lock:
            tts = _get_engine()
            with tempfile.TemporaryDirectory(prefix="indextts2_") as td:
                out_wav = Path(td) / "out.wav"
                infer_kwargs = {
                    "spk_audio_prompt": str(spk_path),
                    "text": req.text,
                    "output_path": str(out_wav),
                    "emo_alpha": float(req.emo_alpha),
                    "verbose": False,
                }
                if req.emo_audio_prompt and Path(req.emo_audio_prompt).is_file():
                    infer_kwargs["emo_audio_prompt"] = str(Path(req.emo_audio_prompt))
                if req.emo_vector and len(req.emo_vector) == 8:
                    infer_kwargs["emo_vector"] = [float(x) for x in req.emo_vector]
                # Pass diffusion steps if supported by installed IndexTTS2 version
                try:
                    tts.infer(**infer_kwargs, diffusion_steps=int(req.cfm_steps))
                except TypeError:
                    tts.infer(**infer_kwargs)
                if not out_wav.is_file():
                    raise HTTPException(status_code=500, detail="IndexTTS2 produced no WAV output")
                return Response(content=out_wav.read_bytes(), media_type="audio/wav")

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Run IndexTTS-2 FP16 CUDA HTTP microservice")
    parser.add_argument("--model-dir", default=str(_default_portable_model_dir()))
    parser.add_argument("--cfg-path", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    args = parser.parse_args()

    import uvicorn

    app = create_indextts2_app(
        model_dir=Path(args.model_dir),
        cfg_path=Path(args.cfg_path) if args.cfg_path else None,
        use_fp16=args.fp16,
        api_key=os.environ.get("INDEXTTS2_API_KEY", ""),
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
