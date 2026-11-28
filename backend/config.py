"""Portable configuration loader for MC-AutoStudio.

All runtime executables are resolved strictly relative to the project root
(`./runtime/python`, `./runtime/blender/blender.exe`, `./runtime/ffmpeg/ffmpeg.exe`)
with zero reliance on global system PATH.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Literal, Tuple

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from backend.schemas import RenderPreset

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RuntimePathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    python: str = "./runtime/python/python.exe"
    blender: str = "./runtime/blender/blender.exe"
    ffmpeg: str = "./runtime/ffmpeg/ffmpeg.exe"
    ffprobe: str = "./runtime/ffmpeg/ffprobe.exe"
    node: str = "./runtime/node/node.exe"

    @field_validator("python", "blender", "ffmpeg", "ffprobe", "node")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Runtime path cannot be empty")
        if Path(cleaned).is_absolute():
            raise ValueError(
                f"Runtime path must be relative to project root for portability: {cleaned!r}"
            )
        return cleaned


class I2VConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t2i_api_base: str = "https://api.openai.com/v1"
    t2i_api_key: str = ""
    t2i_model: str = "gpt-image-1"
    i2v_api_base: str = ""
    i2v_api_key: str = ""
    i2v_model: str = "kling-v1.6"


class MCServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_host: str = "127.0.0.1"
    default_port: StrictInt = Field(default=25565, ge=1, le=65535)
    window_title: str = "Minecraft"
    launcher_path: str = ""
    server_dir: str = ""


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["openai_compatible"] = "openai_compatible"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)


class TTSConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["edge_tts", "elevenlabs", "fish_audio"] = "edge_tts"
    edge_voice: str = "en-US-ChristopherNeural"
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = ""
    elevenlabs_model_id: str = "eleven_v3"
    elevenlabs_voice_map: Dict[str, str] = Field(default_factory=dict)
    elevenlabs_auto_sfx: bool = True
    draft_free_tts: bool = True
    fish_audio_api_key: str = ""
    fish_audio_reference_id: str = ""


class AudioV2Config(BaseModel):
    """Clean-Slate Optimal Dual-Master Cinema Audio v2 Configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    dual_master_default: bool = True
    zh_provider: Literal[
        "auto",
        "indextts2",
        "volcengine_seed",
        "minimax_speech02",
        "fish_audio_s1",
        "openai_sts_hybrid",
        "elevenlabs_v3",
    ] = "auto"
    en_provider: Literal[
        "auto",
        "elevenlabs_sts_hybrid",
        "elevenlabs_v3",
        "indextts2",
        "openai_audio",
        "minimax_speech02",
    ] = "auto"
    enable_scene_acting_guide: bool = True
    acting_guide_model: str = "gpt-4o-audio-preview"
    openai_audio_api_key: str = ""
    volcengine_ark_api_key: str = ""
    volcengine_ark_model: str = "doubao-seed-evolving"
    volcengine_app_id: str = ""
    volcengine_access_token: str = ""
    volcengine_resource_id: str = "seed-tts-3.0"
    volcengine_voice_map: Dict[str, str] = Field(default_factory=dict)
    minimax_api_key: str = ""
    minimax_group_id: str = ""
    minimax_model: str = "speech-02-hd"
    minimax_voice_map: Dict[str, str] = Field(default_factory=dict)
    fish_audio_model: str = "s1"
    fish_audio_voice_map: Dict[str, str] = Field(default_factory=dict)
    v2a_foley_provider: Literal["auto", "mirelo", "fal_mmaudio", "layered_library"] = "auto"
    mirelo_api_key: str = ""
    fal_api_key: str = ""
    bgm_provider: Literal[
        "auto",
        "epidemic_stems",
        "udio_demucs",
        "elevenlabs_demucs",
        "adaptive_stems",
    ] = "auto"
    epidemic_api_key: str = ""
    udio_api_key: str = ""
    enable_demucs_stem_split: bool = True
    indextts2_base_url: str = ""
    indextts2_api_key: str = ""
    indextts2_cfm_steps: StrictInt = Field(default=40, ge=5, le=100)
    indextts2_fp16: bool = True
    indextts2_default_emo_alpha: float = Field(default=0.28, ge=0.0, le=1.0)
    indextts2_voice_map: Dict[str, str] = Field(default_factory=dict)
    enable_afftdn_denoise: bool = True


class RenderClusterConfig(BaseModel):
    """Multi-Channel Cloud, Hybrid, Google Colab CLI & Google Flow Configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["local", "remote_worker", "serverless", "hybrid", "colab_pack"] = "local"
    fallback_to_local: bool = True
    max_cloud_concurrency: StrictInt = Field(default=8, ge=1, le=64)
    remote_endpoints: List[str] = Field(default_factory=list)
    remote_api_key: str = ""
    serverless_provider: Literal["none", "runpod", "modal"] = "none"
    runpod_endpoint_id: str = ""
    runpod_api_key: str = ""
    modal_webhook_url: str = ""
    modal_auth_token: str = ""
    colab_drive_sync_dir: str = ""
    colab_auto_unassign_runtime: bool = True
    colab_wsl_distro: str = "Ubuntu"
    colab_default_gpu: str = "L4"
    gflow_executable: str = ""
    gflow_min_interval_sec: float = Field(default=12.0, ge=0.0, le=300.0)
    gflow_max_shots_per_run: StrictInt = Field(default=8, ge=1, le=50)


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: StrictInt = Field(default=8765, ge=1024, le=65535)


class Mesh3DConfig(BaseModel):
    """Cloud Image-to-3D & Local GLB Adapter Configuration (Tripo3D v2 prioritized)."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["procedural_organic", "tripo3d", "local_glb"] = "tripo3d"
    tripo_api_base: str = "https://api.tripo3d.ai/v2/openapi"
    tripo_api_key: str = ""
    tripo_model_version: str = "v2.5-20250123"
    custom_api_base: str = ""
    custom_api_key: str = ""


class MohoConfig(BaseModel):
    """Native Moho Pro 13/14 2D Animation Engine Configuration."""

    model_config = ConfigDict(extra="forbid")

    executable: str = ""
    antialiasing: bool = True
    extra_quality: bool = True
    multithread: bool = True
    preview_half_size: bool = False


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    render_preset: RenderPreset = "fast"
    resolution: Tuple[StrictInt, StrictInt] = (1080, 1920)
    fps: StrictInt = Field(default=30, ge=1, le=120)
    paths: RuntimePathsConfig = Field(default_factory=RuntimePathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    i2v: I2VConfig = Field(default_factory=I2VConfig)
    mc_server: MCServerConfig = Field(default_factory=MCServerConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    audio_v2: AudioV2Config = Field(default_factory=AudioV2Config)
    render_cluster: RenderClusterConfig = Field(default_factory=RenderClusterConfig)
    mesh3d: Mesh3DConfig = Field(default_factory=Mesh3DConfig)
    moho: MohoConfig = Field(default_factory=MohoConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def resolve_path(self, relative_path: str, root: Path = PROJECT_ROOT) -> Path:
        return (root / relative_path).resolve()

    def blender_executable(self, root: Path = PROJECT_ROOT) -> Path:
        return self.resolve_path(self.paths.blender, root)

    def ffmpeg_executable(self, root: Path = PROJECT_ROOT) -> Path:
        return self.resolve_path(self.paths.ffmpeg, root)

    def ffprobe_executable(self, root: Path = PROJECT_ROOT) -> Path:
        return self.resolve_path(self.paths.ffprobe, root)

    def python_executable(self, root: Path = PROJECT_ROOT) -> Path:
        return self.resolve_path(self.paths.python, root)

    def node_executable(self, root: Path = PROJECT_ROOT) -> Path:
        return self.resolve_path(self.paths.node, root)


SECRET_FIELDS = {
    "OPENAI_API_KEY": ("llm", "api_key"),
    "T2I_API_KEY": ("i2v", "t2i_api_key"),
    "I2V_API_KEY": ("i2v", "i2v_api_key"),
    "ELEVENLABS_API_KEY": ("tts", "elevenlabs_api_key"),
    "FISH_AUDIO_API_KEY": ("tts", "fish_audio_api_key"),
    "OPENAI_AUDIO_API_KEY": ("audio_v2", "openai_audio_api_key"),
    "VOLCENGINE_ARK_API_KEY": ("audio_v2", "volcengine_ark_api_key"),
    "VOLCENGINE_ACCESS_TOKEN": ("audio_v2", "volcengine_access_token"),
    "MINIMAX_API_KEY": ("audio_v2", "minimax_api_key"),
    "MIRELO_API_KEY": ("audio_v2", "mirelo_api_key"),
    "FAL_API_KEY": ("audio_v2", "fal_api_key"),
    "EPIDEMIC_API_KEY": ("audio_v2", "epidemic_api_key"),
    "UDIO_API_KEY": ("audio_v2", "udio_api_key"),
    "RENDER_CLUSTER_API_KEY": ("render_cluster", "remote_api_key"),
    "RUNPOD_API_KEY": ("render_cluster", "runpod_api_key"),
    "MODAL_AUTH_TOKEN": ("render_cluster", "modal_auth_token"),
    "TRIPO3D_API_KEY": ("mesh3d", "tripo_api_key"),
    "MESH3D_API_KEY": ("mesh3d", "custom_api_key"),
    "INDEXTTS2_API_KEY": ("audio_v2", "indextts2_api_key"),
}


def load_config(config_path: Path | None = None, root: Path = PROJECT_ROOT) -> AppConfig:
    """Load public settings, then overlay local secrets without changing process environment."""
    target = config_path or (root / "config.json")
    raw_data = json.loads(target.read_text(encoding="utf-8"))
    config = AppConfig.model_validate(raw_data)
    local_env = dotenv_values(root / ".env")
    for env_name, (section, field) in SECRET_FIELDS.items():
        value = os.environ.get(env_name) or local_env.get(env_name)
        if value:
            setattr(getattr(config, section), field, value)
    for env_name, field in (("OPENAI_BASE_URL", "base_url"), ("OPENAI_MODEL", "model")):
        value = os.environ.get(env_name) or local_env.get(env_name)
        if value:
            setattr(config.llm, field, value)
    idx_url = os.environ.get("INDEXTTS2_BASE_URL") or local_env.get("INDEXTTS2_BASE_URL")
    if idx_url:
        config.audio_v2.indextts2_base_url = idx_url
    moho_exe_env = os.environ.get("MOHO_EXECUTABLE") or local_env.get("MOHO_EXECUTABLE")
    if moho_exe_env:
        config.moho.executable = moho_exe_env
    return config


def public_config(config: AppConfig) -> dict:
    data = config.model_dump()
    configured = {}
    for env_name, (section, field) in SECRET_FIELDS.items():
        configured[env_name] = bool(data[section][field])
        data[section][field] = ""
    return {"config": data, "secrets": configured}


def save_config(config: AppConfig, root: Path = PROJECT_ROOT, clear_secrets: set[str] | None = None) -> None:
    """Keep credentials out of config.json; blank submitted fields retain saved keys."""
    existing = load_config(root=root)
    local_env = dict(dotenv_values(root / ".env"))
    clear_secrets = clear_secrets or set()
    if unknown := clear_secrets - SECRET_FIELDS.keys():
        raise ValueError(f"Unknown secrets: {', '.join(sorted(unknown))}")
    for env_name, (section, field) in SECRET_FIELDS.items():
        incoming = getattr(getattr(config, section), field)
        previous = getattr(getattr(existing, section), field)
        if env_name in clear_secrets:
            if env_name in os.environ:
                raise ValueError(f"{env_name} is set by the process environment and cannot be cleared here")
            local_env.pop(env_name, None)
        elif incoming:
            local_env[env_name] = incoming
        elif previous and env_name not in os.environ:
            local_env[env_name] = previous
        setattr(getattr(config, section), field, "")
    for env_name, field in (("OPENAI_BASE_URL", "base_url"), ("OPENAI_MODEL", "model")):
        if env_name in local_env and env_name not in os.environ:
            local_env[env_name] = getattr(config.llm, field)

    env_path = root / ".env"
    env_tmp = root / ".env.tmp"
    env_lines = [f"{key}={json.dumps(value)}" for key, value in local_env.items() if value is not None]
    env_tmp.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    if os.name != "nt":
        env_tmp.chmod(0o600)
    env_tmp.replace(env_path)

    config_path = root / "config.json"
    config_tmp = root / "config.json.tmp"
    config_tmp.write_text(json.dumps(config.model_dump(), indent=2), encoding="utf-8")
    config_tmp.replace(config_path)


def migrate_legacy_secrets(root: Path = PROJECT_ROOT) -> None:
    """Move credentials from older config.json files into the ignored local .env file."""
    config = AppConfig.model_validate_json((root / "config.json").read_text(encoding="utf-8"))
    if any(getattr(getattr(config, section), field) for section, field in SECRET_FIELDS.values()):
        local_env = dotenv_values(root / ".env")
        for env_name, (section, field) in SECRET_FIELDS.items():
            if os.environ.get(env_name) or local_env.get(env_name):
                setattr(getattr(config, section), field, "")
        save_config(config, root=root)
