"""Single Source of Truth data contracts for MC-AutoStudio (Pydantic v2).

All pipeline stages (LLM Director, Audio Engine, Headless Blender Engine,
FFmpeg Compositor, FastAPI Backend) communicate strictly through `ProjectScript`.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

EmotionType = Literal["neutral", "happy", "angry", "surprised", "sad"]
RenderPreset = Literal["fast", "cinematic"]
CameraPreset = Literal["wide", "close_up", "over_shoulder", "slow_push_in", "shake"]
FacingDirection = Literal["N", "S", "E", "W"]
ShotEngine = Literal["blender", "ai_video", "mc_bot"]
AIVideoMode = Literal["i2v_api", "ken_burns_static"]
MCBotCaptureMode = Literal["replay_mod", "ffmpeg_window", "mock"]
PackCategory = Literal["voxel", "stylized_3d", "anime_cel", "studio_podcast", "horror", "cinematic"]
CoordinateMode = Literal["voxel_int", "world_float"]
LightingMood = Literal["daylight", "neon_night", "golden_hour", "studio_soft", "horror_fog"]
ProxyStyle = Literal["minecraft_blocky", "stylized_humanoid", "anime_smooth", "podcast_host"]

_PROJECT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _validate_non_empty_text(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    return cleaned


def _validate_safe_filename(value: str, field_name: str) -> str:
    cleaned = _validate_non_empty_text(value, field_name)
    if (
        "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or ":" in cleaned
        or "\x00" in cleaned
    ):
        raise ValueError(
            f"{field_name} must be a plain filename without path separators or traversal: {value!r}"
        )
    return cleaned


class Dialogue(BaseModel):
    """Spoken dialogue line and audio-driven lip-sync amplitude envelope."""

    model_config = ConfigDict(extra="forbid")

    character: str = Field(..., description="Speaking character name (e.g., 'Steve')")
    text: str = Field(..., description="Dialogue subtitle and TTS text")
    emotion: EmotionType = Field(
        default="neutral",
        description="Facial expression / vocal delivery cue",
    )
    audio_path: Optional[str] = Field(
        default=None,
        description="Relative or job-local path to generated TTS audio file",
    )
    lip_sync_frames: List[float] = Field(
        default_factory=list,
        description="Normalized [0.0, 1.0] per-frame audio amplitude values for mouth animation",
    )

    @field_validator("character")
    @classmethod
    def validate_character(cls, value: str) -> str:
        return _validate_non_empty_text(value, "character")

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return _validate_non_empty_text(value, "text")

    @field_validator("audio_path")
    @classmethod
    def validate_audio_path(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _validate_non_empty_text(value, "audio_path")

    @field_validator("lip_sync_frames")
    @classmethod
    def validate_lip_sync_frames(cls, values: List[float]) -> List[float]:
        for idx, val in enumerate(values):
            if isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"lip_sync_frames[{idx}] must be a finite float")
            if val < 0.0 or val > 1.0:
                raise ValueError(
                    f"lip_sync_frames[{idx}] must be between 0.0 and 1.0, got {val}"
                )
        return values


class CameraConfig(BaseModel):
    """Deterministic camera framing preset relative to a target character."""

    model_config = ConfigDict(extra="forbid")

    preset: CameraPreset = Field(..., description="Deterministic camera framing preset")
    target_char: str = Field(..., description="Actor name this camera frames")

    @field_validator("target_char")
    @classmethod
    def validate_target_char(cls, value: str) -> str:
        return _validate_non_empty_text(value, "target_char")


class AssetPackManifest(BaseModel):
    """Metadata manifest (`pack.json`) describing a pluggable 3D animation asset pack."""

    model_config = ConfigDict(extra="forbid")

    pack_id: str = Field(..., description="Unique filesystem-safe asset pack identifier")
    name: str = Field(..., description="Human-readable asset pack name")
    category: PackCategory = Field(..., description="Animation genre/visual category")
    description: str = Field(..., description="Short description shown in the Web UI")
    coordinate_mode: CoordinateMode = Field(
        default="world_float",
        description="Whether actors default to integer voxel coordinates or smooth world floats",
    )
    lighting_mood: LightingMood = Field(
        default="daylight",
        description="Procedural lighting and atmosphere preset when scene has no lights",
    )
    proxy_style: ProxyStyle = Field(
        default="stylized_humanoid",
        description="Procedural proxy geometry style when external .blend rigs are absent",
    )
    default_scene: str = Field(..., description="Default scene .blend filename")
    default_rigs: List[str] = Field(default_factory=list, description="Default character rig filenames")
    default_actions: List[str] = Field(
        default_factory=lambda: ["idle", "walk", "talk", "shock"],
        description="Default reusable NLA action names",
    )
    director_style_prompt: str = Field(
        ...,
        description="Genre-specific directing guidelines injected into LLM Director prompts",
    )
    subtitle_color: str = Field(
        default="&H00FFFFFF",
        description="ASS PrimaryColour in &HAABBGGRR format",
    )

    @field_validator("pack_id")
    @classmethod
    def validate_pack_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _PROJECT_ID_PATTERN.match(cleaned):
            raise ValueError(f"Invalid pack_id: {value!r}")
        return cleaned

    @field_validator("name", "description", "director_style_prompt")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        return _validate_non_empty_text(value, "manifest field")

    @field_validator("default_scene")
    @classmethod
    def validate_default_scene(cls, value: str) -> str:
        return _validate_safe_filename(value, "default_scene")


class ActorDirective(BaseModel):
    """Character placement (voxel grid_pos or world_pos) and pre-rigged NLA action directive."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Unique actor name within the shot (e.g., 'Steve')")
    rig_asset: str = Field(..., description="Character rig filename in pack/assets rigs/")
    grid_pos: Optional[Tuple[StrictInt, StrictInt, StrictInt]] = Field(
        default=None,
        description="Minecraft integer voxel coordinates (x, y, z) to prevent floating/clipping",
    )
    world_pos: Optional[Tuple[float, float, float]] = Field(
        default=None,
        description="Smooth floating-point world coordinates (x, y_up, z) for non-voxel packs",
    )
    move_to: Optional[Tuple[float, float, float]] = Field(
        default=None,
        description="Optional end-of-shot destination (x, y_up, z) for smooth movement interpolation",
    )
    facing: FacingDirection = Field(..., description="Cardinal facing direction (N, S, E, W)")
    action: str = Field(
        ...,
        description="Reusable NLA action name in assets/actions/ (e.g., 'idle', 'walk', 'talk')",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _validate_non_empty_text(value, "name")

    @field_validator("rig_asset")
    @classmethod
    def validate_rig_asset(cls, value: str) -> str:
        return _validate_safe_filename(value, "rig_asset")

    @field_validator("action")
    @classmethod
    def validate_action(cls, value: str) -> str:
        return _validate_safe_filename(value, "action")

    @field_validator("world_pos", "move_to")
    @classmethod
    def validate_float_coords(cls, value: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        if value is None:
            return None
        for idx, coord in enumerate(value):
            if isinstance(coord, bool) or not math.isfinite(coord):
                raise ValueError(f"Coordinate index {idx} must be a finite float")
        return value

    @model_validator(mode="after")
    def validate_position_present(self) -> ActorDirective:
        if self.grid_pos is None and self.world_pos is None:
            raise ValueError(f"Actor {self.name!r} must specify either grid_pos or world_pos")
        return self

    def effective_pos(self) -> Tuple[float, float, float]:
        if self.world_pos is not None:
            return self.world_pos
        assert self.grid_pos is not None
        return (float(self.grid_pos[0]), float(self.grid_pos[1]), float(self.grid_pos[2]))


class SFXEvent(BaseModel):
    """Timed Minecraft sound effect cue relative to shot start."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="SFX filename in assets/sfx/")
    offset_sec: float = Field(..., ge=0.0, description="Start offset in seconds from shot start")
    volume: float = Field(default=1.0, ge=0.0, le=2.0, description="Linear volume multiplier")

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _validate_safe_filename(value, "name")

    @field_validator("offset_sec", "volume")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("SFX timing and volume must be finite numbers")
        return value


class AIVideoConfig(BaseModel):
    """Route A (AI Image-to-Video API / zero-cost Ken Burns fallback) shot settings."""

    model_config = ConfigDict(extra="forbid")

    image_prompt: str = Field(..., description="English prompt for first-frame generation/lock")
    motion_prompt: str = Field(
        default="smooth cinematic camera push-in, subtle ambient motion",
        description="Camera/action motion prompt for I2V API",
    )
    mode: AIVideoMode = Field(
        default="i2v_api",
        description="'i2v_api' for cloud I2V or 'ken_burns_static' for zero-cost FFmpeg zoompan",
    )
    disable_native_audio: bool = Field(
        default=True,
        description="Always mute native AI video audio to save API cost and keep local TTS sync",
    )

    @field_validator("image_prompt", "motion_prompt")
    @classmethod
    def validate_prompts(cls, value: str) -> str:
        return _validate_non_empty_text(value, "prompt")


class MCBotConfig(BaseModel):
    """Route B (Node.js Mineflayer + Replay Mod / FFmpeg window capture) shot settings."""

    model_config = ConfigDict(extra="forbid")

    server_host: str = Field(default="127.0.0.1", description="Local Minecraft server host")
    server_port: StrictInt = Field(default=25565, ge=1, le=65535, description="Local MC server port")
    bot_actions: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Sequential Mineflayer bot directives (e.g. walk_to, look_at, chat, swing)",
    )
    capture_mode: MCBotCaptureMode = Field(
        default="ffmpeg_window",
        description="'replay_mod', 'ffmpeg_window' (gdigrab), or 'mock' (headless dummy MP4)",
    )

    @field_validator("server_host")
    @classmethod
    def validate_host(cls, value: str) -> str:
        return _validate_non_empty_text(value, "server_host")


class Shot(BaseModel):
    """Single animated camera shot with pluggable engine routing, actors, dialogue, and SFX."""

    model_config = ConfigDict(extra="forbid")

    shot_id: StrictInt = Field(..., ge=1, description="1-based unique shot identifier")
    engine: ShotEngine = Field(
        default="blender",
        description="Rendering engine for this shot: 'blender' (Route C), 'ai_video' (Route A), or 'mc_bot' (Route B)",
    )
    duration_sec: float = Field(
        ...,
        gt=0.0,
        le=600.0,
        description="Shot duration in seconds (overwritten by audio_engine after TTS)",
    )
    dialogue: Optional[Dialogue] = Field(default=None, description="Optional spoken line")
    camera: CameraConfig = Field(..., description="Deterministic camera preset and target")
    actors: List[ActorDirective] = Field(
        ...,
        min_length=1,
        description="Actors present in this shot (at least one required)",
    )
    sfx: List[SFXEvent] = Field(default_factory=list, description="Sound effect cues")
    ai_config: Optional[AIVideoConfig] = Field(
        default=None,
        description="Configuration for Route A (ai_video) shots",
    )
    mc_bot_config: Optional[MCBotConfig] = Field(
        default=None,
        description="Configuration for Route B (mc_bot) shots",
    )

    @field_validator("duration_sec")
    @classmethod
    def validate_duration_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("duration_sec must be finite")
        return value

    @model_validator(mode="after")
    def validate_shot_consistency(self) -> Shot:
        actor_names: set[str] = set()
        for actor in self.actors:
            if actor.name in actor_names:
                raise ValueError(f"Duplicate actor name in shot {self.shot_id}: {actor.name!r}")
            actor_names.add(actor.name)

        if self.camera.target_char not in actor_names:
            raise ValueError(
                f"camera.target_char {self.camera.target_char!r} not found in shot "
                f"{self.shot_id} actors: {sorted(actor_names)}"
            )

        for event in self.sfx:
            if event.offset_sec > self.duration_sec:
                raise ValueError(
                    f"SFX {event.name!r} offset_sec ({event.offset_sec}) exceeds shot "
                    f"{self.shot_id} duration_sec ({self.duration_sec})"
                )
        return self


class ProjectScript(BaseModel):
    """Top-level MC-AutoStudio project script shared across every pipeline module."""

    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(..., description="Unique filesystem-safe project/job identifier")
    title: str = Field(..., description="Human-readable story title")
    render_preset: RenderPreset = Field(
        default="fast",
        description="Render engine preset: 'fast' (EEVEE Next) or 'cinematic' (Cycles OptiX/CUDA)",
    )
    resolution: Tuple[StrictInt, StrictInt] = Field(
        default=(1080, 1920),
        description="Output video (width, height) in pixels; must be even integers",
    )
    fps: StrictInt = Field(default=30, ge=1, le=120, description="Frames per second")
    asset_pack: str = Field(
        default="minecraft_voxel",
        description="Asset pack identifier under assets/packs/ (e.g. minecraft_voxel, cyberpunk_scifi, anime_cel, studio_podcast)",
    )
    scene_asset: str = Field(..., description="World .blend filename in pack or assets/scenes/")
    bgm_asset: Optional[str] = Field(
        default=None,
        description="Optional looping background music filename in pack bgm/ or assets/sfx/",
    )
    bgm_volume: float = Field(
        default=0.18,
        ge=0.0,
        le=1.0,
        description="Linear volume multiplier for optional background music",
    )
    enable_subtitles: bool = Field(
        default=True,
        description="Whether to burn ASS subtitles onto the composited MP4",
    )
    shots: List[Shot] = Field(..., min_length=1, description="Ordered list of shots")

    @field_validator("asset_pack")
    @classmethod
    def validate_asset_pack(cls, value: str) -> str:
        cleaned = value.strip()
        if not _PROJECT_ID_PATTERN.match(cleaned):
            raise ValueError(f"Invalid asset_pack identifier: {value!r}")
        return cleaned

    @field_validator("bgm_asset")
    @classmethod
    def validate_bgm_asset(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _validate_safe_filename(value, "bgm_asset")

    @field_validator("project_id")
    @classmethod
    def validate_project_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not _PROJECT_ID_PATTERN.match(cleaned):
            raise ValueError(
                "project_id must be 1-64 characters matching ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
            )
        return cleaned

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return _validate_non_empty_text(value, "title")

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, value: Tuple[int, int]) -> Tuple[int, int]:
        width, height = value
        if width < 64 or height < 64 or width > 7680 or height > 7680:
            raise ValueError(
                f"resolution dimensions must be between 64 and 7680, got {value}"
            )
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError(
                f"resolution dimensions must be even integers for H.264 encoding, got {value}"
            )
        return value

    @field_validator("scene_asset")
    @classmethod
    def validate_scene_asset(cls, value: str) -> str:
        return _validate_safe_filename(value, "scene_asset")

    @model_validator(mode="after")
    def validate_shots_order(self) -> ProjectScript:
        seen_ids: set[int] = set()
        prev_id = 0
        for shot in self.shots:
            if shot.shot_id in seen_ids:
                raise ValueError(f"Duplicate shot_id: {shot.shot_id}")
            if shot.shot_id <= prev_id:
                raise ValueError(
                    f"shots must be ordered by strictly ascending shot_id "
                    f"(got {shot.shot_id} after {prev_id})"
                )
            seen_ids.add(shot.shot_id)
            prev_id = shot.shot_id
        return self

    @property
    def total_duration_sec(self) -> float:
        return sum(shot.duration_sec for shot in self.shots)

    @property
    def total_frames(self) -> int:
        return sum(max(1, round(shot.duration_sec * self.fps)) for shot in self.shots)
