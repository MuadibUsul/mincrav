"""Pydantic v2 Data Contracts for all 7 Studio Agents (Master Plan §3.1, P2-01).

Every agent output carries the mandatory provenance & audit envelope:
`schema_version`, `project_id`, `revision_id`, `source_hash`, `agent_id`,
`model_id`, `prompt_version`, `result`, `diagnostics`, `created_at`.
"""

from __future__ import annotations

from typing import Any, Dict, Generic, List, Literal, Optional, Tuple, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class AgentOutputEnvelope(BaseModel, Generic[T]):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "0.1.0"
    project_id: str
    revision_id: int
    source_hash: str
    agent_id: Literal[
        "director",
        "screenwriter",
        "storyboard",
        "world",
        "animation",
        "cinematography",
        "qa",
    ]
    model_id: str
    prompt_version: str
    token_usage: int = 0
    latency_ms: float = 0.0
    result: T
    diagnostics: List[str] = Field(default_factory=list)
    created_at: str


# 1. Director Agent Contracts
class CreativeBrief(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=120)
    prompt: str = Field(..., min_length=3, max_length=4000)
    style: str = "cinematic_voxel_rain_night"
    director_skill: str = "squared_cinematic"
    audience: str = "short_form_vertical"
    fps: int = Field(default=24, ge=12, le=60)
    duration_frames: int = Field(default=720, ge=24, le=216000)
    resolution: Tuple[int, int] = (1080, 1920)
    preferred_character: Optional[str] = None
    preferred_environment: Optional[str] = None


class RevisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_shots: List[str] = Field(..., min_length=1)
    reason: str
    directives: Dict[str, Any] = Field(default_factory=dict)


# 2. Screenwriter Agent Contract
class StoryBeat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    beat_id: str
    frame_range: Tuple[int, int]
    summary: str
    emotion: str = "suspense"
    dialogue_speaker: Optional[str] = None
    dialogue_text: Optional[str] = None


class StoryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    logline: str
    mood: str
    bgm_asset: Optional[str] = "heartbeat_tension.wav"
    beats: List[StoryBeat] = Field(..., min_length=1)


# 3. Storyboard Agent Contract
class ShotBlueprint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shot_id: str
    beat_id: str
    frame_range: Tuple[int, int]
    framing: Literal["establishing_wide", "medium_follow", "over_shoulder", "close_up"]
    camera_movement: Literal["static", "dolly", "pan", "shake", "orbit", "crane"]
    narrative_goal: str
    transition: Literal["cut", "fade_out"] = "cut"


class ShotPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shots: List[ShotBlueprint] = Field(..., min_length=1)


# 4. World Agent Contract
class PropPlacement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref_id: str
    asset_id: str
    uri: str
    instance_id: str
    position: Tuple[float, float, float]
    yaw_deg: float = 0.0
    scale: float = 1.0


class WorldPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    env_ref_id: str = "env_main"
    environment_asset_id: str
    environment_uri: str
    verified_anchors: List[str]
    props: List[PropPlacement] = Field(default_factory=list)


# 5. Animation Agent Contract
class PlannedClip(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip: str
    range: Tuple[int, int]
    layer: int = 0
    body_mask: Literal["full", "upper", "lower"] = "full"
    foot_lock: bool = True
    target_anchor: Optional[str] = None


class ShotMotionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shot_id: str
    position: Tuple[float, float, float]
    move_to: Optional[Tuple[float, float, float]] = None
    yaw_deg: float = 0.0
    actions: List[PlannedClip] = Field(..., min_length=1)
    keyframes: List[Dict[str, Any]] = Field(default_factory=list)
    polish: Dict[str, Any] = Field(default_factory=dict)
    events: List[Dict[str, Any]] = Field(default_factory=list)


class MotionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    char_ref_id: str = "hero"
    instance_id: str = "actor_main"
    character_asset_id: str
    character_uri: str
    rig_profile: str = "voxel_humanoid_v1"
    shot_motions: List[ShotMotionSpec] = Field(..., min_length=1)


# 6. Cinematography Agent Contract
class CameraRigSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: Literal[
        "establishing_dolly",
        "lead_follow",
        "follow_behind",
        "ots_anchor",
        "ots_dialogue",
        "two_shot",
        "portal_reveal_ots",
        "close_up_reaction",
        "orbit_hero",
    ] = "lead_follow"
    subject: str = "hero.head"
    secondary_target: Optional[str] = None
    axis_side: Literal["right", "left"] = "right"
    shot_scale: Literal["ELS", "LS", "MLS", "MS", "MCU", "CU", "ECU"] = "MS"
    focal_length_mm: Optional[float] = None
    end_focal_length_mm: Optional[float] = None
    dolly_push_m: float = 0.35
    elevation_m: float = 0.06
    damping_sec: float = 0.34
    handheld_profile: Literal["tripod", "steadicam", "handheld_organic", "combat_kinetic"] = "steadicam"
    screen_offset: Optional[Tuple[float, float]] = None
    rack_focus: Optional[Dict[str, Any]] = None


class ShotCameraLightSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shot_id: str
    focal_length_mm: float = 35.0
    position: Tuple[float, float, float] = (0.0, -4.5, 1.55)
    look_at: Tuple[float, float, float] = (0.0, 0.0, 1.35)
    roll_deg: float = 0.0
    dof_fstop: float = 2.8
    handheld_sway: float = 0.18
    rig: Optional[CameraRigSpec] = None
    movement_type: Literal["static", "dolly", "pan", "shake", "orbit", "crane"] = "static"
    movement_to: Optional[Tuple[float, float, float]] = None
    look_at_to: Optional[Tuple[float, float, float]] = None
    orbit_deg: Optional[float] = None
    keyframes: List[Dict[str, Any]] = Field(default_factory=list)
    lighting_preset: Literal[
        "night_rain",
        "daylight_clear",
        "golden_hour",
        "epic_godrays",
        "interior_red_glow",
        "snow_overcast",
    ] = "night_rain"
    exposure: float = 0.15
    weather: Literal["clear", "rain", "fog", "snow", "embers"] = "clear"


class CameraLightPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shots: List[ShotCameraLightSpec] = Field(..., min_length=1)


# 7. QA Agent Contract
class VisualQAIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_id: str
    category: Literal["EXPOSURE", "OCCLUSION", "ANCHOR_REACH", "CONTINUITY", "FRAME_DROP", "NARRATIVE"]
    severity: Literal["ERROR", "WARNING"]
    shot_id: str
    frame_range: Tuple[int, int]
    evidence: str
    suggested_vsdl_field: str
    suggested_value: Any
    confidence: float = Field(..., ge=0.0, le=1.0)


class VisualQAReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_passed: bool
    summary: str
    issues: List[VisualQAIssue] = Field(default_factory=list)
