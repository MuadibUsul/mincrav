"""Pydantic v2 data contracts for VSDL 0.1.0 and Asset Manifests (Master Plan §4 & §8)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_ASSET_URI_RE = re.compile(r"^asset://([a-z0-9_-]+)/([a-z0-9_-]+)@(\d+\.\d+\.\d+)$")
_ANCHOR_REF_RE = re.compile(r"^([A-Za-z0-9_-]+)\.([A-Za-z0-9_.-]+)$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _check_vec3(v: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    for i, c in enumerate(v):
        if isinstance(c, bool) or not math.isfinite(c):
            raise ValueError(f"{label}[{i}] must be a finite number")
    return (float(v[0]), float(v[1]), float(v[2]))


class AssetLicenseSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = Field(..., min_length=1)
    commercial_use: bool = False


class AssetProvenanceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., min_length=1)
    author: str = "unknown"
    evidence_uri: str = ""


class AssetPhysicsSpec(BaseModel):
    """Optional real-world physical mass, CoM lever arm & restitution metadata."""

    model_config = ConfigDict(extra="forbid")

    category: str = "balanced_1h"
    mass_kg: float = Field(default=1.0, gt=0.0, le=5000.0)
    com_dist_m: float = Field(default=0.20, ge=0.0, le=5.0)
    length_m: float = Field(default=0.80, gt=0.0, le=20.0)
    grip_hands: Literal[1, 2] = 1
    restitution: float = Field(default=0.25, ge=0.0, le=1.0)
    embeds_on_hit: bool = False
    fragile_shatter: bool = False
    default_strike_speed_m_s: float = Field(default=10.0, gt=0.0, le=200.0)
    impact_impulse_multiplier: float = Field(default=1.0, gt=0.0, le=20.0)


class AssetManifestModel(BaseModel):
    """Immutable versioned asset registry record (`assets/registry/*.manifest.json`)."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str
    version: str
    uri: str
    content_sha256: str
    file_path: str
    type: Literal["character", "environment", "prop"]
    format: Literal["blend", "glb", "obj", "moho"]
    rig_profile: Optional[str] = None
    archetype: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    bounds_m: Tuple[float, float, float]
    anchors: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    capabilities: List[str] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)
    license: AssetLicenseSpec
    provenance: AssetProvenanceSpec
    physics: Optional[AssetPhysicsSpec] = None

    @field_validator("asset_id")
    @classmethod
    def check_asset_id(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"Invalid asset_id: {v!r}")
        return v

    @field_validator("uri")
    @classmethod
    def check_uri(cls, v: str) -> str:
        if not _ASSET_URI_RE.match(v):
            raise ValueError(f"Invalid asset URI (expected asset://<kind>/<id>@<semver>): {v!r}")
        return v

    @field_validator("content_sha256")
    @classmethod
    def check_sha256(cls, v: str) -> str:
        if not _SHA256_RE.match(v):
            raise ValueError(f"Invalid SHA-256 hex digest: {v!r}")
        return v


class VSDLFilmSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1)
    fps: StrictInt = Field(default=24, ge=12, le=60)
    duration_frames: StrictInt = Field(..., ge=1, le=216000)
    resolution: Tuple[StrictInt, StrictInt] = (1080, 1920)

    @field_validator("resolution")
    @classmethod
    def check_resolution(cls, v: Tuple[int, int]) -> Tuple[int, int]:
        w, h = v
        if w < 64 or h < 64 or w > 7680 or h > 7680 or w % 2 != 0 or h % 2 != 0:
            raise ValueError(f"resolution must be even integers in [64, 7680], got {v}")
        return v


class VSDLCoordinateSystem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    up_axis: Literal["Z"] = "Z"
    forward_axis: Literal["-Y", "+Y", "Y"] = "+Y"
    unit: Literal["meter"] = "meter"


class VSDLAssetRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    uri: str
    type: Literal["character", "environment", "prop"]
    rig_profile: Optional[str] = None

    @field_validator("id")
    @classmethod
    def check_id(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"Invalid asset ref id: {v!r}")
        return v

    @field_validator("uri")
    @classmethod
    def check_uri(cls, v: str) -> str:
        if not _ASSET_URI_RE.match(v):
            raise ValueError(f"Asset uri must lock version (asset://<cat>/<id>@<x.y.z>): {v!r}")
        return v

    @model_validator(mode="after")
    def check_character_rig(self) -> VSDLAssetRef:
        if self.type == "character" and not self.rig_profile:
            raise ValueError(f"Character asset {self.id!r} must declare rig_profile (e.g. 'voxel_humanoid_v1')")
        return self


class VSDLCameraMovement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["static", "dolly", "pan", "shake", "orbit", "crane"] = "static"
    to: Optional[Tuple[float, float, float]] = None
    look_at_to: Optional[Tuple[float, float, float]] = None
    orbit_deg: Optional[float] = Field(default=None, ge=-360.0, le=360.0)
    easing: Literal["linear", "ease_in", "ease_out", "ease_in_out"] = "ease_in_out"

    @field_validator("to", "look_at_to")
    @classmethod
    def check_opt_vec(cls, v: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        if v is None:
            return None
        return _check_vec3(v, "camera.movement")

    @model_validator(mode="after")
    def check_movement_params(self) -> VSDLCameraMovement:
        if self.type in ("dolly", "crane") and self.to is None:
            raise ValueError(f"camera.movement with type={self.type!r} requires 'to' position")
        if self.type == "pan" and self.look_at_to is None:
            raise ValueError("camera.movement with type='pan' requires 'look_at_to' target")
        return self


class VSDLCameraKeyframe(BaseModel):
    """Explicit multi-point camera & lens K-frame (supports Whip-Dolly, Dutch Roll & Hitchcock Dolly-Zoom)."""

    model_config = ConfigDict(extra="forbid")

    frame: StrictInt = Field(..., ge=0)
    position: Tuple[float, float, float]
    look_at: Tuple[float, float, float]
    focal_length_mm: Optional[float] = Field(default=None, ge=10.0, le=250.0)
    roll_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    dof_fstop: Optional[float] = Field(default=None, ge=0.5, le=32.0)
    interp: Literal["bezier", "linear", "stepped", "ease_in", "ease_out", "ease_in_out", "overshoot"] = "ease_in_out"

    @field_validator("position", "look_at")
    @classmethod
    def check_kf_vecs(cls, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return _check_vec3(v, "camera.keyframes")


class VSDLRackFocus(BaseModel):
    """Semantic optical focus shift between two scene targets (e.g. foreground lantern -> walking hero)."""

    model_config = ConfigDict(extra="forbid")

    from_target: str
    to_target: str
    start_frame: StrictInt = Field(default=0, ge=0)
    end_frame: StrictInt = Field(default=48, ge=1)


VALID_RIG_PRESETS = Literal[
    "establishing_dolly",
    "lead_follow",
    "follow_behind",
    "ots_anchor",
    "ots_dialogue",
    "two_shot",
    "portal_reveal_ots",
    "close_up_reaction",
    "orbit_hero",
]

VALID_SHOT_SCALES = Literal["ELS", "LS", "MLS", "MS", "MCU", "CU", "ECU"]


class VSDLCameraRig(BaseModel):
    """Scene-agnostic Semantic Camera Rig & Physical Gimbal specification for scalable AI cinematography."""

    model_config = ConfigDict(extra="forbid")

    preset: VALID_RIG_PRESETS = "lead_follow"
    subject: str = "hero.head"
    secondary_target: Optional[str] = None
    axis_side: Literal["right", "left"] = "right"
    shot_scale: VALID_SHOT_SCALES = "MS"
    focal_length_mm: Optional[float] = Field(default=None, ge=10.0, le=250.0)
    end_focal_length_mm: Optional[float] = Field(default=None, ge=10.0, le=250.0)
    dolly_push_m: float = Field(default=0.35, ge=-4.0, le=6.0)
    elevation_m: float = Field(default=0.06, ge=-2.5, le=4.0)
    damping_sec: float = Field(default=0.34, ge=0.03, le=2.0)
    handheld_profile: Literal["tripod", "steadicam", "handheld_organic", "combat_kinetic"] = "steadicam"
    screen_offset: Optional[Tuple[float, float]] = None
    rack_focus: Optional[VSDLRackFocus] = None

    @field_validator("screen_offset")
    @classmethod
    def check_screen_off(cls, v: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if v is None:
            return None
        ox, oy = float(v[0]), float(v[1])
        if abs(ox) > 0.65 or abs(oy) > 0.65:
            raise ValueError(f"camera.rig.screen_offset must stay within [-0.65, +0.65], got {v}")
        return (ox, oy)


class VSDLCamera(BaseModel):
    model_config = ConfigDict(extra="forbid")

    projection: Literal["perspective", "orthographic"] = "perspective"
    focal_length_mm: float = Field(default=35.0, ge=10.0, le=250.0)
    position: Tuple[float, float, float] = (0.0, -4.5, 1.55)
    look_at: Tuple[float, float, float] = (0.0, 0.0, 1.35)
    roll_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    dof_fstop: Optional[float] = Field(default=2.8, ge=0.5, le=32.0)
    handheld_sway: float = Field(default=0.18, ge=0.0, le=1.0)
    rig: Optional[VSDLCameraRig] = None
    movement: Optional[VSDLCameraMovement] = None
    keyframes: List[VSDLCameraKeyframe] = Field(default_factory=list)

    @field_validator("position", "look_at")
    @classmethod
    def check_cam_vecs(cls, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return _check_vec3(v, "camera")

    @model_validator(mode="after")
    def check_nonzero_view(self) -> VSDLCamera:
        if math.dist(self.position, self.look_at) < 1e-3:
            raise ValueError("camera.position and camera.look_at cannot be identical")
        return self


class VSDLLighting(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: Literal[
        "night_rain",
        "daylight_clear",
        "golden_hour",
        "epic_godrays",
        "interior_red_glow",
        "snow_overcast",
        "alpha_chiaroscuro",
        "interior_lantern",
        "nether_abyss",
        "end_void",
    ] = "night_rain"
    exposure: float = Field(default=0.0, ge=-5.0, le=5.0)
    weather: Literal["clear", "rain", "fog", "snow", "embers"] = "clear"


class VSDLActionClip(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clip: str = Field(..., min_length=1)
    range: Tuple[StrictInt, StrictInt]
    layer: StrictInt = Field(default=0, ge=0, le=8)
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    blend_in: StrictInt = Field(default=4, ge=0, le=60)
    blend_out: StrictInt = Field(default=4, ge=0, le=60)
    body_mask: Optional[Literal["full", "upper", "lower"]] = None
    foot_lock: Optional[bool] = None
    target_anchor: Optional[str] = None

    @field_validator("clip")
    @classmethod
    def check_clip_id(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"Invalid motion clip id: {v!r}")
        return v

    @field_validator("target_anchor")
    @classmethod
    def check_anchor_syntax(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if not _ANCHOR_REF_RE.match(v):
            raise ValueError(f"Invalid anchor reference (expected <asset_id>.<anchor>): {v!r}")
        return v

    @model_validator(mode="after")
    def check_range(self) -> VSDLActionClip:
        s, e = self.range
        if s < 0 or e <= s:
            raise ValueError(f"Action {self.clip!r} range must satisfy 0 <= start < end, got {self.range}")
        return self


VALID_HUMANOID_BONES = Literal[
    "root",
    "pelvis",
    "torso",
    "neck",
    "head",
    "arm_l",
    "forearm_l",
    "arm_r",
    "forearm_r",
    "fingers_l",
    "thumb_l",
    "fingers_r",
    "thumb_r",
    "leg_l",
    "shin_l",
    "leg_r",
    "shin_r",
    "brow_l",
    "brow_outer_l",
    "brow_r",
    "brow_outer_r",
    "eyelid_upper_l",
    "eyelid_lower_l",
    "eyelid_upper_r",
    "eyelid_lower_r",
    "eye_l",
    "eye_r",
    "mouth",
    "cape_01",
    "cape_02",
    "cape_03",
    "leg_fl",
    "shin_fl",
    "leg_fr",
    "shin_fr",
    "leg_bl",
    "shin_bl",
    "leg_br",
    "shin_br",
    "tail",
    "tail_1",
    "tail_2",
    "tail_3",
    "ear_l",
    "ear_r",
    "saddle",
]


class VSDLBoneKeyframe(BaseModel):
    """Pose-to-pose bone K-frame supporting anticipation wind-up, spring overshoot & stepped blocking."""

    model_config = ConfigDict(extra="forbid")

    frame: StrictInt = Field(..., ge=0)
    bone: VALID_HUMANOID_BONES
    rot_deg: Optional[Tuple[float, float, float]] = None
    loc: Optional[Tuple[float, float, float]] = None
    scale: Optional[Tuple[float, float, float]] = None
    interp: Literal["bezier", "linear", "stepped", "overshoot", "anticipation"] = "bezier"
    blend: Literal["additive", "absolute"] = "additive"

    @field_validator("rot_deg", "loc", "scale")
    @classmethod
    def check_opt_bone_vec(cls, v: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        if v is None:
            return None
        return _check_vec3(v, "character.keyframes")


class VSDLAnimationPolish(BaseModel):
    """Disney 12-Principles procedural spline polish parameters per character instance."""

    model_config = ConfigDict(extra="forbid")

    overlap_frames: StrictInt = Field(default=2, ge=0, le=8)
    overshoot_factor: float = Field(default=0.14, ge=0.0, le=0.5)
    breathing_intensity: float = Field(default=0.35, ge=0.0, le=1.0)


class VSDLEquippedProp(BaseModel):
    """Rigid bone-socketed weapon, shield, lantern, or tool held in a character's hand/back (supports dynamic draw/sheathe!)."""

    model_config = ConfigDict(extra="forbid")

    asset: str
    socket: Literal["hand_r", "hand_l", "back", "head"] = "hand_r"
    from_socket: Optional[Literal["hand_r", "hand_l", "back", "head"]] = None
    switch_at_frame: Optional[StrictInt] = Field(default=None, ge=1, le=720)
    two_handed: bool = False
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: float = Field(default=1.0, ge=0.1, le=5.0)


class VSDLCharacterInstance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset: str
    instance_id: str
    position: Tuple[float, float, float]
    move_to: Optional[Tuple[float, float, float]] = None
    yaw_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    mounted_on: Optional[str] = None
    composure: Optional[Literal["stoic", "normal", "alert", "timid"]] = None
    causality_mode: Literal["auto_enforce", "directional_only", "strict_script"] = "auto_enforce"
    equipped_props: List[VSDLEquippedProp] = Field(default_factory=list)
    actions: List[VSDLActionClip] = Field(..., min_length=1)
    keyframes: List[VSDLBoneKeyframe] = Field(default_factory=list)
    expression_keyframes: List[Tuple[StrictInt, str]] = Field(default_factory=list)
    polish: VSDLAnimationPolish = Field(default_factory=VSDLAnimationPolish)

    @field_validator("expression_keyframes")
    @classmethod
    def check_expression_keyframes(cls, v: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
        out: List[Tuple[int, str]] = []
        for frame_i, expr in v:
            if frame_i < 0:
                raise ValueError(f"expression_keyframes frame must be >= 0, got {frame_i}")
            cleaned = str(expr).strip()
            if not cleaned:
                raise ValueError("expression_keyframes expression name cannot be empty")
            out.append((int(frame_i), cleaned))
        return out

    @field_validator("asset", "instance_id")
    @classmethod
    def check_ids(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"Invalid identifier: {v!r}")
        return v

    @field_validator("mounted_on")
    @classmethod
    def check_mounted_on(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if not _ID_RE.match(v):
            raise ValueError(f"Invalid mounted_on instance_id: {v!r}")
        return v

    @field_validator("position")
    @classmethod
    def check_pos(cls, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return _check_vec3(v, "character.position")

    @field_validator("move_to")
    @classmethod
    def check_move_to(cls, v: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        if v is None:
            return None
        return _check_vec3(v, "character.move_to")


class VSDLPropKeyframe(BaseModel):
    """Explicit 3D prop transform & emission K-frame (supports Scavenger rings, glitch shards & flying blades)."""

    model_config = ConfigDict(extra="forbid")

    frame: StrictInt = Field(..., ge=0)
    position: Optional[Tuple[float, float, float]] = None
    rot_deg: Optional[Tuple[float, float, float]] = None
    scale: Optional[Tuple[float, float, float]] = None
    emission_strength: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    interp: Literal["bezier", "linear", "stepped", "overshoot"] = "bezier"

    @field_validator("position", "rot_deg", "scale")
    @classmethod
    def check_opt_prop_vec(cls, v: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        if v is None:
            return None
        return _check_vec3(v, "prop.keyframes")


class VSDLPropInstance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset: str
    instance_id: str
    position: Tuple[float, float, float]
    yaw_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: float = Field(default=1.0, ge=0.05, le=20.0)
    keyframes: List[VSDLPropKeyframe] = Field(default_factory=list)

    @field_validator("asset", "instance_id")
    @classmethod
    def check_prop_ids(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"Invalid prop identifier: {v!r}")
        return v

    @field_validator("position", "rot_deg")
    @classmethod
    def check_prop_pos(cls, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return _check_vec3(v, "prop.position")


class VSDLDialogueLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=400)
    emotion: str = Field(default="neutral", max_length=32)
    speaker_instance_id: Optional[str] = None
    voice_id: Optional[str] = None


class VSDLConsoleEvent(BaseModel):
    """Native Minecraft Chat/Command-Line Console, Stack-Trace, Tooltip & F3 TPS HUD event."""

    model_config = ConfigDict(extra="forbid")

    frame: StrictInt = Field(default=0, ge=0)
    end_frame: Optional[StrictInt] = None
    mode: Literal[
        "command_type",
        "chat_log",
        "java_exception",
        "kill_feed",
        "item_tooltip",
        "f3_tps_panel",
        "system_banner",
        "countdown_bar",
        "lockon_reticle",
        "error_popup_cascade",
        "glitch_crash_screen",
        "black_warning_card",
    ] = "chat_log"
    text: str = Field(..., min_length=1, max_length=360)
    title: str = Field(default="", max_length=120)
    tps: Optional[float] = Field(default=None, ge=0.0, le=20.0)

    @model_validator(mode="after")
    def check_console_frames(self) -> VSDLConsoleEvent:
        if self.end_frame is not None and self.end_frame <= self.frame:
            raise ValueError(f"console_event.end_frame ({self.end_frame}) must exceed frame ({self.frame})")
        return self


VALID_EVENT_KINDS = Literal[
    "door_open",
    "light_intensity",
    "sfx",
    "fade_out",
    "throw_prop",
    "chunk_collapse",
    "digital_dissolve",
    "beam_ray",
    "world_code_vision",
    "diegetic_holo_ui",
    "alpha_hard_mist",
    "posterize_stutter",
    "cel_vfx",
]


class VSDLEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame: StrictInt = Field(..., ge=0)
    end_frame: Optional[StrictInt] = None
    kind: VALID_EVENT_KINDS
    target: str = Field(..., min_length=1)
    params: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_event_frames(self) -> VSDLEvent:
        if self.end_frame is not None and self.end_frame <= self.frame:
            raise ValueError(f"event.end_frame ({self.end_frame}) must exceed frame ({self.frame})")
        return self


class VSDLI2VEnhanceSpec(BaseModel):
    """Per-shot Hybrid Anime I2V Enhancement via Volcengine Ark (Seedream/Seedance) or Google Flow (gflow-cli)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    provider: Literal["volcengine_ark", "google_flow"] = "volcengine_ark"
    mode: Literal["blender_keyframe_to_i2v", "seedream_stylize_to_i2v", "t2v_prompt"] = "seedream_stylize_to_i2v"
    model: str = "doubao-seedance-2-5-flash-261115"
    image_model: str = "doubao-seedream-5-5-261028"
    prompt: str = Field(default="", max_length=1200)
    stylize_prompt: Optional[str] = Field(default=None, max_length=1200)
    character_ref_image: Optional[str] = Field(default=None, max_length=400)
    use_last_frame: bool = False
    duration_sec: StrictInt = Field(default=5, ge=2, le=10)


class VSDLShot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    scene_id: Optional[str] = None
    range: Tuple[StrictInt, StrictInt]
    transition_in: Literal["cut", "dissolve", "whip_pan", "fade_in"] = "cut"
    environment: str
    camera: VSDLCamera
    lighting: VSDLLighting = Field(default_factory=VSDLLighting)
    characters: List[VSDLCharacterInstance] = Field(default_factory=list)
    props: List[VSDLPropInstance] = Field(default_factory=list)
    dialogue: Optional[VSDLDialogueLine] = None
    events: List[VSDLEvent] = Field(default_factory=list)
    console_events: List[VSDLConsoleEvent] = Field(default_factory=list)
    background_crowd: List[Dict[str, Any]] = Field(default_factory=list)
    horizon_vista: Optional[bool] = None
    i2v_enhance: Optional[VSDLI2VEnhanceSpec] = None
    photography_preset: Optional[Literal["shonen_sakuga", "dark_epic_him", "ghibli_warm", "makoto_shinkai_sky"]] = None
    anime_timing_mode: Optional[Literal["on_ones", "on_twos", "on_threes", "sakuga_adaptive"]] = None
    reverb_preset: Optional[Literal["dry", "intimate_monologue", "outdoor_wind", "stone_cavern", "cathedral_epic"]] = None
    dof_auto_focus: bool = False

    @field_validator("id", "environment")
    @classmethod
    def check_shot_ids(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"Invalid shot/environment id: {v!r}")
        return v

    @model_validator(mode="after")
    def check_shot_invariants(self) -> VSDLShot:
        s_start, s_end = self.range
        if s_start < 0 or s_end <= s_start:
            raise ValueError(f"Shot {self.id!r} range must satisfy 0 <= start < end, got {self.range}")
        if (s_end - s_start) > 720:
            raise ValueError(
                f"Single atomic shot {self.id!r} length ({s_end - s_start} frames) exceeds 720-frame safety cap; split into multiple shots"
            )

        seen_inst: set[str] = set()
        for ch in self.characters:
            if ch.instance_id in seen_inst:
                raise ValueError(f"Duplicate character instance_id {ch.instance_id!r} in shot {self.id!r}")
            seen_inst.add(ch.instance_id)
            for act in ch.actions:
                a_start, a_end = act.range
                shot_len = s_end - s_start
                is_local = 0 <= a_start < a_end <= shot_len
                is_global = s_start <= a_start < a_end <= s_end
                if not (is_local or is_global):
                    raise ValueError(
                        f"Action {act.clip!r} range {act.range} out of bounds for shot {self.id!r} {self.range}"
                    )

        for pr in self.props:
            if pr.instance_id in seen_inst:
                raise ValueError(f"Duplicate prop instance_id {pr.instance_id!r} in shot {self.id!r}")
            seen_inst.add(pr.instance_id)

        for ev in self.events:
            shot_len = s_end - s_start
            in_local = 0 <= ev.frame < shot_len and (ev.end_frame is None or ev.end_frame <= shot_len)
            in_global = s_start <= ev.frame < s_end and (ev.end_frame is None or ev.end_frame <= s_end)
            if not (in_local or in_global):
                raise ValueError(f"Event at frame {ev.frame} out of bounds for shot {self.id!r} {self.range}")
        return self


class VSDLActSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    act_id: str
    title: str
    summary: str = ""
    scene_ids: List[str] = Field(default_factory=list)


class VSDLSceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_id: str
    act_id: Optional[str] = None
    title: str
    environment: str
    frame_range: Tuple[StrictInt, StrictInt]
    bgm_asset: Optional[str] = None
    bgm_volume: float = Field(default=0.20, ge=0.0, le=1.0)
    continuous_bout: bool = False
    summary: str = ""


class VSDLRenderSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["preview", "final"] = "preview"
    preview_resolution: Tuple[StrictInt, StrictInt] = (540, 960)
    engine: Literal["eevee", "cycles", "moho"] = "eevee"
    style_profile: Literal[
        "voxel_cinema",
        "ghibli_cel_2d",
        "anime_modern_cel",
        "hybrid_25d_storybook",
    ] = "voxel_cinema"
    outline_thickness_px: float = Field(default=2.2, ge=0.0, le=12.0)
    anime_step_mode: Literal["smooth_24", "on_2s", "dynamic_sakuga"] = "smooth_24"
    bgm_asset: Optional[str] = None
    bgm_volume: float = Field(default=0.20, ge=0.0, le=1.0)
    score_theme: Literal["auto", "epic_vanguard", "mystery_red_door", "frost_alliance", "none"] = "auto"
    reverb_preset: Literal[
        "auto",
        "courtyard_citadel",
        "stone_dungeon",
        "wood_cabin",
        "forest_valley",
        "snow_pass",
        "none",
    ] = "auto"
    master_target_lufs: float = Field(default=-14.0, ge=-28.0, le=-8.0)
    auto_fit_dialogue_timing: bool = False
    subtitles_enabled: bool = False
    burn_subtitles: bool = False
    prune_frames_after_encode: Optional[bool] = None
    feature_versions: Optional[Dict[str, StrictInt]] = None

    @model_validator(mode="after")
    def sync_subtitle_flags(self) -> VSDLRenderSpec:
        if "subtitles_enabled" not in self.model_fields_set and self.burn_subtitles:
            self.subtitles_enabled = True
        elif not self.subtitles_enabled:
            self.burn_subtitles = False
        return self


class VSDLDocument(BaseModel):
    """Top-level VSDL v0.1.0 / v0.2.0 Scene & Episodic Film Description Document."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1.0", "0.2.0"] = "0.2.0"
    project_id: str
    film: VSDLFilmSpec
    coordinate_system: VSDLCoordinateSystem = Field(default_factory=VSDLCoordinateSystem)
    assets: List[VSDLAssetRef] = Field(..., min_length=1)
    acts: List[VSDLActSpec] = Field(default_factory=list)
    scenes: List[VSDLSceneSpec] = Field(default_factory=list)
    shots: List[VSDLShot] = Field(..., min_length=1)
    render: VSDLRenderSpec = Field(default_factory=VSDLRenderSpec)

    @field_validator("project_id")
    @classmethod
    def check_project_id(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"Invalid project_id: {v!r}")
        return v

    @model_validator(mode="after")
    def check_document_consistency(self) -> VSDLDocument:
        asset_map: Dict[str, VSDLAssetRef] = {}
        for a in self.assets:
            if a.id in asset_map:
                raise ValueError(f"Duplicate asset id in VSDL: {a.id!r}")
            asset_map[a.id] = a

        seen_shot_ids: set[str] = set()
        expected_start = 0
        for shot in self.shots:
            if shot.id in seen_shot_ids:
                raise ValueError(f"Duplicate shot id: {shot.id!r}")
            seen_shot_ids.add(shot.id)

            s_start, s_end = shot.range
            if s_start != expected_start:
                raise ValueError(
                    f"Non-contiguous or overlapping shot timeline at {shot.id!r}: "
                    f"expected start frame {expected_start}, got {s_start}"
                )
            expected_start = s_end

            env_ref = asset_map.get(shot.environment)
            if env_ref is None or env_ref.type != "environment":
                raise ValueError(
                    f"Shot {shot.id!r} environment {shot.environment!r} is not a declared environment asset"
                )

            for ch in shot.characters:
                ch_ref = asset_map.get(ch.asset)
                if ch_ref is None or ch_ref.type != "character":
                    raise ValueError(
                        f"Shot {shot.id!r} character {ch.instance_id!r} references undeclared character asset {ch.asset!r}"
                    )
                for act in ch.actions:
                    if act.target_anchor:
                        anchor_asset = act.target_anchor.split(".", 1)[0]
                        if anchor_asset not in asset_map:
                            raise ValueError(
                                f"Action {act.clip!r} target_anchor {act.target_anchor!r} references unknown asset {anchor_asset!r}"
                            )

            for pr in shot.props:
                pr_ref = asset_map.get(pr.asset)
                if pr_ref is None or pr_ref.type != "prop":
                    raise ValueError(
                        f"Shot {shot.id!r} prop {pr.instance_id!r} references undeclared prop asset {pr.asset!r}"
                    )

        if expected_start != self.film.duration_frames:
            raise ValueError(
                f"Shots cover [0, {expected_start}) which does not match film.duration_frames={self.film.duration_frames}"
            )
        return self


def parse_vsdl_text(raw_text: str, fmt: str = "yaml") -> VSDLDocument:
    if fmt.lower() in ("yaml", "yml"):
        data = yaml.safe_load(raw_text)
    else:
        data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("VSDL root must be a mapping/object")
    return VSDLDocument.model_validate(data)


def load_vsdl_file(path: Path) -> VSDLDocument:
    suffix = path.suffix.lower()
    fmt = "json" if suffix == ".json" else "yaml"
    return parse_vsdl_text(path.read_text(encoding="utf-8"), fmt=fmt)


def export_json_schemas(schemas_dir: Path) -> Tuple[Path, Path]:
    schemas_dir.mkdir(parents=True, exist_ok=True)
    vsdl_schema = schemas_dir / "vsdl-0.1.schema.json"
    asset_schema = schemas_dir / "asset-manifest.schema.json"
    vsdl_schema.write_text(json.dumps(VSDLDocument.model_json_schema(), indent=2), encoding="utf-8")
    asset_schema.write_text(json.dumps(AssetManifestModel.model_json_schema(), indent=2), encoding="utf-8")
    return vsdl_schema, asset_schema
