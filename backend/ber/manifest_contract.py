"""Typed Compiler <-> Blender Executor Manifest Contract (`backend/ber/manifest_contract.py`).

Eliminates untyped ad-hoc dictionary drift between `SceneCompiler`, `BERWorker`, and isolated
Blender 5.3 (`executor.py`) by defining a single pure-stdlib `TypedDict` schema and key-whitelist
validator. Placed inside `backend/ber/` so importing it from `executor.py` inside Blender 5.3
never triggers `backend/compiler/__init__.py` or third-party pip packages (`dotenv`, `pydantic`).

100% pure Python stdlib — safe inside isolated Blender 5.3!
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, TypedDict


class ManifestContractError(ValueError):
    """Raised when a `ShotBuildManifest` dictionary violates the Compiler <-> Executor contract."""


class CompiledActionDict(TypedDict, total=False):
    clip: str
    clip_version: str
    local_range: List[int]
    layer: int
    weight: float
    blend_in: int
    blend_out: int
    loop: bool
    cycle_frames: int
    body_mask: str
    foot_lock: bool
    target_anchor: Optional[str]
    anchor_data: Optional[Dict[str, Any]]


class CompiledEquippedPropDict(TypedDict, total=False):
    asset_id: str
    file_path: str
    format: str
    socket: str
    from_socket: str
    switch_at_frame: int
    two_handed: bool
    offset: List[float]
    rot_deg: List[float]
    scale: float
    archetype: str
    tool_physics: Dict[str, Any]
    grip_anchor: List[float]
    bounds_m: List[float]


class ThreatEnvelopeDict(TypedDict, total=False):
    source_id: str
    target_id: str
    kind: str
    weapon_or_prop_id: str
    impact_frame: int
    elevation_deg: float
    azimuth_deg: float
    contact_z_m: float
    impulse_ns: float
    stability_ns: float
    causality_ratio: float
    tier: str
    defense_zone: str
    recoil_slide_m: float
    hitstop_frames: int
    adjusted_clip: Optional[str]
    diagnostic_note: Optional[str]


class CompiledCharacterDict(TypedDict, total=False):
    instance_id: str
    asset_ref: str
    asset_id: str
    blend_path: str
    format: str
    rig_profile: Optional[str]
    archetype: Optional[str]
    position: List[float]
    move_to: Optional[List[float]]
    yaw_deg: float
    equipped_props: List[CompiledEquippedPropDict]
    actions: List[CompiledActionDict]
    keyframes: List[Dict[str, Any]]
    polish: Dict[str, Any]
    locomotion_physics: Optional[Dict[str, Any]]
    mounted_on: str
    composure: str
    causality_mode: str
    actor_poise: Dict[str, Any]
    combat_recoil_root: List[Tuple[int, float, float, float]]
    incoming_threats: List[ThreatEnvelopeDict]
    continuous_pose_slice: Dict[str, Any]
    lip_sync_frames: List[float]
    viseme_curves: Dict[str, List[float]]
    prosody_acting: Dict[str, Any]
    performance_track: Dict[str, Any]
    expression_keyframes: List[List[Any]]
    capabilities: List[str]


class ShotManifestContract(TypedDict, total=False):
    schema_version: str
    compiler_version: str
    project_id: str
    shot_id: str
    shot_index: int
    global_frame_range: Sequence[int]
    local_frame_end: int
    fps: int
    resolution: Sequence[int]
    render_engine: str
    render_mode: str
    shot_hash: str
    environment: Dict[str, Any]
    camera: Dict[str, Any]
    lighting: Dict[str, Any]
    characters: List[CompiledCharacterDict]
    props: List[Dict[str, Any]]
    dialogue: Optional[Dict[str, Any]]
    events: List[Dict[str, Any]]
    resolved_asset_hashes: Dict[str, str]
    scene_id: Optional[str]
    vfx_events: List[Dict[str, Any]]
    projectiles: List[Dict[str, Any]]
    background_crowd: List[Dict[str, Any]]
    horizon_vista: Optional[bool]
    camera_shake: List[Dict[str, Any]]
    transition_in: str
    feature_versions: Optional[Dict[str, int]]
    console_events: List[Dict[str, Any]]
    style_profile: str
    outline_thickness_px: float
    anime_step_mode: str
    i2v_enhance: Optional[Dict[str, Any]]
    photography_preset: Optional[str]
    anime_timing_mode: Optional[str]
    reverb_preset: Optional[str]
    dof_auto_focus: bool


REQUIRED_MANIFEST_KEYS = (
    "shot_id",
    "local_frame_end",
    "fps",
    "resolution",
    "environment",
    "camera",
    "lighting",
    "characters",
)

ALLOWED_MANIFEST_KEYS = frozenset(ShotManifestContract.__annotations__.keys())
ALLOWED_CHARACTER_KEYS = frozenset(CompiledCharacterDict.__annotations__.keys())
ALLOWED_EQUIPPED_KEYS = frozenset(CompiledEquippedPropDict.__annotations__.keys())
REQUIRED_CHARACTER_KEYS = ("instance_id", "asset_id", "blend_path", "position", "actions")


def validate_shot_manifest_contract(manifest: Mapping[str, Any]) -> List[str]:
    """Validate a compiled `ShotBuildManifest` dictionary; returns a list of violation strings."""
    errors: List[str] = []
    if not isinstance(manifest, Mapping):
        return ["Manifest root must be a dict/mapping"]

    for req_k in REQUIRED_MANIFEST_KEYS:
        if req_k not in manifest:
            errors.append(f"Missing required manifest key: {req_k!r}")

    unknown_top = set(manifest.keys()) - ALLOWED_MANIFEST_KEYS
    if unknown_top:
        errors.append(f"Unknown manifest top-level keys: {sorted(unknown_top)}")

    fps = manifest.get("fps")
    if isinstance(fps, int) and (fps < 12 or fps > 120):
        errors.append(f"Manifest fps out of range [12, 120]: {fps}")

    f_end = manifest.get("local_frame_end")
    if isinstance(f_end, int) and f_end < 1:
        errors.append(f"Manifest local_frame_end must be >= 1, got {f_end}")

    res = manifest.get("resolution")
    if res is not None and (not isinstance(res, (list, tuple)) or len(res) != 2):
        errors.append(f"Manifest resolution must be a 2-element sequence, got {res!r}")

    chars = manifest.get("characters")
    if isinstance(chars, list):
        for idx, ch in enumerate(chars):
            if not isinstance(ch, Mapping):
                errors.append(f"characters[{idx}] must be a dict")
                continue
            for r_ck in REQUIRED_CHARACTER_KEYS:
                if r_ck not in ch:
                    errors.append(f"characters[{idx}] missing required key {r_ck!r}")
            unk_c = set(ch.keys()) - ALLOWED_CHARACTER_KEYS
            if unk_c:
                errors.append(f"characters[{idx}] ({ch.get('instance_id')!r}) has unknown keys: {sorted(unk_c)}")
            for eq_i, eq in enumerate(ch.get("equipped_props") or ()):
                if isinstance(eq, Mapping):
                    unk_eq = set(eq.keys()) - ALLOWED_EQUIPPED_KEYS
                    if unk_eq:
                        errors.append(f"characters[{idx}].equipped_props[{eq_i}] has unknown keys: {sorted(unk_eq)}")

    return errors


def assert_valid_shot_manifest(manifest: Mapping[str, Any]) -> None:
    """Raise `ManifestContractError` if `manifest` violates the Compiler <-> Executor contract."""
    errs = validate_shot_manifest_contract(manifest)
    if errs:
        raise ManifestContractError(
            f"Invalid ShotBuildManifest ({manifest.get('shot_id', '?')}): " + "; ".join(errs)
        )
