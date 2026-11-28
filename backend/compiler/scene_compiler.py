"""Deterministic VSDL Scene Compiler, Content-Addressed Shot Hashing & Dependency DAG (Master Plan §4.4–4.5, P1-01/02/06)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from backend.config import PROJECT_ROOT
from backend.diagnostics import record_engine_warning
from backend.motion.stance_registry import resolve_clip_stance
from backend.combat.choreography_solver import solve_shot_combat_choreography
from backend.combat.continuous_choreographer import (
    simulate_continuous_duel_bout,
    slice_continuous_bout_for_shot,
)
from backend.combat.projectile_solver import solve_shot_projectiles
from backend.physics import (
    GAIT_PROFILES,
    TerrainNavGrid,
    infer_surface_type,
    resolve_actor_poise,
    resolve_door_mass_kg,
    resolve_prop_physics,
    solve_camera_rig_trajectory,
    solve_hinged_door_curve,
    solve_locomotion_trajectory,
)
from backend.physics.terrain_nav import BoxZone
from backend.physics.locomotion_solver import VOXEL_LEG_LENGTH_M
from backend.physics.world_rules_solver import (
    enforce_optical_perspective_guard,
    solve_gaze_and_facial_readability,
    solve_swept_capsule_separation,
    validate_film_shot_grammar,
)
from backend.world.prop_normalizer import validate_handheld_prop_proportions
from backend.audio.seiyuu_performance import strip_seiyuu_tags_for_subtitles
from backend.compiler.manifest_contract import assert_valid_shot_manifest
from backend.vsdl.models import AssetManifestModel, VSDLDocument

COMPILER_VERSION = "0.6.0"
SUBSYSTEM_FEATURE_VERSIONS: Dict[str, int] = {
    "causality": 1,
    "door_physics": 1,
    "prop_ergonomics": 3,
    "joint_rom": 1,
}
STANDARD_STRIDE_PER_CYCLE_M = round(4.0 * VOXEL_LEG_LENGTH_M * math.sin(math.radians(31.0)), 4)


def _quantize(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, (list, tuple)):
        return [_quantize(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _quantize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    return obj


def canonical_json(data: Any) -> str:
    """Canonical deterministic JSON serialization with 6-decimal float quantization."""
    return json.dumps(_quantize(data), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class CompilationDiagnostic:
    code: str
    severity: str  # "ERROR" | "WARNING"
    path: str
    shot_id: Optional[str]
    frame_range: Optional[Tuple[int, int]]
    message: str
    suggested_fix: str


class CompilationError(RuntimeError):
    def __init__(self, message: str, diagnostics: List[CompilationDiagnostic]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass
class ShotBuildManifest:
    schema_version: str
    compiler_version: str
    project_id: str
    shot_id: str
    shot_index: int
    global_frame_range: Tuple[int, int]
    local_frame_end: int  # 1..local_frame_end inclusive
    fps: int
    resolution: Tuple[int, int]
    render_engine: str
    render_mode: str
    shot_hash: str
    environment: Dict[str, Any]
    camera: Dict[str, Any]
    lighting: Dict[str, Any]
    characters: List[Dict[str, Any]]
    props: List[Dict[str, Any]]
    dialogue: Optional[Dict[str, Any]]
    events: List[Dict[str, Any]]
    resolved_asset_hashes: Dict[str, str]
    scene_id: Optional[str] = None
    vfx_events: List[Dict[str, Any]] = field(default_factory=list)
    projectiles: List[Dict[str, Any]] = field(default_factory=list)
    background_crowd: List[Dict[str, Any]] = field(default_factory=list)
    horizon_vista: Optional[bool] = None
    camera_shake: List[Dict[str, Any]] = field(default_factory=list)
    transition_in: str = "cut"
    feature_versions: Optional[Dict[str, int]] = None
    console_events: List[Dict[str, Any]] = field(default_factory=list)
    style_profile: str = "voxel_cinema"
    outline_thickness_px: float = 2.2
    anime_step_mode: str = "smooth_24"
    i2v_enhance: Optional[Dict[str, Any]] = None
    photography_preset: Optional[str] = None
    anime_timing_mode: Optional[str] = None
    reverb_preset: Optional[str] = None
    dof_auto_focus: bool = False


@dataclass
class TimelineIR:
    schema_version: str
    project_id: str
    title: str
    fps: int
    duration_frames: int
    resolution: Tuple[int, int]
    render_mode: str
    bgm_asset: Optional[str]
    bgm_volume: float
    burn_subtitles: bool
    shots: List[ShotBuildManifest]
    dependency_dag: Dict[str, List[str]]
    subtitles_enabled: bool = False
    subtitles: List[Dict[str, Any]] = field(default_factory=list)
    acts: List[Dict[str, Any]] = field(default_factory=list)
    scenes: List[Dict[str, Any]] = field(default_factory=list)
    prune_frames_after_encode: bool = False
    score_theme: str = "auto"
    reverb_preset: str = "auto"
    master_target_lufs: float = -14.0


@dataclass
class CompilationOutput:
    timeline_ir: TimelineIR
    shot_manifests: List[ShotBuildManifest]
    project_lock: Dict[str, Any]
    license_manifest: Dict[str, Any]
    diagnostics: List[CompilationDiagnostic] = field(default_factory=list)

    def invalidated_nodes_for(self, changed_nodes: Iterable[str] | List[str]) -> Set[str]:
        """Traverse `dependency_dag` forward to compute exact cache invalidation closure (P1-06)."""
        dag = self.timeline_ir.dependency_dag
        visited: Set[str] = set()
        stack = list(changed_nodes)
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            for downstream in dag.get(node, []):
                if downstream not in visited:
                    stack.append(downstream)
        return visited


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hrs = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    mins = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


class SceneCompiler:
    """Compiles validated `VSDLDocument` into `TimelineIR`, `ShotBuildManifest`s, DAG & lockfiles."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        blender_version_tag: str = "blender-5.3.0",
    ) -> None:
        self.project_root = project_root.resolve()
        self.blender_version_tag = blender_version_tag
        self.registry_index_path = self.project_root / "assets" / "registry" / "index.json"
        self.motion_catalog_path = self.project_root / "assets" / "motions" / "catalog.json"

    def _load_registry(self) -> Dict[str, AssetManifestModel]:
        if not self.registry_index_path.is_file():
            raise RuntimeError(f"Asset registry index missing: {self.registry_index_path}")
        raw = json.loads(self.registry_index_path.read_text(encoding="utf-8"))
        out: Dict[str, AssetManifestModel] = {}
        for item in raw.get("assets", []):
            model = AssetManifestModel.model_validate(item)
            out[model.uri] = model
        # Also load any standalone `.manifest.json` files added via MinecraftWorldImporter / VoxelGenerator
        reg_dir = self.registry_index_path.parent
        for mf in sorted(reg_dir.glob("*.manifest.json")):
            item = json.loads(mf.read_text(encoding="utf-8"))
            if item.get("uri") not in out:
                model = AssetManifestModel.model_validate(item)
                out[model.uri] = model
        return out

    def _load_motions(self) -> Dict[str, Any]:
        if not self.motion_catalog_path.is_file():
            raise RuntimeError(f"Motion catalog missing: {self.motion_catalog_path}")
        cat = json.loads(self.motion_catalog_path.read_text(encoding="utf-8"))
        # Auto-register declarative JSON clips from `procedural_profiles.json` without mutating `catalog.json` version!
        prof_path = self.motion_catalog_path.parent / "procedural_profiles.json"
        if prof_path.is_file():
            try:
                profs = json.loads(prof_path.read_text(encoding="utf-8")).get("clips") or {}
                clips_map = cat.setdefault("clips", {})
                for cid in profs:
                    clips_map.setdefault(
                        cid,
                        {
                            "clip_id": cid,
                            "version": "1.0.0",
                            "category": "acting",
                            "cycle_frames": 36,
                            "loop": True,
                            "root_motion": False,
                            "body_mask": "full",
                            "foot_lock": True,
                            "bones": ["pelvis", "torso", "head", "arm_l", "forearm_l", "arm_r", "forearm_r"],
                            "requires_anchor": False,
                        },
                    )
            except (OSError, ValueError, TypeError) as exc:
                record_engine_warning("scene_compiler", "PROFILE_LOAD_WARN", f"Failed loading {prof_path.name}", exc)
        return cat

    @staticmethod
    def _to_local_frame(f: int, shot_start: int, shot_end: int) -> int:
        shot_len = shot_end - shot_start
        if shot_start > 0 and f >= shot_start:
            loc = (f - shot_start) + 1
        else:
            loc = f + 1 if f == 0 else f
        return max(1, min(shot_len, loc))

    @staticmethod
    def _to_local_range(
        r: Tuple[int, int],
        shot_start: int,
        shot_end: int,
    ) -> Tuple[int, int]:
        shot_len = shot_end - shot_start
        a, b = r
        if 0 <= a < b <= shot_len and not (shot_start > 0 and a >= shot_start):
            local_start = a + 1
            local_end = b
        else:
            local_start = (a - shot_start) + 1
            local_end = b - shot_start
        return max(1, local_start), max(1, min(shot_len, local_end))

    def compile(self, doc: VSDLDocument, require_commercial_safe: bool = False) -> CompilationOutput:
        registry = self._load_registry()
        motion_cat = self._load_motions()
        clips_db: Dict[str, Any] = motion_cat.get("clips", {})
        diagnostics: List[CompilationDiagnostic] = []

        # 1. Resolve and hash-verify all declared assets
        resolved_assets: Dict[str, AssetManifestModel] = {}
        dag: Dict[str, List[str]] = {}

        for idx, aref in enumerate(doc.assets):
            manifest = registry.get(aref.uri)
            if manifest is None:
                diagnostics.append(
                    CompilationDiagnostic(
                        code="E_ASSET_NOT_FOUND",
                        severity="ERROR",
                        path=f"assets[{idx}].uri",
                        shot_id=None,
                        frame_range=None,
                        message=f"Asset URI {aref.uri!r} not found in assets/registry/",
                        suggested_fix="Register the asset or update its versioned URI.",
                    )
                )
                continue

            abs_file = (self.project_root / manifest.file_path).resolve()
            if not abs_file.is_file():
                diagnostics.append(
                    CompilationDiagnostic(
                        code="E_ASSET_FILE_MISSING",
                        severity="ERROR",
                        path=f"assets[{idx}].uri",
                        shot_id=None,
                        frame_range=None,
                        message=f"Asset file missing on disk: {manifest.file_path}",
                        suggested_fix="Rebuild or restore the asset file.",
                    )
                )
                continue

            actual_hash = sha256_file(abs_file)
            if actual_hash != manifest.content_sha256:
                diagnostics.append(
                    CompilationDiagnostic(
                        code="E_ASSET_HASH_MISMATCH",
                        severity="ERROR",
                        path=f"assets[{idx}].uri",
                        shot_id=None,
                        frame_range=None,
                        message=f"SHA-256 mismatch for {manifest.asset_id}: expected {manifest.content_sha256[:12]}, got {actual_hash[:12]}",
                        suggested_fix="Re-ingest asset manifest or restore immutable asset binary.",
                    )
                )
                continue

            humanoid_compat = {"voxel_humanoid_v1", "voxel_humanoid_v2", "npr_biped_v1", "rig_25d_deform_v1", "moho_rig_2d"}
            rig_ok = (
                aref.rig_profile == manifest.rig_profile
                or (aref.rig_profile in humanoid_compat and manifest.rig_profile in humanoid_compat)
            )
            if aref.type == "character" and not rig_ok:
                diagnostics.append(
                    CompilationDiagnostic(
                        code="E_RIG_PROFILE_MISMATCH",
                        severity="ERROR",
                        path=f"assets[{idx}].rig_profile",
                        shot_id=None,
                        frame_range=None,
                        message=f"Requested rig_profile {aref.rig_profile!r} != manifest {manifest.rig_profile!r}",
                        suggested_fix=f"Set rig_profile to {manifest.rig_profile!r}.",
                    )
                )
                continue

            if require_commercial_safe and not manifest.license.commercial_use:
                diagnostics.append(
                    CompilationDiagnostic(
                        code="E_LICENSE_NON_COMMERCIAL",
                        severity="ERROR",
                        path=f"assets[{idx}].uri",
                        shot_id=None,
                        frame_range=None,
                        message=f"Asset {manifest.asset_id!r} ({manifest.license.type}) is not approved for commercial output",
                        suggested_fix="Replace with an approved CC0/original asset or attach commercial license evidence.",
                    )
                )
                continue

            resolved_assets[aref.id] = manifest
            dag[f"asset:{aref.id}"] = []

        if any(d.severity == "ERROR" for d in diagnostics):
            raise CompilationError("Asset resolution failed", diagnostics)

        # 2. Capability, anchor, foot-lock, prop, dialogue, and motion validation per shot
        target_res = (
            doc.render.preview_resolution if doc.render.mode == "preview" else doc.film.resolution
        )
        shot_manifests: List[ShotBuildManifest] = []
        subtitles: List[Dict[str, Any]] = []
        actor_continuity: Dict[str, str] = {}

        for s_idx, shot in enumerate(doc.shots):
            s_start, s_end = shot.range
            shot_len = s_end - s_start
            env_manifest = resolved_assets[shot.environment]
            dag[f"asset:{shot.environment}"].append(shot.id)
            shot_asset_hashes: Dict[str, str] = {
                env_manifest.uri: env_manifest.content_sha256,
            }
            nav_grid = TerrainNavGrid.from_environment(
                env_asset_id=env_manifest.asset_id,
                obj_file_path=self.project_root / env_manifest.file_path,
                extra_zones=[
                    BoxZone(
                        float(pr.position[0]) - 0.45,
                        float(pr.position[1]) - 0.45,
                        float(pr.position[0]) + 0.45,
                        float(pr.position[1]) + 0.45,
                        1.5,
                        is_obstacle=True,
                    )
                    for pr in shot.props
                    if -0.15 <= float(pr.position[2]) <= 1.65
                ],
            )

            compiled_chars: List[Dict[str, Any]] = []
            shot_auto_foley: List[Dict[str, Any]] = []
            for c_idx, ch in enumerate(shot.characters):
                if ch.instance_id in actor_continuity and actor_continuity[ch.instance_id] != ch.asset:
                    diagnostics.append(
                        CompilationDiagnostic(
                            code="E_ACTOR_CONTINUITY_BROKEN",
                            severity="ERROR",
                            path=f"shots[{s_idx}].characters[{c_idx}].asset",
                            shot_id=shot.id,
                            frame_range=shot.range,
                            message=f"Instance {ch.instance_id!r} changed asset from {actor_continuity[ch.instance_id]!r} to {ch.asset!r}",
                            suggested_fix="Keep the same character asset for a given instance_id across shots.",
                        )
                    )
                actor_continuity[ch.instance_id] = ch.asset
                dag[f"asset:{ch.asset}"].append(shot.id)

                ch_manifest = resolved_assets[ch.asset]
                shot_asset_hashes[ch_manifest.uri] = ch_manifest.content_sha256

                primary_clip_id = str(ch.actions[0].clip) if ch.actions else "idle"
                ch_stance = resolve_clip_stance(primary_clip_id)
                if not getattr(ch, "mounted_on", None) and ch_stance.mode != "airborne":
                    _sp_z, sp_blocked = nav_grid.sample_ground_and_blocked(float(ch.position[0]), float(ch.position[1]))
                    if sp_blocked:
                        diagnostics.append(
                            CompilationDiagnostic(
                                code="W_ACTOR_SPAWN_BLOCKED",
                                severity="WARNING",
                                path=f"shots[{s_idx}].characters[{c_idx}].position",
                                shot_id=shot.id,
                                frame_range=shot.range,
                                message=f"Actor {ch.instance_id!r} spawns inside a blocked navgrid cell at ({ch.position[0]:.2f}, {ch.position[1]:.2f})",
                                suggested_fix="Adjust character position onto open walkable terrain or rely on collision_solver auto-push.",
                            )
                        )

                move_dist = math.dist(ch.position, ch.move_to) if ch.move_to is not None else 0.0
                compiled_actions: List[Dict[str, Any]] = []
                for a_idx, act in enumerate(ch.actions):
                    clip_spec = clips_db.get(act.clip)
                    if clip_spec is None:
                        diagnostics.append(
                            CompilationDiagnostic(
                                code="E_UNSUPPORTED_MOTION_CLIP",
                                severity="ERROR",
                                path=f"shots[{s_idx}].characters[{c_idx}].actions[{a_idx}].clip",
                                shot_id=shot.id,
                                frame_range=act.range,
                                message=f"Motion clip {act.clip!r} not in supported catalog ({len(clips_db)} clips)",
                                suggested_fix="Choose a supported clip from assets/motions/catalog.json.",
                            )
                        )
                        continue

                    resolved_anchor_data: Optional[Dict[str, Any]] = None
                    if act.target_anchor:
                        a_ref_id, anchor_key = act.target_anchor.split(".", 1)
                        target_m = resolved_assets[a_ref_id]
                        if anchor_key not in target_m.anchors:
                            diagnostics.append(
                                CompilationDiagnostic(
                                    code="E_ANCHOR_NOT_FOUND",
                                    severity="ERROR",
                                    path=f"shots[{s_idx}].characters[{c_idx}].actions[{a_idx}].target_anchor",
                                    shot_id=shot.id,
                                    frame_range=act.range,
                                    message=f"Anchor {anchor_key!r} not found on asset {target_m.asset_id!r} (available: {sorted(target_m.anchors.keys())})",
                                    suggested_fix="Reference a valid semantic anchor declared in the asset manifest.",
                                )
                            )
                            continue
                        resolved_anchor_data = target_m.anchors[anchor_key]
                        # Check reach distance sanity (§7.3–7.4)
                        anchor_pos = resolved_anchor_data.get("position")
                        if anchor_pos and act.clip in ("reach", "open_door", "close_door", "pick_up", "pull_lever", "use_key"):
                            ref_pos = ch.move_to if ch.move_to is not None else ch.position
                            reach_d = math.dist((ref_pos[0], ref_pos[1]), (float(anchor_pos[0]), float(anchor_pos[1])))
                            if reach_d > 2.5:
                                diagnostics.append(
                                    CompilationDiagnostic(
                                        code="W_INTERACTION_REACH_DISTANCE",
                                        severity="WARNING",
                                        path=f"shots[{s_idx}].characters[{c_idx}].actions[{a_idx}].target_anchor",
                                        shot_id=shot.id,
                                        frame_range=act.range,
                                        message=f"Actor {ch.instance_id!r} XY distance ({reach_d:.2f}m) to {act.target_anchor!r} exceeds 2.5m ergonomic reach",
                                        suggested_fix="Move character closer to the interaction anchor before reaching.",
                                    )
                                )
                    elif clip_spec.get("requires_anchor"):
                        diagnostics.append(
                            CompilationDiagnostic(
                                code="E_MISSING_REQUIRED_ANCHOR",
                                severity="ERROR",
                                path=f"shots[{s_idx}].characters[{c_idx}].actions[{a_idx}].target_anchor",
                                shot_id=shot.id,
                                frame_range=act.range,
                                message=f"Motion clip {act.clip!r} requires a target_anchor (e.g. 'cabin.door_handle')",
                                suggested_fix="Provide target_anchor for interactive motion clips.",
                            )
                        )
                        continue

                    loc_s, loc_e = self._to_local_range(act.range, s_start, s_end)
                    span_frames = max(1, loc_e - loc_s + 1)
                    base_cycle = int(clip_spec["cycle_frames"])
                    use_foot_lock = act.foot_lock if act.foot_lock is not None else bool(clip_spec.get("foot_lock", True))

                    # Foot-lock stride cadence adaptation (§7.3): prevent foot skating when walking!
                    effective_cycle = base_cycle
                    if use_foot_lock and clip_spec.get("root_motion") and move_dist > 0.05:
                        natural_cycles = max(1.0, move_dist / STANDARD_STRIDE_PER_CYCLE_M)
                        effective_cycle = max(10, min(60, int(round(span_frames / natural_cycles))))

                    compiled_actions.append(
                        {
                            "clip": act.clip,
                            "clip_version": clip_spec["version"],
                            "local_range": [loc_s, loc_e],
                            "layer": act.layer,
                            "weight": act.weight,
                            "blend_in": act.blend_in,
                            "blend_out": act.blend_out,
                            "loop": bool(clip_spec["loop"]),
                            "cycle_frames": effective_cycle,
                            "body_mask": act.body_mask or clip_spec.get("body_mask", "full"),
                            "foot_lock": use_foot_lock,
                            "target_anchor": act.target_anchor,
                            "anchor_data": resolved_anchor_data,
                        }
                    )

                compiled_kframes: List[Dict[str, Any]] = []
                for kf in ch.keyframes:
                    loc_f = self._to_local_frame(kf.frame, s_start, s_end)
                    if kf.rot_deg and any(abs(ang) > 165.0 for ang in kf.rot_deg):
                        diagnostics.append(
                            CompilationDiagnostic(
                                code="W_EXTREME_JOINT_ANGLE",
                                severity="WARNING",
                                path=f"shots[{s_idx}].characters[{c_idx}].keyframes",
                                shot_id=shot.id,
                                frame_range=(kf.frame, kf.frame + 1),
                                message=f"Bone {kf.bone!r} K-frame angle {kf.rot_deg} exceeds 165 deg anatomical comfort",
                                suggested_fix="Keep joint angles within [-160, +160] deg to prevent self-intersection.",
                            )
                        )
                    compiled_kframes.append(
                        {
                            "local_frame": loc_f,
                            "bone": kf.bone,
                            "rot_deg": list(kf.rot_deg) if kf.rot_deg is not None else None,
                            "loc": list(kf.loc) if kf.loc is not None else None,
                            "scale": list(kf.scale) if kf.scale is not None else None,
                            "interp": kf.interp,
                            **({"blend": "absolute"} if getattr(kf, "blend", "additive") == "absolute" else {}),
                        }
                    )

                compiled_expr_kfs: List[List[Any]] = []
                raw_expr_kfs = getattr(ch, "expression_keyframes", None) or []
                if raw_expr_kfs:
                    caps = set(ch_manifest.capabilities or [])
                    if not (caps & {"uv_face_atlas", "vrm_blendshapes", "moho_switch_layers"}):
                        diagnostics.append(
                            CompilationDiagnostic(
                                code="W_MISSING_UV_FACE_ATLAS",
                                severity="WARNING",
                                path=f"shots[{s_idx}].characters[{c_idx}].expression_keyframes",
                                shot_id=shot.id,
                                frame_range=shot.range,
                                message=(
                                    f"Character {ch.instance_id!r} uses expression_keyframes "
                                    f"but asset {ch_manifest.asset_id!r} lacks a facial expression capability"
                                ),
                                suggested_fix="Forge the character with a UV face atlas, VRM BlendShapes, or Moho SwitchLayer.",
                            )
                        )
                    for ekf_f, ekf_name in raw_expr_kfs:
                        loc_ef = self._to_local_frame(int(ekf_f), s_start, s_end)
                        compiled_expr_kfs.append([loc_ef, str(ekf_name).strip()])
                    compiled_expr_kfs.sort(key=lambda item: item[0])

                surface_type = infer_surface_type(
                    env_manifest.asset_id,
                    env_manifest.tags,
                    shot.lighting.weather,
                )
                loco_solution_dict: Optional[Dict[str, Any]] = None
                auto_step_events: List[Dict[str, Any]] = []
                for act_cand in compiled_actions:
                    if (
                        ch.move_to is not None
                        and not getattr(ch, "mounted_on", None)
                        and act_cand["clip"] in GAIT_PROFILES
                        and (act_cand.get("foot_lock", True) or ch_manifest.rig_profile == "voxel_quadruped_v1")
                    ):
                        waypoints = nav_grid.find_path_3d(ch.position, ch.move_to)
                        needs_nav = len(waypoints) > 2 or any(
                            abs(float(w[2]) - float(ch.position[2])) > 0.025 for w in waypoints
                        )
                        is_quad = ch_manifest.rig_profile == "voxel_quadruped_v1"
                        loco_sol = solve_locomotion_trajectory(
                            start_pos=ch.position,
                            end_pos=ch.move_to,
                            local_start=int(act_cand["local_range"][0]),
                            local_end=int(act_cand["local_range"][1]),
                            shot_frame_end=shot_len,
                            fps=doc.film.fps,
                            clip_id=act_cand["clip"],
                            surface=surface_type,
                            leg_length_m=0.82 if is_quad else VOXEL_LEG_LENGTH_M,
                            nav_waypoints=waypoints if needs_nav else None,
                        )
                        if loco_sol is not None:
                            loco_solution_dict = loco_sol.to_manifest_dict()
                            for c_ev in loco_sol.contact_events:
                                sfx_t = "horse_gallop_hooves.wav" if is_quad else c_ev.sfx_target
                                auto_step_events.append(
                                    {
                                        "kind": "sfx",
                                        "target": sfx_t,
                                        "local_range": [c_ev.local_frame, min(shot_len, c_ev.local_frame + 1)],
                                        "global_frame": s_start + (c_ev.local_frame - 1),
                                        "params": {
                                            "volume": c_ev.volume,
                                            "auto_contact_foot": c_ev.foot,
                                            "surface": c_ev.surface,
                                        },
                                        "anchor_data": None,
                                    }
                                )
                        break

                compiled_equipped: List[Dict[str, Any]] = []
                for eq_idx, eq in enumerate(getattr(ch, "equipped_props", []) or []):
                    eq_man = resolved_assets.get(eq.asset)
                    if eq_man is None:
                        for reg_m in registry.values():
                            if reg_m.asset_id == eq.asset or reg_m.uri == eq.asset:
                                eq_man = reg_m
                                break
                    if eq_man is None:
                        diagnostics.append(
                            CompilationDiagnostic(
                                code="E_EQUIPPED_PROP_UNKNOWN",
                                severity="ERROR",
                                path=f"shots[{s_idx}].characters[{c_idx}].equipped_props[{eq_idx}].asset",
                                shot_id=shot.id,
                                frame_range=shot.range,
                                message=f"Equipped prop {eq.asset!r} could not be resolved in asset registry",
                                suggested_fix="Declare prop in assets[] or pass a valid registry prop asset_id.",
                            )
                        )
                        continue
                    shot_asset_hashes[eq_man.uri] = eq_man.content_sha256
                    eq_entry: Dict[str, Any] = {
                        "asset_id": eq_man.asset_id,
                        "file_path": eq_man.file_path,
                        "format": eq_man.format,
                        "socket": eq.socket,
                        "offset": list(eq.offset),
                        "rot_deg": list(eq.rot_deg),
                        "scale": eq.scale,
                    }
                    grip_pos = (eq_man.anchors.get("grip") or {}).get("position")
                    if grip_pos and len(grip_pos) == 3 and any(abs(float(v)) > 1e-4 for v in grip_pos):
                        eq_entry["grip_anchor"] = [float(v) for v in grip_pos]
                    prop_scale_warn = validate_handheld_prop_proportions(
                        eq_man.asset_id, str(eq_man.archetype or ""), eq_man.bounds_m
                    )
                    if prop_scale_warn:
                        diagnostics.append(
                            CompilationDiagnostic(
                                code="W_PROP_PROPORTION_OUT_OF_SCALE",
                                severity="WARNING",
                                path=f"shots[{s_idx}].characters[{c_idx}].equipped_props[{eq_idx}]",
                                shot_id=shot.id,
                                frame_range=shot.range,
                                message=prop_scale_warn,
                                suggested_fix="Normalize prop mesh with backend.world.prop_normalizer.",
                            )
                        )
                    if getattr(eq_man, "physics", None) is not None and getattr(doc.render, "feature_versions", None):
                        eq_entry["tool_physics"] = resolve_prop_physics(
                            eq_man.asset_id, eq_man.tags, eq_man.bounds_m, eq_man.physics.model_dump()
                        ).to_dict()
                    if getattr(eq, "from_socket", None):
                        eq_entry["from_socket"] = eq.from_socket
                    if getattr(eq, "switch_at_frame", None) is not None:
                        sw_loc = self._to_local_frame(int(eq.switch_at_frame), s_start, s_end)
                        eq_entry["switch_at_frame"] = sw_loc
                        if eq.from_socket == "back":
                            shot_auto_foley.append(
                                {
                                    "kind": "sfx",
                                    "target": "sword_clash_sparks.wav",
                                    "local_range": [sw_loc, min(shot_len, sw_loc + 2)],
                                    "global_frame": s_start + (sw_loc - 1),
                                    "params": {"volume": 0.62, "pitch_semitones": 3.5},
                                    "anchor_data": {"position": list(ch.position)},
                                }
                            )
                    if getattr(eq, "two_handed", False):
                        eq_entry["two_handed"] = True
                    compiled_equipped.append(eq_entry)

                compiled_chars.append(
                    {
                        "instance_id": ch.instance_id,
                        "asset_ref": ch.asset,
                        "asset_id": ch_manifest.asset_id,
                        "blend_path": ch_manifest.file_path,
                        "format": ch_manifest.format,
                        "rig_profile": ch_manifest.rig_profile,
                        "position": list(ch.position),
                        "move_to": list(ch.move_to) if ch.move_to is not None else None,
                        "yaw_deg": ch.yaw_deg,
                        "equipped_props": compiled_equipped,
                        "actions": compiled_actions,
                        "keyframes": compiled_kframes,
                        "polish": ch.polish.model_dump(),
                        "locomotion_physics": loco_solution_dict,
                        **({"mounted_on": ch.mounted_on} if getattr(ch, "mounted_on", None) else {}),
                        **({"composure": ch.composure} if getattr(ch, "composure", None) is not None else {}),
                        **(
                            {"causality_mode": ch.causality_mode}
                            if getattr(ch, "causality_mode", "auto_enforce") != "auto_enforce"
                            else {}
                        ),
                        **({"expression_keyframes": compiled_expr_kfs} if compiled_expr_kfs else {}),
                        **(
                            {"capabilities": list(ch_manifest.capabilities)}
                            if any(
                                c in (ch_manifest.capabilities or [])
                                for c in ("uv_face_atlas", "npr_cel", "spring_ears_tail")
                            )
                            else {}
                        ),
                    }
                )
                if auto_step_events:
                    shot_auto_foley.extend(auto_step_events)

            compiled_props: List[Dict[str, Any]] = []
            for pr in shot.props:
                pr_manifest = resolved_assets[pr.asset]
                dag[f"asset:{pr.asset}"].append(shot.id)
                shot_asset_hashes[pr_manifest.uri] = pr_manifest.content_sha256
                compiled_pkfs: List[Dict[str, Any]] = []
                for pkf in getattr(pr, "keyframes", None) or []:
                    compiled_pkfs.append(
                        {
                            "local_frame": self._to_local_frame(pkf.frame, s_start, s_end),
                            "position": list(pkf.position) if pkf.position is not None else None,
                            "rot_deg": list(pkf.rot_deg) if pkf.rot_deg is not None else None,
                            "scale": list(pkf.scale) if pkf.scale is not None else None,
                            "emission_strength": pkf.emission_strength,
                            "interp": pkf.interp,
                        }
                    )
                compiled_props.append(
                    {
                        "instance_id": pr.instance_id,
                        "asset_ref": pr.asset,
                        "asset_id": pr_manifest.asset_id,
                        "file_path": pr_manifest.file_path,
                        "format": pr_manifest.format,
                        "position": list(pr.position),
                        "yaw_deg": pr.yaw_deg,
                        "rot_deg": list(getattr(pr, "rot_deg", (0.0, 0.0, 0.0))),
                        "scale": pr.scale,
                        **({"keyframes": compiled_pkfs} if compiled_pkfs else {}),
                    }
                )

            non_anchor_event_kinds = {
                "sfx",
                "fade_out",
                "throw_prop",
                "chunk_collapse",
                "digital_dissolve",
                "beam_ray",
                "world_code_vision",
                "diegetic_holo_ui",
                "cel_vfx",
            }
            compiled_events: List[Dict[str, Any]] = []
            for e_idx, ev in enumerate(shot.events):
                end_f = ev.end_frame if ev.end_frame is not None else ev.frame + 1
                loc_s, loc_e = self._to_local_range((ev.frame, end_f), s_start, s_end)
                anchor_meta: Optional[Dict[str, Any]] = None
                if "." in ev.target and ev.kind not in non_anchor_event_kinds:
                    a_ref_id, anchor_key = ev.target.split(".", 1)
                    if a_ref_id in resolved_assets and anchor_key in resolved_assets[a_ref_id].anchors:
                        anchor_meta = resolved_assets[a_ref_id].anchors[anchor_key]
                    else:
                        diagnostics.append(
                            CompilationDiagnostic(
                                code="E_EVENT_TARGET_UNKNOWN",
                                severity="ERROR",
                                path=f"shots[{s_idx}].events[{e_idx}].target",
                                shot_id=shot.id,
                                frame_range=(ev.frame, end_f),
                                message=f"Event target {ev.target!r} could not be resolved to an asset anchor",
                                suggested_fix="Use <asset_id>.<anchor_name> matching the environment manifest.",
                            )
                        )
                        continue
                hinge_curve = None
                if ev.kind == "door_open":
                    ang_target = float(ev.params.get("angle_deg", 78.0))
                    d_mass = resolve_door_mass_kg(env_manifest.asset_id, ev.target, ev.params.get("door_mass_kg"))
                    hinge_curve = solve_hinged_door_curve(loc_s, max(loc_s + 2, loc_e), ang_target, door_mass_kg=d_mass)
                elif ev.kind == "throw_prop":
                    p_key = str(ev.params.get("prop_asset") or "prop_potion_red_31")
                    th_man = resolved_assets.get(p_key)
                    if th_man is None:
                        for reg_m in registry.values():
                            if reg_m.asset_id == p_key or reg_m.uri == p_key:
                                th_man = reg_m
                                break
                    if th_man is not None:
                        shot_asset_hashes[th_man.uri] = th_man.content_sha256
                compiled_events.append(
                    {
                        "kind": ev.kind,
                        "target": ev.target,
                        "local_range": [loc_s, loc_e],
                        "global_frame": s_start + (loc_s - 1),
                        "params": ev.params,
                        "anchor_data": anchor_meta,
                        **({"hinge_physics_curve": hinge_curve} if hinge_curve else {}),
                    }
                )

            # Replace coarse manual footstep guesses with exact biomechanical heel-strike foley when solved!
            if shot_auto_foley:
                compiled_events = [
                    e for e in compiled_events if not (e["kind"] == "sfx" and str(e["target"]).startswith("footstep_"))
                ] + shot_auto_foley

            if any(d.severity == "ERROR" for d in diagnostics):
                continue

            # Swept-Capsule Anti-Interpenetration Solver (clears shoulder pauldrons, elbows & handheld tools!)
            for sep_note in solve_swept_capsule_separation(compiled_chars):
                diagnostics.append(
                    CompilationDiagnostic(
                        code="I_SWEPT_CAPSULE_SEPARATED",
                        severity="INFO",
                        path=f"shots[{s_idx}].characters",
                        shot_id=shot.id,
                        frame_range=shot.range,
                        message=sep_note,
                        suggested_fix="Space armed/armored co-actors >= 1.15m apart in VSDL.",
                    )
                )

            # P0 Paired Combat Choreography Solver + P1 Ballistic Arrow & Thrown-Prop Causality Solver!
            shot_vfx_events, combat_sfx, cam_shake_dict = solve_shot_combat_choreography(
                compiled_chars, shot_len, s_start
            )
            proj_asset_meta: Dict[str, Dict[str, Any]] = {}
            for reg_m in registry.values():
                proj_asset_meta[reg_m.asset_id] = {
                    "asset_id": reg_m.asset_id,
                    "file_path": reg_m.file_path,
                    "format": reg_m.format,
                }
            for ref_k, res_m in resolved_assets.items():
                proj_asset_meta[ref_k] = {
                    "asset_id": res_m.asset_id,
                    "file_path": res_m.file_path,
                    "format": res_m.format,
                }
            shot_projectiles, proj_vfx, proj_sfx = solve_shot_projectiles(
                compiled_chars,
                shot_len,
                s_start,
                fps=doc.film.fps,
                compiled_events=compiled_events,
                resolved_assets_meta=proj_asset_meta,
            )
            for ch_d in compiled_chars:
                for c_note in ch_d.pop("causality_notes", []) or []:
                    diagnostics.append(
                        CompilationDiagnostic(
                            code="I_CAUSALITY_ADJUSTED",
                            severity="INFO",
                            path=f"shots[{s_idx}].characters",
                            shot_id=shot.id,
                            frame_range=shot.range,
                            message=str(c_note),
                            suggested_fix="Set causality_mode='strict_script' if overriding physical poise intentionally.",
                        )
                    )
            if proj_vfx:
                shot_vfx_events.extend(proj_vfx)
            shot_cam_shake: List[Dict[str, Any]] = [cam_shake_dict] if cam_shake_dict else []
            if combat_sfx:
                compiled_events.extend(combat_sfx)
            if proj_sfx:
                compiled_events.extend(proj_sfx)

            dialogue_dict = shot.dialogue.model_dump() if shot.dialogue else None
            if dialogue_dict:
                # Resolve exact `target_instance_id` for 3D mouth lip-sync & stereo voice panning!
                spk_raw = str(dialogue_dict.get("speaker") or "").strip()
                explicit_inst = dialogue_dict.get("speaker_instance_id")
                target_inst: Optional[str] = None
                if spk_raw not in ("旁白", "Narrator", "narrator"):
                    if explicit_inst and any(c["instance_id"] == explicit_inst for c in compiled_chars):
                        target_inst = explicit_inst
                    else:
                        spk_low = spk_raw.lower()
                        for c_cand in compiled_chars:
                            if (
                                spk_low in c_cand["instance_id"].lower()
                                or spk_low in c_cand["asset_ref"].lower()
                                or spk_low in c_cand["asset_id"].lower()
                                or ("游侠" in spk_raw and "ranger" in c_cand["asset_id"])
                                or ("学者" in spk_raw and "mage" in c_cand["asset_id"])
                                or ("铁匠" in spk_raw and "blacksmith" in c_cand["asset_id"])
                                or ("守卫" in spk_raw and "sentinel" in c_cand["asset_id"])
                                or ("探险" in spk_raw and "explorer" in c_cand["asset_id"])
                                or (any(k in spk_raw for k in ("黑铁", "守誓", "骑士")) and "knight" in c_cand["asset_id"])
                            ):
                                target_inst = c_cand["instance_id"]
                                break
                        if target_inst is None and compiled_chars:
                            target_inst = compiled_chars[0]["instance_id"]
                dialogue_dict["target_instance_id"] = target_inst

                subtitles.append(
                    {
                        "index": len(subtitles) + 1,
                        "shot_id": shot.id,
                        "scene_id": shot.scene_id,
                        "start_sec": round(s_start / float(doc.film.fps), 3),
                        "end_sec": round(s_end / float(doc.film.fps), 3),
                        "speaker": dialogue_dict["speaker"],
                        "speaker_instance_id": target_inst,
                        "text": strip_seiyuu_tags_for_subtitles(dialogue_dict["text"]),
                    }
                )

            env_block = {
                "asset_ref": shot.environment,
                "asset_id": env_manifest.asset_id,
                "blend_path": env_manifest.file_path,
                "format": env_manifest.format,
                "anchors": env_manifest.anchors,
            }
            cam_block = shot.camera.model_dump()
            if shot.camera.keyframes:
                norm_cam_kfs: List[Dict[str, Any]] = []
                for ckf in sorted(shot.camera.keyframes, key=lambda k: k.frame):
                    d_kf = ckf.model_dump()
                    d_kf["local_frame"] = self._to_local_frame(ckf.frame, s_start, s_end)
                    norm_cam_kfs.append(d_kf)
                cam_block["keyframes"] = norm_cam_kfs

            if shot.camera.rig is not None:
                rig_dict = shot.camera.rig.model_dump()
                if rig_dict.get("rack_focus"):
                    rf_d = dict(rig_dict["rack_focus"])
                    rf_s, rf_e = self._to_local_range(
                        (int(rf_d.get("start_frame", 0)), int(rf_d.get("end_frame", shot_len))),
                        s_start,
                        s_end,
                    )
                    rf_d["local_start"] = rf_s
                    rf_d["local_end"] = rf_e
                    rig_dict["rack_focus"] = rf_d
                solved_track = solve_camera_rig_trajectory(
                    rig_cfg=rig_dict,
                    base_cam_cfg=cam_block,
                    frame_end=shot_len,
                    fps=doc.film.fps,
                    resolution=target_res,
                    compiled_chars=compiled_chars,
                    env_anchors=env_manifest.anchors,
                    env_ref_id=shot.environment,
                    compiled_props=compiled_props,
                    shot_seed=s_idx + 1,
                )
                cam_block["rig"] = rig_dict
                cam_block["solved_rig_track"] = solved_track
                if solved_track:
                    cam_block["position"] = tuple(solved_track[0]["position"])
                    cam_block["look_at"] = tuple(solved_track[0]["look_at"])
                    cam_block["focal_length_mm"] = float(solved_track[0]["focal_length_mm"])
            else:
                lens_note = enforce_optical_perspective_guard(cam_block, compiled_chars)
                if lens_note:
                    diagnostics.append(
                        CompilationDiagnostic(
                            code="I_PERSPECTIVE_LENS_UPGRADED",
                            severity="INFO",
                            path=f"shots[{s_idx}].camera.focal_length_mm",
                            shot_id=shot.id,
                            frame_range=shot.range,
                            message=lens_note,
                            suggested_fix="Use >= 38mm standard/portrait focal lengths when camera is within 3.6m of characters.",
                        )
                    )

            cam_pos_c = cam_block["position"]
            if float(cam_pos_c[2]) < 3.5:
                cam_floor_z, cam_blocked = nav_grid.sample_ground_and_blocked(float(cam_pos_c[0]), float(cam_pos_c[1]))
                if cam_blocked and float(cam_pos_c[2]) < cam_floor_z + 2.2:
                    diagnostics.append(
                        CompilationDiagnostic(
                            code="W_CAMERA_INSIDE_OBSTACLE",
                            severity="WARNING",
                            path=f"shots[{s_idx}].camera.position",
                            shot_id=shot.id,
                            frame_range=shot.range,
                            message=f"Camera position ({cam_pos_c[0]:.2f}, {cam_pos_c[1]:.2f}, {cam_pos_c[2]:.2f}) intersects blocked navgrid cell (floor_z={cam_floor_z:.2f})",
                            suggested_fix="Move camera outside walls/trunks or raise camera Z above obstacle height.",
                        )
                    )

            for gaze_note in solve_gaze_and_facial_readability(
                compiled_chars=compiled_chars,
                cam_pos=cam_block["position"],
                cam_look=cam_block["look_at"],
                dialogue_dict=dialogue_dict,
                shot_len=shot_len,
            ):
                diagnostics.append(
                    CompilationDiagnostic(
                        code="I_FACIAL_READABILITY_ALIGNED",
                        severity="INFO",
                        path=f"shots[{s_idx}].characters",
                        shot_id=shot.id,
                        frame_range=shot.range,
                        message=gaze_note,
                        suggested_fix="Orient conversational characters toward the camera hemisphere.",
                    )
                )
            light_block = shot.lighting.model_dump()

            # Content-addressed shot_hash (§4.5): strictly isolated to THIS shot's visual inputs!
            shot_trans = getattr(shot, "transition_in", "cut") or "cut"
            shot_crowd = list(getattr(shot, "background_crowd", None) or [])
            shot_horizon = getattr(shot, "horizon_vista", None)
            explicit_fv = getattr(doc.render, "feature_versions", None)
            norm_fv = {str(k): int(v) for k, v in sorted(explicit_fv.items())} if explicit_fv else None
            style_prof = getattr(doc.render, "style_profile", "voxel_cinema") or "voxel_cinema"
            outline_px = float(getattr(doc.render, "outline_thickness_px", 2.2))
            anime_step = str(getattr(doc.render, "anime_step_mode", "smooth_24") or "smooth_24")
            shot_i2v = shot.i2v_enhance.model_dump() if getattr(shot, "i2v_enhance", None) else None
            shot_photo_preset = getattr(shot, "photography_preset", None)
            shot_timing_mode = getattr(shot, "anime_timing_mode", None)
            shot_reverb = getattr(shot, "reverb_preset", None)
            shot_dof_auto = bool(getattr(shot, "dof_auto_focus", False))
            hash_payload = {
                "compiler_version": COMPILER_VERSION,
                "blender_version": self.blender_version_tag,
                "fps": doc.film.fps,
                "resolution": list(target_res),
                "render_engine": doc.render.engine,
                "render_mode": doc.render.mode,
                "local_frame_end": shot_len,
                "environment": env_block,
                "camera": cam_block,
                "lighting": light_block,
                "characters": compiled_chars,
                "props": compiled_props,
                "events": [e for e in compiled_events if e["kind"] != "sfx"],
                "resolved_asset_hashes": shot_asset_hashes,
                "motion_catalog_version": motion_cat.get("version", "1.0.0"),
                **({"vfx_events": shot_vfx_events} if shot_vfx_events else {}),
                **({"projectiles": shot_projectiles} if shot_projectiles else {}),
                **({"background_crowd": shot_crowd} if shot_crowd else {}),
                **({"horizon_vista": shot_horizon} if shot_horizon is not None else {}),
                **({"transition_in": shot_trans} if shot_trans != "cut" else {}),
                **({"feature_versions": norm_fv} if norm_fv else {}),
                **({"style_profile": style_prof} if style_prof != "voxel_cinema" else {}),
                **({"outline_thickness_px": outline_px} if abs(outline_px - 2.2) > 1e-4 else {}),
                **({"anime_step_mode": anime_step} if anime_step != "smooth_24" else {}),
                **({"i2v_enhance": shot_i2v} if (shot_i2v and shot_i2v.get("enabled")) else {}),
                **({"photography_preset": shot_photo_preset} if shot_photo_preset else {}),
                **({"anime_timing_mode": shot_timing_mode} if shot_timing_mode else {}),
                **({"dof_auto_focus": True} if shot_dof_auto else {}),
            }
            shot_hash = sha256_text(canonical_json(hash_payload))

            compiled_console: List[Dict[str, Any]] = []
            for cev in getattr(shot, "console_events", None) or []:
                c_end = cev.end_frame if cev.end_frame is not None else shot_len
                c_ls, c_le = self._to_local_range((cev.frame, c_end), s_start, s_end)
                compiled_console.append(
                    {
                        "mode": cev.mode,
                        "text": cev.text,
                        "title": cev.title,
                        "tps": cev.tps,
                        "local_range": [c_ls, c_le],
                        "global_range": [s_start + (c_ls - 1), s_start + c_le],
                    }
                )

            sm_built = ShotBuildManifest(
                schema_version=doc.schema_version,
                compiler_version=COMPILER_VERSION,
                project_id=doc.project_id,
                shot_id=shot.id,
                shot_index=s_idx,
                global_frame_range=(s_start, s_end),
                local_frame_end=shot_len,
                fps=doc.film.fps,
                resolution=target_res,
                render_engine=doc.render.engine,
                render_mode=doc.render.mode,
                shot_hash=shot_hash,
                environment=env_block,
                camera=cam_block,
                lighting=light_block,
                characters=compiled_chars,
                props=compiled_props,
                dialogue=dialogue_dict,
                events=compiled_events,
                resolved_asset_hashes=shot_asset_hashes,
                scene_id=shot.scene_id,
                vfx_events=shot_vfx_events,
                projectiles=shot_projectiles,
                background_crowd=shot_crowd,
                horizon_vista=shot_horizon,
                camera_shake=shot_cam_shake,
                transition_in=shot_trans,
                feature_versions=norm_fv,
                console_events=compiled_console,
                style_profile=style_prof,
                outline_thickness_px=outline_px,
                anime_step_mode=anime_step,
                i2v_enhance=shot_i2v,
                photography_preset=shot_photo_preset,
                anime_timing_mode=shot_timing_mode,
                reverb_preset=shot_reverb,
                dof_auto_focus=shot_dof_auto,
            )
            assert_valid_shot_manifest(asdict(sm_built))
            shot_manifests.append(sm_built)
            dag[shot.id] = ["film_composite"]

        # Scene-Continuous `Match-on-Action` Bout Slicing (`continuous_bout: true` on VSDLSceneSpec)
        for sc_spec in doc.scenes:
            if not getattr(sc_spec, "continuous_bout", False):
                continue
            sc_shots = [sm for sm in shot_manifests if sm.scene_id == sc_spec.scene_id and len(sm.characters) >= 2]
            if len(sc_shots) < 2:
                continue
            bout_start_g = sc_shots[0].global_frame_range[0]
            bout_end_g = sc_shots[-1].global_frame_range[1]
            bout_len = max(24, bout_end_g - bout_start_g)
            hero_c = sc_shots[0].characters[0]
            rival_c = sc_shots[0].characters[1]
            mid_xy = (
                (float(hero_c["position"][0]) + float(rival_c["position"][0])) * 0.5,
                (float(hero_c["position"][1]) + float(rival_c["position"][1])) * 0.5,
                float(hero_c["position"][2]),
            )
            sim = simulate_continuous_duel_bout(
                bout_id=sc_spec.scene_id,
                hero_cfg=hero_c,
                rival_cfg=rival_c,
                total_frames=bout_len,
                fps=doc.film.fps,
                center_xy=mid_xy,
            )
            for sm in sc_shots:
                rel_s = sm.global_frame_range[0] - bout_start_g
                rel_e = sm.global_frame_range[1] - bout_start_g
                sl = slice_continuous_bout_for_shot(sim, rel_s, rel_e, sm.global_frame_range[0])
                for ch_d in sm.characters:
                    iid = str(ch_d["instance_id"])
                    if iid in sl["characters"]:
                        ch_d["continuous_pose_slice"] = sl["characters"][iid]
                        if sl["characters"][iid]["root_positions"]:
                            ch_d["position"] = sl["characters"][iid]["root_positions"][0]
                            ch_d["yaw_deg"] = sl["characters"][iid]["root_yaws"][0]
                sm.vfx_events = sl["vfx_events"] + [v for v in sm.vfx_events if v.get("kind") == "dust_puff"]
                sm.camera_shake = sl["camera_shake"]
                sm.events = [e for e in sm.events if e.get("target") != "sword_clash_sparks.wav"] + sl["sfx_events"]
                # Recompute deterministic per-shot hash including only THIS shot's sliced pose window!
                re_payload = {
                    "compiler_version": COMPILER_VERSION,
                    "blender_version": self.blender_version_tag,
                    "fps": sm.fps,
                    "resolution": list(sm.resolution),
                    "render_engine": sm.render_engine,
                    "render_mode": sm.render_mode,
                    "local_frame_end": sm.local_frame_end,
                    "environment": sm.environment,
                    "camera": sm.camera,
                    "lighting": sm.lighting,
                    "characters": sm.characters,
                    "props": sm.props,
                    "events": [e for e in sm.events if e["kind"] != "sfx"],
                    "resolved_asset_hashes": sm.resolved_asset_hashes,
                    "motion_catalog_version": motion_cat.get("version", "1.0.0"),
                    **({"vfx_events": sm.vfx_events} if sm.vfx_events else {}),
                    **({"projectiles": sm.projectiles} if sm.projectiles else {}),
                    **({"background_crowd": sm.background_crowd} if sm.background_crowd else {}),
                    **({"horizon_vista": sm.horizon_vista} if sm.horizon_vista is not None else {}),
                    **({"transition_in": sm.transition_in} if sm.transition_in != "cut" else {}),
                    **({"feature_versions": sm.feature_versions} if sm.feature_versions else {}),
                    **({"style_profile": sm.style_profile} if sm.style_profile != "voxel_cinema" else {}),
                    **({"outline_thickness_px": sm.outline_thickness_px} if abs(sm.outline_thickness_px - 2.2) > 1e-4 else {}),
                }
                sm.shot_hash = sha256_text(canonical_json(re_payload))
                assert_valid_shot_manifest(asdict(sm))

        if any(d.severity == "ERROR" for d in diagnostics):
            raise CompilationError("VSDL compilation failed with errors", diagnostics)

        for g_code, g_sid, g_msg in validate_film_shot_grammar(doc.shots):
            diagnostics.append(
                CompilationDiagnostic(
                    code=g_code,
                    severity="WARNING",
                    path="shots",
                    shot_id=g_sid,
                    frame_range=None,
                    message=g_msg,
                    suggested_fix="Balance Establishing WIDE (>=25%), Relational MEDIUM (>=30%), and Emotional CLOSE shots.",
                )
            )

        auto_prune = (
            bool(doc.render.prune_frames_after_encode)
            if doc.render.prune_frames_after_encode is not None
            else (doc.film.duration_frames > 1800)
        )

        timeline_ir = TimelineIR(
            schema_version=doc.schema_version,
            project_id=doc.project_id,
            title=doc.film.title,
            fps=doc.film.fps,
            duration_frames=doc.film.duration_frames,
            resolution=target_res,
            render_mode=doc.render.mode,
            bgm_asset=doc.render.bgm_asset,
            bgm_volume=doc.render.bgm_volume,
            subtitles_enabled=doc.render.subtitles_enabled,
            burn_subtitles=doc.render.burn_subtitles,
            shots=shot_manifests,
            dependency_dag=dag,
            subtitles=subtitles,
            acts=[a.model_dump() for a in doc.acts],
            scenes=[sc.model_dump() for sc in doc.scenes],
            prune_frames_after_encode=auto_prune,
            score_theme=doc.render.score_theme,
            reverb_preset=doc.render.reverb_preset,
            master_target_lufs=float(doc.render.master_target_lufs),
        )

        project_lock = {
            "project_id": doc.project_id,
            "schema_version": doc.schema_version,
            "compiler_version": COMPILER_VERSION,
            "blender_version": self.blender_version_tag,
            "subsystem_versions": dict(doc.render.feature_versions or SUBSYSTEM_FEATURE_VERSIONS),
            "assets": {
                ref_id: {
                    "uri": m.uri,
                    "asset_id": m.asset_id,
                    "version": m.version,
                    "content_sha256": m.content_sha256,
                    "file_path": m.file_path,
                }
                for ref_id, m in sorted(resolved_assets.items())
            },
            "shot_hashes": {sm.shot_id: sm.shot_hash for sm in shot_manifests},
        }

        license_manifest = {
            "project_id": doc.project_id,
            "all_commercial_safe": all(m.license.commercial_use for m in resolved_assets.values()),
            "assets": [
                {
                    "asset_id": m.asset_id,
                    "uri": m.uri,
                    "license": m.license.model_dump(),
                    "provenance": m.provenance.model_dump(),
                }
                for m in resolved_assets.values()
            ],
        }

        return CompilationOutput(
            timeline_ir=timeline_ir,
            shot_manifests=shot_manifests,
            project_lock=project_lock,
            license_manifest=license_manifest,
            diagnostics=diagnostics,
        )

    @staticmethod
    def write_build_artifacts(comp: CompilationOutput, build_dir: Path) -> Dict[str, Path]:
        build_dir = build_dir.resolve()
        manifests_dir = build_dir / "manifests"
        manifests_dir.mkdir(parents=True, exist_ok=True)

        ir_path = build_dir / "timeline_ir.json"
        lock_path = build_dir / "project.lock.json"
        lic_path = build_dir / "license_manifest.json"
        srt_path = build_dir / "subtitles.srt"

        ir_path.write_text(json.dumps(asdict(comp.timeline_ir), indent=2), encoding="utf-8")
        lock_path.write_text(json.dumps(comp.project_lock, indent=2), encoding="utf-8")
        lic_path.write_text(json.dumps(comp.license_manifest, indent=2), encoding="utf-8")

        srt_blocks: List[str] = []
        for sub in comp.timeline_ir.subtitles:
            srt_blocks.append(
                f"{sub['index']}\n"
                f"{_format_srt_ts(sub['start_sec'])} --> {_format_srt_ts(sub['end_sec'])}\n"
                f"{sub['speaker']}: {sub['text']}\n"
            )
        srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

        for sm in comp.shot_manifests:
            sm_path = manifests_dir / f"{sm.shot_id}.manifest.json"
            sm_path.write_text(json.dumps(asdict(sm), indent=2), encoding="utf-8")

        return {
            "timeline_ir": ir_path,
            "project_lock": lock_path,
            "license_manifest": lic_path,
            "subtitles_srt": srt_path,
            "manifests_dir": manifests_dir,
        }
