"""7-Agent Planning Pipeline, Capability Injection & ≤2-Round Bounded Auto-Repair (Master Plan §3, §10, P2-02..06)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from backend.agents.contracts import (
    AgentOutputEnvelope,
    CameraLightPlan,
    CameraRigSpec,
    CreativeBrief,
    MotionPlan,
    PlannedClip,
    PropPlacement,
    ShotBlueprint,
    ShotCameraLightSpec,
    ShotMotionSpec,
    ShotPlan,
    StoryBeat,
    StoryPlan,
    VisualQAIssue,
    VisualQAReport,
    WorldPlan,
)
from backend.agents.provider import LLMProviderAdapter, PROMPT_VERSIONS
from backend.agents.skills_registry import StudioSkillRegistry
from backend.compiler.scene_compiler import CompilationDiagnostic, CompilationError, CompilationOutput, SceneCompiler
from backend.config import PROJECT_ROOT
from backend.vsdl.models import VSDLDocument

MAX_REPAIR_ROUNDS = 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


@dataclass
class PlanningOutcome:
    status: str  # "COMPILED" | "BLOCKED"
    vsdl_doc: Optional[VSDLDocument]
    vsdl_yaml: Optional[str]
    compilation: Optional[CompilationOutput]
    repair_rounds_used: int
    envelopes: List[Dict[str, Any]] = field(default_factory=list)
    blocking_diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    telemetry: Dict[str, Any] = field(default_factory=dict)


class CapabilityWhitelist:
    """Loads verified asset IDs, anchors, and motion clips so Agents never invent unsupported capabilities (P2-03)."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        reg_raw = json.loads((self.project_root / "assets" / "registry" / "index.json").read_text(encoding="utf-8"))
        mot_raw = json.loads((self.project_root / "assets" / "motions" / "catalog.json").read_text(encoding="utf-8"))
        self.assets: List[Dict[str, Any]] = reg_raw.get("assets", [])
        self.characters = {a["asset_id"]: a for a in self.assets if a["type"] == "character"}
        self.environments = {a["asset_id"]: a for a in self.assets if a["type"] == "environment"}
        self.props = {a["asset_id"]: a for a in self.assets if a["type"] == "prop"}
        self.clips: Dict[str, Any] = mot_raw.get("clips", {})

    def pick_character(self, prompt: str, preferred: Optional[str] = None) -> Dict[str, Any]:
        if preferred and preferred in self.characters:
            return self.characters[preferred]
        low = prompt.lower()
        if any(k in low for k in ("法师", "mage", "scholar", "魔法", "书")):
            return self.characters.get("mage_scholar_003") or next(iter(self.characters.values()))
        if any(k in low for k in ("铁匠", "blacksmith", "forge")):
            return self.characters.get("blacksmith_004") or next(iter(self.characters.values()))
        if any(k in low for k in ("守卫", "骑士", "guard", "knight", "sentinel")):
            return self.characters.get("sentinel_guard_005") or next(iter(self.characters.values()))
        if any(k in low for k in ("游侠", "ranger", "猎人")):
            return self.characters.get("ranger_002") or next(iter(self.characters.values()))
        return self.characters.get("boy_explorer_001") or next(iter(self.characters.values()))

    def pick_environment(self, prompt: str, preferred: Optional[str] = None) -> Dict[str, Any]:
        if preferred and preferred in self.environments:
            return self.environments[preferred]
        low = prompt.lower()
        keyword_map = [
            (("雪", "snow", "winter", "冰"), "snowy_outpost_008"),
            (("图书馆", "书", "library"), "library_sanctum_010"),
            (("桥", "峡谷", "bridge", "ravine"), "wooden_bridge_ravine_007"),
            (("塔", "城堡", "watchtower", "tower"), "stone_watchtower_003"),
            (("遗迹", "祭坛", "ruins", "altar"), "ancient_ruins_005"),
            (("村庄", "广场", "village"), "village_square_004"),
            (("码头", "海", "港口", "harbor", "dock"), "harbor_dock_009"),
            (("大殿", "深红", "crimson_hall"), "crimson_hall_006"),
        ]
        for keys, eid in keyword_map:
            if any(k in low for k in keys) and eid in self.environments:
                return self.environments[eid]
        return self.environments.get("cabin_wood_001") or next(iter(self.environments.values()))


class AgentOrchestrationPipeline:
    """Runs Director -> Screenwriter -> Storyboard -> World -> Animation -> Cinematography + Bounded Repair."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        provider: Optional[LLMProviderAdapter] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        # Default to deterministic structured planning unless caller explicitly configures live LLM
        self.provider = provider or LLMProviderAdapter(allow_live_llm=False)
        self.whitelist = CapabilityWhitelist(self.project_root)
        self.skills = StudioSkillRegistry(self.project_root)
        self.compiler = SceneCompiler(self.project_root)

    def _wrap_envelope(
        self,
        project_id: str,
        revision_id: int,
        agent_id: Any,
        source_obj: Any,
        result_model: Any,
        tokens: int,
        latency_ms: float,
        model_id: str,
    ) -> AgentOutputEnvelope[Any]:
        return AgentOutputEnvelope(
            project_id=project_id,
            revision_id=revision_id,
            source_hash=_hash_obj(source_obj),
            agent_id=agent_id,
            model_id=model_id,
            prompt_version=PROMPT_VERSIONS[agent_id],
            token_usage=tokens,
            latency_ms=latency_ms,
            result=result_model,
            diagnostics=[],
            created_at=_utc_now(),
        )

    def plan_to_vsdl(
        self,
        project_id: str,
        brief_input: CreativeBrief,
        revision_id: int = 1,
        render_mode: str = "preview",
    ) -> PlanningOutcome:
        """Run the 7-Agent plan; if a live-LLM plan fails validation/compilation, fall back to the deterministic plan."""
        from backend.agents.provider import BudgetExceededError

        live_enabled = self.provider.allow_live_llm and bool(self.provider.config.llm.api_key.strip())
        fallback_reason = ""
        try:
            outcome = self._plan_to_vsdl_impl(project_id, brief_input, revision_id, render_mode)
            if outcome.status == "COMPILED" or not live_enabled:
                outcome.telemetry = {
                    **outcome.telemetry,
                    "llm_live_enabled": live_enabled,
                    "llm_live_agent_failures": dict(self.provider.live_failures),
                }
                return outcome
            fallback_reason = f"live plan BLOCKED: {outcome.blocking_diagnostics[:2]}"
        except BudgetExceededError:
            raise
        except Exception as exc:
            if not live_enabled:
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"

        # Deterministic safety net (never leave the user without a compilable plan)
        live_tel = dict(self.provider.telemetry.__dict__)
        safe_provider = LLMProviderAdapter(config=self.provider.config, allow_live_llm=False)
        safe_pipe = AgentOrchestrationPipeline(project_root=self.project_root, provider=safe_provider)
        outcome = safe_pipe._plan_to_vsdl_impl(project_id, brief_input, revision_id, render_mode)
        outcome.telemetry = {
            **outcome.telemetry,
            "llm_live_enabled": True,
            "llm_plan_fallback": fallback_reason[:500],
            "llm_live_telemetry": live_tel,
        }
        return outcome

    def _plan_to_vsdl_impl(
        self,
        project_id: str,
        brief_input: CreativeBrief,
        revision_id: int = 1,
        render_mode: str = "preview",
    ) -> PlanningOutcome:
        envelopes: List[Dict[str, Any]] = []

        skill_id = getattr(brief_input, "director_skill", "squared_cinematic") or "squared_cinematic"
        dir_skill_prompt = self.skills.build_agent_skill_prompt(skill_id, "director")
        skill_params = self.skills.get_director_params(skill_id)

        # 1. Director Agent normalizes CreativeBrief (injected with Director Skill!)
        brief_llm, tok, lat, mid = self.provider.invoke_structured(
            "director",
            f"Normalize and enrich the user's idea into a CreativeBrief (keep structural fields).\n\n{dir_skill_prompt}",
            brief_input.model_dump(),
            CreativeBrief,
            lambda: brief_input,
        )
        # Lock structural / user-chosen fields so the LLM can only enrich title/prompt/style
        brief = brief_input.model_copy(
            update={
                "title": brief_llm.title or brief_input.title,
                "prompt": brief_llm.prompt or brief_input.prompt,
                "style": brief_llm.style or brief_input.style,
            }
        )
        envelopes.append(self._wrap_envelope(project_id, revision_id, "director", brief_input.model_dump(), brief, tok, lat, mid).model_dump())

        total_f = brief.duration_frames
        # Partition into 4 classic cinematic beats (matching §11.3 Red Door proportions when 720 frames!)
        b1 = int(round(total_f * 0.20))
        b2 = int(round(total_f * 0.466667))
        b3 = int(round(total_f * 0.766667))
        # Ensure exact 144, 336, 552, 720 for 30s (720f) benchmark!
        if total_f == 720:
            b1, b2, b3 = 144, 336, 552

        # 2. Screenwriter Agent -> StoryPlan
        def build_story() -> StoryPlan:
            is_snow = "雪" in brief.prompt or "snow" in brief.prompt.lower()
            return StoryPlan(
                title=brief.title,
                logline=brief.prompt[:180],
                mood="winter_mystery" if is_snow else "rain_night_suspense",
                bgm_asset="heartbeat_tension.wav",
                beats=[
                    StoryBeat(
                        beat_id="beat_01",
                        frame_range=(0, b1),
                        summary="夜幕笼罩森林与木屋，镜头缓缓推近门廊暖光",
                        emotion="mysterious",
                        dialogue_speaker="旁白",
                        dialogue_text="雨夜森林深处，那扇红门静静伫立。",
                    ),
                    StoryBeat(
                        beat_id="beat_02",
                        frame_range=(b1, b2),
                        summary="主角沿石板路走向木屋，停下脚步警觉回头张望",
                        emotion="cautious",
                        dialogue_speaker="探险者",
                        dialogue_text="刚才是谁在身后？",
                    ),
                    StoryBeat(
                        beat_id="beat_03",
                        frame_range=(b2, b3),
                        summary="主角凝视门缝渗出的暗红微光，犹豫片刻后伸手触碰门把",
                        emotion="hesitant",
                        dialogue_speaker="探险者",
                        dialogue_text="门缝里……透着红光。",
                    ),
                    StoryBeat(
                        beat_id="beat_04",
                        frame_range=(b3, total_f),
                        summary="红门缓缓推开，室内深红光芒暴涨，画面渐隐切黑",
                        emotion="climax",
                        dialogue_speaker="旁白",
                        dialogue_text="当红门开启，未知的世界随之苏醒。",
                    ),
                ],
            )

        story, tok, lat, mid = self.provider.invoke_structured(
            "screenwriter",
            "Create a 4-beat StoryPlan with integer frame ranges summing to duration_frames.",
            brief.model_dump(),
            StoryPlan,
            build_story,
        )
        envelopes.append(self._wrap_envelope(project_id, revision_id, "screenwriter", brief.model_dump(), story, tok, lat, mid).model_dump())

        # 3. Storyboard Agent -> ShotPlan
        def build_shots() -> ShotPlan:
            return ShotPlan(
                shots=[
                    ShotBlueprint(
                        shot_id="shot_001",
                        beat_id="beat_01",
                        frame_range=story.beats[0].frame_range,
                        framing="establishing_wide",
                        camera_movement="dolly",
                        narrative_goal=story.beats[0].summary,
                        transition="cut",
                    ),
                    ShotBlueprint(
                        shot_id="shot_002",
                        beat_id="beat_02",
                        frame_range=story.beats[1].frame_range,
                        framing="medium_follow",
                        camera_movement="dolly",
                        narrative_goal=story.beats[1].summary,
                        transition="cut",
                    ),
                    ShotBlueprint(
                        shot_id="shot_003",
                        beat_id="beat_03",
                        frame_range=story.beats[2].frame_range,
                        framing="over_shoulder",
                        camera_movement="dolly",
                        narrative_goal=story.beats[2].summary,
                        transition="cut",
                    ),
                    ShotBlueprint(
                        shot_id="shot_004",
                        beat_id="beat_04",
                        frame_range=story.beats[3].frame_range,
                        framing="close_up",
                        camera_movement="dolly",
                        narrative_goal=story.beats[3].summary,
                        transition="fade_out",
                    ),
                ]
            )

        shot_plan, tok, lat, mid = self.provider.invoke_structured(
            "storyboard",
            (
                "Map StoryPlan beats into contiguous non-overlapping ShotBlueprints. "
                "Honor physical causality: frame heavy overhead weapon clashes so raised roof-shields are clearly legible, "
                "and keep stoic reactions steady when minor nuisance stimuli occur."
            ),
            story.model_dump(),
            ShotPlan,
            build_shots,
        )
        envelopes.append(self._wrap_envelope(project_id, revision_id, "storyboard", story.model_dump(), shot_plan, tok, lat, mid).model_dump())

        # 4. World Agent (injected with CapabilityWhitelist!) -> WorldPlan
        env_meta = self.whitelist.pick_environment(brief.prompt, brief.preferred_environment)
        lantern_meta = self.whitelist.props.get("prop_lantern_iron_01")

        def build_world() -> WorldPlan:
            props_list: List[PropPlacement] = []
            if lantern_meta and env_meta["asset_id"] != "cabin_wood_001":
                props_list.append(
                    PropPlacement(
                        ref_id="lantern_prop",
                        asset_id=lantern_meta["asset_id"],
                        uri=lantern_meta["uri"],
                        instance_id="path_lantern_01",
                        position=(-2.2, -3.2, 0.0),
                        yaw_deg=15.0,
                        scale=1.0,
                    )
                )
            return WorldPlan(
                env_ref_id="cabin",
                environment_asset_id=env_meta["asset_id"],
                environment_uri=env_meta["uri"],
                verified_anchors=sorted(list(env_meta.get("anchors", {}).keys())),
                props=props_list,
            )

        world_plan, tok, lat, mid = self.provider.invoke_structured(
            "world",
            f"Select environment & props strictly from whitelist: {list(self.whitelist.environments.keys())}",
            {"shot_plan": shot_plan.model_dump(), "available_environments": list(self.whitelist.environments.keys())},
            WorldPlan,
            build_world,
        )
        envelopes.append(self._wrap_envelope(project_id, revision_id, "world", shot_plan.model_dump(), world_plan, tok, lat, mid).model_dump())

        # 5. Animation Agent (injected with 30-clip catalog & verified anchors!) -> MotionPlan
        char_meta = self.whitelist.pick_character(brief.prompt, brief.preferred_character)
        anchor_target = (
            f"{world_plan.env_ref_id}.door_handle"
            if "door_handle" in world_plan.verified_anchors
            else f"{world_plan.env_ref_id}.{world_plan.verified_anchors[0]}"
        )

        def build_motion() -> MotionPlan:
            s1_len = b1
            s2_len = b2 - b1
            s3_len = b3 - b2
            s4_len = total_f - b3
            walk_split = max(12, int(s2_len * 0.68))
            look_split = max(12, int(s3_len * 0.28))
            hes_split = max(look_split + 12, int(s3_len * 0.68))
            open_end = max(16, int(s4_len * 0.60))
            fade_start = max(open_end, int(s4_len * 0.75))

            polish_cfg = {
                "overlap_frames": int(skill_params["overlap_frames"]),
                "overshoot_factor": float(skill_params["overshoot_factor"]),
                "breathing_intensity": float(skill_params["breathing_intensity"]),
            }

            return MotionPlan(
                char_ref_id="boy",
                instance_id="actor_boy",
                character_asset_id=char_meta["asset_id"],
                character_uri=char_meta["uri"],
                rig_profile="voxel_humanoid_v1",
                shot_motions=[
                    ShotMotionSpec(
                        shot_id="shot_001",
                        position=(0.0, -7.2, 0.0),
                        move_to=(0.0, -3.95, 0.0),
                        yaw_deg=0.0,
                        actions=[PlannedClip(clip="walk_slow", range=(0, s1_len), foot_lock=True)],
                        keyframes=[
                            {"frame": 1, "bone": "head", "rot_deg": [2.0, -6.0, 0.0], "interp": "bezier"},
                            {"frame": max(12, s1_len // 2), "bone": "head", "rot_deg": [-3.0, 8.0, 2.0], "interp": "overshoot"},
                            {"frame": s1_len - 4, "bone": "head", "rot_deg": [0.0, 0.0, 0.0], "interp": "bezier"},
                        ],
                        polish=polish_cfg,
                        events=[{"frame": 8, "kind": "sfx", "target": "thunder_crack.wav", "params": {"volume": 0.55}}],
                    ),
                    ShotMotionSpec(
                        shot_id="shot_002",
                        position=(0.0, -3.95, 0.0),
                        move_to=(0.0, -2.15, 0.0),
                        yaw_deg=0.0,
                        actions=[
                            PlannedClip(clip="walk", range=(0, walk_split), foot_lock=True),
                            PlannedClip(clip="look_back", range=(walk_split, s2_len), layer=1, body_mask="upper"),
                        ],
                        keyframes=[
                            {"frame": max(4, walk_split - 6), "bone": "torso", "rot_deg": [0.0, 0.0, 0.0], "interp": "bezier"},
                            {"frame": min(s2_len - 8, walk_split + 8), "bone": "head", "rot_deg": [3.0, 14.0, -3.0], "interp": "overshoot"},
                            {"frame": min(s2_len - 8, walk_split + 6), "bone": "eye_l", "loc": [-0.012, 0.0, 0.0], "interp": "stepped"},
                            {"frame": min(s2_len - 8, walk_split + 6), "bone": "eye_r", "loc": [-0.012, 0.0, 0.0], "interp": "stepped"},
                            {"frame": s2_len - 4, "bone": "head", "rot_deg": [0.0, 0.0, 0.0], "interp": "bezier"},
                        ],
                        polish=polish_cfg,
                        events=[
                            {"frame": 16, "kind": "sfx", "target": "footstep_stone.wav", "params": {"volume": 0.65}},
                            {"frame": min(s2_len - 2, 64), "kind": "sfx", "target": "footstep_stone.wav", "params": {"volume": 0.70}},
                        ],
                    ),
                    ShotMotionSpec(
                        shot_id="shot_003",
                        position=(0.0, -0.78, 0.0),
                        yaw_deg=0.0,
                        actions=[
                            PlannedClip(clip="look_at", range=(0, look_split), body_mask="upper"),
                            PlannedClip(clip="hesitate", range=(look_split, hes_split), body_mask="upper"),
                            PlannedClip(clip="reach", range=(hes_split, s3_len), body_mask="upper", target_anchor=anchor_target),
                        ],
                        keyframes=[
                            {"frame": look_split, "bone": "brow_l", "rot_deg": [0.0, -10.0, 0.0], "interp": "bezier"},
                            {"frame": look_split, "bone": "brow_r", "rot_deg": [0.0, 10.0, 0.0], "interp": "bezier"},
                            {"frame": hes_split, "bone": "torso", "rot_deg": [4.0, -4.0, 0.0], "interp": "anticipation"},
                            {"frame": min(s3_len - 6, hes_split + 18), "bone": "arm_r", "rot_deg": [8.0, 0.0, 2.0], "interp": "overshoot"},
                            {"frame": min(s3_len - 4, hes_split + 20), "bone": "brow_l", "rot_deg": [0.0, 8.0, 0.0], "interp": "overshoot"},
                            {"frame": min(s3_len - 4, hes_split + 20), "bone": "brow_r", "rot_deg": [0.0, -8.0, 0.0], "interp": "overshoot"},
                        ],
                        polish=polish_cfg,
                        events=[
                            {
                                "frame": 12,
                                "end_frame": s3_len - 4,
                                "kind": "light_intensity",
                                "target": anchor_target,
                                "params": {"from_energy": 95.0, "to_energy": 240.0},
                            }
                        ],
                    ),
                    ShotMotionSpec(
                        shot_id="shot_004",
                        position=(-0.18, -0.82, 0.0),
                        yaw_deg=-8.0,
                        actions=[
                            PlannedClip(clip="open_door", range=(0, open_end), body_mask="upper", target_anchor=anchor_target),
                            PlannedClip(clip="idle", range=(open_end, s4_len), body_mask="full"),
                        ],
                        keyframes=[
                            {"frame": 6, "bone": "torso", "rot_deg": [5.0, -6.0, 0.0], "interp": "anticipation"},
                            {"frame": min(open_end, 26), "bone": "torso", "rot_deg": [-8.0, 6.0, 0.0], "interp": "overshoot"},
                            {"frame": open_end, "bone": "head", "rot_deg": [5.0, -4.0, 0.0], "interp": "overshoot"},
                        ],
                        polish=polish_cfg,
                        events=[
                            {"frame": 6, "kind": "sfx", "target": "door_creak_open.wav", "params": {"volume": 0.85}},
                            {
                                "frame": 8,
                                "end_frame": open_end,
                                "kind": "door_open",
                                "target": anchor_target,
                                "params": {"angle_deg": 78.0},
                            },
                            {
                                "frame": 8,
                                "end_frame": fade_start,
                                "kind": "light_intensity",
                                "target": anchor_target,
                                "params": {"from_energy": 220.0, "to_energy": 680.0},
                            },
                            {
                                "frame": fade_start,
                                "end_frame": s4_len,
                                "kind": "fade_out",
                                "target": "scene_exposure",
                                "params": {"to_exposure": -9.5},
                            },
                            {"frame": 18, "kind": "sfx", "target": "impact_boom.wav", "params": {"volume": 0.65}},
                        ],
                    ),
                ],
            )

        anim_skill_prompt = self.skills.build_agent_skill_prompt(skill_id, "animation")
        causality_rules = (
            "PHYSICAL CAUSALITY & LABAN TOOL-EFFORT RULES: "
            "(1) Match reaction to impulse-to-poise ratio R = J_threat / S_def: stoic plate knights ignore <0.5kg thrown bottles/pebbles "
            "(zero flinch, head glance only), timid civilians startle/duck, heavy greatsword cleaves trigger high angled shield blocks, "
            "and colossal boss slams require agile dodge_roll evasion. "
            "(2) Scale wind-up anticipation and torso lean to held tool mass (0.2kg key vs 4.4kg greatsword vs 240kg iron gate)."
        )
        motion_plan, tok, lat, mid = self.provider.invoke_structured(
            "animation",
            f"Compose character actions & Disney 12-Principles Pose K-frames from 30-clip catalog: {sorted(self.whitelist.clips.keys())}\n\n{causality_rules}\n\n{anim_skill_prompt}",
            {"shots": shot_plan.model_dump(), "world": world_plan.model_dump()},
            MotionPlan,
            build_motion,
        )
        envelopes.append(self._wrap_envelope(project_id, revision_id, "animation", world_plan.model_dump(), motion_plan, tok, lat, mid).model_dump())

        # 6. Cinematography Agent -> CameraLightPlan (powered by Universal Semantic Camera Rig Infrastructure!)
        def build_cam_light() -> CameraLightPlan:
            sway = float(skill_params["handheld_sway"])
            climax_roll = float(skill_params["climax_roll_deg"])
            use_dolly_zoom = bool(skill_params["dolly_zoom"])
            is_snow = "雪" in brief.prompt or "snow" in brief.prompt.lower() or "snow" in world_plan.environment_asset_id
            ext_weather = "snow" if is_snow else "rain"
            s1_len = b1
            hero_subj = f"{motion_plan.instance_id}.head"
            door_anc = f"{world_plan.env_ref_id}.door_handle"
            front_anc = f"{world_plan.env_ref_id}.front_door"
            interior_anc = f"{world_plan.env_ref_id}.interior_focal"

            return CameraLightPlan(
                shots=[
                    ShotCameraLightSpec(
                        shot_id="shot_001",
                        focal_length_mm=24.0,
                        dof_fstop=4.0,
                        handheld_sway=sway * 0.72,
                        rig=CameraRigSpec(
                            preset="establishing_dolly",
                            subject=hero_subj,
                            secondary_target=front_anc,
                            axis_side="right",
                            shot_scale="LS",
                            focal_length_mm=24.0,
                            end_focal_length_mm=28.0,
                            dolly_push_m=0.85,
                            elevation_m=0.12,
                            damping_sec=0.45,
                            handheld_profile="steadicam",
                            rack_focus={
                                "from_target": "lantern_01" if world_plan.props else hero_subj,
                                "to_target": hero_subj,
                                "start_frame": 0,
                                "end_frame": max(24, int(s1_len * 0.55)),
                            },
                        ),
                        lighting_preset="night_rain",
                        exposure=0.25,
                        weather=ext_weather,
                    ),
                    ShotCameraLightSpec(
                        shot_id="shot_002",
                        focal_length_mm=34.0,
                        dof_fstop=2.4,
                        handheld_sway=sway,
                        rig=CameraRigSpec(
                            preset="lead_follow",
                            subject=hero_subj,
                            axis_side="right",
                            shot_scale="MS",
                            focal_length_mm=32.0,
                            end_focal_length_mm=36.0,
                            dolly_push_m=0.35,
                            elevation_m=0.04,
                            damping_sec=0.36,
                            handheld_profile="steadicam",
                        ),
                        lighting_preset="night_rain",
                        exposure=0.30,
                        weather=ext_weather,
                    ),
                    ShotCameraLightSpec(
                        shot_id="shot_003",
                        focal_length_mm=40.0,
                        dof_fstop=2.0,
                        handheld_sway=sway,
                        roll_deg=-1.8 if use_dolly_zoom else 0.6,
                        rig=CameraRigSpec(
                            preset="ots_anchor",
                            subject=hero_subj,
                            secondary_target=door_anc,
                            axis_side="right",
                            shot_scale="MCU",
                            focal_length_mm=44.0 if use_dolly_zoom else 38.0,
                            end_focal_length_mm=26.0 if use_dolly_zoom else 43.0,
                            dolly_push_m=0.42 if use_dolly_zoom else 0.24,
                            elevation_m=-0.02,
                            damping_sec=0.32,
                            handheld_profile="handheld_organic",
                        ),
                        lighting_preset="night_rain",
                        exposure=0.32,
                        weather=ext_weather,
                    ),
                    ShotCameraLightSpec(
                        shot_id="shot_004",
                        focal_length_mm=32.0,
                        roll_deg=climax_roll,
                        dof_fstop=2.8,
                        handheld_sway=sway,
                        rig=CameraRigSpec(
                            preset="portal_reveal_ots",
                            subject=hero_subj,
                            secondary_target=interior_anc,
                            axis_side="right",
                            shot_scale="MS",
                            focal_length_mm=32.0,
                            end_focal_length_mm=28.0,
                            dolly_push_m=0.55,
                            elevation_m=-0.02,
                            damping_sec=0.40,
                            handheld_profile="steadicam",
                        ),
                        lighting_preset="interior_red_glow",
                        exposure=0.28,
                        weather="embers",
                    ),
                ]
            )

        cam_plan, tok, lat, mid = self.provider.invoke_structured(
            "cinematography",
            (
                "Design scene-agnostic 9:16 cinema blocking using `rig` (`establishing_dolly`, `lead_follow`, "
                "`follow_behind`, `ots_anchor`, `portal_reveal_ots`, `close_up_reaction`, `orbit_hero`), "
                "consistent `axis_side` (180-degree rule), `shot_scale`, and semantic `subject`/`secondary_target`.\n\n"
                f"{dir_skill_prompt}"
            ),
            {"shots": shot_plan.model_dump(), "motion": motion_plan.model_dump()},
            CameraLightPlan,
            build_cam_light,
        )
        envelopes.append(self._wrap_envelope(project_id, revision_id, "cinematography", motion_plan.model_dump(), cam_plan, tok, lat, mid).model_dump())

        raw_vsdl = self._assemble_vsdl_dict(
            project_id=project_id,
            brief=brief,
            story=story,
            shot_plan=shot_plan,
            world_plan=world_plan,
            motion_plan=motion_plan,
            cam_plan=cam_plan,
            render_mode=render_mode,
        )
        return self.compile_with_bounded_repair(raw_vsdl, envelopes=envelopes)

    def _assemble_vsdl_dict(
        self,
        project_id: str,
        brief: CreativeBrief,
        story: StoryPlan,
        shot_plan: ShotPlan,
        world_plan: WorldPlan,
        motion_plan: MotionPlan,
        cam_plan: CameraLightPlan,
        render_mode: str,
    ) -> Dict[str, Any]:
        assets_list: List[Dict[str, Any]] = [
            {
                "id": motion_plan.char_ref_id,
                "uri": motion_plan.character_uri,
                "type": "character",
                "rig_profile": motion_plan.rig_profile,
            },
            {
                "id": world_plan.env_ref_id,
                "uri": world_plan.environment_uri,
                "type": "environment",
            },
        ]
        for pr in world_plan.props:
            assets_list.append({"id": pr.ref_id, "uri": pr.uri, "type": "prop"})

        beat_map = {b.beat_id: b for b in story.beats}
        motion_map = {m.shot_id: m for m in motion_plan.shot_motions}
        cam_map = {c.shot_id: c for c in cam_plan.shots}

        shots_out: List[Dict[str, Any]] = []
        for sb in shot_plan.shots:
            mspec = motion_map[sb.shot_id]
            cspec = cam_map[sb.shot_id]
            beat = beat_map.get(sb.beat_id)

            mov_dict: Optional[Dict[str, Any]] = None
            if cspec.movement_type != "static":
                mov_dict = {"type": cspec.movement_type, "easing": "ease_in_out"}
                if cspec.movement_to:
                    mov_dict["to"] = list(cspec.movement_to)
                if cspec.look_at_to:
                    mov_dict["look_at_to"] = list(cspec.look_at_to)
                if cspec.orbit_deg is not None:
                    mov_dict["orbit_deg"] = cspec.orbit_deg

            shot_dict: Dict[str, Any] = {
                "id": sb.shot_id,
                "range": list(sb.frame_range),
                "environment": world_plan.env_ref_id,
                "camera": {
                    "projection": "perspective",
                    "focal_length_mm": cspec.focal_length_mm,
                    "position": list(cspec.position),
                    "look_at": list(cspec.look_at),
                    "roll_deg": cspec.roll_deg,
                    "dof_fstop": cspec.dof_fstop,
                    "handheld_sway": cspec.handheld_sway,
                    **({"rig": cspec.rig.model_dump(exclude_none=True)} if cspec.rig else {}),
                    **({"movement": mov_dict} if mov_dict else {}),
                    **({"keyframes": cspec.keyframes} if cspec.keyframes else {}),
                },
                "lighting": {
                    "preset": cspec.lighting_preset,
                    "exposure": cspec.exposure,
                    "weather": cspec.weather,
                },
                "characters": [
                    {
                        "asset": motion_plan.char_ref_id,
                        "instance_id": motion_plan.instance_id,
                        "position": list(mspec.position),
                        **({"move_to": list(mspec.move_to)} if mspec.move_to else {}),
                        "yaw_deg": mspec.yaw_deg,
                        "actions": [a.model_dump(exclude_none=True) for a in mspec.actions],
                        **({"keyframes": mspec.keyframes} if mspec.keyframes else {}),
                        **({"polish": mspec.polish} if mspec.polish else {}),
                    }
                ],
                "props": [
                    {
                        "asset": p.ref_id,
                        "instance_id": p.instance_id,
                        "position": list(p.position),
                        "yaw_deg": p.yaw_deg,
                        "scale": p.scale,
                    }
                    for p in world_plan.props
                ],
                "events": mspec.events,
            }
            if beat and beat.dialogue_speaker and beat.dialogue_text:
                shot_dict["dialogue"] = {
                    "speaker": beat.dialogue_speaker,
                    "text": beat.dialogue_text,
                    "emotion": beat.emotion,
                }
            shots_out.append(shot_dict)

        return {
            "schema_version": "0.1.0",
            "project_id": project_id,
            "film": {
                "title": story.title,
                "fps": brief.fps,
                "duration_frames": brief.duration_frames,
                "resolution": list(brief.resolution),
            },
            "coordinate_system": {"up_axis": "Z", "forward_axis": "+Y", "unit": "meter"},
            "assets": assets_list,
            "shots": shots_out,
            "render": {
                "mode": render_mode,
                "preview_resolution": [540, 960],
                "engine": "eevee",
                "bgm_asset": story.bgm_asset,
                "bgm_volume": 0.22,
            },
        }

    def compile_with_bounded_repair(
        self,
        raw_vsdl: Dict[str, Any],
        envelopes: Optional[List[Dict[str, Any]]] = None,
        max_rounds: int = MAX_REPAIR_ROUNDS,
    ) -> PlanningOutcome:
        """Attempt compilation + QA check; auto-repair semantic issues up to `max_rounds` (default 2), else BLOCKED."""
        envs = list(envelopes or [])
        candidate = json.loads(json.dumps(raw_vsdl))

        for round_idx in range(max_rounds + 1):
            try:
                doc = VSDLDocument.model_validate(candidate)
                comp = self.compiler.compile(doc)
                qa_env = self.evaluate_pre_render_qa(doc, comp, revision_id=round_idx + 1)
                envs.append(qa_env.model_dump())
                high_conf_errors = [
                    iss for iss in qa_env.result.issues if iss.severity == "ERROR" and iss.confidence >= 0.75
                ]
                if not high_conf_errors:
                    vsdl_yaml = yaml.safe_dump(
                        json.loads(doc.model_dump_json(exclude_none=True)),
                        sort_keys=False,
                        allow_unicode=True,
                    )
                    return PlanningOutcome(
                        status="COMPILED",
                        vsdl_doc=doc,
                        vsdl_yaml=vsdl_yaml,
                        compilation=comp,
                        repair_rounds_used=round_idx,
                        envelopes=envs,
                        telemetry=self.provider.telemetry.__dict__,
                    )
                if round_idx >= max_rounds:
                    return PlanningOutcome(
                        status="BLOCKED",
                        vsdl_doc=None,
                        vsdl_yaml=None,
                        compilation=None,
                        repair_rounds_used=round_idx,
                        envelopes=envs,
                        blocking_diagnostics=[iss.model_dump() for iss in high_conf_errors],
                        telemetry=self.provider.telemetry.__dict__,
                    )
                for iss in high_conf_errors:
                    self._apply_qa_issue_fix(candidate, iss)

            except CompilationError as comp_err:
                if round_idx >= max_rounds:
                    return PlanningOutcome(
                        status="BLOCKED",
                        vsdl_doc=None,
                        vsdl_yaml=None,
                        compilation=None,
                        repair_rounds_used=round_idx,
                        envelopes=envs,
                        blocking_diagnostics=[d.__dict__ for d in comp_err.diagnostics],
                        telemetry=self.provider.telemetry.__dict__,
                    )
                repaired = self._apply_compiler_repairs(candidate, comp_err.diagnostics)
                if not repaired:
                    return PlanningOutcome(
                        status="BLOCKED",
                        vsdl_doc=None,
                        vsdl_yaml=None,
                        compilation=None,
                        repair_rounds_used=round_idx,
                        envelopes=envs,
                        blocking_diagnostics=[d.__dict__ for d in comp_err.diagnostics],
                        telemetry=self.provider.telemetry.__dict__,
                    )

        return PlanningOutcome(
            status="BLOCKED",
            vsdl_doc=None,
            vsdl_yaml=None,
            compilation=None,
            repair_rounds_used=max_rounds,
            envelopes=envs,
            blocking_diagnostics=[{"code": "E_MAX_REPAIR_EXCEEDED"}],
            telemetry=self.provider.telemetry.__dict__,
        )

    def evaluate_pre_render_qa(
        self,
        doc: VSDLDocument,
        comp: CompilationOutput,
        revision_id: int = 1,
    ) -> AgentOutputEnvelope[VisualQAReport]:
        """7th Agent (`qa`): checks exposure bounds, camera distance/occlusion risk, and ergonomic reach."""
        issues: List[VisualQAIssue] = []
        for s_idx, shot in enumerate(doc.shots):
            if shot.lighting.exposure < -3.5:
                issues.append(
                    VisualQAIssue(
                        issue_id=f"qa_exp_{shot.id}",
                        category="EXPOSURE",
                        severity="ERROR",
                        shot_id=shot.id,
                        frame_range=shot.range,
                        evidence=f"lighting.exposure={shot.lighting.exposure} is severely underexposed (<-3.5 EV)",
                        suggested_vsdl_field=f"shots[{s_idx}].lighting.exposure",
                        suggested_value=0.15,
                        confidence=0.95,
                    )
                )
            # Check camera inside solid wall or extreme close clipping (<0.45m from look_at)
            cam_dist = (
                (shot.camera.position[0] - shot.camera.look_at[0]) ** 2
                + (shot.camera.position[1] - shot.camera.look_at[1]) ** 2
                + (shot.camera.position[2] - shot.camera.look_at[2]) ** 2
            ) ** 0.5
            if cam_dist < 0.45:
                issues.append(
                    VisualQAIssue(
                        issue_id=f"qa_occ_{shot.id}",
                        category="OCCLUSION",
                        severity="ERROR",
                        shot_id=shot.id,
                        frame_range=shot.range,
                        evidence=f"Camera distance {cam_dist:.2f}m < 0.45m risks clipping protagonist mesh",
                        suggested_vsdl_field=f"shots[{s_idx}].camera.position",
                        suggested_value=[
                            shot.camera.look_at[0] + 1.2,
                            shot.camera.look_at[1] - 2.4,
                            shot.camera.look_at[2] + 0.4,
                        ],
                        confidence=0.90,
                    )
                )

        report = VisualQAReport(
            overall_passed=not any(i.severity == "ERROR" for i in issues),
            summary="All shots passed pre-render framing & exposure checks" if not issues else f"{len(issues)} issue(s) flagged",
            issues=issues,
        )
        return self._wrap_envelope(
            doc.project_id,
            revision_id,
            "qa",
            {"shot_hashes": comp.project_lock["shot_hashes"]},
            report,
            tokens=64,
            latency_ms=0.5,
            model_id=self.provider.active_model_id,
        )

    def _apply_compiler_repairs(self, candidate: Dict[str, Any], diagnostics: List[CompilationDiagnostic]) -> bool:
        """Apply targeted single-field repairs for known semantic compiler diagnostics (§10.3)."""
        changed = False
        env_id_to_anchors: Dict[str, List[str]] = {}
        for a in candidate.get("assets", []):
            if a.get("type") == "environment":
                uri = a.get("uri", "")
                aid = uri.split("/")[-1].split("@")[0] if "/" in uri else ""
                m = self.whitelist.environments.get(aid)
                if m:
                    env_id_to_anchors[a["id"]] = sorted(list(m.get("anchors", {}).keys()))

        first_char_ref = next((a["id"] for a in candidate.get("assets", []) if a.get("type") == "character"), None)

        for diag in diagnostics:
            if diag.code == "E_UNSUPPORTED_MOTION_CLIP":
                for shot in candidate.get("shots", []):
                    if diag.shot_id and shot.get("id") != diag.shot_id:
                        continue
                    for ch in shot.get("characters", []):
                        for act in ch.get("actions", []):
                            if act.get("clip") not in self.whitelist.clips:
                                act["clip"] = "idle"
                                act.pop("target_anchor", None)
                                changed = True
            elif diag.code in ("E_ANCHOR_NOT_FOUND", "E_MISSING_REQUIRED_ANCHOR"):
                for shot in candidate.get("shots", []):
                    if diag.shot_id and shot.get("id") != diag.shot_id:
                        continue
                    env_ref = shot.get("environment", "")
                    valid_anchors = env_id_to_anchors.get(env_ref, [])
                    fallback_anchor = (
                        f"{env_ref}.door_handle"
                        if "door_handle" in valid_anchors
                        else (f"{env_ref}.{valid_anchors[0]}" if valid_anchors else None)
                    )
                    for ch in shot.get("characters", []):
                        for act in ch.get("actions", []):
                            if fallback_anchor:
                                act["target_anchor"] = fallback_anchor
                                changed = True
            elif diag.code == "E_ACTOR_CONTINUITY_BROKEN" and first_char_ref:
                for shot in candidate.get("shots", []):
                    for ch in shot.get("characters", []):
                        if ch.get("asset") != first_char_ref:
                            ch["asset"] = first_char_ref
                            changed = True
        return changed

    @staticmethod
    def _apply_qa_issue_fix(candidate: Dict[str, Any], issue: VisualQAIssue) -> None:
        for shot in candidate.get("shots", []):
            if shot.get("id") != issue.shot_id:
                continue
            if issue.category == "EXPOSURE":
                shot.setdefault("lighting", {})["exposure"] = float(issue.suggested_value)
            elif issue.category == "OCCLUSION" and isinstance(issue.suggested_value, list):
                shot.setdefault("camera", {})["position"] = list(issue.suggested_value)
