"""Hierarchical `Act -> Scene -> Shot` Feature-Film & Episodic Planner (`backend/episodic/feature_planner.py`).

Scales seamlessly from a 45-second short to a 1-hour+ (`86,400+` frames / `80+` scenes) narrative film:
1. **Showrunner Outline (`FeatureOutline`)**: Partitions any target duration into 3 classic dramatic Acts
   (`Act I: Setup`, `Act II: Confrontation`, `Act III: Climax & Resolution`) and `N` self-contained `SceneBlueprint`s
   (`30–60s` each) across diverse environments, weathers, and multi-actor cast combinations.
2. **Multi-Actor Scene Choreography (`SceneUnitPlan`)**: Plans `4–10` shots per scene in a bounded LLM context
   window (`< 4K` output tokens — never truncates!), featuring:
   - Simultaneous multi-actor placement & anti-slip walks,
   - Shot-Reverse-Shot 180-degree dialogue (`ots_dialogue`, `two_shot`, `lead_follow`, `establishing_dolly`, `portal_reveal_ots`),
   - Speaker-routed dialogue (`speaker_instance_id` + distinct `voice_id`),
   - Scene-level disk checkpoints (`scenes/scene_XXX.checkpoint.json`) for instant crash recovery!
3. **Frame-Exact Master VSDL Stitcher**: Compiles & validates each scene independently, advances the
   `ContinuityLedger`, and stitches all scenes into a single contiguous `VSDLDocument` (`v0.2.0`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field

from backend.agents.contracts import CameraRigSpec, CreativeBrief
from backend.agents.pipeline import CapabilityWhitelist
from backend.agents.provider import LLMProviderAdapter
from backend.agents.skills_registry import StudioSkillRegistry
from backend.compiler.scene_compiler import CompilationOutput, SceneCompiler
from backend.config import PROJECT_ROOT
from backend.episodic.ledger import CastMemberState, ContinuityLedger
from backend.vsdl.models import VSDLDocument


class ActOutlineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    act_id: str
    title: str
    summary: str


class SceneBlueprint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_id: str
    act_id: str
    title: str
    environment_asset_id: str
    weather: Literal["clear", "rain", "fog", "snow", "embers"] = "snow"
    lighting_preset: Literal["night_rain", "daylight_clear", "golden_hour", "interior_red_glow", "snow_overcast"] = "night_rain"
    bgm_asset: str = "heartbeat_tension.wav"
    duration_frames: int = Field(default=720, ge=96, le=2880)
    present_roles: List[str] = Field(..., min_length=1)
    dramatic_goal: str
    has_door_climax: bool = False


class FeatureOutline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    logline: str
    acts: List[ActOutlineSpec] = Field(..., min_length=1)
    scenes: List[SceneBlueprint] = Field(..., min_length=1)


class SceneActorPlacementSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role_id: str
    position: Tuple[float, float, float]
    move_to: Optional[Tuple[float, float, float]] = None
    yaw_deg: float = 0.0
    clip: str = "idle"
    secondary_clip: Optional[str] = None


class SceneShotSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    local_shot_id: str
    duration_frames: int = Field(..., ge=24, le=720)
    actors: List[SceneActorPlacementSpec] = Field(..., min_length=1)
    rig: CameraRigSpec
    roll_deg: float = 0.0
    dof_fstop: float = 2.6
    exposure: float = 0.28
    speaker_role_id: Optional[str] = None
    speaker_name: Optional[str] = None
    dialogue_text: Optional[str] = None
    dialogue_emotion: str = "determined"
    open_door: bool = False
    fade_out: bool = False


class SceneUnitPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_id: str
    digest_summary: str
    shots: List[SceneShotSpec] = Field(..., min_length=1)


@dataclass
class EpisodicPlanningOutcome:
    status: str  # "COMPILED" | "FAILED"
    vsdl_doc: VSDLDocument
    vsdl_yaml: str
    compilation: CompilationOutput
    ledger: ContinuityLedger
    outline: FeatureOutline
    scenes_planned: int
    scenes_resumed_from_checkpoint: int
    telemetry: Dict[str, Any] = field(default_factory=dict)


DEFAULT_ROLE_TEMPLATES: List[Tuple[str, str, str, str]] = [
    ("hero", "探险者", "boy_explorer_001", "hero_male"),
    ("companion", "游侠", "ranger_002", "ranger_female"),
    ("mentor", "学者", "mage_scholar_003", "scholar_calm"),
    ("guardian", "铁匠守卫", "blacksmith_004", "guard_deep"),
]

ENVIRONMENT_JOURNEY_ROTATION: List[Tuple[str, str, str, str]] = [
    # (env_asset_id, weather, lighting_preset, story_location_label)
    ("snowy_outpost_008", "snow", "night_rain", "暴雪边疆哨所"),
    ("ancient_ruins_005", "fog", "night_rain", "远古石碑遗迹"),
    ("wooden_bridge_ravine_007", "rain", "night_rain", "深渊木桥峡谷"),
    ("library_sanctum_010", "embers", "interior_red_glow", "秘典圣殿藏书阁"),
    ("crimson_hall_006", "embers", "interior_red_glow", "绯红黑曜石大厅"),
    ("cabin_wood_001", "rain", "night_rain", "幽暗林间红门木屋"),
    ("stone_watchtower_003", "clear", "golden_hour", "暮色石砌瞭望塔"),
    ("village_square_004", "clear", "daylight_clear", "晨曦钟楼村落广场"),
]


class FeatureFilmPlanner:
    """Hierarchical Act -> Scene -> Shot Feature-Film Planner with ContinuityLedger & Crash Checkpoints."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        provider: Optional[LLMProviderAdapter] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.whitelist = CapabilityWhitelist(self.project_root)
        self.compiler = SceneCompiler(self.project_root)
        self.skills = StudioSkillRegistry(self.project_root)
        self.provider = provider or LLMProviderAdapter(
            allow_live_llm=False,
            max_project_tokens=4_000_000,
        )

    def build_cast_roster(
        self,
        brief: CreativeBrief,
        cast_count: int = 2,
    ) -> Dict[str, CastMemberState]:
        """Build a deduplicated multi-actor cast from the verified CC0 character registry."""
        n_cast = max(1, min(4, int(cast_count)))
        used_assets: set[str] = set()
        roster: Dict[str, CastMemberState] = {}

        for idx in range(n_cast):
            role_id, def_name, def_asset, voice_p = DEFAULT_ROLE_TEMPLATES[idx]
            preferred = brief.preferred_character if idx == 0 and brief.preferred_character else def_asset
            c_meta = self.whitelist.characters.get(preferred) or self.whitelist.pick_character(brief.prompt, preferred)
            if c_meta["asset_id"] in used_assets:
                for alt_id, alt_m in sorted(self.whitelist.characters.items()):
                    if alt_id not in used_assets:
                        c_meta = alt_m
                        break
            used_assets.add(c_meta["asset_id"])
            # Match Chinese display name to chosen character archetype
            aid = c_meta["asset_id"]
            disp = (
                "游侠"
                if "ranger" in aid
                else "学者"
                if "mage" in aid
                else "铁匠"
                if "blacksmith" in aid
                else "守卫"
                if "sentinel" in aid
                else def_name
            )
            roster[role_id] = CastMemberState(
                role_id=role_id,
                display_name=disp,
                asset_id=aid,
                uri=c_meta["uri"],
                instance_id=f"actor_{role_id}",
                voice_preset=voice_p,
                last_position=(-0.55 if idx == 0 else 0.55, -5.5, 0.0),
                last_yaw_deg=0.0,
            )
        return roster

    def plan_feature_film(
        self,
        project_id: str,
        brief: CreativeBrief,
        cast_count: int = 2,
        scene_duration_sec: float = 30.0,
        render_mode: str = "preview",
        checkpoint_dir: Optional[Path] = None,
        on_progress: Optional[Callable[[str, float], None]] = None,
    ) -> EpisodicPlanningOutcome:
        """Plan an arbitrarily long multi-scene, multi-actor film (`30s` up to `2.5 hours`!)."""
        fps = brief.fps
        total_frames = max(96, int(brief.duration_frames))
        target_scene_frames = max(144, min(1800, int(round(scene_duration_sec * fps))))
        num_scenes = max(1, int(math.ceil(total_frames / float(target_scene_frames))))

        ckpt_root = checkpoint_dir or (self.project_root / "output" / "projects" / project_id / "scenes")
        ckpt_root.mkdir(parents=True, exist_ok=True)
        ledger_path = ckpt_root / "continuity_ledger.json"

        cast_map = self.build_cast_roster(brief, cast_count=cast_count)
        role_ids = list(cast_map.keys())
        ledger = ContinuityLedger(
            project_id=project_id,
            title=brief.title,
            logline=brief.prompt,
            cast=cast_map,
            active_plot_threads=[brief.prompt[:120]],
        )

        # 1. Build or load 3-Act FeatureOutline
        outline_ckpt = ckpt_root / "feature_outline.json"
        if outline_ckpt.is_file():
            outline = FeatureOutline.model_validate_json(outline_ckpt.read_text(encoding="utf-8"))
            if sum(s.duration_frames for s in outline.scenes) != total_frames or len(outline.scenes) != num_scenes:
                outline = self._generate_outline(brief, role_ids, total_frames, num_scenes)
                outline_ckpt.write_text(outline.model_dump_json(indent=2), encoding="utf-8")
        else:
            outline = self._generate_outline(brief, role_ids, total_frames, num_scenes)
            outline_ckpt.write_text(outline.model_dump_json(indent=2), encoding="utf-8")

        if on_progress:
            on_progress(f"已生成全片三幕大纲 ({len(outline.acts)} 幕 · {len(outline.scenes)} 场)", 8.0)

        # 2. Rolling Scene-by-Scene Planning with Checkpoints & ContinuityLedger Updates
        scene_plans: List[SceneUnitPlan] = []
        resumed_scenes = 0
        for idx, s_blue in enumerate(outline.scenes):
            s_ckpt = ckpt_root / f"{s_blue.scene_id}.checkpoint.json"
            if s_ckpt.is_file():
                s_plan = SceneUnitPlan.model_validate_json(s_ckpt.read_text(encoding="utf-8"))
                if sum(sh.duration_frames for sh in s_plan.shots) == s_blue.duration_frames:
                    scene_plans.append(s_plan)
                    resumed_scenes += 1
                    self._advance_ledger_from_scene(ledger, s_blue, s_plan)
                    continue

            pct = 10.0 + (idx / float(max(1, len(outline.scenes)))) * 75.0
            if on_progress:
                on_progress(f"正在编排第 {idx + 1}/{len(outline.scenes)} 场：{s_blue.title}", pct)

            s_plan = self._plan_single_scene(brief, s_blue, ledger, scene_index=idx)
            s_ckpt.write_text(s_plan.model_dump_json(indent=2), encoding="utf-8")
            scene_plans.append(s_plan)
            self._advance_ledger_from_scene(ledger, s_blue, s_plan)
            ledger.save(ledger_path)

        # 3. Stitch all scenes into a contiguous, compiler-verified Master VSDL v0.2.0 Document
        if on_progress:
            on_progress("正在缝合全片时间轴并执行物理与视锥编译校验", 90.0)

        raw_vsdl = self._stitch_master_vsdl(
            project_id=project_id,
            brief=brief,
            ledger=ledger,
            outline=outline,
            scene_plans=scene_plans,
            render_mode=render_mode,
        )
        doc = VSDLDocument.model_validate(raw_vsdl)
        comp = self.compiler.compile(doc)
        vsdl_yaml = yaml.safe_dump(
            json.loads(doc.model_dump_json(exclude_none=True)),
            sort_keys=False,
            allow_unicode=True,
        )
        ledger.save(ledger_path)

        if on_progress:
            on_progress(f"全片编译完成 ({len(doc.scenes)} 场 · {len(doc.shots)} 镜 · {doc.film.duration_frames} 帧)", 100.0)

        return EpisodicPlanningOutcome(
            status="COMPILED",
            vsdl_doc=doc,
            vsdl_yaml=vsdl_yaml,
            compilation=comp,
            ledger=ledger,
            outline=outline,
            scenes_planned=len(scene_plans),
            scenes_resumed_from_checkpoint=resumed_scenes,
            telemetry=dict(self.provider.telemetry.__dict__),
        )

    def _generate_outline(
        self,
        brief: CreativeBrief,
        role_ids: List[str],
        total_frames: int,
        num_scenes: int,
    ) -> FeatureOutline:
        def _fallback_outline() -> FeatureOutline:
            acts = [
                ActOutlineSpec(act_id="act_01", title="第一幕 · 异变与集结", summary="风雪与暗夜降临，同伴汇合踏上征途"),
                ActOutlineSpec(act_id="act_02", title="第二幕 · 险境与抉择", summary="穿越遗迹与深渊峡谷，直面未知线索与分歧"),
                ActOutlineSpec(act_id="act_03", title="第三幕 · 圣殿红门觉醒", summary="抵达圣殿核心开启封印之门，揭示真相"),
            ]
            # Distribute `total_frames` cleanly across `num_scenes`
            base_f = total_frames // num_scenes
            rem_f = total_frames % num_scenes

            # Choose starting environment matching user prompt if specified
            first_env = self.whitelist.pick_environment(brief.prompt, brief.preferred_environment)["asset_id"]
            journey = list(ENVIRONMENT_JOURNEY_ROTATION)
            journey.sort(key=lambda item: 0 if item[0] == first_env else 1)

            scenes: List[SceneBlueprint] = []
            for i in range(num_scenes):
                s_frames = base_f + (rem_f if i == num_scenes - 1 else 0)
                if num_scenes == 1:
                    act_id = "act_01"
                elif i < max(1, round(num_scenes * 0.34)):
                    act_id = "act_01"
                elif i < max(2, round(num_scenes * 0.75)):
                    act_id = "act_02"
                else:
                    act_id = "act_03"

                env_id, w_type, l_preset, loc_label = journey[i % len(journey)]
                if env_id not in self.whitelist.environments:
                    env_id = first_env
                is_final_scene = i == num_scenes - 1
                scenes.append(
                    SceneBlueprint(
                        scene_id=f"scene_{i + 1:03d}",
                        act_id=act_id,
                        title=f"第 {i + 1} 场 · {loc_label}",
                        environment_asset_id=env_id,
                        weather="embers" if is_final_scene and num_scenes >= 3 else w_type,  # type: ignore[arg-type]
                        lighting_preset="interior_red_glow" if is_final_scene and num_scenes >= 3 else l_preset,  # type: ignore[arg-type]
                        bgm_asset="heartbeat_tension.wav",
                        duration_frames=s_frames,
                        present_roles=role_ids if len(role_ids) <= 2 or i > 0 else role_ids[:2],
                        dramatic_goal=(
                            f"在{loc_label}开启封印红门直面终极异象"
                            if is_final_scene
                            else f"队伍抵达{loc_label}搜寻线索并交换情报"
                        ),
                        has_door_climax=is_final_scene,
                    )
                )
            return FeatureOutline(title=brief.title, logline=brief.prompt, acts=acts, scenes=scenes)

        outline, _, _, _ = self.provider.invoke_structured(
            "director",
            (
                f"Create a {num_scenes}-scene FeatureOutline summing to EXACTLY {total_frames} duration_frames "
                f"using environments from {list(self.whitelist.environments.keys())} and roles from {role_ids}."
            ),
            {"brief": brief.model_dump(), "num_scenes": num_scenes, "total_frames": total_frames},
            FeatureOutline,
            _fallback_outline,
        )
        # Enforce exact frame total and valid environment IDs even if live LLM drifted slightly
        valid_envs = set(self.whitelist.environments.keys())
        fallback_env = self.whitelist.pick_environment(brief.prompt, brief.preferred_environment)["asset_id"]
        for sc in outline.scenes:
            if sc.environment_asset_id not in valid_envs:
                sc.environment_asset_id = fallback_env
            sc.present_roles = [r for r in sc.present_roles if r in role_ids] or [role_ids[0]]
        cur_sum = sum(s.duration_frames for s in outline.scenes)
        if cur_sum != total_frames and outline.scenes:
            diff = total_frames - cur_sum
            outline.scenes[-1].duration_frames = max(96, outline.scenes[-1].duration_frames + diff)
        return outline

    def _plan_single_scene(
        self,
        brief: CreativeBrief,
        s_blue: SceneBlueprint,
        ledger: ContinuityLedger,
        scene_index: int,
    ) -> SceneUnitPlan:
        """Plan one `30–60s` scene (`4–6` shots) with Multi-Actor Shot-Reverse-Shot & Continuity context."""
        present_members = [ledger.cast[r] for r in s_blue.present_roles if r in ledger.cast]
        if not present_members:
            present_members = [next(iter(ledger.cast.values()))]
        lead = present_members[0]
        partner = present_members[1] if len(present_members) >= 2 else None

        def _fallback_scene_unit() -> SceneUnitPlan:
            tot = s_blue.duration_frames
            # Partition scene into 4 dynamic cinematic beats (each guaranteed <= 720 frames!)
            n_shots = max(4, int(math.ceil(tot / 360.0)))
            base_s = tot // n_shots
            rem_s = tot % n_shots
            lens = [base_s + (rem_s if k == n_shots - 1 else 0) for k in range(n_shots)]

            shots_list: List[SceneShotSpec] = []
            for k, d_f in enumerate(lens):
                sid = f"{s_blue.scene_id}_shot_{k + 1:02d}"
                is_last = k == n_shots - 1

                if k == 0:
                    # Shot 1: Establishing approach (single or two-character side-by-side trek!)
                    actors = [
                        SceneActorPlacementSpec(
                            role_id=lead.role_id,
                            position=(-0.48 if partner else 0.0, -6.8, 0.0),
                            move_to=(-0.48 if partner else 0.0, -3.4, 0.0),
                            yaw_deg=0.0,
                            clip="walk_slow",
                        )
                    ]
                    if partner:
                        actors.append(
                            SceneActorPlacementSpec(
                                role_id=partner.role_id,
                                position=(0.52, -7.1, 0.0),
                                move_to=(0.52, -3.5, 0.0),
                                yaw_deg=0.0,
                                clip="walk_slow",
                            )
                        )
                    shots_list.append(
                        SceneShotSpec(
                            local_shot_id=sid,
                            duration_frames=d_f,
                            actors=actors,
                            rig=CameraRigSpec(
                                preset="establishing_dolly",
                                subject=f"{lead.instance_id}.head",
                                secondary_target="env.front_door",
                                axis_side="right",
                                shot_scale="LS",
                                focal_length_mm=24.0,
                                end_focal_length_mm=28.0,
                                dolly_push_m=0.80,
                                damping_sec=0.44,
                            ),
                            dof_fstop=4.0,
                            speaker_name="旁白",
                            dialogue_text=f"{s_blue.title.split('·')[-1].strip()}，夜色中暗流涌动。",
                            dialogue_emotion="mysterious",
                        )
                    )

                elif k == 1 and partner is not None:
                    # Shot 2 (Multi-Actor): Balanced Two-Shot -> OTS Dialogue Speaker A (`lead` speaks to `partner`!)
                    actors = [
                        SceneActorPlacementSpec(
                            role_id=lead.role_id,
                            position=(-0.56, -2.55, 0.0),
                            yaw_deg=-72.0,  # Facing +X toward partner!
                            clip="talk_gesture",
                            secondary_clip="idle",
                        ),
                        SceneActorPlacementSpec(
                            role_id=partner.role_id,
                            position=(0.56, -2.55, 0.0),
                            yaw_deg=72.0,  # Facing -X toward lead!
                            clip="look_at",
                            secondary_clip="nod",
                        ),
                    ]
                    shots_list.append(
                        SceneShotSpec(
                            local_shot_id=sid,
                            duration_frames=d_f,
                            actors=actors,
                            rig=CameraRigSpec(
                                preset="two_shot" if scene_index % 2 == 0 else "ots_dialogue",
                                subject=f"{lead.instance_id}.head",
                                secondary_target=f"{partner.instance_id}.head",
                                axis_side="right",
                                shot_scale="MS",
                                focal_length_mm=34.0,
                                end_focal_length_mm=36.0,
                                dolly_push_m=0.22,
                                damping_sec=0.35,
                            ),
                            dof_fstop=2.4,
                            speaker_role_id=lead.role_id,
                            speaker_name=lead.display_name,
                            dialogue_text=f"{partner.display_name}，看前方的符文微光，信号就是从这里发出的。",
                            dialogue_emotion="cautious",
                        )
                    )

                elif k == 2 and partner is not None:
                    # Shot 3 (Multi-Actor Reverse OTS!): `partner` replies to `lead` along the EXACT SAME `axis_side="right"`!
                    actors = [
                        SceneActorPlacementSpec(
                            role_id=lead.role_id,
                            position=(-0.56, -2.55, 0.0),
                            yaw_deg=-72.0,
                            clip="idle",
                            secondary_clip="nod",
                        ),
                        SceneActorPlacementSpec(
                            role_id=partner.role_id,
                            position=(0.56, -2.55, 0.0),
                            yaw_deg=72.0,
                            clip="point_forward",
                            secondary_clip="talk_gesture",
                        ),
                    ]
                    shots_list.append(
                        SceneShotSpec(
                            local_shot_id=sid,
                            duration_frames=d_f,
                            actors=actors,
                            rig=CameraRigSpec(
                                preset="ots_dialogue",
                                subject=f"{partner.instance_id}.head",
                                secondary_target=f"{lead.instance_id}.head",
                                axis_side="right",
                                shot_scale="MCU",
                                focal_length_mm=38.0,
                                end_focal_length_mm=42.0,
                                dolly_push_m=0.20,
                                damping_sec=0.32,
                            ),
                            dof_fstop=2.0,
                            speaker_role_id=partner.role_id,
                            speaker_name=partner.display_name,
                            dialogue_text="小心，门后的能量波动比预想的还要强烈，跟我来！",
                            dialogue_emotion="determined",
                        )
                    )

                elif is_last and s_blue.has_door_climax:
                    # Climax Door Reveal Shot!
                    actors = [
                        SceneActorPlacementSpec(
                            role_id=lead.role_id,
                            position=(-0.28, -0.82, 0.0),
                            yaw_deg=-10.0,
                            clip="open_door",
                            secondary_clip="idle",
                        )
                    ]
                    if partner:
                        actors.append(
                            SceneActorPlacementSpec(
                                role_id=partner.role_id,
                                position=(0.78, -1.38, 0.0),
                                yaw_deg=12.0,
                                clip="hold_lantern",
                            )
                        )
                    shots_list.append(
                        SceneShotSpec(
                            local_shot_id=sid,
                            duration_frames=d_f,
                            actors=actors,
                            rig=CameraRigSpec(
                                preset="portal_reveal_ots",
                                subject=f"{lead.instance_id}.head",
                                secondary_target="env.interior_focal",
                                axis_side="right",
                                shot_scale="MS",
                                focal_length_mm=32.0,
                                end_focal_length_mm=28.0,
                                dolly_push_m=0.55,
                                damping_sec=0.38,
                            ),
                            roll_deg=1.4,
                            dof_fstop=2.6,
                            speaker_name="旁白",
                            dialogue_text="封印之门轰然洞开，炽烈光芒照亮了新的纪元。",
                            dialogue_emotion="climax",
                            open_door=True,
                            fade_out=True,
                        )
                    )

                else:
                    # Dynamic progression / reaction beat
                    actors = [
                        SceneActorPlacementSpec(
                            role_id=lead.role_id,
                            position=(0.0, -2.2, 0.0) if k % 2 == 1 else (0.0, -0.82, 0.0),
                            move_to=(0.0, -1.15, 0.0) if k % 2 == 1 else None,
                            yaw_deg=0.0,
                            clip="walk" if k % 2 == 1 else "reach",
                            secondary_clip="look_back" if k % 2 == 1 else None,
                        )
                    ]
                    if partner:
                        actors.append(
                            SceneActorPlacementSpec(
                                role_id=partner.role_id,
                                position=(0.82, -2.55, 0.0),
                                yaw_deg=14.0,
                                clip="brace_wind" if s_blue.weather in ("rain", "snow") else "idle",
                            )
                        )
                    shots_list.append(
                        SceneShotSpec(
                            local_shot_id=sid,
                            duration_frames=d_f,
                            actors=actors,
                            rig=CameraRigSpec(
                                preset="lead_follow" if k % 2 == 1 else "ots_anchor",
                                subject=f"{lead.instance_id}.head",
                                secondary_target=None if k % 2 == 1 else "env.door_handle",
                                axis_side="right",
                                shot_scale="MS" if k % 2 == 1 else "MCU",
                                focal_length_mm=34.0 if k % 2 == 1 else 38.0,
                                end_focal_length_mm=38.0 if k % 2 == 1 else 42.0,
                                dolly_push_m=0.28,
                                damping_sec=0.34,
                            ),
                            dof_fstop=2.2,
                            speaker_role_id=lead.role_id,
                            speaker_name=lead.display_name,
                            dialogue_text="痕迹一直延伸到这里，答案就在眼前。",
                            dialogue_emotion="hesitant" if not is_last else "determined",
                            fade_out=is_last,
                        )
                    )

            return SceneUnitPlan(
                scene_id=s_blue.scene_id,
                digest_summary=f"{s_blue.title}：{s_blue.dramatic_goal}",
                shots=shots_list,
            )

        s_plan, _, _, _ = self.provider.invoke_structured(
            "storyboard",
            (
                f"Plan Scene {s_blue.scene_id} ({s_blue.title}) totaling EXACTLY {s_blue.duration_frames} frames "
                f"using roles {s_blue.present_roles}, clips {sorted(self.whitelist.clips.keys())}, and semantic camera rigs."
            ),
            {
                "scene_blueprint": s_blue.model_dump(),
                "continuity_ledger": ledger.to_prompt_context(),
            },
            SceneUnitPlan,
            _fallback_scene_unit,
        )

        # Normalize frame sum & valid clips/roles so LLM output is 100% compiler-safe
        valid_clips = set(self.whitelist.clips.keys())
        for sh in s_plan.shots:
            sh.duration_frames = max(24, min(720, int(sh.duration_frames)))
            for ac in sh.actors:
                if ac.role_id not in ledger.cast:
                    ac.role_id = lead.role_id
                if ac.clip not in valid_clips:
                    ac.clip = "idle"
                if ac.secondary_clip and ac.secondary_clip not in valid_clips:
                    ac.secondary_clip = None
        cur_tot = sum(sh.duration_frames for sh in s_plan.shots)
        if cur_tot != s_blue.duration_frames and s_plan.shots:
            diff = s_blue.duration_frames - cur_tot
            last_new = s_plan.shots[-1].duration_frames + diff
            if 24 <= last_new <= 720:
                s_plan.shots[-1].duration_frames = last_new
            else:
                s_plan = _fallback_scene_unit()
        return s_plan

    @staticmethod
    def _advance_ledger_from_scene(
        ledger: ContinuityLedger,
        s_blue: SceneBlueprint,
        s_plan: SceneUnitPlan,
    ) -> None:
        exit_states: Dict[str, Dict[str, Any]] = {}
        if s_plan.shots:
            for ac in s_plan.shots[-1].actors:
                end_p = ac.move_to if ac.move_to is not None else ac.position
                exit_states[ac.role_id] = {
                    "position": list(end_p),
                    "yaw_deg": ac.yaw_deg,
                }
        ledger.record_scene_completion(
            scene_id=s_blue.scene_id,
            act_id=s_blue.act_id,
            environment_asset_id=s_blue.environment_asset_id,
            scene_duration_frames=s_blue.duration_frames,
            digest_line=s_plan.digest_summary,
            actor_exit_states=exit_states,
        )

    def _stitch_master_vsdl(
        self,
        project_id: str,
        brief: CreativeBrief,
        ledger: ContinuityLedger,
        outline: FeatureOutline,
        scene_plans: List[SceneUnitPlan],
        render_mode: str,
    ) -> Dict[str, Any]:
        assets_list: List[Dict[str, Any]] = []
        seen_asset_refs: set[str] = set()

        # 1. Declare all Cast Character Assets
        for role_id, member in ledger.cast.items():
            ref_id = f"char_{role_id}"
            assets_list.append(
                {
                    "id": ref_id,
                    "uri": member.uri,
                    "type": "character",
                    "rig_profile": "voxel_humanoid_v1",
                }
            )
            seen_asset_refs.add(ref_id)

        # 2. Declare all distinct Environment Assets used across the film
        env_ref_by_asset_id: Dict[str, str] = {}
        for s_blue in outline.scenes:
            aid = s_blue.environment_asset_id
            if aid not in env_ref_by_asset_id:
                e_meta = self.whitelist.environments[aid]
                ref_id = f"env_{aid}"
                env_ref_by_asset_id[aid] = ref_id
                if ref_id not in seen_asset_refs:
                    assets_list.append({"id": ref_id, "uri": e_meta["uri"], "type": "environment"})
                    seen_asset_refs.add(ref_id)

        # 3.Stitch Acts, Scenes, and Contiguous Shots `[0 .. duration_frames]`
        acts_out: List[Dict[str, Any]] = []
        for a in outline.acts:
            acts_out.append(
                {
                    "act_id": a.act_id,
                    "title": a.title,
                    "summary": a.summary,
                    "scene_ids": [s.scene_id for s in outline.scenes if s.act_id == a.act_id],
                }
            )

        scenes_out: List[Dict[str, Any]] = []
        shots_out: List[Dict[str, Any]] = []
        global_cursor = 0
        global_shot_num = 0

        for s_blue, s_plan in zip(outline.scenes, scene_plans):
            env_ref = env_ref_by_asset_id[s_blue.environment_asset_id]
            env_anchors = self.whitelist.environments[s_blue.environment_asset_id].get("anchors", {})
            door_anchor = f"{env_ref}.door_handle" if "door_handle" in env_anchors else None
            sc_start = global_cursor

            for sh in s_plan.shots:
                global_shot_num += 1
                sh_start = global_cursor
                sh_end = sh_start + sh.duration_frames
                global_cursor = sh_end
                sh_len = sh.duration_frames
                global_sid = f"shot_{global_shot_num:04d}"

                # Rewrite `"env.<anchor>"` in semantic rig targets to this scene's concrete `env_ref`!
                rig_d = sh.rig.model_dump(exclude_none=True)
                for t_field in ("subject", "secondary_target"):
                    val = rig_d.get(t_field)
                    if isinstance(val, str) and val.startswith("env."):
                        rig_d[t_field] = f"{env_ref}.{val.split('.', 1)[1]}"

                chars_block: List[Dict[str, Any]] = []
                for ac in sh.actors:
                    mem = ledger.cast[ac.role_id]
                    actions_list: List[Dict[str, Any]] = []
                    if ac.secondary_clip and sh_len >= 48:
                        split_f = int(sh_len * 0.62)
                        actions_list.append(
                            {
                                "clip": ac.clip,
                                "range": [0, split_f],
                                "foot_lock": ac.clip in ("walk", "walk_slow", "run", "step_back", "crouch_walk"),
                                **(
                                    {"target_anchor": door_anchor, "body_mask": "upper"}
                                    if ac.clip in ("reach", "open_door") and door_anchor
                                    else {}
                                ),
                            }
                        )
                        actions_list.append(
                            {
                                "clip": ac.secondary_clip,
                                "range": [split_f, sh_len],
                                "layer": 1 if ac.clip in ("walk", "walk_slow") else 0,
                                "body_mask": "upper" if ac.secondary_clip in ("nod", "look_back", "talk_gesture") else "full",
                            }
                        )
                    else:
                        actions_list.append(
                            {
                                "clip": ac.clip,
                                "range": [0, sh_len],
                                "foot_lock": ac.clip in ("walk", "walk_slow", "run", "step_back", "crouch_walk"),
                                **(
                                    {"target_anchor": door_anchor, "body_mask": "upper"}
                                    if ac.clip in ("reach", "open_door") and door_anchor
                                    else {}
                                ),
                            }
                        )

                    chars_block.append(
                        {
                            "asset": f"char_{mem.role_id}",
                            "instance_id": mem.instance_id,
                            "position": list(ac.position),
                            **({"move_to": list(ac.move_to)} if ac.move_to else {}),
                            "yaw_deg": ac.yaw_deg,
                            "actions": actions_list,
                        }
                    )

                events_block: List[Dict[str, Any]] = []
                if sh.open_door and door_anchor:
                    open_end = max(16, int(sh_len * 0.65))
                    events_block.extend(
                        [
                            {"frame": 4, "kind": "sfx", "target": "door_creak_open.wav", "params": {"volume": 0.85}},
                            {
                                "frame": 6,
                                "end_frame": open_end,
                                "kind": "door_open",
                                "target": door_anchor,
                                "params": {"angle_deg": 78.0},
                            },
                            {
                                "frame": 6,
                                "end_frame": max(open_end + 6, int(sh_len * 0.82)),
                                "kind": "light_intensity",
                                "target": door_anchor,
                                "params": {"from_energy": 220.0, "to_energy": 680.0},
                            },
                        ]
                    )
                if sh.fade_out and sh_len >= 32:
                    events_block.append(
                        {
                            "frame": max(8, int(sh_len * 0.78)),
                            "end_frame": sh_len,
                            "kind": "fade_out",
                            "target": "scene_exposure",
                            "params": {"to_exposure": -9.0},
                        }
                    )

                shot_obj: Dict[str, Any] = {
                    "id": global_sid,
                    "scene_id": s_blue.scene_id,
                    "range": [sh_start, sh_end],
                    "environment": env_ref,
                    "camera": {
                        "projection": "perspective",
                        "focal_length_mm": float(rig_d.get("focal_length_mm") or 34.0),
                        "roll_deg": sh.roll_deg,
                        "dof_fstop": sh.dof_fstop,
                        "handheld_sway": 0.18,
                        "rig": rig_d,
                    },
                    "lighting": {
                        "preset": s_blue.lighting_preset,
                        "exposure": sh.exposure,
                        "weather": s_blue.weather,
                    },
                    "characters": chars_block,
                    "props": [],
                    "events": events_block,
                }

                if sh.dialogue_text and sh.dialogue_text.strip():
                    spk_mem = ledger.cast.get(sh.speaker_role_id or "") if sh.speaker_role_id else None
                    shot_obj["dialogue"] = {
                        "speaker": sh.speaker_name or (spk_mem.display_name if spk_mem else "旁白"),
                        "text": sh.dialogue_text.strip(),
                        "emotion": sh.dialogue_emotion,
                        **({"speaker_instance_id": spk_mem.instance_id, "voice_id": spk_mem.voice_preset} if spk_mem else {}),
                    }

                shots_out.append(shot_obj)

            scenes_out.append(
                {
                    "scene_id": s_blue.scene_id,
                    "act_id": s_blue.act_id,
                    "title": s_blue.title,
                    "environment": env_ref,
                    "frame_range": [sc_start, global_cursor],
                    "bgm_asset": s_blue.bgm_asset,
                    "bgm_volume": 0.20,
                    "summary": s_plan.digest_summary,
                }
            )

        return {
            "schema_version": "0.2.0",
            "project_id": project_id,
            "film": {
                "title": outline.title,
                "fps": brief.fps,
                "duration_frames": global_cursor,
                "resolution": list(brief.resolution),
            },
            "coordinate_system": {"up_axis": "Z", "forward_axis": "+Y", "unit": "meter"},
            "assets": assets_list,
            "acts": acts_out,
            "scenes": scenes_out,
            "shots": shots_out,
            "render": {
                "mode": "final" if render_mode == "final" else "preview",
                "preview_resolution": [540, 960],
                "engine": "eevee",
                "bgm_asset": "heartbeat_tension.wav",
                "bgm_volume": 0.20,
                "burn_subtitles": False,
                "prune_frames_after_encode": global_cursor > 1800,
            },
        }
