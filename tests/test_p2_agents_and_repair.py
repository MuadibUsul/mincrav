"""P2 & P4-04 Verification Suite: 7 Structured Agents, Capability Injection, <=2 Round Auto-Repair & Offline Motion."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from backend.agents.contracts import CreativeBrief
from backend.agents.motion_offline import OfflineTextToMotionPipeline
from backend.agents.pipeline import AgentOrchestrationPipeline
from backend.agents.provider import BudgetExceededError, LLMProviderAdapter
from backend.config import PROJECT_ROOT


class TestSevenAgentPipelineAndBoundedRepair:
    def test_natural_language_brief_compiles_valid_30s_red_door_vsdl(self) -> None:
        pipe = AgentOrchestrationPipeline(project_root=PROJECT_ROOT)
        brief = CreativeBrief(
            title="The Red Door AI Plan",
            prompt="雨夜森林与木屋，小探险家走向红门，犹豫后推开红门透出红光。",
            duration_frames=720,
            fps=24,
            resolution=(1080, 1920),
        )
        outcome = pipe.plan_to_vsdl("ai_red_door_01", brief)
        assert outcome.status == "COMPILED"
        assert outcome.repair_rounds_used == 0
        assert outcome.vsdl_doc is not None
        assert outcome.vsdl_doc.film.duration_frames == 720
        # Verify all 7 agents emitted provenance envelopes (`director`, `screenwriter`, `storyboard`, `world`, `animation`, `cinematography`, `qa`)
        agent_ids = [env["agent_id"] for env in outcome.envelopes]
        assert agent_ids == [
            "director",
            "screenwriter",
            "storyboard",
            "world",
            "animation",
            "cinematography",
            "qa",
        ]

    def test_auto_repair_fixes_hallucinated_clip_and_bad_anchor_within_2_rounds(self) -> None:
        pipe = AgentOrchestrationPipeline(project_root=PROJECT_ROOT)
        raw = yaml.safe_load((PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
        # Inject hallucinated clip + broken anchor + under-exposed shot
        raw["shots"][0]["characters"][0]["actions"][0]["clip"] = "triple_tornado_kick"
        raw["shots"][1]["characters"][0]["actions"][1]["target_anchor"] = "cabin.hallucinated_knob"
        raw["shots"][2]["lighting"]["exposure"] = -4.5

        outcome = pipe.compile_with_bounded_repair(raw, max_rounds=2)
        assert outcome.status == "COMPILED"
        assert 1 <= outcome.repair_rounds_used <= 2
        assert outcome.vsdl_doc is not None
        assert outcome.vsdl_doc.shots[0].characters[0].actions[0].clip == "idle"
        assert outcome.vsdl_doc.shots[1].characters[0].actions[1].target_anchor == "cabin.door_handle"
        assert outcome.vsdl_doc.shots[2].lighting.exposure == pytest.approx(0.15)

    def test_unrepairable_missing_asset_halts_at_blocked_without_infinite_loop(self) -> None:
        pipe = AgentOrchestrationPipeline(project_root=PROJECT_ROOT)
        raw = yaml.safe_load((PROJECT_ROOT / "examples" / "vertical-slice" / "scene.vsdl.yaml").read_text(encoding="utf-8"))
        raw["assets"][0]["uri"] = "asset://characters/ghost_missing_999@1.0.0"

        outcome = pipe.compile_with_bounded_repair(raw, max_rounds=2)
        assert outcome.status == "BLOCKED"
        assert outcome.repair_rounds_used <= 2
        assert any(d.get("code") == "E_ASSET_NOT_FOUND" for d in outcome.blocking_diagnostics)

    def test_token_budget_guard_rejects_runaway_requests(self) -> None:
        tiny_provider = LLMProviderAdapter(max_project_tokens=50, allow_live_llm=False)
        pipe = AgentOrchestrationPipeline(project_root=PROJECT_ROOT, provider=tiny_provider)
        brief = CreativeBrief(title="Budget Test", prompt="测试超低 Token 预算拦截", duration_frames=360)
        with pytest.raises(BudgetExceededError):
            pipe.plan_to_vsdl("budget_proj", brief)


class TestOfflineTextToMotionReviewGate:
    def test_offline_motion_clamps_joint_angles_and_requires_review(self, tmp_path: Path) -> None:
        # Copy catalog into isolated tmp project root so we don't mutate repo catalog during test
        (tmp_path / "assets" / "motions").mkdir(parents=True)
        orig_cat = (PROJECT_ROOT / "assets" / "motions" / "catalog.json").read_text(encoding="utf-8")
        (tmp_path / "assets" / "motions" / "catalog.json").write_text(orig_cat, encoding="utf-8")

        t2m = OfflineTextToMotionPipeline(project_root=tmp_path)
        cand = t2m.generate_candidate(
            clip_id="salute_heroic",
            prompt="Hero raises right hand in crisp voxel salute, head slightly tilted",
            raw_keyframes={
                "head": [(1, 0.0), (14, 140.0), (28, 0.0)],  # 140 deg exceeds 65 deg neck/head safety limit!
                "arm_r": [(1, 0.0), (14, 125.0), (28, 0.0)],
            },
        )
        assert cand.status == "PENDING_REVIEW"
        assert "head" in cand.clamped_joints
        assert cand.keyframes["head"][1][1] == 65.0

        approved = t2m.review_candidate("salute_heroic", approve=True, reviewer="lead_animator")
        assert approved["status"] == "APPROVED"
        updated_cat = (tmp_path / "assets" / "motions" / "catalog.json").read_text(encoding="utf-8")
        assert "salute_heroic" in updated_cat
