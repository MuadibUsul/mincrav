"""P3 Multi-Genre Prompt-to-Film Evaluation Harness (`prompt_eval_harness.py`).

Evaluates the 7-Agent Director Pipeline (`CreativeBrief -> Story -> Storyboard -> World ->
Animation -> Cinematography -> QA -> VSDL -> SceneCompiler -> VisualCritic`) across 24 diverse
narrative prompts spanning 8 genres, measuring compile pass rate, diagnostic distributions,
and geometric cinematography scores.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.agents.contracts import CreativeBrief
from backend.agents.pipeline import AgentOrchestrationPipeline
from backend.agents.provider import LLMProviderAdapter
from backend.agents.visual_critic import evaluate_and_optionally_repair_project
from backend.compiler.scene_compiler import CompilationError, SceneCompiler
from backend.config import PROJECT_ROOT, load_config
from backend.vsdl.models import parse_vsdl_text

BENCHMARK_PROMPTS_24: List[Dict[str, str]] = [
    {"id": "p01_red_door", "genre": "suspense_horror", "skill": "suspense_thriller", "prompt": "雨夜森林深处，少年手持提灯走向透出暗红微光的木屋大门。"},
    {"id": "p02_herobrine_fog", "genre": "herobrine_legend", "skill": "suspense_thriller", "prompt": "迷雾松林中矿工回头张望，远处树影间一双发白光的眼睛静静凝视随后消失。"},
    {"id": "p03_herobrine_altar", "genre": "herobrine_legend", "skill": "squared_cinematic", "prompt": "远古废墟祭坛上白眼HIM转身释放奥术光束，勇者举盾死守。"},
    {"id": "p04_fortress_oath", "genre": "medieval_duel", "skill": "squared_cinematic", "prompt": "破晓时分守誓骑士在要塞城门拔出背负重剑，立誓守护城池。"},
    {"id": "p05_overhead_clash", "genre": "medieval_duel", "skill": "action_fight", "prompt": "两名重甲骑士在石板庭院展开重剑头顶劈斩与举盾斜架格挡对决。"},
    {"id": "p06_archer_volley", "genre": "ranged_archery", "skill": "action_fight", "prompt": "精灵游侠拉满反曲弓瞄准敌方统帅，羽箭划过抛物线钉入塔盾。"},
    {"id": "p07_cavalry_dawn", "genre": "cavalry_charge", "skill": "action_fight", "prompt": "铁甲先锋骑乘战马穿过山谷木桥疾驰冲锋，披风猎猎作响。"},
    {"id": "p08_arcane_sanctum", "genre": "arcane_magic", "skill": "squared_cinematic", "prompt": "大法师在绯红大殿高举法杖吟唱古老咒语，紫色奥术能量爆发。"},
    {"id": "p09_snow_outpost", "genre": "suspense_horror", "skill": "suspense_thriller", "prompt": "暴风雪席卷北境哨站，守卫顶风巡逻推开结霜木门。"},
    {"id": "p10_harbor_farewell", "genre": "village_slice_of_life", "skill": "squared_cinematic", "prompt": "黄昏海港码头边，铁匠与年轻探险者挥手道别目送远航。"},
    {"id": "p11_golem_awakens", "genre": "fortress_siege", "skill": "action_fight", "prompt": "远古遗迹中钢铁巨像苏醒重锤砸地，敏捷游侠侧向翻滚闪避冲击波。"},
    {"id": "p12_stealth_lantern", "genre": "suspense_horror", "skill": "suspense_thriller", "prompt": "幽暗地牢走廊里，猎人提着摇摆铁灯屏息探查石门异响。"},
    {"id": "p13_bridge_standoff", "genre": "medieval_duel", "skill": "squared_cinematic", "prompt": "峡谷木桥两端宿敌狭路相逢，镜头推进面部特写后瞬间拔剑交锋。"},
    {"id": "p14_bottle_nuisance", "genre": "village_slice_of_life", "skill": "squared_cinematic", "prompt": "集市孩童顽皮扔出药水瓶砸在重甲守卫胸口碎裂，守卫纹丝不动低头瞥视。"},
    {"id": "p15_ruins_scholar", "genre": "arcane_magic", "skill": "squared_cinematic", "prompt": "学者在森林古碑前翻阅古卷，石碑符文骤然亮起金光。"},
    {"id": "p16_siege_banners", "genre": "fortress_siege", "skill": "action_fight", "prompt": "火星飞舞的要塞城门下，统帅高举重剑号令城头守军迎敌。"},
    {"id": "p17_snow_ambush", "genre": "ranged_archery", "skill": "action_fight", "prompt": "雪林高处游侠伏击来袭骷髅卫队，连续拉弓速射压制。"},
    {"id": "p18_redstone_tunnel", "genre": "herobrine_legend", "skill": "suspense_thriller", "prompt": "矿工手持铁镐深入诡异的二乘二矿道，尽头红石火把忽明忽暗。"},
    {"id": "p19_crimson_throne", "genre": "arcane_magic", "skill": "squared_cinematic", "prompt": "深红王座前统帅缓缓起身，与闯入大殿的骑士针锋相对。"},
    {"id": "p20_knight_mentor", "genre": "village_slice_of_life", "skill": "squared_cinematic", "prompt": "阳光明媚的村庄草地上，老骑士指导少年练习基础挥剑步伐。"},
    {"id": "p21_horse_messenger", "genre": "cavalry_charge", "skill": "squared_cinematic", "prompt": "信使策马冒雨奔入城堡大门急停下马，递交前线急报。"},
    {"id": "p22_parry_riposte", "genre": "medieval_duel", "skill": "action_fight", "prompt": "快节奏多机位近身剑术格挡反击，火花照亮双方咬牙神情。"},
    {"id": "p23_frost_oath", "genre": "fortress_siege", "skill": "squared_cinematic", "prompt": "冰封山隘之上双英雄并肩伫立，远眺群山雪顶许下盟约。"},
    {"id": "p24_herobrine_epilogue", "genre": "herobrine_legend", "skill": "suspense_thriller", "prompt": "天亮后幸存者以为危机解除，镜头拉远却见前景树荫中白眼依旧注视。"},
]


@dataclass
class PromptEvalRecord:
    prompt_id: str
    genre: str
    compiled_ok: bool
    shot_count: int
    critic_score: float
    used_fallback: bool
    diagnostics: List[str] = field(default_factory=list)


@dataclass
class PromptEvalSummary:
    total_prompts: int
    compiled_passed: int
    compile_pass_rate: float
    average_critic_score: float
    genre_pass_counts: Dict[str, int]
    diagnostic_histogram: Dict[str, int]
    records: List[PromptEvalRecord]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_prompt_benchmark_suite(
    project_root: Path = PROJECT_ROOT,
    limit: int = 24,
    use_live_llm: bool = False,
    duration_frames: int = 192,
) -> PromptEvalSummary:
    """Run the 7-Agent -> VSDL -> SceneCompiler -> VisualCritic benchmark across up to 24 prompts."""
    cfg = load_config(root=project_root)
    provider = LLMProviderAdapter(config=cfg, allow_live_llm=use_live_llm)
    pipeline = AgentOrchestrationPipeline(project_root=project_root, provider=provider)
    compiler = SceneCompiler(project_root=project_root)

    selected = BENCHMARK_PROMPTS_24[: max(1, min(len(BENCHMARK_PROMPTS_24), int(limit)))]
    records: List[PromptEvalRecord] = []
    genre_ok: Dict[str, int] = {}
    diag_hist: Dict[str, int] = {}

    for item in selected:
        pid = item["id"]
        genre = item["genre"]
        brief = CreativeBrief(
            title=f"Eval {pid}",
            prompt=item["prompt"],
            director_skill=item["skill"],
            fps=24,
            duration_frames=duration_frames,
            resolution=(1280, 720),
        )
        try:
            outcome = pipeline.plan_to_vsdl(
                project_id=f"eval_{pid}",
                brief_input=brief,
                revision_id=1,
                render_mode="preview",
            )
            if outcome.status != "COMPILED" or not outcome.vsdl_yaml:
                records.append(
                    PromptEvalRecord(
                        prompt_id=pid,
                        genre=genre,
                        compiled_ok=False,
                        shot_count=0,
                        critic_score=0.0,
                        used_fallback=False,
                        diagnostics=[str(d) for d in (outcome.blocking_diagnostics or [])],
                    )
                )
                continue
            doc = parse_vsdl_text(outcome.vsdl_yaml, fmt="yaml")
            comp = compiler.compile(doc)
            critic = evaluate_and_optionally_repair_project(doc, build_dir=None, auto_repair=False)
            codes = [d.code for d in comp.diagnostics]
            for cd in codes:
                diag_hist[cd] = diag_hist.get(cd, 0) + 1
            genre_ok[genre] = genre_ok.get(genre, 0) + 1
            records.append(
                PromptEvalRecord(
                    prompt_id=pid,
                    genre=genre,
                    compiled_ok=True,
                    shot_count=len(doc.shots),
                    critic_score=critic.average_score,
                    used_fallback=bool(outcome.telemetry.get("llm_plan_fallback")),
                    diagnostics=codes,
                )
            )
        except CompilationError as exc:
            codes = [d.code for d in exc.diagnostics]
            for cd in codes:
                diag_hist[cd] = diag_hist.get(cd, 0) + 1
            records.append(
                PromptEvalRecord(
                    prompt_id=pid,
                    genre=genre,
                    compiled_ok=False,
                    shot_count=0,
                    critic_score=0.0,
                    used_fallback=False,
                    diagnostics=codes,
                )
            )
        except Exception as exc:
            err_k = type(exc).__name__
            diag_hist[err_k] = diag_hist.get(err_k, 0) + 1
            records.append(
                PromptEvalRecord(
                    prompt_id=pid,
                    genre=genre,
                    compiled_ok=False,
                    shot_count=0,
                    critic_score=0.0,
                    used_fallback=False,
                    diagnostics=[f"{err_k}: {exc}"],
                )
            )

    passed_n = sum(1 for r in records if r.compiled_ok)
    avg_sc = round(
        sum(r.critic_score for r in records if r.compiled_ok) / float(max(1, passed_n)),
        2,
    )
    return PromptEvalSummary(
        total_prompts=len(records),
        compiled_passed=passed_n,
        compile_pass_rate=round(passed_n / float(max(1, len(records))), 4),
        average_critic_score=avg_sc,
        genre_pass_counts=genre_ok,
        diagnostic_histogram=diag_hist,
        records=records,
    )
