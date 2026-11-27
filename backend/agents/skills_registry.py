"""Workspace Director & Voxel K-Frame Animator Skill Registry (`.agents/skills/*/SKILL.md`).

Loads human-and-agent-readable `SKILL.md` domain guides from `.agents/skills/` and exposes:
1. Full prompt instructions injected into the 7-Agent LLM & deterministic planners.
2. Parametric K-frame & cinematography presets (`squared_cinematic`, `action_choreography`, `suspense_thriller`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from backend.config import PROJECT_ROOT


@dataclass
class StudioSkillInfo:
    skill_id: str
    folder_name: str
    title: str
    role: str  # "director" | "animator"
    description: str
    highlights: List[str]
    skill_path: str
    parameters: Dict[str, Any]


DIRECTOR_SKILL_MAP: Dict[str, Dict[str, Any]] = {
    "squared_cinematic": {
        "folder": "squared-cinematic-director",
        "title": "Squared Media 叙事电影导演",
        "role": "director",
        "highlights": [
            "严格 180° 轴线与正反打面部眼神覆盖（≥50% 镜头展现五官与瞳孔高光）",
            "26mm 全景 → 28mm 正侧跟拍 → 27mm 手眼同框特写 → 低机位越肩揭示",
            "三段式呼吸推进摄像机 K 帧 + 0.20 柔和手持呼吸感",
            "角色动作自动注入预备蓄力 (Anticipation) + 12% 过冲回弹 (Overshoot) + 2 帧脊柱重叠跟随",
        ],
        "params": {
            "handheld_sway": 0.20,
            "overlap_frames": 2,
            "overshoot_factor": 0.14,
            "breathing_intensity": 0.38,
            "climax_roll_deg": 1.6,
            "dolly_zoom": False,
        },
    },
    "action_choreography": {
        "folder": "action-fight-director",
        "title": "Black Plasma 高燃动作张力导演",
        "role": "director",
        "highlights": [
            "广角近景透视强化 + 急推甩镜三段爆发摄像机 K 帧",
            "情绪转折与推门高潮自动施加 ±5.5° Dutch Roll 倾斜构图",
            "大幅反向蓄力预备 K 帧 + 22% 强力过冲回弹与快速顿帧节奏",
        ],
        "params": {
            "handheld_sway": 0.34,
            "overlap_frames": 3,
            "overshoot_factor": 0.22,
            "breathing_intensity": 0.48,
            "climax_roll_deg": -5.5,
            "dolly_zoom": False,
        },
    },
    "suspense_thriller": {
        "folder": "suspense-thriller-director",
        "title": "希区柯克悬疑滑动变焦导演",
        "role": "director",
        "highlights": [
            "高潮凝视镜头自动生成希区柯克滑动变焦 (Dolly-Zoom：机位前推同步广角焦距变化)",
            "f/1.8 浅景深情绪隔离 + 低调暗部剪影冷暖反差",
            "2 帧极速瞳孔微跳 (Eye Saccades) + 克制慢推后的突发惊跳 K 帧",
        ],
        "params": {
            "handheld_sway": 0.14,
            "overlap_frames": 2,
            "overshoot_factor": 0.10,
            "breathing_intensity": 0.30,
            "climax_roll_deg": 2.8,
            "dolly_zoom": True,
        },
    },
}


def _parse_frontmatter_desc(md_text: str) -> str:
    if not md_text.startswith("---"):
        return ""
    parts = md_text.split("---", 2)
    if len(parts) < 3:
        return ""
    lines = []
    in_desc = False
    for ln in parts[1].splitlines():
        s = ln.strip()
        if s.startswith("description:"):
            in_desc = True
            rest = s.split(":", 1)[1].strip().lstrip(">-").strip()
            if rest:
                lines.append(rest)
        elif in_desc:
            if ":" in s and not ln.startswith(" "):
                break
            lines.append(s)
    return " ".join(lines).strip()


class StudioSkillRegistry:
    """Loads `.agents/skills/*/SKILL.md` for Agent prompt injection and Studio UI inspection."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        cand = self.project_root / ".agents" / "skills"
        self.skills_root = cand if cand.is_dir() else (PROJECT_ROOT.resolve() / ".agents" / "skills")
        self._base_for_rel = self.project_root if cand.is_dir() else PROJECT_ROOT.resolve()

    def read_skill_markdown(self, folder_name: str) -> str:
        p = self.skills_root / folder_name / "SKILL.md"
        if p.is_file():
            return p.read_text(encoding="utf-8")
        return ""

    def get_director_params(self, skill_id: str) -> Dict[str, Any]:
        entry = DIRECTOR_SKILL_MAP.get(skill_id) or DIRECTOR_SKILL_MAP["squared_cinematic"]
        return dict(entry["params"])

    def build_agent_skill_prompt(self, skill_id: str, agent_role: str) -> str:
        entry = DIRECTOR_SKILL_MAP.get(skill_id) or DIRECTOR_SKILL_MAP["squared_cinematic"]
        dir_md = self.read_skill_markdown(entry["folder"])
        anim_md = self.read_skill_markdown("voxel-kframe-animator")
        if agent_role in ("animation",):
            return f"{anim_md}\n\n{dir_md}".strip()
        return f"{dir_md}\n\n{anim_md}".strip()

    def list_skills(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for sid, meta in DIRECTOR_SKILL_MAP.items():
            p = self.skills_root / meta["folder"] / "SKILL.md"
            desc = _parse_frontmatter_desc(p.read_text(encoding="utf-8")) if p.is_file() else meta["title"]
            items.append(
                asdict(
                    StudioSkillInfo(
                        skill_id=sid,
                        folder_name=meta["folder"],
                        title=meta["title"],
                        role="director",
                        description=desc,
                        highlights=meta["highlights"],
                        skill_path=p.relative_to(self._base_for_rel).as_posix() if p.is_file() else "",
                        parameters=meta["params"],
                    )
                )
            )
        anim_p = self.skills_root / "voxel-kframe-animator" / "SKILL.md"
        if anim_p.is_file():
            items.append(
                asdict(
                    StudioSkillInfo(
                        skill_id="voxel_kframe_animator",
                        folder_name="voxel-kframe-animator",
                        title="Disney 12 法则体素 K 帧动画师",
                        role="animator",
                        description=_parse_frontmatter_desc(anim_p.read_text(encoding="utf-8")),
                        highlights=[
                            "支持逐帧骨骼 Pose K 帧 (rot_deg / loc / scale)",
                            "内置 bezier / stepped (定格阻塞) / anticipation (预备蓄力) / overshoot (过冲回弹) 四种曲线",
                            "脊柱→胸腔→颈部→头部→前臂 2~4 帧自动错峰重叠跟随 (Overlapping Action)",
                            "叠加常驻呼吸、重心微移与瞳孔微跳层，彻底消除木偶死板静止",
                        ],
                        skill_path=anim_p.relative_to(self._base_for_rel).as_posix(),
                        parameters={"rig_profile": "voxel_humanoid_v1", "bones": 18},
                    )
                )
            )
        return items
