"""Persistent World & Cast Continuity Ledger across arbitrarily many Scenes (`Scene 1 .. Scene N`).

Prevents LLM long-context drift in 10-minute to 2-hour narrative films by locking:
1. Immutable Cast Roster (`role_id -> asset_id, uri, instance_id, display_name, voice_preset`).
2. Live Spatial & Prop State (`current_environment`, `last_position`, `last_yaw_deg`, `held_prop`, `emotion`).
3. Rolling Story Memory (`completed_scenes_digest` + `active_plot_threads`) compressed to `<600` tokens.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class CastMemberState:
    role_id: str  # e.g. "hero", "companion", "mentor", "guardian"
    display_name: str  # e.g. "探险者", "游侠", "学者", "铁匠"
    asset_id: str  # e.g. "boy_explorer_001"
    uri: str  # e.g. "asset://characters/boy_explorer_001@1.0.0"
    instance_id: str  # e.g. "actor_hero"
    voice_preset: str  # e.g. "hero_male" | "ranger_female" | "scholar_calm" | "guard_deep"
    current_environment: str = ""
    last_position: Tuple[float, float, float] = (0.0, -4.5, 0.0)
    last_yaw_deg: float = 0.0
    held_prop: Optional[str] = None
    emotion: str = "determined"


@dataclass
class ContinuityLedger:
    project_id: str
    title: str
    logline: str
    cast: Dict[str, CastMemberState] = field(default_factory=dict)
    current_act_id: str = "act_01"
    elapsed_frames: int = 0
    completed_scenes_digest: List[str] = field(default_factory=list)
    active_plot_threads: List[str] = field(default_factory=list)

    def record_scene_completion(
        self,
        scene_id: str,
        act_id: str,
        environment_asset_id: str,
        scene_duration_frames: int,
        digest_line: str,
        actor_exit_states: Dict[str, Dict[str, Any]],
        new_thread: Optional[str] = None,
        resolved_thread: Optional[str] = None,
    ) -> None:
        self.current_act_id = act_id
        self.elapsed_frames += int(scene_duration_frames)
        self.completed_scenes_digest.append(f"[{scene_id}] {digest_line[:140]}")
        for inst_or_role, st in actor_exit_states.items():
            member = self._find_member(inst_or_role)
            if member is None:
                continue
            member.current_environment = environment_asset_id
            if "position" in st:
                p = st["position"]
                member.last_position = (float(p[0]), float(p[1]), float(p[2]))
            if "yaw_deg" in st:
                member.last_yaw_deg = float(st["yaw_deg"])
            if "held_prop" in st:
                member.held_prop = st["held_prop"]
            if "emotion" in st:
                member.emotion = str(st["emotion"])

        if resolved_thread and resolved_thread in self.active_plot_threads:
            self.active_plot_threads.remove(resolved_thread)
        if new_thread and new_thread not in self.active_plot_threads:
            self.active_plot_threads.append(new_thread)

    def _find_member(self, key: str) -> Optional[CastMemberState]:
        if key in self.cast:
            return self.cast[key]
        for m in self.cast.values():
            if key in (m.instance_id, m.asset_id, m.display_name):
                return m
        return None

    def to_prompt_context(self, max_recent_scenes: int = 6) -> Dict[str, Any]:
        """Build a bounded `<600 token` rolling context snapshot for the next scene's LLM prompt."""
        return {
            "title": self.title,
            "logline": self.logline[:240],
            "elapsed_frames": self.elapsed_frames,
            "cast_roster": [
                {
                    "role_id": m.role_id,
                    "display_name": m.display_name,
                    "instance_id": m.instance_id,
                    "asset_id": m.asset_id,
                    "current_environment": m.current_environment,
                    "last_position": list(m.last_position),
                    "held_prop": m.held_prop,
                    "emotion": m.emotion,
                }
                for m in self.cast.values()
            ],
            "recent_story_so_far": self.completed_scenes_digest[-max_recent_scenes:],
            "open_plot_threads": self.active_plot_threads[:5],
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "project_id": self.project_id,
            "title": self.title,
            "logline": self.logline,
            "current_act_id": self.current_act_id,
            "elapsed_frames": self.elapsed_frames,
            "cast": {k: asdict(v) for k, v in self.cast.items()},
            "completed_scenes_digest": self.completed_scenes_digest,
            "active_plot_threads": self.active_plot_threads,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> ContinuityLedger:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cast_map = {
            k: CastMemberState(
                role_id=v["role_id"],
                display_name=v["display_name"],
                asset_id=v["asset_id"],
                uri=v["uri"],
                instance_id=v["instance_id"],
                voice_preset=v["voice_preset"],
                current_environment=v.get("current_environment", ""),
                last_position=tuple(float(x) for x in v.get("last_position", [0.0, -4.5, 0.0])),  # type: ignore[arg-type]
                last_yaw_deg=float(v.get("last_yaw_deg", 0.0)),
                held_prop=v.get("held_prop"),
                emotion=v.get("emotion", "determined"),
            )
            for k, v in raw.get("cast", {}).items()
        }
        return cls(
            project_id=raw["project_id"],
            title=raw["title"],
            logline=raw["logline"],
            cast=cast_map,
            current_act_id=raw.get("current_act_id", "act_01"),
            elapsed_frames=int(raw.get("elapsed_frames", 0)),
            completed_scenes_digest=list(raw.get("completed_scenes_digest", [])),
            active_plot_threads=list(raw.get("active_plot_threads", [])),
        )
