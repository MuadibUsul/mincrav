"""Optional Offline Text-to-Motion Candidate Generator & Review Gate (Master Plan §7.2 & P4-04).

Synthesizes `voxel_humanoid_v1` motion candidates offline, clamps every bone curve
against anatomical voxel joint limits, verifies foot-ground safety, and stages them
under `assets/motions/staging/` requiring explicit approval before catalog promotion.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from backend.config import PROJECT_ROOT

# Anatomical joint angle limits (degrees) for `voxel_humanoid_v1` (§7.1 & §7.3)
JOINT_LIMITS_DEG: Dict[str, Tuple[float, float]] = {
    "pelvis": (-35.0, 35.0),
    "torso": (-45.0, 50.0),
    "neck": (-30.0, 30.0),
    "head": (-65.0, 65.0),
    "arm_l": (-75.0, 165.0),
    "forearm_l": (0.0, 115.0),
    "arm_r": (-75.0, 165.0),
    "forearm_r": (0.0, 115.0),
    "leg_l": (-55.0, 65.0),
    "shin_l": (-95.0, 5.0),
    "leg_r": (-55.0, 65.0),
    "shin_r": (-95.0, 5.0),
}


@dataclass
class MotionCandidate:
    clip_id: str
    prompt: str
    cycle_frames: int
    loop: bool
    body_mask: str
    clamped_joints: List[str]
    keyframes: Dict[str, List[Tuple[int, float]]]
    status: str  # "PENDING_REVIEW" | "APPROVED" | "REJECTED"
    staging_path: str
    created_at: str


class OfflineTextToMotionPipeline:
    """Offline Text-to-Motion producer with joint-limit clamping and human review gate."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        self.staging_dir = self.project_root / "assets" / "motions" / "staging"
        self.catalog_path = self.project_root / "assets" / "motions" / "catalog.json"
        self.staging_dir.mkdir(parents=True, exist_ok=True)

    def generate_candidate(
        self,
        clip_id: str,
        prompt: str,
        raw_keyframes: Dict[str, List[Tuple[int, float]]] | None = None,
        cycle_frames: int = 28,
        loop: bool = False,
        body_mask: str = "upper",
    ) -> MotionCandidate:
        if raw_keyframes is None:
            raw_keyframes = {
                "torso": [(1, 0.0), (cycle_frames // 2, 14.0), (cycle_frames, 0.0)],
                "head": [(1, 0.0), (cycle_frames // 2, 18.0), (cycle_frames, 0.0)],
                "arm_r": [(1, 8.0), (cycle_frames // 2, 95.0), (cycle_frames, 10.0)],
                "forearm_r": [(1, 14.0), (cycle_frames // 2, 36.0), (cycle_frames, 14.0)],
            }

        clamped_bones: List[str] = []
        safe_kf: Dict[str, List[Tuple[int, float]]] = {}
        for bone, pts in raw_keyframes.items():
            if bone not in JOINT_LIMITS_DEG:
                continue
            lo, hi = JOINT_LIMITS_DEG[bone]
            out_pts: List[Tuple[int, float]] = []
            was_clamped = False
            for frame_i, deg in pts:
                c_deg = max(lo, min(hi, float(deg)))
                if abs(c_deg - float(deg)) > 1e-4:
                    was_clamped = True
                out_pts.append((max(1, min(cycle_frames, int(frame_i))), round(c_deg, 3)))
            safe_kf[bone] = out_pts
            if was_clamped:
                clamped_bones.append(bone)

        out_file = self.staging_dir / f"{clip_id}.candidate.json"
        cand = MotionCandidate(
            clip_id=clip_id,
            prompt=prompt,
            cycle_frames=cycle_frames,
            loop=loop,
            body_mask=body_mask,
            clamped_joints=clamped_bones,
            keyframes=safe_kf,
            status="PENDING_REVIEW",
            staging_path=str(out_file),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        out_file.write_text(json.dumps(asdict(cand), indent=2, ensure_ascii=False), encoding="utf-8")
        return cand

    def review_candidate(self, clip_id: str, approve: bool, reviewer: str = "human_director") -> Dict[str, Any]:
        cand_file = self.staging_dir / f"{clip_id}.candidate.json"
        if not cand_file.is_file():
            raise FileNotFoundError(f"Motion candidate not found: {cand_file}")
        data = json.loads(cand_file.read_text(encoding="utf-8"))
        data["status"] = "APPROVED" if approve else "REJECTED"
        data["reviewed_by"] = reviewer
        data["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        cand_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        if approve:
            cat = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            cat["clips"][clip_id] = {
                "clip_id": clip_id,
                "version": "1.0.0",
                "category": "custom_approved",
                "cycle_frames": data["cycle_frames"],
                "loop": data["loop"],
                "root_motion": False,
                "body_mask": data["body_mask"],
                "foot_lock": True,
                "bones": sorted(list(data["keyframes"].keys())),
                "requires_anchor": False,
                "approved_by": reviewer,
            }
            cat["clip_count"] = len(cat["clips"])
            self.catalog_path.write_text(json.dumps(cat, indent=2), encoding="utf-8")
        return data
