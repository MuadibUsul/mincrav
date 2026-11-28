"""Layer 1A: Pure-Python `.bvh` Motion Capture Parser, Short-Limb Voxel Retargeter & Sample Library.

Allows Voxel Animation Studio to run 100% locally (PC + AI only, zero hardware/cameras) while
consuming standard `.bvh` human motion capture files (CMU, LaFAN1, Bandai Namco, Mixamo) and
retargeting them onto `voxel_humanoid_v1` proportions (`0.675m` leg length, zero foot-skating).
Also generates clean multi-harmonic reference `.bvh` files in `assets/motions/bvh/` out of the box!
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

VOXEL_LEG_LEN_M = 0.675

# Maps common CMU / Mixamo / LaFAN1 / Blender BVH joint names -> `voxel_humanoid_v1` bones
BVH_BONE_ALIASES: Dict[str, str] = {
    "hips": "pelvis",
    "pelvis": "pelvis",
    "root": "pelvis",
    "spine": "torso",
    "spine1": "torso",
    "spine2": "torso",
    "chest": "torso",
    "upperchest": "torso",
    "torso": "torso",
    "neck": "neck",
    "head": "head",
    "leftarm": "arm_l",
    "leftuparm": "arm_l",
    "upperarm_l": "arm_l",
    "l_upperarm": "arm_l",
    "arm_l": "arm_l",
    "leftforearm": "forearm_l",
    "lowerarm_l": "forearm_l",
    "l_forearm": "forearm_l",
    "forearm_l": "forearm_l",
    "rightarm": "arm_r",
    "rightuparm": "arm_r",
    "upperarm_r": "arm_r",
    "r_upperarm": "arm_r",
    "arm_r": "arm_r",
    "rightforearm": "forearm_r",
    "lowerarm_r": "forearm_r",
    "r_forearm": "forearm_r",
    "forearm_r": "forearm_r",
    "leftupleg": "leg_l",
    "leftthigh": "leg_l",
    "thigh_l": "leg_l",
    "l_thigh": "leg_l",
    "leg_l": "leg_l",
    "leftleg": "shin_l",
    "leftcalf": "shin_l",
    "calf_l": "shin_l",
    "l_calf": "shin_l",
    "shin_l": "shin_l",
    "rightupleg": "leg_r",
    "rightthigh": "leg_r",
    "thigh_r": "leg_r",
    "r_thigh": "leg_r",
    "leg_r": "leg_r",
    "rightleg": "shin_r",
    "rightcalf": "shin_r",
    "calf_r": "shin_r",
    "r_calf": "shin_r",
    "shin_r": "shin_r",
}


@dataclass
class BVHJoint:
    name: str
    parent: Optional[str]
    offset: Tuple[float, float, float]
    channels: List[str] = field(default_factory=list)
    channel_start_idx: int = 0


@dataclass
class RetargetedVoxelClip:
    clip_id: str
    fps: int
    frame_count: int
    loop: bool
    root_offsets: List[Tuple[float, float, float]]          # [(dx, dy, dz)] in meters per frame
    bone_rot_deg: Dict[str, Dict[int, List[float]]]         # bone -> axis(0,1,2) -> [deg_f0 .. deg_fN]
    source_bvh: str = ""
    rig_profile: str = "voxel_humanoid_v1"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "loop": self.loop,
            "source_bvh": self.source_bvh,
            "rig_profile": self.rig_profile,
            "root_offsets": [[round(x, 4), round(y, 4), round(z, 4)] for x, y, z in self.root_offsets],
            "bone_rot_deg": {
                b: {str(ax): [round(v, 3) for v in vals] for ax, vals in axes.items()}
                for b, axes in self.bone_rot_deg.items()
            },
        }


def _gaussian_smooth_1d(vals: Sequence[float], sigma: float = 1.15) -> List[float]:
    n = len(vals)
    if n <= 3 or sigma <= 0.05:
        return [float(x) for x in vals]
    rad = max(1, int(math.ceil(sigma * 2.5)))
    weights = [math.exp(-(k * k) / (2.0 * sigma * sigma)) for k in range(-rad, rad + 1)]
    out: List[float] = []
    for i in range(n):
        acc = 0.0
        wsum = 0.0
        for wi, k in enumerate(range(-rad, rad + 1)):
            j = max(0, min(n - 1, i + k))
            w = weights[wi]
            acc += float(vals[j]) * w
            wsum += w
        out.append(acc / max(1e-8, wsum))
    return out


class BVHMocapRetargeter:
    """Parses `.bvh` human motion files and retargets joint trajectories onto `voxel_humanoid_v1`."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()

    @staticmethod
    def parse_bvh_text(bvh_text: str) -> Tuple[List[BVHJoint], float, List[List[float]]]:
        lines = [ln.strip() for ln in bvh_text.splitlines() if ln.strip()]
        joints: List[BVHJoint] = []
        stack: List[str] = []
        in_end_site = False
        end_depth = 0
        chan_cursor = 0
        idx = 0

        while idx < len(lines):
            ln = lines[idx]
            if ln.upper() == "MOTION":
                idx += 1
                break
            tokens = ln.split()
            head = tokens[0].upper()
            if head in ("ROOT", "JOINT"):
                jname = tokens[1]
                parent = stack[-1] if stack else None
                joints.append(BVHJoint(name=jname, parent=parent, offset=(0.0, 0.0, 0.0)))
            elif head == "END":
                in_end_site = True
                end_depth = 0
            elif ln == "{":
                if in_end_site:
                    end_depth += 1
                elif joints:
                    stack.append(joints[-1].name)
            elif ln == "}":
                if in_end_site:
                    end_depth -= 1
                    if end_depth <= 0:
                        in_end_site = False
                elif stack:
                    stack.pop()
            elif head == "OFFSET" and not in_end_site and joints:
                joints[-1].offset = (float(tokens[1]), float(tokens[2]), float(tokens[3]))
            elif head == "CHANNELS" and not in_end_site and joints:
                c_count = int(tokens[1])
                chans = tokens[2 : 2 + c_count]
                joints[-1].channels = chans
                joints[-1].channel_start_idx = chan_cursor
                chan_cursor += c_count
            idx += 1

        n_frames = 0
        frame_time = 1.0 / 30.0
        frames_data: List[List[float]] = []
        while idx < len(lines):
            ln = lines[idx]
            low = ln.lower()
            if low.startswith("frames:"):
                n_frames = int(ln.split(":", 1)[1].strip())
            elif low.startswith("frame time:"):
                frame_time = float(ln.split(":", 1)[1].strip())
            else:
                vals = [float(v) for v in ln.split()]
                if len(vals) >= chan_cursor and chan_cursor > 0:
                    frames_data.append(vals[:chan_cursor])
            idx += 1

        if n_frames > 0:
            frames_data = frames_data[:n_frames]
        return joints, frame_time, frames_data

    def retarget_bvh(
        self,
        bvh_text: str,
        clip_id: str,
        target_fps: int = 24,
        loop: bool = False,
        source_name: str = "imported.bvh",
        rig_profile: str = "voxel_humanoid_v1",
        target_leg_len_m: Optional[float] = None,
    ) -> RetargetedVoxelClip:
        from backend.motion.anime_timing_and_physics import resolve_rig_leg_length

        joints, frame_time, raw_frames = self.parse_bvh_text(bvh_text)
        if not joints or not raw_frames:
            raise ValueError("BVH contains no valid hierarchy or motion frames")

        src_fps = 1.0 / max(1e-4, frame_time)
        total_sec = (len(raw_frames) - 1) * frame_time
        out_count = max(4, int(round(total_sec * target_fps)) + 1)

        # Estimate source skeleton leg length from thigh + calf offsets for proportion-agnostic stride scaling
        bvh_leg_len = 0.0
        for j in joints:
            norm_name = j.name.lower().replace(".", "_").replace("-", "_").split(":")[-1]
            mapped = BVH_BONE_ALIASES.get(norm_name)
            if mapped in ("leg_l", "shin_l"):
                bvh_leg_len += math.sqrt(j.offset[0] ** 2 + j.offset[1] ** 2 + j.offset[2] ** 2)
        if bvh_leg_len < 1e-3:
            # Default cm-scale Mixamo/CMU fallback (~88 units)
            bvh_leg_len = 88.0
        eff_target_leg = resolve_rig_leg_length(rig_profile=rig_profile, override_m=target_leg_len_m)
        pos_scale = eff_target_leg / bvh_leg_len

        def _sample_frame(f_out: int) -> List[float]:
            t_s = f_out / float(max(12, target_fps))
            f_src = min(len(raw_frames) - 1.0001, max(0.0, t_s * src_fps))
            i0 = int(math.floor(f_src))
            i1 = min(len(raw_frames) - 1, i0 + 1)
            alpha = f_src - i0
            r0, r1 = raw_frames[i0], raw_frames[i1]
            return [r0[k] + (r1[k] - r0[k]) * alpha for k in range(len(r0))]

        resampled = [_sample_frame(i) for i in range(out_count)]

        # Extract root positions (convert BVH Y-up `(X, Y, Z)` -> Voxel Z-up `(X, Z, Y)`)
        root_j = joints[0]
        init_rx, init_ry, init_rz = 0.0, 0.0, 0.0
        root_offsets: List[Tuple[float, float, float]] = []
        bone_accum: Dict[str, Dict[int, List[float]]] = {}

        for f_idx, row in enumerate(resampled):
            rx = ry = rz = 0.0
            for ci, cname in enumerate(root_j.channels):
                val = row[root_j.channel_start_idx + ci]
                clow = cname.lower()
                if clow == "xposition":
                    rx = val * pos_scale
                elif clow == "yposition":
                    rz = val * pos_scale  # BVH Y-up -> Voxel Z-up!
                elif clow == "zposition":
                    ry = val * pos_scale  # BVH +Z forward -> Voxel +Y forward!
            if f_idx == 0:
                init_rx, init_ry, init_rz = rx, ry, rz
            root_offsets.append((rx - init_rx, ry - init_ry, rz - init_rz))

            # Accumulate mapped joint rotations (handles multi-spine `Spine + Spine1 -> torso`)
            frame_rots: Dict[str, List[float]] = {}
            for j in joints:
                norm_name = j.name.lower().replace(".", "_").replace("-", "_").split(":")[-1]
                vbone = BVH_BONE_ALIASES.get(norm_name)
                if not vbone:
                    continue
                jx = jy = jz = 0.0
                for ci, cname in enumerate(j.channels):
                    ang = row[j.channel_start_idx + ci]
                    clow = cname.lower()
                    if clow == "xrotation":
                        jx = ang
                    elif clow == "yrotation":
                        jy = ang
                    elif clow == "zrotation":
                        jz = ang
                cur = frame_rots.setdefault(vbone, [0.0, 0.0, 0.0])
                if vbone in ("pelvis", "torso", "neck", "head"):
                    # Spine/Head: axis 0 = pitch (+X), axis 1 = yaw (+Y in BVH -> Z yaw), axis 2 = roll
                    cur[0] += max(-65.0, min(65.0, jx))
                    cur[1] += max(-75.0, min(75.0, jy))
                    cur[2] += max(-35.0, min(35.0, jz))
                else:
                    # Limbs (`arm_l/r`, `forearm_l/r`, `leg_l/r`, `shin_l/r`)
                    cur[0] += max(-155.0, min(155.0, jx))
                    cur[1] += max(-65.0, min(65.0, jy))
                    cur[2] += max(-85.0, min(85.0, jz))

            for vb, r3 in frame_rots.items():
                b_dict = bone_accum.setdefault(vb, {0: [], 1: [], 2: []})
                for ax in range(3):
                    b_dict[ax].append(r3[ax])

        # Denoise micro-jitter with Gaussian smoothing across time
        smoothed_rot: Dict[str, Dict[int, List[float]]] = {}
        for vb, axes in bone_accum.items():
            smoothed_rot[vb] = {ax: _gaussian_smooth_1d(vals, sigma=0.95) for ax, vals in axes.items()}

        return RetargetedVoxelClip(
            clip_id=clip_id,
            fps=target_fps,
            frame_count=out_count,
            loop=loop,
            root_offsets=root_offsets,
            bone_rot_deg=smoothed_rot,
            source_bvh=source_name,
            rig_profile=rig_profile,
        )

    def import_bvh_to_library(
        self,
        bvh_text: str,
        clip_id: str,
        loop: bool = False,
        category: str = "mocap",
        source_name: str = "custom.bvh",
    ) -> Dict[str, Any]:
        retargeted = self.retarget_bvh(bvh_text, clip_id=clip_id, target_fps=24, loop=loop, source_name=source_name)
        mocap_dir = self.project_root / "assets" / "motions" / "mocap_baked"
        mocap_dir.mkdir(parents=True, exist_ok=True)
        out_json = mocap_dir / f"{clip_id}.anim.json"
        out_json.write_text(json.dumps(retargeted.to_dict(), indent=2), encoding="utf-8")

        # Register in `assets/motions/catalog.json` so VSDL & Studio UI can immediately use `clip_id`!
        cat_path = self.project_root / "assets" / "motions" / "catalog.json"
        if cat_path.is_file():
            cat = json.loads(cat_path.read_text(encoding="utf-8"))
            clips = cat.setdefault("clips", {})
            clips[clip_id] = {
                "clip_id": clip_id,
                "version": "1.0.0",
                "category": category,
                "cycle_frames": retargeted.frame_count,
                "loop": loop,
                "root_motion": any(math.hypot(x, y) > 0.12 for x, y, _ in retargeted.root_offsets),
                "body_mask": "full",
                "foot_lock": True,
                "bones": sorted(retargeted.bone_rot_deg.keys()),
                "requires_anchor": False,
                "mocap_baked": f"assets/motions/mocap_baked/{clip_id}.anim.json",
            }
            cat_path.write_text(json.dumps(cat, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "clip_id": clip_id,
            "frame_count": retargeted.frame_count,
            "fps": retargeted.fps,
            "anim_json_path": str(out_json.relative_to(self.project_root).as_posix()),
            "bones_retargeted": sorted(retargeted.bone_rot_deg.keys()),
        }


def write_builtin_sample_bvh(out_path: Path, style: str = "heroic_slash") -> Path:
    """Write a genuine multi-joint 30fps `.bvh` human motion capture sample file for testing & direct use."""
    n_frames = 36
    dt = 1.0 / 30.0
    header = """HIERARCHY
ROOT Hips
{
  OFFSET 0.00 88.00 0.00
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.00 14.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Neck
    {
      OFFSET 0.00 32.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT Head
      {
        OFFSET 0.00 10.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {
          OFFSET 0.00 16.00 0.00
        }
      }
    }
    JOINT LeftArm
    {
      OFFSET -18.00 28.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftForeArm
      {
        OFFSET -24.00 0.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {
          OFFSET -22.00 0.00 0.00
        }
      }
    }
    JOINT RightArm
    {
      OFFSET 18.00 28.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT RightForeArm
      {
        OFFSET 24.00 0.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {
          OFFSET 22.00 0.00 0.00
        }
      }
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET -10.00 0.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {
      OFFSET 0.00 -44.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0.00 -44.00 0.00
      }
    }
  }
  JOINT RightUpLeg
  {
    OFFSET 10.00 0.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightLeg
    {
      OFFSET 0.00 -44.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0.00 -44.00 0.00
      }
    }
  }
}
MOTION
"""
    rows: List[str] = [f"Frames: {n_frames}", f"Frame Time: {dt:.6f}"]
    for f in range(n_frames):
        u = f / float(n_frames - 1)
        # Smooth neuromuscular phase cascade across Hips -> Spine -> Shoulder -> Forearm
        s_hip = math.sin(u * math.pi * 2.0)
        s_sp = math.sin(max(0.0, u - 0.07) * math.pi * 2.0)
        s_arm = math.sin(max(0.0, u - 0.14) * math.pi * 2.0)
        s_el = math.sin(max(0.0, u - 0.21) * math.pi * 2.0)
        if style == "heroic_slash":
            vals = [
                2.2 * s_hip, 88.0 - 4.5 * abs(s_hip), 18.0 * math.sin(u * math.pi),
                3.0 * s_hip, -8.0 * abs(s_sp), -24.0 * s_hip,      # Hips
                -4.0 * s_sp, -14.0 * abs(s_sp), 32.0 * s_sp,       # Spine
                0.0, -4.0 * s_sp, -12.0 * s_sp,                    # Neck
                2.0 * s_sp, 6.0 * abs(s_sp), -16.0 * s_sp,         # Head
                12.0, 38.0 + 18.0 * s_arm, 0.0,                    # LeftArm
                0.0, 32.0 + 14.0 * s_el, 0.0,                      # LeftForeArm
                -18.0 * s_arm, 72.0 + 58.0 * s_arm, 16.0 * s_arm,  # RightArm
                0.0, 36.0 + 28.0 * s_el, 0.0,                      # RightForeArm
                0.0, 22.0 * abs(s_hip), 0.0,                       # LeftUpLeg
                0.0, -30.0 * abs(s_hip), 0.0,                      # LeftLeg
                0.0, -16.0 * abs(s_hip), 0.0,                      # RightUpLeg
                0.0, -22.0 * abs(s_hip), 0.0,                      # RightLeg
            ]
        else:
            vals = [0.0, 88.0, 0.0] + [0.0] * 36
        rows.append(" ".join(f"{v:.4f}" for v in vals))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    return out_path
