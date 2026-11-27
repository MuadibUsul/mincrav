"""Songs-of-War 18-Clip Multi-Beat Martial-Arts & Acting `.bvh` Motion Foundry (`assets/motions/mocap_baked/`).

Generates 18 rich, multi-beat 24fps `.bvh` motion capture files authored with genuine biomechanical
phase cascades, weight shifts, and martial-arts timing on a single PC (zero external hardware),
and registers all 18 clips in `assets/motions/catalog.json` so both VSDL scripts and BVH retargeters
can invoke them natively!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _min_jerk(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _eval_kfs(pts: List[Tuple[int, float]], n_frames: int) -> List[float]:
    if not pts:
        return [0.0] * n_frames
    s_pts = sorted(pts, key=lambda x: x[0])
    out = [s_pts[0][1]] * n_frames
    for idx in range(len(s_pts) - 1):
        fa, va = s_pts[idx]
        fb, vb = s_pts[idx + 1]
        span = max(1, fb - fa)
        for f in range(max(0, fa), min(n_frames, fb + 1)):
            u = _min_jerk((f - fa) / float(span))
            out[f] = va + (vb - va) * u
    for f in range(s_pts[-1][0], n_frames):
        if 0 <= f < n_frames:
            out[f] = s_pts[-1][1]
    return out


# Standard 8-joint BVH hierarchy matching `bvh_retargeter.py` (`Hips, Spine, Head, LeftArm, LeftForeArm, RightArm, RightForeArm, LeftUpLeg, LeftLeg, RightUpLeg, RightLeg`)
_BVH_HEADER_TEMPLATE = """HIERARCHY
ROOT Hips
{{
  OFFSET 0.00 67.50 0.00
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {{
    OFFSET 0.00 12.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Head
    {{
      OFFSET 0.00 55.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {{
        OFFSET 0.00 22.00 0.00
      }}
    }}
    JOINT LeftArm
    {{
      OFFSET -33.75 48.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftForeArm
      {{
        OFFSET 0.00 -30.94 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {{
          OFFSET 0.00 -33.75 0.00
        }}
      }}
    }}
    JOINT RightArm
    {{
      OFFSET 33.75 48.00 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT RightForeArm
      {{
        OFFSET 0.00 -30.94 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        End Site
        {{
          OFFSET 0.00 -33.75 0.00
        }}
      }}
    }}
  }}
  JOINT LeftUpLeg
  {{
    OFFSET -11.25 0.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {{
      OFFSET 0.00 -33.75 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {{
        OFFSET 0.00 -33.75 0.00
      }}
    }}
  }}
  JOINT RightUpLeg
  {{
    OFFSET 11.25 0.00 0.00
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightLeg
    {{
      OFFSET 0.00 -33.75 0.00
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {{
        OFFSET 0.00 -33.75 0.00
      }}
    }}
  }}
}}
MOTION
Frames: {frames}
Frame Time: {frame_time:.6f}
"""


SOW_MARTIAL_BVH_SPECS: Dict[str, Dict[str, Any]] = {
    "sow_draw_greatsword": {
        "frames": 34, "category": "combat", "foot_lock": True, "body_mask": "upper",
        "kfs": {
            "Spine_X": [(0, 2), (12, 12), (20, -14), (33, -6)],
            "Spine_Y": [(0, 0), (12, -22), (22, 26), (33, 8)],
            "RightArm_X": [(0, 12), (11, 152), (16, 158), (24, 48), (33, 28)],
            "RightArm_Z": [(0, -6), (12, 28), (24, -28), (33, -10)],
            "RightForeArm_X": [(0, 18), (12, 112), (24, 22), (33, 26)],
            "Head_Y": [(0, 0), (12, 16), (24, -18), (33, -6)],
        },
    },
    "sow_whirlwind_3hit": {
        "frames": 48, "category": "combat", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_Y": [(0, -24), (12, 38), (24, -42), (36, 44), (47, 0)],
            "Spine_X": [(0, 8), (12, -16), (24, -12), (36, -24), (47, -6)],
            "RightArm_X": [(0, 96), (12, 42), (22, 118), (34, 34), (47, 26)],
            "RightArm_Z": [(0, -32), (12, 26), (22, 34), (34, -28), (47, -8)],
            "RightForeArm_X": [(0, 44), (12, 16), (22, 52), (34, 14), (47, 24)],
            "LeftUpLeg_X": [(0, 16), (18, 34), (36, 28), (47, 14)],
            "LeftLeg_X": [(0, -22), (18, -40), (47, -18)],
        },
    },
    "sow_parry_spin_riposte": {
        "frames": 36, "category": "combat", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_Y": [(0, 0), (9, -34), (18, -12), (26, 36), (35, 6)],
            "Spine_X": [(0, -4), (9, 12), (26, -22), (35, -6)],
            "RightArm_X": [(0, 32), (9, 108), (18, 126), (26, 40), (35, 24)],
            "RightArm_Z": [(0, -8), (9, 28), (18, -30), (26, 18), (35, -8)],
            "RightForeArm_X": [(0, 26), (9, 64), (26, 16), (35, 24)],
            "LeftArm_X": [(0, 24), (9, 76), (26, 36), (35, 22)],
        },
    },
    "sow_shield_bash_lunge": {
        "frames": 28, "category": "combat", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_X": [(0, 10), (8, 18), (15, -26), (27, -8)],
            "Spine_Y": [(0, -18), (8, -28), (15, 24), (27, 4)],
            "LeftArm_X": [(0, 52), (8, 44), (15, 92), (27, 58)],
            "LeftArm_Z": [(0, -12), (15, 16), (27, -14)],
            "LeftForeArm_X": [(0, 42), (15, 24), (27, 38)],
            "RightArm_X": [(0, 24), (15, -18), (27, 20)],
        },
    },
    "sow_acrobatic_roll": {
        "frames": 30, "category": "combat", "foot_lock": False, "body_mask": "full",
        "kfs": {
            "Hips_Ypos": [(0, 67.5), (8, 38.0), (15, 28.0), (22, 44.0), (29, 67.5)],
            "Spine_X": [(0, -12), (10, -68), (20, -42), (29, -8)],
            "Head_X": [(0, -8), (12, -38), (29, -4)],
            "LeftUpLeg_X": [(0, 24), (12, 78), (29, 16)],
            "LeftLeg_X": [(0, -32), (12, -96), (29, -20)],
            "RightUpLeg_X": [(0, 18), (12, 74), (29, 14)],
            "RightLeg_X": [(0, -26), (12, -92), (29, -18)],
            "LeftArm_X": [(0, 32), (10, 96), (29, 24)],
            "RightArm_X": [(0, 32), (10, 96), (29, 24)],
        },
    },
    "sow_sparta_kick": {
        "frames": 28, "category": "combat", "foot_lock": False, "body_mask": "full",
        "kfs": {
            "Spine_X": [(0, -4), (8, -12), (14, 24), (27, -4)],
            "RightUpLeg_X": [(0, 0), (7, 42), (13, 98), (17, 94), (27, 0)],
            "RightLeg_X": [(0, -10), (7, -78), (13, -8), (17, -12), (27, -10)],
            "LeftArm_X": [(0, 24), (13, 68), (27, 22)],
            "RightArm_X": [(0, 24), (13, -24), (27, 22)],
        },
    },
    "sow_clash_struggle": {
        "frames": 40, "category": "combat", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_X": [(0, -16), (10, -22), (20, -18), (30, -24), (39, -14)],
            "RightArm_X": [(0, 78), (10, 84), (20, 76), (30, 86), (39, 74)],
            "RightForeArm_X": [(0, 46), (15, 52), (30, 44), (39, 46)],
            "LeftArm_X": [(0, 74), (15, 80), (30, 72), (39, 70)],
            "Head_X": [(0, 8), (12, 12), (24, 6), (39, 8)],
        },
    },
    "sow_kneel_exhausted": {
        "frames": 44, "category": "acting", "foot_lock": False, "body_mask": "full",
        "kfs": {
            "Hips_Ypos": [(0, 67.5), (16, 40.0), (43, 40.0)],
            "Spine_X": [(0, -6), (16, -28), (28, -22), (43, -28)],
            "Head_X": [(0, -4), (18, -24), (30, -16), (43, -22)],
            "LeftUpLeg_X": [(0, 10), (16, 82), (43, 82)],
            "LeftLeg_X": [(0, -14), (16, -86), (43, -86)],
            "RightUpLeg_X": [(0, -6), (16, -12), (43, -12)],
            "RightLeg_X": [(0, -12), (16, -92), (43, -92)],
            "RightArm_X": [(0, 22), (16, 54), (43, 52)],
        },
    },
    "sow_rally_war_cry": {
        "frames": 38, "category": "acting", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_X": [(0, -6), (10, -18), (18, 18), (30, 14), (37, -4)],
            "Head_X": [(0, -2), (10, -14), (18, 22), (30, 18), (37, 0)],
            "RightArm_X": [(0, 24), (10, 12), (18, 158), (30, 152), (37, 32)],
            "RightArm_Z": [(0, -8), (18, -18), (37, -8)],
            "LeftArm_X": [(0, 18), (18, 62), (30, 56), (37, 20)],
        },
    },
    "sow_dramatic_monologue": {
        "frames": 56, "category": "acting", "foot_lock": True, "body_mask": "upper",
        "kfs": {
            "Spine_X": [(0, -2), (16, -8), (34, -4), (55, -2)],
            "Spine_Y": [(0, -4), (18, 10), (38, -8), (55, 0)],
            "Head_Y": [(0, -6), (16, 12), (36, -10), (55, -2)],
            "Head_X": [(0, 0), (16, -6), (34, 4), (55, 0)],
            "RightArm_X": [(0, 14), (16, 58), (28, 44), (42, 66), (55, 18)],
            "RightForeArm_X": [(0, 20), (16, 48), (28, 28), (42, 42), (55, 22)],
            "LeftArm_X": [(0, 10), (24, 34), (44, 26), (55, 12)],
        },
    },
    "sow_dual_blade_flurry": {
        "frames": 36, "category": "combat", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_Y": [(0, -22), (9, 28), (18, -30), (27, 32), (35, 0)],
            "RightArm_X": [(0, 110), (9, 36), (18, 24), (27, 104), (35, 34)],
            "LeftArm_X": [(0, 28), (9, 108), (18, 38), (27, 28), (35, 30)],
            "RightForeArm_X": [(0, 42), (9, 18), (27, 46), (35, 24)],
            "LeftForeArm_X": [(0, 24), (9, 44), (18, 18), (35, 24)],
        },
    },
    "sow_archery_rapid_volley": {
        "frames": 36, "category": "combat", "foot_lock": True, "body_mask": "upper",
        "kfs": {
            "Spine_Y": [(0, -34), (35, -32)],
            "Head_Y": [(0, 28), (35, 26)],
            "LeftArm_X": [(0, 88), (16, 90), (20, 94), (35, 86)],
            "RightArm_X": [(0, 38), (12, 94), (16, 72), (26, 94), (30, 70), (35, 42)],
            "RightForeArm_X": [(0, 32), (12, 102), (16, 30), (26, 102), (30, 30), (35, 34)],
        },
    },
    "sow_arcane_nova_burst": {
        "frames": 42, "category": "combat", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_X": [(0, -14), (16, -24), (24, 22), (41, -4)],
            "Head_X": [(0, -10), (16, -18), (24, 26), (41, 0)],
            "LeftArm_X": [(0, 46), (16, 28), (24, 134), (41, 32)],
            "LeftArm_Z": [(0, 12), (16, 26), (24, -38), (41, 6)],
            "RightArm_X": [(0, 46), (16, 28), (24, 134), (41, 32)],
            "RightArm_Z": [(0, -12), (16, -26), (24, 38), (41, -6)],
        },
    },
    "sow_sword_plant_oath": {
        "frames": 42, "category": "acting", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_X": [(0, -4), (12, 12), (20, -18), (41, -12)],
            "RightArm_X": [(0, 32), (12, 128), (20, 68), (41, 68)],
            "RightForeArm_X": [(0, 24), (12, 48), (20, 36), (41, 36)],
            "LeftArm_X": [(0, 20), (12, 98), (20, 66), (41, 66)],
            "Head_X": [(0, 0), (20, -14), (32, 4), (41, 2)],
        },
    },
    "sow_defeat_stagger_fall": {
        "frames": 38, "category": "combat", "foot_lock": False, "body_mask": "full",
        "kfs": {
            "Hips_Ypos": [(0, 67.5), (14, 62.0), (28, 34.0), (37, 26.0)],
            "Spine_X": [(0, 0), (8, 22), (22, -32), (37, -48)],
            "Head_X": [(0, 0), (8, 18), (24, -26), (37, -34)],
            "LeftArm_X": [(0, 24), (10, 64), (28, 42), (37, 38)],
            "RightArm_X": [(0, 24), (10, 58), (28, 36), (37, 32)],
            "LeftUpLeg_X": [(0, 0), (24, 68), (37, 74)],
            "LeftLeg_X": [(0, -8), (24, -84), (37, -88)],
        },
    },
    "sow_stealth_assassin_creep": {
        "frames": 32, "category": "locomotion", "foot_lock": True, "body_mask": "full",
        "kfs": {
            "Spine_X": [(0, -22), (16, -25), (31, -22)],
            "Head_Y": [(0, -14), (16, 14), (31, -14)],
            "LeftArm_X": [(0, 36), (16, 18), (31, 36)],
            "RightArm_X": [(0, 22), (16, 42), (31, 22)],
        },
    },
    "sow_victory_blade_flourish": {
        "frames": 38, "category": "acting", "foot_lock": True, "body_mask": "upper",
        "kfs": {
            "Spine_Y": [(0, 0), (12, 18), (24, -16), (37, -6)],
            "RightArm_X": [(0, 34), (10, 124), (20, 64), (28, 18), (37, 14)],
            "RightArm_Z": [(0, -8), (10, -28), (20, 22), (37, -10)],
            "RightForeArm_X": [(0, 24), (10, 58), (20, 82), (37, 20)],
        },
    },
    "sow_point_blade_challenge": {
        "frames": 34, "category": "acting", "foot_lock": True, "body_mask": "upper",
        "kfs": {
            "Spine_Y": [(0, 0), (14, -22), (33, -20)],
            "Head_Y": [(0, 0), (14, 20), (33, 18)],
            "RightArm_X": [(0, 22), (10, 18), (16, 92), (33, 90)],
            "RightForeArm_X": [(0, 28), (16, 4), (33, 4)],
            "LeftArm_X": [(0, 16), (16, -12), (33, -10)],
        },
    },
}


def build_and_register_martial_bvh_pack(project_root: Path = PROJECT_ROOT) -> List[str]:
    """Write all 18 multi-beat `.bvh` files to `assets/motions/mocap_baked/` & sync `assets/motions/catalog.json`."""
    out_dir = project_root / "assets" / "motions" / "mocap_baked"
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = 24
    dt = 1.0 / float(fps)

    # 36 scalar channels per frame:
    # Hips (Xpos, Ypos, Zpos, Zrot, Xrot, Yrot),
    # Spine, Head, LeftArm, LeftForeArm, RightArm, RightForeArm, LeftUpLeg, LeftLeg, RightUpLeg, RightLeg (each Z, X, Y)
    joint_order = [
        "Hips", "Spine", "Head", "LeftArm", "LeftForeArm",
        "RightArm", "RightForeArm", "LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg",
    ]

    built_ids: List[str] = []
    for clip_id, spec in SOW_MARTIAL_BVH_SPECS.items():
        nf = int(spec["frames"])
        kfs: Dict[str, List[Tuple[int, float]]] = spec["kfs"]
        x_pos = _eval_kfs(kfs.get("Hips_Xpos", [(0, 0.0)]), nf)
        y_pos = _eval_kfs(kfs.get("Hips_Ypos", [(0, 67.5)]), nf)
        z_pos = _eval_kfs(kfs.get("Hips_Zpos", [(0, 0.0)]), nf)

        j_curves: Dict[Tuple[str, str], List[float]] = {}
        for jn in joint_order:
            for ax_lbl in ("Z", "X", "Y"):
                j_curves[(jn, ax_lbl)] = _eval_kfs(kfs.get(f"{jn}_{ax_lbl}", []), nf)

        lines = [_BVH_HEADER_TEMPLATE.format(frames=nf, frame_time=dt).rstrip()]
        for f in range(nf):
            row = [f"{x_pos[f]:.3f}", f"{y_pos[f]:.3f}", f"{z_pos[f]:.3f}"]
            for jn in joint_order:
                row.append(f"{j_curves[(jn, 'Z')][f]:.3f}")
                row.append(f"{j_curves[(jn, 'X')][f]:.3f}")
                row.append(f"{j_curves[(jn, 'Y')][f]:.3f}")
            lines.append(" ".join(row))

        bvh_file = out_dir / f"{clip_id}.bvh"
        bvh_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        built_ids.append(clip_id)

    cat_path = project_root / "assets" / "motions" / "catalog.json"
    if cat_path.is_file():
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        clips_db = cat.setdefault("clips", {})
        for clip_id, spec in SOW_MARTIAL_BVH_SPECS.items():
            clips_db[clip_id] = {
                "clip_id": clip_id,
                "version": "1.0.0",
                "category": spec["category"],
                "rig_profile": "voxel_humanoid_v1",
                "cycle_frames": int(spec["frames"]),
                "loop": False,
                "root_motion": not bool(spec["foot_lock"]),
                "body_mask": spec["body_mask"],
                "foot_lock": bool(spec["foot_lock"]),
                "bvh_source": f"assets/motions/mocap_baked/{clip_id}.bvh",
                "bones": ["pelvis", "torso", "head", "arm_l", "forearm_l", "arm_r", "forearm_r", "leg_l", "leg_r"],
                "requires_anchor": False,
            }
        cat_path.write_text(json.dumps(cat, indent=2), encoding="utf-8")

    return built_ids


if __name__ == "__main__":
    ids = build_and_register_martial_bvh_pack()
    print(f"MARTIAL_BVH_PACK_READY: count={len(ids)}", flush=True)
