from pathlib import Path
from typing import Dict, List

from backend.motion.inertial_mixer import _arm_keepout_margin, _eval_arm_fk, enforce_upper_limb_self_clearance


def test_upper_limb_self_clearance_pushes_penetrating_arm_out() -> None:
    px = 1.0 / 16.0
    frame_end = 12
    # Test both chest cross-bend AND overhead chop (`r0 > 90 deg`)
    bone_rot: Dict[str, Dict[int, List[float]]] = {
        "arm_r": {0: [72.0] * 6 + [112.0] * 6, 1: [0.0] * frame_end, 2: [-24.0] * 6 + [24.0] * 6},
        "forearm_r": {0: [78.0] * 6 + [40.0] * 6},
        "arm_l": {0: [-46.0] * frame_end, 1: [76.0] * frame_end, 2: [-14.0] * frame_end},
        "forearm_l": {0: [52.0] * frame_end},
    }
    enforce_upper_limb_self_clearance(bone_rot, frame_end)

    for i in range(frame_end):
        sh_r = (6.0 * px, 0.0, 23.5 * px)
        pts_r = _eval_arm_fk(sh_r, bone_rot["arm_r"][0][i], bone_rot["arm_r"][1][i], bone_rot["arm_r"][2][i], bone_rot["forearm_r"][0][i], px)
        assert _arm_keepout_margin(pts_r, px) >= 0.0, f"Frame {i} right arm penetrates Torso/Head: {pts_r}"

        sh_l = (-6.0 * px, 0.0, 23.5 * px)
        pts_l = _eval_arm_fk(sh_l, bone_rot["arm_l"][0][i], bone_rot["arm_l"][1][i], bone_rot["arm_l"][2][i], bone_rot["forearm_l"][0][i], px)
        assert _arm_keepout_margin(pts_l, px) >= 0.0, f"Frame {i} left arm penetrates Torso/Head: {pts_l}"


def test_oak_tree_canopy_and_glitch_core_clearances() -> None:
    from backend.world.chunk_world_generator import ChunkWorldBuilder

    cwb = ChunkWorldBuilder(seed=42)
    cwb.stamp_oak_tree(tx=0, base_y=64, tz=0, height=5, leafless=False)
    leaf_ys = [y for (_x, y, _z), (bname, _pr) in cwb.blocks.items() if "leaves" in bname]
    assert min(leaf_ys) >= 67, f"Lowest leaves must be >=3m above ground (y>=67), got {min(leaf_ys)}"

    cwb2 = ChunkWorldBuilder(seed=42)
    cwb2.stamp_missing_glitch_corruption(gx=0, gy=63, gz=0, radius=2)
    raised_glitch = [(x, y, z) for (x, y, z) in cwb2.blocks if y == 64]
    assert raised_glitch == [(0, 64, 0)], f"Only 1x1 central glitch core should sit at y=64, got {raised_glitch}"
