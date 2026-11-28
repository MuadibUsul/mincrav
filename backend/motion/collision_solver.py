"""Universal Character-Environment De-Penetration & Grounding Solver (ADR-010 Blender Safe).

Automatically resolves floor grounding (`z = floor_z + contact_margin`), headroom (`>= 1.88m`),
horizontal clearance (`>= 0.40m` from walls/trunks/glitch blocks), intermediate walking path waypoints,
and actor-vs-actor separation before skeletal actions & Foot IK are baked.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from backend.motion.stance_registry import resolve_clip_stance

_IGNORE_NAME_TOKENS = (
    "Cinema_",
    "DP_",
    "Sky",
    "Horizon",
    "Mist_Domain",
    "Weather_",
    "WFX_",
    "VoidAbyss",
    "CodeAbyss",
    "prop_lantern",
    "prop_torch",
    "prop_scavenger_halo",
    "prop_filter_eye_shard",
    "prop_green_digit_stream",
)


def _build_static_obstacle_bvhs(
    bpy_mod: Any,
    scene: Any,
    depsgraph: Any,
) -> List[Tuple[str, Any]]:
    from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]

    rig_children = {
        obj
        for arm in scene.objects
        if arm.type == "ARMATURE"
        for obj in scene.objects
        if obj.parent == arm
    }
    bvhs: List[Tuple[str, Any]] = []
    for obj in scene.objects:
        if obj.type != "MESH" or not obj.visible_get() or obj in rig_children:
            continue
        if any(tok in obj.name for tok in _IGNORE_NAME_TOKENS):
            continue
        if obj.get("semantic_role") in (
            "voxel_vfx",
            "equipped_prop",
            "interactive_light",
            "environment_decor",
            "stage_25d_plane",
            "vfx_atmosphere",
            "sky_dome",
            "anime_lineart",
            "normal_transfer_proxy",
        ):
            continue
        try:
            eval_obj = obj.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            mw = eval_obj.matrix_world
            verts = [mw @ v.co for v in mesh.vertices]
            polys = [p.vertices[:] for p in mesh.polygons]
            eval_obj.to_mesh_clear()
            if verts and polys:
                bvhs.append((obj.name, BVHTree.FromPolygons(verts, polys)))
        except Exception:
            continue
    return bvhs


def _evaluate_candidate_spot(
    bvhs: List[Tuple[str, Any]],
    cx: float,
    cy: float,
    script_z: float,
    min_horiz_clear: float,
    allow_step_up: float,
) -> Tuple[bool, float]:
    """Return `(is_clear, safe_floor_z)` for a candidate `(cx, cy)` world coordinate."""
    from mathutils import Vector  # type: ignore[import-not-found]

    # 1. Downward floor raycast across `bvhs` (ignores character/FX meshes completely)
    ray_start = Vector((cx, cy, script_z + 2.4))
    ray_dir = Vector((0.0, 0.0, -1.0))
    best_floor_z: Optional[float] = None
    best_floor_dist = 1e9
    for _name, bvh in bvhs:
        loc, norm, _idx, dist = bvh.ray_cast(ray_start, ray_dir, 6.0)
        if loc is not None and norm is not None and norm.z > 0.65:
            z_diff = loc.z - script_z
            if -0.45 <= z_diff <= allow_step_up and dist < best_floor_dist:
                best_floor_dist = dist
                best_floor_z = float(loc.z)

    if best_floor_z is None:
        return False, script_z

    # 2. Vertical headroom clearance (`>= 1.88m` above floor)
    up_start = Vector((cx, cy, best_floor_z + 0.08))
    up_dir = Vector((0.0, 0.0, 1.0))
    for _name, bvh in bvhs:
        loc_u, _nu, _iu, dist_u = bvh.ray_cast(up_start, up_dir, 1.88)
        if loc_u is not None and dist_u < 1.86:
            return False, best_floor_z

    # 3. Horizontal body-cylinder wall/trunk/block clearance across torso & head heights
    for probe_h in (0.36, 0.85, 1.35, 1.72):
        pt = Vector((cx, cy, best_floor_z + probe_h))
        for _name, bvh in bvhs:
            n_loc, n_norm, _ni, n_dist = bvh.find_nearest(pt, min_horiz_clear)
            if n_loc is not None and n_dist < min_horiz_clear:
                # Ignore floor surface right under probe if normal points mostly upward
                if n_norm is not None and n_norm.z > 0.72 and n_loc.z <= best_floor_z + 0.14:
                    continue
                return False, best_floor_z

    return True, round(best_floor_z, 4)


def _find_nearest_clear_point(
    bvhs: List[Tuple[str, Any]],
    tx: float,
    ty: float,
    tz: float,
    min_horiz_clear: float,
    allow_step_up: float,
    occupied_xy: List[Tuple[float, float]],
    actor_sep: float = 1.15,
) -> Tuple[float, float, float]:
    def _far_enough_from_actors(px: float, py: float) -> bool:
        return all(math.hypot(px - ox, py - oy) >= actor_sep for ox, oy in occupied_xy)

    radii = (0.0, 0.14, 0.28, 0.42, 0.56, 0.72, 0.90, 1.12, 1.35, 1.60)
    for r in radii:
        n_ang = 1 if r == 0.0 else 16
        for ai in range(n_ang):
            ang = (2.0 * math.pi * ai) / float(n_ang)
            cx = tx + r * math.cos(ang)
            cy = ty + r * math.sin(ang)
            if not _far_enough_from_actors(cx, cy):
                continue
            ok, fz = _evaluate_candidate_spot(bvhs, cx, cy, tz, min_horiz_clear, allow_step_up)
            if ok:
                return round(cx, 4), round(cy, 4), fz
    return round(tx, 4), round(ty, 4), round(tz, 4)


def resolve_character_environment_clearance(
    bpy_mod: Any,
    scene: Any,
    characters_manifest: List[Dict[str, Any]],
    fps: int = 24,
) -> None:
    """Adjust character root placement & walking paths in-place so rigs never clip geometry or float."""
    _ = fps
    if not characters_manifest:
        return

    bpy_mod.context.view_layer.update()
    deps = bpy_mod.context.evaluated_depsgraph_get()
    bvhs = _build_static_obstacle_bvhs(bpy_mod, scene, deps)
    if not bvhs:
        return

    occupied_start_xy: List[Tuple[float, float]] = []
    occupied_end_xy: List[Tuple[float, float]] = []

    for ch in characters_manifest:
        if ch.get("mounted_on"):
            continue
        pos = [float(v) for v in (ch.get("position") or [0.0, 0.0, 0.0])]
        actions = ch.get("actions") or []
        p_clip = str(actions[0]["clip"]) if actions else "idle"
        stance = resolve_clip_stance(p_clip)
        # Skip flying / hovering entities elevated intentionally above ground
        if stance.mode == "airborne" and pos[2] >= 0.65:
            occupied_start_xy.append((pos[0], pos[1]))
            continue

        min_clear = stance.min_env_clearance_m
        allow_up = 0.85 if (pos[2] > 0.05 or p_clip == "jump_hop") else 0.45

        prior_start_xy = list(occupied_start_xy)
        prior_end_xy = list(occupied_end_xy)
        sx, sy, sz = _find_nearest_clear_point(
            bvhs, pos[0], pos[1], pos[2], min_clear, allow_up, prior_start_xy
        )
        ch["position"] = [sx, sy, sz]
        occupied_start_xy.append((sx, sy))

        # De-penetrate sparse control points along pre-baked walking trajectories (`locomotion_physics`) & `move_to`!
        loco = ch.get("locomotion_physics")
        if isinstance(loco, dict) and isinstance(loco.get("root_positions"), list) and loco["root_positions"]:
            r_pts = loco["root_positions"]
            n_r = len(r_pts)
            ctrl_idxs = sorted({0, max(0, n_r // 3), max(0, (2 * n_r) // 3), n_r - 1})
            ctrl_offsets: List[Tuple[int, float, float]] = []
            for ci in ctrl_idxs:
                rx, ry, rz = float(r_pts[ci][1]), float(r_pts[ci][2]), float(r_pts[ci][3])
                if ci == 0:
                    cx, cy = sx, sy
                else:
                    occ = prior_end_xy if ci == n_r - 1 else []
                    ref_z = pos[2] if abs(rz - pos[2]) > 0.55 else rz
                    cx, cy, _cz = _find_nearest_clear_point(bvhs, rx, ry, ref_z, min_clear, allow_up, occ)
                ctrl_offsets.append((ci, cx - rx, cy - ry))
            for idx_k, row in enumerate(r_pts):
                dx_k, dy_k = ctrl_offsets[-1][1], ctrl_offsets[-1][2]
                for seg_i in range(len(ctrl_offsets) - 1):
                    i0, dx0, dy0 = ctrl_offsets[seg_i]
                    i1, dx1, dy1 = ctrl_offsets[seg_i + 1]
                    if i0 <= idx_k <= i1:
                        u_k = (idx_k - i0) / float(max(1, i1 - i0))
                        dx_k = dx0 + (dx1 - dx0) * u_k
                        dy_k = dy0 + (dy1 - dy0) * u_k
                        break
                row[1] = round(float(row[1]) + dx_k, 4)
                row[2] = round(float(row[2]) + dy_k, 4)
                _ok, wz = _evaluate_candidate_spot(bvhs, float(row[1]), float(row[2]), pos[2], 0.12, allow_up)
                row[3] = wz if _ok else sz
            occupied_end_xy.append((float(r_pts[-1][1]), float(r_pts[-1][2])))
        elif ch.get("move_to") is not None:
            mpos = [float(v) for v in ch["move_to"]]
            ex, ey, ez = _find_nearest_clear_point(
                bvhs, mpos[0], mpos[1], mpos[2], min_clear, allow_up, prior_end_xy
            )
            ch["move_to"] = [ex, ey, ez]
            occupied_end_xy.append((ex, ey))
        else:
            occupied_end_xy.append((sx, sy))
