"""Blender 5.3 Raycast Occlusion Solver & 3D Scene/Pose/Interpenetration Inspector (`scene_inspector.py`).

Extracted from `backend/ber/executor.py` to keep BER modular and maintainable while strictly
honoring the Blender 5.3 stdlib + `bpy / mathutils` isolation boundary.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.ber.bvh_mesh_auditor import audit_scene_bvh_overlaps
from backend.diagnostics import drain_engine_warnings, record_engine_warning
from backend.physics.interpenetration_qa import evaluate_scene_interpenetration


def solve_camera_occlusion_pull_ratio(solid_env_objs: List[Any], cam_pos: Any, look_pos: Any) -> float:
    """Return required scalar pull-in ratio `s in [0.0, 0.85]` toward `look_pos` to clear solid static walls/trees."""
    ray = look_pos - cam_pos
    dist = float(ray.length)
    if dist <= 0.55:
        return 0.0
    direction = ray.normalized()
    max_check = dist - 0.42
    if max_check <= 0.12:
        return 0.0
    furthest_clear_d = 0.0

    for obj in solid_env_objs:
        try:
            inv = obj.matrix_world.inverted()
            orig_l = inv @ cam_pos
            target_l = inv @ (cam_pos + direction * max_check)
            dir_l = target_l - orig_l
            len_l = float(dir_l.length)
            if len_l <= 1e-5:
                continue
            hit, loc_l, _norm_l, _idx = obj.ray_cast(orig_l, dir_l.normalized(), distance=len_l)
            if hit:
                hit_w = obj.matrix_world @ loc_l
                d_w = float((hit_w - cam_pos).length)
                if d_w < max_check:
                    furthest_clear_d = max(furthest_clear_d, min(dist - 0.50, d_w + 0.22))
        except (AttributeError, RuntimeError, ValueError, TypeError) as exc:
            record_engine_warning("scene_inspector", "RAYCAST_PULL_FAILED", f"Failed occlusion raycast against {getattr(obj, 'name', '?')}", exc)
            continue

    if furthest_clear_d <= 1e-4:
        return 0.0
    return max(0.0, min(0.82, furthest_clear_d / dist))


def measure_background_bokeh_depth(
    solid_env_objs: List[Any],
    cam_pos: Any,
    subject_pos: Any,
    max_dist: float = 25.0,
) -> float:
    """Measure open clearance (m) BEHIND `subject_pos` along the camera optical axis for shallow-DoF Bokeh!"""
    ray = subject_pos - cam_pos
    dist_subj = float(ray.length)
    if dist_subj < 0.2:
        return 0.0
    fwd = ray.normalized()
    # Start probing 0.60m behind subject (clears subject geometry) up to `max_dist`
    probe_start = subject_pos + fwd * 0.60
    min_behind = float(max_dist)

    for obj in solid_env_objs:
        try:
            inv = obj.matrix_world.inverted()
            orig_l = inv @ probe_start
            end_l = inv @ (probe_start + fwd * max_dist)
            dir_l = end_l - orig_l
            len_l = float(dir_l.length)
            if len_l <= 1e-4:
                continue
            hit, loc_l, _norm_l, _idx = obj.ray_cast(orig_l, dir_l.normalized(), distance=len_l)
            if hit:
                hit_w = obj.matrix_world @ loc_l
                d_b = float((hit_w - subject_pos).length)
                if d_b >= 0.45:
                    min_behind = min(min_behind, d_b)
        except (AttributeError, RuntimeError, ValueError, TypeError) as exc:
            record_engine_warning("scene_inspector", "RAYCAST_PULL_FAILED", f"Failed occlusion raycast against {getattr(obj, 'name', '?')}", exc)
            continue
    return round(min_behind, 3)


def find_best_depth_camera_azimuth(
    solid_env_objs: List[Any],
    subject_pos: Any,
    dist_m: float = 2.2,
    z_cam: float = 1.52,
    candidate_degs: Tuple[float, ...] = (-150.0, -135.0, -120.0, 120.0, 135.0, 150.0, -45.0, 45.0),
) -> Tuple[float, float]:
    """Select an unobstructed camera angle around `subject_pos` maximizing background Bokeh depth (`>= 5m`)."""
    from mathutils import Vector  # type: ignore[import-not-found]

    best_deg = candidate_degs[0] if candidate_degs else -135.0
    best_depth = -1.0
    for deg in candidate_degs:
        rad = math.radians(deg)
        c_pos = Vector((float(subject_pos.x) + math.sin(rad) * dist_m, float(subject_pos.y) + math.cos(rad) * dist_m, z_cam))
        occ = solve_camera_occlusion_pull_ratio(solid_env_objs, c_pos, subject_pos)
        if occ > 0.05:
            continue
        depth = measure_background_bokeh_depth(solid_env_objs, c_pos, subject_pos, max_dist=18.0)
        if depth > best_depth:
            best_depth = depth
            best_deg = deg
    return best_deg, max(0.0, best_depth)


def smooth_occlusion_trajectory(
    solid_env_objs: List[Any],
    raw_positions: List[Any],
    look_targets: List[Any],
) -> List[Any]:
    """Solve raycast obstacle avoidance across the whole shot with Gaussian temporal smoothing (zero 1-frame pops!)."""
    n = len(raw_positions)
    if n == 0:
        return []
    raw_ratios = [
        solve_camera_occlusion_pull_ratio(solid_env_objs, raw_positions[i], look_targets[i])
        for i in range(n)
    ]
    if max(raw_ratios) <= 1e-4:
        return raw_positions

    radius = 8
    sigma = 3.4
    weights = [math.exp(-(k * k) / (2.0 * sigma * sigma)) for k in range(-radius, radius + 1)]
    out_positions: List[Any] = []
    for i in range(n):
        num = 0.0
        den = 0.0
        for k_idx, k in enumerate(range(-radius, radius + 1)):
            j = max(0, min(n - 1, i + k))
            w = weights[k_idx]
            val = max(raw_ratios[j], raw_ratios[i] * 0.88)
            num += val * w
            den += w
        s_smooth = max(raw_ratios[i], num / max(1e-6, den))
        out_positions.append(raw_positions[i] + (look_targets[i] - raw_positions[i]) * s_smooth)
    return out_positions


def inspect_blender_scene(
    bpy_mod: Any,
    scene: Any,
    shot_id: str,
    mounted_pairs: Optional[List[Tuple[str, str]]] = None,
    stage_timings_sec: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Inspect built 3D scene for NDC framing, joint ROM telemetry, and capsule/ground interpenetration."""
    from bpy_extras.object_utils import world_to_camera_view  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    mid_f = max(1, (int(scene.frame_start) + int(scene.frame_end)) // 2)
    scene.frame_set(mid_f)
    bpy_mod.context.view_layer.update()

    mesh_count = 0
    tri_count = 0
    missing_textures: List[str] = []
    missing_materials = 0
    actor_bounds: Dict[str, List[float]] = {}
    actor_framing: Dict[str, Dict[str, Any]] = {}
    actor_pose: Dict[str, Dict[str, Any]] = {}
    prop_lowest_z: Dict[str, float] = {}
    chin_teeth_clearances: Dict[str, float] = {}
    door_hinge_found = False

    solid_env = [
        o
        for o in scene.objects
        if o.type == "MESH" and o.get("semantic_role") in ("environment", "prop")
    ]
    cam = scene.camera

    for obj in scene.objects:
        if obj.get("semantic_role") == "interactive_door" or obj.name == "prop_front_door":
            door_hinge_found = True
        if obj.type == "MESH" and obj.data is not None:
            mesh_count += 1
            for poly in obj.data.polygons:
                tri_count += max(1, len(poly.vertices) - 2)
            if len(obj.material_slots) == 0:
                missing_materials += 1
            if obj.get("semantic_role") == "equipped_prop" and len(obj.bound_box) == 8:
                mw = obj.matrix_world
                min_wz = min(float((mw @ Vector(corner)).z) for corner in obj.bound_box)
                prop_lowest_z[obj.name] = round(min_wz, 4)

        inst_id = obj.get("vsdl_instance_id")
        if inst_id and obj.type == "ARMATURE":
            raw_pose = obj.get("vas_pose_stats")
            if raw_pose:
                try:
                    actor_pose[str(inst_id)] = json.loads(str(raw_pose))
                except (ValueError, TypeError) as exc:
                    record_engine_warning("scene_inspector", "POSE_STATS_PARSE", f"Invalid vas_pose_stats on {inst_id}", exc)
            w_loc = obj.matrix_world.translation
            actor_bounds[str(inst_id)] = [round(float(v), 3) for v in w_loc]
            if cam is not None:
                if "head" in obj.pose.bones:
                    head_w = obj.matrix_world @ obj.pose.bones["head"].center
                else:
                    head_w = w_loc + Vector((0.0, 0.0, 1.48))
                ndc = world_to_camera_view(scene, cam, head_w)
                in_frame = bool(0.02 <= float(ndc.x) <= 0.98 and 0.02 <= float(ndc.y) <= 0.98 and float(ndc.z) > 0.1)
                cam_w = cam.matrix_world.translation
                occluded = solve_camera_occlusion_pull_ratio(solid_env, cam_w, head_w) > 0.05
                bg_depth = measure_background_bokeh_depth(solid_env, cam_w, head_w)
                actor_framing[str(inst_id)] = {
                    "sample_frame": mid_f,
                    "head_ndc": [round(float(ndc.x), 4), round(float(ndc.y), 4), round(float(ndc.z), 4)],
                    "head_in_frame": in_frame,
                    "head_occluded": occluded,
                    "bg_depth_m": bg_depth,
                }
            # Measure `TeethLower` vs `Head` chin bottom clearance along `head` bone up-axis!
            if "head" in obj.pose.bones:
                pb_h = obj.pose.bones["head"]
                neck_w = obj.matrix_world @ pb_h.head
                u_head = (obj.matrix_world @ pb_h.tail) - neck_w
                if u_head.length > 1e-5:
                    u_head.normalize()
                    head_mesh = next((c for c in obj.children if c.type == "MESH" and c.name.endswith("_Head")), None)
                    teeth_mesh = next((c for c in obj.children if c.type == "MESH" and c.name.endswith("_TeethLower")), None)
                    if head_mesh is not None and teeth_mesh is not None and len(head_mesh.bound_box) == 8 and len(teeth_mesh.bound_box) == 8:
                        chin_min = min(float(((head_mesh.matrix_world @ Vector(v)) - neck_w).dot(u_head)) for v in head_mesh.bound_box)
                        teeth_min = min(float(((teeth_mesh.matrix_world @ Vector(v)) - neck_w).dot(u_head)) for v in teeth_mesh.bound_box)
                        chin_teeth_clearances[str(inst_id)] = round(teeth_min - chin_min, 4)

    for img in bpy_mod.data.images:
        if img.source == "FILE" and not img.packed_file and img.filepath:
            p = Path(bpy_mod.path.abspath(img.filepath))
            if not p.is_file():
                missing_textures.append(img.name)

    interpen = evaluate_scene_interpenetration(
        actor_roots=actor_bounds,
        prop_lowest_z=prop_lowest_z,
        chin_teeth_clearances=chin_teeth_clearances,
        mounted_pairs=mounted_pairs,
    )

    bvh_audit = audit_scene_bvh_overlaps(bpy_mod, scene)
    engine_warnings = drain_engine_warnings()

    comp_ng = getattr(scene, "compositing_node_group", None)
    out: Dict[str, Any] = {
        "shot_id": shot_id,
        "object_count": len(scene.objects),
        "mesh_count": mesh_count,
        "triangle_count": tri_count,
        "missing_materials": missing_materials,
        "missing_textures": missing_textures,
        "active_camera": scene.camera.name if scene.camera else None,
        "compositor_bloom_active": bool(comp_ng is not None or getattr(scene, "node_tree", None) is not None),
        "door_hinge_found": door_hinge_found,
        "actor_roots": actor_bounds,
        "actor_framing": actor_framing,
        "actor_pose": actor_pose,
        "interpenetration": interpen,
        "bvh_audit": bvh_audit,
        "engine_warnings": engine_warnings,
    }
    if stage_timings_sec:
        out["stage_timings_sec"] = stage_timings_sec
    return out
