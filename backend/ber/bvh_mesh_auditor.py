"""Evaluated World-Space BVHTree Mesh Interpenetration & Camera Obstruction Auditor (`bvh_mesh_auditor.py`).

Pure Python stdlib + `mathutils` inside Blender 5.3. Runs at `[start, mid, end]` frames of each shot to catch:
1. Environment-vs-limb collisions (walls, trunks, roofs, and calves/knees sunken below floor).
2. Non-adjacent intra-actor or inter-actor limb/torso mesh overlaps.
3. Large foreground props/walls obstructing the central camera optical cone.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

_PRIMARY_LIMB_SUFFIXES = (
    "Head",
    "Torso",
    "ArmL",
    "ArmR",
    "LegL",
    "LegR",
    "Palm_L",
    "Palm_R",
    "Fingers_L",
    "Fingers_R",
    "Thumb_L",
    "Thumb_R",
)
_FACIAL_IGNORE_TOKENS = (
    "Eye",
    "Brow",
    "Pupil",
    "Sclera",
    "Lip",
    "Teeth",
    "Tongue",
    "OralCavity",
    "Eyelid",
    "Hair",
    "HeadOcta",
    "EyeGlow",
    "Sparkle",
)
_VFX_SHELL_TOKENS = ("GlitchArm", "TorsoErrBox", "TorsoFrame")
_CAMERA_IGNORE_TOKENS = ("Horizon", "Mist", "Fx_", "Holo", "Sky", "Weather_", "VoidAbyss", "CodeAbyss", "front_door")

_ADJACENT_ALLOWED_PAIRS = frozenset(
    {
        frozenset(("Torso", "ArmL")),
        frozenset(("Torso", "ArmR")),
        frozenset(("Torso", "LegL")),
        frozenset(("Torso", "LegR")),
        frozenset(("LegL", "LegR")),
        frozenset(("ArmL", "SleeveCuff_L")),
        frozenset(("ArmR", "SleeveCuff_R")),
        frozenset(("ArmL", "Palm_L")),
        frozenset(("ArmR", "Palm_R")),
        frozenset(("Palm_L", "Fingers_L")),
        frozenset(("Palm_R", "Fingers_R")),
        frozenset(("Palm_L", "Thumb_L")),
        frozenset(("Palm_R", "Thumb_R")),
        frozenset(("Fingers_L", "Thumb_L")),
        frozenset(("Fingers_R", "Thumb_R")),
        frozenset(("LegL", "BootCuff_L")),
        frozenset(("LegR", "BootCuff_R")),
    }
)


def _classify_actor_part(name: str) -> Optional[Tuple[str, str]]:
    """Return `(actor_prefix, part_suffix)` if `name` is a primary character limb/torso/head mesh."""
    if any(tok in name for tok in _FACIAL_IGNORE_TOKENS) or any(tok in name for tok in _VFX_SHELL_TOKENS):
        return None
    for part in _PRIMARY_LIMB_SUFFIXES:
        token = f"_{part}"
        if name.endswith(token):
            return name[: -len(token)], part
    return None


def _build_world_bvh(
    obj: Any,
    depsgraph: Any,
    bvh_cls: Any,
    need_poly_z: bool = False,
) -> Optional[Tuple[Any, List[float], float]]:
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    mw = eval_obj.matrix_world
    verts = [mw @ v.co for v in mesh.vertices]
    polys = [tuple(p.vertices) for p in mesh.polygons if len(p.vertices) >= 3]
    eval_obj.to_mesh_clear()
    if not verts or not polys:
        return None
    min_vert_z = min(float(v.z) for v in verts)
    poly_z: List[float] = []
    if need_poly_z:
        for p in polys:
            poly_z.append(sum(float(verts[vi].z) for vi in p) / float(len(p)))
    return bvh_cls.FromPolygons(verts, polys, all_triangles=False), poly_z, min_vert_z


def _default_sample_frames(scene: Any) -> List[int]:
    slen = max(1, int(scene.frame_end))
    f_s = max(1, min(slen, int(round(slen * 0.12)) if slen > 8 else 1))
    f_m = max(1, slen // 2)
    f_e = max(f_m, min(slen, slen - max(2, int(round(slen * 0.10)))))
    frames = sorted({int(scene.frame_start), f_s, f_m, f_e})
    return [f for f in frames if int(scene.frame_start) <= f <= slen]


def audit_scene_bvh_overlaps(
    bpy_mod: Any,
    scene: Any,
    sample_frames: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Audit evaluated world-space BVH overlaps & camera ray obstructions at key shot frames."""
    from mathutils import Vector  # type: ignore[import-not-found]
    from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]

    frames = list(sample_frames) if sample_frames else _default_sample_frames(scene)
    orig_frame = int(scene.frame_current)
    env_hits: List[str] = []
    self_hits: List[str] = []
    prop_hits: List[str] = []
    cam_hits: List[str] = []

    try:
        cam = scene.camera
        for f in frames:
            scene.frame_set(int(f))
            bpy_mod.context.view_layer.update()
            deps = bpy_mod.context.evaluated_depsgraph_get()

            actor_entries: List[Tuple[str, str, str, float, Any, List[float], float]] = []
            env_entries: List[Tuple[str, Any, List[float]]] = []
            equipped_entries: List[Tuple[str, str, str, bool, Any]] = []
            cam_check_entries: List[Tuple[str, Any]] = []

            for obj in scene.objects:
                if obj.type != "MESH" or obj.data is None or obj.hide_render or obj.hide_viewport:
                    continue
                oname = obj.name
                part_info = _classify_actor_part(oname)
                if part_info is not None:
                    pref, part = part_info
                    arm_root_z = float(obj.parent.matrix_world.translation.z) if obj.parent else float(obj.matrix_world.translation.z)
                    built = _build_world_bvh(obj, deps, BVHTree, need_poly_z=True)
                    if built is not None:
                        actor_entries.append((oname, pref, part, arm_root_z, built[0], built[1], built[2]))
                    continue

                sem = str(obj.get("semantic_role") or "")
                if sem == "environment" and not any(tok in oname for tok in _CAMERA_IGNORE_TOKENS):
                    built_e = _build_world_bvh(obj, deps, BVHTree, need_poly_z=True)
                    if built_e is not None:
                        env_entries.append((oname, built_e[0], built_e[1]))
                        cam_check_entries.append((oname, built_e[0]))
                elif sem in ("prop", "interactive_prop") and not any(tok in oname for tok in _CAMERA_IGNORE_TOKENS):
                    built_p = _build_world_bvh(obj, deps, BVHTree, need_poly_z=False)
                    if built_p is not None:
                        cam_check_entries.append((oname, built_p[0]))
                elif sem == "equipped_prop":
                    built_eq = _build_world_bvh(obj, deps, BVHTree, need_poly_z=False)
                    if built_eq is not None:
                        owner_id = str(obj.get("owner_instance_id") or "")
                        sock_to = str(obj.get("holder_socket") or "hand_r")
                        sock_from = str(obj.get("from_socket") or "")
                        sw_f = int(obj.get("switch_at_frame") or 0)
                        active_sock = sock_from if (sock_from and sw_f > 1 and int(f) < sw_f) else sock_to
                        two_h = bool(obj.get("two_handed", False)) and active_sock in ("hand_r", "hand_l")
                        equipped_entries.append((oname, owner_id, active_sock, two_h, built_eq[0]))

            # 1. Actor-vs-Environment & Actor-vs-Actor overlaps
            for i, (aname, apref, apart, a_rz, abvh, _a_poly_z, a_min_z) in enumerate(actor_entries):
                for ename, ebvh, e_poly_z in env_entries:
                    ol = abvh.overlap(ebvh)
                    if len(ol) <= 2:
                        continue
                    env_hit_zs = [e_poly_z[ib] for _ia, ib in ol if 0 <= ib < len(e_poly_z)]
                    if not env_hit_zs:
                        continue
                    max_env_rel_z = max(ez - a_rz for ez in env_hit_zs)
                    if max_env_rel_z > 0.085 or a_min_z < a_rz - 0.095:
                        env_hits.append(f"[f{f}] {aname}<->{ename}({len(ol)})")

                for j in range(i + 1, len(actor_entries)):
                    bname, bpref, bpart, _b_rz, bbvh, _b_pz, _b_mz = actor_entries[j]
                    pair_parts = frozenset((apart, bpart))
                    is_socket_pair = apref == bpref and pair_parts in _ADJACENT_ALLOWED_PAIRS
                    ol = abvh.overlap(bbvh)
                    if len(ol) <= 2:
                        continue
                    if is_socket_pair and len(ol) <= 36:
                        continue
                    if apref == bpref and pair_parts == frozenset(("Head", "Torso")) and len(ol) <= 24:
                        continue
                    if apref == bpref and pair_parts in (frozenset(("Head", "ArmL")), frozenset(("Head", "ArmR"))) and len(ol) <= 16:
                        continue
                    self_hits.append(f"[f{f}] {aname}<->{bname}({len(ol)})")

                # 1b. Equipped-Prop vs Owner Body Parts (`Head`, `Torso`, `Legs`) BVH Audit!
                for eq_name, owner_id, active_sock, two_h, eq_bvh in equipped_entries:
                    if not owner_id or not (apref == owner_id or apref.startswith(f"{owner_id}_")):
                        continue
                    allowed_parts = set()
                    if active_sock == "hand_r":
                        allowed_parts.update(("ArmR", "Palm_R", "Fingers_R", "Thumb_R"))
                        if two_h:
                            allowed_parts.update(("ArmL", "Palm_L", "Fingers_L", "Thumb_L"))
                    elif active_sock == "hand_l":
                        allowed_parts.update(("ArmL", "Palm_L", "Fingers_L", "Thumb_L"))
                        if two_h:
                            allowed_parts.update(("ArmR", "Palm_R", "Fingers_R", "Thumb_R"))
                    elif active_sock == "back":
                        allowed_parts.update(("Torso", "ArmR", "ArmL"))
                    elif active_sock == "head":
                        allowed_parts.add("Head")
                    if apart in allowed_parts:
                        continue
                    ol_eq = abvh.overlap(eq_bvh)
                    if len(ol_eq) > 0:
                        prop_hits.append(f"[f{f}] {eq_name}<->{aname}({len(ol_eq)})")

            # 2. Foreground Prop / Wall Camera Obstruction Check
            if cam is not None and cam.data is not None and cam_check_entries:
                cam_pos = cam.matrix_world.translation
                fwd = (cam.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))).normalized()
                right = (cam.matrix_world.to_quaternion() @ Vector((1.0, 0.0, 0.0))).normalized()
                up = (cam.matrix_world.to_quaternion() @ Vector((0.0, 1.0, 0.0))).normalized()
                subj_dist = float(getattr(cam.data.dof, "focus_distance", 3.5) or 3.5)
                if actor_entries:
                    # Closest actor head distance as optical anchor if DoF focus is unset/far
                    actor_dists = [
                        float((Vector((0.0, 0.0, a_rz + 1.45)) - cam_pos).length)
                        for _, _, part, a_rz, _, _, _ in actor_entries
                        if part == "Head"
                    ]
                    if actor_dists:
                        subj_dist = min(subj_dist, min(actor_dists))
                max_ray_dist = max(0.35, min(subj_dist * 0.78, 8.0))
                ray_dirs = [
                    fwd,
                    (fwd + right * 0.06 + up * 0.04).normalized(),
                    (fwd - right * 0.06 - up * 0.04).normalized(),
                ]
                for pname, pbvh in cam_check_entries:
                    hit_flag = False
                    for rdir in ray_dirs:
                        hloc, hnorm, _hidx, hdist = pbvh.ray_cast(cam_pos, rdir, max_ray_dist)
                        if hloc is not None and hdist is not None and 0.10 < float(hdist) < max_ray_dist:
                            # Skip low terrain slopes beneath camera level
                            if hnorm is not None and float(hnorm.z) > 0.75 and float(hloc.z) < float(cam_pos.z) - 0.50:
                                continue
                            cam_hits.append(f"[f{f}] {pname}@{float(hdist):.2f}m")
                            hit_flag = True
                            break
                    if hit_flag:
                        continue
    finally:
        scene.frame_set(orig_frame)
        bpy_mod.context.view_layer.update()

    return {
        "clean": len(env_hits) == 0 and len(self_hits) == 0 and len(prop_hits) == 0 and len(cam_hits) == 0,
        "env_overlap_count": len(env_hits),
        "self_overlap_count": len(self_hits),
        "prop_overlap_count": len(prop_hits),
        "camera_obstruction_count": len(cam_hits),
        "env_overlaps": env_hits[:15],
        "self_overlaps": self_hits[:15],
        "prop_overlaps": prop_hits[:15],
        "camera_obstructions": cam_hits[:10],
    }
