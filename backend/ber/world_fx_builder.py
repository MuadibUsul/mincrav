"""VSDL v0.2 Dynamic World & 3D Diegetic Code VFX Executor (`backend/ber/world_fx_builder.py`).

100% pure Python stdlib + `bpy / bmesh / mathutils` — executes deterministically inside isolated Blender 5.3!

Implements:
1. `bake_prop_keyframes`: 3D transform (`position`, `rot_deg`, `scale`) & `emission_strength` K-frames on props.
2. `chunk_collapse`: Authentic `1m=16px` textured Minecraft strata blocks cracking, tilting & plummeting into `-Z` void.
3. `digital_dissolve`: Decomposes target creature/tree/prop into rising emerald-green & white voxel data streams.
4. `beam_ray`: High-velocity `[DELETE]` energy beam with `NullPointerException` glitch-shield impact & deflected ricochet ray.
5. `world_code_vision`: Same-camera reality-filter stripping — morphs textured surfaces into glowing green/white wireframe
   code skeletons over pitch-black void while igniting the 3D Version Migration Rift (`版本迁移裂缝`).
6. `diegetic_holo_ui`: Spawns 3D floating Minecraft command/error pixel banners in world space with DoF & Fog-Glow!
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.ui.mc_console_overlay import render_pixel_banner_png
from backend.world.block_uv_atlas import build_mc_block_atlas, build_textured_world_mesh


def _make_chroma_emissive_mat(
    bpy_mod: Any,
    name: str,
    rgb: Tuple[float, float, float],
    strength: float = 3.4,
    alpha: float = 1.0,
) -> Any:
    """AgX chroma-preserving emissive material: keeps `#F800F8` / `#FF2838` / `#24FF68` saturated without whiteout."""
    mat = bpy_mod.data.materials.new(name=name)
    if alpha < 0.999 and hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "DITHERED"
        except Exception:
            pass
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    col4 = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
    if bsdf:
        bsdf.inputs["Base Color"].default_value = col4
        bsdf.inputs["Roughness"].default_value = 0.22
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = float(alpha)
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = col4
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(strength)
    mat["vas_ao_upgraded"] = True
    mat["vas_code_exempt"] = True
    return mat


def bake_prop_keyframes(
    bpy_mod: Any,
    prop_roots: Dict[str, Any],
    props_manifest: List[Dict[str, Any]],
    frame_end: int,
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_action_fn: Callable[[Any, Any], None],
) -> None:
    """Animate `VSDLPropInstance.keyframes` (`position`, `rot_deg`, `scale`, `emission_strength`)."""
    for pr in props_manifest:
        iid = str(pr.get("instance_id") or "")
        kfs = pr.get("keyframes") or []
        root_o = prop_roots.get(iid)
        if root_o is None or not kfs:
            continue

        act = bpy_mod.data.actions.new(name=f"BER_PropKF_{iid}")
        base_pos = [float(x) for x in (pr.get("position") or [0.0, 0.0, 0.0])]
        base_rot = [float(x) for x in (pr.get("rot_deg") or [0.0, 0.0, 0.0])]
        base_rot[2] += float(pr.get("yaw_deg", 0.0))
        s0 = float(pr.get("scale", 1.0))
        base_scl = [s0, s0, s0]

        pos_pts: List[Tuple[int, List[float], str]] = []
        rot_pts: List[Tuple[int, List[float], str]] = []
        scl_pts: List[Tuple[int, List[float], str]] = []
        emi_pts: List[Tuple[int, float]] = []

        for kf in sorted(kfs, key=lambda x: int(x.get("local_frame", 1))):
            fl = max(1, min(frame_end, int(kf.get("local_frame", 1))))
            mode = str(kf.get("interp", "bezier"))
            if kf.get("position") is not None:
                pos_pts.append((fl, [float(v) for v in kf["position"]], mode))
            if kf.get("rot_deg") is not None:
                rot_pts.append((fl, [float(v) for v in kf["rot_deg"]], mode))
            if kf.get("scale") is not None:
                scl_pts.append((fl, [float(v) for v in kf["scale"]], mode))
            if kf.get("emission_strength") is not None:
                emi_pts.append((fl, float(kf["emission_strength"])))

        def _insert_vec_channel(prop_path: str, pts_list: List[Tuple[int, List[float], str]], deg_to_rad: bool = False) -> None:
            if not pts_list:
                return
            for ax in range(3):
                fc = new_fcurve_fn(act, prop_path, ax)
                for idx_p, (fr, vec, mode) in enumerate(pts_list):
                    val = math.radians(vec[ax]) if deg_to_rad else vec[ax]
                    kp = fc.keyframe_points.insert(float(fr), float(val))
                    kp.interpolation = "CONSTANT" if mode == "stepped" else ("LINEAR" if mode == "linear" else "BEZIER")
                    if mode == "overshoot" and idx_p > 0 and fr + 5 <= frame_end:
                        prev_v = math.radians(pts_list[idx_p - 1][1][ax]) if deg_to_rad else pts_list[idx_p - 1][1][ax]
                        ov = val + (val - prev_v) * 0.16
                        fc.keyframe_points.insert(float(fr + 3), float(ov)).interpolation = "BEZIER"
                        fc.keyframe_points.insert(float(min(frame_end, fr + 7)), float(val)).interpolation = "BEZIER"

        if pos_pts and pos_pts[0][0] > 1:
            pos_pts.insert(0, (1, base_pos, "bezier"))
        if rot_pts and rot_pts[0][0] > 1:
            rot_pts.insert(0, (1, base_rot, "bezier"))
        if scl_pts and scl_pts[0][0] > 1:
            scl_pts.insert(0, (1, base_scl, "bezier"))

        _insert_vec_channel("location", pos_pts, False)
        _insert_vec_channel("rotation_euler", rot_pts, True)
        _insert_vec_channel("scale", scl_pts, False)
        bind_action_fn(root_o, act)

        if emi_pts:
            child_meshes = [root_o] if root_o.type == "MESH" else [c for c in root_o.children_recursive if c.type == "MESH"]
            for cm in child_meshes:
                for m_slot in cm.material_slots:
                    if m_slot.material and m_slot.material.node_tree:
                        bsdf = m_slot.material.node_tree.nodes.get("Principled BSDF")
                        if bsdf and "Emission Strength" in bsdf.inputs:
                            for fr_e, e_val in emi_pts:
                                bsdf.inputs["Emission Strength"].default_value = e_val
                                bsdf.inputs["Emission Strength"].keyframe_insert(data_path="default_value", frame=fr_e)


def _spawn_chunk_collapse(
    bpy_mod: Any,
    scene: Any,
    ev: Dict[str, Any],
    idx_ev: int,
    fps: int,
    frame_end: int,
    work_dir: Path,
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_action_fn: Callable[[Any, Any], None],
) -> None:
    """Spawn authentic `1m=16px` textured strata blocks that crack, tilt & plummet into `-Z` void."""
    import bmesh  # type: ignore[import-not-found]

    params = ev.get("params") or {}
    loc_s, loc_e = int(ev["local_range"][0]), int(ev["local_range"][1])
    origin = params.get("origin") or [6.0, 4.0, 0.0]
    span = params.get("span_xyz") or [6.0, 5.0, 3.0]
    count = max(8, min(40, int(params.get("count", 20))))
    palette_style = str(params.get("palette_style", "alpha_dead"))
    rng = random.Random(3101 + idx_ev * 47)

    atlas_png = work_dir / f"_collapse_atlas_{palette_style}.png"
    if not atlas_png.is_file():
        build_mc_block_atlas(atlas_png, palette_style=palette_style)
    img = bpy_mod.data.images.load(str(atlas_png))
    mat = bpy_mod.data.materials.new(name=f"WFX_CollapseAtlasMat_{idx_ev}")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tnode = nt.nodes.new("ShaderNodeTexImage")
    tnode.image = img
    tnode.interpolation = "Closest"
    if bsdf:
        nt.links.new(tnode.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.86

    block_types = [
        "minecraft:grass_block",
        "minecraft:dirt",
        "minecraft:stone",
        "minecraft:deepslate",
        "minecraft:missing_glitch",
    ]
    proto_meshes: Dict[str, Any] = {}
    for bt in block_types:
        tm = build_textured_world_mesh({(0, 0, 0): (bt, {})}, block_scale_m=0.98, center_xy=True, ground_z=False)
        m_b = bpy_mod.data.meshes.new(f"WFX_BlockProto_{idx_ev}_{bt.split(':')[-1]}")
        m_b.from_pydata(tm.vertices, [], [[vi for vi, _ in lp] for _, lp in tm.faces])
        m_b.update()
        uv_l = m_b.uv_layers.new(name="UVMap")
        for poly, (_, lp) in zip(m_b.polygons, tm.faces):
            for l_i, (_, ti) in zip(poly.loop_indices, lp):
                uv_l.data[l_i].uv = tm.uvs[ti]
        m_b.materials.append(mat)
        proto_meshes[bt] = m_b

    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    sx, sy, sz = float(span[0]), float(span[1]), max(1.0, float(span[2]))
    dur_span = max(12, loc_e - loc_s)
    actor_xy = [
        (float(o.location.x), float(o.location.y))
        for o in scene.objects
        if o.name.startswith("Instance_")
    ]

    for bi in range(count):
        u_wave = bi / float(max(1, count - 1))
        bx, by = ox, oy
        for _try in range(18):
            cx = ox + (rng.random() - 0.5) * sx
            cy = oy + (rng.random() - 0.5) * sy
            if all(math.hypot(cx - ax, cy - ay) >= 1.15 for ax, ay in actor_xy):
                bx, by = cx, cy
                break
        layer_z = rng.choice([0.0, -1.0, -2.0]) * (sz / 3.0)
        bz = oz + layer_z
        bt = (
            "minecraft:missing_glitch"
            if bi % 7 == 0
            else ("minecraft:grass_block" if layer_z >= -0.2 else ("minecraft:dirt" if layer_z >= -1.2 else "minecraft:stone"))
        )

        bo = bpy_mod.data.objects.new(f"WFX_CollapseBlk_{idx_ev}_{bi:02d}", proto_meshes[bt])
        bo["semantic_role"] = "environment_collapse"
        scene.collection.objects.link(bo)

        f_trig = min(frame_end - 4, loc_s + int(round(u_wave * dur_span * 0.55)))
        act = bpy_mod.data.actions.new(name=f"WFX_CollapseAct_{idx_ev}_{bi:02d}")
        fc_x = new_fcurve_fn(act, "location", 0)
        fc_y = new_fcurve_fn(act, "location", 1)
        fc_z = new_fcurve_fn(act, "location", 2)
        fc_rx = new_fcurve_fn(act, "rotation_euler", 0)
        fc_ry = new_fcurve_fn(act, "rotation_euler", 1)
        fc_scl = [new_fcurve_fn(act, "scale", a) for a in range(3)]

        omega_x = rng.uniform(-2.6, 2.6)
        omega_y = rng.uniform(-2.6, 2.6)
        drift_x = rng.uniform(-0.8, 0.8)

        for f in range(1, frame_end + 1, 2):
            if f < f_trig - 6:
                px, py, pz, rx, ry, sc = bx, by, bz, 0.0, 0.0, 1.0
            elif f < f_trig:
                # Pre-collapse seismic shudder!
                jit = 0.055 * (1.0 if (f // 2) % 2 == 0 else -1.0)
                px, py, pz, rx, ry, sc = bx + jit, by - jit * 0.6, bz - 0.04, jit * 0.8, -jit * 0.8, 1.0
            else:
                dt = (f - f_trig) / float(max(12, fps))
                px = bx + drift_x * dt
                py = by
                pz = bz - 0.5 * 13.5 * dt * dt
                rx = omega_x * dt
                ry = omega_y * dt
                sc = max(0.0, 1.0 - max(0.0, dt - 1.1) * 0.85)
            fc_x.keyframe_points.insert(float(f), px).interpolation = "LINEAR"
            fc_y.keyframe_points.insert(float(f), py).interpolation = "LINEAR"
            fc_z.keyframe_points.insert(float(f), pz).interpolation = "LINEAR"
            fc_rx.keyframe_points.insert(float(f), rx).interpolation = "LINEAR"
            fc_ry.keyframe_points.insert(float(f), ry).interpolation = "LINEAR"
            for fs in fc_scl:
                fs.keyframe_points.insert(float(f), sc).interpolation = "LINEAR"
        bind_action_fn(bo, act)

    # Rising pixel dust motes from the fracture line!
    dust_mesh = bpy_mod.data.meshes.new(f"WFX_VoidDustMesh_{idx_ev}")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.14)
    bm.to_mesh(dust_mesh)
    bm.free()
    dust_mat = _make_chroma_emissive_mat(bpy_mod, f"WFX_VoidDustMat_{idx_ev}", (0.72, 0.82, 0.78), strength=1.8, alpha=0.72)
    dust_mesh.materials.append(dust_mat)
    for di in range(14):
        do = bpy_mod.data.objects.new(f"WFX_VoidDust_{idx_ev}_{di:02d}", dust_mesh)
        do["semantic_role"] = "voxel_vfx"
        scene.collection.objects.link(do)
        dx0 = ox + (rng.random() - 0.5) * sx
        dy0 = oy + (rng.random() - 0.5) * sy
        f_d0 = loc_s + int(rng.uniform(0, max(2, dur_span * 0.5)))
        act_d = bpy_mod.data.actions.new(name=f"WFX_VoidDustAct_{idx_ev}_{di:02d}")
        fx_c, fy_c, fz_c = (new_fcurve_fn(act_d, "location", a) for a in range(3))
        fs_c = [new_fcurve_fn(act_d, "scale", a) for a in range(3)]
        for f in range(1, frame_end + 1, 3):
            if f < f_d0:
                sc_d, zd = 0.0, oz
            else:
                dt = (f - f_d0) / float(max(12, fps))
                zd = oz + dt * rng.uniform(0.9, 2.1)
                sc_d = max(0.0, math.sin(min(1.0, dt / 1.8) * math.pi) * 1.35)
            fx_c.keyframe_points.insert(float(f), dx0).interpolation = "LINEAR"
            fy_c.keyframe_points.insert(float(f), dy0).interpolation = "LINEAR"
            fz_c.keyframe_points.insert(float(f), zd).interpolation = "LINEAR"
            for fsc in fs_c:
                fsc.keyframe_points.insert(float(f), sc_d).interpolation = "LINEAR"
        bind_action_fn(do, act_d)


def _spawn_digital_dissolve(
    bpy_mod: Any,
    scene: Any,
    ev: Dict[str, Any],
    idx_ev: int,
    fps: int,
    frame_end: int,
    char_roots: Dict[str, Any],
    prop_roots: Dict[str, Any],
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_action_fn: Callable[[Any, Any], None],
) -> None:
    """Decompose target creature/tree/prop into rising emerald-green (`#22FF66`) & white digital voxel streams."""
    import bmesh  # type: ignore[import-not-found]

    target_id = str(ev.get("target") or "")
    params = ev.get("params") or {}
    loc_s, loc_e = int(ev["local_range"][0]), int(ev["local_range"][1])
    t_obj = char_roots.get(target_id) or prop_roots.get(target_id)

    if t_obj is not None:
        scene.frame_set(max(1, loc_s))
        bpy_mod.context.view_layer.update()
        origin = list(t_obj.matrix_world.translation)
        # Shrink target mesh out cleanly over 8 frames as it turns into green code streams!
        if t_obj.animation_data is None:
            t_obj.animation_data_create()
        d_act = t_obj.animation_data.action or bpy_mod.data.actions.new(name=f"WFX_DissolveHide_{target_id}")
        for ax in range(3):
            fc_s = new_fcurve_fn(d_act, "scale", ax)
            fc_s.keyframe_points.insert(1.0, 1.0).interpolation = "CONSTANT"
            fc_s.keyframe_points.insert(float(max(1, loc_s)), 1.0).interpolation = "LINEAR"
            fc_s.keyframe_points.insert(float(min(frame_end, loc_s + 8)), 0.001).interpolation = "LINEAR"
        bind_action_fn(t_obj, d_act)
    else:
        origin = [float(v) for v in (params.get("position") or [0.0, 0.0, 0.8])]

    rng = random.Random(5201 + idx_ev * 61)
    mat_green = _make_chroma_emissive_mat(bpy_mod, f"WFX_DigGreen_{idx_ev}", (0.12, 1.0, 0.38), strength=4.2)
    mat_white = _make_chroma_emissive_mat(bpy_mod, f"WFX_DigWhite_{idx_ev}", (0.86, 1.0, 0.92), strength=5.5)

    cube_g = bpy_mod.data.meshes.new(f"WFX_DigBitG_{idx_ev}")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(0.09, 0.09, 0.28), verts=bm.verts)  # Elongated vertical digital bit-bar!
    bm.to_mesh(cube_g)
    bm.free()
    cube_g.materials.append(mat_green)

    cube_w = cube_g.copy()
    cube_w.materials.clear()
    cube_w.materials.append(mat_white)

    n_bits = max(18, min(48, int(params.get("count", 32))))
    span_f = max(14, loc_e - loc_s)
    for bi in range(n_bits):
        po = bpy_mod.data.objects.new(f"WFX_DigStream_{idx_ev}_{bi:02d}", cube_w if bi % 5 == 0 else cube_g)
        po["semantic_role"] = "voxel_vfx"
        scene.collection.objects.link(po)
        rx = rng.uniform(-0.65, 0.65)
        ry = rng.uniform(-0.65, 0.65)
        rz = rng.uniform(0.1, 1.5)
        vz = rng.uniform(2.2, 4.8)
        delay = int(rng.uniform(0, min(8, span_f * 0.3)))

        act_b = bpy_mod.data.actions.new(name=f"WFX_DigBitAct_{idx_ev}_{bi:02d}")
        fx, fy, fz = (new_fcurve_fn(act_b, "location", a) for a in range(3))
        fs = [new_fcurve_fn(act_b, "scale", a) for a in range(3)]
        for f in range(1, frame_end + 1, 2):
            f_rel = f - (loc_s + delay)
            if f_rel < 0 or f_rel > span_f:
                sc = 0.0
                px, py, pz = origin[0] + rx, origin[1] + ry, origin[2] + rz
            else:
                dt = f_rel / float(max(12, fps))
                u = f_rel / float(span_f)
                px = origin[0] + rx * (1.0 - 0.35 * u) + 0.08 * math.sin(dt * 9.0 + bi)
                py = origin[1] + ry * (1.0 - 0.35 * u)
                pz = origin[2] + rz + vz * dt
                sc = math.sin(u * math.pi) * rng.uniform(0.9, 1.6)
            fx.keyframe_points.insert(float(f), px).interpolation = "LINEAR"
            fy.keyframe_points.insert(float(f), py).interpolation = "LINEAR"
            fz.keyframe_points.insert(float(f), pz).interpolation = "LINEAR"
            for f_sc in fs:
                f_sc.keyframe_points.insert(float(f), max(0.0, sc)).interpolation = "CONSTANT" if f_rel < 0 else "LINEAR"
        bind_action_fn(po, act_b)

    # Brief emerald digital burst point light
    ld = bpy_mod.data.lights.new(f"WFX_DigFlash_{idx_ev}", type="POINT")
    ld.color = (0.18, 1.0, 0.45)
    lo = bpy_mod.data.objects.new(f"WFX_DigFlash_{idx_ev}", ld)
    lo.location = (origin[0], origin[1], origin[2] + 1.0)
    scene.collection.objects.link(lo)
    for fr_l, en_l in ((1, 0.0), (max(1, loc_s - 1), 0.0), (loc_s + 2, 95.0), (min(frame_end, loc_s + 16), 0.0)):
        ld.energy = en_l
        ld.keyframe_insert(data_path="energy", frame=fr_l)


def _spawn_beam_ray(
    bpy_mod: Any,
    scene: Any,
    ev: Dict[str, Any],
    idx_ev: int,
    fps: int,
    frame_end: int,
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_action_fn: Callable[[Any, Any], None],
) -> None:
    """Spawn a traveling `[DELETE]` laser beam with optional `NullPointerException` glitch-shield deflection!"""
    import bmesh  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    params = ev.get("params") or {}
    loc_s, loc_e = int(ev["local_range"][0]), int(ev["local_range"][1])
    p_from = Vector(tuple(float(v) for v in (params.get("from_pos") or [0.0, 8.0, 4.5])))
    p_to = Vector(tuple(float(v) for v in (params.get("to_pos") or [0.0, 0.0, 1.25])))
    travel_frames = max(3, int(params.get("travel_frames", 7)))
    deflect_raw = params.get("deflect_at_frame")
    deflect_f: Optional[int] = int(deflect_raw) if deflect_raw is not None else None

    diff = p_to - p_from
    beam_len = max(0.5, float(diff.length))
    rot_eu = diff.to_track_quat("Y", "Z").to_euler()

    # Build unit `+Y` beam (`y in [0..1]`) so scaling `scale[1] = L` extends cleanly from `p_from` -> `p_to`!
    def _make_unit_beam_mesh(nm: str, radius: float) -> Any:
        m = bpy_mod.data.meshes.new(nm)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(radius * 2.0, 1.0, radius * 2.0), verts=bm.verts)
        bmesh.ops.translate(bm, vec=(0.0, 0.5, 0.0), verts=bm.verts)
        bm.to_mesh(m)
        bm.free()
        return m

    mat_core = _make_chroma_emissive_mat(bpy_mod, f"WFX_BeamCore_{idx_ev}", (0.98, 0.98, 1.0), strength=14.0)
    mat_halo = _make_chroma_emissive_mat(bpy_mod, f"WFX_BeamHalo_{idx_ev}", (1.0, 0.14, 0.20), strength=3.8, alpha=0.68)

    core_o = bpy_mod.data.objects.new(f"WFX_BeamCoreObj_{idx_ev}", _make_unit_beam_mesh(f"WFX_BMCore_{idx_ev}", 0.085))
    core_o.data.materials.append(mat_core)
    halo_o = bpy_mod.data.objects.new(f"WFX_BeamHaloObj_{idx_ev}", _make_unit_beam_mesh(f"WFX_BMHalo_{idx_ev}", 0.19))
    halo_o.data.materials.append(mat_halo)

    for bo in (core_o, halo_o):
        bo["semantic_role"] = "voxel_vfx"
        bo.location = tuple(p_from)
        bo.rotation_euler = rot_eu
        scene.collection.objects.link(bo)
        act = bpy_mod.data.actions.new(name=f"WFX_BeamAct_{bo.name}")
        fc_sx = new_fcurve_fn(act, "scale", 0)
        fc_sy = new_fcurve_fn(act, "scale", 1)
        fc_sz = new_fcurve_fn(act, "scale", 2)
        for f in range(1, frame_end + 1):
            if f < loc_s or f > loc_e:
                sx_v = sy_v = sz_v = 0.0
            elif f < loc_s + travel_frames:
                u = (f - loc_s + 1) / float(travel_frames)
                sx_v = sz_v = 1.0
                sy_v = beam_len * u
            else:
                # Stutter violently after hitting NullPointer glitch shield!
                jit = (0.65 if f % 2 == 0 else 1.38) if (deflect_f and f >= deflect_f) else (0.92 + 0.12 * math.sin(f * 1.7))
                sx_v = sz_v = jit
                sy_v = beam_len
            fc_sx.keyframe_points.insert(float(f), sx_v).interpolation = "LINEAR"
            fc_sy.keyframe_points.insert(float(f), sy_v).interpolation = "LINEAR"
            fc_sz.keyframe_points.insert(float(f), sz_v).interpolation = "LINEAR"
        bind_action_fn(bo, act)

    # Optional `NullPointerException` Deflected Ricochet Ray + Magenta-Black Glitch Shield!
    if deflect_f is not None:
        df = max(loc_s + 2, min(frame_end - 2, deflect_f))
        # Optional Jagged Zig-Zag Bent Laser (`锯齿状弯折并向两侧偏移`, `3d.md` S11 & S13)!
        p_def_to = Vector(tuple(float(v) for v in (params.get("deflect_to") or [p_to.x + 5.5, p_to.y - 2.5, p_to.z + 3.8])))
        mat_def = _make_chroma_emissive_mat(bpy_mod, f"WFX_BeamDefMat_{idx_ev}", (0.96, 0.16, 0.98), strength=6.8)
        mat_def_w = _make_chroma_emissive_mat(bpy_mod, f"WFX_BeamDefW_{idx_ev}", (0.98, 0.98, 1.0), strength=12.0)

        # Build 2 jagged zig-zag deflected forks (left & right sideways scatter!)
        side_perp = Vector((-diff.y, diff.x, 0.0))
        if side_perp.length < 1e-3:
            side_perp = Vector((1.0, 0.0, 0.0))
        side_perp.normalize()
        for fork_i, sgn_f in enumerate((1.0, -0.82)):
            end_pt = p_def_to if fork_i == 0 else (p_to + side_perp * (sgn_f * 4.2) + Vector((0.0, -1.2, 2.4)))
            kink1 = p_to + (end_pt - p_to) * 0.34 + side_perp * (0.48 * sgn_f) + Vector((0.0, 0.0, 0.35))
            kink2 = p_to + (end_pt - p_to) * 0.68 - side_perp * (0.42 * sgn_f) + Vector((0.0, 0.0, -0.25))
            segs_pts = [(p_to, kink1), (kink1, kink2), (kink2, end_pt)]
            for seg_j, (sa, sb) in enumerate(segs_pts):
                sv_seg = sb - sa
                slen_seg = max(0.2, float(sv_seg.length))
                seg_o = bpy_mod.data.objects.new(
                    f"WFX_BeamZig_{idx_ev}_{fork_i}_{seg_j}",
                    _make_unit_beam_mesh(f"WFX_BMZig_{idx_ev}_{fork_i}_{seg_j}", 0.085 if seg_j < 2 else 0.065),
                )
                seg_o.data.materials.append(mat_def_w if seg_j == 0 else mat_def)
                seg_o["semantic_role"] = "voxel_vfx"
                seg_o.location = tuple(sa)
                seg_o.rotation_euler = sv_seg.to_track_quat("Y", "Z").to_euler()
                scene.collection.objects.link(seg_o)

                act_df = bpy_mod.data.actions.new(name=f"WFX_ZigAct_{idx_ev}_{fork_i}_{seg_j}")
                fsx, fsy, fsz = (new_fcurve_fn(act_df, "scale", a) for a in range(3))
                for f in range(1, frame_end + 1):
                    if f < df + seg_j or f > loc_e:
                        vx = vy = vz = 0.0
                    else:
                        u = min(1.0, (f - (df + seg_j) + 1) / 3.0)
                        vx = vz = 0.72 if (f + seg_j) % 2 == 0 else 1.42
                        vy = slen_seg * u
                    fsx.keyframe_points.insert(float(f), vx).interpolation = "CONSTANT"
                    fsy.keyframe_points.insert(float(f), vy).interpolation = "LINEAR"
                    fsz.keyframe_points.insert(float(f), vz).interpolation = "CONSTANT"
                bind_action_fn(seg_o, act_df)

        # Purple-black Glitch Shield Plate & Sparks at `p_to`
        sh_m = bpy_mod.data.meshes.new(f"WFX_NullShield_{idx_ev}")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(0.82, 0.10, 0.82), verts=bm.verts)
        bm.to_mesh(sh_m)
        bm.free()
        sh_m.materials.append(_make_chroma_emissive_mat(bpy_mod, f"WFX_NullShieldMat_{idx_ev}", (0.95, 0.0, 0.95), strength=3.8, alpha=0.82))
        sh_o = bpy_mod.data.objects.new(f"WFX_NullShieldObj_{idx_ev}", sh_m)
        sh_o.location = tuple(p_to)
        sh_o.rotation_euler = rot_eu
        scene.collection.objects.link(sh_o)
        act_sh = bpy_mod.data.actions.new(name=f"WFX_NullShieldAct_{idx_ev}")
        for ax in range(3):
            fcs = new_fcurve_fn(act_sh, "scale", ax)
            for fr_s, sv in ((1, 0.0), (max(1, df - 1), 0.0), (df, 1.25), (min(frame_end, loc_e), 0.92), (min(frame_end, loc_e + 1), 0.0)):
                fcs.keyframe_points.insert(float(fr_s), sv).interpolation = "LINEAR"
        bind_action_fn(sh_o, act_sh)

        # Impact flash light
        ld = bpy_mod.data.lights.new(f"WFX_BeamClashLight_{idx_ev}", type="POINT")
        ld.color = (0.95, 0.25, 1.0)
        lo = bpy_mod.data.objects.new(f"WFX_BeamClashLight_{idx_ev}", ld)
        lo.location = tuple(p_to)
        scene.collection.objects.link(lo)
        for fr_l, en_l in ((1, 0.0), (max(1, df - 1), 0.0), (df, 165.0), (min(frame_end, loc_e), 55.0), (min(frame_end, loc_e + 1), 0.0)):
            ld.energy = en_l
            ld.keyframe_insert(data_path="energy", frame=fr_l)


def _apply_alpha_hard_mist(
    bpy_mod: Any,
    scene: Any,
    ev: Dict[str, Any],
) -> None:
    """Implement `3d.md` 五.2.1 Alpha Retro Hard Linear Mist (`#D8DCD6`, `Start=12m`, `End=25m`, flat sky)."""
    params = ev.get("params") or {}
    start_m = float(params.get("start_m", 11.5))
    end_m = float(params.get("end_m", 23.5))
    # `#D8DCD6` in linear RGB ~ (0.69, 0.72, 0.67)
    fog_rgb = tuple(float(v) for v in (params.get("fog_linear_rgb") or [0.69, 0.72, 0.67]))

    # Remove volumetric mist domain in Alpha retro shots so hard linear depth fog is 100% crisp & fast!
    mist_vol = bpy_mod.data.objects.get("Volumetric_Mist_Domain")
    if mist_vol is not None:
        mist_vol.hide_render = True
        mist_vol.hide_viewport = True

    # Set flat overcast `#D8DCD6` camera sky while keeping diffuse bounce low & crisp
    if scene.world and scene.world.node_tree:
        for nd in scene.world.node_tree.nodes:
            if nd.type == "BACKGROUND":
                nd.inputs[0].default_value = (fog_rgb[0], fog_rgb[1], fog_rgb[2], 1.0)
                if nd.inputs[1].default_value > 0.45:
                    nd.inputs[1].default_value = 0.95

    # Also tint any opaque sky dome to `#D8DCD6` EXCEPT deep `-Z` void pit!
    for obj in list(scene.objects):
        if obj.type != "MESH":
            continue
        if "voiddome" in obj.name.lower() or obj.get("semantic_role") == "sky_clouds":
            for m_slot in obj.material_slots:
                if m_slot.material and m_slot.material.node_tree:
                    bs = m_slot.material.node_tree.nodes.get("Principled BSDF")
                    if bs:
                        bs.inputs["Base Color"].default_value = (fog_rgb[0], fog_rgb[1], fog_rgb[2], 1.0)
                        if "Emission Color" in bs.inputs:
                            bs.inputs["Emission Color"].default_value = (fog_rgb[0], fog_rgb[1], fog_rgb[2], 1.0)
                            bs.inputs["Emission Strength"].default_value = 0.88
            continue

        if obj.get("semantic_role") not in ("environment", "environment_decor", "environment_collapse"):
            continue
        for m_slot in obj.material_slots:
            mat = m_slot.material
            if mat is None or not mat.node_tree or mat.get("vas_alpha_mist_applied"):
                continue
            if mat.get("vas_code_exempt"):
                continue
            mat["vas_alpha_mist_applied"] = True
            nt = mat.node_tree
            out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out_n is None or not out_n.inputs["Surface"].links:
                continue
            orig_sock = out_n.inputs["Surface"].links[0].from_socket

            cam_d = nt.nodes.new("ShaderNodeCameraData")
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value = start_m
            mr.inputs["From Max"].default_value = end_m
            mr.inputs["To Min"].default_value = 0.0
            mr.inputs["To Max"].default_value = 0.94
            mr.clamp = True

            # Keep deep `-Z` void abyss (`Z < -2.2m`) dark so collapsed chunk chasms stay pitch-black!
            geom = nt.nodes.new("ShaderNodeNewGeometry")
            sep_w = nt.nodes.new("ShaderNodeSeparateXYZ")
            z_mask = nt.nodes.new("ShaderNodeMapRange")
            z_mask.inputs["From Min"].default_value = -3.8
            z_mask.inputs["From Max"].default_value = -0.8
            z_mask.inputs["To Min"].default_value = 0.0
            z_mask.inputs["To Max"].default_value = 1.0
            z_mask.clamp = True

            mul_f = nt.nodes.new("ShaderNodeMath")
            mul_f.operation = "MULTIPLY"

            fog_em = nt.nodes.new("ShaderNodeEmission")
            fog_em.inputs["Color"].default_value = (fog_rgb[0], fog_rgb[1], fog_rgb[2], 1.0)
            fog_em.inputs["Strength"].default_value = 0.92
            mix_s = nt.nodes.new("ShaderNodeMixShader")

            nt.links.new(cam_d.outputs["View Z Depth"], mr.inputs["Value"])
            nt.links.new(geom.outputs["Position"], sep_w.inputs["Vector"])
            nt.links.new(sep_w.outputs["Z"], z_mask.inputs["Value"])
            nt.links.new(mr.outputs["Result"], mul_f.inputs[0])
            nt.links.new(z_mask.outputs["Result"], mul_f.inputs[1])
            nt.links.new(mul_f.outputs["Value"], mix_s.inputs["Fac"])
            nt.links.new(orig_sock, mix_s.inputs[1])
            nt.links.new(fog_em.outputs["Emission"], mix_s.inputs[2])
            nt.links.new(mix_s.outputs["Shader"], out_n.inputs["Surface"])


def _apply_posterize_stutter(
    bpy_mod: Any,
    ev: Dict[str, Any],
    char_roots: Dict[str, Any],
    frame_end: int,
) -> None:
    """Implement `3d.md` 五.2.2 local `8fps` Posterize-Time frame stutter + horizontal glitch jitter on target actor."""
    target_id = str(ev.get("target") or "")
    params = ev.get("params") or {}
    loc_s, loc_e = int(ev["local_range"][0]), int(ev["local_range"][1])
    step_n = max(2, int(params.get("step_frames", 3)))  # 24fps / 3 = 8fps!
    jitter_m = float(params.get("jitter_m", 0.035))

    root_o = char_roots.get(target_id)
    if root_o is None:
        return

    # Quantize armature F-curves in `[loc_s .. loc_e]` to `CONSTANT` 8fps holds
    objs = [root_o] + list(root_o.children_recursive)
    for o in objs:
        ad = getattr(o, "animation_data", None)
        act = getattr(ad, "action", None) if ad else None
        if act is None:
            continue
        fcurves = list(getattr(act, "fcurves", []))
        if not fcurves and hasattr(act, "layers"):
            for lyr in act.layers:
                for stp in lyr.strips:
                    for slt in act.slots:
                        bag = stp.channelbag(slt, ensure=False)
                        if bag:
                            fcurves.extend(bag.fcurves)
        for fc in fcurves:
            sampled = [(f, fc.evaluate(float(f))) for f in range(loc_s, min(frame_end, loc_e) + 1, step_n)]
            for kp in fc.keyframe_points:
                if loc_s <= kp.co.x <= loc_e:
                    kp.interpolation = "CONSTANT"
            for f_s, v_s in sampled:
                kp_n = fc.keyframe_points.insert(float(f_s), float(v_s))
                kp_n.interpolation = "CONSTANT"

    # Add 8fps horizontal RGB/glitch micro-displacement on character root
    rng = random.Random(8088 + loc_s)
    base_x = float(root_o.location.x)
    for f in range(loc_s, min(frame_end, loc_e) + 1, step_n):
        dx = rng.choice((-1.0, 1.0, -0.5, 0.6)) * jitter_m
        root_o.location.x = base_x + dx
        root_o.keyframe_insert(data_path="location", index=0, frame=f)
        if root_o.animation_data and root_o.animation_data.action:
            pass
    root_o.location.x = base_x
    if loc_e + 1 <= frame_end:
        root_o.keyframe_insert(data_path="location", index=0, frame=loc_e + 1)


def _apply_world_code_vision(
    bpy_mod: Any,
    scene: Any,
    ev: Dict[str, Any],
    idx_ev: int,
    frame_end: int,
    cam_obj: Any = None,
    new_fcurve_fn: Optional[Callable[[Any, str, int], Any]] = None,
    bind_action_fn: Optional[Callable[[Any, Any], None]] = None,
) -> None:
    """Implement `3d.md` S19 expanding 3D `SphereMask` peeling textures -> `#B8FFD0` wireframe + flowing matrix streams!"""
    import bmesh  # type: ignore[import-not-found]

    params = ev.get("params") or {}
    loc_s, loc_e = int(ev["local_range"][0]), int(ev["local_range"][1])
    trans_frames = max(1, int(params.get("transition_frames", 42)))
    f_full = min(frame_end, loc_s + trans_frames)
    use_sphere = bool(params.get("sphere_peel", True)) and (trans_frames > 4)

    sphere_empty = None
    if use_sphere and new_fcurve_fn is not None and bind_action_fn is not None:
        sphere_empty = bpy_mod.data.objects.new(f"WFX_CodeSphereMask_{idx_ev}", None)
        origin_p = params.get("sphere_origin") or (list(cam_obj.location) if cam_obj is not None else [0.0, -1.8, 1.6])
        sphere_empty.location = (float(origin_p[0]), float(origin_p[1]), float(origin_p[2]))
        scene.collection.objects.link(sphere_empty)
        act_sp = bpy_mod.data.actions.new(name=f"WFX_CodeSphereAct_{idx_ev}")
        max_rad = float(params.get("max_radius_m", 28.0))
        for ax in range(3):
            fcs = new_fcurve_fn(act_sp, "scale", ax)
            fcs.keyframe_points.insert(1.0, 0.02).interpolation = "CONSTANT"
            if loc_s > 1:
                fcs.keyframe_points.insert(float(loc_s), 0.25).interpolation = "LINEAR"
            fcs.keyframe_points.insert(float(f_full), max_rad).interpolation = "BEZIER"
            fcs.keyframe_points.insert(float(frame_end), max_rad * 1.15).interpolation = "LINEAR"
        bind_action_fn(sphere_empty, act_sp)

    # 1. Inject `MixShader(Original, WireframeCodeEmission)` driven by expanding 3D SphereMask!
    upgraded_mats = set()
    for obj in list(scene.objects):
        if obj.type != "MESH":
            continue
        if obj.get("semantic_role") == "sky_clouds" or "dome" in obj.name.lower():
            continue
        for m_slot in obj.material_slots:
            mat = m_slot.material
            if mat is None or not mat.node_tree or mat.name in upgraded_mats:
                continue
            if mat.get("vas_code_exempt") or any(k in mat.name.lower() for k in ("pupil", "catchlight", "whiteeye", "him_eye")):
                continue
            upgraded_mats.add(mat.name)
            nt = mat.node_tree
            out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out_n is None or not out_n.inputs["Surface"].links:
                continue
            orig_socket = out_n.inputs["Surface"].links[0].from_socket

            mix_s = nt.nodes.new("ShaderNodeMixShader")
            wire_n = nt.nodes.new("ShaderNodeWireframe")
            wire_n.use_pixel_size = False
            wire_n.inputs["Size"].default_value = 0.036

            geom_w = nt.nodes.new("ShaderNodeNewGeometry")
            wave_n = nt.nodes.new("ShaderNodeTexWave")
            wave_n.wave_type = "BANDS"
            wave_n.bands_direction = "Z"
            wave_n.inputs["Scale"].default_value = 7.5
            # Animate phase offset so matrix code streams flow vertically!
            if "Phase Offset" in wave_n.inputs:
                wave_n.inputs["Phase Offset"].default_value = 0.0
                wave_n.inputs["Phase Offset"].keyframe_insert(data_path="default_value", frame=1)
                wave_n.inputs["Phase Offset"].default_value = 18.0
                wave_n.inputs["Phase Offset"].keyframe_insert(data_path="default_value", frame=frame_end)

            math_add = nt.nodes.new("ShaderNodeMath")
            math_add.operation = "MAXIMUM"
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.20
            ramp.color_ramp.elements[0].color = (0.004, 0.018, 0.010, 1.0)
            ramp.color_ramp.elements[1].position = 0.70
            # `#B8FFD0` green-white matrix tone (`3d.md` line 89)
            ramp.color_ramp.elements[1].color = (0.48, 1.0, 0.68, 1.0)

            emi_n = nt.nodes.new("ShaderNodeEmission")
            emi_n.inputs["Strength"].default_value = 4.2

            nt.links.new(geom_w.outputs["Position"], wave_n.inputs["Vector"])
            nt.links.new(wire_n.outputs["Fac"], math_add.inputs[0])
            nt.links.new(wave_n.outputs["Fac"], math_add.inputs[1])
            nt.links.new(math_add.outputs["Value"], ramp.inputs["Fac"])
            nt.links.new(ramp.outputs["Color"], emi_n.inputs["Color"])

            nt.links.new(orig_socket, mix_s.inputs[1])
            nt.links.new(emi_n.outputs["Emission"], mix_s.inputs[2])
            nt.links.new(mix_s.outputs["Shader"], out_n.inputs["Surface"])

            if sphere_empty is not None:
                tc_sp = nt.nodes.new("ShaderNodeTexCoord")
                tc_sp.object = sphere_empty
                vlen = nt.nodes.new("ShaderNodeVectorMath")
                vlen.operation = "LENGTH"
                mr_sp = nt.nodes.new("ShaderNodeMapRange")
                mr_sp.inputs["From Min"].default_value = 0.86
                mr_sp.inputs["From Max"].default_value = 1.02
                mr_sp.inputs["To Min"].default_value = 1.0
                mr_sp.inputs["To Max"].default_value = 0.0
                mr_sp.clamp = True
                nt.links.new(tc_sp.outputs["Object"], vlen.inputs[0])
                nt.links.new(vlen.outputs["Value"], mr_sp.inputs["Value"])
                nt.links.new(mr_sp.outputs["Result"], mix_s.inputs["Fac"])
            elif loc_s <= 1 and trans_frames <= 2:
                mix_s.inputs["Fac"].default_value = 1.0
            else:
                mix_s.inputs["Fac"].default_value = 0.0
                mix_s.inputs["Fac"].keyframe_insert(data_path="default_value", frame=1)
                if loc_s > 1:
                    mix_s.inputs["Fac"].keyframe_insert(data_path="default_value", frame=loc_s)
                mix_s.inputs["Fac"].default_value = 1.0
                mix_s.inputs["Fac"].keyframe_insert(data_path="default_value", frame=f_full)

    # 2. Plunge World Sky into Raw Code Void!
    if scene.world and scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            if loc_s <= 1 and trans_frames <= 2:
                bg.inputs[0].default_value = (0.002, 0.010, 0.005, 1.0)
                bg.inputs[1].default_value = 0.15
            else:
                bg.inputs[1].keyframe_insert(data_path="default_value", frame=max(1, loc_s))
                bg.inputs[1].default_value = 0.12
                bg.inputs[1].keyframe_insert(data_path="default_value", frame=f_full)

    # 3. Optional 3D Version Migration Rift (`版本迁移裂缝`) in the distant code mist!
    if params.get("rift_pos"):
        rx, ry, rz = (float(v) for v in params["rift_pos"])
        rift_h = float(params.get("rift_height_m", 7.5))
        rm = bpy_mod.data.meshes.new(f"WFX_VersionRift_{idx_ev}")
        bm = bmesh.new()
        segs = 10
        for si in range(segs):
            u0, u1 = si / float(segs), (si + 1) / float(segs)
            z0, z1 = (u0 - 0.5) * rift_h, (u1 - 0.5) * rift_h
            jx0 = 0.28 * math.sin(si * 2.1)
            jx1 = 0.28 * math.sin((si + 1) * 2.1)
            w0 = 0.42 * math.sin(u0 * math.pi) + 0.05
            w1 = 0.42 * math.sin(u1 * math.pi) + 0.05
            v0 = bm.verts.new((jx0 - w0, 0.0, z0))
            v1 = bm.verts.new((jx0 + w0, 0.0, z0))
            v2 = bm.verts.new((jx1 + w1, 0.0, z1))
            v3 = bm.verts.new((jx1 - w1, 0.0, z1))
            bm.faces.new((v0, v1, v2, v3))
        bm.to_mesh(rm)
        bm.free()
        rmat = _make_chroma_emissive_mat(bpy_mod, f"WFX_VersionRiftMat_{idx_ev}", (0.45, 1.0, 0.96), strength=14.0)
        rm.materials.append(rmat)
        ro = bpy_mod.data.objects.new(f"WFX_VersionRiftObj_{idx_ev}", rm)
        ro.location = (rx, ry, rz)
        scene.collection.objects.link(ro)


def _spawn_diegetic_holo_ui(
    bpy_mod: Any,
    scene: Any,
    ev: Dict[str, Any],
    idx_ev: int,
    frame_end: int,
    cam_obj: Any,
    work_dir: Path,
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_action_fn: Callable[[Any, Any], None],
) -> None:
    """Spawn a 3D glowing Minecraft command/error hologram banner inside 3D world space!"""
    import bmesh  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    params = ev.get("params") or {}
    loc_s, loc_e = int(ev["local_range"][0]), int(ev["local_range"][1])
    text = str(params.get("text") or "[DELETE] TARGET: ENTITY_000")
    pos = [float(v) for v in (params.get("position") or [0.0, 1.2, 2.1])]
    width_m = float(params.get("width_m", 2.2))
    theme = str(params.get("theme", "danger"))  # "danger" | "glitch" | "code"

    if theme == "glitch":
        fg, brd = (255, 64, 255, 255), (220, 0, 240, 240)
        emi_rgb = (0.95, 0.15, 0.95)
    elif theme == "code":
        fg, brd = (88, 255, 132, 255), (42, 224, 96, 240)
        emi_rgb = (0.20, 1.0, 0.45)
    else:
        fg, brd = (255, 86, 86, 255), (255, 42, 48, 240)
        emi_rgb = (1.0, 0.22, 0.24)

    png_p, pw, ph = render_pixel_banner_png(
        work_dir / f"_holo_ui_{idx_ev}.png",
        text=text,
        fg_rgba=fg,
        border_rgba=brd,
        scale=4,
    )
    height_m = width_m * (ph / float(max(1, pw)))

    mesh = bpy_mod.data.meshes.new(f"WFX_HoloBannerMesh_{idx_ev}")
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    hw, hh = width_m * 0.5, height_m * 0.5
    # Facing `-Y` toward default camera; auto-oriented toward `cam_obj` below!
    vs = [bm.verts.new((-hw, -0.006, -hh)), bm.verts.new((hw, -0.006, -hh)), bm.verts.new((hw, -0.006, hh)), bm.verts.new((-hw, -0.006, hh))]
    face = bm.faces.new(vs)
    for lp, uv_c in zip(face.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        lp[uv_l].uv = uv_c
    # Double-sided back quad with distinct vertices (`y = +0.006`) so any camera angle sees crisp text
    vs_b = [bm.verts.new((hw, 0.006, -hh)), bm.verts.new((-hw, 0.006, -hh)), bm.verts.new((-hw, 0.006, hh)), bm.verts.new((hw, 0.006, hh))]
    face_b = bm.faces.new(vs_b)
    for lp, uv_c in zip(face_b.loops, ((1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0))):
        lp[uv_l].uv = uv_c
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy_mod.data.materials.new(name=f"WFX_HoloBannerMat_{idx_ev}")
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "DITHERED"
        except Exception:
            pass
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tnode = nt.nodes.new("ShaderNodeTexImage")
    tnode.image = bpy_mod.data.images.load(str(png_p))
    tnode.interpolation = "Closest"
    if bsdf:
        nt.links.new(tnode.outputs["Color"], bsdf.inputs["Base Color"])
        if "Alpha" in bsdf.inputs:
            nt.links.new(tnode.outputs["Alpha"], bsdf.inputs["Alpha"])
        if "Emission Color" in bsdf.inputs:
            nt.links.new(tnode.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 3.6
    mat["vas_ao_upgraded"] = True
    mat["vas_code_exempt"] = True
    mesh.materials.append(mat)

    ho = bpy_mod.data.objects.new(f"WFX_HoloBannerObj_{idx_ev}", mesh)
    ho["semantic_role"] = "voxel_vfx"
    # 1. Float cleanly above any nearby character head (`Z >= char_z + 2.05 + height_m * 0.5`)
    for o in scene.objects:
        if o.name.startswith("Instance_") and math.hypot(pos[0] - o.location.x, pos[1] - o.location.y) < 1.35:
            pos[2] = max(pos[2], float(o.location.z) + 2.08 + height_m * 0.5)

    yaw = 0.0
    if cam_obj is not None:
        to_cam = Vector(cam_obj.location) - Vector(pos)
        if to_cam.length > 0.1:
            yaw = math.atan2(to_cam.x, -to_cam.y)
            # 2. Check left/center/right rays from camera against static walls & pull clear if occluded!
            deps = bpy_mod.context.evaluated_depsgraph_get()
            from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]
            wall_bvhs = []
            for wo in scene.objects:
                if wo.type == "MESH" and wo.get("semantic_role") == "environment" and wo.visible_get():
                    try:
                        e_wo = wo.evaluated_get(deps)
                        me_wo = e_wo.to_mesh()
                        mw_wo = e_wo.matrix_world
                        vs_wo = [mw_wo @ v.co for v in me_wo.vertices]
                        ps_wo = [p.vertices[:] for p in me_wo.polygons]
                        e_wo.to_mesh_clear()
                        if vs_wo and ps_wo:
                            wall_bvhs.append(BVHTree.FromPolygons(vs_wo, ps_wo))
                    except Exception:
                        pass
            if wall_bvhs:
                side_vec = Vector((math.cos(yaw), math.sin(yaw), 0.0))
                cam_v = Vector(cam_obj.location)
                for _step in range(8):
                    cur_v = Vector(pos)
                    hit_any = False
                    for sx_off in (-hw * 0.95, 0.0, hw * 0.95):
                        edge_pt = cur_v + side_vec * sx_off
                        rdir = edge_pt - cam_v
                        rlen = rdir.length
                        if rlen < 0.25:
                            continue
                        rn = rdir.normalized()
                        for wb in wall_bvhs:
                            hloc, hnorm, _hi, hdist = wb.ray_cast(cam_v, rn, rlen + 0.08)
                            if hloc is not None and hdist <= rlen + 0.05:
                                hit_any = True
                                # Shift away from wall intersection along wall normal + slightly toward camera
                                shift = Vector((hnorm.x if hnorm else 0.0, hnorm.y if hnorm else 0.0, 0.0))
                                if shift.length > 0.05:
                                    pos[0] += shift.normalized().x * 0.25
                                    pos[1] += shift.normalized().y * 0.25
                                to_c = (cam_v - Vector(pos)).normalized()
                                pos[0] += to_c.x * 0.18
                                pos[1] += to_c.y * 0.18
                                break
                        if hit_any:
                            break
                    if not hit_any:
                        break
            to_cam = Vector(cam_obj.location) - Vector(pos)
            if to_cam.length > 0.1:
                yaw = math.atan2(to_cam.x, -to_cam.y)
    ho.location = tuple(pos)
    ho.rotation_euler = (0.0, 0.0, yaw)
    scene.collection.objects.link(ho)

    act = bpy_mod.data.actions.new(name=f"WFX_HoloBannerAct_{idx_ev}")
    fsx, fsy, fsz = (new_fcurve_fn(act, "scale", a) for a in range(3))
    for fr_h, sx_h, sz_h in (
        (1, 0.0, 0.0),
        (max(1, loc_s - 1), 0.0, 0.0),
        (loc_s, 1.15, 0.18),
        (min(frame_end, loc_s + 3), 1.0, 1.0),
        (min(frame_end, loc_e), 1.0, 1.0),
        (min(frame_end, loc_e + 2), 0.0, 0.0),
    ):
        fsx.keyframe_points.insert(float(fr_h), sx_h).interpolation = "LINEAR"
        fsy.keyframe_points.insert(float(fr_h), 1.0 if sx_h > 0 else 0.0).interpolation = "LINEAR"
        fsz.keyframe_points.insert(float(fr_h), sz_h).interpolation = "LINEAR"
    bind_action_fn(ho, act)


def execute_world_fx_events(
    bpy_mod: Any,
    scene: Any,
    events: List[Dict[str, Any]],
    fps: int,
    frame_end: int,
    char_roots: Dict[str, Any],
    prop_roots: Dict[str, Any],
    cam_obj: Any,
    work_dir: Path,
    new_fcurve_fn: Callable[[Any, str, int], Any],
    bind_action_fn: Callable[[Any, Any], None],
) -> None:
    """Dispatch all VSDL v0.2 world-scale dynamic & code-vision events."""
    work_dir.mkdir(parents=True, exist_ok=True)
    for idx_ev, ev in enumerate(events):
        kind = str(ev.get("kind") or "")
        if kind == "chunk_collapse":
            _spawn_chunk_collapse(bpy_mod, scene, ev, idx_ev, fps, frame_end, work_dir, new_fcurve_fn, bind_action_fn)
        elif kind == "digital_dissolve":
            _spawn_digital_dissolve(bpy_mod, scene, ev, idx_ev, fps, frame_end, char_roots, prop_roots, new_fcurve_fn, bind_action_fn)
        elif kind == "beam_ray":
            _spawn_beam_ray(bpy_mod, scene, ev, idx_ev, fps, frame_end, new_fcurve_fn, bind_action_fn)
        elif kind == "world_code_vision":
            _apply_world_code_vision(bpy_mod, scene, ev, idx_ev, frame_end, cam_obj, new_fcurve_fn, bind_action_fn)
        elif kind == "alpha_hard_mist":
            _apply_alpha_hard_mist(bpy_mod, scene, ev)
        elif kind == "posterize_stutter":
            _apply_posterize_stutter(bpy_mod, ev, char_roots, frame_end)
        elif kind == "diegetic_holo_ui":
            _spawn_diegetic_holo_ui(bpy_mod, scene, ev, idx_ev, frame_end, cam_obj, work_dir, new_fcurve_fn, bind_action_fn)
