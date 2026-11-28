"""2D Hand-Drawn Cel VFX Builder (`cel_vfx_builder.py`).

Executes VSDL `"cel_vfx"` events inside headless Blender 5.3:
- `claw_slash_arc`: swept cream-gold crescent arc with dark ink outline at `hand_r`/`hand_l`
- `anger_vein`: comic cross-vein `💢` pulsing beside `head`
- `sparkle_burst`: twinkling 4-point golden-white stars around target
- `puff_smoke`: cel-shaded expanding dust puffs at character feet

100% pure Python stdlib + runtime `bpy`/`bmesh`/`mathutils`.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple


def _make_cel_vfx_mat(
    bpy_mod: Any,
    name: str,
    rgba: Tuple[float, float, float, float],
    emission_strength: float = 1.2,
) -> Any:
    mat = bpy_mod.data.materials.new(name=name)
    mat.use_nodes = True
    mat["vas_ao_upgraded"] = True
    mat["vas_npr_material"] = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = rgba
    emis.inputs["Strength"].default_value = float(emission_strength)
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return mat


def _attach_billboard_track(obj: Any, cam_obj: Any) -> None:
    if cam_obj is None:
        return
    cns = obj.constraints.new("DAMPED_TRACK")
    cns.target = cam_obj
    cns.track_axis = "TRACK_Z"


def _resolve_vfx_anchor(
    target_str: str,
    params: Dict[str, Any],
    char_roots: Dict[str, Any],
    char_arms: Dict[str, Any],
) -> Tuple[Optional[Any], Optional[str], Tuple[float, float, float]]:
    explicit_pos = params.get("position")
    if isinstance(explicit_pos, (list, tuple)) and len(explicit_pos) == 3:
        return None, None, (float(explicit_pos[0]), float(explicit_pos[1]), float(explicit_pos[2]))

    parts = target_str.split(".", 1)
    inst_id = parts[0]
    socket = parts[1] if len(parts) > 1 else "root"

    arm = char_arms.get(inst_id)
    root = char_roots.get(inst_id)
    bone_map = {
        "head": "head",
        "hand_r": "forearm_r",
        "hand_l": "forearm_l",
        "torso": "torso",
        "feet": "root",
        "root": "root",
    }
    bone_name = bone_map.get(socket, socket)
    if arm is not None and bone_name in arm.data.bones:
        return arm, bone_name, (0.0, 0.0, 0.0)
    if root is not None:
        loc = root.location
        z_off = 1.15 if socket == "head" else (0.65 if "hand" in socket else 0.05)
        return root, None, (float(loc.x), float(loc.y), float(loc.z) + z_off)
    return None, None, (0.0, 0.0, 1.0)


def _parent_to_resolved(
    vfx_root: Any,
    parent_obj: Optional[Any],
    bone_name: Optional[str],
    local_offset: Tuple[float, float, float],
) -> None:
    if parent_obj is not None and bone_name is not None and parent_obj.type == "ARMATURE":
        b_ref = parent_obj.data.bones[bone_name]
        vfx_root.parent = parent_obj
        vfx_root.parent_type = "BONE"
        vfx_root.parent_bone = bone_name
        vfx_root.matrix_parent_inverse = b_ref.matrix_local.to_3x3().inverted().to_4x4()
        vfx_root.location = local_offset
    elif parent_obj is not None:
        vfx_root.parent = parent_obj
        vfx_root.location = local_offset
    else:
        vfx_root.location = local_offset


def _key_visibility_window(
    obj: Any,
    loc_s: int,
    loc_e: int,
    frame_end: int,
    scale_peak: float = 1.0,
    pulse: bool = False,
) -> None:
    def _set_vis(f: int, vis: bool, sc: float) -> None:
        obj.hide_render = not vis
        obj.hide_viewport = not vis
        obj.scale = (sc, sc, sc)
        obj.keyframe_insert(data_path="hide_render", frame=f)
        obj.keyframe_insert(data_path="hide_viewport", frame=f)
        obj.keyframe_insert(data_path="scale", frame=f)

    if loc_s > 1:
        _set_vis(1, False, 0.001)
        _set_vis(max(1, loc_s - 1), False, 0.001)
    _set_vis(loc_s, True, scale_peak * 0.35)
    _set_vis(min(frame_end, loc_s + 2), True, scale_peak * 1.15)
    _set_vis(min(frame_end, loc_s + 4), True, scale_peak)

    if pulse and loc_e - loc_s >= 8:
        for f_p in range(loc_s + 6, loc_e, 6):
            mult = 1.18 if ((f_p - loc_s) // 6) % 2 == 0 else 0.92
            obj.scale = (scale_peak * mult, scale_peak * mult, scale_peak * mult)
            obj.keyframe_insert(data_path="scale", frame=f_p)

    if loc_e < frame_end:
        _set_vis(loc_e, True, scale_peak * 0.25)
        _set_vis(min(frame_end, loc_e + 1), False, 0.001)


def _build_claw_slash_mesh(bpy_mod: Any, bmesh_mod: Any, name: str, mat_core: Any, mat_ink: Any) -> Any:
    mesh = bpy_mod.data.meshes.new(name)
    bm = bmesh_mod.new()
    segs = 18
    r_outer = 0.28
    r_inner_base = 0.22
    outer_vs = []
    inner_vs = []
    for i in range(segs + 1):
        u = i / float(segs)
        ang = math.radians(-68.0 + 136.0 * u)
        taper = math.sin(u * math.pi)
        r_in = r_outer - (r_outer - r_inner_base) * taper
        outer_vs.append(bm.verts.new((r_outer * math.cos(ang), r_outer * math.sin(ang), 0.0)))
        inner_vs.append(bm.verts.new((r_in * math.cos(ang), r_in * math.sin(ang), 0.0)))
    for i in range(segs):
        bm.faces.new((inner_vs[i], outer_vs[i], outer_vs[i + 1], inner_vs[i + 1]))
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_core)
    mesh.materials.append(mat_ink)
    obj = bpy_mod.data.objects.new(name, mesh)
    obj.visible_shadow = False
    sol = obj.modifiers.new("Ink", type="SOLIDIFY")
    sol.thickness = -0.014
    sol.offset = 1.0
    sol.use_flip_normals = True
    sol.use_rim = False
    sol.material_offset = 1
    return obj


def _build_anger_vein_mesh(bpy_mod: Any, bmesh_mod: Any, name: str, mat_vein: Any) -> Any:
    mesh = bpy_mod.data.meshes.new(name)
    bm = bmesh_mod.new()
    # 4 comic curved-corner chevrons (`💢`) in XY plane facing +Z
    for sx, sy in ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)):
        pts = [
            (sx * 0.025, sy * 0.11, 0.0),
            (sx * 0.025, sy * 0.038, 0.0),
            (sx * 0.038, sy * 0.025, 0.0),
            (sx * 0.11, sy * 0.025, 0.0),
            (sx * 0.11, sy * 0.052, 0.0),
            (sx * 0.052, sy * 0.052, 0.0),
            (sx * 0.052, sy * 0.11, 0.0),
        ]
        vs = [bm.verts.new(p) for p in pts]
        bm.faces.new(vs)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_vein)
    obj = bpy_mod.data.objects.new(name, mesh)
    obj.visible_shadow = False
    return obj


def _build_star_mesh(bpy_mod: Any, bmesh_mod: Any, name: str, mat_star: Any, radius: float = 0.085) -> Any:
    mesh = bpy_mod.data.meshes.new(name)
    bm = bmesh_mod.new()
    pts: List[Tuple[float, float, float]] = []
    for i in range(8):
        ang = i * (math.pi / 4.0)
        r = radius if i % 2 == 0 else radius * 0.24
        pts.append((r * math.cos(ang), r * math.sin(ang), 0.0))
    vs = [bm.verts.new(p) for p in pts]
    bm.faces.new(vs)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_star)
    obj = bpy_mod.data.objects.new(name, mesh)
    obj.visible_shadow = False
    return obj


def execute_cel_vfx_events(
    bpy_mod: Any,
    scene: Any,
    events: List[Dict[str, Any]],
    fps: int,
    frame_end: int,
    char_roots: Dict[str, Any],
    char_arms: Dict[str, Any],
    cam_obj: Any,
    new_fcurve_fn: Callable[..., Any],
    bind_action_fn: Callable[..., Any],
) -> int:
    """Spawn and keyframe all `kind == 'cel_vfx'` 2D hand-drawn effects for a shot."""
    import bmesh  # type: ignore[import-not-found]

    spawned = 0
    for idx, ev in enumerate(events or []):
        if ev.get("kind") != "cel_vfx":
            continue
        params = dict(ev.get("params") or {})
        effect = str(params.get("effect", "claw_slash_arc")).strip().lower()
        loc_s = max(1, int((ev.get("local_range") or [1, frame_end])[0]))
        loc_e = min(frame_end, max(loc_s + 1, int((ev.get("local_range") or [1, frame_end])[1])))
        scale_v = float(params.get("scale", 1.0))

        parent_obj, bone_name, base_pos = _resolve_vfx_anchor(
            str(ev.get("target", "")), params, char_roots, char_arms
        )

        vfx_root = bpy_mod.data.objects.new(f"CelVFX_{idx}_{effect}", None)
        scene.collection.objects.link(vfx_root)

        if effect == "claw_slash_arc":
            offset = tuple(float(x) for x in params.get("offset", [0.18, 0.08, -0.04]))
            _parent_to_resolved(vfx_root, parent_obj, bone_name, offset if parent_obj else base_pos)
            mat_core = _make_cel_vfx_mat(bpy_mod, f"CelSlashCore_{idx}", (1.0, 0.94, 0.72, 1.0), 1.35)
            mat_ink = _make_cel_vfx_mat(bpy_mod, f"CelSlashInk_{idx}", (0.14, 0.06, 0.03, 1.0), 1.0)
            arc = _build_claw_slash_mesh(bpy_mod, bmesh, f"CelVFX_Slash_{idx}", mat_core, mat_ink)
            scene.collection.objects.link(arc)
            arc.parent = vfx_root
            arc.rotation_euler = (math.radians(90.0), math.radians(-20.0), math.radians(0.0))
            arc.keyframe_insert(data_path="rotation_euler", frame=loc_s)
            arc.rotation_euler = (math.radians(90.0), math.radians(65.0), math.radians(0.0))
            arc.keyframe_insert(data_path="rotation_euler", frame=loc_e)
            _key_visibility_window(arc, loc_s, loc_e, frame_end, scale_peak=scale_v)
            spawned += 1

        elif effect == "anger_vein":
            offset = tuple(float(x) for x in params.get("offset", [0.22, 0.06, 0.22]))
            _parent_to_resolved(vfx_root, parent_obj, bone_name, offset if parent_obj else base_pos)
            mat_red = _make_cel_vfx_mat(bpy_mod, f"CelAngerRed_{idx}", (0.94, 0.16, 0.14, 1.0), 1.15)
            vein = _build_anger_vein_mesh(bpy_mod, bmesh, f"CelVFX_Anger_{idx}", mat_red)
            scene.collection.objects.link(vein)
            vein.parent = vfx_root
            _attach_billboard_track(vein, cam_obj)
            _key_visibility_window(vein, loc_s, loc_e, frame_end, scale_peak=scale_v, pulse=True)
            spawned += 1

        elif effect == "sparkle_burst":
            offset = tuple(float(x) for x in params.get("offset", [0.0, 0.08, 0.10]))
            _parent_to_resolved(vfx_root, parent_obj, bone_name, offset if parent_obj else base_pos)
            mat_gold = _make_cel_vfx_mat(bpy_mod, f"CelSparkleGold_{idx}", (1.0, 0.92, 0.42, 1.0), 1.45)
            star_offsets = [
                (0.32, 0.04, 0.12, 0.95),
                (-0.32, 0.04, 0.10, 0.85),
                (0.28, 0.06, -0.06, 0.72),
                (-0.28, 0.06, -0.05, 0.78),
                (0.18, 0.05, 0.20, 0.80),
            ]
            for s_i, (sx, sy, sz, s_mult) in enumerate(star_offsets):
                st = _build_star_mesh(bpy_mod, bmesh, f"CelVFX_Sparkle_{idx}_{s_i}", mat_gold)
                scene.collection.objects.link(st)
                st.parent = vfx_root
                st.location = (sx, sy, sz)
                _attach_billboard_track(st, cam_obj)
                _key_visibility_window(
                    st,
                    min(frame_end, loc_s + (s_i % 3) * 2),
                    loc_e,
                    frame_end,
                    scale_peak=scale_v * s_mult,
                    pulse=True,
                )
            spawned += 1

        elif effect == "puff_smoke":
            offset = tuple(float(x) for x in params.get("offset", [0.0, 0.0, 0.08]))
            _parent_to_resolved(vfx_root, parent_obj, bone_name, offset if parent_obj else base_pos)
            mat_puff = _make_cel_vfx_mat(bpy_mod, f"CelPuffCream_{idx}", (0.96, 0.94, 0.88, 1.0), 1.0)
            for p_i in range(6):
                ang = p_i * (math.pi / 3.0)
                pmesh = bpy_mod.data.meshes.new(f"CelVFX_Puff_{idx}_{p_i}")
                bm = bmesh.new()
                bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.14)
                bm.to_mesh(pmesh)
                bm.free()
                pmesh.materials.append(mat_puff)
                pobj = bpy_mod.data.objects.new(f"CelVFX_Puff_{idx}_{p_i}", pmesh)
                pobj.visible_shadow = False
                scene.collection.objects.link(pobj)
                pobj.parent = vfx_root
                pobj.location = (0.14 * math.cos(ang), 0.14 * math.sin(ang), 0.04)
                pobj.keyframe_insert(data_path="location", frame=loc_s)
                pobj.location = (0.48 * math.cos(ang), 0.48 * math.sin(ang), 0.24)
                pobj.keyframe_insert(data_path="location", frame=loc_e)
                _key_visibility_window(pobj, loc_s, loc_e, frame_end, scale_peak=scale_v)
            spawned += 1

        elif effect == "sakuga_slash_v2":
            # Multi-layer tapered luminous anime blade slash (blazing core + outer chakra aura!)
            offset = tuple(float(x) for x in params.get("offset", [0.0, 0.55, 1.05]))
            _parent_to_resolved(vfx_root, parent_obj, bone_name, offset if parent_obj else base_pos)
            core_rgba = tuple(float(x) for x in params.get("core_color", [1.0, 0.98, 0.92, 1.0]))
            aura_rgba = tuple(float(x) for x in params.get("aura_color", [0.18, 0.78, 1.0, 1.0]))
            mat_core = _make_cel_vfx_mat(bpy_mod, f"SakugaCore_{idx}", core_rgba, 3.8)
            mat_aura = _make_cel_vfx_mat(bpy_mod, f"SakugaAura_{idx}", aura_rgba, 2.4)
            for layer_i, (r_out, r_in_b, z_off, mat_l) in enumerate(
                ((0.92, 0.85, 0.0, mat_core), (0.98, 0.72, -0.02, mat_aura))
            ):
                m_sl = bpy_mod.data.meshes.new(f"SakugaSlash_{idx}_{layer_i}")
                bm_sl = bmesh.new()
                segs = 28
                o_vs, i_vs = [], []
                for k_s in range(segs + 1):
                    u = k_s / float(segs)
                    ang = math.radians(-105.0 + 210.0 * u)
                    taper = math.sin(u * math.pi) ** 0.75
                    r_in = r_out - (r_out - r_in_b) * taper
                    o_vs.append(bm_sl.verts.new((r_out * math.cos(ang), r_out * math.sin(ang), z_off)))
                    i_vs.append(bm_sl.verts.new((r_in * math.cos(ang), r_in * math.sin(ang), z_off)))
                for k_s in range(segs):
                    bm_sl.faces.new((i_vs[k_s], o_vs[k_s], o_vs[k_s + 1], i_vs[k_s + 1]))
                bm_sl.to_mesh(m_sl)
                bm_sl.free()
                m_sl.materials.append(mat_l)
                sl_o = bpy_mod.data.objects.new(f"SakugaSlash_{idx}_{layer_i}", m_sl)
                sl_o.visible_shadow = False
                scene.collection.objects.link(sl_o)
                sl_o.parent = vfx_root
                tilt_deg = float(params.get("tilt_deg", -24.0))
                sl_o.rotation_euler = (math.radians(tilt_deg), math.radians(18.0), math.radians(-55.0))
                sl_o.keyframe_insert(data_path="rotation_euler", frame=loc_s)
                sl_o.rotation_euler = (math.radians(tilt_deg), math.radians(18.0), math.radians(75.0))
                sl_o.keyframe_insert(data_path="rotation_euler", frame=loc_e)
                _key_visibility_window(sl_o, loc_s, loc_e, frame_end, scale_peak=scale_v)
            spawned += 1

        elif effect == "anime_speedlines" and cam_obj is not None:
            # Camera-space radial manga/anime speedlines framing screen edges!
            vfx_root.parent = cam_obj
            vfx_root.location = (0.0, 0.0, -0.58)
            mat_line = _make_cel_vfx_mat(
                bpy_mod,
                f"AnimeSpeedline_{idx}",
                tuple(float(x) for x in params.get("color", [0.96, 0.98, 1.0, 1.0])),
                1.8,
            )
            m_sp = bpy_mod.data.meshes.new(f"AnimeSpeedlines_{idx}")
            bm_sp = bmesh.new()
            num_rays = int(params.get("count", 42))
            for r_i in range(num_rays):
                ang = (r_i / float(num_rays)) * math.tau + (0.04 if r_i % 2 else 0.0)
                r_in = 0.20 + (0.065 * ((r_i * 7) % 5) / 4.0)
                r_out = 0.62
                half_w = 0.0022 + 0.0018 * ((r_i * 3) % 3)
                ca, sa = math.cos(ang), math.sin(ang)
                px, py = -sa * half_w, ca * half_w
                v0 = bm_sp.verts.new((r_in * ca, r_in * sa, 0.0))
                v1 = bm_sp.verts.new((r_out * ca + px, r_out * sa + py, 0.0))
                v2 = bm_sp.verts.new((r_out * ca - px, r_out * sa - py, 0.0))
                bm_sp.faces.new((v0, v1, v2))
            bm_sp.to_mesh(m_sp)
            bm_sp.free()
            m_sp.materials.append(mat_line)
            sp_o = bpy_mod.data.objects.new(f"AnimeSpeedlines_{idx}", m_sp)
            sp_o.visible_shadow = False
            scene.collection.objects.link(sp_o)
            sp_o.parent = vfx_root
            for f_j in range(loc_s, loc_e + 1, 2):
                sp_o.rotation_euler = (0.0, 0.0, math.radians(((f_j * 17) % 11) - 5.0))
                sp_o.keyframe_insert(data_path="rotation_euler", frame=f_j)
            _key_visibility_window(sp_o, loc_s, loc_e, frame_end, scale_peak=scale_v)
            spawned += 1

        elif effect == "impact_frame" and cam_obj is not None:
            # 1-2 frame theatrical B&W high-contrast Sakuga Impact Flash (Naruto / One Piece signature!)
            vfx_root.parent = cam_obj
            vfx_root.location = (0.0, 0.0, -0.42)
            mat_bg = _make_cel_vfx_mat(bpy_mod, f"ImpactBG_{idx}", (0.01, 0.01, 0.02, 1.0), 1.0)
            mat_burst = _make_cel_vfx_mat(bpy_mod, f"ImpactBurst_{idx}", (1.0, 1.0, 1.0, 1.0), 4.5)
            m_imp = bpy_mod.data.meshes.new(f"ImpactBurst_{idx}")
            bm_i = bmesh.new()
            b_verts = [
                bm_i.verts.new((-0.65, -0.45, -0.02)),
                bm_i.verts.new((0.65, -0.45, -0.02)),
                bm_i.verts.new((0.65, 0.45, -0.02)),
                bm_i.verts.new((-0.65, 0.45, -0.02)),
            ]
            f_bg = bm_i.faces.new(b_verts)
            f_bg.material_index = 0
            for s_i in range(24):
                ang = (s_i / 24.0) * math.tau
                r_tip = 0.52 if s_i % 2 == 0 else 0.24
                w_base = 0.014 if s_i % 2 == 0 else 0.008
                ca, sa = math.cos(ang), math.sin(ang)
                px, py = -sa * w_base, ca * w_base
                v0 = bm_i.verts.new((px, py, 0.0))
                v1 = bm_i.verts.new((-px, -py, 0.0))
                v2 = bm_i.verts.new((r_tip * ca, r_tip * sa, 0.0))
                f_sp = bm_i.faces.new((v0, v1, v2))
                f_sp.material_index = 1
            bm_i.to_mesh(m_imp)
            bm_i.free()
            m_imp.materials.append(mat_bg)
            m_imp.materials.append(mat_burst)
            imp_o = bpy_mod.data.objects.new(f"ImpactFrame_{idx}", m_imp)
            imp_o.visible_shadow = False
            scene.collection.objects.link(imp_o)
            imp_o.parent = vfx_root
            imp_end = min(frame_end, loc_s + max(0, int(params.get("flash_frames", 2)) - 1))
            for f_c, vis in ((1, False), (max(1, loc_s - 1), False), (loc_s, True), (imp_end, True), (min(frame_end, imp_end + 1), False)):
                imp_o.hide_render = not vis
                imp_o.hide_viewport = not vis
                imp_o.keyframe_insert(data_path="hide_render", frame=f_c)
                imp_o.keyframe_insert(data_path="hide_viewport", frame=f_c)
            spawned += 1

    return spawned
