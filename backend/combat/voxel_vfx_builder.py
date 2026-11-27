"""Procedural 3D Voxel VFX Spawner inside Blender 5.3 (`slash_arc`, `impact_sparks`, `shockwave_ring`, `arcane_beam`).

Generates true 3D emissive pixel/voxel meshes animated frame-by-frame with Blender 5.3 slotted actions:
- Zero external image sprites or third-party add-ons required!
- Automatically triggers intense specular armor glints (`POINT` flash light at clash point) and
  pairs cleanly with Blender 5.3 `CompositorNodeGlare` Fog-Glow Bloom!
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List


def _make_emissive_vfx_mat(bpy_mod: Any, name: str, rgb: List[float], strength: float = 16.0) -> Any:
    mat = bpy_mod.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    col4 = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
    if bsdf:
        bsdf.inputs["Base Color"].default_value = col4
        bsdf.inputs["Roughness"].default_value = 0.15
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = col4
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(strength)
    mat["vas_ao_upgraded"] = True  # Exempt pure emissive VFX from AO darkening!
    return mat


def _animate_visibility_scale(
    bpy_mod: Any,
    obj: Any,
    start_f: int,
    dur_f: int,
    frame_end: int,
    bind_action_fn: Callable[[Any, Any], None],
    new_fcurve_fn: Callable[[Any, str, int], Any],
    peak_scale: float = 1.0,
    expand_end_scale: float = 0.0,
) -> None:
    act = bpy_mod.data.actions.new(name=f"VFX_Anim_{obj.name}")
    f0 = max(1, int(start_f))
    f1 = min(frame_end, f0 + max(2, int(dur_f)))
    for ax in range(3):
        fc = new_fcurve_fn(act, "scale", ax)
        pts = [
            (1, 0.0),
            (max(1, f0 - 1), 0.0),
            (f0, peak_scale),
            (max(f0 + 1, (f0 + f1) // 2), peak_scale * (1.15 if expand_end_scale > 0 else 0.92)),
            (f1, expand_end_scale),
            (min(frame_end, f1 + 1), 0.0),
        ]
        for fr, val in pts:
            kp = fc.keyframe_points.insert(float(fr), float(val))
            kp.interpolation = "LINEAR"
    bind_action_fn(obj, act)


def spawn_shot_voxel_vfx(
    bpy_mod: Any,
    scene: Any,
    vfx_events: List[Dict[str, Any]],
    fps: int,
    frame_end: int,
    bind_action_fn: Callable[[Any, Any], None],
    new_fcurve_fn: Callable[[Any, str, int], Any],
) -> int:
    """Spawn all compiled 3D Voxel VFX meshes & impact flash lights into `scene`."""
    if not vfx_events:
        return 0

    import bmesh  # type: ignore[import-not-found]
    from mathutils import Matrix  # type: ignore[import-not-found]

    spawned = 0
    for idx, ev in enumerate(vfx_events):
        kind = str(ev.get("kind") or "")
        pos = ev.get("position") or [0.0, 0.0, 1.2]
        f0 = max(1, int(ev.get("local_frame", 1)))
        dur = max(4, int(ev.get("duration_frames", 10)))
        rgb = ev.get("color") or [1.0, 0.78, 0.28]

        if kind in ("slash_arc", "ribbon_slash"):
            # Smooth Tapered 3D Catmull-Rom Crescent Blade Ribbon (`28` continuous quad segments + UV glow fade!)
            mesh = bpy_mod.data.meshes.new(f"VFX_RibbonSlashMesh_{idx}")
            bm = bmesh.new()
            uv_layer = bm.loops.layers.uv.new("UVMap")
            rad = float(ev.get("radius_m", 1.05))
            n_seg = 28
            rings: List[Tuple[Any, Any, float]] = []
            for s_i in range(n_seg):
                u01 = s_i / float(n_seg - 1)  # 0.0 (tail) -> 1.0 (blazing leading blade tip)
                u_sym = u01 * 2.0 - 1.0
                ang = u_sym * math.radians(74.0)
                width_w = rad * 0.30 * math.sin(u01 * math.pi) ** 0.65 + 0.015
                r_in = max(0.15, rad - width_w)
                r_out = rad + width_w * 0.25
                vi = bm.verts.new((math.sin(ang) * r_in * 0.55, math.cos(ang) * r_in - rad * 0.30, -0.012 * (1.0 - u01)))
                vo = bm.verts.new((math.sin(ang) * r_out * 0.55, math.cos(ang) * r_out - rad * 0.30, 0.012 * u01))
                rings.append((vi, vo, u01))
            for s_i in range(n_seg - 1):
                vi0, vo0, u0 = rings[s_i]
                vi1, vo1, u1 = rings[s_i + 1]
                f_q = bm.faces.new((vi0, vo0, vo1, vi1))
                f_q.loops[0][uv_layer].uv = (u0, 0.0)
                f_q.loops[1][uv_layer].uv = (u0, 1.0)
                f_q.loops[2][uv_layer].uv = (u1, 1.0)
                f_q.loops[3][uv_layer].uv = (u1, 0.0)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(mesh)
            bm.free()

            # Procedural UV Gradient Ribbon Shader (hot white-gold tip -> saturated color mid -> dithered fade tail!)
            mat = _make_emissive_vfx_mat(bpy_mod, f"VFX_RibbonSlashMat_{idx}", rgb, strength=24.0)
            try:
                if hasattr(mat, "surface_render_method"):
                    mat.surface_render_method = "DITHERED"
                nt = mat.node_tree
                bsdf = nt.nodes.get("Principled BSDF")
                uv_n = nt.nodes.new("ShaderNodeUVMap")
                sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
                ramp_n = nt.nodes.new("ShaderNodeValToRGB")
                ramp_n.color_ramp.elements[0].position = 0.05
                ramp_n.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 0.0)
                ramp_n.color_ramp.elements[1].position = 0.88
                ramp_n.color_ramp.elements[1].color = (min(1.0, float(rgb[0]) * 1.15), min(1.0, float(rgb[1]) * 1.15), min(1.0, float(rgb[2]) * 1.15), 1.0)
                nt.links.new(uv_n.outputs["UV"], sep_n.inputs["Vector"])
                nt.links.new(sep_n.outputs["X"], ramp_n.inputs["Fac"])
                if bsdf and "Alpha" in bsdf.inputs:
                    nt.links.new(ramp_n.outputs["Alpha"], bsdf.inputs["Alpha"])
                if bsdf and "Emission Color" in bsdf.inputs:
                    nt.links.new(ramp_n.outputs["Color"], bsdf.inputs["Emission Color"])
            except Exception:
                pass
            mesh.materials.append(mat)
            obj = bpy_mod.data.objects.new(f"VFX_SlashRibbon_{idx}", mesh)
            obj["semantic_role"] = "voxel_vfx"
            obj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
            obj.rotation_euler = (
                0.0,
                math.radians(float(ev.get("tilt_deg", -28.0))),
                math.radians(float(ev.get("yaw_deg", 0.0))),
            )
            scene.collection.objects.link(obj)
            _animate_visibility_scale(bpy_mod, obj, f0, dur, frame_end, bind_action_fn, new_fcurve_fn, peak_scale=1.10)
            spawned += 1

        elif kind == "dust_puff":
            # Translucent matte voxel dust clouds rising & expanding on heavy footfalls, hooves & knockback slides!
            rng_d = random.Random(8801 + idx * 19)
            n_puffs = min(18, max(5, int(ev.get("count", 10))))
            d_mesh = bpy_mod.data.meshes.new(f"VFX_DustCube_{idx}")
            bm_d = bmesh.new()
            bmesh.ops.create_cube(bm_d, size=0.16)
            bm_d.to_mesh(d_mesh)
            bm_d.free()
            d_mat = bpy_mod.data.materials.new(name=f"VFX_DustMat_{idx}")
            if hasattr(d_mat, "surface_render_method"):
                try:
                    d_mat.surface_render_method = "DITHERED"
                except Exception:
                    pass
            dbsdf = d_mat.node_tree.nodes.get("Principled BSDF")
            if dbsdf:
                dbsdf.inputs["Base Color"].default_value = (0.58, 0.53, 0.46, 1.0)
                dbsdf.inputs["Roughness"].default_value = 0.95
                if "Alpha" in dbsdf.inputs:
                    dbsdf.inputs["Alpha"].default_value = 0.52
            d_mesh.materials.append(d_mat)

            f1_d = min(frame_end, f0 + dur)
            for p_i in range(n_puffs):
                po = bpy_mod.data.objects.new(f"VFX_Dust_{idx}_{p_i:02d}", d_mesh)
                po["semantic_role"] = "voxel_vfx"
                scene.collection.objects.link(po)
                ang_d = (2.0 * math.pi * p_i) / n_puffs + rng_d.uniform(-0.25, 0.25)
                spd_r = rng_d.uniform(0.55, 1.65)
                vz_d = rng_d.uniform(0.35, 0.95)

                act_d = bpy_mod.data.actions.new(name=f"VFX_DustAct_{idx}_{p_i:02d}")
                fc_x = new_fcurve_fn(act_d, "location", 0)
                fc_y = new_fcurve_fn(act_d, "location", 1)
                fc_z = new_fcurve_fn(act_d, "location", 2)
                fcs = [new_fcurve_fn(act_d, "scale", ax) for ax in range(3)]
                for fs in fcs:
                    fs.keyframe_points.insert(1.0, 0.0).interpolation = "CONSTANT"
                    if f0 > 1:
                        fs.keyframe_points.insert(float(f0 - 1), 0.0).interpolation = "CONSTANT"
                for f in range(f0, f1_d + 1):
                    dt = (f - f0) / float(max(12, fps))
                    u = (f - f0) / float(max(1, dur))
                    sc = math.sin(u * math.pi) * rng_d.uniform(1.1, 1.75)
                    fc_x.keyframe_points.insert(float(f), float(pos[0]) + math.cos(ang_d) * spd_r * dt).interpolation = "LINEAR"
                    fc_y.keyframe_points.insert(float(f), float(pos[1]) + math.sin(ang_d) * spd_r * dt).interpolation = "LINEAR"
                    fc_z.keyframe_points.insert(float(f), float(pos[2]) + vz_d * dt).interpolation = "LINEAR"
                    for fs in fcs:
                        fs.keyframe_points.insert(float(f), max(0.0, sc)).interpolation = "LINEAR"
                if f1_d < frame_end:
                    for fs in fcs:
                        fs.keyframe_points.insert(float(f1_d + 1), 0.0).interpolation = "CONSTANT"
                bind_action_fn(po, act_d)
            spawned += 1

        elif kind == "impact_sparks":
            rng = random.Random(7001 + idx * 31)
            n_sparks = min(28, max(8, int(ev.get("count", 22))))
            norm = ev.get("normal") or [0.0, -1.0, 0.5]
            mat = _make_emissive_vfx_mat(bpy_mod, f"VFX_SparkMat_{idx}", rgb, strength=24.0)

            # Shared tiny voxel cube mesh across all 22 sparks -> blazing fast!
            sp_mesh = bpy_mod.data.meshes.new(f"VFX_SparkCube_{idx}")
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=0.068)
            bm.to_mesh(sp_mesh)
            bm.free()
            sp_mesh.materials.append(mat)

            for sp_i in range(n_sparks):
                sp_obj = bpy_mod.data.objects.new(f"VFX_Spark_{idx}_{sp_i:02d}", sp_mesh)
                sp_obj["semantic_role"] = "voxel_vfx"
                scene.collection.objects.link(sp_obj)

                vx = float(norm[0]) * rng.uniform(1.4, 3.8) + rng.uniform(-2.6, 2.6)
                vy = float(norm[1]) * rng.uniform(1.4, 3.8) + rng.uniform(-2.6, 2.6)
                vz = rng.uniform(1.8, 4.9)

                act = bpy_mod.data.actions.new(name=f"VFX_SparkAct_{idx}_{sp_i:02d}")
                fc_x = new_fcurve_fn(act, "location", 0)
                fc_y = new_fcurve_fn(act, "location", 1)
                fc_z = new_fcurve_fn(act, "location", 2)
                fc_s0 = new_fcurve_fn(act, "scale", 0)
                fc_s1 = new_fcurve_fn(act, "scale", 1)
                fc_s2 = new_fcurve_fn(act, "scale", 2)

                # Hide prior to `f0`
                for fc_s in (fc_s0, fc_s1, fc_s2):
                    fc_s.keyframe_points.insert(1.0, 0.0).interpolation = "CONSTANT"
                    if f0 > 1:
                        fc_s.keyframe_points.insert(float(f0 - 1), 0.0).interpolation = "CONSTANT"

                f_end_sp = min(frame_end, f0 + dur)
                for f in range(f0, f_end_sp + 1):
                    dt = (f - f0) / float(fps)
                    px = float(pos[0]) + vx * dt
                    py = float(pos[1]) + vy * dt
                    pz = float(pos[2]) + vz * dt - 0.5 * 9.81 * dt * dt
                    if pz < 0.035:
                        pz = 0.035 + abs(pz - 0.035) * 0.32  # Crisp ground bounce!
                    sc = max(0.0, 1.0 - ((f - f0) / float(max(1, dur))) ** 1.3)
                    fc_x.keyframe_points.insert(float(f), px).interpolation = "LINEAR"
                    fc_y.keyframe_points.insert(float(f), py).interpolation = "LINEAR"
                    fc_z.keyframe_points.insert(float(f), pz).interpolation = "LINEAR"
                    for fc_s in (fc_s0, fc_s1, fc_s2):
                        fc_s.keyframe_points.insert(float(f), sc).interpolation = "LINEAR"
                if f_end_sp < frame_end:
                    for fc_s in (fc_s0, fc_s1, fc_s2):
                        fc_s.keyframe_points.insert(float(f_end_sp + 1), 0.0).interpolation = "CONSTANT"

                bind_action_fn(sp_obj, act)

            # High-energy 4-frame Clash Point Light Flash (lights up dark-iron armor & surrounding stones!)
            fl_ld = bpy_mod.data.lights.new(f"VFX_ClashFlash_{idx}", type="POINT")
            fl_ld.color = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
            fl_ld.shadow_soft_size = 0.35
            fl_obj = bpy_mod.data.objects.new(f"VFX_ClashFlash_{idx}", fl_ld)
            fl_obj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
            scene.collection.objects.link(fl_obj)
            for fr, en in ((1, 0.0), (max(1, f0 - 1), 0.0), (f0, 420.0), (min(frame_end, f0 + 3), 90.0), (min(frame_end, f0 + 6), 0.0)):
                fl_ld.energy = en
                fl_ld.keyframe_insert(data_path="energy", frame=fr)
            spawned += 1

        elif kind == "glass_shards":
            # Shattered bottle: flat translucent glass flakes + liquid droplets fly out ballistically,
            # tumble, then settle and STAY on the floor (liquid droplets flatten into small puddles).
            rng_g = random.Random(9901 + idx * 23)
            n_sh = min(20, max(6, int(ev.get("count", 12))))
            norm_g = ev.get("normal") or [0.0, -1.0, 0.3]
            floor_z = float(ev.get("ground_z", 0.0)) + 0.016
            liq_rgb = ev.get("color") or [0.86, 0.16, 0.20]

            def _glassy_mat(name: str, rgba: tuple, rough: float, alpha: float) -> Any:
                m_g = bpy_mod.data.materials.new(name=name)
                if hasattr(m_g, "surface_render_method"):
                    try:
                        m_g.surface_render_method = "DITHERED"
                    except Exception:
                        pass
                b_g = m_g.node_tree.nodes.get("Principled BSDF")
                if b_g:
                    b_g.inputs["Base Color"].default_value = rgba
                    b_g.inputs["Roughness"].default_value = rough
                    if "Alpha" in b_g.inputs:
                        b_g.inputs["Alpha"].default_value = alpha
                m_g["vas_ao_upgraded"] = True
                return m_g

            glass_mat = _glassy_mat(f"VFX_GlassMat_{idx}", (0.80, 0.88, 0.90, 1.0), 0.05, 0.55)
            liq_mat = _glassy_mat(f"VFX_LiquidMat_{idx}", (float(liq_rgb[0]), float(liq_rgb[1]), float(liq_rgb[2]), 1.0), 0.12, 0.85)

            sh_mesh = bpy_mod.data.meshes.new(f"VFX_GlassShard_{idx}")
            bm_g = bmesh.new()
            r_g = bmesh.ops.create_cube(bm_g, size=1.0)
            bmesh.ops.scale(bm_g, vec=(0.05, 0.012, 0.036), verts=r_g["verts"])
            bm_g.to_mesh(sh_mesh)
            bm_g.free()
            sh_mesh.materials.append(glass_mat)

            dr_mesh = bpy_mod.data.meshes.new(f"VFX_LiquidDrop_{idx}")
            bm_l = bmesh.new()
            bmesh.ops.create_cube(bm_l, size=0.032)
            bm_l.to_mesh(dr_mesh)
            bm_l.free()
            dr_mesh.materials.append(liq_mat)

            for g_i in range(n_sh):
                is_liq = g_i % 3 == 0
                go = bpy_mod.data.objects.new(f"VFX_Glass_{idx}_{g_i:02d}", dr_mesh if is_liq else sh_mesh)
                go["semantic_role"] = "voxel_vfx"
                scene.collection.objects.link(go)
                gvx = float(norm_g[0]) * rng_g.uniform(0.5, 1.7) + rng_g.uniform(-1.3, 1.3)
                gvy = float(norm_g[1]) * rng_g.uniform(0.5, 1.7) + rng_g.uniform(-1.3, 1.3)
                gvz = rng_g.uniform(0.4, 2.2)
                spin = (rng_g.uniform(-14.0, 14.0), rng_g.uniform(-14.0, 14.0), rng_g.uniform(-9.0, 9.0))
                z0 = float(pos[2])
                disc_g = gvz * gvz + 2.0 * 9.81 * max(0.0, z0 - floor_z)
                t_land = (gvz + math.sqrt(disc_g)) / 9.81

                act_g = bpy_mod.data.actions.new(name=f"VFX_GlassAct_{idx}_{g_i:02d}")
                fl = [new_fcurve_fn(act_g, "location", a) for a in range(3)]
                fr = [new_fcurve_fn(act_g, "rotation_euler", a) for a in range(3)]
                fs = [new_fcurve_fn(act_g, "scale", a) for a in range(3)]
                for c in fs:
                    c.keyframe_points.insert(1.0, 0.0).interpolation = "CONSTANT"
                    if f0 > 1:
                        c.keyframe_points.insert(float(f0 - 1), 0.0).interpolation = "CONSTANT"

                landed_key_done = False
                for f in range(f0, frame_end + 1):
                    t = (f - f0) / float(max(12, fps))
                    landed = t >= t_land
                    tt = min(t, t_land)
                    px = float(pos[0]) + gvx * tt
                    py = float(pos[1]) + gvy * tt
                    pz = floor_z if landed else z0 + gvz * tt - 0.5 * 9.81 * tt * tt
                    for a, v in enumerate((px, py, max(floor_z, pz))):
                        fl[a].keyframe_points.insert(float(f), v).interpolation = "LINEAR"
                    for a in range(3):
                        fr[a].keyframe_points.insert(float(f), spin[a] * tt).interpolation = "LINEAR"
                    if is_liq and landed:
                        sc_v = (1.9, 1.9, 0.22)  # droplet flattens into a tiny puddle
                    else:
                        sc_v = (1.0, 1.0, 1.0)
                    for a in range(3):
                        fs[a].keyframe_points.insert(float(f), sc_v[a]).interpolation = "CONSTANT"
                    if landed:
                        if landed_key_done:
                            break
                        landed_key_done = True
                bind_action_fn(go, act_g)
            spawned += 1

        elif kind == "shockwave_ring":
            mesh = bpy_mod.data.meshes.new(f"VFX_RingMesh_{idx}")
            bm = bmesh.new()
            n_ring = 16
            for r_i in range(n_ring):
                ang = (2.0 * math.pi * r_i) / n_ring
                ret = bmesh.ops.create_cube(bm, size=1.0)
                vs = ret["verts"]
                bmesh.ops.scale(bm, vec=(0.28, 0.14, 0.12), verts=vs)
                bmesh.ops.rotate(bm, cent=(0.0, 0.0, 0.0), matrix=Matrix.Rotation(ang, 3, "Z"), verts=vs)
                bmesh.ops.translate(bm, vec=(math.cos(ang), math.sin(ang), 0.0), verts=vs)
            bm.to_mesh(mesh)
            bm.free()
            mat = _make_emissive_vfx_mat(bpy_mod, f"VFX_RingMat_{idx}", rgb, strength=10.0)
            mesh.materials.append(mat)
            r_obj = bpy_mod.data.objects.new(f"VFX_Shockwave_{idx}", mesh)
            r_obj["semantic_role"] = "voxel_vfx"
            r_obj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
            scene.collection.objects.link(r_obj)

            max_r = float(ev.get("max_radius_m", 2.2))
            act = bpy_mod.data.actions.new(name=f"VFX_RingAct_{idx}")
            f1 = min(frame_end, f0 + dur)
            for ax, s_pk, s_end in ((0, 0.35, max_r), (1, 0.35, max_r), (2, 1.4, 0.02)):
                fc = new_fcurve_fn(act, "scale", ax)
                for fr, val in ((1, 0.0), (max(1, f0 - 1), 0.0), (f0, s_pk), (f1, s_end), (min(frame_end, f1 + 1), 0.0)):
                    fc.keyframe_points.insert(float(fr), float(val)).interpolation = "LINEAR"
            bind_action_fn(r_obj, act)
            spawned += 1

        elif kind == "arcane_beam":
            mesh = bpy_mod.data.meshes.new(f"VFX_ArcaneMesh_{idx}")
            bm = bmesh.new()
            length_m = float(ev.get("length_m", 4.5))
            # Core beam + outer rotating rune ring!
            ret_b = bmesh.ops.create_cube(bm, size=1.0)
            bmesh.ops.scale(bm, vec=(0.14, length_m, 0.14), verts=ret_b["verts"])
            bmesh.ops.translate(bm, vec=(0.0, length_m * 0.5, 0.0), verts=ret_b["verts"])
            for r_i in range(8):
                ang = (2.0 * math.pi * r_i) / 8.0
                rr = bmesh.ops.create_cube(bm, size=0.12)
                bmesh.ops.translate(bm, vec=(math.cos(ang) * 0.48, 0.12, math.sin(ang) * 0.48), verts=rr["verts"])
            bm.to_mesh(mesh)
            bm.free()
            mat = _make_emissive_vfx_mat(bpy_mod, f"VFX_ArcaneMat_{idx}", rgb, strength=22.0)
            mesh.materials.append(mat)
            b_obj = bpy_mod.data.objects.new(f"VFX_ArcaneBeam_{idx}", mesh)
            b_obj["semantic_role"] = "voxel_vfx"
            b_obj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
            b_obj.rotation_euler = (0.0, 0.0, math.radians(float(ev.get("yaw_deg", 0.0))))
            scene.collection.objects.link(b_obj)
            _animate_visibility_scale(bpy_mod, b_obj, f0, dur, frame_end, bind_action_fn, new_fcurve_fn, peak_scale=1.0)
            spawned += 1

    return spawned
