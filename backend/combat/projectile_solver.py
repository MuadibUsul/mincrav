"""Deforming Recurve Bowstring Animator & 3D Ballistic Arrow Projectile Solver (`Songs of War` Archery).

Delivers genuine physical ranged combat inside Blender 5.3:
1. `solve_shot_projectiles`: Computes exact parabolic gravity trajectories (`p(t) = p0 + v0*t + 0.5*g*t^2`)
   from an archer (`draw_bow_aim` / `shoot_arrow`) to an enemy target or aim point, emitting:
   - Flight curve `[(frame, x, y, z, pitch_deg, yaw_deg), ...]`,
   - Impact frame `f_hit`, shield/armor spark burst, and post-impact embedded stick state!
2. `animate_deforming_bow_and_spawn_projectiles`:
   - Drives `prop_recurve_bow_v2` armature (`limb_up`, `limb_dn` flex + `string_nock` pull & damped twang snap!),
   - Spawns 3D `prop_voxel_arrow_10` (or procedural broadhead fallback) nocked during draw, flying along
     the ballistic arc with tangent pitch alignment, and sticking solidly into the target shield/chest!

Pure Python stdlib + `bpy / bmesh / mathutils` — 100% safe inside isolated Blender 5.3!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from backend.combat.causality_solver import (
    build_causal_defender_kframes,
    compute_projectile_impulse_and_elevation,
    evaluate_causal_interaction,
)
from backend.physics.affordance_db import resolve_prop_physics
from backend.physics.impact_materials import defender_surface, resolve_impact_sfx, should_shatter

GRAVITY_Z_M_S2 = -9.81


def solve_ballistic_arrow_arc(
    start_xyz: Tuple[float, float, float],
    target_xyz: Tuple[float, float, float],
    release_frame: int,
    flight_frames: int,
    shot_frame_end: int,
    fps: int = 24,
    stick_after_hit: bool = True,
    post_hit_recoil_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    restitution: float = 0.32,
    tumble_dps: float = 0.0,
    ground_z_m: float = 0.0,
) -> Dict[str, Any]:
    """Solve exact 3D projectile parabola hitting `target_xyz` at `release_frame + flight_frames`.

    - When `stick_after_hit=True` (sharp arrows/javelins): embeds into target shield/armor with damped shudder.
    - When `stick_after_hit=False` (thrown bottles, rocks, blunt props): rebounds off armor/shield along a
      2nd-stage restitution gravity parabola (`e = restitution`) and settles onto the floor (`ground_z_m + 0.06m`)!
    """
    f_rel = max(1, int(release_frame))
    n_fl = max(3, int(flight_frames))
    f_hit = min(shot_frame_end, f_rel + n_fl)
    t_total = max(1.0 / fps, (f_hit - f_rel) / float(max(12, fps)))

    x0, y0, z0 = float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2])
    x1, y1, z1 = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])

    # Initial velocity `v0` required to land squarely on `(x1, y1, z1)` under `g = -9.81 m/s^2`:
    vx = (x1 - x0) / t_total
    vy = (y1 - y0) / t_total
    vz0 = ((z1 - z0) - 0.5 * GRAVITY_Z_M_S2 * t_total * t_total) / t_total
    vz_impact = vz0 + GRAVITY_Z_M_S2 * t_total

    v_horiz = math.hypot(vx, vy)
    fx = vx / v_horiz if v_horiz > 1e-5 else 0.0
    fy = vy / v_horiz if v_horiz > 1e-5 else 1.0
    yaw_deg = round(math.degrees(math.atan2(-vx, vy)), 3) if v_horiz > 1e-5 else 0.0

    # Pre-compute post-impact bounce velocity when deflected off armor/shield (`stick_after_hit=False`)
    e_rest = max(0.08, min(0.75, float(restitution)))
    vx_b = -vx * e_rest * 0.62 - fy * 0.48
    vy_b = -vy * e_rest * 0.62 + fx * 0.48
    vz_b = max(0.95, abs(vz_impact) * e_rest * 0.55)
    floor_z = float(ground_z_m) + 0.06
    disc = vz_b * vz_b - 2.0 * GRAVITY_Z_M_S2 * (z1 - floor_z)
    t_land = (-vz_b - math.sqrt(max(0.0, disc))) / GRAVITY_Z_M_S2 if disc > 0.0 else 0.35
    t_land = max(0.12, t_land)

    samples: List[Tuple[int, float, float, float, float, float]] = []
    impact_pitch = 0.0
    for f in range(f_rel, shot_frame_end + 1):
        if f <= f_hit:
            t = (f - f_rel) / float(max(12, fps))
            px = x0 + vx * t
            py = y0 + vy * t
            pz = z0 + vz0 * t + 0.5 * GRAVITY_Z_M_S2 * t * t
            vz_t = vz0 + GRAVITY_Z_M_S2 * t
            if abs(tumble_dps) > 1e-3:
                pitch_deg = -25.0 + tumble_dps * t
            else:
                pitch_deg = math.degrees(math.atan2(vz_t, max(1e-4, v_horiz)))
            impact_pitch = pitch_deg
            samples.append((f, round(px, 4), round(py, 4), round(pz, 4), round(pitch_deg, 3), yaw_deg))
        elif stick_after_hit:
            # Arrow remains embedded in target shield/armor, absorbing knockback recoil + subtle shaft shudder!
            dt_post = f - f_hit
            u_rec = min(1.0, dt_post / 8.0)
            rx = post_hit_recoil_vec[0] * (1.0 - (1.0 - u_rec) ** 2.2)
            ry = post_hit_recoil_vec[1] * (1.0 - (1.0 - u_rec) ** 2.2)
            shudder_pitch = impact_pitch + 4.8 * math.exp(-dt_post * 0.45) * math.sin(dt_post * 2.4)
            samples.append(
                (
                    f,
                    round(x1 + rx, 4),
                    round(y1 + ry, 4),
                    round(z1 + post_hit_recoil_vec[2], 4),
                    round(shudder_pitch, 3),
                    yaw_deg,
                )
            )
        else:
            # 2nd-Stage Restitution Bounce off armor/shield onto floor + damped floor roll!
            dt_b = (f - f_hit) / float(max(12, fps))
            if dt_b <= t_land:
                bx = x1 + vx_b * dt_b
                by = y1 + vy_b * dt_b
                bz = max(floor_z, z1 + vz_b * dt_b + 0.5 * GRAVITY_Z_M_S2 * dt_b * dt_b)
                bpitch = impact_pitch - (260.0 if abs(tumble_dps) > 1e-3 else 180.0) * dt_b
                byaw = yaw_deg + 55.0 * dt_b
            else:
                dt_roll = dt_b - t_land
                roll_decay = (1.0 - math.exp(-dt_roll * 4.2)) / 4.2
                bx = x1 + vx_b * t_land + vx_b * 0.45 * roll_decay
                by = y1 + vy_b * t_land + vy_b * 0.45 * roll_decay
                hop = 0.045 * math.exp(-dt_roll * 7.5) * abs(math.sin(dt_roll * 14.0))
                bz = floor_z + hop
                bpitch = 90.0  # Rests sideways on the flagstones!
                byaw = yaw_deg + 55.0 * t_land + 32.0 * roll_decay
            samples.append((f, round(bx, 4), round(by, 4), round(bz, 4), round(bpitch, 3), round(byaw, 3)))

    return {
        "release_frame": f_rel,
        "impact_frame": f_hit,
        "start_xyz": [round(x0, 4), round(y0, 4), round(z0, 4)],
        "target_xyz": [round(x1, 4), round(y1, 4), round(z1, 4)],
        "initial_velocity_m_s": [round(vx, 3), round(vy, 3), round(vz0, 3)],
        "impact_velocity_m_s": [round(vx, 3), round(vy, 3), round(vz_impact, 3)],
        "yaw_deg": yaw_deg,
        "stick_after_hit": stick_after_hit,
        "samples": samples,
    }


def solve_shot_projectiles(
    compiled_chars: List[Dict[str, Any]],
    shot_frame_end: int,
    shot_global_start: int,
    fps: int = 24,
    compiled_events: Optional[List[Dict[str, Any]]] = None,
    resolved_assets_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Auto-detect archers (`shoot_arrow`) AND thrown objects (`throw_prop` events) with full causality!"""
    projectiles: List[Dict[str, Any]] = []
    vfx_out: List[Dict[str, Any]] = []
    sfx_out: List[Dict[str, Any]] = []
    assets_lookup = resolved_assets_meta or {}

    # 1. Ranged Archery (`shoot_arrow`)
    for archer in compiled_chars:
        acts = archer.get("actions") or []
        shoot_act = next((a for a in acts if str(a.get("clip")) == "shoot_arrow"), None)
        if shoot_act is None:
            continue

        loc_s = max(1, int(shoot_act["local_range"][0]))
        f_rel = min(shot_frame_end - 4, loc_s + 3)
        pa = archer.get("move_to") or archer["position"]
        yaw_r = math.radians(float(archer.get("yaw_deg", 0.0)))
        fx, fy = -math.sin(yaw_r), math.cos(yaw_r)

        start_pt = (
            float(pa[0]) + fx * 0.58,
            float(pa[1]) + fy * 0.58,
            float(pa[2]) + 1.36,
        )

        opponents = [c for c in compiled_chars if c is not archer and c.get("mounted_on") != archer.get("instance_id")]
        recoil_vec = (0.0, 0.0, 0.0)
        target_id: Optional[str] = None
        opp_ref: Optional[Dict[str, Any]] = None
        if opponents:
            opp_ref = opponents[0]
            target_id = str(opp_ref.get("instance_id"))
            po = opp_ref.get("move_to") or opp_ref["position"]
            target_pt = (float(po[0]) - fx * 0.24, float(po[1]) - fy * 0.24, float(po[2]) + 1.18)
            dist = math.hypot(target_pt[0] - start_pt[0], target_pt[1] - start_pt[1])
            flight_f = max(4, min(16, int(round((dist / 22.0) * fps))))
        else:
            target_pt = (start_pt[0] + fx * 8.5, start_pt[1] + fy * 8.5, max(0.25, start_pt[2] - 0.35))
            flight_f = min(14, max(5, shot_frame_end - f_rel - 2))

        prelim = solve_ballistic_arrow_arc(
            start_xyz=start_pt,
            target_xyz=target_pt,
            release_frame=f_rel,
            flight_frames=flight_f,
            shot_frame_end=shot_frame_end,
            fps=fps,
            stick_after_hit=True,
        )
        f_hit = int(prelim["impact_frame"])
        threat_dict: Optional[Dict[str, Any]] = None
        if opp_ref is not None:
            imp_ns, elev_d, _ = compute_projectile_impulse_and_elevation(
                "prop_voxel_arrow_10", prelim["impact_velocity_m_s"]
            )
            po = opp_ref.get("move_to") or opp_ref["position"]
            az_d = round(math.degrees(math.atan2(-(start_pt[0] - float(po[0])), start_pt[1] - float(po[1]))), 2)
            th = evaluate_causal_interaction(
                source_id=str(archer["instance_id"]),
                defender=opp_ref,
                kind="projectile",
                weapon_or_prop_id="prop_voxel_arrow_10",
                impact_frame=f_hit,
                impulse_ns=imp_ns,
                elevation_deg=elev_d,
                azimuth_deg=az_d,
                ground_z_m=float(po[2]),
            )
            threat_dict = th.to_dict()
            opp_ref.setdefault("incoming_threats", []).append(threat_dict)
            if th.diagnostic_note:
                opp_ref.setdefault("causality_notes", []).append(th.diagnostic_note)
            recoil_vec = (fx * th.recoil_slide_m, fy * th.recoil_slide_m, 0.0)

        arc = solve_ballistic_arrow_arc(
            start_xyz=start_pt,
            target_xyz=target_pt,
            release_frame=f_rel,
            flight_frames=flight_f,
            shot_frame_end=shot_frame_end,
            fps=fps,
            stick_after_hit=True,
            post_hit_recoil_vec=recoil_vec,
        )
        arc["archer_id"] = str(archer["instance_id"])
        arc["target_id"] = target_id
        arc["prop_asset_id"] = "prop_voxel_arrow_10"
        arc["is_arrow"] = True
        if threat_dict:
            arc["threat_envelope"] = threat_dict
        projectiles.append(arc)

        if f_hit < shot_frame_end:
            vfx_out.append(
                {
                    "kind": "impact_sparks",
                    "local_frame": f_hit,
                    "duration_frames": 12,
                    "position": list(arc["target_xyz"]),
                    "normal": [-fx, -fy, 0.35],
                    "count": 16,
                    "color": [1.0, 0.76, 0.28],
                }
            )
            vfx_out.append(
                {
                    "kind": "dust_puff",
                    "local_frame": f_hit,
                    "duration_frames": 14,
                    "position": [arc["target_xyz"][0], arc["target_xyz"][1], max(0.08, arc["target_xyz"][2] - 1.05)],
                    "count": 10,
                }
            )
            sfx_out.append(
                {
                    "kind": "sfx",
                    "target": resolve_impact_sfx("projectile_sharp", defender_surface(opp_ref))["target"],
                    "local_range": [f_hit, min(shot_frame_end, f_hit + 2)],
                    "global_frame": shot_global_start + f_hit - 1,
                    "params": dict(resolve_impact_sfx("projectile_sharp", defender_surface(opp_ref))["params"]),
                    "anchor_data": {"position": list(arc["target_xyz"])},
                }
            )

    # 2. Thrown Props (`VSDLEvent(kind="throw_prop")` — bottles, rocks, keys, daggers, torches!)
    for ev in compiled_events or ():
        if ev.get("kind") != "throw_prop":
            continue
        params = ev.get("params") or {}
        f_rel = max(2, min(shot_frame_end - 6, int(ev["local_range"][0])))
        prop_id = str(params.get("prop_asset") or "prop_potion_red_31")
        p_meta = assets_lookup.get(prop_id) or {}
        resolved_pid = str(p_meta.get("asset_id") or prop_id)
        prof = resolve_prop_physics(resolved_pid)

        from_actor_id = params.get("from_actor")
        thrower = next((c for c in compiled_chars if c["instance_id"] == from_actor_id), None)
        target_key = str(ev.get("target") or params.get("to_target") or "")
        defender = next(
            (c for c in compiled_chars if c["instance_id"] == target_key or c.get("asset_ref") == target_key),
            None,
        )
        if defender is None and compiled_chars:
            defender = next((c for c in compiled_chars if c is not thrower), compiled_chars[0])

        if thrower is not None:
            pt_s = thrower.get("move_to") or thrower["position"]
            # Inject natural right-arm overhand/underhand toss gesture on thrower!
            thrower["keyframes"] = list(thrower.get("keyframes") or []) + [
                {"local_frame": max(1, f_rel - 4), "bone": "torso", "rot_deg": [8.0, -18.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
                {"local_frame": max(1, f_rel - 4), "bone": "arm_r", "rot_deg": [-28.0, 0.0, -16.0], "loc": None, "scale": None, "interp": "bezier"},
                {"local_frame": f_rel, "bone": "torso", "rot_deg": [-10.0, 16.0, 0.0], "loc": None, "scale": None, "interp": "overshoot"},
                {"local_frame": f_rel, "bone": "arm_r", "rot_deg": [92.0, 0.0, 10.0], "loc": None, "scale": None, "interp": "overshoot"},
                {"local_frame": min(shot_frame_end, f_rel + 9), "bone": "torso", "rot_deg": [0.0, 0.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
                {"local_frame": min(shot_frame_end, f_rel + 9), "bone": "arm_r", "rot_deg": [14.0, 0.0, -6.0], "loc": None, "scale": None, "interp": "bezier"},
            ]
            start_pt = (float(pt_s[0]), float(pt_s[1]), float(pt_s[2]) + 1.15)
        else:
            raw_s = params.get("start_xyz") or [0.0, -3.0, 1.25]
            start_pt = (float(raw_s[0]), float(raw_s[1]), float(raw_s[2]))

        if defender is not None:
            pd = defender.get("move_to") or defender["position"]
            dx_t = float(pd[0]) - start_pt[0]
            dy_t = float(pd[1]) - start_pt[1]
            d_horiz = max(0.5, math.hypot(dx_t, dy_t))
            ux_t, uy_t = dx_t / d_horiz, dy_t / d_horiz
            # Strike outer chestplate / shield surface (`0.22m` in front of defender spine)
            target_pt = (float(pd[0]) - ux_t * 0.22, float(pd[1]) - uy_t * 0.22, float(pd[2]) + 1.16)
            ground_z = float(pd[2])
            if thrower is not None:
                thrower["yaw_deg"] = round(math.degrees(math.atan2(-dx_t, dy_t)), 2)
        else:
            raw_t = params.get("target_xyz") or [0.0, 0.0, 1.15]
            target_pt = (float(raw_t[0]), float(raw_t[1]), float(raw_t[2]))
            d_horiz = max(0.5, math.hypot(target_pt[0] - start_pt[0], target_pt[1] - start_pt[1]))
            ux_t, uy_t = (target_pt[0] - start_pt[0]) / d_horiz, (target_pt[1] - start_pt[1]) / d_horiz
            ground_z = 0.0

        throw_speed = float(params.get("speed_m_s") or prof.default_strike_speed_m_s)
        flight_f = max(4, min(24, int(round((d_horiz / max(2.0, throw_speed)) * fps))))

        prelim = solve_ballistic_arrow_arc(
            start_xyz=start_pt,
            target_xyz=target_pt,
            release_frame=f_rel,
            flight_frames=flight_f,
            shot_frame_end=shot_frame_end,
            fps=fps,
            stick_after_hit=prof.embeds_on_hit,
            restitution=prof.restitution,
            tumble_dps=0.0 if prof.embeds_on_hit else 420.0,
            ground_z_m=ground_z,
        )
        f_hit = int(prelim["impact_frame"])
        stick = prof.embeds_on_hit
        recoil_vec = (0.0, 0.0, 0.0)
        threat_dict = None

        if defender is not None:
            imp_ns, elev_d, _ = compute_projectile_impulse_and_elevation(
                resolved_pid,
                prelim["impact_velocity_m_s"],
                impulse_override_ns=params.get("impulse_override_ns"),
            )
            pd = defender.get("move_to") or defender["position"]
            az_d = round(math.degrees(math.atan2(-(start_pt[0] - float(pd[0])), start_pt[1] - float(pd[1]))), 2)
            th = evaluate_causal_interaction(
                source_id=str(from_actor_id or "thrower"),
                defender=defender,
                kind="thrown_prop",
                weapon_or_prop_id=resolved_pid,
                impact_frame=f_hit,
                impulse_ns=imp_ns,
                elevation_deg=elev_d,
                azimuth_deg=az_d,
                ground_z_m=ground_z,
            )
            threat_dict = th.to_dict()
            defender.setdefault("incoming_threats", []).append(threat_dict)
            if th.diagnostic_note:
                defender.setdefault("causality_notes", []).append(th.diagnostic_note)

            if th.adjusted_clip:
                for act_d in defender.get("actions") or []:
                    if act_d.get("clip") in ("shield_block_impact", "hit_stagger_back", "dodge_roll", "parry_riposte"):
                        act_d["clip"] = th.adjusted_clip
            if th.tier == "IGNORE_NUISANCE":
                stick = False  # Even a light dart/pebble bounces off plate armor when R < 0.08!

            def_kfs = build_causal_defender_kframes(th, shot_frame_end, attacker_dir_xy=(-ux_t, -uy_t))
            defender["keyframes"] = list(defender.get("keyframes") or []) + def_kfs

            base_dx, base_dy, base_dz = float(pd[0]), float(pd[1]), float(pd[2])
            rec_curve: List[Tuple[int, float, float, float]] = []
            for f_c in range(1, shot_frame_end + 1):
                if th.recoil_slide_m <= 1e-4 or f_c <= f_hit:
                    s_off = 0.0
                else:
                    u_c = min(1.0, (f_c - f_hit) / 9.0)
                    s_off = th.recoil_slide_m * (1.0 - (1.0 - u_c) ** 2.3)
                rec_curve.append((f_c, round(base_dx + ux_t * s_off, 4), round(base_dy + uy_t * s_off, 4), round(base_dz, 4)))
            defender["combat_recoil_root"] = rec_curve
            recoil_vec = (ux_t * th.recoil_slide_m, uy_t * th.recoil_slide_m, 0.0)

        arc = solve_ballistic_arrow_arc(
            start_xyz=start_pt,
            target_xyz=target_pt,
            release_frame=f_rel,
            flight_frames=flight_f,
            shot_frame_end=shot_frame_end,
            fps=fps,
            stick_after_hit=stick,
            post_hit_recoil_vec=recoil_vec,
            restitution=prof.restitution,
            tumble_dps=0.0 if stick else 420.0,
            ground_z_m=ground_z,
        )
        arc["archer_id"] = str(from_actor_id or "thrower")
        arc["target_id"] = str(defender["instance_id"]) if defender else None
        arc["prop_asset_id"] = resolved_pid
        arc["prop_file_path"] = p_meta.get("file_path", "")
        arc["prop_format"] = p_meta.get("format", "")
        arc["is_arrow"] = False
        if threat_dict:
            arc["threat_envelope"] = threat_dict
        imp_v = arc.get("impact_velocity_m_s") or [0.0, 0.0, 0.0]
        imp_speed = math.sqrt(sum(float(c) * float(c) for c in imp_v))
        shattered = should_shatter(prof.fragile_shatter, imp_speed)
        arc["impact_speed_m_s"] = round(imp_speed, 3)
        arc["shatter_at_impact"] = shattered
        projectiles.append(arc)

        if f_hit < shot_frame_end:
            if shattered:
                # Glass bursts at the armor/shield contact: shards + liquid droplets rain onto the floor.
                vfx_out.append(
                    {
                        "kind": "glass_shards",
                        "local_frame": f_hit,
                        "duration_frames": 18,
                        "position": list(arc["target_xyz"]),
                        "normal": [-ux_t, -uy_t, 0.3],
                        "count": 14,
                        "color": [0.86, 0.16, 0.20],
                        "ground_z": round(ground_z, 4),
                    }
                )
            else:
                vfx_out.append(
                    {
                        "kind": "impact_sparks" if not prof.fragile_shatter else "dust_puff",
                        "local_frame": f_hit,
                        "duration_frames": 10,
                        "position": list(arc["target_xyz"]),
                        "normal": [-ux_t, -uy_t, 0.35],
                        "count": 8,
                        "color": [0.95, 0.42, 0.42] if prof.fragile_shatter else [0.85, 0.85, 0.85],
                    }
                )
            sfx_spec = resolve_impact_sfx(prof.category, defender_surface(defender), shattered=shattered)
            sfx_out.append(
                {
                    "kind": "sfx",
                    "target": sfx_spec["target"],
                    "local_range": [f_hit, min(shot_frame_end, f_hit + 2)],
                    "global_frame": shot_global_start + f_hit - 1,
                    "params": dict(sfx_spec["params"]),
                    "anchor_data": {"position": list(arc["target_xyz"])},
                }
            )

    return projectiles, vfx_out, sfx_out


def animate_deforming_bow_and_spawn_projectiles(
    bpy_mod: Any,
    scene: Any,
    project_root: Path,
    characters: Sequence[Dict[str, Any]],
    projectiles: Sequence[Dict[str, Any]],
    frame_end: int,
    bind_action_fn: Callable[[Any, Any], None],
    new_fcurve_fn: Callable[[Any, str, int], Any],
) -> int:
    """Animate `prop_recurve_bow_v2` string/limbs & spawn flying 3D ballistic arrows in Blender 5.3."""
    import bmesh  # type: ignore[import-not-found]

    project_root = project_root.resolve()

    # 1. Animate any `prop_recurve_bow_v2` armature equipped on archers!
    for ch in characters:
        inst_id = str(ch["instance_id"])
        bow_arm = next(
            (
                o
                for o in scene.objects
                if o.type == "ARMATURE" and o.name.startswith(f"{inst_id}_Eq_") and "string_nock" in o.pose.bones
            ),
            None,
        )
        if bow_arm is None:
            continue
        acts = ch.get("actions") or []
        draw_ranges = [a["local_range"] for a in acts if a["clip"] == "draw_bow_aim"]
        shoot_ranges = [a["local_range"] for a in acts if a["clip"] == "shoot_arrow"]
        if not draw_ranges and not shoot_ranges:
            continue

        b_act = bpy_mod.data.actions.new(name=f"VAS_BowDraw_{inst_id}")
        fc_nock_y = new_fcurve_fn(b_act, 'pose.bones["string_nock"].location', 2)
        fc_lu_x = new_fcurve_fn(b_act, 'pose.bones["limb_up"].rotation_euler', 0)
        fc_ld_x = new_fcurve_fn(b_act, 'pose.bones["limb_dn"].rotation_euler', 0)

        for f in range(1, frame_end + 1):
            pull = 0.0
            for ds, de in draw_ranges:
                if ds <= f <= de:
                    pull = max(pull, min(1.0, (f - ds + 1) / max(1.0, min(12.0, float(de - ds)))))
            for ss, se in shoot_ranges:
                rel_f = ss + 3
                if ss <= f < rel_f:
                    pull = 1.0
                elif f >= rel_f:
                    dt_f = f - rel_f
                    # Damped high-speed bowstring twang oscillation upon release!
                    pull = -0.18 * math.exp(-dt_f * 0.55) * math.cos(dt_f * 2.6)
            # `string_nock` rest Y_bone is `-Y` (`(0,-0.21,0)->(0,-0.35,0)`), or Z_bone -> let's deform along PoseBone Y (`location[1]` = pull backward `-Y`!)
            fc_nock_y.keyframe_points.insert(float(f), 0.0).interpolation = "LINEAR"
            fc_lu_x.keyframe_points.insert(float(f), math.radians(-14.0 * pull)).interpolation = "LINEAR"
            fc_ld_x.keyframe_points.insert(float(f), math.radians(14.0 * pull)).interpolation = "LINEAR"

        # Also keyframe `location[1]` (`+Y_bone` = World `-Y` pullback!) on `string_nock`
        fc_nock_pull = new_fcurve_fn(b_act, 'pose.bones["string_nock"].location', 1)
        for f in range(1, frame_end + 1):
            pull = 0.0
            for ds, de in draw_ranges:
                if ds <= f <= de:
                    pull = max(pull, min(1.0, (f - ds + 1) / max(1.0, min(12.0, float(de - ds)))))
            for ss, _se in shoot_ranges:
                rel_f = ss + 3
                if ss <= f < rel_f:
                    pull = 1.0
                elif f >= rel_f:
                    dt_f = f - rel_f
                    pull = -0.16 * math.exp(-dt_f * 0.55) * math.cos(dt_f * 2.6)
            fc_nock_pull.keyframe_points.insert(float(f), 0.44 * pull).interpolation = "LINEAR"

        bind_action_fn(bow_arm, b_act)

        # Attach a live Nocked 3D Arrow onto `bow_arm` that pulls back with `string_nock` during `draw_bow_aim`
        # and vanishes on exact `release_frame` when the ballistic flying arrow takes over!
        arrow_nock_blend = project_root / "assets" / "props" / "prop_voxel_arrow_10" / "prop_voxel_arrow_10.blend"
        if arrow_nock_blend.is_file():
            nock_h = bpy_mod.data.objects.new(f"VAS_NockedArrow_{inst_id}", None)
            scene.collection.objects.link(nock_h)
            nock_h.parent = bow_arm
            with bpy_mod.data.libraries.load(str(arrow_nock_blend), link=False) as (nf, nt):
                nt.objects = list(nf.objects)
            for no in nt.objects:
                if no is not None:
                    no.name = f"VAS_NockMesh_{inst_id}_{no.name}"
                    scene.collection.objects.link(no)
                    if no.parent is None:
                        no.parent = nock_h
            n_act = bpy_mod.data.actions.new(name=f"VAS_NockedArrowAct_{inst_id}")
            fc_ny = new_fcurve_fn(n_act, "location", 1)
            fcs_n = [new_fcurve_fn(n_act, "scale", ax) for ax in range(3)]
            nock_h.location = (0.025, 0.22, 0.02)
            for f in range(1, frame_end + 1):
                vis = 0.0
                pull_n = 0.0
                for ds, de in draw_ranges:
                    if ds <= f <= de:
                        vis = 1.0
                        pull_n = max(pull_n, min(1.0, (f - ds + 1) / max(1.0, min(12.0, float(de - ds)))))
                for ss, _se in shoot_ranges:
                    if ss <= f < ss + 3:
                        vis = 1.0
                        pull_n = 1.0
                    elif f >= ss + 3:
                        vis = 0.0
                # Arrow nock sits at `Y = +0.22` taut and slides back `-0.44m` along bow `-Y` as string pulls!
                fc_ny.keyframe_points.insert(float(f), 0.22 - 0.44 * pull_n).interpolation = "LINEAR"
                for fn_s in fcs_n:
                    fn_s.keyframe_points.insert(float(f), vis).interpolation = "CONSTANT"
            bind_action_fn(nock_h, n_act)

    # 2. Spawn 3D Ballistic Flying Arrows!
    if not projectiles:
        return 0

    arrow_blend = project_root / "assets" / "props" / "prop_voxel_arrow_10" / "prop_voxel_arrow_10.blend"
    spawned = 0
    for idx, proj in enumerate(projectiles):
        samples = proj.get("samples") or []
        if not samples:
            continue

        holder = bpy_mod.data.objects.new(f"VAS_BallisticArrow_{idx}", None)
        holder["semantic_role"] = "ballistic_projectile"
        scene.collection.objects.link(holder)

        is_arrow = bool(proj.get("is_arrow", proj.get("prop_asset_id", "prop_voxel_arrow_10") == "prop_voxel_arrow_10"))
        prop_rel_path = str(proj.get("prop_file_path") or "")
        custom_path = (project_root / prop_rel_path).resolve() if prop_rel_path else None

        loaded_objs: List[Any] = []
        if is_arrow and arrow_blend.is_file():
            with bpy_mod.data.libraries.load(str(arrow_blend), link=False) as (df, dt):
                dt.objects = list(df.objects)
            for ao in dt.objects:
                if ao is not None:
                    ao.name = f"VAS_ArrowMesh_{idx}_{ao.name}"
                    scene.collection.objects.link(ao)
                    if ao.parent is None:
                        ao.parent = holder
                    loaded_objs.append(ao)
        elif not is_arrow and custom_path is not None and custom_path.is_file():
            if custom_path.suffix.lower() == ".blend":
                with bpy_mod.data.libraries.load(str(custom_path), link=False) as (df, dt):
                    dt.objects = list(df.objects)
                for ao in dt.objects:
                    if ao is not None:
                        ao.name = f"VAS_ThrownMesh_{idx}_{ao.name}"
                        scene.collection.objects.link(ao)
                        if ao.parent is None:
                            ao.parent = holder
                        loaded_objs.append(ao)
            elif custom_path.suffix.lower() == ".obj":
                verts_o: List[Tuple[float, float, float]] = []
                faces_o: List[List[int]] = []
                for ln in custom_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    st_ln = ln.strip()
                    if st_ln.startswith("v "):
                        ps = st_ln.split()
                        verts_o.append((float(ps[1]), float(ps[2]), float(ps[3])))
                    elif st_ln.startswith("f "):
                        faces_o.append([int(tok.split("/")[0]) - 1 for tok in st_ln.split()[1:]])
                if verts_o and faces_o:
                    m_o = bpy_mod.data.meshes.new(f"VAS_ThrownObjMesh_{idx}")
                    m_o.from_pydata(verts_o, [], faces_o)
                    m_o.update()
                    mat_o = bpy_mod.data.materials.new(name=f"VAS_ThrownObjMat_{idx}")
                    bsdf_o = mat_o.node_tree.nodes.get("Principled BSDF")
                    if bsdf_o:
                        is_pot = "potion" in str(proj.get("prop_asset_id", "")).lower()
                        bsdf_o.inputs["Base Color"].default_value = (0.86, 0.16, 0.20, 1.0) if is_pot else (0.58, 0.54, 0.48, 1.0)
                        bsdf_o.inputs["Roughness"].default_value = 0.22 if is_pot else 0.78
                    m_o.materials.append(mat_o)
                    ao = bpy_mod.data.objects.new(f"VAS_ThrownObj_{idx}", m_o)
                    ao.scale = (0.55, 0.55, 0.55)
                    ao.parent = holder
                    scene.collection.objects.link(ao)
                    loaded_objs.append(ao)

        if not loaded_objs:
            # Procedural fallback (voxel ruby bottle for thrown nuisance props, or broadhead shaft for arrows!)
            m = bpy_mod.data.meshes.new(f"VAS_FallbackProj_{idx}")
            bm = bmesh.new()
            r1 = bmesh.ops.create_cube(bm, size=1.0)
            if is_arrow:
                bmesh.ops.scale(bm, vec=(0.025, 0.85, 0.025), verts=r1["verts"])
            else:
                bmesh.ops.scale(bm, vec=(0.11, 0.11, 0.22), verts=r1["verts"])
            bm.to_mesh(m)
            bm.free()
            p_mat = bpy_mod.data.materials.new(name=f"VAS_FallbackProjMat_{idx}")
            bsdf_p = p_mat.node_tree.nodes.get("Principled BSDF")
            if bsdf_p and not is_arrow:
                bsdf_p.inputs["Base Color"].default_value = (0.86, 0.16, 0.22, 1.0)
                bsdf_p.inputs["Roughness"].default_value = 0.20
            m.materials.append(p_mat)
            ao = bpy_mod.data.objects.new(f"VAS_FallbackProj_{idx}", m)
            ao.parent = holder
            scene.collection.objects.link(ao)

        # Glowing aerodynamic wake streak (strong cyan-white for war-arrows, subtle short toss-arc for thrown bottles!)
        w_mesh = bpy_mod.data.meshes.new(f"VAS_ArrowWake_{idx}")
        bm_w = bmesh.new()
        rw = bmesh.ops.create_cube(bm_w, size=1.0)
        bmesh.ops.scale(bm_w, vec=(0.012, 1.35 if is_arrow else 0.35, 0.012), verts=rw["verts"])
        bmesh.ops.translate(bm_w, vec=(0.0, -0.75 if is_arrow else -0.22, 0.0), verts=rw["verts"])
        bm_w.to_mesh(w_mesh)
        bm_w.free()
        w_mat = bpy_mod.data.materials.new(name=f"VAS_ArrowWakeMat_{idx}")
        bsdf = w_mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.85, 0.95, 1.0, 1.0)
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (0.80, 0.94, 1.0, 1.0)
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 9.5 if is_arrow else 2.2
        w_mat["vas_ao_upgraded"] = True
        w_mesh.materials.append(w_mat)
        wake_obj = bpy_mod.data.objects.new(f"VAS_ArrowWakeObj_{idx}", w_mesh)
        wake_obj.parent = holder
        scene.collection.objects.link(wake_obj)

        act = bpy_mod.data.actions.new(name=f"VAS_ArrowFlight_{idx}")
        fc_lx = new_fcurve_fn(act, "location", 0)
        fc_ly = new_fcurve_fn(act, "location", 1)
        fc_lz = new_fcurve_fn(act, "location", 2)
        fc_rx = new_fcurve_fn(act, "rotation_euler", 0)
        fc_rz = new_fcurve_fn(act, "rotation_euler", 2)
        fc_sx = new_fcurve_fn(act, "scale", 0)
        fc_sy = new_fcurve_fn(act, "scale", 1)
        fc_sz = new_fcurve_fn(act, "scale", 2)

        f_rel = int(proj["release_frame"])
        f_hit = int(proj["impact_frame"])
        shatter_hide = bool(proj.get("shatter_at_impact"))
        if f_rel > 1:
            for fc_s in (fc_sx, fc_sy, fc_sz):
                fc_s.keyframe_points.insert(1.0, 0.0).interpolation = "CONSTANT"
                fc_s.keyframe_points.insert(float(f_rel - 1), 0.0).interpolation = "CONSTANT"

        for f, px, py, pz, pitch_d, yaw_d in samples:
            fc_lx.keyframe_points.insert(float(f), float(px)).interpolation = "LINEAR"
            fc_ly.keyframe_points.insert(float(f), float(py)).interpolation = "LINEAR"
            fc_lz.keyframe_points.insert(float(f), float(pz)).interpolation = "LINEAR"
            fc_rx.keyframe_points.insert(float(f), math.radians(float(pitch_d))).interpolation = "LINEAR"
            fc_rz.keyframe_points.insert(float(f), math.radians(float(yaw_d))).interpolation = "LINEAR"
            # A shattered bottle vanishes on the impact frame (its shards are spawned by the VFX layer).
            vis_v = 0.0 if (shatter_hide and f >= f_hit) else 1.0
            for fc_s in (fc_sx, fc_sy, fc_sz):
                fc_s.keyframe_points.insert(float(f), vis_v).interpolation = "CONSTANT"

        bind_action_fn(holder, act)

        # Hide aerodynamic wake right at `f_hit` so stuck arrow sits cleanly without glowing tail!
        w_act = bpy_mod.data.actions.new(name=f"VAS_ArrowWakeVis_{idx}")
        for ax in range(3):
            fc_ws = new_fcurve_fn(w_act, "scale", ax)
            fc_ws.keyframe_points.insert(1.0, 1.0).interpolation = "CONSTANT"
            fc_ws.keyframe_points.insert(float(f_hit), 0.0).interpolation = "CONSTANT"
        bind_action_fn(wake_obj, w_act)
        spawned += 1

    return spawned
