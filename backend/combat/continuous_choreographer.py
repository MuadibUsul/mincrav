"""`Match-on-Action` Scene-Continuous Multi-Camera Fight Choreographer (`Songs of War` Editing Engine).

Solves Gap #3 — Squared Media's #1 action editing secret:
Instead of resetting fighter animations to frame 0 on every camera cut, `ContinuousBoutChoreographer`
simulates a multi-beat martial duel ONCE across continuous bout timeline `F = 0 .. N_bout - 1`:
  - Continuous World Root trajectories `(x[F], y[F], z[F], yaw[F])` (charges, side-steps, knockback slides),
  - Continuous 5-Layer Organic Bone Euler/Location curves `bone_rot[b][ax][F]`, `bone_loc[b][ax][F]`,
  - Synchronized 3-frame `stepped` Hit-Stops, Ribbon Blade Trails, Impact Sparks & Dust Puffs,
and then slices the continuous simulation across `K` rapid-cut shots `[s_k, e_k)` (`Match-on-Action` cuts
placed 2–3 frames across impact peaks while strictly honoring the 180-degree camera axis!).

Crucially, each shot receives ONLY its deterministic `continuous_pose_slice` window inside `ShotBuildManifest`,
preserving 100% per-shot `ShotHash` incremental render caching!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

from backend.combat.causality_solver import (
    compute_melee_strike_impulse_and_elevation,
    evaluate_causal_interaction,
)
from backend.motion.biped_ik_and_com import (
    apply_grounded_biped_ik,
    build_standing_and_lunge_foot_targets,
    min_jerk,
)
from backend.motion.organic_synthesizer import synthesize_organic_clip_curves
from backend.motion.spring_secondary import apply_character_secondary_springs
from backend.motion.weapon_grip_ik import (
    apply_articulated_hand_finger_curl,
    apply_two_handed_weapon_grip_ik,
)
from backend.physics.affordance_db import resolve_character_tool_effort


@dataclass
class DuelBeatSpec:
    beat_id: str
    start_frame: int
    end_frame: int
    hero_clip: str
    rival_clip: str
    clash_offset_ratio: float = 0.52  # Relative impact point inside `[start_frame, end_frame)`
    style: str = "slash_clash"        # "draw_standoff" | "slash_clash" | "parry_riposte" | "overhead_finisher"


@dataclass
class ContinuousBoutSimulation:
    bout_id: str
    total_frames: int
    fps: int
    actor_states: Dict[str, Dict[str, Any]]  # inst_id -> {root_positions, root_yaws, bone_rot, bone_loc}
    vfx_timeline: List[Dict[str, Any]] = field(default_factory=list)
    sfx_timeline: List[Dict[str, Any]] = field(default_factory=list)
    shake_timeline: List[Dict[str, Any]] = field(default_factory=list)
    recommended_cuts: List[Tuple[int, int, Dict[str, Any]]] = field(default_factory=list)


def _blend_into_master(
    dst: List[float],
    src: Sequence[float],
    f_start: int,
    f_end: int,
    blend_frames: int = 5,
) -> None:
    n = len(dst)
    span = f_end - f_start
    if span <= 0:
        return
    bf = max(1, min(span // 3, blend_frames))
    for k in range(span):
        idx = f_start + k
        if idx < 0 or idx >= n:
            continue
        val = float(src[min(len(src) - 1, k)])
        w = 1.0
        if k < bf and f_start > 0:
            w = min_jerk((k + 1) / float(bf + 1))
        dst[idx] = dst[idx] * (1.0 - w) + val * w


def simulate_continuous_duel_bout(
    bout_id: str,
    hero_cfg: Dict[str, Any],
    rival_cfg: Dict[str, Any],
    total_frames: int,
    fps: int = 24,
    beats: Optional[List[DuelBeatSpec]] = None,
    center_xy: Tuple[float, float, float] = (0.0, 0.5, 0.0),
) -> ContinuousBoutSimulation:
    """Simulate a continuous multi-beat 2-fighter duel across `0 .. total_frames - 1` with zero resets!"""
    n = max(24, int(total_frames))
    cx, cy, cz = float(center_xy[0]), float(center_xy[1]), float(center_xy[2])

    if not beats:
        # Default 4-beat Songs-of-War Choreography (` standoff/advance -> combo clash -> parry spin -> overhead slam `)
        b1 = int(n * 0.24)
        b2 = int(n * 0.52)
        b3 = int(n * 0.76)
        beats = [
            DuelBeatSpec("beat_advance", 0, b1, "sword_slash_combo", "shield_block_impact", 0.72, "slash_clash"),
            DuelBeatSpec("beat_parry", b1, b2, "parry_riposte", "sword_slash_combo", 0.48, "parry_riposte"),
            DuelBeatSpec("beat_counter", b2, b3, "sword_slash_combo", "parry_riposte", 0.50, "slash_clash"),
            DuelBeatSpec("beat_finisher", b3, n, "heavy_overhead_strike", "hit_stagger_back", 0.46, "overhead_finisher"),
        ]

    # 1. Continuous Mutual Root Trajectories (orbiting & advancing dynamically along duel axis!)
    hero_pos: List[Tuple[float, float, float]] = [(cx, cy - 1.55, cz)] * n
    rival_pos: List[Tuple[float, float, float]] = [(cx, cy + 1.55, cz)] * n
    hero_yaw: List[float] = [0.0] * n
    rival_yaw: List[float] = [180.0] * n

    recoil_h = [0.0] * n
    recoil_r = [0.0] * n

    vfx_tl: List[Dict[str, Any]] = []
    sfx_tl: List[Dict[str, Any]] = []
    shk_tl: List[Dict[str, Any]] = []
    impact_frames: List[Tuple[int, str]] = []

    for bt in beats:
        f_imp = max(bt.start_frame + 5, min(bt.end_frame - 5, int(bt.start_frame + (bt.end_frame - bt.start_frame) * bt.clash_offset_ratio)))
        impact_frames.append((f_imp, bt.style))
        # Knockback slide after impact
        for f in range(f_imp + 3, n):
            u = min(1.0, (f - (f_imp + 3)) / 10.0)
            slide = (1.0 - (1.0 - u) ** 2.3) * (0.34 if bt.style == "overhead_finisher" else 0.16)
            if bt.style == "parry_riposte":
                recoil_h[f] = max(recoil_h[f], slide * 0.5)
            else:
                recoil_r[f] = max(recoil_r[f], slide)

    for i in range(n):
        u_all = i / float(max(1, n - 1))
        # Subtle 28-degree martial-arts circling around `center_xy` so fighters aren't glued to a 1D rail!
        ang = math.radians(-14.0 + 28.0 * min_jerk(u_all))
        sep_half = 0.72 - 0.06 * math.sin(u_all * math.pi * 2.0)
        dx_axis = math.sin(ang)
        dy_axis = math.cos(ang)

        h_dist = sep_half + recoil_h[i] - recoil_r[i] * 0.35
        r_dist = sep_half + recoil_r[i]
        hx, hy = cx - dx_axis * h_dist, cy - dy_axis * h_dist
        rx, ry = cx + dx_axis * r_dist, cy + dy_axis * r_dist
        hero_pos[i] = (round(hx, 4), round(hy, 4), round(cz, 4))
        rival_pos[i] = (round(rx, 4), round(ry, 4), round(cz, 4))
        hero_yaw[i] = round(math.degrees(math.atan2(-(rx - hx), ry - hy)), 3)
        rival_yaw[i] = round(math.degrees(math.atan2(-(hx - rx), hy - ry)), 3)

    # 2. Synthesize Continuous 5-Layer Bone Curves across all Beats!
    actor_states: Dict[str, Dict[str, Any]] = {}
    for role_key, cfg, r_pos, r_yaw, is_hero in (
        (str(hero_cfg["instance_id"]), hero_cfg, hero_pos, hero_yaw, True),
        (str(rival_cfg["instance_id"]), rival_cfg, rival_pos, rival_yaw, False),
    ):
        seed_off = 0.25 if is_hero else 1.85
        eq_props = cfg.get("equipped_props") or []
        eff_load, r_mass, l_mass = resolve_character_tool_effort(eq_props)
        b_rot = synthesize_organic_clip_curves(
            "idle", n, fps=fps, loop=True, project_root=PROJECT_ROOT, seed_offset=seed_off, effort_load=eff_load
        )
        b_loc: Dict[str, Dict[int, List[float]]] = {
            "pelvis": {0: [0.0] * n, 1: [0.0] * n, 2: [0.0] * n},
        }
        actor_threats: List[Dict[str, Any]] = []
        opp_cfg = rival_cfg if is_hero else hero_cfg
        for bt in beats:
            clip_nm = bt.hero_clip if is_hero else bt.rival_clip
            opp_clip = bt.rival_clip if is_hero else bt.hero_clip
            span = max(4, bt.end_frame - bt.start_frame)
            c_curves = synthesize_organic_clip_curves(
                clip_nm, span, fps=fps, loop=False, project_root=PROJECT_ROOT, seed_offset=seed_off, effort_load=eff_load
            )
            for bname, axes in c_curves.items():
                dst_b = b_rot.setdefault(bname, {})
                for ax, arr in axes.items():
                    dst_arr = dst_b.setdefault(ax, [0.0] * n)
                    _blend_into_master(dst_arr, arr, bt.start_frame, bt.end_frame, blend_frames=6)

            # Record directional incoming threats when the opponent strikes this actor!
            if opp_clip in ("sword_slash_combo", "heavy_overhead_strike", "parry_riposte", "sow_greatsword_cleave"):
                f_imp_bt = max(
                    bt.start_frame + 5,
                    min(bt.end_frame - 5, int(bt.start_frame + (bt.end_frame - bt.start_frame) * bt.clash_offset_ratio)),
                )
                imp_ns, elev_d, wid = compute_melee_strike_impulse_and_elevation(
                    opp_cfg, attack_clip=opp_clip, style=bt.style
                )
                th = evaluate_causal_interaction(
                    source_id=str(opp_cfg.get("instance_id", "opponent")),
                    defender=cfg,
                    kind="melee",
                    weapon_or_prop_id=wid,
                    impact_frame=f_imp_bt,
                    impulse_ns=imp_ns,
                    elevation_deg=elev_d,
                    azimuth_deg=float(r_yaw[min(n - 1, f_imp_bt)]),
                    ground_z_m=cz,
                )
                actor_threats.append(th.to_dict())
                # If incoming blow is overhead (`elev_d >= 35 deg`), raise defender's left shield arm overhead smoothly!
                if th.defense_zone == "high_roof_block":
                    arm_l_x = b_rot.setdefault("arm_l", {}).setdefault(0, [0.0] * n)
                    for k_f in range(max(0, f_imp_bt - 8), min(n, f_imp_bt + 11)):
                        dist_f = abs(k_f - f_imp_bt)
                        w_g = max(0.0, 1.0 - dist_f / 10.0)
                        w_g = w_g * w_g * (3.0 - 2.0 * w_g)
                        arm_l_x[k_f] = arm_l_x[k_f] * (1.0 - w_g) + 102.0 * w_g

        # Grounded Foot IK + 3D CoM across the continuous bout!
        fl_w, fr_w, com_x, com_y, com_z = build_standing_and_lunge_foot_targets(
            root_positions=r_pos,
            root_yaws_deg=r_yaw,
            primary_clip="sword_slash_combo",
            fps=fps,
        )
        b_loc["pelvis"][0] = com_x
        b_loc["pelvis"][1] = com_z
        b_loc["pelvis"][2] = [-v for v in com_y]
        apply_grounded_biped_ik(b_rot, b_loc, r_pos, r_yaw, fl_w, fr_w)

        # Inject synchronized 3-Frame Hit-Stop freezes right at every `f_imp`!
        for f_imp, _st in impact_frames:
            for bname, axes in b_rot.items():
                for ax, vals in axes.items():
                    if 0 <= f_imp < n:
                        freeze_v = vals[f_imp]
                        for hs in range(1, 4):
                            if f_imp + hs < n:
                                vals[f_imp + hs] = freeze_v

        two_h = apply_two_handed_weapon_grip_ik(b_rot, n, eq_props, primary_clip="sword_slash_combo")
        apply_articulated_hand_finger_curl(b_rot, n, eq_props, [{"clip": "sword_slash_combo", "local_range": [1, n]}], two_handed_active=two_h)

        has_r_wep = any(e.get("socket", "hand_r") == "hand_r" for e in eq_props)
        has_l_shd = any("shield" in str(e.get("asset_id") or e.get("asset") or "").lower() for e in eq_props)
        apply_character_secondary_springs(
            b_rot,
            r_pos,
            fps=fps,
            has_heavy_right_weapon=has_r_wep,
            has_left_shield=has_l_shd,
            right_tool_mass_kg=r_mass,
            left_tool_mass_kg=l_mass,
        )

        actor_states[role_key] = {
            "root_positions": r_pos,
            "root_yaws": r_yaw,
            "bone_rot": b_rot,
            "bone_loc": b_loc,
            "incoming_threats": actor_threats,
        }

    # 3. Emit Ribbon Blade Trails, Clash Sparks, Shockwaves & Dust Puffs in Bout Frame Coordinates (`0 .. n-1`)!
    for f_imp, st in impact_frames:
        hp = hero_pos[min(n - 1, f_imp)]
        rp = rival_pos[min(n - 1, f_imp)]
        mx, my, mz = round((hp[0] + rp[0]) * 0.5, 3), round((hp[1] + rp[1]) * 0.5, 3), round(cz + 1.22, 3)
        is_fin = st == "overhead_finisher"
        vfx_tl.append(
            {
                "bout_frame": max(0, f_imp - 2),
                "kind": "ribbon_slash",
                "duration_frames": 8,
                "position": [mx, my, mz],
                "yaw_deg": hero_yaw[min(n - 1, f_imp)],
                "tilt_deg": -74.0 if is_fin else (-26.0 if st == "slash_clash" else 32.0),
                "color": [1.0, 0.78, 0.24] if is_fin else [0.76, 0.92, 1.0],
                "radius_m": 1.15 if is_fin else 1.02,
            }
        )
        vfx_tl.append(
            {
                "bout_frame": f_imp,
                "kind": "impact_sparks",
                "duration_frames": 15,
                "position": [mx, my, mz],
                "normal": [0.0, -1.0, 0.48],
                "count": 26 if is_fin else 20,
                "color": [1.0, 0.70, 0.18],
            }
        )
        vfx_tl.append(
            {
                "bout_frame": f_imp + 1,
                "kind": "dust_puff",
                "duration_frames": 16,
                "position": [rp[0], rp[1], round(cz + 0.08, 3)],
                "count": 14 if is_fin else 8,
            }
        )
        if is_fin:
            vfx_tl.append(
                {
                    "bout_frame": f_imp + 1,
                    "kind": "shockwave_ring",
                    "duration_frames": 15,
                    "position": [mx, my, round(cz + 0.05, 3)],
                    "max_radius_m": 2.6,
                    "color": [1.0, 0.76, 0.32],
                }
            )
        sfx_tl.append({"bout_frame": f_imp, "target": "sword_clash_sparks.wav", "volume": 0.94, "position": [mx, my, mz]})
        shk_tl.append({"bout_frame": f_imp, "amplitude_m": 0.11 if is_fin else 0.075, "decay_frames": 10})

    # 4. Compute Match-on-Action Camera Cut Windows (`cuts mid-swing across 180-degree right-side axis!`)
    cut1 = max(18, impact_frames[0][0] - 3)   # Cut 3 frames BEFORE first blade collision -> Match-on-Action impact!
    cut2 = min(n - 24, impact_frames[1][0] + 4)  # Cut 4 frames AFTER parry -> catch riposte spin mid-motion!
    cut3 = min(n - 12, max(cut2 + 16, impact_frames[-1][0] - 5))  # Cut right into overhead wind-up apex!
    recommended_cuts = [
        (0, cut1, {"shot_scale": "MLS", "focal_length_mm": 32.0, "offset_xyz": (3.2, -1.8, 1.35), "roll_deg": 0.0}),
        (cut1, cut2, {"shot_scale": "MCU", "focal_length_mm": 50.0, "offset_xyz": (1.85, -0.65, 1.38), "roll_deg": -3.5}),
        (cut2, cut3, {"shot_scale": "MS", "focal_length_mm": 40.0, "offset_xyz": (2.35, 0.95, 1.28), "roll_deg": 2.8}),
        (cut3, n, {"shot_scale": "LS", "focal_length_mm": 28.0, "offset_xyz": (2.95, -1.35, 0.82), "roll_deg": -4.2}),
    ]

    return ContinuousBoutSimulation(
        bout_id=bout_id,
        total_frames=n,
        fps=fps,
        actor_states=actor_states,
        vfx_timeline=vfx_tl,
        sfx_timeline=sfx_tl,
        shake_timeline=shk_tl,
        recommended_cuts=recommended_cuts,
    )


def slice_continuous_bout_for_shot(
    sim: ContinuousBoutSimulation,
    bout_slice_start: int,
    bout_slice_end: int,
    shot_global_start: int,
) -> Dict[str, Any]:
    """Extract deterministic per-shot `[bout_slice_start, bout_slice_end)` pose & VFX window (`1-indexed` local frames)."""
    s0 = max(0, int(bout_slice_start))
    s1 = min(sim.total_frames, max(s0 + 1, int(bout_slice_end)))
    shot_len = s1 - s0

    char_slices: Dict[str, Dict[str, Any]] = {}
    for inst_id, st in sim.actor_states.items():
        r_pos = st["root_positions"][s0:s1]
        r_yaw = st["root_yaws"][s0:s1]
        b_rot_sl: Dict[str, Dict[str, List[float]]] = {}
        for bname, axes in st["bone_rot"].items():
            b_rot_sl[bname] = {str(ax): [round(v, 3) for v in vals[s0:s1]] for ax, vals in axes.items()}
        b_loc_sl: Dict[str, Dict[str, List[float]]] = {}
        for bname, axes in st["bone_loc"].items():
            b_loc_sl[bname] = {str(ax): [round(v, 5) for v in vals[s0:s1]] for ax, vals in axes.items()}
        sliced_threats: List[Dict[str, Any]] = []
        for th in st.get("incoming_threats") or []:
            bf_t = int(th["impact_frame"])
            # Include threats slightly before/after cut boundary (`±8f`) so shield Roof-Block transitions seamlessly across cuts!
            if (s0 - 8) <= bf_t <= (s1 + 8):
                th_c = dict(th)
                th_c["impact_frame"] = (bf_t - s0) + 1
                sliced_threats.append(th_c)
        char_slices[inst_id] = {
            "root_positions": [list(p) for p in r_pos],
            "root_yaws": [round(y, 3) for y in r_yaw],
            "bone_rot": b_rot_sl,
            "bone_loc": b_loc_sl,
            "incoming_threats": sliced_threats,
        }

    vfx_sl: List[Dict[str, Any]] = []
    for v in sim.vfx_timeline:
        bf = int(v["bout_frame"])
        if s0 <= bf < s1:
            vc = {k: val for k, val in v.items() if k != "bout_frame"}
            vc["local_frame"] = (bf - s0) + 1
            vfx_sl.append(vc)

    sfx_sl: List[Dict[str, Any]] = []
    for s in sim.sfx_timeline:
        bf = int(s["bout_frame"])
        if s0 <= bf < s1:
            lf = (bf - s0) + 1
            sfx_sl.append(
                {
                    "kind": "sfx",
                    "target": s["target"],
                    "local_range": [lf, min(shot_len, lf + 2)],
                    "global_frame": shot_global_start + (lf - 1),
                    "params": {"volume": s["volume"]},
                    "anchor_data": {"position": s["position"]},
                }
            )

    shk_sl: List[Dict[str, Any]] = []
    for sh in sim.shake_timeline:
        bf = int(sh["bout_frame"])
        if s0 <= bf < s1:
            shk_sl.append(
                {
                    "local_frame": (bf - s0) + 1,
                    "amplitude_m": sh["amplitude_m"],
                    "decay_frames": sh["decay_frames"],
                }
            )

    return {
        "characters": char_slices,
        "vfx_events": vfx_sl,
        "sfx_events": sfx_sl,
        "camera_shake": shk_sl,
    }
