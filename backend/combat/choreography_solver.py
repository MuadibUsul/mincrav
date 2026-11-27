"""Paired Combat Choreography Solver: Strike Reach Locking, 3-Frame Hit-Stop, Recoil Physics & VFX Sync.

Enables Squared-Media / Songs-of-War-grade action scenes:
1. `COMBAT_MOTION_CLIPS`: 10 high-energy combat, archery, arcane & horseback motion definitions.
2. `solve_paired_combat_exchange`:
   - Locks mutual facing `yaw_deg` and exact weapon engagement spacing (`1.42m` greatsword / `1.18m` sword)
     so melee strikes connect solidly against shields/armor instead of swinging at empty air!
   - Injects a synchronized `3`-frame `STEPPED` Hit-Stop freeze (`impact_frame .. impact_frame + 3`) on both
     attacker and defender bones, followed by Newton knockback recoil (`0.26m` damped slide) and overshoot!
   - Emits frame-exact 3D Voxel VFX (`slash_arc`, `impact_sparks`, `shockwave_ring`, `arcane_beam`) and
     stereo combat SFX (`sword_clash_sparks.wav`, `bow_release_twang.wav`, `arcane_blast_surge.wav`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

COMBAT_MOTION_CLIPS: Dict[str, Dict[str, Any]] = {
    "sword_slash_combo": {
        "clip_id": "sword_slash_combo",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 28,
        "loop": False,
        "root_motion": False,
        "body_mask": "full",
        "foot_lock": True,
        "bones": ["torso", "head", "arm_r", "forearm_r", "arm_l", "leg_l", "leg_r"],
        "requires_anchor": False,
    },
    "heavy_overhead_strike": {
        "clip_id": "heavy_overhead_strike",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 32,
        "loop": False,
        "root_motion": False,
        "body_mask": "full",
        "foot_lock": True,
        "bones": ["pelvis", "torso", "head", "arm_r", "forearm_r", "arm_l", "forearm_l", "leg_l", "leg_r"],
        "requires_anchor": False,
    },
    "shield_block_impact": {
        "clip_id": "shield_block_impact",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 24,
        "loop": False,
        "root_motion": False,
        "body_mask": "full",
        "foot_lock": True,
        "bones": ["pelvis", "torso", "head", "arm_l", "forearm_l", "arm_r", "leg_l", "leg_r"],
        "requires_anchor": False,
    },
    "parry_riposte": {
        "clip_id": "parry_riposte",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 28,
        "loop": False,
        "root_motion": False,
        "body_mask": "full",
        "foot_lock": True,
        "bones": ["torso", "head", "arm_r", "forearm_r", "arm_l"],
        "requires_anchor": False,
    },
    "hit_stagger_back": {
        "clip_id": "hit_stagger_back",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 22,
        "loop": False,
        "root_motion": False,
        "body_mask": "full",
        "foot_lock": False,
        "bones": ["pelvis", "torso", "head", "arm_l", "arm_r", "leg_l", "leg_r"],
        "requires_anchor": False,
    },
    "dodge_roll": {
        "clip_id": "dodge_roll",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 24,
        "loop": False,
        "root_motion": True,
        "body_mask": "full",
        "foot_lock": False,
        "bones": ["pelvis", "torso", "head", "arm_l", "arm_r", "leg_l", "leg_r"],
        "requires_anchor": False,
    },
    "draw_bow_aim": {
        "clip_id": "draw_bow_aim",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 26,
        "loop": False,
        "root_motion": False,
        "body_mask": "upper",
        "foot_lock": True,
        "bones": ["torso", "head", "arm_l", "forearm_l", "arm_r", "forearm_r"],
        "requires_anchor": False,
    },
    "shoot_arrow": {
        "clip_id": "shoot_arrow",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 22,
        "loop": False,
        "root_motion": False,
        "body_mask": "upper",
        "foot_lock": True,
        "bones": ["torso", "head", "arm_l", "forearm_l", "arm_r", "forearm_r"],
        "requires_anchor": False,
    },
    "cast_arcane_spell": {
        "clip_id": "cast_arcane_spell",
        "version": "1.0.0",
        "category": "combat",
        "cycle_frames": 30,
        "loop": False,
        "root_motion": False,
        "body_mask": "upper",
        "foot_lock": True,
        "bones": ["torso", "head", "arm_l", "forearm_l", "arm_r", "forearm_r"],
        "requires_anchor": False,
    },
    "ride_mount_gallop": {
        "clip_id": "ride_mount_gallop",
        "version": "1.0.0",
        "category": "locomotion",
        "cycle_frames": 18,
        "loop": True,
        "root_motion": False,
        "body_mask": "full",
        "foot_lock": False,
        "bones": ["pelvis", "torso", "head", "leg_l", "shin_l", "leg_r", "shin_r", "arm_l", "arm_r"],
        "requires_anchor": False,
    },
}

from backend.combat.causality_solver import (
    build_causal_defender_kframes,
    compute_melee_strike_impulse_and_elevation,
    evaluate_causal_interaction,
)

MELEE_ATTACK_CLIPS = {
    "sword_slash_combo",
    "heavy_overhead_strike",
    "parry_riposte",
    "sow_greatsword_cleave",
    "sow_jump_slam_attack",
    "sow_dual_slash_combo",
    "sow_spin_sweep",
    "sow_shield_bash_push",
}
DEFEND_OR_HIT_CLIPS = {
    "shield_block_impact",
    "hit_stagger_back",
    "parry_riposte",
    "dodge_roll",
    "sow_acrobatic_roll",
    "sow_shield_wall_brace",
    "sow_heavy_parry_spark",
    "sow_kneel_exhausted",
}


@dataclass
class CombatExchangeResult:
    attacker_id: str
    defender_id: str
    impact_frame: int
    hitstop_frames: int
    contact_point: Tuple[float, float, float]
    attacker_kframes: List[Dict[str, Any]] = field(default_factory=list)
    defender_kframes: List[Dict[str, Any]] = field(default_factory=list)
    defender_recoil_curve: List[Tuple[int, float, float, float]] = field(default_factory=list)
    vfx_events: List[Dict[str, Any]] = field(default_factory=list)
    sfx_events: List[Dict[str, Any]] = field(default_factory=list)
    camera_shake_impulse: Optional[Dict[str, Any]] = None
    threat_envelope: Optional[Dict[str, Any]] = None
    causality_notes: List[str] = field(default_factory=list)


def _yaw_facing_xy(from_xy: Sequence[float], to_xy: Sequence[float]) -> float:
    """Character `+Y` forward in Z-up right-handed space -> `yaw_deg = -atan2(dx, dy)` in degrees."""
    dx = float(to_xy[0]) - float(from_xy[0])
    dy = float(to_xy[1]) - float(from_xy[1])
    if math.hypot(dx, dy) < 1e-4:
        return 0.0
    return round(math.degrees(math.atan2(-dx, dy)), 2)


def solve_paired_combat_exchange(
    attacker: Dict[str, Any],
    defender: Dict[str, Any],
    shot_frame_end: int,
    shot_global_start: int,
    impact_frame: Optional[int] = None,
    style: str = "heavy_clash",
) -> CombatExchangeResult:
    """Solve synchronized two-actor melee clash: reach lock, 3-frame STEPPED Hit-Stop, recoil & 3D VFX!"""
    pa = list(attacker.get("move_to") or attacker["position"])
    pd = list(defender.get("move_to") or defender["position"])
    dx = float(pd[0]) - float(pa[0])
    dy = float(pd[1]) - float(pa[1])
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        ux, uy = 0.0, 1.0
        dist = 1.38
    else:
        ux, uy = dx / dist, dy / dist

    # Lock engagement distance so broadswords & tower shields physically collide (`1.38m` optimal reach!)
    eq_str = " ".join(str(e.get("asset_id") or "") for e in (attacker.get("equipped_props") or [])).lower()
    strike_reach = 1.44 if ("greatsword" in eq_str or "golem" in str(attacker.get("asset_id", ""))) else 1.24
    if dist > strike_reach + 0.35 or dist < 0.85:
        # Snap or advance attacker to exact `strike_reach` in front of defender!
        pa[0] = round(float(pd[0]) - ux * strike_reach, 3)
        pa[1] = round(float(pd[1]) - uy * strike_reach, 3)
        if attacker.get("move_to"):
            attacker["move_to"] = pa
        else:
            attacker["position"] = pa

    attacker["yaw_deg"] = _yaw_facing_xy(pa, pd)
    defender["yaw_deg"] = _yaw_facing_xy(pd, pa)

    f_hit = impact_frame if impact_frame is not None else max(8, min(shot_frame_end - 8, int(round(shot_frame_end * 0.44))))
    att_clip = next(
        (str(a.get("clip")) for a in (attacker.get("actions") or []) if a.get("clip") in MELEE_ATTACK_CLIPS),
        "sword_slash_combo",
    )
    impulse_ns, elev_deg, wep_id = compute_melee_strike_impulse_and_elevation(
        attacker, attack_clip=att_clip, style=style
    )
    def_to_att_yaw = _yaw_facing_xy(pd, pa)
    threat = evaluate_causal_interaction(
        source_id=str(attacker["instance_id"]),
        defender=defender,
        kind="melee",
        weapon_or_prop_id=wep_id,
        impact_frame=f_hit,
        impulse_ns=impulse_ns,
        elevation_deg=elev_deg,
        azimuth_deg=def_to_att_yaw,
        ground_z_m=float(pd[2]),
    )

    notes: List[str] = []
    if threat.diagnostic_note:
        notes.append(threat.diagnostic_note)
    if threat.adjusted_clip:
        for act_d in defender.get("actions") or []:
            if act_d.get("clip") in DEFEND_OR_HIT_CLIPS:
                act_d["clip"] = threat.adjusted_clip
                if threat.adjusted_clip in ("dodge_roll", "sow_acrobatic_roll"):
                    act_d["foot_lock"] = False
                break

    hitstop = threat.hitstop_frames
    f_windup = max(2, f_hit - 7)
    f_release = min(shot_frame_end - 2, f_hit + max(1, hitstop))
    f_settle = min(shot_frame_end, f_release + 9)

    is_overhead = elev_deg >= 35.0
    interp_hit = "stepped" if hitstop >= 2 else "bezier"

    # 1. Attacker Anticipation Coil -> Impact Hit-Stop (STEPPED) -> Follow-Through Overshoot!
    att_kfs = [
        {"local_frame": f_windup, "bone": "torso", "rot_deg": [14.0, -24.0, 0.0], "loc": None, "scale": None, "interp": "anticipation"},
        {"local_frame": f_windup, "bone": "arm_r", "rot_deg": [132.0 if is_overhead else 98.0, 0.0, -28.0], "loc": None, "scale": None, "interp": "anticipation"},
        {"local_frame": f_hit, "bone": "torso", "rot_deg": [-18.0, 26.0, 0.0], "loc": None, "scale": None, "interp": interp_hit},
        {"local_frame": f_hit, "bone": "arm_r", "rot_deg": [38.0, 12.0, 16.0], "loc": None, "scale": None, "interp": interp_hit},
        {"local_frame": f_release, "bone": "torso", "rot_deg": [-18.0, 26.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
        {"local_frame": f_release, "bone": "arm_r", "rot_deg": [38.0, 12.0, 16.0], "loc": None, "scale": None, "interp": "overshoot"},
        {"local_frame": f_settle, "bone": "torso", "rot_deg": [-6.0, 8.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
        {"local_frame": f_settle, "bone": "arm_r", "rot_deg": [22.0, 0.0, -10.0], "loc": None, "scale": None, "interp": "bezier"},
    ]

    # 2. Causal & Threat-Vector Defender Response (Glance / Roof-Block / Mid-Wall / Evasive Roll / Guard-Break)!
    def_kfs = build_causal_defender_kframes(threat, shot_frame_end, attacker_dir_xy=(-ux, -uy))

    # 3. Defender Root Trajectory (0.0m Nuisance Ignore vs Damped Knockback Slide vs Lateral Evasive Roll!)
    recoil_dist = threat.recoil_slide_m
    recoil_curve: List[Tuple[int, float, float, float]] = []
    base_dx, base_dy, base_dz = float(pd[0]), float(pd[1]), float(pd[2])
    if threat.defense_zone == "evasive_roll":
        # Lateral dive-roll perpendicular to attack vector (`(-uy, ux)`) clearing the crushing impact zone!
        perp_x, perp_y = -uy, ux
        roll_start = max(1, f_hit - 6)
        roll_end = min(shot_frame_end, f_hit + 10)
        for f in range(1, shot_frame_end + 1):
            if f <= roll_start:
                u_r = 0.0
            elif f >= roll_end:
                u_r = 1.0
            else:
                t_r = (f - roll_start) / float(max(1, roll_end - roll_start))
                u_r = t_r * t_r * (3.0 - 2.0 * t_r)
            lat_off = recoil_dist * u_r
            back_off = 0.35 * recoil_dist * u_r
            recoil_curve.append((
                f,
                round(base_dx + perp_x * lat_off + ux * back_off, 4),
                round(base_dy + perp_y * lat_off + uy * back_off, 4),
                round(base_dz, 4),
            ))
    else:
        for f in range(1, shot_frame_end + 1):
            if recoil_dist <= 1e-4 or f <= f_release:
                s_off = 0.0
            else:
                u = min(1.0, (f - f_release) / float(max(1, f_settle - f_release + 2)))
                # Fast impulse deceleration under static/kinetic friction (`1 - (1 - u)^2.4`)
                s_off = recoil_dist * (1.0 - (1.0 - u) ** 2.4)
            recoil_curve.append((f, round(base_dx + ux * s_off, 4), round(base_dy + uy * s_off, 4), round(base_dz, 4)))

    # 4. Exact 3D Clash Contact Point (`Z = 1.44m` overhead Roof-Block vs `1.18m` chest vs ground crater on evasive roll!)
    cx = round((float(pa[0]) + float(pd[0])) * 0.5, 3)
    cy = round((float(pa[1]) + float(pd[1])) * 0.5, 3)
    cz = round(float(threat.contact_z_m), 3)
    slash_yaw = _yaw_facing_xy(pa, pd)
    spark_norm = [-ux * 0.45, -uy * 0.45, 0.88] if threat.defense_zone == "high_roof_block" else [-ux, -uy, 0.45]

    vfx_list: List[Dict[str, Any]] = [
        {
            "kind": "slash_arc",
            "local_frame": max(1, f_hit - 2),
            "duration_frames": 7,
            "position": [cx, cy, cz],
            "yaw_deg": slash_yaw,
            "tilt_deg": -72.0 if is_overhead else -28.0,
            "color": [1.0, 0.78, 0.28] if is_overhead else [0.82, 0.92, 1.0],
            "radius_m": 1.05,
        },
        {
            "kind": "impact_sparks",
            "local_frame": f_hit,
            "duration_frames": 16 if threat.tier != "IGNORE_NUISANCE" else 8,
            "position": [cx, cy, cz],
            "normal": spark_norm,
            "count": 24 if threat.tier != "IGNORE_NUISANCE" else 8,
            "color": [1.0, 0.68, 0.16],
        },
    ]
    if is_overhead or threat.defense_zone == "evasive_roll":
        vfx_list.append(
            {
                "kind": "shockwave_ring",
                "local_frame": f_hit + 1,
                "duration_frames": 14,
                "position": [cx, cy, round(min(float(pa[2]), float(pd[2])) + 0.05, 3)],
                "max_radius_m": 2.65 if threat.defense_zone == "evasive_roll" else 2.35,
                "color": [0.95, 0.76, 0.42],
            }
        )

    sfx_list = [
        {
            "kind": "sfx",
            "target": "sword_clash_sparks.wav",
            "local_range": [f_hit, min(shot_frame_end, f_hit + 2)],
            "global_frame": shot_global_start + (f_hit - 1),
            "params": {"volume": 0.45 if threat.tier == "IGNORE_NUISANCE" else 0.92},
            "anchor_data": {"position": [cx, cy, cz]},
        }
    ]

    shake_amp = 0.0 if threat.tier == "IGNORE_NUISANCE" else (0.12 if threat.tier == "OVERWHELM_EVADE_OR_CRUSH" else 0.085)
    cam_shk = {"local_frame": f_hit, "amplitude_m": shake_amp, "decay_frames": 9} if shake_amp > 0.0 else None

    return CombatExchangeResult(
        attacker_id=attacker["instance_id"],
        defender_id=defender["instance_id"],
        impact_frame=f_hit,
        hitstop_frames=hitstop,
        contact_point=(cx, cy, cz),
        attacker_kframes=att_kfs,
        defender_kframes=def_kfs,
        defender_recoil_curve=recoil_curve,
        vfx_events=vfx_list,
        sfx_events=sfx_list,
        camera_shake_impulse=cam_shk,
        threat_envelope=threat.to_dict(),
        causality_notes=notes,
    )


def solve_shot_combat_choreography(
    compiled_chars: List[Dict[str, Any]],
    shot_frame_end: int,
    shot_global_start: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Auto-detect melee clashes, bow shots, and arcane spellcasts in a shot and return `(vfx, sfx, cam_shake)`."""
    vfx_out: List[Dict[str, Any]] = []
    sfx_out: List[Dict[str, Any]] = []
    cam_shake: Optional[Dict[str, Any]] = None

    # 1. Paired Melee Exchange Detection (`attacker` with melee clip + `defender` with defend/stagger clip)
    attackers = [
        c for c in compiled_chars
        if any(a.get("clip") in MELEE_ATTACK_CLIPS for a in (c.get("actions") or []))
    ]
    defenders = [
        c for c in compiled_chars
        if c not in attackers and any(a.get("clip") in DEFEND_OR_HIT_CLIPS for a in (c.get("actions") or []))
    ]

    if attackers and defenders:
        att, dfn = attackers[0], defenders[0]
        ex = solve_paired_combat_exchange(att, dfn, shot_frame_end, shot_global_start)
        att["keyframes"] = list(att.get("keyframes") or []) + ex.attacker_kframes
        dfn["keyframes"] = list(dfn.get("keyframes") or []) + ex.defender_kframes
        dfn["combat_recoil_root"] = ex.defender_recoil_curve
        if ex.threat_envelope:
            dfn.setdefault("incoming_threats", []).append(ex.threat_envelope)
        if ex.causality_notes:
            dfn.setdefault("causality_notes", []).extend(ex.causality_notes)
        vfx_out.extend(ex.vfx_events)
        sfx_out.extend(ex.sfx_events)
        cam_shake = ex.camera_shake_impulse
    elif attackers:
        # Solo slash arc + sword whoosh VFX!
        att = attackers[0]
        pa = att.get("move_to") or att["position"]
        yaw_r = math.radians(float(att.get("yaw_deg", 0.0)))
        fx, fy = -math.sin(yaw_r), math.cos(yaw_r)
        f_slash = max(6, min(shot_frame_end - 4, int(shot_frame_end * 0.42)))
        is_ov = any(a.get("clip") == "heavy_overhead_strike" for a in (att.get("actions") or []))
        vfx_out.append(
            {
                "kind": "slash_arc",
                "local_frame": f_slash,
                "duration_frames": 7,
                "position": [round(float(pa[0]) + fx * 0.85, 3), round(float(pa[1]) + fy * 0.85, 3), round(float(pa[2]) + 1.15, 3)],
                "yaw_deg": float(att.get("yaw_deg", 0.0)),
                "tilt_deg": -70.0 if is_ov else -25.0,
                "color": [1.0, 0.78, 0.28] if is_ov else [0.82, 0.92, 1.0],
                "radius_m": 1.0,
            }
        )
        if is_ov:
            vfx_out.append(
                {
                    "kind": "shockwave_ring",
                    "local_frame": min(shot_frame_end, f_slash + 2),
                    "duration_frames": 14,
                    "position": [round(float(pa[0]) + fx * 1.1, 3), round(float(pa[1]) + fy * 1.1, 3), round(float(pa[2]) + 0.05, 3)],
                    "max_radius_m": 2.2,
                    "color": [0.95, 0.74, 0.36],
                }
            )

    # 2. Ranged Bow Release & Arcane Spell Beams!
    for ch in compiled_chars:
        clips = {str(a.get("clip")) for a in (ch.get("actions") or [])}
        cp = ch.get("move_to") or ch["position"]
        yaw_r = math.radians(float(ch.get("yaw_deg", 0.0)))
        fx, fy = -math.sin(yaw_r), math.cos(yaw_r)
        if "shoot_arrow" in clips:
            f_rel = max(6, min(shot_frame_end - 4, int(shot_frame_end * 0.45)))
            sfx_out.append(
                {
                    "kind": "sfx",
                    "target": "bow_release_twang.wav",
                    "local_range": [f_rel, min(shot_frame_end, f_rel + 2)],
                    "global_frame": shot_global_start + f_rel - 1,
                    "params": {"volume": 0.80},
                    "anchor_data": {"position": list(cp)},
                }
            )
        if "cast_arcane_spell" in clips:
            f_sp = max(6, min(shot_frame_end - 6, int(shot_frame_end * 0.40)))
            vfx_out.append(
                {
                    "kind": "arcane_beam",
                    "local_frame": f_sp,
                    "duration_frames": min(24, max(8, shot_frame_end - f_sp)),
                    "position": [round(float(cp[0]) + fx * 0.75, 3), round(float(cp[1]) + fy * 0.75, 3), round(float(cp[2]) + 1.25, 3)],
                    "yaw_deg": float(ch.get("yaw_deg", 0.0)),
                    "length_m": 4.8,
                    "color": [0.58, 0.28, 1.0],
                }
            )
            sfx_out.append(
                {
                    "kind": "sfx",
                    "target": "arcane_blast_surge.wav",
                    "local_range": [f_sp, min(shot_frame_end, f_sp + 2)],
                    "global_frame": shot_global_start + f_sp - 1,
                    "params": {"volume": 0.85},
                    "anchor_data": {"position": list(cp)},
                }
            )

    return vfx_out, sfx_out, cam_shake
