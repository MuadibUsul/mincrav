"""Stimulus-to-Poise Causality & 3D Threat-Vector Defense Solver (`causality_solver.py`).

Enforces real-world physical common sense in combat & object interactions:
1. Computes kinetic strike/throw impulse `J_threat` (N*s) and incoming 3D elevation angle `elevation_deg`
   (overhead cleave `+62 deg`, horizontal slash `+8 deg`, low sweep `-22 deg`, ballistic arc tangent).
2. Compares `J_threat` against defender stability `S_def = base_poise_ns * composure_mult`:
   - Tier 0 (`R < 0.08`, `IGNORE_NUISANCE`): Child throws 0.22kg bottle at armored knight -> zero flinch,
     0.00m knockback, shield stays relaxed, knight glances casually while bottle bounces off armor!
   - Tier 1 (`0.08 <= R < 0.30`, `LIGHT_ABSORB_OR_STARTLE`): Same bottle startles timid villager (`duck/flinch`),
     or arrow embeds in tower shield with minor wrist shudder (`0.025m` slide, zero foot step-back).
   - Tier 2 (`0.30 <= R < 0.85`, `DIRECTIONAL_GUARD_CLASH`): Heavy sword/greatsword duel -> triggers exact
     3D Threat-Vector Defense (`high_roof_block` raising shield to `z=1.38m` at `-42 deg` slope for overhead
     cleaves vs `mid_wall_block` for horizontal slashes vs `low_crouch_block` for sweeps!).
   - Tier 3 (`R >= 0.85`, `OVERWHELM_EVADE_OR_CRUSH`): Colossal Iron Golem slam vs light ranger -> auto-triggers
     lateral evasive `dodge_roll` / `sow_acrobatic_roll` (`1.35m` evasion) instead of a suicidal static block!

100% pure Python stdlib — safe inside both FastAPI/SceneCompiler and isolated Blender 5.3!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from backend.physics.affordance_db import (
    ActorPoiseProfile,
    PropPhysicsProfile,
    compute_effective_stability_ns,
    resolve_actor_poise,
    resolve_prop_physics,
)

OVERHEAD_ATTACK_CLIPS = {
    "heavy_overhead_strike",
    "sow_greatsword_cleave",
    "sow_jump_slam_attack",
    "overhead_slam",
    "overhead_finisher",
}

LOW_SWEEP_CLIPS = {
    "low_sweep_slash",
    "sow_spin_sweep",
    "leg_sweep",
}


@dataclass
class ThreatEnvelope:
    source_id: str
    target_id: str
    kind: str  # "melee" | "projectile" | "thrown_prop"
    weapon_or_prop_id: str
    impact_frame: int
    elevation_deg: float
    azimuth_deg: float
    contact_z_m: float
    impulse_ns: float
    stability_ns: float
    causality_ratio: float
    tier: str
    defense_zone: str
    recoil_slide_m: float
    hitstop_frames: int
    adjusted_clip: Optional[str] = None
    diagnostic_note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "kind": self.kind,
            "weapon_or_prop_id": self.weapon_or_prop_id,
            "impact_frame": int(self.impact_frame),
            "elevation_deg": round(float(self.elevation_deg), 2),
            "azimuth_deg": round(float(self.azimuth_deg), 2),
            "contact_z_m": round(float(self.contact_z_m), 3),
            "impulse_ns": round(float(self.impulse_ns), 3),
            "stability_ns": round(float(self.stability_ns), 3),
            "causality_ratio": round(float(self.causality_ratio), 4),
            "tier": self.tier,
            "defense_zone": self.defense_zone,
            "recoil_slide_m": round(float(self.recoil_slide_m), 4),
            "hitstop_frames": int(self.hitstop_frames),
            "adjusted_clip": self.adjusted_clip,
            "diagnostic_note": self.diagnostic_note,
        }


def compute_melee_strike_impulse_and_elevation(
    attacker: Mapping[str, Any],
    attack_clip: str = "sword_slash_combo",
    style: str = "",
) -> Tuple[float, float, str]:
    """Return `(impulse_ns, elevation_deg, weapon_id)` for a melee attacker & clip."""
    actor_id = str(attacker.get("asset_id") or attacker.get("asset") or "")
    actor_prof = resolve_actor_poise(actor_id)
    eq_props = attacker.get("equipped_props") or ()

    # Pick dominant active melee weapon
    best_wep: Optional[PropPhysicsProfile] = None
    for eq in eq_props:
        if str(eq.get("socket", "hand_r")) == "back" and not eq.get("switch_at_frame"):
            continue
        wid = str(eq.get("asset_id") or eq.get("asset") or "")
        if "shield" in wid.lower():
            continue
        p = resolve_prop_physics(wid, explicit_physics=eq.get("tool_physics"))
        if best_wep is None or p.mass_kg > best_wep.mass_kg:
            best_wep = p

    is_overhead = (
        attack_clip in OVERHEAD_ATTACK_CLIPS
        or style in ("overhead_slam", "overhead_finisher")
        or actor_prof.armor_tier == "colossal"
    )
    is_low = attack_clip in LOW_SWEEP_CLIPS or style == "low_sweep"

    if is_overhead:
        elev_deg = 64.0 if actor_prof.armor_tier == "colossal" else 62.0
    elif is_low:
        elev_deg = -22.0
    else:
        elev_deg = 8.0

    if actor_prof.armor_tier == "colossal" and best_wep is None:
        return round(actor_prof.unarmed_strike_impulse_ns, 2), elev_deg, actor_id or "colossal_slam"

    if best_wep is None:
        imp = actor_prof.unarmed_strike_impulse_ns * (1.25 if is_overhead else 1.0)
        return round(imp, 2), elev_deg, "unarmed"

    # Coupled limb + torso effective striking mass `m_eff = m_weapon + m_coupled_body`
    coupled_body_kg = 2.2 if best_wep.grip_hands == 2 else 0.85
    strike_v = best_wep.default_strike_speed_m_s * (0.65 if best_wep.grip_hands == 2 else 0.78)
    gravity_bonus = 1.24 if is_overhead else 1.0
    impulse_ns = (best_wep.mass_kg + coupled_body_kg) * strike_v * gravity_bonus * best_wep.impact_impulse_multiplier
    return round(impulse_ns, 2), elev_deg, best_wep.asset_id


def compute_projectile_impulse_and_elevation(
    prop_asset_id: str,
    velocity_xyz_m_s: Sequence[float],
    impulse_override_ns: Optional[float] = None,
) -> Tuple[float, float, PropPhysicsProfile]:
    """Return `(impulse_ns, incoming_elevation_deg, prop_profile)` at the moment of impact."""
    prof = resolve_prop_physics(prop_asset_id)
    vx, vy, vz = float(velocity_xyz_m_s[0]), float(velocity_xyz_m_s[1]), float(velocity_xyz_m_s[2])
    speed = math.sqrt(vx * vx + vy * vy + vz * vz)
    horiz = math.hypot(vx, vy)
    # Incoming elevation from defender's perspective: a falling object (`vz < 0`) comes from `+elevation` above!
    incoming_elev_deg = math.degrees(math.atan2(-vz, max(1e-4, horiz)))

    if impulse_override_ns is not None and impulse_override_ns >= 0.0:
        imp = float(impulse_override_ns)
    else:
        imp = prof.mass_kg * max(1.0, speed) * prof.impact_impulse_multiplier
    return round(imp, 3), round(incoming_elev_deg, 2), prof


def evaluate_causal_interaction(
    source_id: str,
    defender: Mapping[str, Any],
    kind: str,
    weapon_or_prop_id: str,
    impact_frame: int,
    impulse_ns: float,
    elevation_deg: float,
    azimuth_deg: float,
    ground_z_m: float = 0.0,
) -> ThreatEnvelope:
    """Evaluate dimensionless causality ratio `R = J_threat / S_def` and select realistic biomechanics."""
    def_id = str(defender.get("instance_id") or "defender")
    def_asset = str(defender.get("asset_id") or defender.get("asset") or "")
    actor_prof: ActorPoiseProfile = resolve_actor_poise(def_asset)
    composure = defender.get("composure")
    causality_mode = str(defender.get("causality_mode") or "auto_enforce")

    stability_ns = compute_effective_stability_ns(actor_prof, composure_override=composure)
    ratio = impulse_ns / max(1.0, stability_ns)

    eq_props = defender.get("equipped_props") or ()
    has_shield = any("shield" in str(e.get("asset_id") or e.get("asset") or "").lower() for e in eq_props)
    def_clips = [str(a.get("clip", "")) for a in (defender.get("actions") or ())]

    adjusted_clip: Optional[str] = None
    note: Optional[str] = None

    # Strict script mode keeps user clip selection while still solving directional guard geometry!
    enforce = causality_mode == "auto_enforce"

    if ratio < 0.08:
        tier = "IGNORE_NUISANCE"
        defense_zone = "glance_only"
        contact_z = ground_z_m + 1.16
        recoil_m = 0.0
        hitstop = 0
        if enforce and any(c in ("shield_block_impact", "hit_stagger_back", "dodge_roll", "parry_riposte") for c in def_clips):
            adjusted_clip = "idle"
            note = (
                f"Auto-downgraded {def_id!r} reaction against {weapon_or_prop_id!r} "
                f"(J={impulse_ns:.2f} N*s vs S={stability_ns:.1f} N*s, R={ratio:.3f} < 0.08) -> glance_only (zero flinch)."
            )
    elif ratio < 0.30:
        tier = "LIGHT_ABSORB_OR_STARTLE"
        if has_shield:
            defense_zone = "high_roof_block" if elevation_deg >= 38.0 else "mid_wall_block"
            contact_z = ground_z_m + (1.36 if elevation_deg >= 38.0 else 1.18)
            recoil_m = round(0.015 + 0.05 * ratio, 4)
            hitstop = 1
        elif actor_prof.armor_tier in ("plate", "colossal"):
            defense_zone = "glance_only"
            contact_z = ground_z_m + 1.18
            recoil_m = 0.01
            hitstop = 0
        else:
            defense_zone = "startle_duck"
            contact_z = ground_z_m + 1.12
            recoil_m = round(0.04 + 0.12 * ratio, 4)
            hitstop = 1
            if enforce and all(c in ("idle", "look_around", "talk_gesture") for c in def_clips):
                note = (
                    f"Injected startled flinch/duck on unarmored {def_id!r} against {weapon_or_prop_id!r} "
                    f"(J={impulse_ns:.2f} N*s vs S={stability_ns:.1f} N*s, R={ratio:.3f})."
                )
    elif ratio < 0.85 or not enforce:
        tier = "DIRECTIONAL_GUARD_CLASH"
        if elevation_deg >= 35.0:
            defense_zone = "high_roof_block"
            contact_z = ground_z_m + 1.44
        elif elevation_deg <= -15.0:
            defense_zone = "low_crouch_block"
            contact_z = ground_z_m + 0.72
        else:
            defense_zone = "mid_wall_block"
            contact_z = ground_z_m + 1.18
        recoil_m = round(min(0.42, 0.12 + 0.26 * ratio), 4)
        hitstop = 3
    else:
        tier = "OVERWHELM_EVADE_OR_CRUSH"
        if actor_prof.agility >= 0.65:
            defense_zone = "evasive_roll"
            contact_z = ground_z_m + 0.35
            recoil_m = 1.35  # Lateral evasive roll distance
            hitstop = 0
            if enforce and not any("roll" in c or "dodge" in c for c in def_clips):
                adjusted_clip = "dodge_roll"
                note = (
                    f"Auto-upgraded agile {def_id!r} ({def_asset}) defense against overwhelming {weapon_or_prop_id!r} "
                    f"(J={impulse_ns:.1f} N*s vs S={stability_ns:.1f} N*s, R={ratio:.2f} >= 0.85) -> evasive dodge_roll!"
                )
        else:
            defense_zone = "guard_break_stagger"
            contact_z = ground_z_m + (1.34 if elevation_deg >= 35.0 else 1.18)
            recoil_m = round(min(0.75, 0.42 + 0.18 * min(2.5, ratio)), 4)
            hitstop = 4
            if enforce and "hit_stagger_back" not in def_clips:
                adjusted_clip = "hit_stagger_back"
                note = (
                    f"Guard broken on {def_id!r} by overwhelming {weapon_or_prop_id!r} "
                    f"(J={impulse_ns:.1f} N*s vs S={stability_ns:.1f} N*s, R={ratio:.2f} >= 0.85) -> heavy knockback stagger."
                )

    return ThreatEnvelope(
        source_id=source_id,
        target_id=def_id,
        kind=kind,
        weapon_or_prop_id=weapon_or_prop_id,
        impact_frame=impact_frame,
        elevation_deg=elevation_deg,
        azimuth_deg=azimuth_deg,
        contact_z_m=contact_z,
        impulse_ns=impulse_ns,
        stability_ns=stability_ns,
        causality_ratio=ratio,
        tier=tier,
        defense_zone=defense_zone,
        recoil_slide_m=recoil_m,
        hitstop_frames=hitstop,
        adjusted_clip=adjusted_clip,
        diagnostic_note=note,
    )


def _causal_defender_pose_kframes(
    threat: ThreatEnvelope,
    shot_frame_end: int,
    attacker_dir_xy: Tuple[float, float] = (0.0, 1.0),
) -> List[Dict[str, Any]]:
    """Synthesize biomechanically grounded defender K-frames matched to `threat.defense_zone`."""
    f_hit = max(2, min(shot_frame_end - 1, int(threat.impact_frame)))
    hs = max(0, int(threat.hitstop_frames))
    f_brace = max(1, f_hit - 7)
    f_peak_brace = max(1, f_hit - 2)
    f_rel = min(shot_frame_end, f_hit + max(1, hs))
    f_settle = min(shot_frame_end, f_rel + 10)

    zone = threat.defense_zone

    if zone == "glance_only":
        # Tier 0 Stoic Knight: ZERO spine/shield flinch! Merely glances eyes/head down-forward at the bounced object!
        f_look = min(shot_frame_end, f_hit + 3)
        f_hold = min(shot_frame_end, f_hit + 14)
        f_back = min(shot_frame_end, f_hit + 24)
        return [
            {"local_frame": max(1, f_hit - 1), "bone": "head", "rot_deg": [0.0, 0.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_look, "bone": "head", "rot_deg": [-14.0, 10.0, 3.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_hold, "bone": "head", "rot_deg": [-12.0, 8.0, 2.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_back, "bone": "head", "rot_deg": [0.0, 0.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
        ]

    if zone == "startle_duck":
        # Tier 1 Unarmored/Timid Startle: protective forearm raise + head duck + quick recovery!
        return [
            {"local_frame": max(1, f_hit - 2), "bone": "torso", "rot_deg": [0.0, 0.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_hit + 1, "bone": "torso", "rot_deg": [-16.0, 14.0, 0.0], "loc": None, "scale": None, "interp": "overshoot"},
            {"local_frame": f_hit + 1, "bone": "head", "rot_deg": [-18.0, -14.0, 6.0], "loc": None, "scale": None, "interp": "overshoot"},
            {"local_frame": f_hit + 1, "bone": "arm_l", "rot_deg": [88.0, 0.0, -26.0], "loc": None, "scale": None, "interp": "overshoot"},
            {"local_frame": f_hit + 1, "bone": "arm_r", "rot_deg": [82.0, 0.0, 24.0], "loc": None, "scale": None, "interp": "overshoot"},
            {"local_frame": f_settle, "bone": "torso", "rot_deg": [-3.0, 4.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_settle, "bone": "arm_l", "rot_deg": [18.0, 0.0, -8.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_settle, "bone": "arm_r", "rot_deg": [18.0, 0.0, 8.0], "loc": None, "scale": None, "interp": "bezier"},
        ]

    if zone == "high_roof_block":
        # Tier 2 Overhead Cleave Defense: Raise left shield arm HIGH overhead (`rx = 104 deg`), brace right hand,
        # look up into incoming greatsword (`head rx = +14 deg`), and compress knees (`pelvis loc y = -0.11m`) on impact!
        return [
            {"local_frame": f_brace, "bone": "arm_l", "rot_deg": [82.0, -8.0, -20.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_peak_brace, "bone": "arm_l", "rot_deg": [104.0, -14.0, -26.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_peak_brace, "bone": "forearm_l", "rot_deg": [46.0, 0.0, -18.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_peak_brace, "bone": "head", "rot_deg": [16.0, 8.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_hit, "bone": "pelvis", "rot_deg": [6.0, -12.0, 0.0], "loc": [0.0, -0.11, 0.0], "scale": None, "interp": "stepped"},
            {"local_frame": f_hit, "bone": "torso", "rot_deg": [12.0, -14.0, 0.0], "loc": None, "scale": None, "interp": "stepped"},
            {"local_frame": f_hit, "bone": "arm_l", "rot_deg": [98.0, -12.0, -24.0], "loc": None, "scale": None, "interp": "stepped"},
            {"local_frame": f_hit, "bone": "forearm_l", "rot_deg": [52.0, 0.0, -20.0], "loc": None, "scale": None, "interp": "stepped"},
            {"local_frame": f_rel, "bone": "pelvis", "rot_deg": [8.0, -14.0, 0.0], "loc": [0.0, -0.13, 0.0], "scale": None, "interp": "overshoot"},
            {"local_frame": f_rel, "bone": "torso", "rot_deg": [16.0, -16.0, 0.0], "loc": None, "scale": None, "interp": "overshoot"},
            {"local_frame": f_rel, "bone": "arm_l", "rot_deg": [94.0, -10.0, -22.0], "loc": None, "scale": None, "interp": "overshoot"},
            {"local_frame": f_settle, "bone": "pelvis", "rot_deg": [0.0, -6.0, 0.0], "loc": [0.0, -0.02, 0.0], "scale": None, "interp": "bezier"},
            {"local_frame": f_settle, "bone": "torso", "rot_deg": [4.0, -6.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_settle, "bone": "arm_l", "rot_deg": [52.0, -6.0, -16.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_settle, "bone": "head", "rot_deg": [2.0, 4.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
        ]

    if zone == "low_crouch_block":
        return [
            {"local_frame": f_brace, "bone": "pelvis", "rot_deg": [-6.0, -10.0, 0.0], "loc": [0.0, -0.14, 0.0], "scale": None, "interp": "bezier"},
            {"local_frame": f_hit, "bone": "torso", "rot_deg": [-14.0, -12.0, 0.0], "loc": None, "scale": None, "interp": "stepped"},
            {"local_frame": f_hit, "bone": "arm_l", "rot_deg": [28.0, -4.0, -14.0], "loc": None, "scale": None, "interp": "stepped"},
            {"local_frame": f_rel, "bone": "torso", "rot_deg": [-10.0, -14.0, 0.0], "loc": None, "scale": None, "interp": "overshoot"},
            {"local_frame": f_settle, "bone": "pelvis", "rot_deg": [0.0, -4.0, 0.0], "loc": [0.0, -0.02, 0.0], "scale": None, "interp": "bezier"},
        ]

    if zone == "evasive_roll":
        # Agile dive-roll tuck!
        return [
            {"local_frame": max(1, f_hit - 5), "bone": "pelvis", "rot_deg": [-18.0, 0.0, 0.0], "loc": [0.0, -0.22, 0.0], "scale": None, "interp": "bezier"},
            {"local_frame": f_hit, "bone": "torso", "rot_deg": [-42.0, 18.0, 14.0], "loc": None, "scale": None, "interp": "bezier"},
            {"local_frame": f_settle, "bone": "pelvis", "rot_deg": [0.0, 0.0, 0.0], "loc": [0.0, -0.04, 0.0], "scale": None, "interp": "bezier"},
            {"local_frame": f_settle, "bone": "torso", "rot_deg": [-6.0, 0.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
        ]

    if zone == "guard_break_stagger":
        return [
            {"local_frame": f_hit, "bone": "pelvis", "rot_deg": [14.0, -16.0, 0.0], "loc": [0.0, -0.18, 0.0], "scale": None, "interp": "stepped"},
            {"local_frame": f_hit, "bone": "torso", "rot_deg": [26.0, -18.0, 8.0], "loc": None, "scale": None, "interp": "stepped"},
            {"local_frame": f_hit, "bone": "arm_l", "rot_deg": [44.0, 18.0, 32.0], "loc": None, "scale": None, "interp": "stepped"},
            {"local_frame": f_rel, "bone": "torso", "rot_deg": [32.0, -22.0, 10.0], "loc": None, "scale": None, "interp": "overshoot"},
            {"local_frame": f_settle, "bone": "pelvis", "rot_deg": [4.0, -8.0, 0.0], "loc": [0.0, -0.08, 0.0], "scale": None, "interp": "bezier"},
            {"local_frame": f_settle, "bone": "torso", "rot_deg": [-10.0, -6.0, 0.0], "loc": None, "scale": None, "interp": "bezier"},
        ]

    # Default `mid_wall_block` (Horizontal clash / Arrow shield catch)
    scale_imp = 0.45 if threat.tier == "LIGHT_ABSORB_OR_STARTLE" else 1.0
    interp_hit = "bezier" if hs <= 1 else "stepped"
    return [
        {"local_frame": max(1, f_hit - 4), "bone": "arm_l", "rot_deg": [58.0, 0.0, -18.0], "loc": None, "scale": None, "interp": "bezier"},
        {"local_frame": f_hit, "bone": "torso", "rot_deg": [14.0 * scale_imp, -10.0 * scale_imp, 0.0], "loc": None, "scale": None, "interp": interp_hit},
        {"local_frame": f_hit, "bone": "arm_l", "rot_deg": [64.0, -8.0 * scale_imp, -22.0], "loc": None, "scale": None, "interp": interp_hit},
        {"local_frame": f_rel, "bone": "torso", "rot_deg": [16.0 * scale_imp, -12.0 * scale_imp, 0.0], "loc": None, "scale": None, "interp": "overshoot"},
        {"local_frame": f_settle, "bone": "torso", "rot_deg": [4.0 * scale_imp, -3.0 * scale_imp, 0.0], "loc": None, "scale": None, "interp": "bezier"},
    ]


def build_causal_defender_kframes(
    threat: ThreatEnvelope,
    shot_frame_end: int,
    attacker_dir_xy: Tuple[float, float] = (0.0, 1.0),
) -> List[Dict[str, Any]]:
    """Public entry: causal defender K-frames tagged with the correct layering mode.

    Guard / startle / roll / stagger poses are full-body TARGET angles, so they are tagged
    `blend: "absolute"` (they replace the clip pose instead of being summed onto it — summing pushed the
    shield arm to ~163 deg). The Tier-0 `glance_only` head turn is a small offset and stays additive.
    """
    kfs = _causal_defender_pose_kframes(threat, shot_frame_end, attacker_dir_xy=attacker_dir_xy)
    if threat.defense_zone != "glance_only":
        for kf in kfs:
            kf["blend"] = "absolute"
    return kfs
