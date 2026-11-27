"""Physical Affordance, Mass, Leverage & Poise Registry (`affordance_db.py`).

Provides deterministic real-world physical properties for all Studio characters, bosses,
mounts, weapons, shields, tools, and thrown props without requiring third-party libraries
or mutating immutable SHA-256 `.manifest.json` digests.

100% pure Python stdlib — safe inside both FastAPI/SceneCompiler and isolated Blender 5.3!
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

_REGISTRY_INDEX_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "registry" / "index.json"
_REGISTRY_SEMANTICS_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


def load_registry_semantics_map(force_reload: bool = False) -> Dict[str, Dict[str, Any]]:
    """Load explicit `archetype` and `physics` records declared in `assets/registry/index.json`."""
    global _REGISTRY_SEMANTICS_CACHE
    if _REGISTRY_SEMANTICS_CACHE is not None and not force_reload:
        return _REGISTRY_SEMANTICS_CACHE
    out: Dict[str, Dict[str, Any]] = {}
    if _REGISTRY_INDEX_PATH.is_file():
        try:
            raw = json.loads(_REGISTRY_INDEX_PATH.read_text(encoding="utf-8"))
            for item in raw.get("assets") or ():
                aid = str(item.get("asset_id") or "")
                if aid:
                    out[aid] = {
                        "archetype": item.get("archetype"),
                        "physics": item.get("physics"),
                        "file_path": item.get("file_path", ""),
                        "bounds_m": item.get("bounds_m"),
                        "tags": item.get("tags") or [],
                    }
        except Exception:
            pass
    _REGISTRY_SEMANTICS_CACHE = out
    return out


@dataclass(frozen=True)
class PropPhysicsProfile:
    asset_id: str
    category: str  # "nuisance" | "light_tool" | "projectile_sharp" | "balanced_1h" | "heavy_2h" | "shield_light" | "shield_tower" | "burden"
    mass_kg: float
    com_dist_m: float
    length_m: float
    grip_hands: int
    restitution: float
    embeds_on_hit: bool
    fragile_shatter: bool
    default_strike_speed_m_s: float
    impact_impulse_multiplier: float = 1.0

    @property
    def effort_load(self) -> float:
        """Dimensionless Laban *Weight* effort index E in [0.04, 2.50] from mass & lever arm."""
        raw = self.mass_kg * (0.35 + self.com_dist_m) / 1.85
        return round(max(0.04, min(2.50, raw)), 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "category": self.category,
            "mass_kg": self.mass_kg,
            "com_dist_m": self.com_dist_m,
            "length_m": self.length_m,
            "grip_hands": self.grip_hands,
            "restitution": self.restitution,
            "embeds_on_hit": self.embeds_on_hit,
            "fragile_shatter": self.fragile_shatter,
            "default_strike_speed_m_s": self.default_strike_speed_m_s,
            "impact_impulse_multiplier": self.impact_impulse_multiplier,
            "effort_load": self.effort_load,
        }


@dataclass(frozen=True)
class ActorPoiseProfile:
    asset_id: str
    body_mass_kg: float
    armor_tier: str  # "cloth" | "leather" | "mail" | "plate" | "colossal"
    base_poise_ns: float
    agility: float   # 0.0 .. 1.0
    default_composure: str  # "stoic" | "normal" | "alert" | "timid"
    unarmed_strike_impulse_ns: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "body_mass_kg": self.body_mass_kg,
            "armor_tier": self.armor_tier,
            "base_poise_ns": self.base_poise_ns,
            "agility": self.agility,
            "default_composure": self.default_composure,
            "unarmed_strike_impulse_ns": self.unarmed_strike_impulse_ns,
        }


COMPOSURE_MULTIPLIER: Dict[str, float] = {
    "stoic": 1.35,   # Battle-hardened knights & champions (ignores minor nuisances completely)
    "normal": 1.00,  # Standard trained combatant
    "alert": 0.80,   # Watchful scout / ranger
    "timid": 0.45,   # Child, civilian, or startled novice
}


def compute_effective_stability_ns(
    actor_profile: ActorPoiseProfile,
    composure_override: Optional[str] = None,
) -> float:
    """Compute effective physical & psychological poise threshold S_def (N*s)."""
    comp = (composure_override or actor_profile.default_composure or "normal").lower()
    mult = COMPOSURE_MULTIPLIER.get(comp, 1.0)
    return round(actor_profile.base_poise_ns * mult, 3)


def resolve_prop_physics(
    asset_id: str,
    tags: Optional[Sequence[str]] = None,
    bounds_m: Optional[Sequence[float]] = None,
    explicit_physics: Optional[Mapping[str, Any]] = None,
    ignore_registry: bool = False,
) -> PropPhysicsProfile:
    """Resolve physical mass, CoM lever arm, restitution & Laban effort load for any prop/weapon.

    Prefers explicit manifest `physics` metadata from `assets/registry/index.json`, falling back
    to semantic tag/bounds rules only for unregistered dynamic/test assets.
    """
    if explicit_physics is None and not ignore_registry and asset_id:
        reg_entry = load_registry_semantics_map().get(asset_id)
        if reg_entry and reg_entry.get("physics"):
            explicit_physics = reg_entry["physics"]

    aid = (asset_id or "").lower()
    tag_str = " ".join(str(t).lower() for t in (tags or ()))
    key = f"{aid} {tag_str}"

    if explicit_physics:
        return PropPhysicsProfile(
            asset_id=asset_id,
            category=str(explicit_physics.get("category", "balanced_1h")),
            mass_kg=float(explicit_physics.get("mass_kg", 1.2)),
            com_dist_m=float(explicit_physics.get("com_dist_m", 0.22)),
            length_m=float(explicit_physics.get("length_m", 0.85)),
            grip_hands=int(explicit_physics.get("grip_hands", 1)),
            restitution=float(explicit_physics.get("restitution", 0.25)),
            embeds_on_hit=bool(explicit_physics.get("embeds_on_hit", False)),
            fragile_shatter=bool(explicit_physics.get("fragile_shatter", False)),
            default_strike_speed_m_s=float(explicit_physics.get("default_strike_speed_m_s", 10.0)),
            impact_impulse_multiplier=float(explicit_physics.get("impact_impulse_multiplier", 1.0)),
        )

    # 1. Featherweight / Nuisance items (bottles, potions, keys, scrolls, cups, pebbles, apples)
    if any(k in key for k in ("potion", "bottle", "vial", "flask", "goblet", "cup", "mug")):
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="nuisance",
            mass_kg=0.22,
            com_dist_m=0.05,
            length_m=0.24,
            grip_hands=1,
            restitution=0.34,
            embeds_on_hit=False,
            fragile_shatter=True,
            default_strike_speed_m_s=6.5,
        )
    if any(k in key for k in ("key", "coin", "ring", "scroll", "book", "letter", "feather", "pebble")):
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="nuisance",
            mass_kg=0.14 if "book" not in key else 0.65,
            com_dist_m=0.04,
            length_m=0.20,
            grip_hands=1,
            restitution=0.28,
            embeds_on_hit=False,
            fragile_shatter=False,
            default_strike_speed_m_s=6.0,
        )

    # 2. High-velocity sharp projectiles (Arrows, Bolts)
    if any(k in key for k in ("arrow", "bolt", "javelin")):
        is_jav = "javelin" in key
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="projectile_sharp",
            mass_kg=0.85 if is_jav else 0.068,
            com_dist_m=0.45 if is_jav else 0.34,
            length_m=1.45 if is_jav else 0.82,
            grip_hands=1,
            restitution=0.08,
            embeds_on_hit=True,
            fragile_shatter=False,
            default_strike_speed_m_s=22.0 if is_jav else 52.0,
            impact_impulse_multiplier=1.35 if is_jav else 2.6,
        )

    # 3. Shields (Tower vs Crest/Buckler)
    if "shield" in key:
        is_tower = "tower" in key or (bounds_m is not None and len(bounds_m) >= 3 and float(bounds_m[2]) > 1.0)
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="shield_tower" if is_tower else "shield_light",
            mass_kg=7.80 if is_tower else 3.40,
            com_dist_m=0.18 if is_tower else 0.12,
            length_m=1.34 if is_tower else 0.68,
            grip_hands=1,
            restitution=0.20,
            embeds_on_hit=False,
            fragile_shatter=False,
            default_strike_speed_m_s=5.5,
        )

    # 4. Heavy Two-Handed Weapons & Mining/Smithing Tools
    if any(k in key for k in ("greatsword", "claymore", "warhammer", "halberd", "battleaxe", "maul")):
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="heavy_2h",
            mass_kg=4.40,
            com_dist_m=0.48,
            length_m=1.58,
            grip_hands=2,
            restitution=0.15,
            embeds_on_hit=False,
            fragile_shatter=False,
            default_strike_speed_m_s=13.5,
        )
    if any(k in key for k in ("pickaxe", "sledge", "shovel", "axe_wood", "scythe")):
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="heavy_2h",
            mass_kg=3.20,
            com_dist_m=0.52,
            length_m=1.15,
            grip_hands=2,
            restitution=0.18,
            embeds_on_hit=False,
            fragile_shatter=False,
            default_strike_speed_m_s=11.0,
        )

    # 5. Bows, Staves, Lanterns, Torches & Balanced 1H Blades
    if "bow" in key:
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="light_tool",
            mass_kg=1.15,
            com_dist_m=0.14,
            length_m=1.22,
            grip_hands=1,
            restitution=0.25,
            embeds_on_hit=False,
            fragile_shatter=False,
            default_strike_speed_m_s=7.0,
        )
    if "staff" in key or "spear" in key:
        is_spear = "spear" in key
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="balanced_1h",
            mass_kg=2.10 if is_spear else 1.75,
            com_dist_m=0.42,
            length_m=1.65 if is_spear else 1.42,
            grip_hands=2 if is_spear else 1,
            restitution=0.22,
            embeds_on_hit=is_spear,
            fragile_shatter=False,
            default_strike_speed_m_s=12.5,
        )
    if "dagger" in key or "knife" in key:
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="light_tool",
            mass_kg=0.48,
            com_dist_m=0.12,
            length_m=0.42,
            grip_hands=1,
            restitution=0.18,
            embeds_on_hit=True,
            fragile_shatter=False,
            default_strike_speed_m_s=14.0,
        )
    if any(k in key for k in ("sword", "blade", "saber", "mace", "hammer")):
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="balanced_1h",
            mass_kg=1.45,
            com_dist_m=0.28,
            length_m=1.08,
            grip_hands=1,
            restitution=0.16,
            embeds_on_hit=False,
            fragile_shatter=False,
            default_strike_speed_m_s=13.0,
        )
    if any(k in key for k in ("lantern", "torch")):
        is_lan = "lantern" in key
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="light_tool",
            mass_kg=1.35 if is_lan else 0.68,
            com_dist_m=0.36 if is_lan else 0.24,
            length_m=0.76 if is_lan else 0.58,
            grip_hands=1,
            restitution=0.26,
            embeds_on_hit=False,
            fragile_shatter=is_lan,
            default_strike_speed_m_s=8.0,
        )
    if any(k in key for k in ("anvil", "crate", "barrel", "boulder", "chest")):
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="burden",
            mass_kg=42.0 if "anvil" not in key else 85.0,
            com_dist_m=0.35,
            length_m=0.80,
            grip_hands=2,
            restitution=0.12,
            embeds_on_hit=False,
            fragile_shatter=False,
            default_strike_speed_m_s=4.5,
        )

    # 6. Volumetric bounding-box heuristic for any unseen/custom prop
    if bounds_m and len(bounds_m) >= 3:
        vol = max(0.001, float(bounds_m[0]) * float(bounds_m[1]) * float(bounds_m[2]))
        est_mass = round(max(0.18, min(35.0, vol * 18.0)), 2)
        max_dim = max(float(bounds_m[0]), float(bounds_m[1]), float(bounds_m[2]))
        return PropPhysicsProfile(
            asset_id=asset_id,
            category="nuisance" if est_mass < 0.4 else ("heavy_2h" if est_mass > 2.6 else "balanced_1h"),
            mass_kg=est_mass,
            com_dist_m=round(min(0.55, max_dim * 0.28), 3),
            length_m=round(max_dim, 3),
            grip_hands=2 if est_mass > 2.8 else 1,
            restitution=0.28,
            embeds_on_hit=False,
            fragile_shatter=False,
            default_strike_speed_m_s=8.5,
        )

    return PropPhysicsProfile(
        asset_id=asset_id,
        category="light_tool",
        mass_kg=0.95,
        com_dist_m=0.20,
        length_m=0.60,
        grip_hands=1,
        restitution=0.25,
        embeds_on_hit=False,
        fragile_shatter=False,
        default_strike_speed_m_s=9.0,
    )


ACTOR_ARCHETYPE_PRESETS: Dict[str, Tuple[float, str, float, float, str, float]] = {
    "colossal_boss": (680.0, "colossal", 320.0, 0.18, "stoic", 148.0),
    "quadruped_mount": (460.0, "mail", 140.0, 0.76, "alert", 65.0),
    "plate_vanguard": (105.0, "plate", 68.0, 0.52, "stoic", 16.5),
    "mythic_entity": (120.0, "plate", 95.0, 0.88, "stoic", 42.0),
    "mail_infantry": (84.0, "mail", 42.0, 0.58, "normal", 14.0),
    "light_ranger": (68.0, "leather", 26.0, 0.92, "alert", 11.5),
    "cloth_scholar": (64.0, "cloth", 20.0, 0.68, "normal", 9.5),
    "child_civilian": (38.0, "cloth", 11.0, 0.78, "timid", 4.8),
    "civilian_cloth": (62.0, "cloth", 14.5, 0.60, "timid", 8.0),
}


def resolve_actor_poise(
    asset_id: str,
    tags: Optional[Sequence[str]] = None,
    bounds_m: Optional[Sequence[float]] = None,
    archetype: Optional[str] = None,
) -> ActorPoiseProfile:
    """Resolve physical body mass, armor poise threshold (N*s), agility & composure for any character."""
    eff_arch = archetype
    if not eff_arch and asset_id:
        reg_entry = load_registry_semantics_map().get(asset_id)
        if reg_entry:
            eff_arch = reg_entry.get("archetype")
    if eff_arch in ACTOR_ARCHETYPE_PRESETS:
        bm, tier, poise, agil, comp, unarm = ACTOR_ARCHETYPE_PRESETS[eff_arch]
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=bm,
            armor_tier=tier,
            base_poise_ns=poise,
            agility=agil,
            default_composure=comp,
            unarmed_strike_impulse_ns=unarm,
        )

    aid = (asset_id or "").lower()
    tag_str = " ".join(str(t).lower() for t in (tags or ()))
    key = f"{aid} {tag_str}"
    if any(k in key for k in ("herobrine", "him_v2", "mythic")):
        bm, tier, poise, agil, comp, unarm = ACTOR_ARCHETYPE_PRESETS["mythic_entity"]
        return ActorPoiseProfile(asset_id, bm, tier, poise, agil, comp, unarm)

    if any(k in key for k in ("golem", "boss", "giant", "colossus", "warden", "titan")) or (
        bounds_m is not None and len(bounds_m) >= 3 and float(bounds_m[2]) >= 2.4
    ):
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=680.0,
            armor_tier="colossal",
            base_poise_ns=320.0,
            agility=0.18,
            default_composure="stoic",
            unarmed_strike_impulse_ns=148.0,
        )

    if any(k in key for k in ("warhorse", "horse", "mount", "steed", "wolf_dire")):
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=460.0,
            armor_tier="mail",
            base_poise_ns=140.0,
            agility=0.76,
            default_composure="alert",
            unarmed_strike_impulse_ns=65.0,
        )

    if any(k in key for k in ("knight", "champion", "vanguard", "paladin", "sentinel", "blacksmith", "captain", "templar")):
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=105.0,
            armor_tier="plate",
            base_poise_ns=68.0,
            agility=0.52,
            default_composure="stoic",
            unarmed_strike_impulse_ns=16.5,
        )

    if any(k in key for k in ("guard", "soldier", "warrior", "skeleton", "zombie", "orc", "pillager")):
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=84.0,
            armor_tier="mail",
            base_poise_ns=42.0,
            agility=0.58,
            default_composure="normal",
            unarmed_strike_impulse_ns=14.0,
        )

    if any(k in key for k in ("ranger", "archer", "elf", "elven", "rogue", "scout", "assassin", "hunter")):
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=68.0,
            armor_tier="leather",
            base_poise_ns=26.0,
            agility=0.92,
            default_composure="alert",
            unarmed_strike_impulse_ns=11.5,
        )

    if any(k in key for k in ("mage", "sage", "wizard", "arcane", "sorcerer", "cleric", "scholar")):
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=64.0,
            armor_tier="cloth",
            base_poise_ns=20.0,
            agility=0.68,
            default_composure="normal",
            unarmed_strike_impulse_ns=9.5,
        )

    if any(k in key for k in ("boy", "girl", "child", "kid", "toddler", "apprentice")):
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=38.0,
            armor_tier="cloth",
            base_poise_ns=11.0,
            agility=0.78,
            default_composure="timid",
            unarmed_strike_impulse_ns=4.8,
        )

    if any(k in key for k in ("villager", "civilian", "merchant", "farmer", "peasant", "explorer")):
        return ActorPoiseProfile(
            asset_id=asset_id,
            body_mass_kg=62.0,
            armor_tier="cloth",
            base_poise_ns=14.5,
            agility=0.60,
            default_composure="timid",
            unarmed_strike_impulse_ns=8.0,
        )

    return ActorPoiseProfile(
        asset_id=asset_id,
        body_mass_kg=74.0,
        armor_tier="leather",
        base_poise_ns=30.0,
        agility=0.65,
        default_composure="normal",
        unarmed_strike_impulse_ns=11.0,
    )


def resolve_character_tool_effort(equipped_props: Sequence[Mapping[str, Any]]) -> Tuple[float, float, float]:
    """Return `(dominant_effort_load, right_hand_mass_kg, left_hand_mass_kg)` for an actor's active loadout."""
    r_mass = 0.0
    l_mass = 0.0
    max_effort = 0.25

    for eq in equipped_props or ():
        sock = str(eq.get("socket", "hand_r"))
        if sock == "back" and not eq.get("switch_at_frame"):
            continue
        aid = str(eq.get("asset_id") or eq.get("asset") or "")
        prof = resolve_prop_physics(aid, explicit_physics=eq.get("tool_physics"))
        max_effort = max(max_effort, prof.effort_load)
        if sock == "hand_l" or "shield" in aid.lower() or "bow" in aid.lower():
            l_mass = max(l_mass, prof.mass_kg)
        else:
            r_mass = max(r_mass, prof.mass_kg)
            if eq.get("two_handed") or prof.grip_hands == 2:
                l_mass = max(l_mass, prof.mass_kg * 0.45)

    return round(max_effort, 4), round(r_mass, 3), round(l_mass, 3)


def resolve_door_mass_kg(
    env_asset_id: str,
    target_anchor: str = "",
    explicit_mass_kg: Optional[float] = None,
) -> float:
    """Estimate hinged door leaf mass (kg) from manifest archetype or environment/anchor semantics."""
    if explicit_mass_kg is not None and explicit_mass_kg > 0.0:
        return float(explicit_mass_kg)
    reg_entry = load_registry_semantics_map().get(env_asset_id) if env_asset_id else None
    arch = str((reg_entry or {}).get("archetype") or "")
    if arch == "fortress_stone":
        return 240.0
    if arch == "wood_cabin":
        return 42.0
    key = f"{env_asset_id} {target_anchor}".lower()
    if any(k in key for k in ("citadel", "fortress", "keep", "dungeon", "vault", "gate", "iron", "castle")):
        return 240.0
    if any(k in key for k in ("cabin", "cottage", "wood", "inn", "house", "shed", "village")):
        return 42.0
    return 42.0
