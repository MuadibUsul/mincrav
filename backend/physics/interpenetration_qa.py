"""Capsule & Plane Interpenetration QA Detector (`interpenetration_qa.py`).

Detects 3 common 3D animation collision/clipping defects:
1. `ground_penetration`: Equipped weapon/shield/prop lowest vertex dipping below `ground_z - tolerance_m`.
2. `actor_capsule_overlap`: Two non-mounted character capsules overlapping (`dist_xy < min_clearance_m`).
3. `weapon_torso_clip`: Handheld weapon blade/shaft midpoint intersecting its own wielder's torso cylinder.

100% pure Python stdlib — safe inside isolated Blender 5.3 and host-side QA/Critic!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def evaluate_scene_interpenetration(
    actor_roots: Mapping[str, Sequence[float]],
    prop_lowest_z: Optional[Mapping[str, float]] = None,
    weapon_torso_dists: Optional[Mapping[str, float]] = None,
    chin_teeth_clearances: Optional[Mapping[str, float]] = None,
    mounted_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    ground_tolerance_m: float = 0.045,
    min_actor_clearance_m: float = 0.44,
    min_weapon_spine_clearance_m: float = 0.09,
    min_chin_teeth_clearance_m: float = 0.002,
) -> Dict[str, Any]:
    """Return structured collision/interpenetration QA report."""
    violations: List[Dict[str, Any]] = []
    mount_set = {(str(a), str(b)) for a, b in (mounted_pairs or ())} | {
        (str(b), str(a)) for a, b in (mounted_pairs or ())
    }

    # 1. Ground plane penetration check (`prop_lowest_z` vs nearest actor ground Z or 0.0)
    default_ground = min((float(p[2]) for p in actor_roots.values()), default=0.0)
    for prop_name, min_z in (prop_lowest_z or {}).items():
        # Match owner character's ground elevation if prefixed `{inst_id}_Eq_`
        owner_gz = default_ground
        for inst_id, r_xyz in actor_roots.items():
            if prop_name.startswith(f"{inst_id}_"):
                owner_gz = float(r_xyz[2])
                break
        depth = owner_gz - float(min_z)
        if depth > ground_tolerance_m:
            violations.append(
                {
                    "kind": "ground_penetration",
                    "object": prop_name,
                    "min_z_m": round(float(min_z), 4),
                    "ground_z_m": round(owner_gz, 4),
                    "penetration_m": round(depth, 4),
                }
            )

    # 2. Actor-to-Actor torso capsule overlap check
    actor_items = list(actor_roots.items())
    for i in range(len(actor_items)):
        id_a, pa = actor_items[i]
        for j in range(i + 1, len(actor_items)):
            id_b, pb = actor_items[j]
            if (id_a, id_b) in mount_set:
                continue
            dz = abs(float(pa[2]) - float(pb[2]))
            if dz > 1.65:
                continue
            d_xy = math.hypot(float(pa[0]) - float(pb[0]), float(pa[1]) - float(pb[1]))
            if d_xy < min_actor_clearance_m:
                violations.append(
                    {
                        "kind": "actor_capsule_overlap",
                        "actors": [id_a, id_b],
                        "dist_xy_m": round(d_xy, 4),
                        "min_required_m": min_actor_clearance_m,
                    }
                )

    # 3. Handheld weapon vs wielder torso self-intersection check
    for prop_name, spine_d in (weapon_torso_dists or {}).items():
        if float(spine_d) < min_weapon_spine_clearance_m:
            violations.append(
                {
                    "kind": "weapon_torso_clip",
                    "object": prop_name,
                    "spine_dist_m": round(float(spine_d), 4),
                    "min_required_m": min_weapon_spine_clearance_m,
                }
            )

    # 4. Facial head-shell containment check (`TeethLower` must stay strictly above chin bottom shell!)
    for actor_id, clearance_m in (chin_teeth_clearances or {}).items():
        if float(clearance_m) < min_chin_teeth_clearance_m:
            violations.append(
                {
                    "kind": "facial_shell_pierce",
                    "actor": str(actor_id),
                    "clearance_m": round(float(clearance_m), 4),
                    "min_required_m": min_chin_teeth_clearance_m,
                }
            )

    return {
        "clean": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
    }
