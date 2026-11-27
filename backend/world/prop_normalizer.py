"""Anthropometric Handheld Prop Normalizer & Detailed Voxel Mesh Rebuilder (`backend/world/prop_normalizer.py`).

Rebuilds legacy `0.16m`-blocky handheld `.obj` props (`0.48x0.48x0.80m` giant lantern, `16cm`-thick pickaxe,
`80cm` potion barrel, etc.) into fine-grained multi-part voxel meshes scaled strictly to a `1.80m` humanoid's
hand (`4.0cm` grip shafts, `17x17x28cm` caged iron/brass lanterns, `11x11x17cm` alchemy flasks, `58x72cm` heater
shield), and synchronizes `bounds_m`, `anchors.grip`, `content_sha256`, and `assets/registry/index.json`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BoxSpec = Tuple[float, float, float, float, float, float, str]  # (x0, x1, y0, y1, z0, z1, mtl_name)


@dataclass(frozen=True)
class AnthropometricPropRule:
    max_width_m: float
    max_depth_m: float
    max_height_m: float


# Anthropometric upper bounds for 1.80m humanoid handheld / wearable props
ANTHROPOMETRIC_HANDHELD_LIMITS: Dict[str, AnthropometricPropRule] = {
    "lantern": AnthropometricPropRule(0.24, 0.24, 0.34),
    "torch_obj": AnthropometricPropRule(0.14, 0.14, 0.48),
    "blade_obj": AnthropometricPropRule(0.44, 0.10, 1.05),
    "staff_obj": AnthropometricPropRule(0.26, 0.16, 1.48),
    "potion": AnthropometricPropRule(0.16, 0.16, 0.24),
    "shield_obj": AnthropometricPropRule(0.68, 0.16, 0.86),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_mtl(mtl_path: Path, materials: Dict[str, Tuple[float, float, float, float]]) -> None:
    """Write Wavefront `.mtl` (`name -> (r, g, b, emission_hint)`)."""
    lines = ["# Anthropometric Voxel Studio Material Library"]
    for name, (r, g, b, emit) in materials.items():
        lines.extend(
            [
                f"newmtl {name}",
                f"Kd {r:.4f} {g:.4f} {b:.4f}",
                f"Ke {r * emit:.4f} {g * emit:.4f} {b * emit:.4f}",
                "Ks 0.0800 0.0800 0.0800",
                "Ns 32.0",
                "d 1.0",
                "",
            ]
        )
    mtl_path.write_text("\n".join(lines), encoding="utf-8")


def _write_multi_box_obj(obj_path: Path, mtl_filename: str, obj_name: str, boxes: Sequence[BoxSpec]) -> List[float]:
    """Emit clean outward-winding quad Wavefront `.obj` from non-overlapping/composed `BoxSpec` primitives."""
    v_lines: List[str] = [
        "# Anthropometric Voxel Studio Multi-Part Mesh",
        f"mtllib {mtl_filename}",
        f"o {obj_name}",
    ]
    faces_by_mtl: Dict[str, List[Tuple[int, int, int, int]]] = {}
    min_x, min_y, min_z = 1e9, 1e9, 1e9
    max_x, max_y, max_z = -1e9, -1e9, -1e9

    v_idx = 1
    for x0, x1, y0, y1, z0, z1, mtl in boxes:
        min_x, max_x = min(min_x, x0), max(max_x, x1)
        min_y, max_y = min(min_y, y0), max(max_y, y1)
        min_z, max_z = min(min_z, z0), max(max_z, z1)
        corners = [
            (x0, y0, z0),  # 0
            (x1, y0, z0),  # 1
            (x1, y1, z0),  # 2
            (x0, y1, z0),  # 3
            (x0, y0, z1),  # 4
            (x1, y0, z1),  # 5
            (x1, y1, z1),  # 6
            (x0, y1, z1),  # 7
        ]
        for cx, cy, cz in corners:
            v_lines.append(f"v {cx:.5f} {cy:.5f} {cz:.5f}")
        b = v_idx
        v_idx += 8
        flist = faces_by_mtl.setdefault(mtl, [])
        # Outward CCW quads (+Z top, -Z bottom, +Y front, -Y back, +X right, -X left)
        flist.extend(
            [
                (b + 4, b + 5, b + 6, b + 7),  # +Z
                (b + 3, b + 2, b + 1, b + 0),  # -Z
                (b + 3, b + 7, b + 6, b + 2),  # +Y
                (b + 1, b + 5, b + 4, b + 0),  # -Y
                (b + 2, b + 6, b + 5, b + 1),  # +X
                (b + 0, b + 4, b + 7, b + 3),  # -X
            ]
        )

    for mtl, quads in faces_by_mtl.items():
        v_lines.append(f"usemtl {mtl}")
        for q0, q1, q2, q3 in quads:
            v_lines.append(f"f {q0} {q1} {q2} {q3}")

    obj_path.write_text("\n".join(v_lines) + "\n", encoding="utf-8")
    return [round(max_x - min_x, 4), round(max_y - min_y, 4), round(max_z - min_z, 4)]


def _build_lantern_spec(frame_mtl: str) -> Tuple[List[BoxSpec], List[float]]:
    """Canonical `0.17m x 0.17m x 0.28m` caged medieval lantern with glowing amber core & top bail ring."""
    boxes: List[BoxSpec] = [
        # Base plate & lower rim (`Z = 0.000 .. 0.036m`)
        (-0.082, 0.082, -0.082, 0.082, 0.000, 0.022, frame_mtl),
        (-0.072, 0.072, -0.072, 0.072, 0.022, 0.036, frame_mtl),
        # Warm glowing glass core (`0.108m x 0.108m`, `Z = 0.036 .. 0.192m`)
        (-0.054, 0.054, -0.054, 0.054, 0.036, 0.192, "glow_amber"),
        # 4 forged corner cage bars (`1.8cm x 1.8cm`)
        (-0.074, -0.056, -0.074, -0.056, 0.036, 0.192, frame_mtl),
        (0.056, 0.074, -0.074, -0.056, 0.036, 0.192, frame_mtl),
        (-0.074, -0.056, 0.056, 0.074, 0.036, 0.192, frame_mtl),
        (0.056, 0.074, 0.056, 0.074, 0.036, 0.192, frame_mtl),
        # Stepped hood & vent chimney (`Z = 0.192 .. 0.246m`)
        (-0.085, 0.085, -0.085, 0.085, 0.192, 0.218, frame_mtl),
        (-0.052, 0.052, -0.052, 0.052, 0.218, 0.246, frame_mtl),
        # Top iron bail ring (`Z = 0.246 .. 0.280m`, grip crossbar at `Z = 0.268m`)
        (-0.042, -0.028, -0.009, 0.009, 0.246, 0.278, frame_mtl),
        (0.028, 0.042, -0.009, 0.009, 0.246, 0.278, frame_mtl),
        (-0.042, 0.042, -0.009, 0.009, 0.266, 0.280, frame_mtl),
    ]
    return boxes, [0.0, 0.0, 0.268]


def _build_pickaxe_spec() -> Tuple[List[BoxSpec], List[float]]:
    """Canonical `0.38m x 0.054m x 0.76m` miner's iron pickaxe (`4.0cm` ergonomic timber shaft!)."""
    boxes: List[BoxSpec] = [
        # Iron pommel cap (`Z = 0.00 .. 0.032m`)
        (-0.024, 0.024, -0.024, 0.024, 0.000, 0.032, "iron"),
        # Slim oak shaft (`3.8cm x 3.8cm`, `Z = 0.032 .. 0.745m`)
        (-0.019, 0.019, -0.019, 0.019, 0.032, 0.745, "dark_timber"),
        # Leather grip wrap around palm zone (`Z = 0.17 .. 0.36m`)
        (-0.022, 0.022, -0.022, 0.022, 0.170, 0.360, "leather_grip"),
        # Forged center socket collar (`Z = 0.635 .. 0.715m`)
        (-0.036, 0.036, -0.027, 0.027, 0.635, 0.715, "iron"),
        (-0.016, 0.016, -0.016, 0.016, 0.745, 0.760, "iron"),
        # Stepped curved pick wings (`±X` sweeping down into keen steel tips)
        (-0.105, -0.036, -0.022, 0.022, 0.642, 0.704, "iron"),
        (0.036, 0.105, -0.022, 0.022, 0.642, 0.704, "iron"),
        (-0.158, -0.105, -0.018, 0.018, 0.612, 0.672, "iron"),
        (0.105, 0.158, -0.018, 0.018, 0.612, 0.672, "iron"),
        (-0.190, -0.158, -0.014, 0.014, 0.580, 0.636, "steel_edge"),
        (0.158, 0.190, -0.014, 0.014, 0.580, 0.636, "steel_edge"),
    ]
    return boxes, [0.0, 0.0, 0.26]


def _build_sword_spec() -> Tuple[List[BoxSpec], List[float]]:
    """Canonical `0.24m x 0.048m x 0.92m` one-handed arming sword."""
    boxes: List[BoxSpec] = [
        (-0.026, 0.026, -0.022, 0.022, 0.000, 0.038, "iron"),
        (-0.018, 0.018, -0.016, 0.016, 0.038, 0.195, "leather_grip"),
        (-0.120, 0.120, -0.024, 0.024, 0.195, 0.232, "iron"),
        (-0.038, 0.038, -0.012, 0.012, 0.232, 0.780, "steel_edge"),
        (-0.026, 0.026, -0.010, 0.010, 0.780, 0.875, "steel_edge"),
        (-0.012, 0.012, -0.008, 0.008, 0.875, 0.920, "steel_edge"),
    ]
    return boxes, [0.0, 0.0, 0.12]


def _build_torch_spec() -> Tuple[List[BoxSpec], List[float]]:
    """Canonical `0.09m x 0.09m x 0.42m` handheld / sconce torch."""
    boxes: List[BoxSpec] = [
        (-0.020, 0.020, -0.020, 0.020, 0.000, 0.300, "dark_timber"),
        (-0.032, 0.032, -0.032, 0.032, 0.275, 0.315, "iron"),
        (-0.042, 0.042, -0.042, 0.042, 0.315, 0.380, "glow_amber"),
        (-0.024, 0.024, -0.024, 0.024, 0.380, 0.420, "glow_amber"),
    ]
    return boxes, [0.0, 0.0, 0.15]


def _build_staff_spec() -> Tuple[List[BoxSpec], List[float]]:
    """Canonical `0.18m x 0.10m x 1.32m` arcane scholar staff."""
    boxes: List[BoxSpec] = [
        (-0.022, 0.022, -0.022, 0.022, 0.000, 0.045, "brass"),
        (-0.020, 0.020, -0.020, 0.020, 0.045, 1.120, "dark_timber"),
        (-0.024, 0.024, -0.024, 0.024, 0.540, 0.700, "leather_grip"),
        (-0.075, 0.075, -0.032, 0.032, 1.120, 1.155, "brass"),
        (-0.088, -0.058, -0.024, 0.024, 1.155, 1.275, "brass"),
        (0.058, 0.088, -0.024, 0.024, 1.155, 1.275, "brass"),
        (-0.042, 0.042, -0.042, 0.042, 1.170, 1.320, "crystal_cyan"),
    ]
    return boxes, [0.0, 0.0, 0.62]


def _build_potion_spec(liquid_mtl: str) -> Tuple[List[BoxSpec], List[float]]:
    """Canonical `0.11m x 0.11m x 0.17m` hand-sized glass alchemy flask."""
    boxes: List[BoxSpec] = [
        (-0.055, 0.055, -0.055, 0.055, 0.000, 0.102, liquid_mtl),
        (-0.026, 0.026, -0.026, 0.026, 0.102, 0.144, "glass_rim"),
        (-0.034, 0.034, -0.034, 0.034, 0.132, 0.148, "glass_rim"),
        (-0.020, 0.020, -0.020, 0.020, 0.148, 0.172, "dark_timber"),
    ]
    return boxes, [0.0, 0.0, 0.08]


def _build_heater_shield_spec() -> Tuple[List[BoxSpec], List[float]]:
    """Canonical `0.56m x 0.09m x 0.72m` crested heater shield (`Z: 0..0.72m`, crest on `+Y`)."""
    boxes: List[BoxSpec] = [
        (-0.280, 0.280, -0.022, 0.022, 0.180, 0.720, "dark_timber"),
        (-0.210, 0.210, -0.022, 0.022, 0.060, 0.180, "dark_timber"),
        (-0.110, 0.110, -0.022, 0.022, 0.000, 0.060, "dark_timber"),
        # Steel rim & front boss (`+Y`)
        (-0.290, 0.290, -0.028, 0.032, 0.685, 0.720, "iron"),
        (-0.075, 0.075, 0.022, 0.052, 0.340, 0.490, "brass"),
        # Inner grip strap (`-Y`)
        (-0.085, 0.085, -0.058, -0.022, 0.350, 0.460, "leather_grip"),
    ]
    return boxes, [0.0, -0.04, 0.40]


def normalize_handheld_props_in_registry(project_root: Path) -> Dict[str, Any]:
    """Rebuild oversized handheld `.obj` props & synchronize `assets/registry/index.json` hashes/anchors."""
    root = project_root.resolve()
    props_dir = root / "assets" / "props" / "interactive"
    index_path = root / "assets" / "registry" / "index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))

    palette: Dict[str, Tuple[float, float, float, float]] = {
        "iron": (0.34, 0.37, 0.41, 0.0),
        "steel_edge": (0.72, 0.76, 0.82, 0.0),
        "brass": (0.76, 0.58, 0.24, 0.0),
        "dark_timber": (0.28, 0.17, 0.09, 0.0),
        "leather_grip": (0.19, 0.11, 0.07, 0.0),
        "glow_amber": (1.00, 0.76, 0.28, 0.85),
        "crystal_cyan": (0.32, 0.86, 1.00, 0.75),
        "potion_crimson": (0.88, 0.16, 0.22, 0.35),
        "potion_azure": (0.18, 0.48, 0.95, 0.35),
        "glass_rim": (0.78, 0.86, 0.92, 0.05),
    }

    specs: Dict[str, Tuple[List[BoxSpec], Dict[str, Dict[str, List[float]]], Dict[str, Any]]] = {
        "prop_lantern_iron_01": (
            _build_lantern_spec("iron")[0],
            {"grip": {"position": _build_lantern_spec("iron")[1]}},
            {"mass_kg": 1.35, "length_m": 0.28, "com_dist_m": 0.14},
        ),
        "prop_lantern_brass_02": (
            _build_lantern_spec("brass")[0],
            {"grip": {"position": _build_lantern_spec("brass")[1]}},
            {"mass_kg": 1.45, "length_m": 0.28, "com_dist_m": 0.14},
        ),
        "prop_pickaxe_iron_27": (
            _build_pickaxe_spec()[0],
            {"grip": {"position": _build_pickaxe_spec()[1]}},
            {"mass_kg": 2.45, "length_m": 0.76, "com_dist_m": 0.42},
        ),
        "prop_sword_iron_26": (
            _build_sword_spec()[0],
            {"grip": {"position": _build_sword_spec()[1]}},
            {"mass_kg": 1.40, "length_m": 0.92, "com_dist_m": 0.28},
        ),
        "prop_torch_wall_07": (
            _build_torch_spec()[0],
            {"grip": {"position": _build_torch_spec()[1]}},
            {"mass_kg": 0.65, "length_m": 0.42, "com_dist_m": 0.18},
        ),
        "prop_staff_mage_29": (
            _build_staff_spec()[0],
            {"grip": {"position": _build_staff_spec()[1]}},
            {"mass_kg": 1.85, "length_m": 1.32, "com_dist_m": 0.56},
        ),
        "prop_potion_red_31": (
            _build_potion_spec("potion_crimson")[0],
            {"grip": {"position": [0.0, 0.0, 0.08]}, "pickup": {"position": [0.0, 0.0, 0.08]}},
            {"mass_kg": 0.42, "length_m": 0.17, "com_dist_m": 0.07, "fragile_shatter": True},
        ),
        "prop_potion_blue_32": (
            _build_potion_spec("potion_azure")[0],
            {"grip": {"position": [0.0, 0.0, 0.08]}, "pickup": {"position": [0.0, 0.0, 0.08]}},
            {"mass_kg": 0.42, "length_m": 0.17, "com_dist_m": 0.07, "fragile_shatter": True},
        ),
        "prop_shield_crest_28": (
            _build_heater_shield_spec()[0],
            {"grip": {"position": [0.0, -0.04, 0.40]}, "interact": {"position": [0.0, -0.04, 0.40]}},
            {"mass_kg": 4.20, "length_m": 0.72, "com_dist_m": 0.36},
        ),
    }

    updated: Dict[str, Dict[str, Any]] = {}
    for asset_entry in index_data.get("assets", []):
        aid = str(asset_entry.get("asset_id") or "")
        if aid not in specs:
            continue
        boxes, anchors, phys_override = specs[aid]
        obj_p = root / str(asset_entry["file_path"])
        mtl_p = obj_p.with_suffix(".mtl")
        used_mtls = {b[6]: palette[b[6]] for b in boxes if b[6] in palette}
        _write_mtl(mtl_p, used_mtls)
        bounds = _write_multi_box_obj(obj_p, mtl_p.name, aid, boxes)
        new_sha = _sha256_file(obj_p)

        asset_entry["bounds_m"] = bounds
        asset_entry["content_sha256"] = new_sha
        asset_entry["anchors"] = anchors
        if isinstance(asset_entry.get("physics"), dict):
            asset_entry["physics"].pop("drag_offset_frames", None)
            asset_entry["physics"].update(phys_override)

        # Also update standalone `.manifest.json` in `assets/registry/` and beside `.obj`
        for side_man in (
            root / "assets" / "registry" / f"{aid}.manifest.json",
            obj_p.with_suffix(".manifest.json"),
        ):
            if side_man.is_file():
                sm_d = json.loads(side_man.read_text(encoding="utf-8"))
                sm_d["bounds_m"] = bounds
                sm_d["content_sha256"] = new_sha
                sm_d["anchors"] = anchors
                if isinstance(sm_d.get("physics"), dict):
                    sm_d["physics"].pop("drag_offset_frames", None)
                    sm_d["physics"].update(phys_override)
                side_man.write_text(json.dumps(sm_d, indent=2), encoding="utf-8")

        updated[aid] = {"bounds_m": bounds, "sha256": new_sha[:12], "anchors": anchors}

    index_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    return updated


def validate_handheld_prop_proportions(asset_id: str, archetype: str, bounds_m: Sequence[float]) -> Optional[str]:
    """Return a human-readable violation string if a handheld prop violates anthropometric human proportions."""
    aid_low = (asset_id or "").lower()
    key = archetype
    if "potion" in aid_low:
        key = "potion"
    rule = ANTHROPOMETRIC_HANDHELD_LIMITS.get(key)
    if rule is None or len(bounds_m) != 3:
        return None
    bx, by, bz = float(bounds_m[0]), float(bounds_m[1]), float(bounds_m[2])
    if bx > rule.max_width_m + 1e-3 or by > rule.max_depth_m + 1e-3 or bz > rule.max_height_m + 1e-3:
        return (
            f"Handheld prop {asset_id!r} ({key}) bounds {list(bounds_m)}m exceed 1.80m-humanoid "
            f"anthropometric cap [{rule.max_width_m}, {rule.max_depth_m}, {rule.max_height_m}]m"
        )
    return None


if __name__ == "__main__":
    res = normalize_handheld_props_in_registry(Path(__file__).resolve().parents[2])
    print(f"Normalized {len(res)} handheld props:", json.dumps(res, indent=2))
