"""Manifest Semantic Enricher (`enrich_registry_semantics.py`).

Populates explicit `archetype` and `physics` fields on every `.manifest.json` in `assets/registry/`
and `assets/registry/index.json` without touching binary `.blend`/`.obj` files or `content_sha256`.
Validates 100% of updated manifests against `AssetManifestModel`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from backend.config import PROJECT_ROOT
from backend.motion.prop_ergonomics import classify_handheld_prop
from backend.physics.affordance_db import load_registry_semantics_map, resolve_prop_physics
from backend.vsdl.models import AssetManifestModel


def infer_manifest_archetype(item: Dict[str, Any]) -> str:
    kind = str(item.get("type") or "")
    aid = str(item.get("asset_id") or "")
    key = (aid + " " + " ".join(str(t) for t in (item.get("tags") or []))).lower()
    fpath = str(item.get("file_path") or "")
    bounds = item.get("bounds_m") or [1.0, 1.0, 1.0]

    if kind == "character":
        if any(k in key for k in ("herobrine", "him_v2", "mythic")):
            return "mythic_entity"
        if any(k in key for k in ("boy", "girl", "child", "kid")):
            return "child_civilian"
        if any(k in key for k in ("golem", "boss", "giant", "warden")) or float(bounds[2]) >= 2.4:
            return "colossal_boss"
        if any(k in key for k in ("warhorse", "horse", "mount", "wolf")):
            return "quadruped_mount"
        if any(k in key for k in ("knight", "champion", "vanguard", "paladin", "sentinel", "blacksmith")):
            return "plate_vanguard"
        if any(k in key for k in ("guard", "soldier", "skeleton", "zombie", "orc", "pillager", "steve_miner", "miner")):
            return "mail_infantry"
        if any(k in key for k in ("ranger", "archer", "elf", "elven", "scout", "hunter")):
            return "light_ranger"
        if any(k in key for k in ("mage", "sage", "wizard", "arcane", "scholar")):
            return "cloth_scholar"
        return "civilian_cloth"

    if kind == "environment":
        if any(k in key for k in ("fortress", "citadel", "castle", "keep", "dungeon", "crimson_hall", "ruins")):
            return "fortress_stone"
        if any(k in key for k in ("cabin", "village", "cottage", "outpost", "inn", "bridge")):
            return "wood_cabin"
        return "natural_terrain"

    # Prop: use ergonomic archetype (`shield_blend`, `bow`, `lantern`, `greatsword_blend`, `blade_obj`, etc.)
    prof = classify_handheld_prop(aid, file_path=fpath, socket="hand_r", explicit_archetype="")
    return prof.archetype


def enrich_all_registry_manifests(project_root: Path = PROJECT_ROOT) -> int:
    reg_dir = project_root / "assets" / "registry"
    idx_path = reg_dir / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    updated = 0

    for entry in idx_data.get("assets") or []:
        aid = str(entry["asset_id"])
        arch = infer_manifest_archetype(entry)
        entry["archetype"] = arch
        if entry.get("type") == "prop":
            p_prof = resolve_prop_physics(
                aid,
                tags=entry.get("tags"),
                bounds_m=entry.get("bounds_m"),
                ignore_registry=True,
            )
            phys_dict = p_prof.to_dict()
            phys_dict.pop("asset_id", None)
            phys_dict.pop("effort_load", None)
            entry["physics"] = phys_dict

        # Validate strictly against Pydantic `AssetManifestModel` (`extra="forbid"`)
        AssetManifestModel.model_validate(entry)

        m_file = reg_dir / f"{aid}.manifest.json"
        if m_file.is_file():
            m_obj = json.loads(m_file.read_text(encoding="utf-8"))
            m_obj["archetype"] = entry["archetype"]
            if "physics" in entry:
                m_obj["physics"] = entry["physics"]
            AssetManifestModel.model_validate(m_obj)
            m_file.write_text(json.dumps(m_obj, indent=2), encoding="utf-8")
        updated += 1

    idx_path.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")
    load_registry_semantics_map(force_reload=True)
    return updated


if __name__ == "__main__":
    n = enrich_all_registry_manifests(PROJECT_ROOT)
    print(f"Enriched and schema-validated {n} asset manifests.")
