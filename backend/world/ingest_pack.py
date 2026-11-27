"""One-Command Local & Modrinth Asset Pack Ingestor (`python -m backend.world.ingest_pack`).

Supports dropping community downloads from Planet Minecraft, MinecraftMaps, CurseForge, or Modrinth into:
- `assets/imports/worlds/` (`.zip` world archives or unzipped folders containing `level.dat` / `region/`)
- `assets/imports/schematics/` (`.schem`, `.schematic`, `.litematic`, `.nbt`)
- `assets/imports/resourcepacks/` (`.zip` resource packs for `1m=16px` block atlas texture overrides)
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import PROJECT_ROOT
from backend.world.minecraft_importer import MinecraftWorldImporter
from backend.world.modrinth_client import ModrinthClient
from backend.world.schematic_importer import OpenSchematicImporter


def _slugify_id(raw: str, prefix: str = "env_imp_") -> str:
    clean = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")
    return (prefix + clean)[:48] or f"{prefix}asset"


def ingest_local_imports(
    project_root: Path = PROJECT_ROOT,
    mood: str = "daylight",
    build_blend: bool = True,
) -> List[Dict[str, Any]]:
    imports_root = project_root / "assets" / "imports"
    for sub in ("worlds", "schematics", "resourcepacks"):
        (imports_root / sub).mkdir(parents=True, exist_ok=True)

    rp_zips = sorted((imports_root / "resourcepacks").glob("*.zip"))
    active_rp: Optional[Path] = rp_zips[0] if rp_zips else None

    results: List[Dict[str, Any]] = []
    world_imp = MinecraftWorldImporter(project_root)
    schem_imp = OpenSchematicImporter(project_root)

    # 1. Scan `assets/imports/worlds/` (folders or `.zip` saves)
    worlds_dir = imports_root / "worlds"
    for zf_p in sorted(worlds_dir.glob("*.zip")):
        unpack_dir = worlds_dir / zf_p.stem
        if not unpack_dir.is_dir():
            with zipfile.ZipFile(zf_p, "r") as zf:
                zf.extractall(unpack_dir)

    for lvl in sorted(worlds_dir.rglob("level.dat")):
        w_folder = lvl.parent
        aid = _slugify_id(w_folder.name, "env_world_")
        res = world_imp.import_world_save(
            world_dir=w_folder,
            asset_id=aid,
            bbox="auto_poi",
            mood=mood,
            build_blend=build_blend,
            resource_pack_zip=active_rp,
        )
        results.append({"asset_id": res.asset_id, "uri": res.uri, "backend": res.backend_used, "bounds_m": list(res.bounds_m)})

    # 2. Scan `assets/imports/schematics/` (`.schem`, `.schematic`, `.litematic`, `.nbt`)
    schem_dir = imports_root / "schematics"
    for ext in ("*.schem", "*.schematic", "*.litematic", "*.nbt"):
        for sp in sorted(schem_dir.glob(ext)):
            aid = _slugify_id(sp.stem, "env_schem_")
            s_res = schem_imp.import_schematic_to_registry(
                schematic_path=sp,
                asset_id=aid,
                resource_pack_zip=active_rp,
                build_blend=build_blend,
                mood=mood,
            )
            results.append({"asset_id": s_res["asset_id"], "uri": s_res["uri"], "format": s_res["format_detected"], "bounds_m": s_res["dimensions_xzy"]})

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest worlds, schematics (.schem/.litematic), and Modrinth resource packs.")
    ap.add_argument("--modrinth-search", default="", help="Search Modrinth resource packs by keyword")
    ap.add_argument("--modrinth-pull", default="", help="Download a Modrinth resourcepack slug into assets/imports/resourcepacks/")
    ap.add_argument("--mood", default="daylight", choices=["daylight", "night_fog", "alpha_dead_fog", "nether_abyss", "end_void"])
    ap.add_argument("--no-blend", action="store_true")
    args = ap.parse_args()

    client = ModrinthClient(PROJECT_ROOT)
    if args.modrinth_search:
        hits = client.search_projects(args.modrinth_search, project_type="resourcepack", limit=6)
        print(json.dumps([h.__dict__ for h in hits], ensure_ascii=False, indent=2))
        return 0
    if args.modrinth_pull:
        rec = client.download_latest_artifact(args.modrinth_pull, subdir="resourcepacks")
        print("MODRINTH_DOWNLOADED:", json.dumps(rec.__dict__, ensure_ascii=False, indent=2))

    ingested = ingest_local_imports(PROJECT_ROOT, mood=args.mood, build_blend=not args.no_blend)
    print(f"INGEST_COMPLETE: {len(ingested)} assets registered", json.dumps(ingested, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
