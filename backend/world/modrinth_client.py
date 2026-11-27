"""Official Modrinth REST API v2 Client (`https://api.modrinth.com/v2`) for Resource Packs & Worlds.

Enables compliant, zero-scraping search and download of open-licensed (CC0 / MIT / CC-BY)
Minecraft Resource Packs, Data Packs, and Worlds directly into `assets/imports/` with
full SHA-256 & SPDX license provenance tracking.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import PROJECT_ROOT

MODRINTH_API_BASE = "https://api.modrinth.com/v2"
USER_AGENT = "MC-AutoStudio/2.0 (https://github.com/google-deepmind; contact=studio@localhost)"
OPEN_SPDX_PREFIXES = ("CC0", "MIT", "Apache", "BSD", "CC-BY", "ISC", "Unlicense", "LGPL")


@dataclass
class ModrinthHit:
    project_id: str
    slug: str
    title: str
    description: str
    project_type: str
    downloads: int
    license_id: str
    categories: List[str]


@dataclass
class ModrinthDownloadRecord:
    project_id: str
    slug: str
    version_id: str
    filename: str
    local_path: str
    sha256: str
    license_id: str
    source_url: str


class ModrinthClient:
    """Lightweight stdlib client for Modrinth's public v2 API."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        self.imports_dir = self.project_root / "assets" / "imports"

    def _get_json(self, path: str, params: Optional[Dict[str, str]] = None) -> Any:
        url = f"{MODRINTH_API_BASE}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=18) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def search_projects(
        self,
        query: str,
        project_type: str = "resourcepack",
        limit: int = 8,
        open_license_only: bool = False,
    ) -> List[ModrinthHit]:
        facets = json.dumps([[f"project_type:{project_type}"]])
        data = self._get_json("/search", {"query": query, "facets": facets, "limit": str(max(1, min(25, limit)))})
        hits: List[ModrinthHit] = []
        for h in data.get("hits") or []:
            lic = str(h.get("license") or "unknown")
            if open_license_only and not any(lic.upper().startswith(p.upper()) for p in OPEN_SPDX_PREFIXES):
                continue
            hits.append(
                ModrinthHit(
                    project_id=str(h.get("project_id") or ""),
                    slug=str(h.get("slug") or ""),
                    title=str(h.get("title") or ""),
                    description=str(h.get("description") or ""),
                    project_type=str(h.get("project_type") or project_type),
                    downloads=int(h.get("downloads") or 0),
                    license_id=lic,
                    categories=list(h.get("categories") or []),
                )
            )
        return hits

    def download_latest_artifact(
        self,
        slug_or_id: str,
        subdir: str = "resourcepacks",
    ) -> ModrinthDownloadRecord:
        proj = self._get_json(f"/project/{urllib.parse.quote(slug_or_id)}")
        lic_obj = proj.get("license")
        lic_id = str(lic_obj.get("id") if isinstance(lic_obj, dict) else (lic_obj or "unknown"))
        versions = self._get_json(f"/project/{urllib.parse.quote(slug_or_id)}/version")
        if not versions:
            raise RuntimeError(f"No published versions found on Modrinth for {slug_or_id!r}")

        ver = versions[0]
        files = ver.get("files") or []
        primary = next((f for f in files if f.get("primary")), files[0] if files else None)
        if not primary or not primary.get("url"):
            raise RuntimeError(f"No downloadable file in Modrinth version {ver.get('id')!r}")

        dl_url = str(primary["url"])
        fname = Path(str(primary.get("filename") or f"{slug_or_id}.zip")).name
        out_folder = self.imports_dir / subdir
        out_folder.mkdir(parents=True, exist_ok=True)
        dst = out_folder / fname

        req = urllib.request.Request(dl_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = resp.read()
        dst.write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()

        rec = ModrinthDownloadRecord(
            project_id=str(proj.get("id") or slug_or_id),
            slug=str(proj.get("slug") or slug_or_id),
            version_id=str(ver.get("id") or ""),
            filename=fname,
            local_path=dst.relative_to(self.project_root).as_posix(),
            sha256=sha,
            license_id=lic_id,
            source_url=dl_url,
        )
        (out_folder / f"{dst.stem}.provenance.json").write_text(json.dumps(asdict(rec), indent=2), encoding="utf-8")
        return rec
