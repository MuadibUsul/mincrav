"""Multi-Asset-Pack registry and resolver for universal 3D animation production.

Each asset pack resides in `assets/packs/<pack_id>/` with a `pack.json` manifest
validated by `AssetPackManifest`, plus optional pack-specific subdirectories:
`scenes/`, `rigs/`, `actions/`, `sfx/`, `bgm/`, `fonts/`.

Lookups always check the active pack directory first and gracefully fall back
to shared root `assets/` directories.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.config import PROJECT_ROOT
from backend.schemas import AssetPackManifest


DEFAULT_FALLBACK_MANIFEST = AssetPackManifest(
    pack_id="minecraft_voxel",
    name="Minecraft Voxel Adventure",
    category="voxel",
    description="Classic voxel-aligned Minecraft 3D animation pack with blocky rigs and pixel subtitles.",
    coordinate_mode="voxel_int",
    lighting_mood="daylight",
    proxy_style="minecraft_blocky",
    default_scene="village_square.blend",
    default_rigs=["steve.blend", "villager.blend"],
    default_actions=["idle", "walk", "talk", "swing_sword", "shock"],
    director_style_prompt=(
        "Direct a punchy Minecraft voxel animation. Keep all actors on integer grid_pos [x, 0, z], "
        "use energetic cuts between wide, close_up, and shake presets, and write snappy dialogue."
    ),
    subtitle_color="&H00FFFFFF",
)


@dataclass
class ResolvedPack:
    manifest: AssetPackManifest
    pack_dir: Path
    assets_root: Path

    def _list_files(self, subdir: str, exts: Tuple[str, ...]) -> List[str]:
        found: set[str] = set()
        for base in (self.pack_dir / subdir, self.assets_root / subdir):
            if base.is_dir():
                for p in base.iterdir():
                    if p.is_file() and p.suffix.lower() in exts:
                        found.add(p.name)
        return sorted(found)

    def discover_assets(self) -> Dict[str, List[str]]:
        actions_blends = self._list_files("actions", (".blend",))
        actions = sorted({Path(n).stem for n in actions_blends} | set(self.manifest.default_actions))
        return {
            "scenes": self._list_files("scenes", (".blend",)) or [self.manifest.default_scene],
            "rigs": self._list_files("rigs", (".blend",)) or list(self.manifest.default_rigs),
            "actions": actions,
            "sfx": self._list_files("sfx", (".wav", ".mp3", ".ogg")),
            "bgm": self._list_files("bgm", (".wav", ".mp3", ".ogg")),
            "fonts": self._list_files("fonts", (".ttf", ".otf")),
        }

    def resolve_file(self, subdir: str, filename: str) -> Optional[Path]:
        if not filename:
            return None
        for base in (self.pack_dir / subdir, self.assets_root / subdir):
            candidate = (base / filename).resolve()
            if candidate.is_file():
                return candidate
        return None

    def resolve_fonts_dir(self) -> Optional[Path]:
        pack_fonts = self.pack_dir / "fonts"
        if pack_fonts.is_dir() and any(pack_fonts.glob("*.ttf")):
            return pack_fonts.resolve()
        global_fonts = self.assets_root / "fonts"
        if global_fonts.is_dir():
            return global_fonts.resolve()
        return None

    def detect_font_name(self) -> str:
        fonts_dir = self.resolve_fonts_dir()
        if fonts_dir is not None:
            for ttf in sorted(fonts_dir.glob("*.ttf")):
                return ttf.stem
        return "Arial"

    def to_api_dict(self) -> Dict[str, object]:
        return {
            "manifest": self.manifest.model_dump(),
            "assets": self.discover_assets(),
        }


class AssetPackRegistry:
    """Discovers and loads pluggable 3D animation asset packs from `assets/packs/`."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        self.assets_root = (self.project_root / "assets").resolve()
        self.packs_dir = (self.assets_root / "packs").resolve()

    def list_packs(self) -> List[ResolvedPack]:
        packs: List[ResolvedPack] = []
        if self.packs_dir.is_dir():
            for entry in sorted(self.packs_dir.iterdir()):
                manifest_file = entry / "pack.json"
                if entry.is_dir() and manifest_file.is_file():
                    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
                    manifest = AssetPackManifest.model_validate(raw)
                    packs.append(ResolvedPack(manifest=manifest, pack_dir=entry.resolve(), assets_root=self.assets_root))

        if not packs:
            packs.append(
                ResolvedPack(
                    manifest=DEFAULT_FALLBACK_MANIFEST,
                    pack_dir=(self.packs_dir / DEFAULT_FALLBACK_MANIFEST.pack_id),
                    assets_root=self.assets_root,
                )
            )
        return packs

    def get_pack(self, pack_id: str) -> ResolvedPack:
        for pack in self.list_packs():
            if pack.manifest.pack_id == pack_id:
                return pack
        return ResolvedPack(
            manifest=DEFAULT_FALLBACK_MANIFEST.model_copy(update={"pack_id": pack_id}),
            pack_dir=(self.packs_dir / pack_id),
            assets_root=self.assets_root,
        )
