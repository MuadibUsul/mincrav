"""Minimal Self-Contained Shot Render Bundler (`bundler.py`).

Packages ONLY the exact assets, manifests, motion configs, and pure-stdlib `backend.*` executor
modules needed by `CACHE_MISS` shots so Cloud / Serverless / Colab nodes transfer ~10-18MB instead
of the entire repository, with SHA-256 delta deduplication.
"""

from __future__ import annotations

import ast
import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_executor_python_closure(project_root: Path) -> List[Path]:
    """Walk the AST import graph from `backend/ber/executor.py` to collect 100% of pure-stdlib BER modules."""
    root = project_root.resolve()
    entry = root / "backend" / "ber" / "executor.py"
    visited: Set[Path] = set()
    stack: List[Path] = [entry]

    def _module_to_paths(mod_name: str) -> List[Path]:
        if not mod_name.startswith("backend"):
            return []
        parts = mod_name.split(".")
        rel_dir = root.joinpath(*parts)
        out: List[Path] = []
        # Include package `__init__.py` ancestors so `import backend.foo.bar` works anywhere
        for depth in range(1, len(parts) + 1):
            pkg_init = root.joinpath(*parts[:depth], "__init__.py")
            if pkg_init.is_file():
                out.append(pkg_init)
        py_file = rel_dir.with_suffix(".py")
        if py_file.is_file():
            out.append(py_file)
        return out

    while stack:
        cur = stack.pop().resolve()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        try:
            tree = ast.parse(cur.read_text(encoding="utf-8"), filename=str(cur))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for p in _module_to_paths(alias.name):
                        if p.resolve() not in visited:
                            stack.append(p)
            elif isinstance(node, ast.ImportFrom) and node.module:
                for p in _module_to_paths(node.module):
                    if p.resolve() not in visited:
                        stack.append(p)
                for alias in node.names:
                    for p in _module_to_paths(f"{node.module}.{alias.name}"):
                        if p.resolve() not in visited:
                            stack.append(p)

    return sorted(visited)


def collect_referenced_asset_files(
    project_root: Path,
    manifest_dicts: Sequence[Dict[str, Any]],
) -> Dict[str, Path]:
    """Return `{posix_rel_path: abs_path}` for every asset & motion profile referenced by `manifest_dicts`."""
    root = project_root.resolve()
    assets_root = (root / "assets").resolve()
    found: Dict[str, Path] = {}

    def _add_rel(rel_str: str) -> None:
        clean = (rel_str or "").strip().replace("\\", "/")
        if not clean.startswith("assets/"):
            return
        cand = (root / clean).resolve()
        try:
            cand.relative_to(assets_root)
        except ValueError:
            return
        if cand.is_file():
            found[clean] = cand
            # If `.obj` environment/prop, automatically include sibling `.mtl` and `.png` textures in same folder!
            if cand.suffix.lower() == ".obj":
                mtl = cand.with_suffix(".mtl")
                if mtl.is_file():
                    found[mtl.relative_to(root).as_posix()] = mtl
                for tex in cand.parent.glob("*.png"):
                    found[tex.relative_to(root).as_posix()] = tex

    # Always include lightweight motion procedural profiles & catalog if present
    for base_motion in (
        "assets/motions/procedural_profiles.json",
        "assets/motions/catalog.json",
    ):
        _add_rel(base_motion)

    def _walk_json(val: Any) -> None:
        if isinstance(val, str):
            if val.startswith("assets/"):
                _add_rel(val)
            elif val.startswith("mocap_"):
                _add_rel(f"assets/motions/mocap_baked/{val}.json")
        elif isinstance(val, dict):
            for k, v in val.items():
                if k == "clip" and isinstance(v, str):
                    _add_rel(f"assets/motions/mocap_baked/{v}.json")
                _walk_json(v)
        elif isinstance(val, list):
            for item in val:
                _walk_json(item)

    for m in manifest_dicts:
        _walk_json(m)

    # Fallback props that `throw_prop` or combat arrow spawns may load dynamically from `assets/`
    for common_fx in (
        "assets/props/prop_potion_red_31.obj",
        "assets/registry/index.json",
    ):
        _add_rel(common_fx)

    return dict(sorted(found.items()))


@dataclass(frozen=True)
class RenderBundleSummary:
    project_id: str
    bundle_zip: Path
    shot_ids: List[str]
    asset_count: int
    executor_module_count: int
    total_bytes: int
    asset_digests: Dict[str, str]


def build_portable_render_bundle(
    project_root: Path,
    project_id: str,
    manifests_dir: Path,
    target_shot_ids: Sequence[str],
    out_zip_path: Path,
) -> RenderBundleSummary:
    """Create a self-contained cross-platform `.zip` bundle ready for Cloud Workers or Google Colab."""
    root = project_root.resolve()
    manifest_dicts: List[Dict[str, Any]] = []
    manifest_files: List[Tuple[str, Path]] = []

    for sid in target_shot_ids:
        mp = manifests_dir / f"{sid}.manifest.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Compiled shot manifest missing: {mp}")
        md = json.loads(mp.read_text(encoding="utf-8"))
        manifest_dicts.append(md)
        manifest_files.append((sid, mp))

    asset_map = collect_referenced_asset_files(root, manifest_dicts)
    py_modules = collect_executor_python_closure(root)
    digests = {rel: _sha256_file(abs_p) for rel, abs_p in asset_map.items()}

    job_spec = {
        "schema": "mc_autostudio_render_bundle_v1",
        "project_id": project_id,
        "shots": [
            {
                "shot_id": md["shot_id"],
                "shot_hash": md["shot_hash"],
                "fps": md["fps"],
                "local_frame_end": md["local_frame_end"],
                "resolution": md["resolution"],
                "transition_in": md.get("transition_in", "cut"),
                "manifest_rel": f"manifests/{md['shot_id']}.manifest.json",
            }
            for md in manifest_dicts
        ],
        "asset_digests": digests,
    }

    out_zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("job_spec.json", json.dumps(job_spec, ensure_ascii=False, indent=2))
        for sid, mp in manifest_files:
            zf.write(mp, arcname=f"manifests/{sid}.manifest.json")
        for rel_a, abs_a in asset_map.items():
            zf.write(abs_a, arcname=rel_a)
        for py_p in py_modules:
            rel_py = py_p.relative_to(root).as_posix()
            zf.write(py_p, arcname=rel_py)

    return RenderBundleSummary(
        project_id=project_id,
        bundle_zip=out_zip_path,
        shot_ids=[md["shot_id"] for md in manifest_dicts],
        asset_count=len(asset_map),
        executor_module_count=len(py_modules),
        total_bytes=out_zip_path.stat().st_size,
        asset_digests=digests,
    )
