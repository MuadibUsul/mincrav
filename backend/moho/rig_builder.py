"""Moho 2D Character, Stage & Prop Asset Forge (`backend/moho/rig_builder.py`).

Creates reusable `.moho` master rigs, 2D parallax stages, and 2D prop cards registered
directly into MC-AutoStudio's immutable SHA-256 `assets/registry/*.manifest.json` catalog!
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.config import PROJECT_ROOT
from backend.moho.document import (
    build_moho_document,
    inspect_moho_file,
    make_bone,
    make_bone_layer,
    make_image_layer,
    make_switch_layer,
    save_moho_file,
)
from backend.vsdl.models import AssetManifestModel


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _px(v: float) -> float:
    """Convert 1080p pixel offsets to Moho workspace coordinates (`540 px == 1.0 unit`)."""
    return round(float(v) / 540.0, 6)


def _register_manifest(project_root: Path, asset_dir: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
    AssetManifestModel.model_validate(manifest)
    reg_dir = project_root / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    aid = str(manifest["asset_id"])
    (reg_dir / f"{aid}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (asset_dir / "asset.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def forge_moho_character_from_parts(
    *,
    asset_id: str,
    parts_dir: Path,
    project_root: Path = PROJECT_ROOT,
    archetype: str = "chubby_cat_2d",
    enable_tail_dynamics: bool = False,
    commercial_use: bool = True,
) -> Dict[str, Any]:
    """Assemble a clean Frame-0 native Moho 13 `.moho` Master Character Rig from sliced PNG parts.

    Supports automatic 12-bone skeleton (`root`, `torso`, `head`, `ear_R/L`, `arm_R/L`, `leg_R/L`,
    `tail_1..3` with Moho selective Flexi-Bind) and `Face_Switch` SwitchLayer for expressions & lip-sync!
    """
    root = project_root.resolve()
    src_parts = parts_dir.resolve()
    if not src_parts.is_dir():
        raise FileNotFoundError(f"Parts directory not found: {src_parts}")

    char_dir = (root / "assets" / "characters" / asset_id).resolve()
    dst_parts = char_dir / "parts"
    dst_parts.mkdir(parents=True, exist_ok=True)

    # Copy parts into `assets/characters/<asset_id>/parts/` so the asset is self-contained & immutable
    copied_pngs: Dict[str, Path] = {}
    for png in sorted(src_parts.glob("*.png")):
        dst = dst_parts / png.name
        shutil.copy2(png, dst)
        copied_pngs[png.stem] = dst

    # Discover facial expression PNGs (`face_*.png`)
    face_stems = sorted(k for k in copied_pngs if k.startswith("face_"))
    default_face = "face_glare" if "face_glare" in face_stems else (face_stems[0] if face_stems else "")

    # 1. Build 12-bone Moho skeleton (matching `Build_BossCat_Rig.lua` calibrated proportions!)
    # Coordinates in Moho workspace units (`540px = 1.0`, origin at character center `(0, 0)`)
    bones: List[Dict[str, Any]] = [
        make_bone("root",   parent=-1, pos=(0.0, _px(-195)), angle_deg=90.0,   length=_px(60),  strength=0.0),    # 0
        make_bone("torso",  parent=0,  pos=(_px(60), 0.0),   angle_deg=0.0,    length=_px(185), strength=_px(180)), # 1
        make_bone("head",   parent=1,  pos=(_px(185), 0.0),  angle_deg=0.0,    length=_px(145), strength=_px(140)), # 2
        make_bone("ear_R",  parent=2,  pos=(_px(138), _px(78)),  angle_deg=32.0,   length=_px(75),  strength=_px(70)),  # 3
        make_bone("ear_L",  parent=2,  pos=(_px(138), _px(-78)), angle_deg=-32.0,  length=_px(75),  strength=_px(70)),  # 4
        make_bone("arm_R",  parent=1,  pos=(_px(148), _px(92)),  angle_deg=155.0,  length=_px(175), strength=_px(150)), # 5
        make_bone("arm_L",  parent=1,  pos=(_px(146), _px(-90)), angle_deg=-155.0, length=_px(175), strength=_px(150)), # 6
        make_bone("leg_R",  parent=0,  pos=(_px(-8), _px(68)),   angle_deg=180.0,  length=_px(140), strength=_px(120)), # 7
        make_bone("leg_L",  parent=0,  pos=(_px(-8), _px(-68)),  angle_deg=-180.0, length=_px(140), strength=_px(120)), # 8
        make_bone("tail_1", parent=1,  pos=(_px(25), _px(-72)),  angle_deg=-85.0,  length=_px(95),  strength=_px(110), dynamics=enable_tail_dynamics), # 9
        make_bone("tail_2", parent=9,  pos=(_px(95), 0.0),       angle_deg=6.0,    length=_px(95),  strength=_px(110), dynamics=enable_tail_dynamics), # 10
        make_bone("tail_3", parent=10, pos=(_px(95), 0.0),       angle_deg=8.0,    length=_px(90),  strength=_px(110), dynamics=enable_tail_dynamics), # 11
    ]

    # 2. Build back-to-front bound ImageLayers + 6-state Face_Switch inside BoneLayer
    child_layers: List[Dict[str, Any]] = []

    def _add_part(
        layer_name: str,
        stem: str,
        parent_bone: int,
        tx_px: float,
        ty_px: float,
        sc: float,
        flexi_subset: str = "",
    ) -> None:
        img_p = copied_pngs.get(stem)
        if img_p is None:
            return
        child_layers.append(
            make_image_layer(
                layer_name,
                img_p,
                doc_height_px=1080,
                pixel_scale=sc,
                translation=(_px(tx_px), _px(ty_px), 0.0),
                parent_bone=parent_bone,
                flexi_bone_subset=flexi_subset,
            )
        )

    # Moho draws layers bottom-to-top (index 0 is back-most, last index is front-most)
    _add_part("Tail",  "tail",  -1, 185, -135, 0.72, flexi_subset="9,10,11")
    _add_part("Leg_R", "leg_R",  7, -64, -225, 0.74)
    _add_part("Leg_L", "leg_L",  8,  64, -225, 0.74)
    _add_part("Arm_R", "arm_R",  5, -108, -22, 0.78)
    _add_part("Torso", "torso",  1,    0, -40, 0.88)
    _add_part("Ear_R", "ear_R",  3,  -80, 232, 0.86)
    _add_part("Ear_L", "ear_L",  4,   82, 234, 0.86)

    if face_stems:
        face_children = [
            make_image_layer(
                stem,
                copied_pngs[stem],
                doc_height_px=1080,
                pixel_scale=0.76,
            )
            for stem in face_stems
        ]
        child_layers.append(
            make_switch_layer(
                "Face_Switch",
                face_children,
                default_face,
                parent_bone=2,
                translation=(0.0, _px(148), 0.0),
            )
        )
    elif "head_ref" in copied_pngs:
        _add_part("Head", "head_ref", 2, 0, 148, 0.80)

    _add_part("Arm_L", "arm_L", 6, 106, -24, 0.78)

    rig_layer = make_bone_layer(f"{asset_id}_Rig", bones, child_layers)
    doc = build_moho_document([rig_layer], width=1920, height=1080, fps=24.0, start_frame=1, end_frame=120)

    moho_path = char_dir / f"{asset_id}.moho"
    save_moho_file(doc, moho_path)
    rel_path = moho_path.relative_to(root).as_posix()

    caps = ["moho_rig_2d", "locomotion", "moho_bone_dynamics"]
    if face_stems:
        caps.append("moho_switch_layers")

    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "character",
        "version": "1.0.0",
        "uri": f"asset://characters/{asset_id}@1.0.0",
        "file_path": rel_path,
        "format": "moho",
        "content_sha256": _sha256_file(moho_path),
        "rig_profile": "moho_rig_2d",
        "archetype": archetype,
        "bounds_m": [0.90, 0.35, 1.38],
        "capabilities": caps,
        "dependencies": [],
        "anchors": {
            "head": {"bone": "head", "position": [0.0, 0.0, 1.05]},
            "hand_r": {"bone": "arm_R", "position": [-0.35, 0.0, 0.65]},
            "hand_l": {"bone": "arm_L", "position": [0.35, 0.0, 0.65]},
            "face_states": {"options": face_stems},
        },
        "tags": ["moho", "2d", "anime", "cel", archetype, asset_id],
        "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
        "provenance": {
            "source": "moho_rig_builder",
            "author": "MC-AutoStudio Moho 2D Forge",
            "evidence_uri": f"parts://{src_parts.name}",
        },
    }
    return _register_manifest(root, char_dir, manifest)


def forge_moho_layered_humanoid(
    *,
    asset_id: str,
    parts_dir: Path,
    project_root: Path = PROJECT_ROOT,
    enable_hair_cape_dynamics: bool = True,
    commercial_use: bool = True,
) -> Dict[str, Any]:
    """Assemble a reusable 14-bone Humanoid Moho `.moho` Rig (`layered_2d_puppet_v1`) from PNG parts.

    Works for ANY humanoid 2D character (AI T2I sliced or artist PSD exported):
    - 14 bones (`root`, `pelvis`, `torso`, `neck`, `head`, `hair_back`, `hair_front`, `cape_1`,
      `arm_R`, `forearm_R`, `arm_L`, `forearm_L`, `leg_R`, `leg_L`) with native dynamics on hair/cape!
    - Dedicated `Eye_Switch` (`eye_open`, `eye_half`, `eye_blink`) & `Mouth_Switch` (`mouth_rest/a/i/u/e/o`)
      layers directly driven by `UniversalPerformanceTrack`!
    """
    root = project_root.resolve()
    src_parts = parts_dir.resolve()
    if not src_parts.is_dir():
        raise FileNotFoundError(f"Parts directory not found: {src_parts}")

    char_dir = (root / "assets" / "characters" / asset_id).resolve()
    dst_parts = char_dir / "parts"
    dst_parts.mkdir(parents=True, exist_ok=True)

    copied_pngs: Dict[str, Path] = {}
    for png in sorted(src_parts.glob("*.png")):
        dst = dst_parts / png.name
        shutil.copy2(png, dst)
        copied_pngs[png.stem] = dst

    # 14-bone universal humanoid skeleton in Moho workspace coordinates (`540px = 1.0`)
    bones: List[Dict[str, Any]] = [
        make_bone("root",       parent=-1, pos=(0.0, _px(-280)), angle_deg=90.0,   length=_px(60),  strength=0.0),      # 0
        make_bone("pelvis",     parent=0,  pos=(_px(60), 0.0),   angle_deg=0.0,    length=_px(70),  strength=_px(110)), # 1
        make_bone("torso",      parent=1,  pos=(_px(70), 0.0),   angle_deg=0.0,    length=_px(195), strength=_px(160)), # 2
        make_bone("neck",       parent=2,  pos=(_px(195), 0.0),  angle_deg=0.0,    length=_px(42),  strength=_px(80)),  # 3
        make_bone("head",       parent=3,  pos=(_px(42), 0.0),   angle_deg=0.0,    length=_px(145), strength=_px(140)), # 4
        make_bone("hair_back",  parent=4,  pos=(_px(90), 0.0),   angle_deg=180.0,  length=_px(135), strength=_px(110), dynamics=enable_hair_cape_dynamics), # 5
        make_bone("hair_front", parent=4,  pos=(_px(120), 0.0),  angle_deg=180.0,  length=_px(75),  strength=_px(85),  dynamics=enable_hair_cape_dynamics), # 6
        make_bone("cape_1",     parent=2,  pos=(_px(175), 0.0),  angle_deg=180.0,  length=_px(260), strength=_px(140), dynamics=enable_hair_cape_dynamics), # 7
        make_bone("arm_R",      parent=2,  pos=(_px(170), _px(78)),  angle_deg=148.0,  length=_px(135), strength=_px(115)), # 8
        make_bone("forearm_R",  parent=8,  pos=(_px(135), 0.0),      angle_deg=10.0,   length=_px(125), strength=_px(100)), # 9
        make_bone("arm_L",      parent=2,  pos=(_px(170), _px(-78)), angle_deg=-148.0, length=_px(135), strength=_px(115)), # 10
        make_bone("forearm_L",  parent=10, pos=(_px(135), 0.0),      angle_deg=-10.0,  length=_px(125), strength=_px(100)), # 11
        make_bone("leg_R",      parent=1,  pos=(_px(10), _px(46)),   angle_deg=178.0,  length=_px(240), strength=_px(130)), # 12
        make_bone("leg_L",      parent=1,  pos=(_px(10), _px(-46)),  angle_deg=-178.0, length=_px(240), strength=_px(130)), # 13
    ]

    child_layers: List[Dict[str, Any]] = []

    def _add_part(layer_name: str, stem: str, parent_bone: int, tx_px: float, ty_px: float, sc: float) -> None:
        img_p = copied_pngs.get(stem)
        if img_p is None:
            return
        child_layers.append(
            make_image_layer(
                layer_name,
                img_p,
                doc_height_px=1080,
                pixel_scale=sc,
                translation=(_px(tx_px), _px(ty_px), 0.0),
                parent_bone=parent_bone,
            )
        )

    # Back-to-front draw order for clean 2D anime layering
    _add_part("Cape_Back",  "cape_back",  7,    0,  -45, 0.92)
    _add_part("Hair_Back",  "hair_back",  5,    0,  165, 0.86)
    _add_part("Leg_R",      "leg_r",     12,  -48, -220, 0.85)
    _add_part("Leg_L",      "leg_l",     13,   48, -220, 0.85)
    _add_part("Arm_R",      "arm_r",      8, -110,   25, 0.82)
    _add_part("Forearm_R",  "forearm_r",  9, -155,  -75, 0.82)
    _add_part("Torso",      "torso",      2,    0,  -15, 0.88)
    _add_part("Head",       "head",       4,    0,  195, 0.86)

    eye_stems = [s for s in ("eye_open", "eye_half", "eye_blink") if s in copied_pngs]
    if eye_stems:
        eye_children = [make_image_layer(st, copied_pngs[st], doc_height_px=1080, pixel_scale=0.38) for st in eye_stems]
        child_layers.append(
            make_switch_layer("Eye_Switch", eye_children, eye_stems[0], parent_bone=4, translation=(0.0, _px(208), 0.0))
        )

    mouth_stems = [s for s in ("mouth_rest", "mouth_a", "mouth_i", "mouth_u", "mouth_e", "mouth_o") if s in copied_pngs]
    if mouth_stems:
        mouth_children = [make_image_layer(st, copied_pngs[st], doc_height_px=1080, pixel_scale=0.30) for st in mouth_stems]
        child_layers.append(
            make_switch_layer("Mouth_Switch", mouth_children, mouth_stems[0], parent_bone=4, translation=(0.0, _px(158), 0.0))
        )

    _add_part("Hair_Front", "hair_front", 6,    0,  228, 0.86)
    _add_part("Arm_L",      "arm_l",     10,  110,   25, 0.82)
    _add_part("Forearm_L",  "forearm_l", 11,  155,  -75, 0.82)

    rig_layer = make_bone_layer(f"Rig_{asset_id}", bones, child_layers)
    doc = build_moho_document([rig_layer], width=1920, height=1080, fps=24.0, start_frame=1, end_frame=120)

    out_moho = char_dir / f"{asset_id}.moho"
    save_moho_file(doc, out_moho)
    info = inspect_moho_file(out_moho)
    rel_path = out_moho.relative_to(root).as_posix()

    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "character",
        "version": "1.0.0",
        "uri": f"asset://characters/{asset_id}@1.0.0",
        "file_path": rel_path,
        "format": "moho",
        "content_sha256": _sha256_file(out_moho),
        "rig_profile": "layered_2d_puppet_v1",
        "archetype": "anime_humanoid_2d",
        "bounds_m": [0.95, 0.30, 1.72],
        "capabilities": [
            "moho_rig_2d",
            "layered_2d_puppet_v1",
            "moho_bone_dynamics",
            "moho_switch_layers",
            "viseme_mouth_switch",
            "organic_eye_blink_switch",
        ],
        "dependencies": [],
        "anchors": {
            "head": {"bone": "head", "position": [0.0, 0.0, 1.54]},
            "hand_r": {"bone": "forearm_R", "position": [-0.36, 0.0, 0.92]},
            "hand_l": {"bone": "forearm_L", "position": [0.36, 0.0, 0.92]},
            "mouth_states": {"options": mouth_stems},
            "eye_states": {"options": eye_stems},
        },
        "tags": ["moho", "2d", "anime", "layered_2d_puppet_v1", "lip_sync", "humanoid", asset_id],
        "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
        "provenance": {
            "source": "mc_autostudio_layered_2d_forge",
            "author": "MC-AutoStudio",
            "evidence_uri": f"parts://{src_parts.name}",
        },
    }
    manifest = _register_manifest(root, char_dir, manifest)
    return {
        "asset_id": asset_id,
        "uri": manifest["uri"],
        "moho_path": str(out_moho),
        "parts_dir": str(dst_parts),
        "inspection": info,
        "manifest": manifest,
    }


def import_moho_character_rig(
    *,
    asset_id: str,
    source_moho: Path,
    project_root: Path = PROJECT_ROOT,
    archetype: str = "anime_2d_character",
    commercial_use: bool = True,
) -> Dict[str, Any]:
    """Import any artist-crafted `.moho` / `.mohoproj` character rig directly into the asset registry."""
    root = project_root.resolve()
    src = source_moho.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source Moho file not found: {src}")

    info = inspect_moho_file(src)
    char_dir = (root / "assets" / "characters" / asset_id).resolve()
    char_dir.mkdir(parents=True, exist_ok=True)
    dst_moho = char_dir / f"{asset_id}{src.suffix.lower() if src.suffix.lower() in ('.moho', '.mohoproj') else '.moho'}"
    shutil.copy2(src, dst_moho)
    rel_path = dst_moho.relative_to(root).as_posix()

    caps = ["moho_rig_2d", "locomotion"]
    if info.get("switch_layers"):
        caps.append("moho_switch_layers")

    face_opts: List[str] = []
    for sl in info.get("switch_layers") or []:
        face_opts.extend(sl.get("options") or [])

    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "character",
        "version": "1.0.0",
        "uri": f"asset://characters/{asset_id}@1.0.0",
        "file_path": rel_path,
        "format": "moho",
        "content_sha256": _sha256_file(dst_moho),
        "rig_profile": "moho_rig_2d",
        "archetype": archetype,
        "bounds_m": [0.90, 0.35, 1.65],
        "capabilities": caps,
        "dependencies": [],
        "anchors": {
            "head": {"bone": "head", "position": [0.0, 0.0, 1.35]},
            "moho_bones": {"layers": info.get("bone_layers") or []},
            "face_states": {"options": face_opts},
        },
        "tags": ["moho", "2d", "imported_rig", archetype, asset_id],
        "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
        "provenance": {
            "source": "moho_import_rig",
            "author": "User Moho Pro Project",
            "evidence_uri": f"moho://{src.name}",
        },
    }
    return _register_manifest(root, char_dir, manifest)


def forge_moho_stage(
    *,
    asset_id: str,
    bg_image: Path,
    parallax_layers: Optional[Sequence[Dict[str, Any]]] = None,
    project_root: Path = PROJECT_ROOT,
    commercial_use: bool = True,
) -> Dict[str, Any]:
    """Create a native Moho 13 `.moho` 2D / 2.5D parallax background stage and register it."""
    root = project_root.resolve()
    env_dir = (root / "assets" / "environments" / asset_id).resolve()
    env_dir.mkdir(parents=True, exist_ok=True)

    layers: List[Dict[str, Any]] = []
    if parallax_layers:
        for idx, spec in enumerate(parallax_layers):
            src_img = Path(spec["image"]).resolve()
            dst_img = env_dir / f"layer_{idx:02d}_{src_img.name}"
            shutil.copy2(src_img, dst_img)
            z_depth = float(spec.get("z", 0.0))
            sc = float(spec.get("scale", 1.05))
            layers.append(
                make_image_layer(
                    str(spec.get("name") or f"BG_Layer_{idx}"),
                    dst_img,
                    doc_height_px=1080,
                    pixel_scale=sc,
                    translation=(0.0, 0.0, z_depth),
                )
            )
    else:
        src_bg = bg_image.resolve()
        if not src_bg.is_file():
            raise FileNotFoundError(f"Background image not found: {src_bg}")
        dst_bg = env_dir / src_bg.name
        shutil.copy2(src_bg, dst_bg)
        # Slightly oversized (1.12x) so Moho camera pan/zoom/shake never exposes canvas edges!
        layers.append(
            make_image_layer(
                "Background_Master",
                dst_bg,
                doc_height_px=1080,
                pixel_scale=1.12,
                translation=(0.0, 0.0, -0.18),
            )
        )

    doc = build_moho_document(layers, width=1920, height=1080, fps=24.0, start_frame=1, end_frame=120)
    moho_path = env_dir / f"{asset_id}.moho"
    save_moho_file(doc, moho_path)
    rel_path = moho_path.relative_to(root).as_posix()

    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "environment",
        "version": "1.0.0",
        "uri": f"asset://environments/{asset_id}@1.0.0",
        "file_path": rel_path,
        "format": "moho",
        "content_sha256": _sha256_file(moho_path),
        "bounds_m": [16.0, 6.0, 8.0],
        "capabilities": ["moho_stage_2d", "parallax_25d"],
        "dependencies": [],
        "anchors": {"stage_center": {"position": [0.0, 0.0, 0.0]}},
        "tags": ["moho", "2d", "stage", "anime_bg", asset_id],
        "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
        "provenance": {
            "source": "moho_rig_builder",
            "author": "MC-AutoStudio Moho 2D Forge",
            "evidence_uri": f"image://{bg_image.name}",
        },
    }
    return _register_manifest(root, env_dir, manifest)


def forge_moho_prop(
    *,
    asset_id: str,
    image_path: Path,
    pixel_scale: float = 0.48,
    project_root: Path = PROJECT_ROOT,
    commercial_use: bool = True,
) -> Dict[str, Any]:
    """Create a native Moho 13 `.moho` 2D prop asset and register it in `assets/registry/`."""
    root = project_root.resolve()
    src = image_path.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Prop image not found: {src}")

    prop_dir = (root / "assets" / "props" / asset_id).resolve()
    prop_dir.mkdir(parents=True, exist_ok=True)
    dst_img = prop_dir / src.name
    shutil.copy2(src, dst_img)

    prop_layer = make_image_layer(asset_id, dst_img, doc_height_px=1080, pixel_scale=pixel_scale)
    doc = build_moho_document([prop_layer], width=1920, height=1080, fps=24.0, start_frame=1, end_frame=120)
    moho_path = prop_dir / f"{asset_id}.moho"
    save_moho_file(doc, moho_path)
    rel_path = moho_path.relative_to(root).as_posix()

    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "prop",
        "version": "1.0.0",
        "uri": f"asset://props/{asset_id}@1.0.0",
        "file_path": rel_path,
        "format": "moho",
        "content_sha256": _sha256_file(moho_path),
        "bounds_m": [0.55, 0.08, 0.35],
        "capabilities": ["moho_prop_2d"],
        "dependencies": [],
        "anchors": {"center": {"position": [0.0, 0.0, 0.0]}},
        "physics": {"category": "light_prop", "mass_kg": 0.4, "com_dist_m": 0.05, "length_m": 0.45, "grip_hands": 1},
        "tags": ["moho", "2d", "prop", asset_id],
        "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
        "provenance": {
            "source": "moho_rig_builder",
            "author": "MC-AutoStudio Moho 2D Forge",
            "evidence_uri": f"image://{src.name}",
        },
    }
    return _register_manifest(root, prop_dir, manifest)
