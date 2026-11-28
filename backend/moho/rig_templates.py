"""Universal Articulated Biped & Quadruped 2D Vector Character Rig Templates (`backend/moho/rig_templates.py`).

Provides character-agnostic Moho 14 skeletal rig builders:
1. `compile_world_bones_to_moho(...)`: Define ANY skeleton in clean Frame-0 world `(x0, y0) -> (x1, y1)` coordinates
   and automatically emit mathematically exact Moho parent-local bone transforms (`pos`, `angle_deg`, `length`).
2. `build_articulated_biped_rig(asset_id, style)`: Universal 19–21 bone articulated Moho 14 native vector rig
   (spine, head, independent ears, 2-segment arms & legs, 3-segment tail, optional cape, masked eyes with moving
   pupils/eyelids, brows, and 8-state `Mouth_Switch` lip-sync).
3. `build_articulated_quadruped_rig(asset_id, style)`: Universal 18-bone articulated quadruped Moho 14 native vector
   rig (pelvis, spine, chest, neck, head, independent ears, 4 two-segment legs for real diagonal walk cycles,
   articulated tail, masked eye, and `Mouth_Switch` / jaw).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.config import PROJECT_ROOT
from backend.moho.document import build_moho_document, inspect_moho_file, make_bone, make_bone_layer, save_moho_file
from backend.moho.vector_layers import (
    RGBA,
    VectorMeshBuilder,
    build_masked_eye_rig,
    build_viseme_mouth_switch,
    make_group_layer,
    rgba_u8,
)
from backend.vsdl.models import AssetManifestModel


@dataclass(frozen=True)
class WorldBoneSpec:
    """Anatomical bone specified in intuitive Frame-0 character world space (feet at y=0)."""

    name: str
    parent: Optional[str]
    head: Tuple[float, float]
    tail: Tuple[float, float]
    strength: float = 0.0  # 0.0 for clean rigid Layer/Point Binding (zero unwanted Flexi-Bind soup!)
    dynamics: bool = False
    torque_force: float = 2.0
    spring_force: float = 2.8
    damping_force: float = 1.4


def compile_world_bones_to_moho(specs: Sequence[WorldBoneSpec]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Convert Frame-0 world-space bones into mathematically exact Moho parent-local `Bone` entries."""
    idx_map: Dict[str, int] = {sp.name: i for i, sp in enumerate(specs)}
    world_angle: Dict[str, float] = {}
    world_head: Dict[str, Tuple[float, float]] = {}
    bones_out: List[Dict[str, Any]] = []

    for sp in specs:
        dx = sp.tail[0] - sp.head[0]
        dy = sp.tail[1] - sp.head[1]
        length = max(0.02, math.hypot(dx, dy))
        w_ang = math.atan2(dy, dx)
        world_angle[sp.name] = w_ang
        world_head[sp.name] = sp.head

        if sp.parent is None:
            p_idx = -1
            lpos = sp.head
            rel_ang_deg = math.degrees(w_ang)
        else:
            p_idx = idx_map[sp.parent]
            phx, phy = world_head[sp.parent]
            p_ang = world_angle[sp.parent]
            vx = sp.head[0] - phx
            vy = sp.head[1] - phy
            ca, sa = math.cos(-p_ang), math.sin(-p_ang)
            lpos = (round(vx * ca - vy * sa, 6), round(vx * sa + vy * ca, 6))
            rel = w_ang - p_ang
            while rel > math.pi:
                rel -= 2.0 * math.pi
            while rel < -math.pi:
                rel += 2.0 * math.pi
            rel_ang_deg = math.degrees(rel)

        bones_out.append(
            make_bone(
                sp.name,
                parent=p_idx,
                pos=lpos,
                angle_deg=round(rel_ang_deg, 4),
                length=round(length, 6),
                strength=round(sp.strength, 6),
                dynamics=sp.dynamics,
                torque_force=sp.torque_force,
                spring_force=sp.spring_force,
                damping_force=sp.damping_force,
            )
        )
    return bones_out, idx_map


@dataclass
class BipedCharacterStyle:
    """Reusable parametric appearance spec for ANY articulated 2D biped character."""

    species: str = "cat"  # "cat" | "mouse" | "humanoid"
    scale: float = 1.0
    body_rx: float = 0.22
    body_ry: float = 0.24
    head_rx: float = 0.175
    head_ry: float = 0.145
    fur_primary: RGBA = field(default_factory=lambda: rgba_u8(232, 146, 66))
    fur_shadow: RGBA = field(default_factory=lambda: rgba_u8(196, 106, 38))
    belly_color: RGBA = field(default_factory=lambda: rgba_u8(248, 232, 200))
    stripe_color: RGBA = field(default_factory=lambda: rgba_u8(168, 82, 28))
    ear_inner: RGBA = field(default_factory=lambda: rgba_u8(236, 174, 154))
    nose_color: RGBA = field(default_factory=lambda: rgba_u8(224, 126, 120))
    iris_color: RGBA = field(default_factory=lambda: rgba_u8(228, 168, 44))
    ink_color: RGBA = field(default_factory=lambda: rgba_u8(42, 26, 18))
    accent_color: RGBA = field(default_factory=lambda: rgba_u8(164, 42, 42))  # Bandana or cloak
    accent_shadow: RGBA = field(default_factory=lambda: rgba_u8(116, 26, 26))
    medal_color: RGBA = field(default_factory=lambda: rgba_u8(226, 178, 64))
    has_scar: bool = False
    has_tabby_stripes: bool = False
    has_bandana: bool = False
    has_ranger_cloak: bool = False
    has_ranger_hat: bool = False
    has_rapier: bool = False
    has_ear_notch: bool = False
    tail_color: Optional[RGBA] = None
    tail_length_scale: float = 1.0
    slit_pupil: bool = False
    line_width: float = 0.0048


@dataclass
class QuadrupedCharacterStyle:
    """Reusable parametric appearance spec for ANY articulated 2D quadruped character (Doberman, wolf, etc.)."""

    scale: float = 1.0
    coat_primary: RGBA = field(default_factory=lambda: rgba_u8(54, 60, 70))
    coat_highlight: RGBA = field(default_factory=lambda: rgba_u8(78, 86, 100))
    tan_marking: RGBA = field(default_factory=lambda: rgba_u8(198, 120, 62))
    tan_shadow: RGBA = field(default_factory=lambda: rgba_u8(158, 88, 40))
    collar_color: RGBA = field(default_factory=lambda: rgba_u8(118, 66, 40))
    medal_color: RGBA = field(default_factory=lambda: rgba_u8(226, 182, 70))
    iris_color: RGBA = field(default_factory=lambda: rgba_u8(198, 134, 48))
    ink_color: RGBA = field(default_factory=lambda: rgba_u8(34, 24, 20))
    line_width: float = 0.0046


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _register_vector_manifest(
    project_root: Path,
    asset_dir: Path,
    asset_id: str,
    moho_path: Path,
    rig_profile: str,
    archetype: str,
    bounds_m: Tuple[float, float, float],
    bone_names: Sequence[str],
    commercial_use: bool = True,
) -> Dict[str, Any]:
    rel_path = moho_path.relative_to(project_root).as_posix()
    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "character",
        "version": "1.0.0",
        "uri": f"asset://characters/{asset_id}@1.0.0",
        "file_path": rel_path,
        "format": "moho",
        "content_sha256": _sha256_file(moho_path),
        "rig_profile": rig_profile,
        "archetype": archetype,
        "bounds_m": list(bounds_m),
        "capabilities": [
            "moho_rig_2d",
            "moho_native_vector",
            "moho_masked_eyes",
            "moho_bone_dynamics",
            "viseme_mouth_switch",
            "articulated_limbs",
        ],
        "dependencies": [],
        "anchors": {
            "head": {"bone": "head", "position": [0.0, 0.0, bounds_m[2] * 0.78]},
            "bones": {"names": list(bone_names)},
        },
        "tags": ["moho", "2d", "vector", rig_profile, archetype, asset_id],
        "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
        "provenance": {
            "source": "mc_autostudio_moho_vector_rig_templates",
            "author": "MC-AutoStudio",
            "evidence_uri": f"local://{rel_path}",
        },
    }
    AssetManifestModel.model_validate(manifest)
    reg_dir = project_root / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / f"{asset_id}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (asset_dir / "asset.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def build_articulated_biped_rig(
    asset_id: str,
    style: BipedCharacterStyle,
    *,
    project_root: Path = PROJECT_ROOT,
    save_to_registry: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Assemble a full 19–21 bone articulated Moho 14 native vector biped character (`BoneLayer`)."""
    s = float(style.scale)
    lw = style.line_width * max(0.75, min(1.25, s))
    brx, bry = style.body_rx * s, style.body_ry * s
    hrx, hry = style.head_rx * s, style.head_ry * s

    # Key anatomical Y heights (feet rest cleanly on y = 0.0!)
    hip_y = 0.16 * s
    torso_mid_y = hip_y + bry * 0.85
    neck_y = hip_y + bry * 1.72
    head_cy = neck_y + hry * 0.88
    sh_x = brx * 0.82
    sh_y = hip_y + bry * 1.48
    leg_x = brx * 0.42

    # 1. Define exact Frame-0 anatomical skeleton in world space
    tl = style.tail_length_scale * s
    bone_specs: List[WorldBoneSpec] = [
        WorldBoneSpec("root",        None,          (0.0, 0.0),                        (0.0, hip_y * 0.72)),
        WorldBoneSpec("pelvis",      "root",        (0.0, hip_y * 0.72),               (0.0, hip_y)),
        WorldBoneSpec("torso_lower", "pelvis",      (0.0, hip_y),                      (0.0, torso_mid_y)),
        WorldBoneSpec("torso_upper", "torso_lower", (0.0, torso_mid_y),                (0.0, neck_y)),
        WorldBoneSpec("neck",        "torso_upper", (0.0, neck_y),                     (0.0, neck_y + 0.045 * s)),
        WorldBoneSpec("head",        "neck",        (0.0, neck_y + 0.045 * s),         (0.0, head_cy + hry * 0.75)),
        WorldBoneSpec("ear_L",       "head",        (-hrx * 0.56, head_cy + hry * 0.68), (-hrx * 0.96, head_cy + hry * 1.38), dynamics=False),
        WorldBoneSpec("ear_R",       "head",        ( hrx * 0.56, head_cy + hry * 0.68), ( hrx * 0.96, head_cy + hry * 1.38), dynamics=False),
        WorldBoneSpec("arm_L",       "torso_upper", (-sh_x, sh_y),                     (-sh_x - 0.11 * s, sh_y - 0.12 * s)),
        WorldBoneSpec("forearm_L",   "arm_L",       (-sh_x - 0.11 * s, sh_y - 0.12 * s), (-sh_x - 0.15 * s, sh_y - 0.25 * s)),
        WorldBoneSpec("arm_R",       "torso_upper", ( sh_x, sh_y),                     ( sh_x + 0.11 * s, sh_y - 0.12 * s)),
        WorldBoneSpec("forearm_R",   "arm_R",       ( sh_x + 0.11 * s, sh_y - 0.12 * s), ( sh_x + 0.15 * s, sh_y - 0.25 * s)),
        WorldBoneSpec("leg_L",       "pelvis",      (-leg_x, hip_y),                   (-leg_x - 0.01 * s, hip_y * 0.48)),
        WorldBoneSpec("shin_L",      "leg_L",       (-leg_x - 0.01 * s, hip_y * 0.48), (-leg_x - 0.02 * s, 0.0)),
        WorldBoneSpec("leg_R",       "pelvis",      ( leg_x, hip_y),                   ( leg_x + 0.01 * s, hip_y * 0.48)),
        WorldBoneSpec("shin_R",      "leg_R",       ( leg_x + 0.01 * s, hip_y * 0.48), ( leg_x + 0.02 * s, 0.0)),
        WorldBoneSpec("tail_1",      "pelvis",      (-brx * 0.72, hip_y + 0.02 * s),   (-brx * 0.72 - 0.14 * tl, hip_y + 0.05 * tl)),
        WorldBoneSpec("tail_2",      "tail_1",      (-brx * 0.72 - 0.14 * tl, hip_y + 0.05 * tl), (-brx * 0.72 - 0.28 * tl, hip_y + 0.11 * tl)),
        WorldBoneSpec("tail_3",      "tail_2",      (-brx * 0.72 - 0.28 * tl, hip_y + 0.11 * tl), (-brx * 0.72 - 0.40 * tl, hip_y + 0.20 * tl)),
    ]
    if style.has_ranger_cloak:
        bone_specs.extend([
            WorldBoneSpec("cloak_1", "torso_upper", (-brx * 0.25, neck_y - 0.01 * s), (-brx * 0.88, hip_y + 0.06 * s), dynamics=True, spring_force=2.4, damping_force=1.3),
            WorldBoneSpec("cloak_2", "cloak_1",     (-brx * 0.88, hip_y + 0.06 * s),  (-brx * 1.25, hip_y - 0.06 * s), dynamics=True, spring_force=2.0, damping_force=1.1),
        ])

    bones, b_idx = compile_world_bones_to_moho(bone_specs)
    layers: List[Dict[str, Any]] = []

    def _add_seamless_chain_limb(
        layer_name: str,
        chain_bones: Sequence[str],
        radii: Sequence[float],
        fill_col: RGBA,
        stripe_col: Optional[RGBA] = None,
    ) -> None:
        """Build ONE continuous Point-Bound Bezier mesh across a multi-bone limb/tail (ZERO joint seams!)."""
        pts_left: List[Tuple[float, float]] = []
        pts_right: List[Tuple[float, float]] = []
        parents_left: List[int] = []
        parents_right: List[int] = []
        nodes: List[Tuple[Tuple[float, float], float, int]] = []
        for idx_c, bn in enumerate(chain_bones):
            sp = next(x for x in bone_specs if x.name == bn)
            bi = b_idx[bn]
            if idx_c == 0:
                nodes.append((sp.head, radii[0], bi))
            nodes.append((sp.tail, radii[min(idx_c + 1, len(radii) - 1)], bi))

        for i_n, ((nx0, ny0), rad, bi) in enumerate(nodes):
            if i_n == 0:
                tx, ty = nodes[1][0][0] - nx0, nodes[1][0][1] - ny0
            elif i_n == len(nodes) - 1:
                tx, ty = nx0 - nodes[i_n - 1][0][0], ny0 - nodes[i_n - 1][0][1]
            else:
                tx, ty = nodes[i_n + 1][0][0] - nodes[i_n - 1][0][0], nodes[i_n + 1][0][1] - nodes[i_n - 1][0][1]
            ln = max(1e-5, math.hypot(tx, ty))
            px, py = -ty / ln, tx / ln
            pts_left.append((nx0 + px * rad, ny0 + py * rad))
            pts_right.append((nx0 - px * rad, ny0 - py * rad))
            parents_left.append(bi)
            parents_right.append(bi)

        # Rounded tip cap at end of chain
        end_xy, end_r, end_bi = nodes[-1]
        prev_xy = nodes[-2][0]
        ux, uy = end_xy[0] - prev_xy[0], end_xy[1] - prev_xy[1]
        ul = max(1e-5, math.hypot(ux, uy))
        tip_pt = (end_xy[0] + (ux / ul) * end_r * 0.9, end_xy[1] + (uy / ul) * end_r * 0.9)

        poly_pts = pts_left + [tip_pt] + list(reversed(pts_right))
        poly_parents = parents_left + [end_bi] + list(reversed(parents_right))

        mb = VectorMeshBuilder()
        mb.add_polygon(
            poly_pts,
            fill_rgba=fill_col,
            line_rgba=style.ink_color,
            line_width=lw,
            smoothness=0.36,
            point_parents=poly_parents,
        )
        if stripe_col is not None:
            for k in range(len(nodes) - 1):
                a, b = nodes[k], nodes[k + 1]
                mx, my = (a[0][0] + b[0][0]) * 0.5, (a[0][1] + b[0][1]) * 0.5
                dx, dy = b[0][0] - a[0][0], b[0][1] - a[0][1]
                dl = max(1e-5, math.hypot(dx, dy))
                nx, ny = -dy / dl, dx / dl
                sr = (a[1] + b[1]) * 0.42
                mb.add_stroke(
                    [(mx - nx * sr, my - ny * sr), (mx + nx * sr, my + ny * sr)],
                    line_rgba=stripe_col,
                    line_width=lw * 1.45,
                    parent_bone=b[2],
                )
        layers.append(mb.build(layer_name, parent_bone=-1))

    # 1b. Ground Contact Shadow under paws (roots the character onto the sunlit oak floor!)
    m_sh = VectorMeshBuilder()
    m_sh.add_ellipse(0.0, 0.006 * s, brx * 1.05, 0.042 * s, n=12, fill_rgba=(0.24, 0.14, 0.07, 0.24), line_rgba=None)
    layers.append(m_sh.build("Ground_Shadow", parent_bone=b_idx["root"]))

    # 2. Flowing Ranger Cloak Back (for Mouse Knight)
    if style.has_ranger_cloak:
        m_c1 = VectorMeshBuilder()
        m_c1.add_polygon(
            [
                (-brx * 0.45, neck_y + 0.01 * s), (brx * 0.45, neck_y + 0.01 * s),
                (brx * 0.92, hip_y + 0.03 * s), (-brx * 1.15, hip_y - 0.02 * s),
            ],
            fill_rgba=style.accent_shadow, line_rgba=style.ink_color, line_width=lw, smoothness=0.32,
        )
        layers.append(m_c1.build("Cloak_Back", parent_bone=b_idx["cloak_1"]))
        m_c2 = VectorMeshBuilder()
        m_c2.add_polygon(
            [
                (-brx * 0.65, hip_y + 0.12 * s), (-brx * 1.28, hip_y + 0.03 * s),
                (-brx * 1.38, hip_y - 0.09 * s), (-brx * 0.85, hip_y - 0.04 * s),
            ],
            fill_rgba=style.accent_color, line_rgba=style.ink_color, line_width=lw, smoothness=0.25,
        )
        layers.append(m_c2.build("Cloak_Hem", parent_bone=b_idx["cloak_2"]))

    # 3. Seamless Point-Bound 3-Segment Articulated Tail (ZERO joint lines!)
    t_col = style.tail_color or style.fur_primary
    t_r = (0.044 if style.species == "cat" else 0.018) * s
    _add_seamless_chain_limb(
        "Tail_Seamless",
        ("tail_1", "tail_2", "tail_3"),
        (t_r, t_r * 0.96, t_r * 0.88, t_r * 0.72),
        t_col,
        stripe_col=style.stripe_color if style.has_tabby_stripes else None,
    )

    # 4. Seamless Point-Bound Articulated Legs + Rounded Paws
    leg_r = (0.056 if style.species == "cat" else 0.036) * s
    for side in ("L", "R"):
        _add_seamless_chain_limb(
            f"LegChain_{side}",
            (f"leg_{side}", f"shin_{side}"),
            (leg_r, leg_r * 0.85, leg_r * 0.72),
            style.fur_shadow if side == "L" else style.fur_primary,
        )
        sp_l = next(x for x in bone_specs if x.name == f"shin_{side}")
        mpaw = VectorMeshBuilder()
        paw_dx = -0.014 * s if side == "L" else 0.014 * s
        px_c = sp_l.tail[0] + paw_dx
        mpaw.add_ellipse(px_c, 0.015 * s, leg_r * 1.02, 0.020 * s, n=10, fill_rgba=style.belly_color, line_rgba=style.ink_color, line_width=lw)
        mpaw.add_stroke([(px_c - leg_r * 0.32, 0.002 * s), (px_c - leg_r * 0.28, 0.016 * s)], line_rgba=style.ink_color, line_width=lw * 0.7)
        mpaw.add_stroke([(px_c + leg_r * 0.32, 0.002 * s), (px_c + leg_r * 0.28, 0.016 * s)], line_rgba=style.ink_color, line_width=lw * 0.7)
        layers.append(mpaw.build(f"Paw_{side}", parent_bone=b_idx[f"shin_{side}"]))

    # 5. Seamless Back Arm (Left) + Paw
    arm_r = (0.048 if style.species == "cat" else 0.028) * s
    _add_seamless_chain_limb(
        "ArmChain_L",
        ("arm_L", "forearm_L"),
        (arm_r, arm_r * 0.86, arm_r * 0.76),
        style.fur_primary,
        stripe_col=style.stripe_color if style.has_tabby_stripes else None,
    )
    sp_fl = next(x for x in bone_specs if x.name == "forearm_L")
    mhl = VectorMeshBuilder()
    mhl.add_ellipse(sp_fl.tail[0], sp_fl.tail[1] - 0.010 * s, arm_r * 0.95, arm_r * 0.85, n=10, fill_rgba=style.belly_color, line_rgba=style.ink_color, line_width=lw)
    layers.append(mhl.build("Hand_L", parent_bone=b_idx["forearm_L"]))

    # 6. Torso (Pear-shaped cel-shaded body + shadow crescent + warm cream belly + stripes + bandana/medal or satchel!)
    m_body = VectorMeshBuilder()
    body_cy = hip_y + bry * 0.88
    # Organic pear torso silhouette
    torso_pts = [
        (0.0, body_cy + bry * 0.98),
        (brx * 0.68, body_cy + bry * 0.82),
        (brx * 1.02, body_cy + bry * 0.12),
        (brx * 0.98, body_cy - bry * 0.62),
        (brx * 0.56, body_cy - bry * 0.98),
        (0.0, body_cy - bry * 1.04),
        (-brx * 0.56, body_cy - bry * 0.98),
        (-brx * 0.98, body_cy - bry * 0.62),
        (-brx * 1.02, body_cy + bry * 0.12),
        (-brx * 0.68, body_cy + bry * 0.82),
    ]
    m_body.add_polygon(torso_pts, fill_rgba=style.fur_primary, line_rgba=style.ink_color, line_width=lw, smoothness=0.35, shape_name="TorsoBase")
    # Cel shadow crescent along left/bottom edge
    m_body.add_polygon(
        [
            (-brx * 0.62, body_cy + bry * 0.68), (-brx * 0.94, body_cy + bry * 0.08),
            (-brx * 0.90, body_cy - bry * 0.58), (-brx * 0.45, body_cy - bry * 0.94),
            (brx * 0.15, body_cy - bry * 0.96), (-brx * 0.35, body_cy - bry * 0.64),
            (-brx * 0.60, body_cy - bry * 0.05),
        ],
        fill_rgba=style.fur_shadow, line_rgba=None, smoothness=0.35, shape_name="TorsoShadow",
    )
    # Large soft cream belly patch
    m_body.add_ellipse(0.0, body_cy - bry * 0.14, brx * 0.64, bry * 0.74, n=12, fill_rgba=style.belly_color, line_rgba=None, shape_name="Belly")
    if style.has_tabby_stripes:
        for sy_off in (0.35, 0.02, -0.32):
            y_st = body_cy + bry * sy_off
            m_body.add_stroke([(-brx * 0.96, y_st), (-brx * 0.68, y_st - 0.015 * s)], line_rgba=style.stripe_color, line_width=lw * 1.25)
            m_body.add_stroke([(brx * 0.96, y_st), (brx * 0.68, y_st - 0.015 * s)], line_rgba=style.stripe_color, line_width=lw * 1.25)
    # Re-stroke crisp outer ink border on top of belly/stripes
    m_body.add_polygon(torso_pts, fill_rgba=None, line_rgba=style.ink_color, line_width=lw, smoothness=0.35, shape_name="TorsoInk")

    if style.has_bandana:
        # Crimson adventurer bandana + hanging brass medal (Fat Orange Cat signature!)
        m_body.add_polygon(
            [(-brx * 0.68, neck_y + 0.02 * s), (brx * 0.68, neck_y + 0.02 * s), (brx * 0.52, neck_y - 0.08 * s), (0.0, neck_y - 0.14 * s), (-brx * 0.52, neck_y - 0.08 * s)],
            fill_rgba=style.accent_color, line_rgba=style.ink_color, line_width=lw, smoothness=0.28, shape_name="Bandana",
        )
        m_body.add_ellipse(0.0, neck_y - 0.16 * s, 0.036 * s, 0.036 * s, n=12, fill_rgba=style.medal_color, line_rgba=style.ink_color, line_width=lw * 0.85, shape_name="BrassMedal")
    elif style.has_ranger_cloak:
        # Forest-green shoulder cape cowl + brass clasp + leather belt/satchel strap (Mouse Knight signature!)
        m_body.add_polygon(
            [(-brx * 0.95, neck_y + 0.01 * s), (brx * 0.95, neck_y + 0.01 * s), (brx * 0.82, neck_y - 0.10 * s), (0.0, neck_y - 0.13 * s), (-brx * 0.82, neck_y - 0.10 * s)],
            fill_rgba=style.accent_color, line_rgba=style.ink_color, line_width=lw, smoothness=0.28, shape_name="CloakCollar",
        )
        m_body.add_ellipse(0.0, neck_y - 0.09 * s, 0.032 * s, 0.032 * s, n=10, fill_rgba=style.medal_color, line_rgba=style.ink_color, line_width=lw * 0.8, shape_name="Brooch")
        m_body.add_stroke([(-brx * 0.88, body_cy - bry * 0.28), (brx * 0.88, body_cy - bry * 0.28)], line_rgba=rgba_u8(102, 62, 34), line_width=lw * 2.2, taper_ends=False)
    layers.append(m_body.build("Torso", parent_bone=b_idx["torso_upper"]))

    # 7. Independent Articulated Ears (`Ear_L`, `Ear_R` — can flatten into 飞机耳!)
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        me = VectorMeshBuilder()
        bx = sgn * hrx * 0.56
        by = head_cy + hry * 0.62
        if style.species == "mouse":
            # Large round expressive mouse ears
            er = hrx * 0.54
            ecx, ecy = bx + sgn * er * 0.55, by + er * 0.52
            me.add_ellipse(ecx, ecy, er, er * 0.96, n=12, fill_rgba=style.fur_primary, line_rgba=style.ink_color, line_width=lw)
            me.add_ellipse(ecx - sgn * er * 0.08, ecy - er * 0.06, er * 0.68, er * 0.66, n=10, fill_rgba=style.ear_inner, line_rgba=None)
            if side == "R":
                # Iconic tiny gold-rimmed earring tucked neatly on Mouse Knight's right ear
                me.add_ellipse(ecx + er * 0.68, ecy - er * 0.28, 0.015 * s, 0.015 * s, n=10, fill_rgba=None, line_rgba=style.medal_color, line_width=lw * 0.9)
        else:
            # Pointed feline ears (with optional battle notch on right ear!)
            tip_x = bx + sgn * hrx * 0.42
            tip_y = by + hry * 0.92
            ear_pts = [(bx - sgn * hrx * 0.26, by - hry * 0.04), (tip_x, tip_y), (bx + sgn * hrx * 0.34, by + hry * 0.14)]
            me.add_polygon(ear_pts, fill_rgba=style.fur_primary, line_rgba=style.ink_color, line_width=lw, point_smoothness=[0.25, 0.06, 0.25])
            in_pts = [(bx - sgn * hrx * 0.14, by + hry * 0.06), (tip_x - sgn * hrx * 0.07, tip_y - hry * 0.20), (bx + sgn * hrx * 0.20, by + hry * 0.16)]
            me.add_polygon(in_pts, fill_rgba=style.ear_inner, line_rgba=None, point_smoothness=[0.2, 0.08, 0.2])
        layers.append(me.build(f"Ear_{side}", parent_bone=b_idx[f"ear_{side}"]))

    # 8. Sculpted Head Base + Cheek Fluff + Stripes + Scar + Muzzle + Nose + Whiskers
    m_head = VectorMeshBuilder()
    head_pts = [
        (0.0, head_cy + hry * 1.02),
        (hrx * 0.74, head_cy + hry * 0.82),
        (hrx * 1.06, head_cy + hry * 0.10),
        (hrx * 0.96, head_cy - hry * 0.60),
        (hrx * 0.48, head_cy - hry * 0.96),
        (0.0, head_cy - hry * 1.02),
        (-hrx * 0.48, head_cy - hry * 0.96),
        (-hrx * 0.96, head_cy - hry * 0.60),
        (-hrx * 1.06, head_cy + hry * 0.10),
        (-hrx * 0.74, head_cy + hry * 0.82),
    ]
    m_head.add_polygon(head_pts, fill_rgba=style.fur_primary, line_rgba=style.ink_color, line_width=lw, smoothness=0.36, shape_name="HeadBase")
    # Warm cel underside shadow on jaw
    m_head.add_ellipse(0.0, head_cy - hry * 0.56, hrx * 0.78, hry * 0.40, n=12, fill_rgba=style.fur_shadow, line_rgba=None)
    # Soft cream muzzle / lower cheeks
    m_head.add_ellipse(-hrx * 0.24, head_cy - hry * 0.28, hrx * 0.34, hry * 0.30, n=10, fill_rgba=style.belly_color, line_rgba=None)
    m_head.add_ellipse( hrx * 0.24, head_cy - hry * 0.28, hrx * 0.34, hry * 0.30, n=10, fill_rgba=style.belly_color, line_rgba=None)
    if style.has_tabby_stripes:
        # Forehead "M" tabby markings + cheek stripes
        for fx in (-0.20, 0.0, 0.20):
            m_head.add_stroke([(hrx * fx, head_cy + hry * 0.94), (hrx * fx * 0.82, head_cy + hry * 0.52)], line_rgba=style.stripe_color, line_width=lw * 1.2)
        for sgn in (-1.0, 1.0):
            m_head.add_stroke([(sgn * hrx * 0.98, head_cy - hry * 0.05), (sgn * hrx * 0.68, head_cy - hry * 0.12)], line_rgba=style.stripe_color, line_width=lw * 1.1)
            m_head.add_stroke([(sgn * hrx * 0.96, head_cy - hry * 0.26), (sgn * hrx * 0.68, head_cy - hry * 0.30)], line_rgba=style.stripe_color, line_width=lw * 1.1)
    if style.has_scar:
        # Iconic vertical battle scar under left eye (viewer's right)!
        m_head.add_stroke(
            [(hrx * 0.32, head_cy - hry * 0.02), (hrx * 0.40, head_cy - hry * 0.28), (hrx * 0.45, head_cy - hry * 0.52)],
            line_rgba=rgba_u8(152, 54, 46), line_width=lw * 1.25, taper_ends=True,
        )
        m_head.add_stroke([(hrx * 0.31, head_cy - hry * 0.24), (hrx * 0.45, head_cy - hry * 0.20)], line_rgba=rgba_u8(152, 54, 46), line_width=lw * 0.75)
    # Cute button / feline triangle nose
    m_head.add_polygon(
        [(-0.024 * s, head_cy - hry * 0.12), (0.024 * s, head_cy - hry * 0.12), (0.0, head_cy - hry * 0.26)],
        fill_rgba=style.nose_color, line_rgba=style.ink_color, line_width=lw * 0.75, smoothness=0.22,
    )
    # Tapered anime whiskers
    for sgn in (-1.0, 1.0):
        m_head.add_stroke([(sgn * hrx * 0.44, head_cy - hry * 0.24), (sgn * hrx * 1.24, head_cy - hry * 0.18)], line_rgba=style.ink_color, line_width=lw * 0.55)
        m_head.add_stroke([(sgn * hrx * 0.44, head_cy - hry * 0.34), (sgn * hrx * 1.20, head_cy - hry * 0.38)], line_rgba=style.ink_color, line_width=lw * 0.55)
    # Crisp outer head ink border
    m_head.add_polygon(head_pts, fill_rgba=None, line_rgba=style.ink_color, line_width=lw, smoothness=0.36, shape_name="HeadInk")
    layers.append(m_head.build("Head_Base", parent_bone=b_idx["head"]))

    # 9. Universal Masked Eyes (`Eye_L`, `Eye_R`) + Independent Eyebrows (`Brow_L`, `Brow_R`) + 8-State `Mouth_Switch`!
    eye_dx = hrx * 0.36
    eye_y = head_cy + hry * 0.14
    eye_rx = hrx * (0.24 if style.species == "mouse" else 0.21)
    eye_ry = hry * (0.27 if style.species == "mouse" else 0.22)
    layers.append(
        build_masked_eye_rig(
            "Eye_L", cx=-eye_dx, cy=eye_y, rx=eye_rx, ry=eye_ry,
            iris_rgba=style.iris_color, eyelid_rgba=style.fur_primary, ink_rgba=style.ink_color,
            line_width=lw * 0.9, parent_bone=b_idx["head"], slit_pupil=style.slit_pupil,
        )
    )
    layers.append(
        build_masked_eye_rig(
            "Eye_R", cx=eye_dx, cy=eye_y, rx=eye_rx, ry=eye_ry,
            iris_rgba=style.iris_color, eyelid_rgba=style.fur_primary, ink_rgba=style.ink_color,
            line_width=lw * 0.9, parent_bone=b_idx["head"], slit_pupil=style.slit_pupil,
        )
    )
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        mb = VectorMeshBuilder()
        mb.add_stroke([(-eye_rx * 1.15, 0.0), (0.0, 0.010 * s), (eye_rx * 1.15, 0.0)], line_rgba=style.ink_color, line_width=lw * 1.35, taper_ends=True)
        layers.append(mb.build(f"Brow_{side}", parent_bone=b_idx["head"], translation=(sgn * eye_dx, eye_y + eye_ry * 1.48, 0.0)))

    layers.append(
        build_viseme_mouth_switch(
            "Mouth_Switch", cx=0.0, cy=head_cy - hry * 0.46, scale=s * 1.05,
            ink_rgba=style.ink_color, line_width=lw * 0.85, parent_bone=b_idx["head"],
            has_fangs=(style.species == "cat"),
        )
    )

    # 10. Optional Mouse Knight Green Feathered Ranger Hat & Brass Goggles (bound to head!)
    if style.has_ranger_hat:
        mh = VectorMeshBuilder()
        hy_b = head_cy + hry * 0.72
        # Colorful feather tucked behind brim
        mh.add_polygon(
            [(hrx * 0.25, hy_b + 0.04 * s), (hrx * 0.62, hy_b + 0.22 * s), (hrx * 0.48, hy_b + 0.24 * s), (hrx * 0.18, hy_b + 0.06 * s)],
            fill_rgba=rgba_u8(232, 136, 48), line_rgba=style.ink_color, line_width=lw * 0.85, smoothness=0.25,
        )
        # Green felt ranger hat crown & brim
        mh.add_polygon(
            [(-hrx * 0.65, hy_b), (-hrx * 0.34, hy_b + 0.16 * s), (hrx * 0.28, hy_b + 0.19 * s), (hrx * 0.65, hy_b)],
            fill_rgba=style.accent_color, line_rgba=style.ink_color, line_width=lw, smoothness=0.26,
        )
        mh.add_ellipse(0.0, hy_b, hrx * 0.76, 0.036 * s, n=12, fill_rgba=style.accent_shadow, line_rgba=style.ink_color, line_width=lw)
        # Brass adventurer goggles resting on hat brim!
        for gx in (-hrx * 0.25, hrx * 0.25):
            mh.add_ellipse(gx, hy_b + 0.028 * s, 0.036 * s, 0.032 * s, n=10, fill_rgba=rgba_u8(168, 214, 232), line_rgba=style.medal_color, line_width=lw * 1.4)
        layers.append(mh.build("Ranger_Hat", parent_bone=b_idx["head"]))

    # 11. Seamless Front Arm (Right) + Paw (+ optional steel rapier for Mouse Knight!)
    _add_seamless_chain_limb(
        "ArmChain_R",
        ("arm_R", "forearm_R"),
        (arm_r, arm_r * 0.86, arm_r * 0.76),
        style.fur_primary,
        stripe_col=style.stripe_color if style.has_tabby_stripes else None,
    )
    sp_fr = next(x for x in bone_specs if x.name == "forearm_R")
    mfr = VectorMeshBuilder()
    mfr.add_ellipse(sp_fr.tail[0], sp_fr.tail[1] - 0.010 * s, arm_r * 0.95, arm_r * 0.85, n=10, fill_rgba=style.belly_color, line_rgba=style.ink_color, line_width=lw)
    if style.has_rapier:
        hx, hy = sp_fr.tail[0], sp_fr.tail[1] - 0.01 * s
        mfr.add_ellipse(hx + 0.02 * s, hy + 0.01 * s, 0.026 * s, 0.020 * s, n=8, fill_rgba=rgba_u8(195, 204, 216), line_rgba=style.ink_color, line_width=lw * 0.85)
        mfr.add_polygon([(hx + 0.02 * s, hy + 0.016 * s), (hx + 0.30 * s, hy + 0.16 * s), (hx + 0.02 * s, hy - 0.004 * s)], fill_rgba=rgba_u8(226, 234, 244), line_rgba=style.ink_color, line_width=lw * 0.75, smoothness=0.04)
    layers.append(mfr.build("Hand_R", parent_bone=b_idx["forearm_R"]))

    rig_layer = make_bone_layer(f"Rig_{asset_id}", bones, layers, binding_mode=1)

    manifest: Optional[Dict[str, Any]] = None
    if save_to_registry:
        root = project_root.resolve()
        cdir = root / "assets" / "characters" / asset_id
        cdir.mkdir(parents=True, exist_ok=True)
        out_moho = cdir / f"{asset_id}.moho"
        save_moho_file(build_moho_document([rig_layer], width=1920, height=1080, fps=24.0, start_frame=1, end_frame=120), out_moho)
        manifest = _register_vector_manifest(
            root, cdir, asset_id, out_moho,
            rig_profile="moho_vector_biped_v1",
            archetype=f"vector_{style.species}_2d",
            bounds_m=(round(brx * 3.0, 2), 0.35, round((head_cy + hry * 1.4) * 1.1, 2)),
            bone_names=[sp.name for sp in bone_specs],
        )
    return rig_layer, manifest


def build_articulated_quadruped_rig(
    asset_id: str,
    style: QuadrupedCharacterStyle,
    *,
    project_root: Path = PROJECT_ROOT,
    save_to_registry: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Assemble a full 18-bone articulated Moho 14 native vector quadruped rig (e.g. Gentle Doberman)."""
    s = float(style.scale)
    lw = style.line_width * max(0.8, min(1.25, s))

    # Facing RIGHT (+X) in Frame-0 side-3/4 profile (feet resting cleanly on y = 0.0!)
    pelvis_xy = (-0.28 * s, 0.44 * s)
    mid_xy = (-0.02 * s, 0.47 * s)
    chest_xy = (0.24 * s, 0.50 * s)
    neck_top = (0.36 * s, 0.78 * s)
    head_tip = (0.58 * s, 0.76 * s)

    bone_specs: List[WorldBoneSpec] = [
        WorldBoneSpec("root",         None,          (0.0, 0.0),               (0.0, 0.25 * s)),
        WorldBoneSpec("pelvis",       "root",        pelvis_xy,                mid_xy),
        WorldBoneSpec("spine_mid",    "pelvis",      mid_xy,                   chest_xy),
        WorldBoneSpec("chest",        "spine_mid",   chest_xy,                 (0.30 * s, 0.58 * s)),
        WorldBoneSpec("neck",         "chest",       (0.26 * s, 0.54 * s),     neck_top),
        WorldBoneSpec("head",         "neck",        neck_top,                 head_tip),
        WorldBoneSpec("ear_L",        "head",        (0.34 * s, 0.86 * s),     (0.31 * s, 1.07 * s)),
        WorldBoneSpec("ear_R",        "head",        (0.41 * s, 0.86 * s),     (0.41 * s, 1.08 * s)),
        WorldBoneSpec("front_leg_L",  "chest",       (0.19 * s, 0.46 * s),     (0.18 * s, 0.22 * s)),
        WorldBoneSpec("front_shin_L", "front_leg_L", (0.18 * s, 0.22 * s),     (0.20 * s, 0.0)),
        WorldBoneSpec("front_leg_R",  "chest",       (0.27 * s, 0.46 * s),     (0.27 * s, 0.22 * s)),
        WorldBoneSpec("front_shin_R", "front_leg_R", (0.27 * s, 0.22 * s),     (0.29 * s, 0.0)),
        WorldBoneSpec("back_leg_L",   "pelvis",      (-0.32 * s, 0.44 * s),    (-0.38 * s, 0.22 * s)),
        WorldBoneSpec("back_shin_L",  "back_leg_L",  (-0.38 * s, 0.22 * s),    (-0.34 * s, 0.0)),
        WorldBoneSpec("back_leg_R",   "pelvis",      (-0.24 * s, 0.44 * s),    (-0.29 * s, 0.22 * s)),
        WorldBoneSpec("back_shin_R",  "back_leg_R",  (-0.29 * s, 0.22 * s),    (-0.25 * s, 0.0)),
        WorldBoneSpec("tail_1",       "pelvis",      (-0.36 * s, 0.48 * s),    (-0.46 * s, 0.56 * s)),
    ]
    bones, b_idx = compile_world_bones_to_moho(bone_specs)
    layers: List[Dict[str, Any]] = []

    # Ground contact shadow under Doberman's paws
    m_dsh = VectorMeshBuilder()
    m_dsh.add_ellipse(-0.02 * s, 0.006 * s, 0.44 * s, 0.046 * s, n=12, fill_rgba=(0.24, 0.14, 0.07, 0.24), line_rgba=None)
    layers.append(m_dsh.build("Ground_Shadow", parent_bone=b_idx["root"]))

    def _add_canine_leg(u_name: str, l_name: str, is_far: bool) -> None:
        su = next(x for x in bone_specs if x.name == u_name)
        sl = next(x for x in bone_specs if x.name == l_name)
        coat = rgba_u8(40, 45, 54) if is_far else style.coat_primary
        tan = style.tan_shadow if is_far else style.tan_marking
        bi_u, bi_l = b_idx[u_name], b_idx[l_name]
        p_top, p_mid, p_bot = su.head, su.tail, (sl.tail[0], sl.tail[1] + 0.020 * s)
        r0, r1, r2 = 0.056 * s, 0.034 * s, 0.024 * s
        leg_poly = [
            (p_top[0] - r0, p_top[1]), (p_mid[0] - r1, p_mid[1]), (p_bot[0] - r2, p_bot[1]),
            (p_bot[0] + r2, p_bot[1]), (p_mid[0] + r1, p_mid[1]), (p_top[0] + r0, p_top[1]),
        ]
        mleg = VectorMeshBuilder()
        mleg.add_polygon(leg_poly, fill_rgba=coat, line_rgba=style.ink_color, line_width=lw, smoothness=0.28, point_parents=[bi_u, bi_l, bi_l, bi_l, bi_l, bi_u])
        mleg.add_polygon(
            [(p_mid[0] - r1 * 0.92, p_mid[1]), (p_bot[0] - r2 * 0.94, p_bot[1]), (p_bot[0] + r2 * 0.94, p_bot[1]), (p_mid[0] + r1 * 0.92, p_mid[1])],
            fill_rgba=tan, line_rgba=None, smoothness=0.18, parent_bone=bi_l,
        )
        mleg.add_polygon(leg_poly, fill_rgba=None, line_rgba=style.ink_color, line_width=lw, smoothness=0.28, point_parents=[bi_u, bi_l, bi_l, bi_l, bi_l, bi_u])
        layers.append(mleg.build(f"LegChain_{u_name}", parent_bone=-1))
        mpaw = VectorMeshBuilder()
        mpaw.add_ellipse(sl.tail[0] + 0.022 * s, 0.022 * s, 0.042 * s, 0.024 * s, n=10, fill_rgba=tan, line_rgba=style.ink_color, line_width=lw)
        layers.append(mpaw.build(f"Paw_{l_name}", parent_bone=bi_l))

    # Far-side legs (behind torso)
    _add_canine_leg("back_leg_L", "back_shin_L", is_far=True)
    _add_canine_leg("front_leg_L", "front_shin_L", is_far=True)

    # Short bobbed Doberman tail (`tail_1` — happy subtle wag!)
    st = next(x for x in bone_specs if x.name == "tail_1")
    mt = VectorMeshBuilder()
    mt.add_capsule(st.head[0], st.head[1], st.tail[0], st.tail[1], 0.030 * s, 0.018 * s, fill_rgba=style.coat_primary, line_rgba=style.ink_color, line_width=lw)
    layers.append(mt.build("Tail", parent_bone=b_idx["tail_1"]))

    # Athletic sculpted Doberman torso (deep chest, tucked waist)
    m_torso = VectorMeshBuilder()
    t_pts = [
        (-0.38 * s, 0.48 * s), (-0.12 * s, 0.56 * s), (0.28 * s, 0.62 * s),
        (0.36 * s, 0.46 * s), (0.26 * s, 0.34 * s), (-0.04 * s, 0.38 * s),
        (-0.34 * s, 0.37 * s),
    ]
    m_torso.add_polygon(t_pts, fill_rgba=style.coat_primary, line_rgba=style.ink_color, line_width=lw, smoothness=0.35)
    # Warm rust-tan chest patch
    m_torso.add_ellipse(0.30 * s, 0.46 * s, 0.068 * s, 0.105 * s, n=10, fill_rgba=style.tan_marking, line_rgba=None)
    # Sleek dorsal specular sheen
    m_torso.add_stroke([(-0.28 * s, 0.51 * s), (0.04 * s, 0.56 * s), (0.24 * s, 0.58 * s)], line_rgba=style.coat_highlight, line_width=lw * 1.4)
    m_torso.add_polygon(t_pts, fill_rgba=None, line_rgba=style.ink_color, line_width=lw, smoothness=0.35)
    layers.append(m_torso.build("Torso", parent_bone=b_idx["spine_mid"]))

    # Near-side legs (in front of torso)
    _add_canine_leg("back_leg_R", "back_shin_R", is_far=False)
    _add_canine_leg("front_leg_R", "front_shin_R", is_far=False)

    # Tall noble neck + brown leather collar with gold tag & brass keys!
    m_neck = VectorMeshBuilder()
    m_neck.add_polygon(
        [(0.17 * s, 0.50 * s), (0.36 * s, 0.48 * s), (0.44 * s, 0.80 * s), (0.28 * s, 0.82 * s)],
        fill_rgba=style.coat_primary, line_rgba=style.ink_color, line_width=lw, smoothness=0.25,
    )
    # Leather collar band snugly wrapping neck-chest transition
    m_neck.add_polygon(
        [(0.19 * s, 0.57 * s), (0.39 * s, 0.54 * s), (0.42 * s, 0.62 * s), (0.22 * s, 0.65 * s)],
        fill_rgba=style.collar_color, line_rgba=style.ink_color, line_width=lw, smoothness=0.14,
    )
    # Gold tag + hanging brass keys
    m_neck.add_ellipse(0.41 * s, 0.52 * s, 0.026 * s, 0.030 * s, n=10, fill_rgba=style.medal_color, line_rgba=style.ink_color, line_width=lw * 0.75)
    m_neck.add_stroke([(0.37 * s, 0.55 * s), (0.35 * s, 0.47 * s)], line_rgba=style.medal_color, line_width=lw * 1.1, taper_ends=False)
    layers.append(m_neck.build("Neck_Collar", parent_bone=b_idx["neck"]))

    # Tall pointed upright Doberman ears (`ear_L`, `ear_R`)
    for ename, ex, w_sc in (("ear_L", 0.34 * s, 0.85), ("ear_R", 0.41 * s, 1.0)):
        me = VectorMeshBuilder()
        me.add_polygon(
            [(ex - 0.042 * s * w_sc, 0.85 * s), (ex + 0.005 * s, 1.08 * s), (ex + 0.042 * s * w_sc, 0.84 * s)],
            fill_rgba=style.coat_primary, line_rgba=style.ink_color, line_width=lw, point_smoothness=[0.18, 0.04, 0.18],
        )
        me.add_polygon(
            [(ex - 0.020 * s * w_sc, 0.87 * s), (ex + 0.003 * s, 1.01 * s), (ex + 0.020 * s * w_sc, 0.86 * s)],
            fill_rgba=style.tan_marking, line_rgba=None, point_smoothness=[0.15, 0.05, 0.15],
        )
        layers.append(me.build(f"Mesh_{ename}", parent_bone=b_idx[ename]))

    # Sculpted Doberman head (angular noble muzzle + rust-tan cheek/muzzle/eyebrow pip + black nose!)
    m_hd = VectorMeshBuilder()
    h_pts = [
        (0.28 * s, 0.86 * s), (0.43 * s, 0.88 * s), (0.50 * s, 0.82 * s),
        (0.64 * s, 0.78 * s), (0.64 * s, 0.72 * s), (0.48 * s, 0.70 * s),
        (0.32 * s, 0.72 * s),
    ]
    m_hd.add_polygon(h_pts, fill_rgba=style.coat_primary, line_rgba=style.ink_color, line_width=lw, smoothness=0.24)
    # Rust-tan muzzle & cheek blaze
    m_hd.add_polygon(
        [(0.45 * s, 0.79 * s), (0.62 * s, 0.77 * s), (0.62 * s, 0.72 * s), (0.44 * s, 0.71 * s)],
        fill_rgba=style.tan_marking, line_rgba=None, smoothness=0.25,
    )
    # Signature Doberman rust-tan eyebrow pip
    m_hd.add_ellipse(0.45 * s, 0.85 * s, 0.022 * s, 0.013 * s, n=8, fill_rgba=style.tan_marking, line_rgba=None)
    # Black canine nose tip
    m_hd.add_ellipse(0.635 * s, 0.768 * s, 0.024 * s, 0.020 * s, n=8, fill_rgba=style.ink_color, line_rgba=None)
    m_hd.add_polygon(h_pts, fill_rgba=None, line_rgba=style.ink_color, line_width=lw, smoothness=0.24)
    layers.append(m_hd.build("Head_Base", parent_bone=b_idx["head"]))

    # Masked Gentle Noble Eye + Brow + Mouth_Switch (mounted right on muzzle!)
    layers.append(
        build_masked_eye_rig(
            "Eye_R", cx=0.455 * s, cy=0.812 * s, rx=0.032 * s, ry=0.026 * s,
            iris_rgba=style.iris_color, eyelid_rgba=style.coat_primary, ink_rgba=style.ink_color,
            line_width=lw * 0.8, parent_bone=b_idx["head"], slit_pupil=False,
        )
    )
    mb = VectorMeshBuilder()
    mb.add_stroke([(-0.030 * s, 0.0), (0.0, 0.008 * s), (0.030 * s, 0.0)], line_rgba=style.tan_marking, line_width=lw * 1.35)
    layers.append(mb.build("Brow_R", parent_bone=b_idx["head"], translation=(0.455 * s, 0.852 * s, 0.0)))
    layers.append(
        build_viseme_mouth_switch(
            "Mouth_Switch", cx=0.545 * s, cy=0.728 * s, scale=s * 0.85,
            ink_rgba=style.ink_color, line_width=lw * 0.85, parent_bone=b_idx["head"],
            has_fangs=False, canine_profile=True,
        )
    )

    rig_layer = make_bone_layer(f"Rig_{asset_id}", bones, layers, binding_mode=1)

    manifest: Optional[Dict[str, Any]] = None
    if save_to_registry:
        root = project_root.resolve()
        cdir = root / "assets" / "characters" / asset_id
        cdir.mkdir(parents=True, exist_ok=True)
        out_moho = cdir / f"{asset_id}.moho"
        save_moho_file(build_moho_document([rig_layer], width=1920, height=1080, fps=24.0, start_frame=1, end_frame=120), out_moho)
        manifest = _register_vector_manifest(
            root, cdir, asset_id, out_moho,
            rig_profile="moho_vector_quadruped_v1",
            archetype="vector_doberman_2d",
            bounds_m=(round(1.10 * s, 2), 0.42, round(1.12 * s, 2)),
            bone_names=[sp.name for sp in bone_specs],
        )
    return rig_layer, manifest


# Reusable Character Presets matching the 3 reference boards (`E:\动漫资产\2D\_项目模板\角色\`)
def preset_fat_orange_cat_style(scale: float = 0.78) -> BipedCharacterStyle:
    return BipedCharacterStyle(
        species="cat",
        scale=scale,
        body_rx=0.25,
        body_ry=0.25,
        head_rx=0.185,
        head_ry=0.148,
        fur_primary=rgba_u8(232, 146, 62),
        fur_shadow=rgba_u8(194, 104, 34),
        belly_color=rgba_u8(248, 232, 198),
        stripe_color=rgba_u8(162, 76, 24),
        ear_inner=rgba_u8(234, 170, 146),
        nose_color=rgba_u8(218, 120, 112),
        iris_color=rgba_u8(234, 174, 42),
        accent_color=rgba_u8(166, 44, 44),
        accent_shadow=rgba_u8(116, 28, 28),
        has_scar=True,
        has_tabby_stripes=True,
        has_bandana=True,
        has_ear_notch=True,
        tail_length_scale=1.12,
        slit_pupil=True,
    )


def preset_mouse_knight_style(scale: float = 0.46) -> BipedCharacterStyle:
    return BipedCharacterStyle(
        species="mouse",
        scale=scale,
        body_rx=0.175,
        body_ry=0.215,
        head_rx=0.160,
        head_ry=0.135,
        fur_primary=rgba_u8(162, 130, 98),
        fur_shadow=rgba_u8(126, 96, 68),
        belly_color=rgba_u8(238, 220, 196),
        stripe_color=rgba_u8(108, 82, 58),
        ear_inner=rgba_u8(232, 172, 162),
        nose_color=rgba_u8(214, 118, 122),
        iris_color=rgba_u8(78, 52, 34),
        accent_color=rgba_u8(74, 108, 72),
        accent_shadow=rgba_u8(48, 74, 48),
        has_ranger_cloak=True,
        has_ranger_hat=True,
        has_rapier=True,
        tail_color=rgba_u8(224, 168, 158),
        tail_length_scale=1.28,
        slit_pupil=False,
    )


def preset_gentle_doberman_style(scale: float = 0.94) -> QuadrupedCharacterStyle:
    return QuadrupedCharacterStyle(scale=scale)
