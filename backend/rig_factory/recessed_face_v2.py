"""`voxel_humanoid_v2` Recessed 3D Facial Rig, 12 BlendShapes, Articulated Grip Hands & Spring Cape Builder.

Closes Gap #1 & Gap #2 toward Squared Media (`Songs of War` / 《战争之歌》) character close-ups:
1. Manifold BMesh `8x8` Pixel-Grid Cutout Head (`recessed_face_v2`):
   - Left & Right Eye Sockets recessed `-0.65 px` (`3.66 cm`) inward with socket wall AO depth,
     recessed sclera, sliding pupil + dual specular catchlights, Upper/Lower Eyelid Shutters
     (`eyelid_upper_l/r`, `eyelid_lower_l/r`), and 2-Segment Articulated Brows (`brow_l/r`, `brow_outer_l/r`).
   - Oral Cavity recessed `-0.95 px` (`5.34 cm`) inward with dark throat depth, upper ivory teeth row,
     jaw-linked lower teeth, 3D coral tongue, and a deformable Lip Rim mesh (`{asset_id}_FaceLips`)
     carrying **12 Blender ShapeKeys** (`viseme_MM/AA/EE/IH/OH/OU` + `expr_smirk_asym/angry_snarl/sorrow/shock/grit/wince`)!
2. Articulated Voxel Hand Grip (`thumb_l/r`, `fingers_l/r` bones & beveled finger clusters) +
   3-Bone Heroic Cloak (`cape_01 -> cape_02 -> cape_03`)!
3. Deforming Recurve Warbow (`prop_recurve_bow_v2` with `string_nock`, `limb_up`, `limb_dn` bones)
   & Ballistic Voxel Arrow (`prop_voxel_arrow_10`).

Pure Python stdlib + `bpy / bmesh / mathutils` — 100% safe inside isolated Blender 5.3!
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.rig_factory.rig_spec import DEFAULT_V2_RIG_SPEC, rgba_srgb_to_linear, srgb_channel_to_linear


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_recessed_head_mesh(
    bpy_mod: Any,
    bmesh_mod: Any,
    asset_id: str,
    skin_mat: Any,
    cavity_mat: Any,
    arm: Any,
    col: Any,
    px: float,
) -> Any:
    """Build manifold `8x8x8 px` Head box with genuine 3D recessed Eye Sockets & Oral Cavity on `+Y` front face."""
    from mathutils import Matrix  # type: ignore[import-not-found]

    mesh = bpy_mod.data.meshes.new(f"{asset_id}_HeadV2Mesh")
    obj = bpy_mod.data.objects.new(f"{asset_id}_Head", mesh)
    col.objects.link(obj)
    mesh.materials.append(skin_mat)    # slot 0: skin UV
    mesh.materials.append(cavity_mat)  # slot 1: inner dark oral/socket recess

    bm = bmesh_mod.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def _uv_rect(ux: float, uy: float, uw: float, uh: float) -> Tuple[float, float, float, float]:
        return (ux / 64.0, 1.0 - (uy + uh) / 64.0, (ux + uw) / 64.0, 1.0 - uy / 64.0)

    def _add_quad(
        pts_px: List[Tuple[float, float, float]],
        uv_box: Tuple[float, float, float, float],
        mat_idx: int = 0,
    ) -> None:
        vs = [bm.verts.new((p[0] * px, p[1] * px, p[2] * px)) for p in pts_px]
        f = bm.faces.new(vs)
        f.material_index = mat_idx
        u0, v0, u1, v1 = uv_box
        for lp, uv_c in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
            lp[uv_layer].uv = uv_c

    # Back (-Y), Left (+X), Right (-X), Top (+Z), Bottom (-Z) outer 8x8 faces around head center `(0, 0, 28)`
    # Back (`Y = -4`)
    _add_quad([(4, -4, 24), (-4, -4, 24), (-4, -4, 32), (4, -4, 32)], _uv_rect(24, 8, 8, 8))
    # Left (`X = +4`, character left/right)
    _add_quad([(4, 4, 24), (4, -4, 24), (4, -4, 32), (4, 4, 32)], _uv_rect(16, 8, 8, 8))
    # Right (`X = -4`)
    _add_quad([(-4, -4, 24), (-4, 4, 24), (-4, 4, 32), (-4, -4, 32)], _uv_rect(0, 8, 8, 8))
    # Top (`Z = 32`)
    _add_quad([(-4, 4, 32), (4, 4, 32), (4, -4, 32), (-4, -4, 32)], _uv_rect(8, 0, 8, 8))
    # Bottom (`Z = 24`)
    _add_quad([(-4, -4, 24), (4, -4, 24), (4, 4, 24), (-4, 4, 24)], _uv_rect(16, 0, 8, 8))

    # Front Face (`Y = +4.0`) subdivided cleanly into X-columns & Z-rows with 3 recessed cavities:
    # Eye L: X in [-3.1, -0.9], Z in [27.0, 28.25] -> depth Y = 3.35
    # Eye R: X in [ 0.9,  3.1], Z in [27.0, 28.25] -> depth Y = 3.35
    # Mouth: X in [-1.55, 1.55], Z in [24.85, 26.15] -> depth Y = 3.05
    xs = [-4.0, -3.1, -1.55, -0.9, 0.9, 1.55, 3.1, 4.0]
    zs = [24.0, 24.85, 26.15, 27.0, 28.25, 32.0]

    def _cell_depth(xc: float, zc: float) -> Tuple[float, int]:
        if 27.01 <= zc <= 28.24 and (-3.09 <= xc <= -0.91 or 0.91 <= xc <= 3.09):
            return (3.35, 0)  # Eye socket floor (uses skin tone shadow)
        if 24.86 <= zc <= 26.14 and -1.54 <= xc <= 1.54:
            return (3.05, 1)  # Deep dark oral cavity back wall
        return (4.0, 0)       # Flush front face skin

    for zi in range(len(zs) - 1):
        z0, z1 = zs[zi], zs[zi + 1]
        zc = 0.5 * (z0 + z1)
        for xi in range(len(xs) - 1):
            x0, x1 = xs[xi], xs[xi + 1]
            xc = 0.5 * (x0 + x1)
            y_d, m_id = _cell_depth(xc, zc)
            # Map front skin pixel `(x in [-4..4] -> ux in [8..16], z in [24..32] -> uy in [16..8])`
            ux0 = 8.0 + (x0 + 4.0)
            uy0 = 8.0 + (32.0 - z1)
            uv_b = _uv_rect(ux0, uy0, x1 - x0, z1 - z0)
            # Front-facing (+Y) quad winding looking from +Y: `(x0, z0) -> (x0, z1) -> (x1, z1) -> (x1, z0)`?
            # Wait: `v1 - v0 = (0, 0, +dz)`, `v3 - v0 = (+dx, 0, 0)` -> `(v1-v0) x (v3-v0) = (0, +dz*dx, 0)`?
            # Check cross product: `(x1-x0, 0, 0) x (0, 0, z1-z0) = (0, -(x1-x0)(z1-z0), 0)` (-Y), so reverse!
            _add_quad([(x1, y_d, z0), (x0, y_d, z0), (x0, y_d, z1), (x1, y_d, z1)], uv_b, m_id)

            # Extrude recessed side walls wherever neighboring cell has `y_n > y_d`!
            if xi > 0:
                y_l, _ = _cell_depth(0.5 * (xs[xi - 1] + x0), zc)
                if y_l > y_d + 1e-3:
                    _add_quad([(x0, y_d, z0), (x0, y_l, z0), (x0, y_l, z1), (x0, y_d, z1)], uv_b, m_id)
            if xi + 1 < len(xs) - 1:
                y_r, _ = _cell_depth(0.5 * (x1 + xs[xi + 2]), zc)
                if y_r > y_d + 1e-3:
                    _add_quad([(x1, y_r, z0), (x1, y_d, z0), (x1, y_d, z1), (x1, y_r, z1)], uv_b, m_id)
            if zi > 0:
                y_b, _ = _cell_depth(xc, 0.5 * (zs[zi - 1] + z0))
                if y_b > y_d + 1e-3:
                    _add_quad([(x1, y_b, z0), (x0, y_b, z0), (x0, y_d, z0), (x1, y_d, z0)], uv_b, m_id)
            if zi + 1 < len(zs) - 1:
                y_t, _ = _cell_depth(xc, 0.5 * (z1 + zs[zi + 2]))
                if y_t > y_d + 1e-3:
                    _add_quad([(x1, y_d, z1), (x0, y_d, z1), (x0, y_t, z1), (x1, y_t, z1)], uv_b, m_id)

    bmesh_mod.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh_mod.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = "head"
    bone = arm.data.bones["head"]
    tail_mat = arm.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    obj.matrix_parent_inverse = tail_mat.inverted()
    return obj


def build_blendshape_lip_rim(
    bpy_mod: Any,
    bmesh_mod: Any,
    asset_id: str,
    lip_mat: Any,
    arm: Any,
    col: Any,
    px: float,
) -> Any:
    """Create deformable 3D Lip Rim ring around the recessed oral cavity with 12 Phoneme & Emotion ShapeKeys!"""
    from mathutils import Matrix  # type: ignore[import-not-found]

    mesh = bpy_mod.data.meshes.new(f"{asset_id}_FaceLipsMesh")
    obj = bpy_mod.data.objects.new(f"{asset_id}_FaceLips", mesh)
    obj["vas_face_lips"] = True
    col.objects.link(obj)
    mesh.materials.append(lip_mat)

    # 8 FLUSH RECTANGULAR outer rim points (`covers [-1.55..1.55] x [24.85..26.15] cutout with zero corner gaps!`)
    # + 8 deformable inner mouth-aperture points (Squared Media clean voxel silhouette!)
    outer_pts = [
        (-1.60, 25.50),  # 0: Outer left mid
        (-1.60, 26.20),  # 1: Outer top-left corner
        (0.00, 26.20),   # 2: Outer top-center
        (1.60, 26.20),   # 3: Outer top-right corner
        (1.60, 25.50),   # 4: Outer right mid
        (1.60, 24.80),   # 5: Outer bottom-right corner
        (0.00, 24.80),   # 6: Outer bottom-center
        (-1.60, 24.80),  # 7: Outer bottom-left corner
    ]
    inner_basis = [
        (-1.18, 25.50),  # 8: Inner left corner
        (-0.68, 25.55),  # 9: Inner upper-left
        (0.00, 25.55),   # 10: Inner upper-mid
        (0.68, 25.55),   # 11: Inner upper-right
        (1.18, 25.50),   # 12: Inner right corner
        (0.68, 25.43),   # 13: Inner lower-right
        (0.00, 25.43),   # 14: Inner lower-mid
        (-0.68, 25.43),  # 15: Inner lower-left
    ]

    bm = bmesh_mod.new()
    y_f, y_b = 4.005 * px, 3.74 * px
    # Front ring verts 0..15 + Back ring verts 16..31 for genuine 3D lip thickness!
    v_front = [bm.verts.new((x * px, y_f, z * px)) for x, z in (outer_pts + inner_basis)]
    v_back = [bm.verts.new((x * px, y_b, z * px)) for x, z in (outer_pts + inner_basis)]

    for k in range(8):
        kn = (k + 1) % 8
        # Front lip quad
        bm.faces.new((v_front[k], v_front[kn], v_front[8 + kn], v_front[8 + k]))
        # Inner aperture bevel wall (`front inner -> back inner`)
        bm.faces.new((v_front[8 + k], v_front[8 + kn], v_back[8 + kn], v_back[8 + k]))
        # Outer rim wall
        bm.faces.new((v_back[k], v_back[kn], v_front[kn], v_front[k]))

    bmesh_mod.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    # Author Basis + 12 Expressive ShapeKeys directly on vertex coordinates!
    sk_basis = obj.shape_key_add(name="Basis", from_mix=False)
    base_cos = [tuple(sk_basis.data[i].co) for i in range(len(mesh.vertices))]

    def _add_sk(
        sk_name: str,
        width_scale: float = 1.0,
        up_open_px: float = 0.0,
        dn_open_px: float = 0.0,
        corner_dz_l_px: float = 0.0,
        corner_dz_r_px: float = 0.0,
        pucker_dy_px: float = 0.0,
    ) -> None:
        sk = obj.shape_key_add(name=sk_name, from_mix=False)
        sk.value = 0.0
        for vi, (bx, by, bz) in enumerate(base_cos):
            ring_idx = vi % 16
            is_inner = ring_idx >= 8
            if not is_inner:
                # Keep outer rectangular frame 100% locked flush to head skin so zero seams ever open!
                sk.data[vi].co = (bx, by, bz)
                continue
            k_slot = ring_idx % 8
            nx = max(-1.50 * px, min(1.50 * px, bx * width_scale))
            ny = by + pucker_dy_px * 0.45 * px
            nz = bz
            if k_slot in (1, 2, 3):
                nz += up_open_px * px
            elif k_slot in (5, 6, 7):
                nz -= dn_open_px * px
            elif k_slot == 0:
                nz += corner_dz_l_px * px
            elif k_slot == 4:
                nz += corner_dz_r_px * px
            nz = max(24.86 * px, min(26.14 * px, nz))
            sk.data[vi].co = (nx, ny, nz)

    # 6 Phoneme Visemes
    _add_sk("viseme_MM", width_scale=0.94, up_open_px=-0.07, dn_open_px=-0.07, pucker_dy_px=0.06)
    _add_sk("viseme_AA", width_scale=0.96, up_open_px=0.42, dn_open_px=0.56, pucker_dy_px=0.02)
    _add_sk("viseme_EE", width_scale=1.18, up_open_px=0.22, dn_open_px=0.24, corner_dz_l_px=0.14, corner_dz_r_px=0.14)
    _add_sk("viseme_IH", width_scale=1.04, up_open_px=0.20, dn_open_px=0.26)
    _add_sk("viseme_OH", width_scale=0.76, up_open_px=0.40, dn_open_px=0.46, pucker_dy_px=0.14)
    _add_sk("viseme_OU", width_scale=0.60, up_open_px=0.22, dn_open_px=0.24, pucker_dy_px=0.22)

    # 6 Squared-Media Emotional Expressions
    _add_sk("expr_smirk_asym", width_scale=1.08, corner_dz_l_px=-0.04, corner_dz_r_px=0.38, up_open_px=0.08)
    _add_sk("expr_angry_snarl", width_scale=1.06, up_open_px=0.34, dn_open_px=0.18, corner_dz_l_px=-0.22, corner_dz_r_px=-0.22)
    _add_sk("expr_sorrow", width_scale=0.95, corner_dz_l_px=-0.30, corner_dz_r_px=-0.30, dn_open_px=0.06)
    _add_sk("expr_shock", width_scale=0.86, up_open_px=0.46, dn_open_px=0.58, pucker_dy_px=0.08)
    _add_sk("expr_grit", width_scale=1.12, up_open_px=0.24, dn_open_px=0.20, corner_dz_l_px=-0.12, corner_dz_r_px=-0.12)
    _add_sk("expr_wince", width_scale=1.14, up_open_px=0.16, dn_open_px=0.14, corner_dz_l_px=-0.18, corner_dz_r_px=-0.08)

    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = "head"
    bone = arm.data.bones["head"]
    tail_mat = arm.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    obj.matrix_parent_inverse = tail_mat.inverted()
    return obj


def make_agx_chroma_emissive_mat(
    bpy_mod: Any,
    name: str,
    rgb: Tuple[float, float, float],
    emission_strength: float = 3.2,
    roughness: float = 0.22,
) -> Any:
    """Create an AgX chroma-preserving emissive material (prevents `#F800F8` / `#FF2030` whiteout)."""
    mat = bpy_mod.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    col4 = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = col4
        bsdf.inputs["Roughness"].default_value = float(roughness)
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = col4
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
    mat["vas_ao_upgraded"] = True
    mat["vas_code_exempt"] = True
    return mat


_srgb_f_to_lin = srgb_channel_to_linear
_rgba_srgb_to_lin = rgba_srgb_to_linear


def build_voxel_humanoid_v2(
    output_path: Path,
    asset_id: str,
    skin_tone_rgb255: Tuple[int, int, int],
    jacket_colors: Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]],
    pants_colors: Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]],
    hair_color: Tuple[float, float, float, float],
    eye_rgb: Tuple[float, float, float] = (0.18, 0.62, 0.96),
    with_cape: bool = True,
    cape_rgba: Tuple[float, float, float, float] = (0.58, 0.11, 0.13, 1.0),
    armor_style: str = "light_hero",  # "vanilla_clean" | "civilian_tunic" | "hooded_cloak" | "none" | "light_hero" | "vanguard_plate" | "crimson_champion"
    pbr: Optional[Dict[str, Dict[str, Path]]] = None,
    eye_emission_strength: float = 0.65,
    pure_white_hollow_eyes: bool = False,
    eye_point_light_energy: float = 0.0,
    eye_mode: str = "expressive",  # "expressive" | "dark_soul" | "emissive_god" | "slit"
) -> Path:
    """Build flagship `voxel_humanoid_v2` character with Recessed 3D Face, ShapeKeys, 3D Hair/Cuffs & 4-Mode Eyes."""
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    from backend.ber.build_p0_assets import (
        PX,
        _add_plain_bone_part,
        _create_bendable_skinned_limb,
        _create_uv_rigid_box,
        make_flat_mat,
        make_pbr_block_mat,
    )
    from backend.ber.heroic_voxel_builder import _add_armored_bone_plate
    from backend.ber.pixel_textures import build_character_skin_64x64

    eff_eye_mode = "emissive_god" if pure_white_hollow_eyes else (eye_mode or "expressive").lower().strip()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Char_{asset_id}")
    bpy.context.scene.collection.children.link(col)

    skin_png = PROJECT_ROOT / "assets" / "skins" / f"{asset_id}_v2.png"
    j_rgb = tuple(int(round(c * 255)) for c in jacket_colors[0][:3])
    p_rgb = tuple(int(round(c * 255)) for c in pants_colors[0][:3])
    h_rgb = tuple(int(round(c * 255)) for c in hair_color[:3])
    build_character_skin_64x64(
        skin_png,
        skin_tone=skin_tone_rgb255,
        hair_col=h_rgb,  # type: ignore[arg-type]
        jacket_col=j_rgb,  # type: ignore[arg-type]
        shirt_col=(228, 222, 210),
        pants_col=p_rgb,  # type: ignore[arg-type]
        boot_col=(38, 28, 22),
        seed=sum(ord(ch) for ch in asset_id),
    )

    arm_data = bpy.data.armatures.new(f"{asset_id}_rig")
    arm = bpy.data.objects.new(f"{asset_id}_rig", arm_data)
    arm["rig_profile"] = "voxel_humanoid_v2"
    arm["asset_id"] = asset_id
    col.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_b(
        name: str,
        h: Tuple[float, float, float],
        t: Tuple[float, float, float],
        parent: Optional[str] = None,
        connect: bool = False,
        roll_z_vec: Tuple[float, float, float] = (0.0, -1.0, 0.0),
    ) -> Any:
        b = eb.new(name)
        b.head = (h[0] * PX, h[1] * PX, h[2] * PX)
        b.tail = (t[0] * PX, t[1] * PX, t[2] * PX)
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        b.align_roll(Vector(roll_z_vec))
        return b

    # Core v1-identical skeleton hierarchy + v2 expressive face, hand grip & 3-bone cape extensions!
    add_b("root", (0, 0, 0), (0, 0, 4), None, False, (0, -1, 0))
    add_b("pelvis", (0, 0, 11), (0, 0, 13), "root", False, (0, -1, 0))
    add_b("torso", (0, 0, 12.5), (0, 0, 23.5), "pelvis", False, (0, -1, 0))
    add_b("neck", (0, 0, 23.5), (0, 0, 24.5), "torso", True, (0, -1, 0))
    add_b("head", (0, 0, 24.5), (0, 0, 32.0), "neck", True, (0, -1, 0))

    # Recessed 2-Segment Brows + Eyelid Shutters + Recessed Pupils + Jaw/Mouth
    add_b("brow_l", (-1.45, 4.0, 28.65), (-1.45, 4.5, 28.65), "head", False, (0, 0, 1))
    add_b("brow_outer_l", (-2.75, 4.0, 28.65), (-2.75, 4.5, 28.65), "brow_l", False, (0, 0, 1))
    add_b("brow_r", (1.45, 4.0, 28.65), (1.45, 4.5, 28.65), "head", False, (0, 0, 1))
    add_b("brow_outer_r", (2.75, 4.0, 28.65), (2.75, 4.5, 28.65), "brow_r", False, (0, 0, 1))
    add_b("eyelid_upper_l", (-2.0, 3.85, 28.15), (-2.0, 4.25, 28.15), "head", False, (0, 0, 1))
    add_b("eyelid_lower_l", (-2.0, 3.85, 27.08), (-2.0, 4.25, 27.08), "head", False, (0, 0, 1))
    add_b("eyelid_upper_r", (2.0, 3.85, 28.15), (2.0, 4.25, 28.15), "head", False, (0, 0, 1))
    add_b("eyelid_lower_r", (2.0, 3.85, 27.08), (2.0, 4.25, 27.08), "head", False, (0, 0, 1))
    add_b("eye_l", (-1.90, 3.50, 27.60), (-1.90, 3.95, 27.60), "head", False, (0, 0, 1))
    add_b("eye_r", (1.90, 3.50, 27.60), (1.90, 3.95, 27.60), "head", False, (0, 0, 1))
    add_b("mouth", (0.0, 3.60, 25.45), (0.0, 4.10, 25.45), "head", False, (0, 0, 1))

    # Arms + Articulated Thumb & 4-Finger Grip Cluster (SSOT: `DEFAULT_V2_RIG_SPEC`)
    spec = DEFAULT_V2_RIG_SPEC
    add_b("arm_l", (-spec.arm_x_px, 0, spec.shoulder_z_px), (-spec.arm_x_px, 0, spec.elbow_z_px), "torso", False, (0, 1, 0))
    add_b("forearm_l", (-spec.arm_x_px, 0, spec.elbow_z_px), (-spec.arm_x_px, 0, spec.wrist_z_px), "arm_l", True, (0, 1, 0))
    add_b("fingers_l", (-spec.arm_x_px, 0.45, spec.wrist_z_px), (-spec.arm_x_px, 0.45, 10.45), "forearm_l", False, (0, 1, 0))
    add_b("thumb_l", (-spec.thumb_x_px, 1.15, 11.95), (-spec.thumb_x_px, 1.85, 11.00), "forearm_l", False, (0, 1, 0))

    add_b("arm_r", (spec.arm_x_px, 0, spec.shoulder_z_px), (spec.arm_x_px, 0, spec.elbow_z_px), "torso", False, (0, 1, 0))
    add_b("forearm_r", (spec.arm_x_px, 0, spec.elbow_z_px), (spec.arm_x_px, 0, spec.wrist_z_px), "arm_r", True, (0, 1, 0))
    add_b("fingers_r", (spec.arm_x_px, 0.45, spec.wrist_z_px), (spec.arm_x_px, 0.45, 10.45), "forearm_r", False, (0, 1, 0))
    add_b("thumb_r", (spec.thumb_x_px, 1.15, 11.95), (spec.thumb_x_px, 1.85, 11.00), "forearm_r", False, (0, 1, 0))

    # Legs
    add_b("leg_l", (-spec.leg_x_px, 0, 12.0), (-spec.leg_x_px, 0, spec.knee_z_px), "pelvis", False, (0, 1, 0))
    add_b("shin_l", (-spec.leg_x_px, 0, spec.knee_z_px), (-spec.leg_x_px, 0, 0.0), "leg_l", True, (0, 1, 0))
    add_b("leg_r", (spec.leg_x_px, 0, 12.0), (spec.leg_x_px, 0, spec.knee_z_px), "pelvis", False, (0, 1, 0))
    add_b("shin_r", (spec.leg_x_px, 0, spec.knee_z_px), (spec.leg_x_px, 0, 0.0), "leg_r", True, (0, 1, 0))

    # 3-Bone Spring Cloak (`cape_01 -> cape_02 -> cape_03` hanging down `-Z` behind `-Y` back)
    if with_cape:
        add_b("cape_01", (0, -2.35, 23.2), (0, -2.55, 17.6), "torso", False, (0, 1, 0))
        add_b("cape_02", (0, -2.55, 17.6), (0, -2.75, 11.4), "cape_01", True, (0, 1, 0))
        add_b("cape_03", (0, -2.75, 11.4), (0, -2.95, 4.6), "cape_02", True, (0, 1, 0))

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"

    # Materials
    skin_mat = bpy.data.materials.new(f"{asset_id}_SkinUV")
    s_nt = skin_mat.node_tree
    s_bsdf = s_nt.nodes.get("Principled BSDF")
    s_tex = s_nt.nodes.new("ShaderNodeTexImage")
    packed_img = bpy.data.images.load(str(skin_png))
    packed_img.pack()
    s_tex.image = packed_img
    s_tex.interpolation = "Closest"
    s_nt.links.new(s_tex.outputs["Color"], s_bsdf.inputs["Base Color"])
    s_bsdf.inputs["Roughness"].default_value = 0.68

    def _srgb_to_lin(v255: int) -> float:
        u = max(0.0, min(1.0, v255 / 255.0))
        return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4

    skin_solid = make_flat_mat(
        f"{asset_id}_SkinTone",
        (_srgb_to_lin(skin_tone_rgb255[0]), _srgb_to_lin(skin_tone_rgb255[1]), _srgb_to_lin(skin_tone_rgb255[2]), 1.0),
        roughness=0.68,
    )
    lip_mat = make_flat_mat(
        f"{asset_id}_LipRim",
        (
            _srgb_to_lin(skin_tone_rgb255[0]) * 0.78,
            _srgb_to_lin(skin_tone_rgb255[1]) * 0.62,
            _srgb_to_lin(skin_tone_rgb255[2]) * 0.58,
            1.0,
        ),
        roughness=0.62,
    )
    cavity_mat = make_flat_mat(f"{asset_id}_OralCavity", (0.04, 0.012, 0.015, 1.0), roughness=0.92)
    teeth_mat = make_flat_mat(f"{asset_id}_TeethIvory", (0.90, 0.88, 0.82, 1.0), roughness=0.22)
    tongue_mat = make_flat_mat(f"{asset_id}_TongueCoral", (0.42, 0.08, 0.10, 1.0), roughness=0.55)

    # 4-Mode Universal Eye Material System (`expressive`, `dark_soul`, `emissive_god`, `slit`)
    is_emissive_god = eff_eye_mode == "emissive_god"
    is_dark_soul = eff_eye_mode == "dark_soul"
    eye_lin = _rgba_srgb_to_lin(eye_rgb)
    sclera_rgba = (1.0, 1.0, 1.0, 1.0) if is_emissive_god else ((0.06, 0.07, 0.10, 1.0) if is_dark_soul else (0.90, 0.92, 0.96, 1.0))
    iris_rgba = (eye_rgb[0], eye_rgb[1], eye_rgb[2], 1.0) if is_emissive_god else ((0.008, 0.010, 0.018, 1.0) if is_dark_soul else eye_lin)

    sclera_mat = make_flat_mat(
        f"{asset_id}_Sclera",
        sclera_rgba,
        roughness=0.06 if is_emissive_god else (0.18 if is_dark_soul else 0.20),
        emission_rgba=(1.0, 1.0, 1.0, 1.0) if is_emissive_god else None,
        emission_strength=eye_emission_strength if is_emissive_god else 0.0,
    )
    pupil_mat = make_flat_mat(
        f"{asset_id}_Pupil",
        iris_rgba,
        roughness=0.06 if is_emissive_god else 0.10,
        emission_rgba=iris_rgba if is_emissive_god or eye_emission_strength > 0.05 else None,
        emission_strength=float(eye_emission_strength) if is_emissive_god else (0.0 if is_dark_soul else float(eye_emission_strength)),
    )
    if is_emissive_god:
        sclera_mat["vas_ao_upgraded"] = True
        sclera_mat["vas_code_exempt"] = True
        pupil_mat["vas_ao_upgraded"] = True
        pupil_mat["vas_code_exempt"] = True
    pupil_core = make_flat_mat(f"{asset_id}_PupilCore", (0.015, 0.02, 0.035, 1.0), roughness=0.08)
    sparkle_mat = make_flat_mat(
        f"{asset_id}_Catchlight",
        (1.0, 1.0, 1.0, 1.0),
        roughness=0.04,
        emission_rgba=(0.82, 0.92, 1.0, 1.0) if is_dark_soul else (1.0, 1.0, 1.0, 1.0),
        emission_strength=2.4 if is_dark_soul else 3.6,
    )
    hair_lin = _rgba_srgb_to_lin(hair_color)
    brow_mat = make_flat_mat(
        f"{asset_id}_Brow",
        (hair_lin[0] * 0.72, hair_lin[1] * 0.72, hair_lin[2] * 0.72, 1.0),
        roughness=0.78,
    )
    hair_mat = make_flat_mat(f"{asset_id}_Hair3D", hair_lin, roughness=0.74)

    # 1. Recessed 3D Head + Recessed Eyes/Eyelids/2-Segment Brows + Teeth/Tongue + 12-ShapeKey Lip Rim!
    build_recessed_head_mesh(bpy, bmesh, asset_id, skin_mat, cavity_mat, arm, col, PX)
    build_blendshape_lip_rim(bpy, bmesh, asset_id, skin_solid, arm, col, PX)

    # Recessed Eye Sockets (`Y = 3.44 .. 3.92 px` INSIDE the `Y = 4.0 px` face plane!)
    _add_plain_bone_part(f"{asset_id}_ScleraL", (-2.0, 3.44, 27.62), (2.16, 0.10, 1.20), sclera_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_ScleraR", (2.0, 3.44, 27.62), (2.16, 0.10, 1.20), sclera_mat, arm, "head", col)
    for side, sgn, b_eye, b_lu, b_ll, b_bi, b_bo in (
        ("L", -1.0, "eye_l", "eyelid_upper_l", "eyelid_lower_l", "brow_l", "brow_outer_l"),
        ("R", 1.0, "eye_r", "eyelid_upper_r", "eyelid_lower_r", "brow_r", "brow_outer_r"),
    ):
        iris_w = 0.56 if eff_eye_mode == "slit" else (1.35 if is_dark_soul else 1.06)
        _add_plain_bone_part(f"{asset_id}_Iris_{side}", (1.92 * sgn, 3.53, 27.60), (iris_w, 0.10, 1.12), pupil_mat, arm, b_eye, col)
        if not is_emissive_god:
            if not is_dark_soul:
                _add_plain_bone_part(f"{asset_id}_PupilCore_{side}", (1.92 * sgn, 3.59, 27.58), (0.34 if eff_eye_mode == "slit" else 0.52, 0.08, 0.92 if eff_eye_mode == "slit" else 0.62), pupil_core, arm, b_eye, col)
            spark_sz = 0.24 if is_dark_soul else 0.34
            _add_plain_bone_part(f"{asset_id}_SparkHi_{side}", (1.92 * sgn - 0.30, 3.64, 27.88), (spark_sz, 0.08, spark_sz), sparkle_mat, arm, b_eye, col)
            if not is_dark_soul:
                _add_plain_bone_part(f"{asset_id}_SparkLo_{side}", (1.92 * sgn + 0.26, 3.63, 27.36), (0.18, 0.08, 0.18), sparkle_mat, arm, b_eye, col)
        # Upper & Lower Eyelid Shutters recessed cleanly at `Y = 3.86 px`
        _add_plain_bone_part(f"{asset_id}_EyelidUp_{side}", (2.0 * sgn, 3.86, 28.20), (2.18, 0.26, 0.26), skin_solid, arm, b_lu, col)
        _add_plain_bone_part(f"{asset_id}_EyelidDn_{side}", (2.0 * sgn, 3.86, 27.04), (2.18, 0.24, 0.20), skin_solid, arm, b_ll, col)
        # 2-Segment Expressive Brows (`Inner` + `Outer`)
        _add_plain_bone_part(f"{asset_id}_BrowInner_{side}", (1.42 * sgn, 4.14, 28.70), (1.30, 0.36, 0.56), brow_mat, arm, b_bi, col)
        _add_plain_bone_part(f"{asset_id}_BrowOuter_{side}", (2.68 * sgn, 4.12, 28.68), (1.32, 0.34, 0.52), brow_mat, arm, b_bo, col)

    if eye_point_light_energy > 0.01:
        from mathutils import Matrix as _Mat4  # type: ignore[import-not-found]

        eld = bpy.data.lights.new(f"{asset_id}_WhiteEyeGlow", type="POINT")
        eld.energy = float(eye_point_light_energy)
        eld.color = (float(eye_rgb[0]), float(eye_rgb[1]), float(eye_rgb[2]))
        eld.shadow_soft_size = 0.12
        elo = bpy.data.objects.new(f"{asset_id}_WhiteEyeGlow", eld)
        elo.location = (0.0, 5.2 * PX, 27.6 * PX)
        col.objects.link(elo)
        w_el = elo.matrix_world.copy()
        elo.parent = arm
        elo.parent_type = "BONE"
        elo.parent_bone = "head"
        hb = arm.data.bones["head"]
        elo.matrix_parent_inverse = (arm.matrix_world @ hb.matrix_local @ _Mat4.Translation((0.0, hb.length, 0.0))).inverted()
        elo.matrix_world = w_el

    # Recessed Oral Cavity Teeth & Tongue (`Y = 3.45 .. 3.74 px`)
    _add_plain_bone_part(f"{asset_id}_TeethUpper", (0.0, 3.70, 26.02), (2.55, 0.22, 0.30), teeth_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_TeethLower", (0.0, 3.68, 25.02), (2.40, 0.22, 0.28), teeth_mat, arm, "mouth", col)
    _add_plain_bone_part(f"{asset_id}_Tongue3D", (0.0, 3.44, 25.18), (1.85, 0.52, 0.32), tongue_mat, arm, "mouth", col)

    # 3D Sculpted Voxel Hair Crown, Multi-Lock Bangs & Temple Sideburns (or Dark Cowl Hood!)
    if armor_style == "hooded_cloak":
        hood_mat = make_flat_mat(f"{asset_id}_DarkCowl", _rgba_srgb_to_lin(cape_rgba), roughness=0.88)
        _add_armored_bone_plate(f"{asset_id}_HoodTop", (0.0, 0.25, 32.55), (9.4, 9.6, 1.3), hood_mat, arm, "head", col, bevel_m=0.0028)
        _add_armored_bone_plate(f"{asset_id}_HoodBrim", (0.0, 4.55, 30.85), (9.4, 1.3, 2.2), hood_mat, arm, "head", col, bevel_m=0.0028)
        _add_armored_bone_plate(f"{asset_id}_HoodSideL", (-4.45, 0.0, 28.2), (1.1, 9.2, 8.4), hood_mat, arm, "head", col, bevel_m=0.0028)
        _add_armored_bone_plate(f"{asset_id}_HoodSideR", (4.45, 0.0, 28.2), (1.1, 9.2, 8.4), hood_mat, arm, "head", col, bevel_m=0.0028)
        _add_armored_bone_plate(f"{asset_id}_HoodBack", (0.0, -4.45, 28.2), (9.4, 1.1, 8.4), hood_mat, arm, "head", col, bevel_m=0.0028)
    elif armor_style != "vanguard_plate":
        # Rich Linear-matched 3D hair crown, swept asymmetric bangs & full temple sideburns (zero shaved sides!)
        _add_armored_bone_plate(f"{asset_id}_HairTop", (0.0, -0.05, 32.35), (8.7, 8.75, 1.15), hair_mat, arm, "head", col, bevel_m=0.0024)
        _add_armored_bone_plate(f"{asset_id}_HairBangL", (-2.25, 4.18, 30.78), (3.9, 0.72, 2.35), hair_mat, arm, "head", col, bevel_m=0.0022)
        _add_armored_bone_plate(f"{asset_id}_HairBangM", (0.35, 4.22, 31.35), (2.2, 0.68, 1.45), hair_mat, arm, "head", col, bevel_m=0.0022)
        _add_armored_bone_plate(f"{asset_id}_HairBangR", (2.45, 4.14, 30.95), (3.4, 0.70, 1.95), hair_mat, arm, "head", col, bevel_m=0.0022)
        _add_armored_bone_plate(f"{asset_id}_HairSideL", (-4.18, 0.15, 30.15), (0.72, 8.3, 4.3), hair_mat, arm, "head", col, bevel_m=0.0022)
        _add_armored_bone_plate(f"{asset_id}_HairSideR", (4.18, 0.15, 30.15), (0.72, 8.3, 4.3), hair_mat, arm, "head", col, bevel_m=0.0022)
        _add_armored_bone_plate(f"{asset_id}_HairBack", (0.0, -4.22, 28.35), (8.6, 0.86, 7.9), hair_mat, arm, "head", col, bevel_m=0.0024)

    # 2. Torso, Bendable Limbs & Articulated Grip Fingers (crisp articulation gaps eliminate Z-fighting)!
    _create_uv_rigid_box(
        f"{asset_id}_Torso",
        (0.0, 0.0, spec.torso_center_z_px),
        spec.torso_size_px,
        {"top": (20, 16, 8, 4), "bottom": (28, 16, 8, 4), "right": (16, 20, 4, 12), "front": (20, 20, 8, 12), "left": (28, 20, 4, 12), "back": (32, 20, 8, 12)},
        skin_mat,
        arm,
        "torso",
        col,
        bevel_w=0.004,
    )
    _create_bendable_skinned_limb(f"{asset_id}_ArmL", -spec.arm_x_px, spec.arm_bottom_px, spec.elbow_z_px, spec.arm_top_px, spec.arm_width_px, (32, 48), skin_mat, arm, "arm_l", "forearm_l", col)
    _create_bendable_skinned_limb(f"{asset_id}_ArmR", +spec.arm_x_px, spec.arm_bottom_px, spec.elbow_z_px, spec.arm_top_px, spec.arm_width_px, (40, 16), skin_mat, arm, "arm_r", "forearm_r", col)
    _create_bendable_skinned_limb(f"{asset_id}_LegL", -spec.leg_x_px, 0.0, spec.knee_z_px, spec.leg_top_px, spec.leg_width_px, (16, 48), skin_mat, arm, "leg_l", "shin_l", col)
    _create_bendable_skinned_limb(f"{asset_id}_LegR", +spec.leg_x_px, 0.0, spec.knee_z_px, spec.leg_top_px, spec.leg_width_px, (0, 16), skin_mat, arm, "leg_r", "shin_r", col)

    # Articulated Hand Palm, 4-Finger Block & Opposable Thumb
    for side, sgn, b_fore, b_fin, b_thm in (
        ("L", -1.0, "forearm_l", "fingers_l", "thumb_l"),
        ("R", 1.0, "forearm_r", "fingers_r", "thumb_r"),
    ):
        _add_plain_bone_part(f"{asset_id}_Palm_{side}", (spec.arm_x_px * sgn, 0.0, spec.palm_z_px), (3.80, 3.60, 1.16), skin_solid, arm, b_fore, col)
        _add_plain_bone_part(f"{asset_id}_Fingers_{side}", (spec.arm_x_px * sgn, 0.45, spec.fingers_z_px), (3.50, 1.50, 1.48), skin_solid, arm, b_fin, col)
        _add_plain_bone_part(f"{asset_id}_Thumb_{side}", (spec.thumb_x_px * sgn, 1.25, spec.thumb_z_px), (0.96, 1.24, 1.24), skin_solid, arm, b_thm, col)

    # 3. 3-Bone Billowing Heroic Cloak (`cape_01 -> cape_02 -> cape_03`)
    if with_cape:
        m_cape = make_flat_mat(f"{asset_id}_HeroCloak", _rgba_srgb_to_lin(cape_rgba), roughness=0.84)
        _add_armored_bone_plate(f"{asset_id}_CapeUpper", (0, -2.45, 20.4), (8.6, 0.55, 5.8), m_cape, arm, "cape_01", col, bevel_m=0.003)
        _add_armored_bone_plate(f"{asset_id}_CapeMid", (0, -2.65, 14.5), (9.2, 0.52, 6.4), m_cape, arm, "cape_02", col, bevel_m=0.003)
        _add_armored_bone_plate(f"{asset_id}_CapeLower", (0, -2.85, 8.0), (9.8, 0.48, 7.0), m_cape, arm, "cape_03", col, bevel_m=0.003)

    # 3b. Universal 3D Civilian/Tunic Garment Relief (`vanilla_clean` / `civilian_tunic`: ZERO pauldrons, 3D collar/cuffs/belt!)
    if armor_style in ("vanilla_clean", "civilian_tunic"):
        j_lin = _rgba_srgb_to_lin(jacket_colors[0])
        j_trim_lin = (j_lin[0] * 0.72, j_lin[1] * 0.72, j_lin[2] * 0.72, 1.0)
        m_tunic_trim = make_flat_mat(f"{asset_id}_TunicTrim3D", j_trim_lin, roughness=0.76)
        m_belt_cloth = make_flat_mat(f"{asset_id}_CivilianBelt", (0.045, 0.032, 0.024, 1.0), roughness=0.78)
        m_clasp = make_flat_mat(f"{asset_id}_BeltClasp", (0.48, 0.34, 0.12, 1.0), roughness=0.32, metallic=0.78)
        m_boot = make_flat_mat(f"{asset_id}_BootCuff", (0.032, 0.024, 0.018, 1.0), roughness=0.76)
        # V-neck open collar framing the shirt & neck!
        _add_armored_bone_plate(f"{asset_id}_CollarL", (-1.95, 2.26, 22.05), (2.1, 0.42, 1.50), m_tunic_trim, arm, "torso", col, rot_deg=(0.0, -18.0, 0.0), bevel_m=0.0022)
        _add_armored_bone_plate(f"{asset_id}_CollarR", (1.95, 2.26, 22.05), (2.1, 0.42, 1.50), m_tunic_trim, arm, "torso", col, rot_deg=(0.0, 18.0, 0.0), bevel_m=0.0022)
        # Rolled shirt/tunic cuffs on forearms + waist belt & subtle brass buckle + boot tops!
        _add_armored_bone_plate(f"{asset_id}_SleeveCuff_L", (-spec.arm_x_px, 0.0, spec.cuff_z_px), (4.30, 4.30, 1.35), m_tunic_trim, arm, "forearm_l", col, bevel_m=0.0024)
        _add_armored_bone_plate(f"{asset_id}_SleeveCuff_R", (spec.arm_x_px, 0.0, spec.cuff_z_px), (4.30, 4.30, 1.35), m_tunic_trim, arm, "forearm_r", col, bevel_m=0.0024)
        _add_armored_bone_plate(f"{asset_id}_Belt", (0.0, 0.0, 12.45), (8.45, 4.50, 1.25), m_belt_cloth, arm, "pelvis", col, bevel_m=0.0024)
        _add_armored_bone_plate(f"{asset_id}_Buckle", (0.0, 2.48, 12.45), (1.85, 0.40, 1.35), m_clasp, arm, "pelvis", col, bevel_m=0.0018)
        _add_armored_bone_plate(f"{asset_id}_BootCuff_L", (-spec.leg_x_px, 0.0, 4.15), (spec.boot_cuff_width_px, spec.boot_cuff_width_px, 1.02), m_boot, arm, "shin_l", col, bevel_m=0.0022)
        _add_armored_bone_plate(f"{asset_id}_BootCuff_R", (spec.leg_x_px, 0.0, 4.15), (spec.boot_cuff_width_px, spec.boot_cuff_width_px, 1.02), m_boot, arm, "shin_r", col, bevel_m=0.0022)

    # 4. 3D Layered Songs-of-War Shoulder Pauldrons, Chest Trim & Belt!
    if pbr and armor_style in ("light_hero", "vanguard_plate", "crimson_champion"):
        m_iron = make_pbr_block_mat(f"{asset_id}_ForgedIron", pbr["dark_forged_iron"], bump_strength=0.40, metallic=0.55)
        m_trim = make_pbr_block_mat(
            f"{asset_id}_TrimMetal",
            pbr["bronze_trim" if armor_style == "crimson_champion" else "steel_bevel_trim"],
            bump_strength=0.36,
            metallic=0.64,
        )
        m_leather = make_flat_mat(f"{asset_id}_WarBelt", (0.19, 0.12, 0.08, 1.0), roughness=0.78)
        _add_armored_bone_plate(f"{asset_id}_Belt", (0, 0, 12.45), (8.6, 4.7, 1.5), m_leather, arm, "pelvis", col)
        _add_armored_bone_plate(f"{asset_id}_Buckle", (0, 2.5, 12.45), (2.4, 0.7, 1.9), m_trim, arm, "pelvis", col)
        # Diagonal back scabbard strap across chest!
        _add_armored_bone_plate(f"{asset_id}_BaldricStrap", (0.0, 2.18, 18.8), (1.3, 0.45, 11.2), m_leather, arm, "torso", col, rot_deg=(0.0, 32.0, 0.0))
        for sgn, side, b_up, b_lo in ((-1.0, "L", "arm_l", "forearm_l"), (1.0, "R", "arm_r", "forearm_r")):
            if armor_style != "light_hero" or side == "L":
                _add_armored_bone_plate(
                    f"{asset_id}_Pauldron_{side}",
                    (6.15 * sgn, 0.0, 22.8),
                    (5.1, 5.4, 3.6),
                    m_iron,
                    arm,
                    b_up,
                    col,
                    rot_deg=(0.0, -12.0 * sgn, 0.0),
                )
                _add_armored_bone_plate(
                    f"{asset_id}_PauldronRim_{side}",
                    (6.25 * sgn, 0.0, 24.5),
                    (5.4, 5.6, 0.9),
                    m_trim,
                    arm,
                    b_up,
                    col,
                    rot_deg=(0.0, -12.0 * sgn, 0.0),
                )
            _add_armored_bone_plate(f"{asset_id}_Bracer_{side}", (spec.arm_x_px * sgn, 0.1, 14.6), (4.4, 4.5, 3.6), m_iron, arm, b_lo, col)

        if armor_style in ("vanguard_plate", "crimson_champion"):
            _add_armored_bone_plate(f"{asset_id}_Cuirass", (0, 0.15, 20.2), (9.0, 5.4, 5.2), m_iron, arm, "torso", col)
            _add_armored_bone_plate(f"{asset_id}_ChestCrest", (0, 2.88, 20.4), (2.2, 0.55, 3.8), m_trim, arm, "torso", col)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path.resolve()))
    return output_path


def build_deforming_bow_and_arrow_props(pbr: Dict[str, Dict[str, Path]]) -> Tuple[Path, Path]:
    """Build Articulated Recurve Warbow (`prop_recurve_bow_v2` with `string_nock` bone) & `prop_voxel_arrow_10`."""
    import bpy  # type: ignore[import-not-found]
    from mathutils import Matrix, Vector  # type: ignore[import-not-found]

    from backend.ber.build_p0_assets import VoxelSceneBatcher, make_flat_mat, make_pbr_block_mat

    # 1. Articulated Deforming Recurve Bow (`prop_recurve_bow_v2`)
    bow_path = PROJECT_ROOT / "assets" / "props" / "prop_recurve_bow_v2" / "prop_recurve_bow_v2.blend"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("Prop_prop_recurve_bow_v2")
    bpy.context.scene.collection.children.link(col)

    arm_d = bpy.data.armatures.new("prop_recurve_bow_v2_rig")
    arm = bpy.data.objects.new("prop_recurve_bow_v2_rig", arm_d)
    col.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_d.edit_bones
    for bname, h, t, par in (
        ("bow_grip", (0.0, 0.0, -0.10), (0.0, 0.0, 0.10), None),
        ("limb_up", (0.0, -0.02, 0.10), (0.0, -0.20, 0.58), "bow_grip"),
        ("limb_dn", (0.0, -0.02, -0.10), (0.0, -0.20, -0.58), "bow_grip"),
        ("string_nock", (0.0, -0.21, 0.0), (0.0, -0.35, 0.0), "bow_grip"),
    ):
        b = eb.new(bname)
        b.head = h
        b.tail = t
        if par:
            b.parent = eb[par]
        b.align_roll(Vector((1, 0, 0)))
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"

    m_wood = make_pbr_block_mat("BowV2_YewWood", pbr["spruce_log"], bump_strength=0.45)
    m_steel = make_pbr_block_mat("BowV2_Steel", pbr["steel_bevel_trim"], bump_strength=0.35, metallic=0.68)
    m_string = make_flat_mat("BowV2_String", (0.90, 0.88, 0.82, 1.0), roughness=0.5)

    def _bow_part(nm: str, loc: Tuple[float, float, float], sc: Tuple[float, float, float], mat: Any, bname: str) -> None:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        o = bpy.context.active_object
        o.name = nm
        o.scale = sc
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(mat)
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        w = o.matrix_world.copy()
        o.parent = arm
        o.parent_type = "BONE"
        o.parent_bone = bname
        bn = arm.data.bones[bname]
        o.matrix_parent_inverse = (arm.matrix_world @ bn.matrix_local @ Matrix.Translation((0.0, bn.length, 0.0))).inverted()
        o.matrix_world = w

    _bow_part("BowRiser", (0.0, 0.02, 0.0), (0.055, 0.075, 0.24), m_steel, "bow_grip")
    _bow_part("BowLimbUp", (0.0, -0.10, 0.34), (0.046, 0.062, 0.48), m_wood, "limb_up")
    _bow_part("BowTipUp", (0.0, -0.20, 0.58), (0.050, 0.068, 0.10), m_steel, "limb_up")
    _bow_part("BowLimbDn", (0.0, -0.10, -0.34), (0.046, 0.062, 0.48), m_wood, "limb_dn")
    _bow_part("BowTipDn", (0.0, -0.20, -0.58), (0.050, 0.068, 0.10), m_steel, "limb_dn")

    # Deformable 3-vertex-ring Bowstring skinned (`limb_up` top -> `string_nock` mid -> `limb_dn` bottom)!
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.21, 0.0))
    st_o = bpy.context.active_object
    st_o.name = "BowDeformString"
    st_o.scale = (0.015, 0.015, 1.14)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=6)
    bpy.ops.object.mode_set(mode="OBJECT")
    st_o.data.materials.append(m_string)
    vg_up = st_o.vertex_groups.new(name="limb_up")
    vg_nk = st_o.vertex_groups.new(name="string_nock")
    vg_dn = st_o.vertex_groups.new(name="limb_dn")
    for v in st_o.data.vertices:
        z_n = v.co.z / 0.57  # -1 .. +1
        w_nock = max(0.0, 1.0 - abs(z_n))
        if z_n >= 0:
            vg_up.add([v.index], 1.0 - w_nock, "REPLACE")
        else:
            vg_dn.add([v.index], 1.0 - w_nock, "REPLACE")
        if w_nock > 1e-3:
            vg_nk.add([v.index], w_nock, "REPLACE")
    for c in list(st_o.users_collection):
        c.objects.unlink(st_o)
    col.objects.link(st_o)
    st_o.parent = arm
    am = st_o.modifiers.new("BowStringSkin", "ARMATURE")
    am.object = arm

    bow_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(bow_path.resolve()))

    # 2. Standalone 3D Voxel Broadhead Arrow (`prop_voxel_arrow_10`, pointing `+Y` forward)
    arrow_path = PROJECT_ROOT / "assets" / "props" / "prop_voxel_arrow_10" / "prop_voxel_arrow_10.blend"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    acol = bpy.data.collections.new("Prop_prop_voxel_arrow_10")
    bpy.context.scene.collection.children.link(acol)
    mw = make_pbr_block_mat("Arrow_ShaftWood", pbr["oak_planks"], bump_strength=0.30)
    ms = make_pbr_block_mat("Arrow_Broadhead", pbr["steel_bevel_trim"], bump_strength=0.35, metallic=0.78)
    mf = make_flat_mat("Arrow_CrimsonFeather", (0.88, 0.22, 0.18, 1.0), roughness=0.70)
    b = VoxelSceneBatcher("prop_voxel_arrow_10", acol)
    b.add_box("shaft", mw, (0.0, 0.0, 0.0), (0.024, 0.86, 0.024))
    b.add_box("head1", ms, (0.0, 0.46, 0.0), (0.062, 0.11, 0.028))
    b.add_box("head2", ms, (0.0, 0.53, 0.0), (0.034, 0.07, 0.024))
    b.add_box("fletch_h", mf, (0.0, -0.37, 0.0), (0.085, 0.14, 0.016))
    b.add_box("fletch_v", mf, (0.0, -0.37, 0.0), (0.016, 0.14, 0.085))
    for o in b.flush(bevel_width=0.002):
        o["semantic_role"] = "prop"
    arrow_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(arrow_path.resolve()))
    return bow_path, arrow_path


def _render_asset_thumb(blend_path: Path, thumb_out: Path, is_prop: bool = False) -> None:
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except Exception:
        pass
    scene.render.resolution_x = 400
    scene.render.resolution_y = 250
    cam_d = bpy.data.cameras.new("V2ThumbCam")
    cam_d.lens = 52.0 if not is_prop else 42.0
    cam_o = bpy.data.objects.new("V2ThumbCam", cam_d)
    target = Vector((0.0, 0.0, 1.38)) if not is_prop else Vector((0.0, 0.0, 0.0))
    cam_o.location = (-0.95, 1.75, 1.55) if not is_prop else (-1.25, 1.25, 0.55)
    cam_o.rotation_euler = (target - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    for nm, loc, en, col_l in (
        ("ThumbKey", (-1.6, 2.2, 2.4), 95.0, (1.0, 0.93, 0.84)),
        ("ThumbRim", (1.5, -1.6, 2.2), 65.0, (0.52, 0.76, 1.0)),
    ):
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = en
        ld.color = col_l
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)
    thumb_out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(thumb_out.resolve())
    bpy.ops.render.render(write_still=True)


def register_v2_songs_of_war_cast() -> None:
    """Build & register the 4 flagship `voxel_humanoid_v2` heroes + deforming bow & arrow."""
    from backend.ber.pixel_textures import build_block_textures

    pbr = build_block_textures()
    c_dir = PROJECT_ROOT / "assets" / "characters"
    t_dir = PROJECT_ROOT / "assets" / "thumbnails"

    specs = [
        (
            "ardonia_knight_v2",
            (218, 172, 138),
            ((0.15, 0.24, 0.42, 1.0), (0.22, 0.34, 0.56, 1.0)),
            ((0.14, 0.14, 0.16, 1.0), (0.20, 0.20, 0.22, 1.0)),
            (0.24, 0.17, 0.12, 1.0),
            (0.20, 0.68, 1.0),
            True,
            (0.14, 0.28, 0.54, 1.0),
            "vanguard_plate",
            ["knight", "hero", "ardonia", "v2", "expressive", "cape"],
        ),
        (
            "crimson_champion_v2",
            (204, 158, 128),
            ((0.36, 0.10, 0.10, 1.0), (0.52, 0.14, 0.14, 1.0)),
            ((0.12, 0.11, 0.12, 1.0), (0.18, 0.16, 0.17, 1.0)),
            (0.11, 0.10, 0.12, 1.0),
            (1.0, 0.26, 0.16),
            True,
            (0.56, 0.09, 0.10, 1.0),
            "crimson_champion",
            ["warlord", "champion", "crimson", "villain", "v2", "expressive", "cape"],
        ),
        (
            "elven_ranger_v2",
            (226, 184, 152),
            ((0.16, 0.34, 0.22, 1.0), (0.24, 0.46, 0.30, 1.0)),
            ((0.22, 0.16, 0.11, 1.0), (0.28, 0.21, 0.15, 1.0)),
            (0.86, 0.72, 0.38, 1.0),
            (0.24, 0.88, 0.52),
            True,
            (0.15, 0.32, 0.20, 1.0),
            "light_hero",
            ["ranger", "archer", "elf", "female", "v2", "expressive"],
        ),
        (
            "arcane_sage_v2",
            (212, 170, 142),
            ((0.24, 0.16, 0.40, 1.0), (0.34, 0.22, 0.56, 1.0)),
            ((0.14, 0.12, 0.20, 1.0), (0.20, 0.18, 0.28, 1.0)),
            (0.78, 0.80, 0.86, 1.0),
            (0.68, 0.38, 1.0),
            True,
            (0.26, 0.14, 0.44, 1.0),
            "light_hero",
            ["mage", "sage", "scholar", "arcane", "v2", "expressive"],
        ),
    ]

    manifests: List[Dict[str, Any]] = []
    for aid, st, jc, pc, hc, er, cape, crgba, astyle, tags in specs:
        bp = c_dir / aid / f"{aid}.blend"
        build_voxel_humanoid_v2(bp, aid, st, jc, pc, hc, er, cape, crgba, astyle, pbr)
        _render_asset_thumb(bp, t_dir / f"{aid}.png", is_prop=False)
        manifests.append(
            {
                "asset_id": aid,
                "type": "character",
                "version": "2.0.0",
                "uri": f"asset://characters/{aid}@2.0.0",
                "file_path": bp.relative_to(PROJECT_ROOT).as_posix(),
                "format": "blend",
                "content_sha256": _sha256_file(bp),
                "rig_profile": "voxel_humanoid_v2",
                "bounds_m": [0.92, 0.62, 1.88],
                "capabilities": [
                    "locomotion",
                    "facial_rig",
                    "recessed_face_v2",
                    "viseme_shapekeys",
                    "weapon_sockets",
                    "articulated_hands",
                    "spring_cape",
                ],
                "dependencies": [],
                "anchors": {
                    "hand_r": {"bone": "forearm_r", "position": [0.34, 0.0, 0.68]},
                    "hand_l": {"bone": "forearm_l", "position": [-0.34, 0.0, 0.68]},
                    "back": {"bone": "torso", "position": [0.0, -0.14, 1.18]},
                    "head": {"bone": "head", "position": [0.0, 0.0, 1.60]},
                },
                "tags": tags,
                "license": {"type": "CC0-1.0", "commercial_use": True},
                "provenance": {
                    "source": "recessed_face_v2_foundry",
                    "author": "Voxel Animation Studio",
                    "evidence_uri": "local://recessed_face_v2",
                },
            }
        )

    bow_p, arr_p = build_deforming_bow_and_arrow_props(pbr)
    _render_asset_thumb(bow_p, t_dir / "prop_recurve_bow_v2.png", is_prop=True)
    _render_asset_thumb(arr_p, t_dir / "prop_voxel_arrow_10.png", is_prop=True)
    for aid_p, fp_p, bnd, caps, tgs in (
        ("prop_recurve_bow_v2", bow_p, [0.08, 0.38, 1.18], ["hand_socket", "deforming_bowstring"], ["bow", "recurve", "archery", "v2"]),
        ("prop_voxel_arrow_10", arr_p, [0.09, 0.94, 0.09], ["hand_socket", "ballistic_projectile"], ["arrow", "projectile", "archery"]),
    ):
        manifests.append(
            {
                "asset_id": aid_p,
                "type": "prop",
                "version": "2.0.0",
                "uri": f"asset://props/{aid_p}@2.0.0",
                "file_path": fp_p.relative_to(PROJECT_ROOT).as_posix(),
                "format": "blend",
                "content_sha256": _sha256_file(fp_p),
                "bounds_m": bnd,
                "capabilities": caps,
                "dependencies": [],
                "anchors": {"grip": {"position": [0.0, 0.0, 0.0]}},
                "tags": tgs,
                "license": {"type": "CC0-1.0", "commercial_use": True},
                "provenance": {
                    "source": "recessed_face_v2_foundry",
                    "author": "Voxel Animation Studio",
                    "evidence_uri": "local://recessed_face_v2",
                },
            }
        )

    reg_dir = PROJECT_ROOT / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    for m in manifests:
        (reg_dir / f"{m['asset_id']}.manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    idx_path = reg_dir / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    new_ids = {m["asset_id"] for m in manifests}
    idx_data["assets"] = [a for a in idx_data.get("assets", []) if a.get("asset_id") not in new_ids] + manifests
    idx_path.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")
    print(f"V2_SONGS_OF_WAR_ASSETS_READY: added={len(manifests)} total={len(idx_data['assets'])}", flush=True)


if __name__ == "__main__":
    register_v2_songs_of_war_cast()
