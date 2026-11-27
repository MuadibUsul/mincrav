"""Squared-Media Edition Asset Builder: Seamless Bendable Facial Rigs + Detailed 1m Block Sets.

Executed inside portable Blender 5.3.0:
- `voxel_humanoid_v1` v2:
  * Genuine 64x64 pixel-art skin PNG (`Closest` interpolation, packed in `.blend`)
  * Continuous subdivided `bmesh` arms & legs with smooth Dual-Quaternion skinning (`preserve_volume=True`)
    so elbows & knees bend 90° seamlessly with ZERO disconnected floating cubes!
  * 3D recessed eye sockets, movable 3D pupils with specular eye-catchlights (`eye_l`, `eye_r`),
    articulated 3D eyebrows (`brow_l`, `brow_r`), lip-sync mouth (`mouth`), and 3D hair/jacket outer layers!
- `cabin_wood_001` v2:
  * Authentic 1m = 16px world-space UV-mapped PBR pixel blocks (`albedo` + `bump` + `roughness` puddles)
  * Mossy stone foundation, spruce timber frame, overhanging dark-oak shingle roof + chimney,
    two warm glowing mullioned windows, wrought-iron street lantern post, fence, pine forest,
    inward-opening (`+78°`) carved crimson door, full furnished interior with bookshelves & obsidian portal,
    Volumetric Crimson Spotlight (`Door_RedGlow_Light`), `Principled Volume` night mist, and 3D rain streaks!
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import bmesh  # type: ignore[import-not-found]
import bpy  # type: ignore[import-not-found]
from mathutils import Matrix, Vector  # type: ignore[import-not-found]

from backend.ber.pixel_textures import build_block_textures, build_character_skin_64x64

PX = 1.80 / 32.0  # 32 voxel pixels = 1.80m humanoid height


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# PBR Pixel-Art Material Builders (`Closest` Filtering + Bump + Wetness)
# ==============================================================================
def make_pbr_block_mat(
    name: str,
    pbr_paths: Dict[str, Path],
    bump_strength: float = 0.42,
    metallic: float = 0.0,
    uv_scale: float = 1.0,
    emission_rgba: Optional[Tuple[float, float, float, float]] = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")

    uv_out = None
    if abs(float(uv_scale) - 1.0) > 1e-4:
        tcoord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (float(uv_scale), float(uv_scale), float(uv_scale))
        links.new(tcoord.outputs["UV"], mapping.inputs["Vector"])
        uv_out = mapping.outputs["Vector"]

    def load_tex(p: Path, non_color: bool = False) -> Any:
        tnode = nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(p.resolve()))
        if non_color:
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
        img.pack()
        tnode.image = img
        tnode.interpolation = "Closest"
        if uv_out is not None:
            links.new(uv_out, tnode.inputs["Vector"])
        return tnode

    alb_node = load_tex(pbr_paths["albedo"], non_color=False)
    bmp_node = load_tex(pbr_paths["bump"], non_color=True)
    rgh_node = load_tex(pbr_paths["rough"], non_color=True)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.032

    links.new(alb_node.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(rgh_node.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(bmp_node.outputs["Color"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = float(metallic)

    if emission_rgba is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            links.new(alb_node.outputs["Color"], bsdf.inputs["Emission Color"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_flat_mat(
    name: str,
    rgba: Tuple[float, float, float, float],
    roughness: float = 0.55,
    metallic: float = 0.0,
    emission_rgba: Optional[Tuple[float, float, float, float]] = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metallic
    if emission_rgba is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_rgba
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


# Backward-compat alias if imported elsewhere
def make_pixel_mat(
    name: str,
    col_a: Tuple[float, float, float, float],
    col_b: Tuple[float, float, float, float],
    scale: float = 20.0,
    roughness: float = 0.85,
    emission_rgba: Optional[Tuple[float, float, float, float]] = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    avg = tuple((col_a[i] + col_b[i]) * 0.5 for i in range(4))
    return make_flat_mat(name, avg, roughness=roughness, emission_rgba=emission_rgba, emission_strength=emission_strength)


# ==============================================================================
# Squared-Media Pro Character Rig (`voxel_humanoid_v1` v2)
# ==============================================================================
def _uv_rect(x: int, y: int, w: int, h: int, tex_size: int = 64) -> Tuple[float, float, float, float]:
    u0 = x / float(tex_size)
    u1 = (x + w) / float(tex_size)
    v1 = 1.0 - (y / float(tex_size))
    v0 = 1.0 - ((y + h) / float(tex_size))
    return (u0, v0, u1, v1)


def _create_uv_rigid_box(
    name: str,
    center_px: Tuple[float, float, float],
    size_px: Tuple[float, float, float],
    uv_faces: Dict[str, Tuple[int, int, int, int]],
    mat: bpy.types.Material,
    arm: bpy.types.Object,
    bone_name: str,
    col: bpy.types.Collection,
    bevel_w: float = 0.0035,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size_px[0] * PX, size_px[1] * PX, size_px[2] * PX
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        n = face.normal
        if n.y > 0.5:
            rect = uv_faces["front"]
        elif n.y < -0.5:
            rect = uv_faces["back"]
        elif n.x > 0.5:
            rect = uv_faces["left"]
        elif n.x < -0.5:
            rect = uv_faces["right"]
        elif n.z > 0.5:
            rect = uv_faces["top"]
        else:
            rect = uv_faces["bottom"]
        u0, v0, u1, v1 = _uv_rect(*rect)
        for loop in face.loops:
            co = loop.vert.co
            if abs(n.y) > 0.5:
                u = u0 if (co.x < 0 if n.y > 0 else co.x > 0) else u1
                v = v0 if co.z < 0 else v1
            elif abs(n.x) > 0.5:
                u = u0 if (co.y > 0 if n.x > 0 else co.y < 0) else u1
                v = v0 if co.z < 0 else v1
            else:
                u = u0 if co.x < 0 else u1
                v = v0 if (co.y < 0 if n.z > 0 else co.y > 0) else v1
            loop[uv_layer].uv = (u, v)

    bm.to_mesh(mesh)
    bm.free()

    obj.location = (center_px[0] * PX, center_px[1] * PX, center_px[2] * PX)
    obj.data.materials.append(mat)
    if bevel_w > 0.0:
        bev = obj.modifiers.new("VoxelBevel", "BEVEL")
        bev.width = bevel_w
        bev.segments = 2
        bev.limit_method = "ANGLE"

    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    bone = arm.data.bones[bone_name]
    tail_mat = arm.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    obj.matrix_parent_inverse = tail_mat.inverted()
    return obj


def _create_bendable_skinned_limb(
    name: str,
    x_center_px: float,
    z_bottom_px: float,
    z_joint_px: float,
    z_top_px: float,
    width_px: float,
    uv_origin: Tuple[int, int],
    mat: bpy.types.Material,
    arm: bpy.types.Object,
    upper_bone: str,
    lower_bone: str,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Single continuous subdivided 4x4x12 limb mesh with Dual-Quaternion elbow/knee skinning (zero splitting!)."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)

    ux, uy = uv_origin
    half_w = width_px * 0.5
    # Dense Z rings around joint_z so elbow/knee bends smoothly with crisp UVs
    z_levels = sorted(
        {
            z_bottom_px,
            z_bottom_px + 2.0,
            z_bottom_px + 4.0,
            z_joint_px - 1.2,
            z_joint_px - 0.6,
            z_joint_px - 0.2,
            z_joint_px,
            z_joint_px + 0.2,
            z_joint_px + 0.6,
            z_joint_px + 1.2,
            z_top_px - 4.0,
            z_top_px - 2.0,
            z_top_px,
        }
    )

    bm = bmesh.new()
    rings: List[List[Any]] = []
    for zv in z_levels:
        x0, x1 = (x_center_px - half_w) * PX, (x_center_px + half_w) * PX
        y0, y1 = -half_w * PX, +half_w * PX
        zz = zv * PX
        # Counter-clockwise perimeter looking from +Z: front-left(-x,+y), front-right(+x,+y), back-right(+x,-y), back-left(-x,-y)
        r = [
            bm.verts.new((x0, y1, zz)),  # 0: (-x, +y)
            bm.verts.new((x1, y1, zz)),  # 1: (+x, +y)
            bm.verts.new((x1, y0, zz)),  # 2: (+x, -y)
            bm.verts.new((x0, y0, zz)),  # 3: (-x, -y)
        ]
        rings.append(r)

    uv_layer = bm.loops.layers.uv.new("UVMap")
    total_h = z_top_px - z_bottom_px

    # Side quads for all Z segments
    side_specs = [
        (0, 1, "front", ux + 4, uy + 4, 4, 12),   # +Y front
        (1, 2, "left", ux + 8, uy + 4, 4, 12),    # +X side
        (2, 3, "back", ux + 12, uy + 4, 4, 12),   # -Y back
        (3, 0, "right", ux + 0, uy + 4, 4, 12),   # -X side
    ]
    for k in range(len(z_levels) - 1):
        za, zb = z_levels[k], z_levels[k + 1]
        ta = (z_top_px - za) / total_h  # 0 at top, 1 at bottom
        tb = (z_top_px - zb) / total_h
        ra, rb = rings[k], rings[k + 1]
        for i0, i1, _lbl, sx_u, sy_u, sw_u, sh_u in side_specs:
            f = bm.faces.new((ra[i0], ra[i1], rb[i1], rb[i0]))
            u0, v0, u1, v1 = _uv_rect(sx_u, sy_u, sw_u, sh_u)
            va_uv = v1 - ta * (v1 - v0)
            vb_uv = v1 - tb * (v1 - v0)
            f.loops[0][uv_layer].uv = (u0, va_uv)
            f.loops[1][uv_layer].uv = (u1, va_uv)
            f.loops[2][uv_layer].uv = (u1, vb_uv)
            f.loops[3][uv_layer].uv = (u0, vb_uv)

    # Bottom cap (`z_bottom_px`) & Top cap (`z_top_px`)
    f_bot = bm.faces.new((rings[0][3], rings[0][2], rings[0][1], rings[0][0]))
    bu0, bv0, bu1, bv1 = _uv_rect(ux + 8, uy, 4, 4)
    for lp, uv_c in zip(f_bot.loops, [(bu0, bv0), (bu1, bv0), (bu1, bv1), (bu0, bv1)]):
        lp[uv_layer].uv = uv_c

    f_top = bm.faces.new((rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3]))
    tu0, tv0, tu1, tv1 = _uv_rect(ux + 4, uy, 4, 4)
    for lp, uv_c in zip(f_top.loops, [(tu0, tv1), (tu1, tv1), (tu1, tv0), (tu0, tv0)]):
        lp[uv_layer].uv = uv_c

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj.data.materials.append(mat)

    # Assign smooth Dual-Quaternion vertex weights across `z_joint_px`
    vg_up = obj.vertex_groups.new(name=upper_bone)
    vg_lo = obj.vertex_groups.new(name=lower_bone)
    band = 0.90
    for v in obj.data.vertices:
        z_px = v.co.z / PX
        t = max(0.0, min(1.0, (z_px - (z_joint_px - band)) / (2.0 * band)))
        w_up = 3.0 * t * t - 2.0 * t * t * t
        w_lo = 1.0 - w_up
        if w_up > 1e-4:
            vg_up.add([v.index], w_up, "REPLACE")
        if w_lo > 1e-4:
            vg_lo.add([v.index], w_lo, "REPLACE")

    obj.parent = arm
    arm_mod = obj.modifiers.new(name="LimbSkin", type="ARMATURE")
    arm_mod.object = arm
    arm_mod.use_deform_preserve_volume = True

    bev = obj.modifiers.new(name="LimbEdgeBevel", type="BEVEL")
    bev.width = 0.0028
    bev.segments = 1
    bev.limit_method = "ANGLE"
    return obj


def _add_plain_bone_part(
    name: str,
    center_px: Tuple[float, float, float],
    size_px: Tuple[float, float, float],
    mat: bpy.types.Material,
    arm: bpy.types.Object,
    bone_name: str,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(center_px[0] * PX, center_px[1] * PX, center_px[2] * PX))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_px[0] * PX, size_px[1] * PX, size_px[2] * PX)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    bone = arm.data.bones[bone_name]
    tail_mat = arm.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    obj.matrix_parent_inverse = tail_mat.inverted()
    return obj


def build_voxel_humanoid_v1(
    output_path: Path,
    asset_id: str,
    jacket_colors: Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]],
    pants_colors: Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]],
    hair_color: Tuple[float, float, float, float],
    eye_rgb: Tuple[float, float, float] = (0.14, 0.45, 0.85),
) -> Path:
    """Build Squared-Media Cinema Edition `voxel_humanoid_v1` rig (forward = +Y, up = +Z)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Char_{asset_id}")
    bpy.context.scene.collection.children.link(col)

    # 1. Paint crisp 64x64 pixel-art skin PNG
    skin_png = PROJECT_ROOT / "assets" / "skins" / f"{asset_id}_cinema.png"
    j_rgb = tuple(int(round(c * 255)) for c in jacket_colors[0][:3])
    p_rgb = tuple(int(round(c * 255)) for c in pants_colors[0][:3])
    h_rgb = tuple(int(round(c * 255)) for c in hair_color[:3])
    build_character_skin_64x64(
        skin_png,
        skin_tone=(214, 166, 132),
        hair_col=h_rgb,  # type: ignore[arg-type]
        jacket_col=j_rgb,  # type: ignore[arg-type]
        shirt_col=(228, 224, 214),
        pants_col=p_rgb,  # type: ignore[arg-type]
        boot_col=(42, 32, 26),
        seed=sum(ord(ch) for ch in asset_id),
    )

    # 2. Build Armature with locked bone rolls + facial expression bones!
    arm_data = bpy.data.armatures.new(f"{asset_id}_rig")
    arm = bpy.data.objects.new(f"{asset_id}_rig", arm_data)
    arm["rig_profile"] = "voxel_humanoid_v1"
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

    # Upright spine/head bones: local_X = +X (nod), local_Y = +Z (yaw turn left/right!), local_Z = -Y (tilt)
    add_b("root", (0, 0, 0), (0, 0, 4), None, False, (0, -1, 0))
    add_b("pelvis", (0, 0, 11), (0, 0, 13), "root", False, (0, -1, 0))
    add_b("torso", (0, 0, 12.5), (0, 0, 23.5), "pelvis", False, (0, -1, 0))
    add_b("neck", (0, 0, 23.5), (0, 0, 24.5), "torso", True, (0, -1, 0))
    add_b("head", (0, 0, 24.5), (0, 0, 32.0), "neck", True, (0, -1, 0))

    # Facial Rig Bones (Squared Media expressive brows, pupils & lip-sync mouth!)
    add_b("brow_l", (-2.1, 4.0, 28.7), (-2.1, 4.6, 28.7), "head", False, (0, 0, 1))
    add_b("brow_r", (2.1, 4.0, 28.7), (2.1, 4.6, 28.7), "head", False, (0, 0, 1))
    add_b("eye_l", (-1.75, 4.0, 27.55), (-1.75, 4.5, 27.55), "head", False, (0, 0, 1))
    add_b("eye_r", (1.75, 4.0, 27.55), (1.75, 4.5, 27.55), "head", False, (0, 0, 1))
    add_b("mouth", (0.0, 4.0, 25.45), (0.0, 4.6, 25.45), "head", False, (0, 0, 1))

    # Downward limb bones: local_X = +X (+deg swings limb/elbow FORWARD +Y; -deg bends knee BACKWARD -Y!)
    add_b("arm_l", (-6.0, 0, 23.5), (-6.0, 0, 18.0), "torso", False, (0, 1, 0))
    add_b("forearm_l", (-6.0, 0, 18.0), (-6.0, 0, 12.0), "arm_l", True, (0, 1, 0))
    add_b("arm_r", (6.0, 0, 23.5), (6.0, 0, 18.0), "torso", False, (0, 1, 0))
    add_b("forearm_r", (6.0, 0, 18.0), (6.0, 0, 12.0), "arm_r", True, (0, 1, 0))
    add_b("leg_l", (-2.0, 0, 12.0), (-2.0, 0, 6.0), "pelvis", False, (0, 1, 0))
    add_b("shin_l", (-2.0, 0, 6.0), (-2.0, 0, 0.0), "leg_l", True, (0, 1, 0))
    add_b("leg_r", (2.0, 0, 12.0), (2.0, 0, 6.0), "pelvis", False, (0, 1, 0))
    add_b("shin_r", (2.0, 0, 6.0), (2.0, 0, 0.0), "leg_r", True, (0, 1, 0))

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"

    # 3. Materials (`Closest` 64x64 pixel skin + 3D eyes/brows/hair)
    skin_mat = bpy.data.materials.new(f"{asset_id}_PixelSkin")
    nt = skin_mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(skin_png.resolve()))
    img.pack()
    tex.image = img
    tex.interpolation = "Closest"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72

    hair_mat = make_flat_mat(f"{asset_id}_Hair3D", (hair_color[0], hair_color[1], hair_color[2], 1.0), roughness=0.82)
    brow_mat = make_flat_mat(f"{asset_id}_Brow", (hair_color[0] * 0.65, hair_color[1] * 0.65, hair_color[2] * 0.65, 1.0), roughness=0.8)
    sclera_mat = make_flat_mat(f"{asset_id}_Sclera", (0.96, 0.97, 0.99, 1.0), roughness=0.25)
    pupil_mat = make_flat_mat(
        f"{asset_id}_Pupil",
        (eye_rgb[0], eye_rgb[1], eye_rgb[2], 1.0),
        roughness=0.12,
        emission_rgba=(eye_rgb[0], eye_rgb[1], eye_rgb[2], 1.0),
        emission_strength=0.45,
    )
    sparkle_mat = make_flat_mat(
        f"{asset_id}_EyeSparkle",
        (1.0, 1.0, 1.0, 1.0),
        roughness=0.05,
        emission_rgba=(1.0, 1.0, 1.0, 1.0),
        emission_strength=3.5,
    )
    mouth_mat = make_flat_mat(f"{asset_id}_Mouth", (0.16, 0.06, 0.06, 1.0), roughness=0.65)
    collar_mat = make_flat_mat(f"{asset_id}_JacketTrim", jacket_colors[1], roughness=0.75)

    # 4. Head + Torso (UV-mapped) + 3D Layered Hair & Collar (covers neck cleanly!)
    _create_uv_rigid_box(
        f"{asset_id}_Head",
        (0.0, 0.0, 28.0),
        (8.0, 8.0, 8.0),
        {
            "top": (8, 0, 8, 8),
            "bottom": (16, 0, 8, 8),
            "right": (0, 8, 8, 8),
            "front": (8, 8, 8, 8),
            "left": (16, 8, 8, 8),
            "back": (24, 8, 8, 8),
        },
        skin_mat,
        arm,
        "head",
        col,
        bevel_w=0.004,
    )
    _create_uv_rigid_box(
        f"{asset_id}_Torso",
        (0.0, 0.0, 18.0),
        (8.0, 4.1, 12.0),
        {
            "top": (20, 16, 8, 4),
            "bottom": (28, 16, 8, 4),
            "right": (16, 20, 4, 12),
            "front": (20, 20, 8, 12),
            "left": (28, 20, 4, 12),
            "back": (32, 20, 8, 12),
        },
        skin_mat,
        arm,
        "torso",
        col,
        bevel_w=0.004,
    )

    # 3D Layered Hair Crown, Fringe, Sideburns & Back Hair + 3D Jacket Collar (zero neck seam!)
    _add_plain_bone_part(f"{asset_id}_HairCrown", (0.0, -0.1, 31.5), (8.45, 8.45, 1.5), hair_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_HairBack", (0.0, -3.85, 28.0), (8.40, 1.1, 7.6), hair_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_HairSideL", (-3.95, -0.5, 29.2), (0.65, 7.2, 4.6), hair_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_HairSideR", (3.95, -0.5, 29.2), (0.65, 7.2, 4.6), hair_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_HairFringeL", (-2.2, 4.08, 30.3), (3.2, 0.55, 1.3), hair_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_HairFringeR", (2.4, 4.08, 30.5), (2.6, 0.50, 1.0), hair_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_CollarBack", (0.0, -1.5, 23.8), (6.4, 2.2, 1.4), collar_mat, arm, "torso", col)

    # 3D Eyes, Movable Pupils + Eye Catchlight Sparkles + 3D Brows + Mouth
    _add_plain_bone_part(f"{asset_id}_ScleraL", (-2.1, 4.03, 27.55), (2.15, 0.12, 1.18), sclera_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_ScleraR", (2.1, 4.03, 27.55), (2.15, 0.12, 1.18), sclera_mat, arm, "head", col)
    _add_plain_bone_part(f"{asset_id}_PupilL", (-1.75, 4.08, 27.55), (1.10, 0.14, 1.14), pupil_mat, arm, "eye_l", col)
    _add_plain_bone_part(f"{asset_id}_SparkL", (-2.05, 4.13, 27.85), (0.36, 0.14, 0.36), sparkle_mat, arm, "eye_l", col)
    _add_plain_bone_part(f"{asset_id}_PupilR", (1.75, 4.08, 27.55), (1.10, 0.14, 1.14), pupil_mat, arm, "eye_r", col)
    _add_plain_bone_part(f"{asset_id}_SparkR", (1.45, 4.13, 27.85), (0.36, 0.14, 0.36), sparkle_mat, arm, "eye_r", col)
    _add_plain_bone_part(f"{asset_id}_BrowL", (-2.1, 4.16, 28.75), (2.45, 0.32, 0.56), brow_mat, arm, "brow_l", col)
    _add_plain_bone_part(f"{asset_id}_BrowR", (2.1, 4.16, 28.75), (2.45, 0.32, 0.56), brow_mat, arm, "brow_r", col)
    _add_plain_bone_part(f"{asset_id}_Mouth", (0.0, 4.06, 25.45), (1.85, 0.16, 0.45), mouth_mat, arm, "mouth", col)

    # 5. Seamless Bendable Arms & Legs (Single Continuous Skinned Meshes!)
    _create_bendable_skinned_limb(f"{asset_id}_ArmL", -6.0, 12.0, 18.0, 24.0, 3.95, (32, 48), skin_mat, arm, "arm_l", "forearm_l", col)
    _create_bendable_skinned_limb(f"{asset_id}_ArmR", +6.0, 12.0, 18.0, 24.0, 3.95, (40, 16), skin_mat, arm, "arm_r", "forearm_r", col)
    _create_bendable_skinned_limb(f"{asset_id}_LegL", -2.0, 0.0, 6.0, 12.0, 3.96, (16, 48), skin_mat, arm, "leg_l", "shin_l", col)
    _create_bendable_skinned_limb(f"{asset_id}_LegR", +2.0, 0.0, 6.0, 12.0, 3.96, (0, 16), skin_mat, arm, "leg_r", "shin_r", col)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path.resolve()))
    return output_path


# ==============================================================================
# World-Space 1m=16px UV Block Batch Builder (Squared-Media Environments)
# ==============================================================================
class VoxelSceneBatcher:
    """Accumulates arbitrary-sized voxel boxes per material with exact 1m = 16px world-space UVs."""

    def __init__(self, asset_id: str, collection: bpy.types.Collection) -> None:
        self.asset_id = asset_id
        self.collection = collection
        self._batches: Dict[str, Tuple[bpy.types.Material, List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]]] = {}

    def add_box(
        self,
        mat_key: str,
        mat: bpy.types.Material,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float],
    ) -> None:
        if mat_key not in self._batches:
            self._batches[mat_key] = (mat, [])
        self._batches[mat_key][1].append((center, size))

    def flush(self, bevel_width: float = 0.008) -> List[bpy.types.Object]:
        objs: List[bpy.types.Object] = []
        for mat_key, (mat, boxes) in self._batches.items():
            mesh = bpy.data.meshes.new(f"{self.asset_id}_{mat_key}_mesh")
            obj = bpy.data.objects.new(f"{self.asset_id}_{mat_key}", mesh)
            obj["asset_id"] = self.asset_id
            obj["semantic_role"] = "environment"
            self.collection.objects.link(obj)

            bm = bmesh.new()
            uv_layer = bm.loops.layers.uv.new("UVMap")
            for (cx, cy, cz), (sx, sy, sz) in boxes:
                ret = bmesh.ops.create_cube(bm, size=1.0)
                verts = ret["verts"]
                bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=verts)
                bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=verts)

            bm.faces.ensure_lookup_table()
            for face in bm.faces:
                n = face.normal
                for loop in face.loops:
                    co = loop.vert.co
                    if abs(n.z) > 0.5:
                        loop[uv_layer].uv = (co.x, co.y)
                    elif abs(n.y) > 0.5:
                        loop[uv_layer].uv = (co.x, co.z)
                    else:
                        loop[uv_layer].uv = (co.y, co.z)

            bm.to_mesh(mesh)
            bm.free()
            obj.data.materials.append(mat)
            if bevel_width > 0.0:
                bev = obj.modifiers.new("BlockBevel", "BEVEL")
                bev.width = bevel_width
                bev.segments = 1
                bev.limit_method = "ANGLE"
            objs.append(obj)
        return objs


def add_volumetric_mist_and_rain(
    col: bpy.types.Collection,
    fog_density: float = 0.016,
    fog_color: Tuple[float, float, float, float] = (0.20, 0.30, 0.46, 1.0),
    include_rain: bool = True,
) -> None:
    """Create EEVEE `Principled Volume` mist domain + subtle 3D rain streaks catching rim light."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 5.0))
    fog_box = bpy.context.active_object
    fog_box.name = "Volumetric_Mist_Domain"
    fog_box.scale = (42.0, 42.0, 14.0)
    fog_box.display_type = "WIRE"
    fog_box["semantic_role"] = "atmosphere_volume"
    for c in list(fog_box.users_collection):
        c.objects.unlink(fog_box)
    col.objects.link(fog_box)

    vol_mat = bpy.data.materials.new("Cinema_VolumetricMist")
    nt = vol_mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    pvol = nt.nodes.new("ShaderNodeVolumePrincipled")
    pvol.inputs["Color"].default_value = fog_color
    pvol.inputs["Density"].default_value = fog_density
    if "Anisotropy" in pvol.inputs:
        pvol.inputs["Anisotropy"].default_value = 0.55
    nt.links.new(pvol.outputs["Volume"], out_n.inputs["Volume"])
    fog_box.data.materials.append(vol_mat)

    if include_rain:
        rng = random.Random(7788)
        rain_mesh = bpy.data.meshes.new("Rain_Streaks_Mesh")
        rain_obj = bpy.data.objects.new("Rain_Streaks", rain_mesh)
        rain_obj["semantic_role"] = "weather_rain"
        col.objects.link(rain_obj)
        bm = bmesh.new()
        for _ in range(150):
            rx = rng.uniform(-7.5, 7.5)
            ry = rng.uniform(-10.5, 1.5)
            rz = rng.uniform(0.4, 6.2)
            ret = bmesh.ops.create_cube(bm, size=1.0)
            vs = ret["verts"]
            bmesh.ops.scale(bm, vec=(0.0055, 0.0055, 0.26), verts=vs)
            bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(6.0), 3, "Y"), verts=vs)
            bmesh.ops.translate(bm, vec=(rx, ry, rz), verts=vs)
        bm.to_mesh(rain_mesh)
        bm.free()
        rain_mat = make_flat_mat(
            "Rain_Streak_Mat",
            (0.52, 0.68, 0.92, 1.0),
            roughness=0.15,
            emission_rgba=(0.42, 0.58, 0.86, 1.0),
            emission_strength=0.42,
        )
        rain_obj.data.materials.append(rain_mat)


def build_cabin_wood_001(output_path: Path) -> Path:
    """Build Squared-Media Flagship Set: Rain-Night Timber Cabin + Furnished Portal Interior + Inward Red Door."""
    pbr = build_block_textures()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col = bpy.data.collections.new("Env_cabin_wood_001")
    scene.collection.children.link(col)

    m_grass = make_pbr_block_mat("PBR_ForestGrass", pbr["forest_grass"], bump_strength=0.35)
    m_cobble = make_pbr_block_mat("PBR_WetCobble", pbr["cobble_wet"], bump_strength=0.55)
    m_stone = make_pbr_block_mat("PBR_MossyStone", pbr["stone_brick_mossy"], bump_strength=0.50)
    m_plank = make_pbr_block_mat("PBR_OakPlanks", pbr["oak_planks"], bump_strength=0.42)
    m_log = make_pbr_block_mat("PBR_SpruceLog", pbr["spruce_log"], bump_strength=0.52)
    m_roof = make_pbr_block_mat("PBR_DarkRoof", pbr["dark_roof_tile"], bump_strength=0.48)
    m_pine = make_pbr_block_mat("PBR_PineLeaves", pbr["pine_leaves"], bump_strength=0.38)
    m_window = make_pbr_block_mat("PBR_WarmWindow", pbr["warm_window"], bump_strength=0.25, emission_rgba=(1.0, 0.75, 0.35, 1.0), emission_strength=9.5)
    m_books = make_pbr_block_mat("PBR_Bookshelf", pbr["bookshelf"], bump_strength=0.40)
    m_obs = make_pbr_block_mat("PBR_CrimsonObsidian", pbr["crimson_obsidian"], bump_strength=0.45, emission_rgba=(1.0, 0.16, 0.12, 1.0), emission_strength=4.5)
    m_door = make_pbr_block_mat("PBR_CrimsonDoor", pbr["crimson_door"], bump_strength=0.50)

    m_iron = make_flat_mat("Iron_Hardware", (0.20, 0.22, 0.25, 1.0), roughness=0.35, metallic=0.85)
    m_brass = make_flat_mat("Brass_Handle", (0.92, 0.74, 0.26, 1.0), roughness=0.22, metallic=0.90)
    m_lantern = make_flat_mat("Lantern_Core", (1.0, 0.84, 0.46, 1.0), roughness=0.1, emission_rgba=(1.0, 0.74, 0.32, 1.0), emission_strength=14.0)
    m_portal = make_pbr_block_mat("PBR_CrimsonPortal", pbr["crimson_portal"], bump_strength=0.35, emission_rgba=(1.0, 0.16, 0.12, 1.0), emission_strength=3.6)

    b = VoxelSceneBatcher("cabin_wood_001", col)

    # 1. Ground Terrain + Raised Terrain Berms + Wet Reflective Cobblestone Path (`Y = -10..0`)
    b.add_box("grass", m_grass, (0.0, -1.0, -0.5), (38.0, 38.0, 1.0))
    b.add_box("grass", m_grass, (-9.5, 2.0, 0.35), (8.0, 18.0, 0.7))
    b.add_box("grass", m_grass, (9.5, 2.5, 0.45), (8.0, 18.0, 0.9))
    b.add_box("cobble", m_cobble, (0.0, -5.2, -0.46), (2.2, 9.8, 1.0))
    # Porch stone steps & platform
    b.add_box("stone", m_stone, (0.0, -0.55, -0.38), (3.4, 1.2, 1.0))

    # Wooden Fence & Mossy Rocks along path (well clear of the central walking lane!)
    for fy in (-7.5, -5.5, -3.5):
        b.add_box("log", m_log, (-2.1, fy, 0.45), (0.22, 0.22, 0.9))
        b.add_box("log", m_log, (2.1, fy, 0.45), (0.22, 0.22, 0.9))
    b.add_box("plank", m_plank, (-2.1, -5.5, 0.72), (0.12, 4.2, 0.14))
    b.add_box("plank", m_plank, (2.1, -5.5, 0.72), (0.12, 4.2, 0.14))
    b.add_box("stone", m_stone, (-2.9, -4.2, 0.3), (0.9, 0.8, 0.6))
    b.add_box("stone", m_stone, (2.8, -6.4, 0.35), (1.1, 0.9, 0.7))

    # Street Lantern Post (`X = -1.85, Y = -2.6`) — proper slender wrought-iron/timber lamp!
    b.add_box("stone", m_stone, (-1.85, -2.6, 0.25), (0.55, 0.55, 0.5))
    b.add_box("log", m_log, (-1.85, -2.6, 1.45), (0.22, 0.22, 2.1))
    b.add_box("log", m_log, (-1.50, -2.6, 2.42), (0.85, 0.18, 0.18))
    b.add_box("iron", m_iron, (-1.20, -2.6, 2.26), (0.08, 0.08, 0.18))
    b.add_box("lantern", m_lantern, (-1.20, -2.6, 2.02), (0.26, 0.26, 0.32))
    b.add_box("iron", m_iron, (-1.20, -2.6, 2.20), (0.32, 0.32, 0.06))

    # 2. Cabin Exterior: Foundation, Log Framing, Oak Walls & Two Glowing Mullioned Windows!
    # Doorway opening is X in [-0.55, +0.55], Z in [0.0, 2.15] at Y = 0.08
    b.add_box("stone", m_stone, (-2.15, 0.12, 0.40), (3.2, 0.42, 0.80))
    b.add_box("stone", m_stone, (2.15, 0.12, 0.40), (3.2, 0.42, 0.80))
    # Front walls flanking windows: windows at X = -2.05 and +2.05 (width 1.1m, Z = 1.25..2.25)
    b.add_box("plank", m_plank, (-1.02, 0.14, 1.75), (0.95, 0.30, 1.90))
    b.add_box("plank", m_plank, (1.02, 0.14, 1.75), (0.95, 0.30, 1.90))
    b.add_box("plank", m_plank, (-3.10, 0.14, 1.75), (0.90, 0.30, 1.90))
    b.add_box("plank", m_plank, (3.10, 0.14, 1.75), (0.90, 0.30, 1.90))
    b.add_box("plank", m_plank, (-2.05, 0.14, 1.02), (1.15, 0.30, 0.45))  # Under window L
    b.add_box("plank", m_plank, (2.05, 0.14, 1.02), (1.15, 0.30, 0.45))   # Under window R
    b.add_box("plank", m_plank, (-2.05, 0.14, 2.55), (1.25, 0.36, 0.65))  # Above window L (sealed!)
    b.add_box("plank", m_plank, (2.05, 0.14, 2.55), (1.25, 0.36, 0.65))   # Above window R (sealed!)
    b.add_box("plank", m_plank, (0.0, 0.14, 2.52), (1.45, 0.36, 0.82))    # Doorway lintel (zero light leak!)
    # Glowing Mullioned Windows + Timber Window Sills
    b.add_box("window", m_window, (-2.05, 0.14, 1.76), (1.12, 0.12, 1.02))
    b.add_box("window", m_window, (2.05, 0.14, 1.76), (1.12, 0.12, 1.02))
    b.add_box("log", m_log, (-2.05, -0.06, 1.20), (1.32, 0.26, 0.14))
    b.add_box("log", m_log, (2.05, -0.06, 1.20), (1.32, 0.26, 0.14))

    # Corner Spruce Pillars, Doorway Frame Posts & Horizontal Cross-Beam
    for px in (-3.55, -0.62, 0.62, 3.55):
        b.add_box("log", m_log, (px, 0.08, 1.55), (0.34, 0.38, 3.10))
    b.add_box("log", m_log, (0.0, 0.06, 2.95), (7.5, 0.42, 0.34))
    # Porch Overhang Canopy + Porch Hanging Lantern (right side of door X = +1.05)
    b.add_box("roof", m_roof, (0.0, -0.52, 2.68), (2.4, 1.15, 0.22))
    b.add_box("log", m_log, (-1.05, -0.95, 1.35), (0.20, 0.20, 2.65))
    b.add_box("log", m_log, (1.05, -0.95, 1.35), (0.20, 0.20, 2.65))
    b.add_box("lantern", m_lantern, (-0.82, -0.35, 2.28), (0.22, 0.22, 0.28))

    # Stepped Dark-Oak Shingle Gable Roof + Rafters + Stone Chimney
    for step_i, (rw, rz) in enumerate([(8.2, 3.30), (6.8, 3.75), (5.2, 4.20), (3.6, 4.65), (1.8, 5.10)]):
        b.add_box("roof", m_roof, (0.0, 2.8, rz), (rw, 6.6, 0.48))
        if step_i == 0:
            for rx in (-3.2, -1.6, 0.0, 1.6, 3.2):
                b.add_box("log", m_log, (rx, -0.55, 3.05), (0.20, 0.45, 0.20))
    b.add_box("stone", m_stone, (2.4, 3.8, 4.6), (0.95, 0.95, 2.6))

    # 3. Full Furnished Cabin Interior (`Y = 0.2..5.8m`) — Visible when Red Door opens INWARD!
    b.add_box("plank", m_plank, (0.0, 3.0, -0.04), (7.0, 5.8, 0.12))  # Oak plank floor
    b.add_box("plank", m_plank, (-3.55, 3.0, 1.6), (0.30, 5.6, 3.2))  # Left wall
    b.add_box("plank", m_plank, (3.55, 3.0, 1.6), (0.30, 5.6, 3.2))   # Right wall
    b.add_box("plank", m_plank, (0.0, 5.75, 1.8), (7.2, 0.35, 3.6))   # Back wall
    # Interior Bookshelves & Obsidian Crimson Portal Altar centered at `Y = 4.5m`!
    b.add_box("books", m_books, (-2.6, 3.2, 1.2), (0.9, 2.8, 2.2))
    b.add_box("books", m_books, (2.6, 3.2, 1.2), (0.9, 2.8, 2.2))
    b.add_box("obs", m_obs, (0.0, 4.6, 0.35), (2.4, 1.2, 0.7))
    b.add_box("obs", m_obs, (-0.95, 4.6, 1.55), (0.48, 0.48, 2.2))
    b.add_box("obs", m_obs, (0.95, 4.6, 1.55), (0.48, 0.48, 2.2))
    b.add_box("obs", m_obs, (0.0, 4.6, 2.75), (2.38, 0.52, 0.48))
    b.add_box("portal", m_portal, (0.0, 4.65, 1.55), (1.42, 0.18, 1.95))

    # 4. Surrounding Multi-Tier Voxel Pine Forest (Framing Foreground + Background Silhouette)
    tree_coords = [
        (-4.6, -7.2, 4.8), (4.5, -7.6, 5.0),   # Foreground framing pines
        (-5.6, -2.2, 5.4), (5.4, -1.8, 5.2),   # Midground flanking pines
        (-6.2, 3.8, 6.2), (6.2, 4.2, 6.0),     # Background pines behind cabin
        (-3.8, 7.8, 6.6), (0.0, 8.5, 7.0), (3.8, 7.8, 6.4),
    ]
    for tx, ty, th in tree_coords:
        b.add_box("log", m_log, (tx, ty, th * 0.32), (0.62, 0.62, th * 0.64))
        b.add_box("pine", m_pine, (tx, ty, th * 0.58), (2.6, 2.6, 1.15))
        b.add_box("pine", m_pine, (tx, ty, th * 0.78), (1.9, 1.9, 1.05))
        b.add_box("pine", m_pine, (tx, ty, th * 0.96), (1.1, 1.1, 0.95))

    b.flush(bevel_width=0.007)

    # 5. Articulated Inward-Opening Carved Crimson Door (`prop_front_door`)
    # Pivot at left hinge (-0.52, 0.14, 0.02); +78 deg around Z swings INWARD into (+X, +Y) interior!
    door_pivot = bpy.data.objects.new("prop_front_door", None)
    door_pivot.location = (-0.52, 0.14, 0.02)
    door_pivot["asset_id"] = "cabin_wood_001"
    door_pivot["vsdl_instance_id"] = "cabin_wood_001.front_door"
    door_pivot["semantic_role"] = "interactive_door"
    col.objects.link(door_pivot)

    # UV-map door leaf with exact 16x32 `crimson_door` pixel panels!
    d_mesh = bpy.data.meshes.new("RedDoor_Leaf_Mesh")
    door_leaf = bpy.data.objects.new("RedDoor_Leaf", d_mesh)
    col.objects.link(door_leaf)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(1.04, 0.12, 2.08), verts=bm.verts)
    uv_l = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_l].uv = ((co.x / 1.04) + 0.5, (co.z / 2.08) + 0.5)
    bm.to_mesh(d_mesh)
    bm.free()
    door_leaf.location = (0.52, 0.0, 1.04)
    door_leaf.data.materials.append(m_door)
    door_leaf.parent = door_pivot

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.88, -0.09, 1.00))
    handle = bpy.context.active_object
    handle.name = "RedDoor_Handle"
    handle.scale = (0.09, 0.10, 0.18)
    bpy.ops.object.transform_apply(scale=True)
    handle.data.materials.append(m_brass)
    for c in list(handle.users_collection):
        c.objects.unlink(handle)
    col.objects.link(handle)
    handle.parent = door_pivot

    # 6. Cinematic Lighting Setup (Moonlight Rim + Street/Porch Lanterns + Volumetric Crimson Spotlight!)
    for lname, lpos, lcol, lenergy in [
        ("Street_Lantern_Light", (-1.20, -2.60, 1.85), (1.0, 0.72, 0.34), 95.0),
        ("Porch_WarmLight", (-0.82, -0.42, 2.15), (1.0, 0.74, 0.38), 85.0),
        ("Window_Glow_L", (-2.05, -0.35, 1.75), (1.0, 0.68, 0.30), 35.0),
        ("Window_Glow_R", (2.05, -0.35, 1.75), (1.0, 0.68, 0.30), 35.0),
    ]:
        ld = bpy.data.lights.new(lname, type="POINT")
        ld.energy = lenergy
        ld.color = lcol
        ld.shadow_soft_size = 0.25
        lo = bpy.data.objects.new(lname, ld)
        lo.location = lpos
        col.objects.link(lo)

    # Volumetric Crimson Spotlight (`Door_RedGlow_Light`) blasting god-rays OUT (`-Y`) through the doorway!
    red_spot = bpy.data.lights.new("Door_RedGlow_Light", type="SPOT")
    red_spot.energy = 55.0
    red_spot.color = (1.0, 0.10, 0.08)
    red_spot.spot_size = math.radians(68.0)
    red_spot.spot_blend = 0.45
    red_spot.shadow_soft_size = 0.20
    red_spot_obj = bpy.data.objects.new("Door_RedGlow_Light", red_spot)
    red_spot_obj.location = (0.0, 3.8, 1.55)
    # Point spotlight from interior (Y=+3.8) straight out doorway toward (0, -3.0, 1.0)
    aim_vec = Vector((0.0, -3.0, 1.0)) - red_spot_obj.location
    red_spot_obj.rotation_euler = aim_vec.to_track_quat("-Z", "Y").to_euler()
    red_spot_obj["semantic_role"] = "interactive_light"
    col.objects.link(red_spot_obj)

    # Crisp Cold Blue-Teal Moonlight (`SUN`) for Squared-Media Rim & Specular Puddle Reflections
    moon = bpy.data.lights.new("RainNight_Moon", type="SUN")
    moon.energy = 1.65
    moon.color = (0.52, 0.72, 1.0)
    moon_obj = bpy.data.objects.new("RainNight_Moon", moon)
    moon_obj.rotation_euler = (math.radians(52), math.radians(-24), math.radians(148))
    col.objects.link(moon_obj)

    scene.world = bpy.data.worlds.new("RainNight_World")
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.022, 0.036, 0.068, 1.0)
        bg.inputs[1].default_value = 0.75

    add_volumetric_mist_and_rain(col, fog_density=0.015, include_rain=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path.resolve()))
    return output_path


def main() -> int:
    chars_dir = PROJECT_ROOT / "assets" / "characters" / "humanoids"
    envs_dir = PROJECT_ROOT / "assets" / "environments" / "buildings"
    build_voxel_humanoid_v1(
        chars_dir / "boy_explorer_001.blend",
        "boy_explorer_001",
        jacket_colors=((0.66, 0.16, 0.15, 1.0), (0.80, 0.22, 0.20, 1.0)),
        pants_colors=((0.14, 0.20, 0.36, 1.0), (0.20, 0.27, 0.46, 1.0)),
        hair_color=(0.18, 0.11, 0.07, 1.0),
        eye_rgb=(0.16, 0.52, 0.92),
    )
    build_cabin_wood_001(envs_dir / "cabin_wood_001.blend")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
