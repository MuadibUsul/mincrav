"""Real 3D Stylized Anime Environment (`anime_shrine_forest_01`) & Katana Prop (`katana_shonen_01`) Builder.

Builds genuine 3D anime film sets with layered depth, DoF bokeh framing, painted anime cumulus sky dome,
vermilion Torii gate, stone shrine path, glowing stone lanterns (`tōrō`), cel-shaded maple/cedar canopy trees,
drifting autumn leaves, and a razor-sharp anime katana (`katana_shonen_01`) — ZERO flat wallpaper planes!

Host script runs portable `./runtime/blender/blender.exe` headless and registers assets in `assets/registry.json`.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict

from backend.config import AppConfig, PROJECT_ROOT, load_config
from backend.vsdl.models import AssetManifestModel


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_ANIME_SHRINE_FOREST_BLENDER_SCRIPT = r'''
import bpy
import bmesh
import json
import math
import random
import sys
from pathlib import Path
from mathutils import Vector, Euler

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
out_blend = Path(cfg["out_blend"])
project_root = Path(cfg["project_root"])
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from backend.lighting.npr_cel_shader import apply_ghibli_cel_shader, select_eevee_engine

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
select_eevee_engine(scene)

col = bpy.data.collections.new(cfg["collection_name"])
scene.collection.children.link(col)

def link_obj(obj, role="environment"):
    col.objects.link(obj)
    obj["semantic_role"] = role
    return obj

def make_cel_mat(name, base_rgba, shadow_rgba, hi_rgba=(1.08, 1.02, 0.92, 1.0), rim=0.20, thresh=0.38, brush_scale=0.0, brush_col=None):
    mat = bpy.data.materials.new(name=name)
    if brush_scale > 0.0 and brush_col is not None:
        def _painterly_base(nt):
            tc = nt.nodes.new("ShaderNodeTexCoord")
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (brush_scale, brush_scale, brush_scale * 0.45)
            nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
            ns = nt.nodes.new("ShaderNodeTexNoise")
            ns.inputs["Scale"].default_value = 3.5
            ns.inputs["Detail"].default_value = 4.0
            ns.inputs["Roughness"].default_value = 0.62
            nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
            cr = nt.nodes.new("ShaderNodeValToRGB")
            cr.color_ramp.elements[0].position = 0.38
            cr.color_ramp.elements[0].color = base_rgba
            cr.color_ramp.elements[1].position = 0.66
            cr.color_ramp.elements[1].color = brush_col
            nt.links.new(ns.outputs["Fac"], cr.inputs["Fac"])
            return cr.outputs["Color"]
        base_src = _painterly_base
    else:
        base_src = base_rgba
    apply_ghibli_cel_shader(
        bpy,
        mat,
        base_tex_or_rgba=base_src,
        shadow_tint=shadow_rgba,
        highlight_tint=hi_rgba,
        rim_strength=rim,
        shadow_threshold=thresh,
        mat_name=name,
    )
    return mat

def make_emissive_mat(name, rgba, strength=2.6):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat["vas_ao_upgraded"] = True
    mat["vas_npr_material"] = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = rgba
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat

# 1. Theatrical Hand-Painted Anime Palette (Naruto Shippuden / One Piece Wano Sunset Shrine Forest!)
mat_ground = make_cel_mat("Anime_MossGround", (0.14, 0.28, 0.16, 1.0), (0.36, 0.44, 0.64, 1.0), (1.14, 1.04, 0.80, 1.0), rim=0.06, thresh=0.35, brush_scale=0.65, brush_col=(0.24, 0.36, 0.14, 1.0))
mat_stone = make_cel_mat("Anime_ShrineStone", (0.56, 0.54, 0.50, 1.0), (0.44, 0.48, 0.68, 1.0), (1.12, 1.04, 0.92, 1.0), rim=0.14, thresh=0.40, brush_scale=1.8, brush_col=(0.44, 0.46, 0.40, 1.0))
mat_stone_dark = make_cel_mat("Anime_StoneDark", (0.34, 0.34, 0.38, 1.0), (0.40, 0.44, 0.64, 1.0), (1.08, 1.02, 0.94, 1.0), rim=0.14, thresh=0.42, brush_scale=2.2, brush_col=(0.24, 0.28, 0.26, 1.0))
mat_torii_red = make_cel_mat("Anime_ToriiVermilion", (0.84, 0.14, 0.08, 1.0), (0.42, 0.26, 0.46, 1.0), (1.20, 1.02, 0.80, 1.0), rim=0.30, thresh=0.38, brush_scale=1.2, brush_col=(0.66, 0.10, 0.07, 1.0))
mat_torii_black = make_cel_mat("Anime_ToriiLacquer", (0.08, 0.08, 0.13, 1.0), (0.48, 0.52, 0.72, 1.0), (1.28, 1.22, 1.15, 1.0), rim=0.35, thresh=0.45)
mat_bark = make_cel_mat("Anime_CedarBark", (0.26, 0.16, 0.11, 1.0), (0.38, 0.40, 0.60, 1.0), (1.12, 0.96, 0.80, 1.0), rim=0.18, thresh=0.40, brush_scale=2.8, brush_col=(0.16, 0.10, 0.08, 1.0))
mat_leaf_maple = make_cel_mat("Anime_MapleCrimson", (0.88, 0.22, 0.09, 1.0), (0.44, 0.24, 0.46, 1.0), (1.22, 1.06, 0.78, 1.0), rim=0.34, thresh=0.34, brush_scale=1.6, brush_col=(0.68, 0.12, 0.08, 1.0))
mat_leaf_gold = make_cel_mat("Anime_MapleGold", (0.96, 0.56, 0.10, 1.0), (0.54, 0.38, 0.48, 1.0), (1.22, 1.12, 0.82, 1.0), rim=0.32, thresh=0.34, brush_scale=1.5, brush_col=(0.82, 0.34, 0.08, 1.0))
mat_leaf_cedar = make_cel_mat("Anime_CedarEmerald", (0.10, 0.32, 0.20, 1.0), (0.34, 0.44, 0.68, 1.0), (1.16, 1.08, 0.82, 1.0), rim=0.26, thresh=0.36, brush_scale=1.4, brush_col=(0.06, 0.20, 0.16, 1.0))
mat_gold = make_cel_mat("Anime_ShrineGold", (0.94, 0.76, 0.24, 1.0), (0.58, 0.46, 0.42, 1.0), (1.26, 1.16, 0.94, 1.0), rim=0.38, thresh=0.42)
mat_rope = make_cel_mat("Anime_ShimenawaRope", (0.78, 0.66, 0.42, 1.0), (0.52, 0.44, 0.50, 1.0), (1.14, 1.06, 0.88, 1.0), rim=0.22, thresh=0.38)
mat_shide = make_emissive_mat("Anime_WhiteShide", (0.98, 0.96, 0.92, 1.0), strength=1.05)
mat_lantern_glow = make_emissive_mat("Anime_LanternCore", (1.0, 0.76, 0.30, 1.0), strength=4.8)

def add_box(name, loc, scale, rot=(0.0, 0.0, 0.0), mat=None, bevel=0.02, role="environment"):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=scale, verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, min(scale) * 0.22), segments=2, affect="EDGES")
    bm.to_mesh(mesh)
    bm.free()
    if mat:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot
    return link_obj(obj, role=role)

def add_cyl(name, loc, r1, r2, depth, segs=14, rot=(0.0, 0.0, 0.0), mat=None, role="environment"):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    bm.to_mesh(mesh)
    bm.free()
    if mat:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot
    return link_obj(obj, role=role)

# 2. Gently Sculpted 3D Mossy Terrain (flat cleared combat clearing in [-4..+4, -4..+5], rising hillsides outside!)
mesh_g = bpy.data.meshes.new("ShrineTerrain")
bm_g = bmesh.new()
bmesh.ops.create_grid(bm_g, x_segments=48, y_segments=48, size=28.0)
for v in bm_g.verts:
    x, y = v.co.x, v.co.y
    dist_path = abs(x)
    # Keep flat combat arena around (0, 0) and along the shrine path
    if dist_path < 3.4 and -5.0 <= y <= 14.0:
        z = 0.0
    else:
        edge = max(0.0, dist_path - 3.4) if -5.0 <= y <= 14.0 else max(0.0, math.hypot(x, max(0.0, abs(y - 4.0) - 9.0)) - 3.0)
        z = min(4.8, 0.18 * (edge ** 1.25)) + 0.25 * math.sin(x * 0.35) * math.cos(y * 0.32) * min(1.0, edge / 4.0)
        if y > 12.0:
            z += min(3.5, (y - 12.0) * 0.28)
    v.co.z = max(-0.02, z)
for f in bm_g.faces:
    f.smooth = True
bm_g.to_mesh(mesh_g)
bm_g.free()
mesh_g.materials.append(mat_ground)
obj_g = bpy.data.objects.new("ShrineTerrain", mesh_g)
link_obj(obj_g, role="environment")

# 3. Ancient Flagstone Shrine Walkway (flush top at z = 0.00m so characters stand cleanly without lateral push!)
rng = random.Random(108)
for idx_s in range(18):
    sy = -4.6 + idx_s * 0.88
    w_s = 2.6 + rng.uniform(-0.18, 0.18)
    add_box(f"Flagstone_{idx_s}", (rng.uniform(-0.08, 0.08), sy, -0.025), (w_s, 0.72, 0.05), (0.0, 0.0, rng.uniform(-0.04, 0.04)), mat_stone, bevel=0.015)
# Side curb stones
for side in (-1.0, 1.0):
    for idx_c in range(12):
        cy = -3.8 + idx_c * 1.25
        add_box(f"Curb_{'L' if side < 0 else 'R'}_{idx_c}", (side * 1.65, cy, 0.09), (0.28, 1.15, 0.20), (0.0, 0.0, 0.0), mat_stone_dark, bevel=0.03)

# 4. Monumental Vermilion Torii Gate (at y = +5.6m — iconic shonen duel backdrop!)
torii_y = 5.6
pillar_x = 2.05
pillar_h = 4.65
for side_lbl, sx in (("L", -pillar_x), ("R", pillar_x)):
    add_cyl(f"ToriiBase_{side_lbl}", (sx, torii_y, 0.32), 0.36, 0.31, 0.64, segs=12, mat=mat_torii_black)
    add_cyl(f"ToriiPillar_{side_lbl}", (sx, torii_y, 0.64 + pillar_h * 0.5), 0.25, 0.21, pillar_h, segs=16, rot=(0.0, math.radians(-2.2 if sx < 0 else 2.2), 0.0), mat=mat_torii_red)
# Nuki (lower crossbeam) + wedges
add_box("Torii_Nuki", (0.0, torii_y, 4.18), (5.55, 0.24, 0.32), mat=mat_torii_red, bevel=0.02)
add_box("Torii_Gakuzuka", (0.0, torii_y, 4.62), (0.42, 0.22, 0.62), mat=mat_torii_black, bevel=0.02)
add_box("Torii_PlaqueGold", (0.0, torii_y - 0.12, 4.62), (0.30, 0.04, 0.44), mat=mat_gold, bevel=0.01)
# Kasagi (iconic upturned anime top lintel!)
mesh_kas = bpy.data.meshes.new("Torii_Kasagi")
bm_k = bmesh.new()
bmesh.ops.create_grid(bm_k, x_segments=14, y_segments=2, size=1.0)
for v in bm_k.verts:
    u = v.co.x  # -1..1
    x = u * 3.35
    y = v.co.y * 0.28
    curve_z = 0.38 * (abs(u) ** 2.1)
    v.co = Vector((x, y, curve_z))
bmesh.ops.extrude_face_region(bm_k, geom=list(bm_k.faces))
for v in bm_k.verts:
    if v.index >= len(bm_k.verts) // 2:
        v.co.z += 0.34
bm_k.to_mesh(mesh_kas)
bm_k.free()
mesh_kas.materials.append(mat_torii_black)
obj_kas = bpy.data.objects.new("Torii_Kasagi", mesh_kas)
obj_kas.location = (0.0, torii_y, 4.92)
link_obj(obj_kas)
add_box("Torii_Shimaki", (0.0, torii_y, 4.90), (6.05, 0.42, 0.24), mat=mat_torii_red, bevel=0.03)

# Sacred Shimenawa braided rope + hanging white paper Shide zigzags across Torii crossbeam!
mesh_rope = bpy.data.meshes.new("Torii_Shimenawa")
bm_r = bmesh.new()
r_segs = 18
r_rings = []
for i_r in range(r_segs + 1):
    u = (i_r / float(r_segs)) * 2.0 - 1.0  # -1..1
    rx = u * 1.98
    rz = 3.92 - 0.30 * (1.0 - u * u)
    rad = 0.045 + 0.055 * (1.0 - abs(u))
    ring = []
    for k_r in range(8):
        ang = k_r * (math.tau / 8.0)
        ring.append(bm_r.verts.new((rx, torii_y - 0.14 + rad * math.cos(ang), rz + rad * math.sin(ang))))
    r_rings.append(ring)
for i_r in range(r_segs):
    for k_r in range(8):
        bm_r.faces.new((r_rings[i_r][k_r], r_rings[i_r][(k_r + 1) % 8], r_rings[i_r + 1][(k_r + 1) % 8], r_rings[i_r + 1][k_r]))
bm_r.to_mesh(mesh_rope)
bm_r.free()
mesh_rope.materials.append(mat_rope)
link_obj(bpy.data.objects.new("Torii_Shimenawa", mesh_rope))

for sh_i, sh_x in enumerate((-1.25, -0.45, 0.45, 1.25)):
    u = sh_x / 1.98
    sh_z = 3.92 - 0.30 * (1.0 - u * u) - 0.18
    add_box(f"Torii_Shide_{sh_i}", (sh_x, torii_y - 0.16, sh_z), (0.10, 0.02, 0.32), (0.0, math.radians(10 if sh_i % 2 == 0 else -10), 0.0), mat_shide, bevel=0.0)

# Stylized Volumetric Golden Sunbeam God-Ray Shafts slicing diagonally through Torii & maples!
mat_ray = bpy.data.materials.new("Anime_GoldenSunbeam")
mat_ray.use_nodes = True
mat_ray["vas_ao_upgraded"] = True
mat_ray["vas_npr_material"] = True
if hasattr(mat_ray, "surface_render_method"):
    try:
        mat_ray.surface_render_method = "BLENDED"
    except Exception:
        pass
nt_r = mat_ray.node_tree
nt_r.nodes.clear()
out_r = nt_r.nodes.new("ShaderNodeOutputMaterial")
tc_r = nt_r.nodes.new("ShaderNodeTexCoord")
sep_r = nt_r.nodes.new("ShaderNodeSeparateXYZ")
nt_r.links.new(tc_r.outputs["Generated"], sep_r.inputs["Vector"])
ramp_r = nt_r.nodes.new("ShaderNodeValToRGB")
ramp_r.color_ramp.elements[0].position = 0.0
ramp_r.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
e_r1 = ramp_r.color_ramp.elements.new(0.45)
e_r1.color = (0.14, 0.14, 0.14, 1.0)
ramp_r.color_ramp.elements[-1].position = 1.0
ramp_r.color_ramp.elements[-1].color = (0.0, 0.0, 0.0, 1.0)
nt_r.links.new(sep_r.outputs["X"], ramp_r.inputs["Fac"])
em_r = nt_r.nodes.new("ShaderNodeEmission")
em_r.inputs["Color"].default_value = (1.0, 0.84, 0.48, 1.0)
em_r.inputs["Strength"].default_value = 1.8
tr_r = nt_r.nodes.new("ShaderNodeBsdfTransparent")
mx_r = nt_r.nodes.new("ShaderNodeMixShader")
nt_r.links.new(ramp_r.outputs["Color"], mx_r.inputs["Fac"])
nt_r.links.new(tr_r.outputs["BSDF"], mx_r.inputs[1])
nt_r.links.new(em_r.outputs["Emission"], mx_r.inputs[2])
nt_r.links.new(mx_r.outputs["Shader"], out_r.inputs["Surface"])

for ray_i, (rx, ry, rz, rw, rh) in enumerate(((-1.3, 3.6, 3.1, 1.5, 6.2), (0.9, 4.8, 3.4, 1.9, 6.8), (2.4, 2.5, 2.9, 1.2, 5.5))):
    m_ray = bpy.data.meshes.new(f"Sunbeam_{ray_i}")
    bm_ry = bmesh.new()
    bmesh.ops.create_grid(bm_ry, x_segments=1, y_segments=1, size=0.5)
    for v in bm_ry.verts:
        v.co.x *= rw
        v.co.y *= rh
    bm_ry.to_mesh(m_ray)
    bm_ry.free()
    m_ray.materials.append(mat_ray)
    o_ray = bpy.data.objects.new(f"Sunbeam_{ray_i}", m_ray)
    o_ray.location = (rx, ry, rz)
    o_ray.rotation_euler = (math.radians(82.0), math.radians(-26.0), math.radians(-12.0))
    o_ray.visible_shadow = False
    link_obj(o_ray, role="vfx_atmosphere")

# Lush stylized anime grass tufts lining the mossy stone curbs!
grass_rng = random.Random(303)
mesh_gr = bpy.data.meshes.new("ShrineGrassTufts")
bm_gr = bmesh.new()
for side in (-1.0, 1.0):
    for g_i in range(42):
        gx = side * grass_rng.uniform(1.80, 4.20)
        gy = grass_rng.uniform(-3.5, 10.5)
        for b_i in range(3):
            h_g = grass_rng.uniform(0.18, 0.42)
            w_g = grass_rng.uniform(0.035, 0.065)
            lean_x = grass_rng.uniform(-0.10, 0.10)
            lean_y = grass_rng.uniform(-0.08, 0.08)
            v0 = bm_gr.verts.new((gx - w_g, gy, 0.0))
            v1 = bm_gr.verts.new((gx + w_g, gy, 0.0))
            v2 = bm_gr.verts.new((gx + lean_x, gy + lean_y, h_g))
            bm_gr.faces.new((v0, v1, v2))
bm_gr.to_mesh(mesh_gr)
bm_gr.free()
mesh_gr.materials.append(mat_leaf_cedar)
o_gr = bpy.data.objects.new("ShrineGrassTufts", mesh_gr)
o_gr.visible_shadow = False
link_obj(o_gr, role="environment")

# Second distant Torii Gate up the slope at y = +11.2m for deep spatial parallax!
for side_lbl, sx in (("L", -1.65), ("R", 1.65)):
    add_cyl(f"ToriiFarPillar_{side_lbl}", (sx, 11.2, 2.3), 0.20, 0.17, 4.2, segs=12, mat=mat_torii_red)
add_box("ToriiFar_Nuki", (0.0, 11.2, 3.65), (4.5, 0.20, 0.26), mat=mat_torii_red, bevel=0.02)
add_box("ToriiFar_Kasagi", (0.0, 11.2, 4.25), (5.0, 0.38, 0.28), mat=mat_torii_black, bevel=0.03)

# 5. Glowing Stone Lanterns (`Tōrō`) lining the shrine path
for l_idx, (lx, ly) in enumerate([(-2.35, 2.1), (2.35, 2.1), (-2.55, 7.6), (2.55, 7.6)]):
    add_box(f"LanternBase_{l_idx}", (lx, ly, 0.14), (0.62, 0.62, 0.28), mat=mat_stone_dark, bevel=0.03)
    add_cyl(f"LanternPost_{l_idx}", (lx, ly, 0.72), 0.15, 0.13, 0.90, segs=8, mat=mat_stone)
    add_box(f"LanternMid_{l_idx}", (lx, ly, 1.24), (0.56, 0.56, 0.14), mat=mat_stone_dark, bevel=0.02)
    add_box(f"LanternGlow_{l_idx}", (lx, ly, 1.48), (0.28, 0.28, 0.34), mat=mat_lantern_glow, bevel=0.01)
    # 4 corner pillars around firebox
    for cx in (-0.17, 0.17):
        for cy in (-0.17, 0.17):
            add_box(f"LanternBar_{l_idx}_{cx}_{cy}", (lx + cx, ly + cy, 1.48), (0.06, 0.06, 0.36), mat=mat_stone_dark, bevel=0.005)
    add_cyl(f"LanternRoof_{l_idx}", (lx, ly, 1.82), 0.48, 0.10, 0.32, segs=4, rot=(0.0, 0.0, math.radians(45.0)), mat=mat_stone_dark)

# 6. Stylized 3D Anime Maple & Cedar Trees (layered cel-shaded canopy puffs!)
def add_anime_tree(name, tx, ty, tz, height, foliage_mat, seed_i):
    trng = random.Random(seed_i)
    # Tapered organic curved trunk
    add_cyl(f"{name}_Trunk", (tx, ty, tz + height * 0.42), height * 0.072, height * 0.034, height * 0.84, segs=10, rot=(trng.uniform(-0.07, 0.07), trng.uniform(-0.07, 0.07), 0.0), mat=mat_bark)
    # Layered anime cloud-like foliage clusters
    clusters = [
        (0.0, 0.0, height * 0.92, height * 0.34),
        (-height * 0.22, height * 0.08, height * 0.76, height * 0.26),
        (height * 0.24, -height * 0.06, height * 0.78, height * 0.27),
        (0.05, height * 0.20, height * 0.68, height * 0.24),
        (-0.08, -height * 0.18, height * 0.84, height * 0.22),
    ]
    for ci, (ox, oy, oz, rad) in enumerate(clusters):
        mesh_f = bpy.data.meshes.new(f"{name}_Foliage_{ci}")
        bm_f = bmesh.new()
        bmesh.ops.create_icosphere(bm_f, subdivisions=2, radius=rad)
        for v in bm_f.verts:
            # Slightly flatten canopy clusters like hand-painted anime foliage clumps
            v.co.z *= 0.64
            wob = 1.0 + 0.14 * math.sin(v.co.x * 5.0 + seed_i) * math.cos(v.co.y * 5.0 + ci)
            v.co *= wob
        for f in bm_f.faces:
            f.smooth = True
        bm_f.to_mesh(mesh_f)
        bm_f.free()
        mesh_f.materials.append(foliage_mat)
        fo = bpy.data.objects.new(f"{name}_Foliage_{ci}", mesh_f)
        fo.location = (tx + ox, ty + oy, tz + oz)
        link_obj(fo)

tree_specs = [
    (-4.6, 2.8, 0.15, 5.8, mat_leaf_maple, 11),
    (4.8, 3.2, 0.15, 6.2, mat_leaf_gold, 22),
    (-5.4, 7.2, 0.35, 7.2, mat_leaf_cedar, 33),
    (5.2, 7.6, 0.35, 6.8, mat_leaf_maple, 44),
    (-3.8, 10.6, 0.50, 7.6, mat_leaf_gold, 55),
    (4.0, 11.4, 0.55, 7.8, mat_leaf_cedar, 66),
    (-7.5, 5.0, 0.80, 8.2, mat_leaf_cedar, 77),
    (7.6, 5.2, 0.80, 8.0, mat_leaf_cedar, 88),
    (-5.0, -1.6, 0.25, 5.5, mat_leaf_maple, 99),
    (5.2, -1.8, 0.25, 5.6, mat_leaf_gold, 101),
]
for idx_t, (tx, ty, tz, th, fmat, tseed) in enumerate(tree_specs):
    add_anime_tree(f"AnimeTree_{idx_t}", tx, ty, tz, th, fmat, tseed)

# 7. Drifting 3D Autumn Maple Leaves suspended in golden air (anime atmosphere!)
leaf_rng = random.Random(777)
mesh_leaves = bpy.data.meshes.new("DriftingMapleLeaves")
bm_l = bmesh.new()
for i_l in range(75):
    lx = leaf_rng.uniform(-4.2, 4.2)
    ly = leaf_rng.uniform(-2.0, 7.5)
    lz = leaf_rng.uniform(0.35, 3.6)
    sc = leaf_rng.uniform(0.035, 0.075)
    yaw = leaf_rng.uniform(0.0, math.tau)
    pitch = leaf_rng.uniform(-0.8, 0.8)
    rot_m = Euler((pitch, leaf_rng.uniform(-0.6, 0.6), yaw)).to_matrix()
    pts = [
        Vector((0.0, -sc, 0.0)),
        Vector((sc * 0.72, 0.0, 0.0)),
        Vector((0.0, sc * 1.15, 0.0)),
        Vector((-sc * 0.72, 0.0, 0.0)),
    ]
    vs = [bm_l.verts.new(Vector((lx, ly, lz)) + (rot_m @ p)) for p in pts]
    bm_l.faces.new(vs)
bm_l.to_mesh(mesh_leaves)
bm_l.free()
mesh_leaves.materials.append(mat_leaf_maple)
obj_leaves = bpy.data.objects.new("DriftingMapleLeaves", mesh_leaves)
obj_leaves.visible_shadow = False
link_obj(obj_leaves, role="vfx_atmosphere")

# 8. Stylized Painted Anime Sky Dome (Makoto Shinkai / One Piece golden-azure gradient + stylized clouds!)
mesh_sky = bpy.data.meshes.new("AnimeSkyDome")
bm_sky = bmesh.new()
bmesh.ops.create_uvsphere(bm_sky, u_segments=32, v_segments=16, radius=68.0)
for f in bm_sky.faces:
    f.smooth = True
bm_sky.to_mesh(mesh_sky)
bm_sky.free()
mat_sky = bpy.data.materials.new("Anime_SkyGradient")
mat_sky.use_nodes = True
mat_sky["vas_ao_upgraded"] = True
mat_sky["vas_npr_material"] = True
nt_s = mat_sky.node_tree
nt_s.nodes.clear()
out_s = nt_s.nodes.new("ShaderNodeOutputMaterial")
tc_s = nt_s.nodes.new("ShaderNodeTexCoord")
sep_s = nt_s.nodes.new("ShaderNodeSeparateXYZ")
nt_s.links.new(tc_s.outputs["Generated"], sep_s.inputs["Vector"])
ramp_s = nt_s.nodes.new("ShaderNodeValToRGB")
ramp_s.color_ramp.elements[0].position = 0.48
ramp_s.color_ramp.elements[0].color = (1.0, 0.74, 0.44, 1.0)  # Golden anime horizon
e_mid = ramp_s.color_ramp.elements.new(0.62)
e_mid.color = (0.44, 0.72, 0.96, 1.0)  # Luminous azure mid-sky
ramp_s.color_ramp.elements[-1].position = 0.92
ramp_s.color_ramp.elements[-1].color = (0.12, 0.34, 0.76, 1.0)  # Deep cobalt zenith
nt_s.links.new(sep_s.outputs["Z"], ramp_s.inputs["Fac"])
# Add stylized billowing anime clouds using Noise -> sharp cel ColorRamp
noise_c = nt_s.nodes.new("ShaderNodeTexNoise")
noise_c.inputs["Scale"].default_value = 3.2
noise_c.inputs["Detail"].default_value = 3.0
nt_s.links.new(tc_s.outputs["Generated"], noise_c.inputs["Vector"])
cloud_ramp = nt_s.nodes.new("ShaderNodeValToRGB")
cloud_ramp.color_ramp.elements[0].position = 0.56
cloud_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
cloud_ramp.color_ramp.elements[1].position = 0.62
cloud_ramp.color_ramp.elements[1].color = (0.85, 0.85, 0.85, 1.0)
nt_s.links.new(noise_c.outputs["Fac"], cloud_ramp.inputs["Fac"])
mix_sky = nt_s.nodes.new("ShaderNodeMix")
mix_sky.data_type = "RGBA"
nt_s.links.new(cloud_ramp.outputs["Color"], mix_sky.inputs[0])
nt_s.links.new(ramp_s.outputs["Color"], mix_sky.inputs[6])
mix_sky.inputs[7].default_value = (1.0, 0.95, 0.86, 1.0)
em_s = nt_s.nodes.new("ShaderNodeEmission")
em_s.inputs["Strength"].default_value = 1.05
nt_s.links.new(mix_sky.outputs[2], em_s.inputs["Color"])
nt_s.links.new(em_s.outputs["Emission"], out_s.inputs["Surface"])
mesh_sky.materials.append(mat_sky)
obj_sky = bpy.data.objects.new("AnimeSkyDome", mesh_sky)
obj_sky.visible_shadow = False
link_obj(obj_sky, role="sky_dome")

out_blend.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend.resolve()))
print("ANIME_SCENE_SAVED:", out_blend)
'''


_ANIME_KATANA_BLENDER_SCRIPT = r'''
import bpy
import bmesh
import json
import math
import sys
from pathlib import Path
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
out_blend = Path(cfg["out_blend"])
project_root = Path(cfg["project_root"])
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from backend.lighting.npr_cel_shader import apply_ghibli_cel_shader, attach_silhouette_ink_outline, select_eevee_engine

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
select_eevee_engine(scene)

mat_blade = bpy.data.materials.new("Katana_Blade")
apply_ghibli_cel_shader(bpy, mat_blade, (0.86, 0.90, 0.96, 1.0), (0.36, 0.44, 0.62, 1.0), (1.35, 1.38, 1.45, 1.0), rim_strength=0.45, shadow_threshold=0.42, mat_name="Katana_Blade")
mat_gold = bpy.data.materials.new("Katana_TsubaGold")
apply_ghibli_cel_shader(bpy, mat_gold, (0.92, 0.72, 0.20, 1.0), (0.55, 0.42, 0.34, 1.0), (1.25, 1.18, 0.94, 1.0), rim_strength=0.35, shadow_threshold=0.40, mat_name="Katana_TsubaGold")
mat_grip = bpy.data.materials.new("Katana_TsukaWrap")
apply_ghibli_cel_shader(bpy, mat_grip, (0.12, 0.14, 0.22, 1.0), (0.48, 0.50, 0.68, 1.0), (1.15, 1.15, 1.25, 1.0), rim_strength=0.22, shadow_threshold=0.40, mat_name="Katana_TsukaWrap")

# Origin = right at grip center (`+Z` along blade tip, slight katana sori curve toward `+Y`)
# 1. Tsuka (wrapped hilt: z = -0.20 to +0.06)
mesh_h = bpy.data.meshes.new("Katana_Hilt")
bm_h = bmesh.new()
bmesh.ops.create_cone(bm_h, cap_ends=True, segments=10, radius1=0.018, radius2=0.017, depth=0.26)
for v in bm_h.verts:
    v.co.x *= 0.72
    v.co.z -= 0.07
bm_h.to_mesh(mesh_h)
bm_h.free()
mesh_h.materials.append(mat_grip)
obj_h = bpy.data.objects.new("Katana_Hilt", mesh_h)
scene.collection.objects.link(obj_h)

# 2. Tsuba (handguard disc at z = +0.065)
mesh_t = bpy.data.meshes.new("Katana_Tsuba")
bm_t = bmesh.new()
bmesh.ops.create_cone(bm_t, cap_ends=True, segments=16, radius1=0.044, radius2=0.044, depth=0.012)
for v in bm_t.verts:
    v.co.x *= 0.85
    v.co.z += 0.066
bm_t.to_mesh(mesh_t)
bm_t.free()
mesh_t.materials.append(mat_gold)
obj_t = bpy.data.objects.new("Katana_Tsuba", mesh_t)
scene.collection.objects.link(obj_t)

# 3. Curved Razor Katana Blade (z = +0.072 to +0.92, sleek sori curve!)
mesh_b = bpy.data.meshes.new("Katana_Blade")
bm_b = bmesh.new()
segs = 14
rings = []
for i in range(segs + 1):
    u = i / float(segs)
    z = 0.072 + u * 0.84
    curve_y = 0.028 * (u ** 2.0)
    w_back = 0.016 * (1.0 - 0.35 * u) if u < 0.92 else 0.002
    thick = 0.0055 * (1.0 - 0.45 * u) if u < 0.92 else 0.001
    # Sharp diamond-wedge blade cross-section (`+Y` = razor edge, `-Y` = spine)
    ring = [
        bm_b.verts.new((0.0, curve_y + w_back, z)),          # razor edge
        bm_b.verts.new((thick, curve_y - w_back * 0.25, z)), # right ridge
        bm_b.verts.new((thick * 0.55, curve_y - w_back, z)), # right spine
        bm_b.verts.new((-thick * 0.55, curve_y - w_back, z)),# left spine
        bm_b.verts.new((-thick, curve_y - w_back * 0.25, z)),# left ridge
    ]
    rings.append(ring)
for i in range(segs):
    r0, r1 = rings[i], rings[i + 1]
    n = len(r0)
    for k in range(n):
        bm_b.faces.new((r0[k], r0[(k + 1) % n], r1[(k + 1) % n], r1[k]))
bm_b.faces.new(reversed(rings[0]))
bm_b.faces.new(rings[-1])
bm_b.to_mesh(mesh_b)
bm_b.free()
mesh_b.materials.append(mat_blade)
obj_b = bpy.data.objects.new("Katana_Blade", mesh_b)
scene.collection.objects.link(obj_b)
attach_silhouette_ink_outline(bpy, obj_b, ink_rgba=(0.06, 0.06, 0.10, 1.0), thickness=0.0028)

out_blend.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend.resolve()))
print("ANIME_KATANA_SAVED:", out_blend)
'''


def build_anime_shrine_forest_scene(
    *,
    asset_id: str = "anime_shrine_forest_01",
    project_root: Path = PROJECT_ROOT,
    config: AppConfig | None = None,
) -> Dict[str, Any]:
    """Build real 3D stylized anime shrine forest environment `.blend` and register in `assets/registry.json`."""
    cfg = config or load_config(root=project_root)
    blender_exe = cfg.blender_executable(project_root)
    env_dir = (project_root / "assets" / "environments" / asset_id).resolve()
    env_dir.mkdir(parents=True, exist_ok=True)
    blend_path = env_dir / f"{asset_id}.blend"
    rel_blend = blend_path.relative_to(project_root.resolve()).as_posix()

    with tempfile.TemporaryDirectory(prefix="anime_scene_") as td:
        td_p = Path(td)
        cfg_p = td_p / "cfg.json"
        scr_p = td_p / "build_scene.py"
        cfg_p.write_text(
            json.dumps(
                {
                    "out_blend": str(blend_path),
                    "project_root": str(project_root.resolve()),
                    "collection_name": f"Env_{asset_id}",
                }
            ),
            encoding="utf-8",
        )
        scr_p.write_text(_ANIME_SHRINE_FOREST_BLENDER_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(scr_p), "--", str(cfg_p)],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        if proc.returncode != 0 or not blend_path.is_file():
            raise RuntimeError(f"Anime 3D scene build failed (exit {proc.returncode}):\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")

    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "environment",
        "version": "1.0.0",
        "uri": f"asset://environments/{asset_id}@1.0.0",
        "file_path": rel_blend,
        "format": "blend",
        "content_sha256": _sha256_file(blend_path),
        "bounds_m": [28.0, 28.0, 12.0],
        "capabilities": ["anime_3d_stylized", "torii_shrine", "cel_shaded"],
        "dependencies": [],
        "anchors": {
            "duel_center": {"position": [0.0, 0.0, 0.0]},
            "torii_gate": {"position": [0.0, 5.6, 0.0]},
            "path_entry": {"position": [0.0, -3.5, 0.0]},
        },
        "tags": ["anime", "shonen", "shrine", "torii", "forest", "3d_stylized", "cel"],
        "license": {"type": "CC0-1.0", "commercial_use": True},
        "provenance": {
            "source": "anime_3d_scene_builder",
            "author": "MC-AutoStudio Anime 3D Scene Builder",
            "evidence_uri": f"procedural://{asset_id}",
        },
    }
    AssetManifestModel.model_validate(manifest)
    reg_dir = project_root.resolve() / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / f"{asset_id}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (env_dir / "asset.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def build_anime_katana_prop(
    *,
    asset_id: str = "katana_shonen_01",
    project_root: Path = PROJECT_ROOT,
    config: AppConfig | None = None,
) -> Dict[str, Any]:
    """Build sleek cel-shaded anime katana `.blend` prop and register in `assets/registry.json`."""
    cfg = config or load_config(root=project_root)
    blender_exe = cfg.blender_executable(project_root)
    prop_dir = (project_root / "assets" / "props" / asset_id).resolve()
    prop_dir.mkdir(parents=True, exist_ok=True)
    blend_path = prop_dir / f"{asset_id}.blend"
    rel_blend = blend_path.relative_to(project_root.resolve()).as_posix()

    with tempfile.TemporaryDirectory(prefix="anime_katana_") as td:
        td_p = Path(td)
        cfg_p = td_p / "cfg.json"
        scr_p = td_p / "build_katana.py"
        cfg_p.write_text(
            json.dumps({"out_blend": str(blend_path), "project_root": str(project_root.resolve())}),
            encoding="utf-8",
        )
        scr_p.write_text(_ANIME_KATANA_BLENDER_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(scr_p), "--", str(cfg_p)],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        if proc.returncode != 0 or not blend_path.is_file():
            raise RuntimeError(f"Anime katana build failed (exit {proc.returncode}):\n{proc.stdout[-600:]}\n{proc.stderr[-600:]}")

    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "prop",
        "version": "1.0.0",
        "uri": f"asset://props/{asset_id}@1.0.0",
        "file_path": rel_blend,
        "format": "blend",
        "content_sha256": _sha256_file(blend_path),
        "bounds_m": [0.09, 0.12, 1.12],
        "capabilities": ["handheld_weapon", "katana", "cel_shaded"],
        "dependencies": [],
        "anchors": {"grip": {"position": [0.0, 0.0, 0.0]}},
        "tags": ["anime", "shonen", "katana", "sword", "weapon", "cel"],
        "archetype": "sword",
        "physics": {
            "category": "balanced_1h",
            "mass_kg": 1.1,
            "com_dist_m": 0.28,
            "length_m": 1.12,
            "grip_hands": 1,
            "default_strike_speed_m_s": 16.0,
        },
        "license": {"type": "CC0-1.0", "commercial_use": True},
        "provenance": {
            "source": "anime_3d_scene_builder",
            "author": "MC-AutoStudio Anime 3D Scene Builder",
            "evidence_uri": f"procedural://{asset_id}",
        },
    }
    AssetManifestModel.model_validate(manifest)
    reg_dir = project_root.resolve() / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / f"{asset_id}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (prop_dir / "asset.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
