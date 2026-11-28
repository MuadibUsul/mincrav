"""2.5D Deformable Hand-Drawn Puppet Rig Builder (`rig_25d_deform_v1`).

Converts clean hand-drawn RGBA character parts (`torso.png`, `arm_L.png`, `arm_R.png`,
`leg_L.png`, `leg_R.png`, `ear_L.png`, `ear_R.png`, `tail.png`, `face_*.png`) into a
Blender 5.3 `.blend` character asset with:
1. High-density (`20x24`) subdivided deformable meshes per part with Dual-Quaternion
   (`use_deform_preserve_volume = True`) multi-bone skinning (`arm -> forearm` curved elbows,
   `tail_1 -> tail_2 -> tail_3` S-wave tail, `pelvis -> torso` squash-and-stretch, `leg -> shin`).
2. Automatic foreground shoulder seam feathering (`arm_L.png`) so the closed upper-inner
   outline blends seamlessly into the torso fur (eliminating Moho's closed-line seam).
3. Un-mirrored 2D UV Face Atlas (`VAS_FaceAtlas_Mapping`) compatible with `executor.py`
   `expression_keyframes`, `lip_sync_frames`, and natural periodic blinks.
4. Invisible-to-camera Ground Shadow Proxy so the 2.5D character casts a real soft contact
   shadow onto `Stage25D_ShadowFloor`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.rig_factory.uv_face_atlas import (
    DEFAULT_ATLAS_GRID,
    DEFAULT_FACE_SLOTS,
    build_uv_face_atlas,
    resolve_expression_tile,
)

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,60}$")


@dataclass
class Rig25DResult:
    asset_id: str
    uri: str
    mode: str
    archetype: str
    blend_path: str
    thumbnail_path: str
    vertex_count: int
    has_uv_face_atlas: bool
    manifest: Dict[str, Any]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _feather_foreground_shoulder_seam(src_png: Path, dst_png: Path) -> Path:
    """Softly blend away the closed dark outline on the upper-inner shoulder cap of `arm_L.png`
    so the foreground arm melts cleanly into the torso fur."""
    import numpy as np
    from PIL import Image

    img = Image.open(src_png).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    h, w, _ = arr.shape
    ys, xs = np.mgrid[0:h, 0:w]
    u = xs / float(max(1, w - 1))
    v = ys / float(max(1, h - 1))

    # Upper-inner shoulder cap region of `arm_L.png` (top-left corner overlapping torso)
    # Feather alpha smoothly near top-left boundary and neutralize dark cap ink inside `u < 0.56, v < 0.25`.
    cap_mask = np.clip((0.56 - u) / 0.22, 0.0, 1.0) * np.clip((0.25 - v) / 0.12, 0.0, 1.0)
    rgb = arr[..., :3] / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    is_dark_ink = np.clip((0.36 - luma) / 0.14, 0.0, 1.0)

    # Replace upper-inner cap dark ink with warm orange fur (#DE913B) and softly feather edge alpha
    ink_blend = cap_mask * is_dark_ink
    arr[..., 0] = arr[..., 0] * (1.0 - ink_blend) + 222.0 * ink_blend
    arr[..., 1] = arr[..., 1] * (1.0 - ink_blend) + 145.0 * ink_blend
    arr[..., 2] = arr[..., 2] * (1.0 - ink_blend) + 59.0 * ink_blend

    edge_fade = 1.0 - 0.65 * np.clip((0.46 - u) / 0.24, 0.0, 1.0) * np.clip((0.20 - v) / 0.12, 0.0, 1.0)
    arr[..., 3] = np.clip(arr[..., 3] * edge_fade, 0.0, 255.0)

    dst_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(dst_png, format="PNG")
    return dst_png


class Rig25DPuppetForge:
    """Host-side orchestrator building `rig_25d_deform_v1` characters in headless Blender 5.3."""

    def __init__(self, project_root: Path = PROJECT_ROOT, blender_exe: Optional[Path] = None) -> None:
        self.project_root = project_root.resolve()
        self.blender_exe = blender_exe or (self.project_root / "runtime" / "blender" / "blender.exe")

    def forge_25d_character(
        self,
        asset_id: str,
        parts_dir: Path,
        faces_dir: Optional[Path] = None,
        face_images: Optional[Dict[str, Path]] = None,
        height_m: float = 1.38,
        tags: Optional[List[str]] = None,
        commercial_use: bool = True,
    ) -> Rig25DResult:
        if not _SAFE_ID_RE.match(asset_id):
            raise ValueError(f"Invalid character asset_id: {asset_id!r}")
        pdir = Path(parts_dir).resolve()
        if not pdir.is_dir():
            raise FileNotFoundError(f"Parts directory not found: {pdir}")

        char_dir = self.project_root / "assets" / "characters" / "npr" / asset_id
        prep_dir = char_dir / "parts_prepared"
        prep_dir.mkdir(parents=True, exist_ok=True)

        required_parts = ("torso.png", "arm_L.png", "arm_R.png", "leg_L.png", "leg_R.png", "ear_L.png", "ear_R.png", "tail.png")
        for pname in required_parts:
            src_p = pdir / pname
            if not src_p.is_file():
                raise FileNotFoundError(f"Missing 2.5D part PNG {pname!r} in {pdir}")
            dst_p = prep_dir / pname
            if pname == "arm_L.png":
                _feather_foreground_shoulder_seam(src_p, dst_p)
            elif src_p != dst_p:
                shutil.copy2(src_p, dst_p)

        atlas_png: Optional[Path] = None
        atlas_meta: Optional[Path] = None
        if face_images or faces_dir:
            atlas_png = char_dir / f"{asset_id}_face_atlas.png"
            atlas_meta = char_dir / f"{asset_id}_face_atlas.json"
            # Preserve exact hand-drawn head outline & whiskers (`feather_head_rim=False`)!
            build_uv_face_atlas(
                face_images=face_images if face_images else Path(faces_dir),  # type: ignore[arg-type]
                out_png=atlas_png,
                meta_out=atlas_meta,
                tile_size=512,
                feather_head_rim=False,
            )

        out_blend = char_dir / f"{asset_id}.blend"
        out_thumb = self.project_root / "assets" / "thumbnails" / f"{asset_id}.png"
        meta_out = char_dir / "npr_build_meta.json"

        cmd = [
            str(self.blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--asset-id",
            asset_id,
            "--parts-dir",
            str(prep_dir),
            "--height-m",
            str(float(height_m)),
            "--blend-out",
            str(out_blend),
            "--thumb-out",
            str(out_thumb),
            "--meta-out",
            str(meta_out),
        ]
        if atlas_png is not None and atlas_meta is not None:
            cmd.extend(["--face-atlas", str(atlas_png), "--face-meta", str(atlas_meta)])

        proc = subprocess.run(
            cmd,
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not out_blend.is_file():
            raise RuntimeError(f"2.5D Puppet Forge failed: {proc.stdout[-800:]} {proc.stderr[-800:]}")

        meta = json.loads(meta_out.read_text(encoding="utf-8")) if meta_out.is_file() else {}
        bounds_m = meta.get("bounds_m") or [1.05, 0.25, float(height_m)]
        rel_blend = out_blend.relative_to(self.project_root).as_posix()

        capabilities = ["locomotion", "npr_cel", "rig_25d_deform", "spring_ears_tail", "weapon_sockets"]
        if atlas_png is not None:
            capabilities.append("uv_face_atlas")

        manifest: Dict[str, Any] = {
            "asset_id": asset_id,
            "type": "character",
            "version": "1.0.0",
            "uri": f"asset://characters/{asset_id}@1.0.0",
            "file_path": rel_blend,
            "format": "blend",
            "content_sha256": _sha256_file(out_blend),
            "rig_profile": "rig_25d_deform_v1",
            "archetype": "puppet_25d_ghibli",
            "bounds_m": [round(float(x), 3) for x in bounds_m],
            "capabilities": capabilities,
            "dependencies": [],
            "anchors": {
                "hand_r": {"bone": "forearm_r", "position": [0.36, 0.0, 0.40]},
                "hand_l": {"bone": "forearm_l", "position": [-0.36, 0.0, 0.40]},
                "head": {"bone": "head", "position": [0.0, 0.0, float(height_m) * 0.78]},
            },
            "tags": tags or ["2.5d", "ghibli", "hand_drawn", "rig_25d_deform", asset_id],
            "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
            "provenance": {
                "source": "rig_25d_puppet_forge",
                "author": "MC-AutoStudio 2.5D Puppet Forge",
                "evidence_uri": pdir.name,
            },
        }

        reg_dir = self.project_root / "assets" / "registry"
        reg_dir.mkdir(parents=True, exist_ok=True)
        (reg_dir / f"{asset_id}.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        idx_file = reg_dir / "index.json"
        idx_data = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.is_file() else {"version": "1.0.0", "assets": []}
        idx_data["assets"] = [a for a in idx_data.get("assets", []) if a.get("asset_id") != asset_id] + [manifest]
        idx_file.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")

        return Rig25DResult(
            asset_id=asset_id,
            uri=manifest["uri"],
            mode="rig_25d_parts",
            archetype="puppet_25d_ghibli",
            blend_path=rel_blend,
            thumbnail_path=out_thumb.relative_to(self.project_root).as_posix() if out_thumb.is_file() else "",
            vertex_count=int(meta.get("vertex_count", 0)),
            has_uv_face_atlas=atlas_png is not None,
            manifest=manifest,
        )


def _capsule_dist_sq(p: Tuple[float, float, float], a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    px, py, pz = p
    ax, ay, az = a
    bx, by, bz = b
    abx, aby, abz = bx - ax, by - ay, bz - az
    len2 = abx * abx + aby * aby + abz * abz
    if len2 <= 1e-8:
        dx, dy, dz = px - ax, py - ay, pz - az
        return dx * dx + dy * dy + dz * dz
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / len2))
    cx, cy, cz = ax + t * abx, ay + t * aby, az + t * abz
    dx, dy, dz = px - cx, py - cy, pz - cz
    return dx * dx + dy * dy + dz * dz


def _make_25d_part_material(bpy_mod: Any, name: str, png_path: Path) -> Any:
    mat = bpy_mod.data.materials.new(name=name)
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "BLENDED"
        except Exception:
            pass
    mat["vas_ao_upgraded"] = True
    mat["vas_npr_material"] = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    img = bpy_mod.data.images.load(str(png_path.resolve()), check_existing=True)
    try:
        img.pack()
    except Exception:
        pass
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "CLIP"
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _create_subdivided_part_plane(
    bpy_mod: Any,
    bmesh_mod: Any,
    name: str,
    center: Tuple[float, float, float],
    width_m: float,
    height_m: float,
    mat: Any,
    arm_obj: Any,
    bone_segs: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], float]],
    col: Any,
    nx: int = 20,
    nz: int = 24,
    uv_max: Tuple[float, float] = (1.0, 1.0),
) -> Any:
    """Build an un-mirrored `nx x nz` subdivided UV mesh facing `-Y` (`u=0` at `+X`, `u=max` at `-X`)."""
    mesh = bpy_mod.data.meshes.new(f"{name}_Mesh")
    bm = bmesh_mod.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    cx, cy, cz = center
    hw, hh = width_m * 0.5, height_m * 0.5
    u_lim, v_lim = uv_max

    grid_vs: List[List[Any]] = []
    for iz in range(nz + 1):
        vz = iz / float(nz)
        z = cz - hh + vz * height_m
        row: List[Any] = []
        for ix in range(nx + 1):
            ux = ix / float(nx)
            # `ux=0` at `+X` (viewer left when yaw=180), `ux=1` at `-X` (viewer right)
            x = cx + hw - ux * width_m
            row.append(bm.verts.new((x, cy, z)))
        grid_vs.append(row)

    for iz in range(nz):
        for ix in range(nx):
            v00 = grid_vs[iz][ix]
            v10 = grid_vs[iz][ix + 1]
            v11 = grid_vs[iz + 1][ix + 1]
            v01 = grid_vs[iz + 1][ix]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True
            uvs = (
                ((ix / float(nx)) * u_lim, (iz / float(nz)) * v_lim),
                (((ix + 1) / float(nx)) * u_lim, (iz / float(nz)) * v_lim),
                (((ix + 1) / float(nx)) * u_lim, ((iz + 1) / float(nz)) * v_lim),
                ((ix / float(nx)) * u_lim, ((iz + 1) / float(nz)) * v_lim),
            )
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)

    obj = bpy_mod.data.objects.new(name, mesh)
    obj.visible_shadow = False
    col.objects.link(obj)

    for bname in bone_segs:
        obj.vertex_groups.new(name=bname)
    for v_idx, v in enumerate(mesh.vertices):
        pt = (float(v.co.x), float(v.co.y), float(v.co.z))
        if len(bone_segs) == 1:
            only_b = next(iter(bone_segs))
            obj.vertex_groups[only_b].add([v_idx], 1.0, "REPLACE")
        else:
            scores: List[Tuple[str, float]] = []
            for bname, (a, b, rad) in bone_segs.items():
                d2 = _capsule_dist_sq(pt, a, b)
                sig = max(0.03, rad)
                scores.append((bname, math.exp(-d2 / (sig * sig))))
            tot = sum(w for _, w in scores) or 1.0
            for bname, w in scores:
                if w / tot > 0.002:
                    obj.vertex_groups[bname].add([v_idx], w / tot, "REPLACE")

    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_deform_preserve_volume = True
    obj.parent = arm_obj
    return obj


def _blender_build_25d_puppet_cli(argv: List[str]) -> int:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    from backend.lighting.npr_cel_shader import (
        configure_npr_color_management,
        select_eevee_engine,
        setup_ghibli_stage_lighting,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--parts-dir", required=True)
    parser.add_argument("--height-m", type=float, default=1.38)
    parser.add_argument("--face-atlas", default="")
    parser.add_argument("--face-meta", default="")
    parser.add_argument("--blend-out", required=True)
    parser.add_argument("--thumb-out", required=True)
    parser.add_argument("--meta-out", required=True)
    args = parser.parse_args(argv)

    parts_dir = Path(args.parts_dir).resolve()
    s = float(args.height_m) / 613.0  # Moho reference pixel height -> meters (`Z = 0` at soles!)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Char_{args.asset_id}")
    bpy.context.scene.collection.children.link(col)

    # 1. Build Screen-Plane `rig_25d_deform_v1` Armature (all bones align_roll `(0,-1,0)` -> `axis 2` is pure XZ rotation!)
    arm_data = bpy.data.armatures.new(f"{args.asset_id}_rig")
    arm = bpy.data.objects.new(f"{args.asset_id}_rig", arm_data)
    arm["rig_profile"] = "rig_25d_deform_v1"
    arm["asset_id"] = args.asset_id
    col.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    bone_pts: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {}

    def add_b(
        name: str,
        h_px: Tuple[float, float],
        t_px: Tuple[float, float],
        parent: Optional[str] = None,
        connect: bool = False,
    ) -> None:
        # `px` coords: `(x_viewer_left_pos, z_above_soles)`
        hp = (h_px[0] * s, 0.0, h_px[1] * s)
        tp = (t_px[0] * s, 0.0, t_px[1] * s)
        b = eb.new(name)
        b.head = hp
        b.tail = tp
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        b.align_roll(Vector((0.0, -1.0, 0.0)))
        bone_pts[name] = (hp, tp)

    add_b("root", (0, 0), (0, 75))
    add_b("pelvis", (0, 145), (0, 235), "root")
    add_b("torso", (0, 235), (0, 410), "pelvis", True)
    add_b("neck", (0, 410), (0, 435), "torso", True)
    add_b("head", (0, 435), (0, 600), "neck", True)

    add_b("ear_r", (75, 515), (125, 595), "head")
    add_b("ear_l", (-75, 515), (-125, 595), "head")

    # Viewer left (`+X`) = `arm_r -> forearm_r`, Viewer right (`-X`) = `arm_l -> forearm_l`
    add_b("arm_r", (112, 370), (140, 260), "torso")
    add_b("forearm_r", (140, 260), (96, 150), "arm_r", True)
    add_b("arm_l", (-102, 365), (-132, 260), "torso")
    add_b("forearm_l", (-132, 260), (-98, 155), "arm_l", True)

    add_b("leg_r", (68, 175), (72, 85), "pelvis")
    add_b("shin_r", (72, 85), (78, 0), "leg_r", True)
    add_b("leg_l", (-68, 175), (-72, 85), "pelvis")
    add_b("shin_l", (-72, 85), (-78, 0), "leg_l", True)

    # 3-segment flexible tail extending out to viewer right (`-X`)
    add_b("tail_1", (-30, 200), (-120, 205), "pelvis")
    add_b("tail_2", (-120, 205), (-210, 210), "tail_1", True)
    add_b("tail_3", (-210, 210), (-300, 215), "tail_2", True)

    # Compatibility dummy bones
    add_b("brow_l", (-35, 505), (-35, 520), "head")
    add_b("brow_r", (35, 505), (35, 520), "head")
    add_b("eye_l", (-35, 485), (-35, 500), "head")
    add_b("eye_r", (35, 485), (35, 500), "head")
    add_b("mouth", (0, 440), (0, 455), "head")

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"

    def _seg(bname: str, rad_px: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float]:
        hp, tp = bone_pts[bname]
        return (hp, tp, rad_px * s)

    # 2. Build Painter-Ordered Subdivided 2.5D Part Meshes (`-0.024m` back -> `+0.024m` front)
    total_verts = 0

    def add_part(
        obj_name: str,
        png_name: str,
        cx_px: float,
        cz_px: float,
        w_px: float,
        h_px: float,
        y_layer: float,
        segs: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], float]],
    ) -> Any:
        nonlocal total_verts
        mat = _make_25d_part_material(bpy, f"{args.asset_id}_{obj_name}_Mat", parts_dir / png_name)
        o = _create_subdivided_part_plane(
            bpy,
            bmesh,
            f"{args.asset_id}_{obj_name}",
            (cx_px * s, y_layer, cz_px * s),
            w_px * s,
            h_px * s,
            mat,
            arm,
            segs,
            col,
        )
        total_verts += len(o.data.vertices)
        return o

    # Back -> Front layering matching `Build_BossCat_Rig.lua`
    add_part("Tail", "tail.png", -165.0, 208.0, 305.3, 83.5, -0.024, {"tail_1": _seg("tail_1", 72), "tail_2": _seg("tail_2", 72), "tail_3": _seg("tail_3", 72)})
    add_part("LegR", "leg_R.png", 68.0, 114.3, 139.1, 228.7, -0.016, {"leg_r": _seg("leg_r", 68), "shin_r": _seg("shin_r", 64)})
    add_part("LegL", "leg_L.png", -68.0, 114.0, 139.9, 227.9, -0.014, {"leg_l": _seg("leg_l", 68), "shin_l": _seg("shin_l", 64)})
    add_part("ArmR", "arm_R.png", 108.0, 264.0, 138.1, 259.0, -0.008, {"arm_r": _seg("arm_r", 78), "forearm_r": _seg("forearm_r", 72)})
    add_part("Torso", "torso.png", 0.0, 264.3, 301.0, 336.2, 0.000, {"pelvis": _seg("pelvis", 125), "torso": _seg("torso", 135)})
    add_part("EarR", "ear_R.png", 92.0, 545.0, 125.1, 128.7, 0.008, {"ear_r": _seg("ear_r", 80)})
    add_part("EarL", "ear_L.png", -94.0, 546.0, 126.9, 135.0, 0.009, {"ear_l": _seg("ear_l", 80)})

    # 3. UV Face Atlas Plane (`y = +0.016m`)
    has_atlas = False
    if args.face_atlas and Path(args.face_atlas).is_file():
        slot_map = dict(DEFAULT_FACE_SLOTS)
        grid = list(DEFAULT_ATLAS_GRID)
        if args.face_meta and Path(args.face_meta).is_file():
            mj = json.loads(Path(args.face_meta).read_text(encoding="utf-8"))
            if isinstance(mj.get("slots"), dict):
                slot_map = mj["slots"]
            if isinstance(mj.get("grid"), list) and len(mj["grid"]) == 2:
                grid = [int(mj["grid"][0]), int(mj["grid"][1])]
        cols, rows = max(1, grid[0]), max(1, grid[1])

        f_mat = bpy.data.materials.new(f"{args.asset_id}_UVFaceAtlas_Mat")
        f_mat.use_nodes = True
        if hasattr(f_mat, "surface_render_method"):
            try:
                f_mat.surface_render_method = "BLENDED"
            except Exception:
                pass
        f_mat["vas_ao_upgraded"] = True
        f_mat["vas_npr_material"] = True
        f_mat["vas_uv_face_atlas"] = True
        f_mat["vas_face_slots_json"] = json.dumps(slot_map)
        f_mat["vas_face_grid"] = [cols, rows]

        fnt = f_mat.node_tree
        fnt.nodes.clear()
        fout = fnt.nodes.new("ShaderNodeOutputMaterial")
        tc = fnt.nodes.new("ShaderNodeTexCoord")
        mp = fnt.nodes.new("ShaderNodeMapping")
        mp.name = "VAS_FaceAtlas_Mapping"
        mp.vector_type = "POINT"
        c0, r0 = resolve_expression_tile("glare", slot_map)
        mp.inputs["Location"].default_value = (c0 / float(cols), (rows - 1 - r0) / float(rows), 0.0)

        fimg = bpy.data.images.load(str(Path(args.face_atlas).resolve()), check_existing=True)
        try:
            fimg.pack()
        except Exception:
            pass
        ftex = fnt.nodes.new("ShaderNodeTexImage")
        ftex.image = fimg
        ftex.extension = "CLIP"
        femis = fnt.nodes.new("ShaderNodeEmission")
        femis.inputs["Strength"].default_value = 1.0
        ftrans = fnt.nodes.new("ShaderNodeBsdfTransparent")
        fmix = fnt.nodes.new("ShaderNodeMixShader")
        fnt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        fnt.links.new(mp.outputs["Vector"], ftex.inputs["Vector"])
        fnt.links.new(ftex.outputs["Color"], femis.inputs["Color"])
        fnt.links.new(ftex.outputs["Alpha"], fmix.inputs["Fac"])
        fnt.links.new(ftrans.outputs["BSDF"], fmix.inputs[1])
        fnt.links.new(femis.outputs["Emission"], fmix.inputs[2])
        fnt.links.new(fmix.outputs["Shader"], fout.inputs["Surface"])

        f_obj = _create_subdivided_part_plane(
            bpy,
            bmesh,
            f"{args.asset_id}_FaceAtlas",
            (0.0, 0.016, 454.3 * s),
            349.6 * s,
            349.6 * s,
            f_mat,
            arm,
            {"head": _seg("head", 200)},
            col,
            nx=12,
            nz=12,
            uv_max=(1.0 / float(cols), 1.0 / float(rows)),
        )
        f_obj["vas_uv_face_decal"] = True
        total_verts += len(f_obj.data.vertices)
        has_atlas = True

    # Foreground Arm_L (`y = +0.024m`, feathered shoulder seamlessly overlapping torso!)
    add_part("ArmL", "arm_L.png", -102.0, 262.0, 137.3, 251.9, 0.024, {"arm_l": _seg("arm_l", 78), "forearm_l": _seg("forearm_l", 72)})

    # 4. Invisible-to-camera Ground Shadow Proxy (casts soft contact shadow onto `Stage25D_ShadowFloor`)
    sh_mesh = bpy.data.meshes.new(f"{args.asset_id}_ShadowProxy_Mesh")
    bm_sh = bmesh.new()
    bmesh.ops.create_uvsphere(bm_sh, u_segments=14, v_segments=10, radius=1.0)
    for v in bm_sh.verts:
        v.co.x *= 0.34 * (args.height_m / 1.38)
        v.co.y *= 0.24 * (args.height_m / 1.38)
        v.co.z = v.co.z * (0.48 * (args.height_m / 1.38)) + (0.52 * (args.height_m / 1.38))
    bm_sh.to_mesh(sh_mesh)
    bm_sh.free()
    sh_obj = bpy.data.objects.new(f"{args.asset_id}_ShadowProxy", sh_mesh)
    sh_obj.visible_camera = False
    sh_obj.visible_glossy = False
    sh_obj.visible_diffuse = False
    sh_obj.visible_transmission = False
    sh_obj.visible_shadow = True
    col.objects.link(sh_obj)
    sh_vg = sh_obj.vertex_groups.new(name="pelvis")
    sh_vg.add(list(range(len(sh_mesh.vertices))), 1.0, "REPLACE")
    sh_mod = sh_obj.modifiers.new(name="Armature", type="ARMATURE")
    sh_mod.object = arm
    sh_obj.parent = arm

    blend_out = Path(args.blend_out).resolve()
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    # 5. Render studio thumbnail
    scene = bpy.context.scene
    select_eevee_engine(scene)
    scene.render.resolution_x = 400
    scene.render.resolution_y = 250
    configure_npr_color_management(bpy, scene, style_profile="ghibli_cel_2d")
    setup_ghibli_stage_lighting(bpy, scene, preset_id="daylight_clear")
    cam_d = bpy.data.cameras.new("ThumbCam")
    cam_d.lens = 45.0
    cam_o = bpy.data.objects.new("ThumbCam", cam_d)
    cam_o.location = (0.0, 2.35, args.height_m * 0.56)
    cam_o.rotation_euler = (Vector((0.0, 0.0, args.height_m * 0.52)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    thumb_out = Path(args.thumb_out).resolve()
    thumb_out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(thumb_out)
    bpy.ops.render.render(write_still=True)

    meta = {
        "asset_id": args.asset_id,
        "rig_profile": "rig_25d_deform_v1",
        "vertex_count": total_verts,
        "bounds_m": [round(1.05 * (args.height_m / 1.38), 4), 0.25, round(float(args.height_m), 4)],
        "has_uv_face_atlas": has_atlas,
    }
    Path(args.meta_out).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    cli_args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    raise SystemExit(_blender_build_25d_puppet_cli(cli_args))
