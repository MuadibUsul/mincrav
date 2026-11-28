"""Zero-Hand-Drawing NPR Character Forge (`npr_character_forge.py`).

Builds unified `npr_biped_v1` `.blend` characters with:
1. `mode="procedural_organic"`: Offline zero-key Blender Voxel-Remesh + Smooth organic
   single-mesh body (zero interior shoulder/neck seams), Dual-Quaternion Armature
   (`use_deform_preserve_volume = True`), Ghibli 3-band Cel Shader + Inverted-Hull
   Silhouette Ink Outline, secondary spring bones (`ear_l/r`, `tail_1..3`), and optional
   2D UV Face Atlas (`uv_face_atlas.py`).
2. `mode="import_glb"`: Normalizes any local `.glb` character mesh, auto-skins onto
   `npr_biped_v1`, upgrades materials to Ghibli Cel Shader + Ink Outline.
3. `mode="tripo3d"`: Calls `Tripo3DClient` to convert a 2D portrait into `.glb`, then
   runs the `import_glb` rigging & cel-shading pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,60}$")


@dataclass
class NPRForgeResult:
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


class NPRCharacterForge:
    """Host-side orchestrator invoking headless Blender 5.3 to forge NPR characters."""

    def __init__(self, project_root: Path = PROJECT_ROOT, blender_exe: Optional[Path] = None) -> None:
        self.project_root = project_root.resolve()
        self.blender_exe = blender_exe or (self.project_root / "runtime" / "blender" / "blender.exe")

    def forge_character(
        self,
        asset_id: str,
        mode: str = "procedural_organic",
        archetype: str = "chubby_cat",
        glb_path: Optional[Path] = None,
        concept_image: Optional[Path] = None,
        parts_dir: Optional[Path] = None,
        faces_dir: Optional[Path] = None,
        face_images: Optional[Dict[str, Path]] = None,
        height_m: float = 1.38,
        outline_thickness: float = 0.0085,
        tags: Optional[List[str]] = None,
        commercial_use: bool = True,
        tripo_api_key: str = "",
        tripo_api_base: str = "https://api.tripo3d.ai/v2/openapi",
        tripo_model_version: str = "v2.5-20250123",
    ) -> NPRForgeResult:
        if not _SAFE_ID_RE.match(asset_id):
            raise ValueError(f"Invalid character asset_id: {asset_id!r}")
        if mode not in ("procedural_organic", "import_glb", "tripo3d", "rig_25d_parts"):
            raise ValueError(f"Unsupported forge mode: {mode!r}")

        if mode == "rig_25d_parts":
            if parts_dir is None:
                raise ValueError("mode='rig_25d_parts' requires parts_dir")
            from backend.rig_factory.rig_25d_puppet import Rig25DPuppetForge

            r25 = Rig25DPuppetForge(project_root=self.project_root, blender_exe=self.blender_exe).forge_25d_character(
                asset_id=asset_id,
                parts_dir=Path(parts_dir),
                faces_dir=Path(faces_dir) if faces_dir else None,
                face_images=face_images,
                height_m=height_m,
                tags=tags,
                commercial_use=commercial_use,
            )
            return NPRForgeResult(
                asset_id=r25.asset_id,
                uri=r25.uri,
                mode=r25.mode,
                archetype=r25.archetype,
                blend_path=r25.blend_path,
                thumbnail_path=r25.thumbnail_path,
                vertex_count=r25.vertex_count,
                has_uv_face_atlas=r25.has_uv_face_atlas,
                manifest=r25.manifest,
            )

        char_dir = self.project_root / "assets" / "characters" / "npr" / asset_id
        char_dir.mkdir(parents=True, exist_ok=True)
        out_blend = char_dir / f"{asset_id}.blend"
        out_thumb = self.project_root / "assets" / "thumbnails" / f"{asset_id}.png"
        meta_out = char_dir / "npr_build_meta.json"

        resolved_glb: Optional[Path] = None
        provenance_source = f"npr_character_forge_{mode}"
        if mode == "tripo3d":
            if concept_image is None:
                raise ValueError("mode='tripo3d' requires concept_image")
            from backend.config import load_config
            from backend.rig_factory.tripo3d_adapter import Tripo3DClient

            eff_key = tripo_api_key
            eff_base = tripo_api_base
            eff_ver = tripo_model_version
            if not eff_key:
                try:
                    cfg = load_config(root=self.project_root)
                    eff_key = cfg.mesh3d.tripo_api_key
                    eff_base = cfg.mesh3d.tripo_api_base
                    eff_ver = cfg.mesh3d.tripo_model_version
                except Exception:
                    pass
            client = Tripo3DClient(api_key=eff_key, api_base=eff_base, model_version=eff_ver)
            resolved_glb = char_dir / f"{asset_id}_tripo.glb"
            client.generate_glb_from_image(Path(concept_image), resolved_glb)
        elif mode == "import_glb":
            if glb_path is None:
                raise ValueError("mode='import_glb' requires glb_path")
            resolved_glb = Path(glb_path).resolve()
            if not resolved_glb.is_file():
                raise FileNotFoundError(f"GLB file not found: {resolved_glb}")

        atlas_png: Optional[Path] = None
        atlas_meta_json: Optional[Path] = None
        if face_images or faces_dir:
            from backend.rig_factory.uv_face_atlas import build_uv_face_atlas

            atlas_png = char_dir / f"{asset_id}_face_atlas.png"
            atlas_meta_json = char_dir / f"{asset_id}_face_atlas.json"
            build_uv_face_atlas(
                face_images=face_images if face_images else Path(faces_dir),  # type: ignore[arg-type]
                out_png=atlas_png,
                meta_out=atlas_meta_json,
            )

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
            "--mode",
            "import_glb" if resolved_glb is not None else "procedural_organic",
            "--archetype",
            archetype,
            "--height-m",
            str(float(height_m)),
            "--outline-thickness",
            str(float(outline_thickness)),
            "--blend-out",
            str(out_blend),
            "--thumb-out",
            str(out_thumb),
            "--meta-out",
            str(meta_out),
        ]
        if resolved_glb is not None:
            cmd.extend(["--glb-path", str(resolved_glb)])
        if atlas_png is not None and atlas_meta_json is not None:
            cmd.extend(["--face-atlas", str(atlas_png), "--face-meta", str(atlas_meta_json)])

        proc = subprocess.run(
            cmd,
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            timeout=150,
            check=False,
        )
        if proc.returncode != 0 or not out_blend.is_file():
            raise RuntimeError(f"NPR Character Forge failed: {proc.stdout[-800:]} {proc.stderr[-800:]}")

        meta = json.loads(meta_out.read_text(encoding="utf-8")) if meta_out.is_file() else {}
        has_atlas = bool(meta.get("has_uv_face_atlas", atlas_png is not None))
        bounds_m = meta.get("bounds_m") or [0.82, 0.68, float(height_m)]
        rel_blend = out_blend.relative_to(self.project_root).as_posix()

        capabilities = ["locomotion", "npr_cel", "spring_ears_tail", "weapon_sockets"]
        if has_atlas:
            capabilities.append("uv_face_atlas")

        manifest: Dict[str, Any] = {
            "asset_id": asset_id,
            "type": "character",
            "version": "1.0.0",
            "uri": f"asset://characters/{asset_id}@1.0.0",
            "file_path": rel_blend,
            "format": "blend",
            "content_sha256": _sha256_file(out_blend),
            "rig_profile": "npr_biped_v1",
            "archetype": archetype,
            "bounds_m": [round(float(x), 3) for x in bounds_m],
            "capabilities": capabilities,
            "dependencies": [],
            "anchors": {
                "hand_r": {"bone": "forearm_r", "position": meta.get("hand_r_pos", [0.38, 0.0, 0.42])},
                "hand_l": {"bone": "forearm_l", "position": meta.get("hand_l_pos", [-0.38, 0.0, 0.42])},
                "head": {"bone": "head", "position": meta.get("head_pos", [0.0, 0.0, float(height_m) * 0.80])},
            },
            "tags": tags or ["npr", "cel_shaded", "ghibli", archetype, asset_id],
            "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
            "provenance": {
                "source": provenance_source,
                "author": "MC-AutoStudio NPR Character Forge",
                "evidence_uri": str(resolved_glb.name) if resolved_glb else f"procedural://{archetype}",
            },
        }

        reg_dir = self.project_root / "assets" / "registry"
        reg_dir.mkdir(parents=True, exist_ok=True)
        (reg_dir / f"{asset_id}.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        idx_file = reg_dir / "index.json"
        if idx_file.is_file():
            idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        else:
            idx_data = {"version": "1.0.0", "assets": []}
        idx_data["assets"] = [a for a in idx_data.get("assets", []) if a.get("asset_id") != asset_id] + [manifest]
        idx_file.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")

        return NPRForgeResult(
            asset_id=asset_id,
            uri=manifest["uri"],
            mode=mode,
            archetype=archetype,
            blend_path=rel_blend,
            thumbnail_path=out_thumb.relative_to(self.project_root).as_posix() if out_thumb.is_file() else "",
            vertex_count=int(meta.get("vertex_count", 0)),
            has_uv_face_atlas=has_atlas,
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


def _add_ellipsoid_to_bmesh(
    bm: Any,
    bmesh_mod: Any,
    center: Tuple[float, float, float],
    radii: Tuple[float, float, float],
    rot_xyz_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_segs: int = 24,
    v_segs: int = 16,
) -> None:
    from mathutils import Euler, Matrix  # type: ignore[import-not-found]

    mat = (
        Matrix.Translation(center)
        @ Euler((math.radians(rot_xyz_deg[0]), math.radians(rot_xyz_deg[1]), math.radians(rot_xyz_deg[2])), "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((radii[0], radii[1], radii[2], 1.0))
    )
    bmesh_mod.ops.create_uvsphere(bm, u_segments=u_segs, v_segments=v_segs, radius=1.0, matrix=mat)


def _add_cone_ear_to_bmesh(
    bm: Any,
    bmesh_mod: Any,
    base: Tuple[float, float, float],
    tip: Tuple[float, float, float],
    base_rx: float,
    base_ry: float,
) -> None:
    from mathutils import Matrix, Vector  # type: ignore[import-not-found]

    bv = Vector(base)
    tv = Vector(tip)
    axis = tv - bv
    length = max(0.04, axis.length)
    mid = (bv + tv) * 0.5
    quat = axis.normalized().to_track_quat("Z", "Y")
    mat = Matrix.Translation(mid) @ quat.to_matrix().to_4x4() @ Matrix.Diagonal((base_rx, base_ry, 1.0, 1.0))
    bmesh_mod.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=20,
        radius1=1.0,
        radius2=0.14,
        depth=length,
        matrix=mat,
    )


def _paint_boss_cat_fur_colors(mesh: Any, h_scale: float) -> None:
    """Paint clean Ghibli warm orange fur, cream belly/paws, pink inner ears & chestnut tabby stripes."""
    attr = mesh.color_attributes.new(name="NPR_FurColor", type="BYTE_COLOR", domain="CORNER")
    # Linear equivalents of Boss Cat palette (#E0963E orange, #F7ECD4 cream, #9C4D1B stripe, #DCA189 ear inner)
    orange_fur = (0.74, 0.32, 0.052, 1.0)
    cream_fur = (0.93, 0.84, 0.64, 1.0)
    stripe_fur = (0.33, 0.085, 0.015, 1.0)
    ear_inner = (0.76, 0.36, 0.25, 1.0)

    verts = mesh.vertices
    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            v = verts[mesh.loops[loop_idx].vertex_index]
            x = float(v.co.x) / h_scale
            y = float(v.co.y) / h_scale
            z = float(v.co.z) / h_scale

            col = orange_fur

            # Cream paws (front hands & lower feet)
            if z < 0.095:
                col = cream_fur
            elif abs(x) > 0.31 and z < 0.43:
                col = cream_fur
            # Soft cream belly patch on front torso (+Y)
            elif y > 0.14 and 0.33 < z < 0.78:
                belly_d = (x / 0.21) ** 2 + ((z - 0.54) / 0.21) ** 2
                if belly_d < 1.0:
                    col = cream_fur

            # Pink inner ear front face
            if z > 1.24 and abs(x) > 0.08 and y > 0.005:
                col = ear_inner

            # Chestnut tabby stripes on arms, thighs, back, tail & crown
            if col == orange_fur:
                # Tail rings along -Y / Z
                if y < -0.25:
                    band = math.sin((abs(y) + (z - 0.32) * 0.8) * 34.0)
                    if band > 0.42:
                        col = stripe_fur
                # Forehead crown M-stripes
                elif z > 1.21 and y > 0.02 and abs(x) < 0.12:
                    if math.cos(x * 78.0) > 0.48:
                        col = stripe_fur
                # Arm & leg lateral tiger stripes
                elif abs(x) > 0.24 and 0.14 < z < 0.84:
                    if math.sin(z * 42.0) > 0.52:
                        col = stripe_fur
                # Back shoulder stripes
                elif y < -0.14 and 0.44 < z < 0.86:
                    if math.sin(z * 32.0) > 0.58:
                        col = stripe_fur

            attr.data[loop_idx].color = col


def _assign_capsule_skin_weights(
    mesh_obj: Any,
    arm_obj: Any,
    bone_segments: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], float]],
    archetype: str,
) -> None:
    """Assign smooth multi-bone Dual-Quaternion weights by capsule distance + anatomical region masks."""
    for bname in bone_segments:
        if mesh_obj.vertex_groups.get(bname) is None:
            mesh_obj.vertex_groups.new(name=bname)

    h_ref = max(0.5, max((v.co.z for v in mesh_obj.data.vertices), default=1.38))
    for v_idx, v in enumerate(mesh_obj.data.vertices):
        pt = (float(v.co.x), float(v.co.y), float(v.co.z))
        x_n, y_n, z_n = pt[0] / h_ref, pt[1] / h_ref, pt[2] / h_ref

        # Partition `chubby_cat` cleanly at natural joint boundaries (no hard thigh/belly step cuts!)
        allowed: Optional[set[str]] = None
        if archetype == "chubby_cat":
            if z_n > 0.85 and x_n < -0.07:
                allowed = {"ear_l", "head"}
            elif z_n > 0.85 and x_n > 0.07:
                allowed = {"ear_r", "head"}
            elif y_n < -0.17 and z_n < 0.52:
                allowed = {"tail_1", "tail_2", "tail_3", "pelvis"}
            elif x_n < -0.22:
                allowed = {"arm_l", "forearm_l"} if z_n < 0.50 else {"arm_l", "forearm_l", "torso"}
            elif x_n > 0.22:
                allowed = {"arm_r", "forearm_r"} if z_n < 0.50 else {"arm_r", "forearm_r", "torso"}
            elif z_n < 0.27:
                allowed = {"leg_l", "shin_l", "pelvis"} if x_n < 0.0 else {"leg_r", "shin_r", "pelvis"}
            else:
                allowed = {"pelvis", "torso", "neck", "head"}

        scores: List[Tuple[str, float]] = []
        for bname, (a, b, radius) in bone_segments.items():
            if allowed is not None and bname not in allowed:
                continue
            d2 = _capsule_dist_sq(pt, a, b)
            sig = max(0.035, radius)
            w = math.exp(-d2 / (sig * sig))
            if w > 1e-4:
                scores.append((bname, w))

        if not scores:
            candidates = allowed if allowed is not None else bone_segments.keys()
            for bname in candidates:
                if bname not in bone_segments:
                    continue
                a, b, _radius = bone_segments[bname]
                d2 = _capsule_dist_sq(pt, a, b)
                scores.append((bname, 1.0 / (d2 + 1e-4)))

        scores.sort(key=lambda kv: kv[1], reverse=True)
        top = scores[:3]
        total_w = sum(w for _, w in top) or 1.0
        for bname, w in top:
            mesh_obj.vertex_groups[bname].add([v_idx], w / total_w, "REPLACE")

    arm_mod = mesh_obj.modifiers.get("Armature")
    if arm_mod is None:
        arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_deform_preserve_volume = True
    mesh_obj.parent = arm_obj


def _build_npr_armature(
    bpy_mod: Any,
    asset_id: str,
    archetype: str,
    height_m: float,
    col: Any,
) -> Tuple[Any, Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], float]], Tuple[float, float, float], Tuple[float, float, float]]:
    from mathutils import Vector  # type: ignore[import-not-found]

    s = float(height_m) / 1.38 if archetype == "chubby_cat" else float(height_m) / 1.72
    arm_data = bpy_mod.data.armatures.new(f"{asset_id}_rig")
    arm = bpy_mod.data.objects.new(f"{asset_id}_rig", arm_data)
    arm["rig_profile"] = "npr_biped_v1"
    arm["asset_id"] = asset_id
    col.objects.link(arm)
    bpy_mod.context.view_layer.objects.active = arm
    bpy_mod.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    bone_segments: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], float]] = {}

    def add_b(
        name: str,
        h_pt: Tuple[float, float, float],
        t_pt: Tuple[float, float, float],
        parent: Optional[str] = None,
        connect: bool = False,
        roll_z: Tuple[float, float, float] = (0, -1, 0),
        weight_radius: float = 0.0,
    ) -> None:
        hs = (h_pt[0] * s, h_pt[1] * s, h_pt[2] * s)
        ts = (t_pt[0] * s, t_pt[1] * s, t_pt[2] * s)
        b = eb.new(name)
        b.head = hs
        b.tail = ts
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        b.align_roll(Vector(roll_z))
        if weight_radius > 0.0:
            bone_segments[name] = (hs, ts, weight_radius * s)

    if archetype == "chubby_cat":
        add_b("root", (0, 0, 0), (0, 0, 0.16))
        add_b("pelvis", (0, 0, 0.34), (0, 0, 0.44), "root", weight_radius=0.22)
        add_b("torso", (0, 0, 0.42), (0, 0, 0.86), "pelvis", weight_radius=0.26)
        add_b("neck", (0, 0, 0.86), (0, 0, 0.92), "torso", True, weight_radius=0.14)
        add_b("head", (0, 0, 0.92), (0, 0, 1.32), "neck", True, weight_radius=0.24)
        add_b("ear_l", (-0.13, 0.01, 1.24), (-0.21, 0.02, 1.44), "head", False, (0, -1, 0), weight_radius=0.075)
        add_b("ear_r", (0.13, 0.01, 1.24), (0.21, 0.02, 1.44), "head", False, (0, -1, 0), weight_radius=0.075)

        add_b("arm_l", (-0.33, 0.0, 0.80), (-0.40, 0.0, 0.58), "torso", False, (0, 1, 0), weight_radius=0.105)
        add_b("forearm_l", (-0.40, 0.0, 0.58), (-0.42, 0.02, 0.37), "arm_l", True, (0, 1, 0), weight_radius=0.10)
        add_b("arm_r", (0.33, 0.0, 0.80), (0.40, 0.0, 0.58), "torso", False, (0, 1, 0), weight_radius=0.105)
        add_b("forearm_r", (0.40, 0.0, 0.58), (0.42, 0.02, 0.37), "arm_r", True, (0, 1, 0), weight_radius=0.10)

        add_b("leg_l", (-0.17, 0.0, 0.34), (-0.17, 0.0, 0.17), "pelvis", False, (0, 1, 0), weight_radius=0.115)
        add_b("shin_l", (-0.17, 0.0, 0.17), (-0.17, 0.02, 0.0), "leg_l", True, (0, 1, 0), weight_radius=0.11)
        add_b("leg_r", (0.17, 0.0, 0.34), (0.17, 0.0, 0.17), "pelvis", False, (0, 1, 0), weight_radius=0.115)
        add_b("shin_r", (0.17, 0.0, 0.17), (0.17, 0.02, 0.0), "leg_r", True, (0, 1, 0), weight_radius=0.11)

        add_b("tail_1", (0.0, -0.24, 0.36), (0.0, -0.44, 0.34), "pelvis", False, (0, 0, 1), weight_radius=0.085)
        add_b("tail_2", (0.0, -0.44, 0.34), (0.0, -0.60, 0.44), "tail_1", True, (0, 0, 1), weight_radius=0.08)
        add_b("tail_3", (0.0, -0.60, 0.44), (0.0, -0.68, 0.62), "tail_2", True, (0, 0, 1), weight_radius=0.08)

        # Compatibility facial dummy bones so BER facial actions never complain
        add_b("brow_l", (-0.08, 0.22, 1.15), (-0.08, 0.25, 1.15), "head", False, (0, 0, 1))
        add_b("brow_r", (0.08, 0.22, 1.15), (0.08, 0.25, 1.15), "head", False, (0, 0, 1))
        add_b("eye_l", (-0.09, 0.21, 1.10), (-0.09, 0.24, 1.10), "head", False, (0, 0, 1))
        add_b("eye_r", (0.09, 0.21, 1.10), (0.09, 0.24, 1.10), "head", False, (0, 0, 1))
        add_b("mouth", (0.0, 0.22, 1.00), (0.0, 0.25, 1.00), "head", False, (0, 0, 1))

        head_center = (0.0 * s, 0.02 * s, 1.09 * s)
        head_radii = (0.26 * s, 0.23 * s, 0.22 * s)
    else:
        # Stylized humanoid biped (`height_m ~ 1.72m`)
        add_b("root", (0, 0, 0), (0, 0, 0.20))
        add_b("pelvis", (0, 0, 0.72), (0, 0, 0.85), "root", weight_radius=0.17)
        add_b("torso", (0, 0, 0.82), (0, 0, 1.32), "pelvis", weight_radius=0.18)
        add_b("neck", (0, 0, 1.32), (0, 0, 1.40), "torso", True, weight_radius=0.10)
        add_b("head", (0, 0, 1.40), (0, 0, 1.72), "neck", True, weight_radius=0.16)
        add_b("arm_l", (-0.23, 0, 1.28), (-0.26, 0, 1.02), "torso", False, (0, 1, 0), weight_radius=0.09)
        add_b("forearm_l", (-0.26, 0, 1.02), (-0.27, 0.02, 0.76), "arm_l", True, (0, 1, 0), weight_radius=0.085)
        add_b("arm_r", (0.23, 0, 1.28), (0.26, 0, 1.02), "torso", False, (0, 1, 0), weight_radius=0.09)
        add_b("forearm_r", (0.26, 0, 1.02), (0.27, 0.02, 0.76), "arm_r", True, (0, 1, 0), weight_radius=0.085)
        add_b("leg_l", (-0.11, 0, 0.72), (-0.11, 0, 0.36), "pelvis", False, (0, 1, 0), weight_radius=0.11)
        add_b("shin_l", (-0.11, 0, 0.36), (-0.11, 0.02, 0.0), "leg_l", True, (0, 1, 0), weight_radius=0.10)
        add_b("leg_r", (0.11, 0, 0.72), (0.11, 0, 0.36), "pelvis", False, (0, 1, 0), weight_radius=0.11)
        add_b("shin_r", (0.11, 0, 0.36), (0.11, 0.02, 0.0), "leg_r", True, (0, 1, 0), weight_radius=0.10)
        add_b("brow_l", (-0.05, 0.14, 1.60), (-0.05, 0.17, 1.60), "head", False, (0, 0, 1))
        add_b("brow_r", (0.05, 0.14, 1.60), (0.05, 0.17, 1.60), "head", False, (0, 0, 1))
        add_b("eye_l", (-0.06, 0.14, 1.56), (-0.06, 0.17, 1.56), "head", False, (0, 0, 1))
        add_b("eye_r", (0.06, 0.14, 1.56), (0.06, 0.17, 1.56), "head", False, (0, 0, 1))
        add_b("mouth", (0.0, 0.14, 1.47), (0.0, 0.17, 1.47), "head", False, (0, 0, 1))
        head_center = (0.0, 0.0, 1.55 * s)
        head_radii = (0.15 * s, 0.15 * s, 0.17 * s)

    bpy_mod.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"

    return arm, bone_segments, head_center, head_radii


def _build_procedural_organic_mesh(
    bpy_mod: Any,
    bmesh_mod: Any,
    asset_id: str,
    archetype: str,
    height_m: float,
    col: Any,
) -> Any:
    s = float(height_m) / 1.38 if archetype == "chubby_cat" else float(height_m) / 1.72
    bm = bmesh_mod.new()

    if archetype == "chubby_cat":
        # Stout pear belly + upper chest + seamless neck + big round head
        _add_ellipsoid_to_bmesh(bm, bmesh_mod, (0.0, 0.01 * s, 0.56 * s), (0.295 * s, 0.285 * s, 0.29 * s))
        _add_ellipsoid_to_bmesh(bm, bmesh_mod, (0.0, 0.01 * s, 0.77 * s), (0.26 * s, 0.24 * s, 0.20 * s))
        _add_ellipsoid_to_bmesh(bm, bmesh_mod, (0.0, 0.01 * s, 0.90 * s), (0.20 * s, 0.19 * s, 0.10 * s))
        _add_ellipsoid_to_bmesh(bm, bmesh_mod, (0.0, 0.02 * s, 1.09 * s), (0.26 * s, 0.23 * s, 0.22 * s), u_segs=28, v_segs=20)

        # Pointed ears integrated before remesh so skull->ear roots have zero internal black lines
        _add_cone_ear_to_bmesh(bm, bmesh_mod, (-0.13 * s, 0.01 * s, 1.23 * s), (-0.21 * s, 0.02 * s, 1.44 * s), 0.095 * s, 0.065 * s)
        _add_cone_ear_to_bmesh(bm, bmesh_mod, (0.13 * s, 0.01 * s, 1.23 * s), (0.21 * s, 0.02 * s, 1.44 * s), 0.095 * s, 0.065 * s)

        # Seamless bridged arms + rounded paws (clean armpit clearance from belly!)
        for sgn in (-1.0, 1.0):
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.295 * s, 0.0, 0.78 * s), (0.11 * s, 0.11 * s, 0.11 * s))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.365 * s, 0.0, 0.68 * s), (0.092 * s, 0.092 * s, 0.145 * s), rot_xyz_deg=(0, sgn * -16.0, 0))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.405 * s, 0.01 * s, 0.49 * s), (0.086 * s, 0.086 * s, 0.135 * s), rot_xyz_deg=(-6.0, sgn * -8.0, 0))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.42 * s, 0.025 * s, 0.365 * s), (0.084 * s, 0.090 * s, 0.075 * s))

        # Chubby thighs, shins & flat-bottomed paws seated on Z=0
        for sgn in (-1.0, 1.0):
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.17 * s, 0.0, 0.30 * s), (0.135 * s, 0.145 * s, 0.14 * s))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.17 * s, 0.01 * s, 0.15 * s), (0.105 * s, 0.115 * s, 0.13 * s))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.17 * s, 0.055 * s, 0.052 * s), (0.095 * s, 0.135 * s, 0.055 * s))

        # Seamless curved 3-segment tail
        tail_pts = [
            ((0.0, -0.25 * s, 0.36 * s), (0.072 * s, 0.13 * s, 0.072 * s), (8.0, 0.0, 0.0)),
            ((0.0, -0.44 * s, 0.35 * s), (0.068 * s, 0.13 * s, 0.068 * s), (-22.0, 0.0, 0.0)),
            ((0.0, -0.58 * s, 0.44 * s), (0.064 * s, 0.12 * s, 0.064 * s), (-54.0, 0.0, 0.0)),
            ((0.0, -0.66 * s, 0.58 * s), (0.062 * s, 0.068 * s, 0.105 * s), (-18.0, 0.0, 0.0)),
        ]
        for tc, tr, trot in tail_pts:
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, tc, tr, rot_xyz_deg=trot)
    else:
        # Stylized organic humanoid
        _add_ellipsoid_to_bmesh(bm, bmesh_mod, (0, 0, 0.85 * s), (0.17 * s, 0.13 * s, 0.15 * s))
        _add_ellipsoid_to_bmesh(bm, bmesh_mod, (0, 0, 1.14 * s), (0.19 * s, 0.13 * s, 0.23 * s))
        _add_ellipsoid_to_bmesh(bm, bmesh_mod, (0, 0, 1.36 * s), (0.07 * s, 0.07 * s, 0.09 * s))
        _add_ellipsoid_to_bmesh(bm, bmesh_mod, (0, 0, 1.56 * s), (0.15 * s, 0.15 * s, 0.17 * s))
        for sgn in (-1.0, 1.0):
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.24 * s, 0, 1.15 * s), (0.07 * s, 0.07 * s, 0.17 * s))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.265 * s, 0.01 * s, 0.88 * s), (0.06 * s, 0.06 * s, 0.16 * s))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.11 * s, 0, 0.54 * s), (0.085 * s, 0.085 * s, 0.21 * s))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.11 * s, 0.01 * s, 0.21 * s), (0.072 * s, 0.075 * s, 0.19 * s))
            _add_ellipsoid_to_bmesh(bm, bmesh_mod, (sgn * 0.11 * s, 0.05 * s, 0.045 * s), (0.07 * s, 0.11 * s, 0.048 * s))

    mesh = bpy_mod.data.meshes.new(f"{asset_id}_BodyMesh")
    bm.to_mesh(mesh)
    bm.free()

    body_obj = bpy_mod.data.objects.new(f"{asset_id}_Body", mesh)
    col.objects.link(body_obj)
    bpy_mod.context.view_layer.objects.active = body_obj
    body_obj.select_set(True)

    # Fuse into ONE seamless continuous skin mesh (zero shoulder/neck/elbow internal seams!)
    rem = body_obj.modifiers.new(name="OrganicRemesh", type="REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = 0.014 * s
    rem.use_smooth_shade = True
    bpy_mod.ops.object.modifier_apply(modifier=rem.name)

    sm = body_obj.modifiers.new(name="OrganicSmooth", type="SMOOTH")
    sm.factor = 0.5
    sm.iterations = 6
    bpy_mod.ops.object.modifier_apply(modifier=sm.name)

    # Flatten sole vertices cleanly to Z=0.0
    for v in body_obj.data.vertices:
        if v.co.z < 0.008 * s:
            v.co.z = 0.0
    body_obj.data.update()
    body_obj.select_set(False)
    return body_obj


def _build_fur_shader_socket(nt: Any) -> Any:
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "NPR_FurColor"
    vc.location = (-600, 220)
    return vc.outputs["Color"]


def _import_and_normalize_glb(
    bpy_mod: Any,
    glb_path: Path,
    asset_id: str,
    target_height_m: float,
    col: Any,
) -> Any:
    from mathutils import Vector  # type: ignore[import-not-found]

    before = set(bpy_mod.data.objects.keys())
    bpy_mod.ops.import_scene.gltf(filepath=str(glb_path.resolve()))
    new_objs = [o for name, o in bpy_mod.data.objects.items() if name not in before]
    mesh_objs = [o for o in new_objs if o.type == "MESH" and o.data is not None]
    if not mesh_objs:
        raise RuntimeError(f"No MESH objects found inside GLB: {glb_path}")

    # Move meshes into target collection & clear parent transforms before join
    for o in list(new_objs):
        if o.type != "MESH":
            bpy_mod.data.objects.remove(o, do_unlink=True)
            continue
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)
        o.parent = None
        bpy_mod.context.view_layer.objects.active = o
        o.select_set(True)
        bpy_mod.ops.object.transform_apply(location=True, rotation=True, scale=True)
        o.select_set(False)

    if len(mesh_objs) > 1:
        bpy_mod.context.view_layer.objects.active = mesh_objs[0]
        for o in mesh_objs:
            o.select_set(True)
        bpy_mod.ops.object.join()
        body_obj = bpy_mod.context.view_layer.objects.active
        body_obj.select_set(False)
    else:
        body_obj = mesh_objs[0]

    body_obj.name = f"{asset_id}_Body"

    # Normalize scale to `target_height_m`, center XY at 0, ground min Z at 0
    bpy_mod.context.view_layer.update()
    pts = [body_obj.matrix_world @ Vector(c) for c in body_obj.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    cur_h = max(1e-3, max(zs) - min(zs))
    scale_f = float(target_height_m) / cur_h
    cx = (min(xs) + max(xs)) * 0.5
    cy = (min(ys) + max(ys)) * 0.5
    min_z = min(zs)
    for v in body_obj.data.vertices:
        v.co.x = (v.co.x - cx) * scale_f
        v.co.y = (v.co.y - cy) * scale_f
        v.co.z = (v.co.z - min_z) * scale_f
    body_obj.data.update()
    return body_obj


def _blender_forge_npr_character_cli(argv: List[str]) -> int:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    from backend.lighting.npr_cel_shader import (
        apply_ghibli_cel_shader,
        attach_silhouette_ink_outline,
        configure_npr_color_management,
        select_eevee_engine,
        setup_ghibli_stage_lighting,
    )
    from backend.rig_factory.uv_face_atlas import create_uv_face_decal_mesh

    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--mode", choices=["procedural_organic", "import_glb"], default="procedural_organic")
    parser.add_argument("--archetype", default="chubby_cat")
    parser.add_argument("--height-m", type=float, default=1.38)
    parser.add_argument("--outline-thickness", type=float, default=0.0085)
    parser.add_argument("--glb-path", default="")
    parser.add_argument("--face-atlas", default="")
    parser.add_argument("--face-meta", default="")
    parser.add_argument("--blend-out", required=True)
    parser.add_argument("--thumb-out", required=True)
    parser.add_argument("--meta-out", required=True)
    args = parser.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Char_{args.asset_id}")
    bpy.context.scene.collection.children.link(col)

    arm_obj, bone_segments, head_center, head_radii = _build_npr_armature(
        bpy, args.asset_id, args.archetype, args.height_m, col
    )

    if args.mode == "import_glb" and args.glb_path:
        body_obj = _import_and_normalize_glb(bpy, Path(args.glb_path), args.asset_id, args.height_m, col)
        # Upgrade imported materials to Ghibli cel shader preserving any existing base image texture
        if len(body_obj.data.materials) == 0:
            apply_ghibli_cel_shader(bpy, body_obj, (0.82, 0.56, 0.34, 1.0))
        else:
            for idx, m in enumerate(list(body_obj.data.materials)):
                if m is None or not m.node_tree:
                    continue
                tex_img = None
                base_col = (0.82, 0.56, 0.34, 1.0)
                bsdf = m.node_tree.nodes.get("Principled BSDF")
                if bsdf is not None:
                    bc = bsdf.inputs.get("Base Color")
                    if bc is not None:
                        if bc.is_linked and bc.links[0].from_node.type == "TEX_IMAGE":
                            tex_img = bc.links[0].from_node.image
                        else:
                            base_col = tuple(bc.default_value)
                apply_ghibli_cel_shader(bpy, m, tex_img if tex_img is not None else base_col)
    else:
        body_obj = _build_procedural_organic_mesh(bpy, bmesh, args.asset_id, args.archetype, args.height_m, col)
        if args.archetype == "chubby_cat":
            _paint_boss_cat_fur_colors(body_obj.data, float(args.height_m) / 1.38)
            apply_ghibli_cel_shader(
                bpy,
                body_obj,
                _build_fur_shader_socket,
                shadow_tint=(0.68, 0.48, 0.40, 1.0),
                highlight_tint=(1.08, 1.02, 0.92, 1.0),
                rim_strength=0.14,
                mat_name=f"{args.asset_id}_FurCel",
            )
        else:
            apply_ghibli_cel_shader(bpy, body_obj, (0.82, 0.62, 0.48, 1.0), mat_name=f"{args.asset_id}_SkinCel")

    _assign_capsule_skin_weights(body_obj, arm_obj, bone_segments, args.archetype)
    # Attach inverted-hull ink outline AFTER Armature modifier!
    attach_silhouette_ink_outline(
        bpy,
        body_obj,
        ink_rgba=(0.045, 0.016, 0.008, 1.0),
        thickness=float(args.outline_thickness),
    )

    has_atlas = False
    if args.face_atlas and Path(args.face_atlas).is_file():
        slot_map = None
        grid = (4, 2)
        if args.face_meta and Path(args.face_meta).is_file():
            meta_j = json.loads(Path(args.face_meta).read_text(encoding="utf-8"))
            slot_map = meta_j.get("slots")
            g = meta_j.get("grid")
            if isinstance(g, list) and len(g) == 2:
                grid = (int(g[0]), int(g[1]))
        create_uv_face_decal_mesh(
            bpy_mod=bpy,
            bmesh_mod=bmesh,
            asset_id=args.asset_id,
            atlas_png_path=Path(args.face_atlas),
            head_center=head_center,
            head_radii=head_radii,
            arm_obj=arm_obj,
            col=col,
            slot_map=slot_map,
            grid=grid,
        )
        has_atlas = True

    bpy.context.view_layer.update()
    pts = [body_obj.matrix_world @ Vector(c) for c in body_obj.bound_box]
    bounds_m = [
        max(p.x for p in pts) - min(p.x for p in pts),
        max(p.y for p in pts) - min(p.y for p in pts),
        max(p.z for p in pts) - min(p.z for p in pts),
    ]

    blend_out = Path(args.blend_out).resolve()
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    # Render clean studio NPR thumbnail
    scene = bpy.context.scene
    select_eevee_engine(scene)
    scene.render.resolution_x = 400
    scene.render.resolution_y = 250
    configure_npr_color_management(bpy, scene, style_profile="ghibli_cel_2d")
    setup_ghibli_stage_lighting(bpy, scene, preset_id="daylight_clear")
    cam_d = bpy.data.cameras.new("ThumbCam")
    cam_d.lens = 45.0
    cam_o = bpy.data.objects.new("ThumbCam", cam_d)
    cam_o.location = (-0.75, 2.35, args.height_m * 0.65)
    cam_o.rotation_euler = (Vector((0.0, 0.0, args.height_m * 0.52)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    thumb_out = Path(args.thumb_out).resolve()
    thumb_out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(thumb_out)
    bpy.ops.render.render(write_still=True)

    meta = {
        "asset_id": args.asset_id,
        "mode": args.mode,
        "archetype": args.archetype,
        "vertex_count": len(body_obj.data.vertices),
        "bounds_m": [round(float(x), 4) for x in bounds_m],
        "has_uv_face_atlas": has_atlas,
        "head_pos": [round(float(v), 4) for v in head_center],
    }
    Path(args.meta_out).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    cli_args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    raise SystemExit(_blender_forge_npr_character_cli(cli_args))
