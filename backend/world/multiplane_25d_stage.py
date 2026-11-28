"""2.5D Multiplane Watercolor Stage & Hand-Drawn Prop Card Builder (`multiplane_25d_stage.py`).

Turns 2D watercolor backgrounds (or multi-layer transparent plates) into 3D parallax
`.blend` stages with:
1. Frustum-calibrated background/midground/foreground planes (`semantic_role="stage_25d_plane"`).
2. Dual-compatible EEVEE Next & Cycles `Z = 0.0` Shadow Catcher floor (`semantic_role="stage_25d_floor"`,
   `is_shadow_catcher = True`, `ShaderToRGB` alpha-transparent shadow shader).
3. `.navgrid.json` sidecar so `TerrainNavGrid` and locomotion solvers walk cleanly at `Z = 0.0`.
4. `build_npr_prop_card(...)` to turn any transparent 2D prop PNG into a `.blend` prop asset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,60}$")


@dataclass
class Stage25DResult:
    asset_id: str
    uri: str
    blend_path: str
    thumbnail_path: str
    plane_count: int
    manifest: Dict[str, Any]


@dataclass
class NPRPropCardResult:
    asset_id: str
    uri: str
    blend_path: str
    thumbnail_path: str
    bounds_m: List[float]
    manifest: Dict[str, Any]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class Multiplane25DStageBuilder:
    """Host-side orchestrator invoking headless Blender 5.3 to build 2.5D stages & prop cards."""

    def __init__(self, project_root: Path = PROJECT_ROOT, blender_exe: Optional[Path] = None) -> None:
        self.project_root = project_root.resolve()
        self.blender_exe = blender_exe or (self.project_root / "runtime" / "blender" / "blender.exe")

    def build_stage(
        self,
        asset_id: str,
        bg_image_path: Optional[Path] = None,
        layers: Optional[List[Dict[str, Any]]] = None,
        focal_length_mm: float = 38.0,
        stage_width_m: float = 22.0,
        tags: Optional[List[str]] = None,
        commercial_use: bool = True,
    ) -> Stage25DResult:
        if not _SAFE_ID_RE.match(asset_id):
            raise ValueError(f"Invalid environment asset_id: {asset_id!r}")

        stage_dir = self.project_root / "assets" / "environments" / "stage_25d" / asset_id
        tex_dir = stage_dir / "textures"
        tex_dir.mkdir(parents=True, exist_ok=True)

        resolved_layers: List[Dict[str, Any]] = []
        if layers:
            for idx, lyr in enumerate(layers):
                src = Path(lyr["image"]).resolve()
                if not src.is_file():
                    raise FileNotFoundError(f"Layer image not found: {src}")
                dst = tex_dir / f"layer_{idx}_{src.name}"
                if src != dst:
                    shutil.copy2(src, dst)
                depth_y = float(lyr.get("depth_y", 8.5))
                # Calibrate width by frustum scaling if omitted
                cam_dist = max(2.0, depth_y + 4.5)
                auto_w = cam_dist * (36.0 / max(12.0, float(focal_length_mm))) * 1.42
                resolved_layers.append(
                    {
                        "name": str(lyr.get("name") or f"StagePlane_{idx}"),
                        "image": str(dst),
                        "depth_y": depth_y,
                        "width_m": float(lyr.get("width_m") or auto_w),
                        "z_center": float(lyr.get("z_center", 2.15)),
                        "use_alpha": bool(lyr.get("use_alpha", idx > 0)),
                    }
                )
        elif bg_image_path is not None:
            src = Path(bg_image_path).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Background image not found: {src}")
            dst = tex_dir / src.name
            if src != dst:
                shutil.copy2(src, dst)
            resolved_layers.append(
                {
                    "name": "Stage25D_Backdrop",
                    "image": str(dst),
                    "depth_y": 8.5,
                    "width_m": float(stage_width_m),
                    "z_center": 2.15,
                    "use_alpha": False,
                }
            )
        else:
            raise ValueError("Either bg_image_path or layers must be provided")

        layers_json = stage_dir / "layers.json"
        layers_json.write_text(json.dumps(resolved_layers, indent=2), encoding="utf-8")

        out_blend = stage_dir / f"{asset_id}.blend"
        out_thumb = self.project_root / "assets" / "thumbnails" / f"{asset_id}.png"
        meta_out = stage_dir / "stage_meta.json"

        proc = subprocess.run(
            [
                str(self.blender_exe),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                "stage",
                "--asset-id",
                asset_id,
                "--layers-json",
                str(layers_json),
                "--blend-out",
                str(out_blend),
                "--thumb-out",
                str(out_thumb),
                "--meta-out",
                str(meta_out),
            ],
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0 or not out_blend.is_file():
            raise RuntimeError(f"2.5D Stage build failed: {proc.stdout[-800:]} {proc.stderr[-800:]}")

        # Write flat Z=0.0 walkable `.navgrid.json` sidecar
        heights = [[f"{gx},{gy}", 0.0] for gx in range(-14, 15) for gy in range(-10, 12)]
        nav_sidecar = out_blend.with_suffix(".navgrid.json")
        nav_sidecar.write_text(
            json.dumps({"cell_size": 0.5, "heights": heights, "blocked": []}, indent=2),
            encoding="utf-8",
        )

        rel_blend = out_blend.relative_to(self.project_root).as_posix()
        manifest: Dict[str, Any] = {
            "asset_id": asset_id,
            "type": "environment",
            "version": "1.0.0",
            "uri": f"asset://environments/{asset_id}@1.0.0",
            "file_path": rel_blend,
            "format": "blend",
            "content_sha256": _sha256_file(out_blend),
            "rig_profile": None,
            "archetype": "stage_25d",
            "bounds_m": [float(stage_width_m), 18.0, 10.0],
            "anchors": {
                "center_stage": {"position": [0.0, 0.0, 0.0], "facing_yaw_deg": 0.0},
                "veranda_left": {"position": [-1.8, 0.5, 0.0], "facing_yaw_deg": -25.0},
                "garden_right": {"position": [1.8, 0.5, 0.0], "facing_yaw_deg": 25.0},
            },
            "capabilities": ["stage_25d", "shadow_catcher", "multiplane_parallax"],
            "dependencies": [],
            "tags": tags or ["2.5d", "watercolor", "ghibli", "stage_25d", asset_id],
            "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
            "provenance": {
                "source": "multiplane_25d_stage_builder",
                "author": "MC-AutoStudio 2.5D Stage Forge",
                "evidence_uri": Path(resolved_layers[0]["image"]).name,
            },
        }

        reg_dir = self.project_root / "assets" / "registry"
        reg_dir.mkdir(parents=True, exist_ok=True)
        (reg_dir / f"{asset_id}.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        idx_file = reg_dir / "index.json"
        idx_data = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.is_file() else {"version": "1.0.0", "assets": []}
        idx_data["assets"] = [a for a in idx_data.get("assets", []) if a.get("asset_id") != asset_id] + [manifest]
        idx_file.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")

        return Stage25DResult(
            asset_id=asset_id,
            uri=manifest["uri"],
            blend_path=rel_blend,
            thumbnail_path=out_thumb.relative_to(self.project_root).as_posix() if out_thumb.is_file() else "",
            plane_count=len(resolved_layers),
            manifest=manifest,
        )

    def build_npr_prop_card(
        self,
        asset_id: str,
        image_path: Path,
        width_m: float = 0.55,
        tags: Optional[List[str]] = None,
        commercial_use: bool = True,
    ) -> NPRPropCardResult:
        if not _SAFE_ID_RE.match(asset_id):
            raise ValueError(f"Invalid prop asset_id: {asset_id!r}")
        src = Path(image_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Prop PNG not found: {src}")

        prop_dir = self.project_root / "assets" / "props" / "npr" / asset_id
        prop_dir.mkdir(parents=True, exist_ok=True)
        dst_png = prop_dir / src.name
        if src != dst_png:
            shutil.copy2(src, dst_png)

        out_blend = prop_dir / f"{asset_id}.blend"
        out_thumb = self.project_root / "assets" / "thumbnails" / f"{asset_id}.png"
        meta_out = prop_dir / "prop_meta.json"

        proc = subprocess.run(
            [
                str(self.blender_exe),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                "prop_card",
                "--asset-id",
                asset_id,
                "--image",
                str(dst_png),
                "--width-m",
                str(float(width_m)),
                "--blend-out",
                str(out_blend),
                "--thumb-out",
                str(out_thumb),
                "--meta-out",
                str(meta_out),
            ],
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode != 0 or not out_blend.is_file():
            raise RuntimeError(f"NPR Prop Card build failed: {proc.stdout[-800:]} {proc.stderr[-800:]}")

        meta = json.loads(meta_out.read_text(encoding="utf-8")) if meta_out.is_file() else {}
        bounds_m = meta.get("bounds_m") or [float(width_m), 0.04, float(width_m) * 0.5]
        rel_blend = out_blend.relative_to(self.project_root).as_posix()

        manifest: Dict[str, Any] = {
            "asset_id": asset_id,
            "type": "prop",
            "version": "1.0.0",
            "uri": f"asset://props/{asset_id}@1.0.0",
            "file_path": rel_blend,
            "format": "blend",
            "content_sha256": _sha256_file(out_blend),
            "rig_profile": None,
            "archetype": "npr_prop_card",
            "bounds_m": [round(float(x), 3) for x in bounds_m],
            "anchors": {"grip": {"position": [0.0, 0.0, round(float(bounds_m[2]) * 0.5, 3)]}},
            "capabilities": ["npr_cel", "alpha_card"],
            "dependencies": [],
            "tags": tags or ["npr", "prop", "2d_card", asset_id],
            "license": {"type": "CC0-1.0" if commercial_use else "Custom-User", "commercial_use": bool(commercial_use)},
            "provenance": {
                "source": "multiplane_25d_prop_card",
                "author": "MC-AutoStudio NPR Prop Forge",
                "evidence_uri": dst_png.name,
            },
            "physics": {
                "category": "featherweight",
                "mass_kg": 0.25,
                "com_dist_m": 0.12,
                "length_m": round(float(width_m), 3),
                "grip_hands": 1,
                "restitution": 0.2,
            },
        }

        reg_dir = self.project_root / "assets" / "registry"
        reg_dir.mkdir(parents=True, exist_ok=True)
        (reg_dir / f"{asset_id}.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        idx_file = reg_dir / "index.json"
        idx_data = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.is_file() else {"version": "1.0.0", "assets": []}
        idx_data["assets"] = [a for a in idx_data.get("assets", []) if a.get("asset_id") != asset_id] + [manifest]
        idx_file.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")

        return NPRPropCardResult(
            asset_id=asset_id,
            uri=manifest["uri"],
            blend_path=rel_blend,
            thumbnail_path=out_thumb.relative_to(self.project_root).as_posix() if out_thumb.is_file() else "",
            bounds_m=manifest["bounds_m"],
            manifest=manifest,
        )


def _create_uv_plane(
    bpy_mod: Any,
    bmesh_mod: Any,
    name: str,
    width: float,
    height: float,
    center: tuple[float, float, float],
    col: Any,
) -> Any:
    mesh = bpy_mod.data.meshes.new(f"{name}_Mesh")
    bm = bmesh_mod.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    hw, hh = width * 0.5, height * 0.5
    cx, cy, cz = center
    v0 = bm.verts.new((cx - hw, cy, cz - hh))
    v1 = bm.verts.new((cx + hw, cy, cz - hh))
    v2 = bm.verts.new((cx + hw, cy, cz + hh))
    v3 = bm.verts.new((cx - hw, cy, cz + hh))
    f = bm.faces.new((v0, v1, v2, v3))
    for loop, uv in zip(f.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        loop[uv_layer].uv = uv
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy_mod.data.objects.new(name, mesh)
    col.objects.link(obj)
    return obj


def _build_stage_in_blender(argv: List[str]) -> int:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    from backend.lighting.npr_cel_shader import configure_npr_color_management, select_eevee_engine, setup_ghibli_stage_lighting

    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--layers-json", required=True)
    parser.add_argument("--blend-out", required=True)
    parser.add_argument("--thumb-out", required=True)
    parser.add_argument("--meta-out", required=True)
    args = parser.parse_args(argv)

    layers = json.loads(Path(args.layers_json).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Env_{args.asset_id}")
    bpy.context.scene.collection.children.link(col)

    for idx, lyr in enumerate(layers):
        img = bpy.data.images.load(str(Path(lyr["image"]).resolve()), check_existing=True)
        try:
            img.pack()
        except Exception:
            pass
        iw = max(1, int(img.size[0]))
        ih = max(1, int(img.size[1]))
        w_m = float(lyr.get("width_m", 18.0))
        h_m = w_m * (ih / float(iw))
        depth_y = float(lyr.get("depth_y", 8.5))
        z_center = float(lyr.get("z_center", 2.85))
        use_alpha = bool(lyr.get("use_alpha", False))

        plane = _create_uv_plane(
            bpy, bmesh, str(lyr.get("name") or f"Stage25D_Plane_{idx}"), w_m, h_m, (0.0, depth_y, z_center), col
        )
        plane["semantic_role"] = "stage_25d_plane"
        plane.visible_shadow = False

        mat = bpy.data.materials.new(f"{args.asset_id}_PlaneMat_{idx}")
        mat.use_nodes = True
        mat["vas_ao_upgraded"] = True
        mat["vas_npr_material"] = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.extension = "EXTEND"
        emis = nt.nodes.new("ShaderNodeEmission")
        emis.inputs["Strength"].default_value = 1.0
        nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
        if use_alpha:
            if hasattr(mat, "surface_render_method"):
                try:
                    mat.surface_render_method = "BLENDED"
                except Exception:
                    pass
            transp = nt.nodes.new("ShaderNodeBsdfTransparent")
            mix_s = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(tex.outputs["Alpha"], mix_s.inputs["Fac"])
            nt.links.new(transp.outputs["BSDF"], mix_s.inputs[1])
            nt.links.new(emis.outputs["Emission"], mix_s.inputs[2])
            nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
        else:
            nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        plane.data.materials.append(mat)

    # Invisible Z=0.0 Shadow Catcher Floor (dual-compatible Cycles + EEVEE Next ShaderToRGB alpha!)
    fl_mesh = bpy.data.meshes.new(f"{args.asset_id}_ShadowFloor_Mesh")
    bm_f = bmesh.new()
    vf0 = bm_f.verts.new((-10.0, -7.0, 0.0))
    vf1 = bm_f.verts.new((10.0, -7.0, 0.0))
    vf2 = bm_f.verts.new((10.0, 7.5, 0.0))
    vf3 = bm_f.verts.new((-10.0, 7.5, 0.0))
    bm_f.faces.new((vf0, vf1, vf2, vf3))
    bm_f.to_mesh(fl_mesh)
    bm_f.free()
    floor = bpy.data.objects.new("Stage25D_ShadowFloor", fl_mesh)
    floor["semantic_role"] = "stage_25d_floor"
    if hasattr(floor, "is_shadow_catcher"):
        floor.is_shadow_catcher = True
    col.objects.link(floor)

    sc_mat = bpy.data.materials.new(f"{args.asset_id}_ShadowCatcherMat")
    sc_mat.use_nodes = True
    if hasattr(sc_mat, "surface_render_method"):
        try:
            sc_mat.surface_render_method = "BLENDED"
        except Exception:
            pass
    sc_mat["vas_ao_upgraded"] = True
    sc_mat["vas_npr_material"] = True
    snt = sc_mat.node_tree
    snt.nodes.clear()
    sout = snt.nodes.new("ShaderNodeOutputMaterial")
    diff = snt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    diff.inputs["Roughness"].default_value = 1.0
    s2r = snt.nodes.new("ShaderNodeShaderToRGB")
    bw = snt.nodes.new("ShaderNodeRGBToBW")
    ramp = snt.nodes.new("ShaderNodeValToRGB")
    # Dark shadowed region (val < 0.42) -> shadow opacity 0.44; lit sunlit floor (> 0.62) -> 0.0 transparent!
    ramp.color_ramp.elements[0].position = 0.32
    ramp.color_ramp.elements[0].color = (0.44, 0.44, 0.44, 1.0)
    ramp.color_ramp.elements[1].position = 0.60
    ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    transp_f = snt.nodes.new("ShaderNodeBsdfTransparent")
    shad_col = snt.nodes.new("ShaderNodeEmission")
    shad_col.inputs["Color"].default_value = (0.12, 0.09, 0.14, 1.0)
    shad_col.inputs["Strength"].default_value = 1.0
    mix_f = snt.nodes.new("ShaderNodeMixShader")
    snt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    snt.links.new(s2r.outputs["Color"], bw.inputs["Color"])
    snt.links.new(bw.outputs["Val"], ramp.inputs["Fac"])
    snt.links.new(ramp.outputs["Color"], mix_f.inputs["Fac"])
    snt.links.new(transp_f.outputs["BSDF"], mix_f.inputs[1])
    snt.links.new(shad_col.outputs["Emission"], mix_f.inputs[2])
    snt.links.new(mix_f.outputs["Shader"], sout.inputs["Surface"])
    floor.data.materials.append(sc_mat)

    blend_out = Path(args.blend_out).resolve()
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    # Thumbnail
    scene = bpy.context.scene
    select_eevee_engine(scene)
    scene.render.resolution_x = 400
    scene.render.resolution_y = 225
    configure_npr_color_management(bpy, scene, style_profile="ghibli_cel_2d")
    setup_ghibli_stage_lighting(bpy, scene, preset_id="daylight_clear")
    cam_d = bpy.data.cameras.new("ThumbCam")
    cam_d.lens = 38.0
    cam_o = bpy.data.objects.new("ThumbCam", cam_d)
    cam_o.location = (0.0, -4.5, 1.15)
    cam_o.rotation_euler = (Vector((0.0, 0.0, 0.90)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    thumb_out = Path(args.thumb_out).resolve()
    thumb_out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(thumb_out)
    bpy.ops.render.render(write_still=True)

    Path(args.meta_out).write_text(json.dumps({"plane_count": len(layers)}, indent=2), encoding="utf-8")
    return 0


def _build_prop_card_in_blender(argv: List[str]) -> int:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    from backend.lighting.npr_cel_shader import configure_npr_color_management, select_eevee_engine, setup_ghibli_stage_lighting

    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--width-m", type=float, default=0.55)
    parser.add_argument("--blend-out", required=True)
    parser.add_argument("--thumb-out", required=True)
    parser.add_argument("--meta-out", required=True)
    args = parser.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new(f"Prop_{args.asset_id}")
    bpy.context.scene.collection.children.link(col)

    img = bpy.data.images.load(str(Path(args.image).resolve()), check_existing=True)
    try:
        img.pack()
    except Exception:
        pass
    iw = max(1, int(img.size[0]))
    ih = max(1, int(img.size[1]))
    w_m = float(args.width_m)
    h_m = w_m * (ih / float(iw))

    card = _create_uv_plane(bpy, bmesh, f"{args.asset_id}_Card", w_m, h_m, (0.0, 0.0, h_m * 0.5), col)
    card["semantic_role"] = "prop"
    card.visible_shadow = False

    mat = bpy.data.materials.new(f"{args.asset_id}_CardMat")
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
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "CLIP"
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix_s.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
    card.data.materials.append(mat)

    blend_out = Path(args.blend_out).resolve()
    blend_out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    scene = bpy.context.scene
    select_eevee_engine(scene)
    scene.render.resolution_x = 400
    scene.render.resolution_y = 250
    configure_npr_color_management(bpy, scene, style_profile="ghibli_cel_2d")
    setup_ghibli_stage_lighting(bpy, scene, preset_id="daylight_clear")
    cam_d = bpy.data.cameras.new("ThumbCam")
    cam_d.lens = 45.0
    cam_o = bpy.data.objects.new("ThumbCam", cam_d)
    cam_o.location = (0.0, -1.25, h_m * 0.5)
    cam_o.rotation_euler = (Vector((0.0, 0.0, h_m * 0.5)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    thumb_out = Path(args.thumb_out).resolve()
    thumb_out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(thumb_out)
    bpy.ops.render.render(write_still=True)

    meta = {"bounds_m": [round(w_m, 4), 0.04, round(h_m, 4)]}
    Path(args.meta_out).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not argv:
        raise ValueError("Missing mode argument ('stage' or 'prop_card')")
    cmd_mode, rest = argv[0], argv[1:]
    if cmd_mode == "stage":
        return _build_stage_in_blender(rest)
    if cmd_mode == "prop_card":
        return _build_prop_card_in_blender(rest)
    raise ValueError(f"Unknown mode: {cmd_mode!r}")


if __name__ == "__main__":
    raise SystemExit(main())
