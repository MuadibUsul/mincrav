"""2D Hand-Drawn Expression & Lip-Sync UV Atlas Builder and Blender Runtime Driver.

Supports:
- Host-side `build_uv_face_atlas(...)`: stitches expression PNGs (`glare`, `blink`, `talk`,
  `roar`, `shock`, `food_love`, etc.) into a crisp `2048x1024` (4x2 grid) RGBA atlas.
- Headless Blender `create_uv_face_decal_mesh(...)`: builds a curved front-face mesh bound
  to the `head` bone with `ARMATURE` (`use_deform_preserve_volume = True`) and a
  `ShaderNodeMapping` UV offset controller (`VAS_FaceAtlas_Mapping`).
- Runtime `bake_uv_face_atlas_animation(...)`: keys `CONSTANT` tile swaps from
  `expression_keyframes`, `audio_v2` / RMS `lip_sync_frames`, and natural periodic blinks.

Top-level imports are 100% pure Python stdlib so Blender 5.3 can import this file directly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

DEFAULT_ATLAS_GRID: Tuple[int, int] = (4, 2)  # 4 cols x 2 rows = 8 slots of 512x512 -> 2048x1024

DEFAULT_FACE_SLOTS: Dict[str, Tuple[int, int]] = {
    "glare": (0, 0),
    "blink": (1, 0),
    "talk": (2, 0),
    "roar": (3, 0),
    "shock": (0, 1),
    "food_love": (1, 1),
    "happy": (2, 1),
    "angry": (3, 1),
}

EXPRESSION_ALIASES: Dict[str, str] = {
    "neutral": "glare",
    "default": "glare",
    "idle": "glare",
    "talk_open": "talk",
    "speak": "talk",
    "roar_fangs": "roar",
    "angry": "roar",
    "furious": "roar",
    "happy": "food_love",
    "joy": "food_love",
    "love": "food_love",
    "surprised": "shock",
    "startle": "shock",
}


def discover_face_images_in_dir(faces_dir: Path) -> Dict[str, Path]:
    """Scan a directory for `face_<expr>.png` or `<expr>.png` files."""
    d = Path(faces_dir).resolve()
    if not d.is_dir():
        raise FileNotFoundError(f"Faces directory not found: {d}")
    found: Dict[str, Path] = {}
    for p in sorted(d.glob("*.png")):
        stem = p.stem.lower()
        if stem.startswith("face_"):
            expr = stem[len("face_") :]
        elif stem in DEFAULT_FACE_SLOTS or stem in EXPRESSION_ALIASES:
            expr = stem
        else:
            continue
        found[expr] = p
    return found


def _feather_full_head_perimeter_rgba(pil_img: Any) -> Any:
    """If an expression PNG is a full head oval with a dark outer ink ring, softly feather
    the outermost ~10px perimeter so the 2D face blends seamlessly onto a 3D head mesh
    (whose own Inverted-Hull outline provides the clean silhouette at any head turn angle)."""
    import numpy as np
    from PIL import Image

    arr = np.array(pil_img.convert("RGBA"), dtype=np.uint8)
    alpha = arr[..., 3]
    opaque_frac = float((alpha > 20).sum()) / float(max(1, alpha.size))
    if opaque_frac < 0.35:
        # Sparse transparent eye/mouth decal — leave untouched!
        return pil_img.convert("RGBA")

    # Compute distance-from-transparent via iterative box erosion on mask
    mask = alpha > 24
    h, w = mask.shape
    eroded = mask.copy()
    rim_width = max(14, min(28, int(round(min(h, w) * 0.055))))
    dist = np.zeros((h, w), dtype=np.float32)
    for step in range(1, rim_width + 1):
        # 4-connected erosion
        nxt = eroded.copy()
        nxt[1:, :] &= eroded[:-1, :]
        nxt[:-1, :] &= eroded[1:, :]
        nxt[:, 1:] &= eroded[:, :-1]
        nxt[:, :-1] &= eroded[:, 1:]
        ring = eroded & (~nxt)
        dist[ring] = float(step)
        eroded = nxt
        if not eroded.any():
            break
    dist[eroded] = float(rim_width + 1)

    fade = np.clip((dist - 10.0) / float(max(1, rim_width - 10)), 0.0, 1.0)
    # Only fade where we are near the outer boundary (`dist <= rim_width`)
    new_alpha = arr[..., 3].astype(np.float32) * fade
    arr[..., 3] = np.clip(new_alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def build_uv_face_atlas(
    face_images: Union[Dict[str, Path], Path],
    out_png: Path,
    meta_out: Optional[Path] = None,
    tile_size: int = 512,
    feather_head_rim: bool = True,
) -> Dict[str, Any]:
    """Stitch expression PNGs into a `4x2` RGBA UV atlas (`2048x1024` at `tile_size=512`)."""
    from PIL import Image

    if isinstance(face_images, (str, Path)):
        src_map = discover_face_images_in_dir(Path(face_images))
    else:
        src_map = {str(k).strip().lower(): Path(v) for k, v in face_images.items()}

    if not src_map:
        raise ValueError("No face expression PNGs supplied for UV face atlas")

    cols, rows = DEFAULT_ATLAS_GRID
    atlas_w = cols * tile_size
    atlas_h = rows * tile_size
    atlas = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))

    slots_written: Dict[str, List[int]] = {}
    used_coords: set[Tuple[int, int]] = set()

    # Place canonical keys first, then any custom keys into remaining slots
    ordered_keys = sorted(src_map.keys(), key=lambda k: (0 if k in DEFAULT_FACE_SLOTS else 1, k))
    free_coords = [(c, r) for r in range(rows) for c in range(cols)]

    for expr in ordered_keys:
        img_path = Path(src_map[expr]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"Expression PNG missing for {expr!r}: {img_path}")
        if expr in DEFAULT_FACE_SLOTS and DEFAULT_FACE_SLOTS[expr] not in used_coords:
            col, row = DEFAULT_FACE_SLOTS[expr]
        else:
            avail = [xy for xy in free_coords if xy not in used_coords]
            if not avail:
                break
            col, row = avail[0]
        used_coords.add((col, row))

        tile_img = Image.open(img_path).convert("RGBA")
        if feather_head_rim:
            tile_img = _feather_full_head_perimeter_rgba(tile_img)
        tile_img = tile_img.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        atlas.paste(tile_img, (col * tile_size, row * tile_size))
        slots_written[expr] = [col, row]

    out_png = Path(out_png).resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(out_png, format="PNG")

    meta = {
        "grid": [cols, rows],
        "tile_size": tile_size,
        "atlas_size": [atlas_w, atlas_h],
        "slots": slots_written,
        "atlas_png": str(out_png),
    }
    if meta_out is not None:
        mp = Path(meta_out).resolve()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def resolve_expression_tile(expr_name: str, slots: Dict[str, Sequence[int]]) -> Tuple[int, int]:
    """Resolve an expression name (or alias) to `(col, row)` in the atlas."""
    key = str(expr_name or "glare").strip().lower()
    if key in slots:
        c, r = slots[key]
        return int(c), int(r)
    alias = EXPRESSION_ALIASES.get(key)
    if alias and alias in slots:
        c, r = slots[alias]
        return int(c), int(r)
    if "glare" in slots:
        c, r = slots["glare"]
        return int(c), int(r)
    first_val = next(iter(slots.values()), (0, 0))
    return int(first_val[0]), int(first_val[1])


def create_uv_face_decal_mesh(
    bpy_mod: Any,
    bmesh_mod: Any,
    asset_id: str,
    atlas_png_path: Path,
    head_center: Tuple[float, float, float],
    head_radii: Tuple[float, float, float],
    arm_obj: Any,
    col: Any,
    slot_map: Optional[Dict[str, Sequence[int]]] = None,
    grid: Tuple[int, int] = DEFAULT_ATLAS_GRID,
) -> Any:
    """Create a curved front-head UV Face Atlas decal mesh rigged to the `head` bone."""
    cols, rows = int(grid[0]), int(grid[1])
    nx, nz = 14, 14
    cx, cy, cz = head_center
    rx, ry, rz = head_radii
    # Span across front (+Y) hemisphere of the ellipsoid head with slight radial lift
    max_yaw = math.radians(66.0)
    max_pitch = math.radians(66.0)

    mesh = bpy_mod.data.meshes.new(f"{asset_id}_FaceDecal_Mesh")
    bm = bmesh_mod.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    verts_grid: List[List[Any]] = []
    for iz in range(nz + 1):
        v_frac = iz / float(nz)  # 0 (bottom) -> 1 (top)
        pitch = (v_frac - 0.5) * 2.0 * max_pitch
        row_vs: List[Any] = []
        for ix in range(nx + 1):
            u_frac = ix / float(nx)  # 0 (left -X) -> 1 (right +X)
            # In front view facing -Y toward +Y: left is -X (u=0), right is +X (u=1)
            yaw = (u_frac - 0.5) * 2.0 * max_yaw
            cp = math.cos(pitch)
            x = cx + (rx + 0.0055) * cp * math.sin(yaw)
            y = cy + (ry + 0.0055) * cp * math.cos(yaw)
            z = cz + (rz + 0.0055) * math.sin(pitch)
            row_vs.append(bm.verts.new((x, y, z)))
        verts_grid.append(row_vs)

    # Map UV into single base tile `[0..1/cols, 0..1/rows]` so ShaderNodeMapping Location shifts tiles!
    tile_u = 1.0 / float(cols)
    tile_v = 1.0 / float(rows)
    for iz in range(nz):
        for ix in range(nx):
            v00 = verts_grid[iz][ix]
            v10 = verts_grid[iz][ix + 1]
            v11 = verts_grid[iz + 1][ix + 1]
            v01 = verts_grid[iz + 1][ix]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True
            uvs = (
                ((ix / float(nx)) * tile_u, (iz / float(nz)) * tile_v),
                (((ix + 1) / float(nx)) * tile_u, (iz / float(nz)) * tile_v),
                (((ix + 1) / float(nx)) * tile_u, ((iz + 1) / float(nz)) * tile_v),
                ((ix / float(nx)) * tile_u, ((iz + 1) / float(nz)) * tile_v),
            )
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    bm.to_mesh(mesh)
    bm.free()

    # Build UV-Atlas Decal Material
    mat = bpy_mod.data.materials.new(f"{asset_id}_UVFaceAtlas_Mat")
    mat.use_nodes = True
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "BLENDED"
        except Exception:
            pass
    mat["vas_ao_upgraded"] = True
    mat["vas_npr_material"] = True
    mat["vas_uv_face_atlas"] = True
    eff_slots = dict(slot_map or DEFAULT_FACE_SLOTS)
    mat["vas_face_slots_json"] = json.dumps(eff_slots)
    mat["vas_face_grid"] = [cols, rows]

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)

    tcoord = nt.nodes.new("ShaderNodeTexCoord")
    tcoord.location = (-500, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "VAS_FaceAtlas_Mapping"
    mapping.vector_type = "POINT"
    mapping.location = (-300, 0)

    # Default pose tile (e.g. glare at col=0, row=0 -> Blender v offset = (rows-1-row)/rows)
    c0, r0 = resolve_expression_tile("glare", eff_slots)
    mapping.inputs["Location"].default_value = (c0 / float(cols), (rows - 1 - r0) / float(rows), 0.0)

    img = bpy_mod.data.images.load(str(Path(atlas_png_path).resolve()), check_existing=True)
    try:
        img.pack()
    except Exception:
        pass
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "CLIP"
    tex.location = (-80, 0)

    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    emis.location = (180, 80)

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (180, -80)

    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (400, 0)

    nt.links.new(tcoord.outputs["UV"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    mesh.materials.append(mat)

    obj = bpy_mod.data.objects.new(f"{asset_id}_FaceAtlas", mesh)
    obj["vas_uv_face_decal"] = True
    obj.visible_shadow = False
    col.objects.link(obj)

    vg = obj.vertex_groups.new(name="head")
    vg.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_deform_preserve_volume = True
    obj.parent = arm_obj
    return obj


def _set_action_fcurves_constant(action: Any) -> None:
    if action is None:
        return
    if hasattr(action, "fcurves"):
        for fc in action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"
        return
    for layer in getattr(action, "layers", []) or []:
        for strip in getattr(layer, "strips", []) or []:
            for bag in getattr(strip, "channelbags", []) or []:
                for fc in bag.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "CONSTANT"


def bake_uv_face_atlas_animation(
    bpy_mod: Any,
    arm_obj: Any,
    inst_id: str,
    expression_keyframes: Sequence[Sequence[Any]],
    lip_sync_frames: Sequence[float],
    frame_end: int,
    fps: int = 24,
) -> int:
    """Animate 2D UV face expression tiles from `expression_keyframes`, `lip_sync_frames` & periodic blinks."""
    if arm_obj is None:
        return 0

    target_mats: List[Any] = []
    for child in getattr(arm_obj, "children", []):
        if child.type != "MESH" or child.data is None:
            continue
        for mat in child.data.materials:
            if mat is not None and mat.get("vas_uv_face_atlas") and mat.node_tree is not None:
                target_mats.append(mat)

    if not target_mats:
        return 0

    parsed_kfs: List[Tuple[int, str]] = []
    for item in expression_keyframes or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            parsed_kfs.append((max(1, int(item[0])), str(item[1]).strip().lower()))
    parsed_kfs.sort(key=lambda t: t[0])

    blink_period = 66 + (sum(ord(c) for c in inst_id) % 21)
    blink_start_off = 22 + (sum(ord(c) for c in inst_id) % 13)
    blink_frames: set[int] = set()
    for bc in range(blink_start_off, max(1, frame_end - 2), blink_period):
        blink_frames.update((bc, bc + 1, bc + 2))

    # Duplicate material per instance so multiple actors sharing the same asset have independent facial states!
    updated_count = 0
    for mat in target_mats:
        inst_mat = mat.copy()
        inst_mat.name = f"{inst_id}_{mat.name}"
        for child in arm_obj.children:
            if child.type == "MESH" and child.data is not None:
                for idx, m in enumerate(child.data.materials):
                    if m == mat:
                        child.data.materials[idx] = inst_mat

        nt = inst_mat.node_tree
        mapping = nt.nodes.get("VAS_FaceAtlas_Mapping")
        if mapping is None:
            continue
        slots = json.loads(str(inst_mat.get("vas_face_slots_json") or json.dumps(DEFAULT_FACE_SLOTS)))
        grid = list(inst_mat.get("vas_face_grid") or [4, 2])
        cols, rows = max(1, int(grid[0])), max(1, int(grid[1]))

        prev_coord: Optional[Tuple[int, int]] = None
        for f in range(1, frame_end + 1):
            base_expr = "glare"
            for kf_f, kf_expr in parsed_kfs:
                if f >= kf_f:
                    base_expr = kf_expr

            chosen_expr = base_expr
            amp_idx = f - 1 - 6
            amp = float(lip_sync_frames[amp_idx]) if 0 <= amp_idx < len(lip_sync_frames) else 0.0
            if amp > 0.18 and "talk" in slots:
                if base_expr in ("roar", "roar_fangs", "angry") and amp > 0.58 and "roar" in slots:
                    chosen_expr = "roar"
                else:
                    chosen_expr = "talk"
            elif f in blink_frames and base_expr not in ("roar", "roar_fangs", "shock", "food_love") and "blink" in slots:
                chosen_expr = "blink"

            col, row = resolve_expression_tile(chosen_expr, slots)
            if (col, row) != prev_coord or f == 1:
                u_off = col / float(cols)
                v_off = (rows - 1 - row) / float(rows)
                mapping.inputs["Location"].default_value = (u_off, v_off, 0.0)
                mapping.inputs["Location"].keyframe_insert(data_path="default_value", frame=f)
                prev_coord = (col, row)

        if nt.animation_data and nt.animation_data.action:
            _set_action_fcurves_constant(nt.animation_data.action)
        updated_count += 1

    return updated_count
