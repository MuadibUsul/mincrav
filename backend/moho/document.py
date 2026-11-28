"""Native Moho Pro 13/14 `.moho` / `.mohoproj` Document Serializer & Inspector.

Generates 100% authentic Moho 13+ JSON documents (`version: 1040`, `Project.mohoproj` inside ZIP)
supporting `BoneLayer` (with native Flexi-Bind & Bone Dynamics spring physics), `ImageLayer`
(exact pixel-to-Moho aspect scaling), `SwitchLayer` (expressions & audio lip-sync), and
Moho Camera `track` / `zoom` / `roll` channels.
"""

from __future__ import annotations

import copy
import json
import math
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

MOHO_DOC_VERSION = 1040
# Moho workspace vertical coordinate span is [-1.0, +1.0] (total height = 2.0 units)
MOHO_VIEWPORT_HEIGHT = 2.0

# Moho interpolation modes (`im` field in Project.mohoproj)
INTERP_LINEAR = 0
INTERP_SMOOTH = 1
INTERP_EASE_IN_OUT = 2
INTERP_STEP = 5


def _interp_entry(mode: int = INTERP_SMOOTH) -> Dict[str, Any]:
    return {
        "im": int(mode),
        "v1": 0.1,
        "v2": 0.5,
        "in": 1,
        "h": 0,
        "s": False,
        "t": 0,
    }


def make_channel(
    ch_type: str,
    keys: Sequence[Tuple[int, Any, int]],
) -> Dict[str, Any]:
    """Build a Moho animated channel (`Val`, `Vec2`, `Vec3`, `Bool`, `String`)."""
    ordered = sorted(keys, key=lambda item: int(item[0]))
    # Deduplicate same frame keeping last value
    dedup: List[Tuple[int, Any, int]] = []
    for fr, val, im in ordered:
        if dedup and dedup[-1][0] == int(fr):
            dedup[-1] = (int(fr), val, int(im))
        else:
            dedup.append((int(fr), val, int(im)))
    return {
        "type": ch_type,
        "ref": False,
        "mute": False,
        "when": [k[0] for k in dedup],
        "val": [k[1] for k in dedup],
        "interp": [_interp_entry(k[2]) for k in dedup],
    }


def val_channel(default_val: float, extra_keys: Sequence[Tuple[int, float, int]] = ()) -> Dict[str, Any]:
    keys: List[Tuple[int, float, int]] = [(0, float(default_val), INTERP_SMOOTH)]
    for fr, v, im in extra_keys:
        keys.append((int(fr), float(v), int(im)))
    return make_channel("Val", keys)


def vec2_channel(
    default_xy: Tuple[float, float],
    extra_keys: Sequence[Tuple[int, Tuple[float, float], int]] = (),
) -> Dict[str, Any]:
    keys: List[Tuple[int, Dict[str, float], int]] = [
        (0, {"x": float(default_xy[0]), "y": float(default_xy[1])}, INTERP_SMOOTH)
    ]
    for fr, xy, im in extra_keys:
        keys.append((int(fr), {"x": float(xy[0]), "y": float(xy[1])}, int(im)))
    return make_channel("Vec2", keys)


def vec3_channel(
    default_xyz: Tuple[float, float, float],
    extra_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
) -> Dict[str, Any]:
    keys: List[Tuple[int, Dict[str, float], int]] = [
        (0, {"x": float(default_xyz[0]), "y": float(default_xyz[1]), "z": float(default_xyz[2])}, INTERP_SMOOTH)
    ]
    for fr, xyz, im in extra_keys:
        keys.append((int(fr), {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}, int(im)))
    return make_channel("Vec3", keys)


def bool_channel(default_val: bool, extra_keys: Sequence[Tuple[int, bool, int]] = ()) -> Dict[str, Any]:
    keys: List[Tuple[int, bool, int]] = [(0, bool(default_val), INTERP_STEP)]
    for fr, v, im in extra_keys:
        keys.append((int(fr), bool(v), int(im)))
    return make_channel("Bool", keys)


def string_channel(default_val: str, extra_keys: Sequence[Tuple[int, str, int]] = ()) -> Dict[str, Any]:
    # Moho 13 String channels (SwitchLayer `switch_keys`) require `im=1` to evaluate keyframes cleanly
    keys: List[Tuple[int, str, int]] = [(0, str(default_val), INTERP_SMOOTH)]
    for fr, v, _im in extra_keys:
        keys.append((int(fr), str(v), INTERP_SMOOTH))
    return make_channel("String", keys)


def _base_layer_fields(
    name: str,
    *,
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotation_z_deg: float = 0.0,
    origin: Tuple[float, float] = (0.0, 0.0),
    parent_bone: int = -1,
    flexi_bone_subset: str = "",
    visible: bool = True,
    flip_h: bool = False,
    opacity: float = 1.0,
    translation_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    scale_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    rotation_z_keys_deg: Sequence[Tuple[int, float, int]] = (),
    opacity_keys: Sequence[Tuple[int, float, int]] = (),
    visibility_keys: Sequence[Tuple[int, bool, int]] = (),
) -> Dict[str, Any]:
    rz_keys_rad = [(fr, math.radians(deg), im) for fr, deg, im in rotation_z_keys_deg]
    return {
        "name": name,
        "uuid": str(uuid.uuid4()),
        "label_col": 0,
        "quality_flags": 4094,
        "animated_layer_effects": False,
        "origin": {"x": float(origin[0]), "y": float(origin[1])},
        "parent_bone": int(parent_bone),
        "visible": bool(visible),
        "shown_in_timeline": False,
        "consolidated_channels": False,
        "render_only": False,
        "edit_only": False,
        "scale_compensation": True,
        "scale_normalization": 1.0,
        "rotate_to_follow": False,
        "face_camera": False,
        "face_camera_mode": 2,
        "masking": 0,
        "mask_expansion": False,
        "blend_mode": 0,
        "camera_immune": False,
        "dof_immune": False,
        "flexi_bone_subset": str(flexi_bone_subset),
        "flexi_bone_elbow": False,
        "timing_offset": 0,
        "transforms": {
            "translation": vec3_channel(translation, translation_keys),
            "scale": vec3_channel(scale, scale_keys),
            "rotation_x": val_channel(0.0),
            "rotation_y": val_channel(0.0),
            "rotation_z": val_channel(math.radians(rotation_z_deg), rz_keys_rad),
            "flip_h": bool_channel(flip_h),
            "flip_v": bool_channel(False),
            "shear": vec3_channel((0.0, 0.0, 0.0)),
        },
        "layer_effects": {
            "visibility": bool_channel(visible, visibility_keys),
            "opacity": val_channel(opacity, opacity_keys),
        },
    }


def measure_image_moho_size(
    image_path: Path,
    *,
    doc_height_px: int = 1080,
    pixel_scale: float = 1.0,
) -> Tuple[float, float]:
    """Convert real PNG pixel dimensions to Moho workspace units (where viewport height == 2.0)."""
    px_per_unit = float(max(64, doc_height_px)) / MOHO_VIEWPORT_HEIGHT
    if image_path.is_file():
        with Image.open(image_path) as im:
            w_px, h_px = im.size
        return (
            round((w_px / px_per_unit) * float(pixel_scale), 6),
            round((h_px / px_per_unit) * float(pixel_scale), 6),
        )
    return (round(2.0 * float(pixel_scale), 6), round(2.0 * float(pixel_scale), 6))


def make_image_layer(
    name: str,
    image_path: Path | str,
    *,
    width: Optional[float] = None,
    height: Optional[float] = None,
    doc_height_px: int = 1080,
    pixel_scale: float = 1.0,
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotation_z_deg: float = 0.0,
    origin: Tuple[float, float] = (0.0, 0.0),
    parent_bone: int = -1,
    flexi_bone_subset: str = "",
    visible: bool = True,
    flip_h: bool = False,
    opacity: float = 1.0,
    translation_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    scale_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    rotation_z_keys_deg: Sequence[Tuple[int, float, int]] = (),
    opacity_keys: Sequence[Tuple[int, float, int]] = (),
    visibility_keys: Sequence[Tuple[int, bool, int]] = (),
) -> Dict[str, Any]:
    """Create a native Moho 13 `ImageLayer` with exact aspect ratio and optional bone binding."""
    p = Path(image_path)
    norm_path = str(p.resolve()).replace("\\", "/") if p.exists() else str(image_path).replace("\\", "/")
    if width is None or height is None:
        mw, mh = measure_image_moho_size(p, doc_height_px=doc_height_px, pixel_scale=pixel_scale)
        width = mw if width is None else float(width)
        height = mh if height is None else float(height)

    layer = {
        "type": "ImageLayer",
        "image_path": norm_path,
        "quality_level": 1,
        "interpreted_fps": -1.0,
        "avi_alpha": False,
        "movie_looping": False,
        "reverse_movie": False,
        "persist_first_frame": False,
        "persist_last_frame": False,
        "sampling_mode": 1,
        "premultiplied_movie": False,
        "width": round(float(width), 6),
        "height": round(float(height), 6),
        "image_cropped": False,
    }
    layer.update(
        _base_layer_fields(
            name,
            translation=translation,
            scale=scale,
            rotation_z_deg=rotation_z_deg,
            origin=origin,
            parent_bone=parent_bone,
            flexi_bone_subset=flexi_bone_subset,
            visible=visible,
            flip_h=flip_h,
            opacity=opacity,
            translation_keys=translation_keys,
            scale_keys=scale_keys,
            rotation_z_keys_deg=rotation_z_keys_deg,
            opacity_keys=opacity_keys,
            visibility_keys=visibility_keys,
        )
    )
    return layer


def make_bone(
    name: str,
    *,
    parent: int = -1,
    pos: Tuple[float, float] = (0.0, 0.0),
    angle_deg: float = 0.0,
    length: float = 0.25,
    strength: float = 0.30,
    dynamics: bool = False,
    torque_force: float = 2.0,
    spring_force: float = 2.5,
    damping_force: float = 1.2,
    pos_keys: Sequence[Tuple[int, Tuple[float, float], int]] = (),
    angle_keys_deg: Sequence[Tuple[int, float, int]] = (),
    scale_keys: Sequence[Tuple[int, float, int]] = (),
) -> Dict[str, Any]:
    """Create a native Moho 13 Skeleton `Bone` entry."""
    ang_rad_keys = [(fr, math.radians(deg), im) for fr, deg, im in angle_keys_deg]
    return {
        "type": "Bone",
        "name": name,
        "parent": int(parent),
        "angle_control_parent": -1,
        "angle_control_scale": 1.0,
        "pos_control_parent": -1,
        "pos_control_scale": {"x": 1.0, "y": 1.0},
        "scale_control_parent": -1,
        "scale_control_scale": 1.0,
        "selected": False,
        "hidden": False,
        "shy": False,
        "length": round(float(length), 6),
        "strength": round(float(strength), 6),
        "ignored_by_ik": False,
        "physics_radius": -1.0,
        "physics_return_to_zero": False,
        "physics_motor_speed": val_channel(0.0),
        "physics_torque": 10.0,
        "physics_lock_tip": False,
        "offset": {"x": 0.0, "y": 0.0},
        "fixed_angle": False,
        "scaling_mode": 2,
        "squash_stretch_scaling": 1.0,
        "max_auto_scaling": 1.0,
        "constraints": False,
        "min_constraint": -1.22173,
        "max_constraint": 1.22173,
        "bone_dynamics": bool_channel(bool(dynamics)),
        "torque_force": float(torque_force),
        "spring_force": float(spring_force),
        "damping_force": float(damping_force),
        "anim_pos": vec2_channel(pos, pos_keys),
        "anim_angle": val_channel(math.radians(angle_deg), ang_rad_keys),
        "anim_scale": val_channel(1.0, scale_keys),
        "flip_h": bool_channel(False),
        "flip_v": bool_channel(False),
        "target_bone": val_channel(-1.0),
        "anim_parent": val_channel(float(parent)),
        "ik_lock": bool_channel(False),
        "ik_parent_target": vec2_channel((0.0, 0.0)),
        "ik_global_angle": val_channel(0.0),
    }


def make_bone_layer(
    name: str,
    bones: List[Dict[str, Any]],
    child_layers: List[Dict[str, Any]],
    *,
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    flip_h: bool = False,
    binding_mode: int = 1,
    translation_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    scale_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
) -> Dict[str, Any]:
    """Create a native Moho 13 `BoneLayer` containing skeleton bones and bound child layers."""
    layer: Dict[str, Any] = {
        "type": "BoneLayer",
        "expanded": True,
        "group_mask": 0,
        "depth_sort": False,
        "distance_sort": False,
        "skeleton": {
            "type": "Skeleton",
            "binding_mode": int(binding_mode),
            "bones": bones,
        },
        "grandpa_bone": False,
        "layers": child_layers,
    }
    layer.update(
        _base_layer_fields(
            name,
            translation=translation,
            scale=scale,
            flip_h=flip_h,
            translation_keys=translation_keys,
            scale_keys=scale_keys,
        )
    )
    return layer


def make_switch_layer(
    name: str,
    child_layers: List[Dict[str, Any]],
    default_value: str,
    *,
    switch_keys: Sequence[Tuple[int, str, int]] = (),
    parent_bone: int = -1,
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotation_z_deg: float = 0.0,
    flip_h: bool = False,
    translation_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    scale_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    rotation_z_keys_deg: Sequence[Tuple[int, float, int]] = (),
) -> Dict[str, Any]:
    """Create a native Moho 13/14 `SwitchLayer` for facial expressions, poses, hands, and lip-sync."""
    layer: Dict[str, Any] = {
        "type": "SwitchLayer",
        "expanded": True,
        "frame_by_frame": False,
        "previewAlignment": 0,
        "switch_data": "",
        "switch_interpolation": False,
        "switch_keys": string_channel(default_value, switch_keys),
        "skeleton": {"type": "Skeleton", "binding_mode": 1, "bones": []},
        "layers": child_layers,
    }
    layer.update(
        _base_layer_fields(
            name,
            translation=translation,
            scale=scale,
            rotation_z_deg=rotation_z_deg,
            parent_bone=parent_bone,
            flip_h=flip_h,
            translation_keys=translation_keys,
            scale_keys=scale_keys,
            rotation_z_keys_deg=rotation_z_keys_deg,
        )
    )
    return layer


def build_moho_document(
    layers: List[Dict[str, Any]],
    *,
    width: int = 1920,
    height: int = 1080,
    fps: float = 24.0,
    start_frame: int = 1,
    end_frame: int = 120,
    back_color: Tuple[int, int, int, int] = (245, 240, 232, 255),
    camera_track_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    camera_zoom_keys: Sequence[Tuple[int, float, int]] = (),
    camera_roll_keys_deg: Sequence[Tuple[int, float, int]] = (),
    depth_of_field: bool = False,
    comment: str = "Generated by MC-AutoStudio Moho 2D Engine",
) -> Dict[str, Any]:
    """Construct a complete, Moho 13/14-compatible `Project.mohoproj` JSON dictionary."""
    now_str = datetime.now(timezone.utc).strftime("%a %b %d %H:%M:%S %Y")
    # Default Moho camera sits at z = 1.732051 (~60° vertical FoV framing y in [-1, +1] exactly!)
    default_cam_z = 1.732051
    roll_rad_keys = [(fr, math.radians(deg), im) for fr, deg, im in camera_roll_keys_deg]
    return {
        "mime_type": "application/x-vnd.lm_mohodoc",
        "version": MOHO_DOC_VERSION,
        "major_version": 1,
        "rev_version": 0,
        "comment": comment,
        "doc_uuid": str(uuid.uuid4()),
        "created_date": now_str,
        "modified_date": now_str,
        "project_data": {
            "width": int(width),
            "height": int(height),
            "start_frame": int(start_frame),
            "end_frame": int(end_frame),
            "fps": float(fps),
            "back_color": {
                "r": int(back_color[0]),
                "g": int(back_color[1]),
                "b": int(back_color[2]),
                "a": int(back_color[3]),
            },
            "noise_grain": 0,
            "pixelation": 0,
            "antialiasing": True,
            "depth_sort": False,
            "distance_sort": False,
            "depth_of_field": bool(depth_of_field),
            "focus_distance": default_cam_z,
            "focus_range": 1.2,
            "focus_blur": 0.015,
            "global_render_style_fill_style": 0,
            "global_render_style_line_style": 0,
            "global_render_style_layer_style": 0,
            "global_render_style_minimize_randomness": True,
            "stereo_mode": 0,
            "stereo_separation": -1.0,
            "extra_swf_frame": False,
            "color_palette": "Basic Colors.png",
            "soundtrack": "",
        },
        "styles": [],
        "layercomps": [],
        "metadata": {},
        "action_refs": [],
        "animated_values": {
            "camera_track": vec3_channel((0.0, 0.0, default_cam_z), camera_track_keys),
            "camera_zoom": val_channel(1.047198, camera_zoom_keys),
            "camera_roll": val_channel(0.0, roll_rad_keys),
            "camera_pan_tilt": vec2_channel((0.0, 0.0)),
        },
        "layers": layers,
    }


def save_moho_file(doc: Dict[str, Any], out_path: Path) -> Path:
    """Write a Moho document as `.moho` (ZIP containing `Project.mohoproj`) or raw `.mohoproj` JSON."""
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc, indent=2, ensure_ascii=True).encode("ascii")
    if out_path.suffix.lower() == ".mohoproj":
        out_path.write_bytes(payload)
    else:
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("Project.mohoproj", payload)
    return out_path


def load_moho_document(path: Path) -> Dict[str, Any]:
    """Load a `.moho` ZIP archive or raw `.mohoproj` JSON file into a Python dict."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Moho project file not found: {path}")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            proj_name = next((n for n in zf.namelist() if n.lower().endswith(".mohoproj")), "Project.mohoproj")
            raw = zf.read(proj_name).decode("utf-8", errors="replace")
            return dict(json.loads(raw))
    return dict(json.loads(path.read_text(encoding="utf-8", errors="replace")))


def _walk_layers(layers: Iterable[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    for lyr in layers or ():
        yield lyr
        sub = lyr.get("layers")
        if isinstance(sub, list):
            yield from _walk_layers(sub)


def inspect_moho_file(path: Path) -> Dict[str, Any]:
    """Inspect any `.moho` / `.mohoproj` file and report dimensions, bones, switch layers, and images."""
    doc = load_moho_document(path)
    pd = doc.get("project_data") or {}
    bone_layers: List[Dict[str, Any]] = []
    switch_layers: List[Dict[str, Any]] = []
    image_paths: List[str] = []
    layer_counts: Dict[str, int] = {}

    for lyr in _walk_layers(doc.get("layers") or []):
        ltype = str(lyr.get("type") or "Unknown")
        layer_counts[ltype] = layer_counts.get(ltype, 0) + 1
        if ltype == "BoneLayer":
            bones = [str(b.get("name") or "") for b in ((lyr.get("skeleton") or {}).get("bones") or [])]
            bone_layers.append({"name": lyr.get("name"), "bone_count": len(bones), "bones": bones})
        elif ltype == "SwitchLayer":
            children = [str(c.get("name") or "") for c in (lyr.get("layers") or [])]
            switch_layers.append({"name": lyr.get("name"), "options": children})
        elif ltype == "ImageLayer":
            ip = str(lyr.get("image_path") or "")
            if ip:
                image_paths.append(ip)

    return {
        "file": str(path.resolve()),
        "version": doc.get("version"),
        "width": pd.get("width", 1920),
        "height": pd.get("height", 1080),
        "fps": pd.get("fps", 24.0),
        "start_frame": pd.get("start_frame", 1),
        "end_frame": pd.get("end_frame", 120),
        "layer_counts": layer_counts,
        "bone_layers": bone_layers,
        "switch_layers": switch_layers,
        "image_count": len(image_paths),
        "images": image_paths,
    }


def clone_moho_layer(layer: Dict[str, Any], new_name: Optional[str] = None) -> Dict[str, Any]:
    """Deep-copy a Moho layer subtree with fresh UUIDs so multiple instances never collide."""
    cloned = copy.deepcopy(layer)
    if new_name:
        cloned["name"] = new_name
    for lyr in _walk_layers([cloned]):
        if "uuid" in lyr:
            lyr["uuid"] = str(uuid.uuid4())
    return cloned
