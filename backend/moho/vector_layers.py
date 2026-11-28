"""Universal Native Moho 13/14 Vector (`MeshLayer`) & Masking (`GroupLayer`) Builder.

Generates 100% authentic Moho 14 native Bezier vector artwork with:
- Smooth & peaked Bezier curves (`smoothness`, variable per-vertex `width`, rounded ink caps)
- Layered cel-shading fills, shadow crescents, stripes, and tapered ink strokes
- Point-level bone binding (`parent: bone_idx`) & selective Flexi-Bind (`-2`)
- Studio-grade `GroupLayer` masking (`group_mask=2` "Hide All") for clipped eyes & moving pupils
- Universal reusable `build_masked_eye_rig(...)` and `build_viseme_mouth_switch(...)` facial assemblies
"""

from __future__ import annotations

import math
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.moho.document import (
    INTERP_SMOOTH,
    INTERP_STEP,
    _base_layer_fields,
    bool_channel,
    make_channel,
    make_switch_layer,
    string_channel,
    val_channel,
    vec2_channel,
)

RGBA = Tuple[float, float, float, float]


def rgba_u8(r: int, g: int, b: int, a: int = 255) -> RGBA:
    """Convert 0..255 sRGB integers to Moho 0.0..1.0 float RGBA."""
    return (round(r / 255.0, 5), round(g / 255.0, 5), round(b / 255.0, 5), round(a / 255.0, 5))


def color_channel(
    default_rgba: RGBA,
    extra_keys: Sequence[Tuple[int, RGBA, int]] = (),
) -> Dict[str, Any]:
    keys: List[Tuple[int, Dict[str, float], int]] = [
        (0, {"r": float(default_rgba[0]), "g": float(default_rgba[1]), "b": float(default_rgba[2]), "a": float(default_rgba[3])}, INTERP_SMOOTH)
    ]
    for fr, col, im in extra_keys:
        keys.append((int(fr), {"r": float(col[0]), "g": float(col[1]), "b": float(col[2]), "a": float(col[3])}, int(im)))
    return make_channel("Color", keys)


def make_group_layer(
    name: str,
    child_layers: List[Dict[str, Any]],
    *,
    group_mask: int = 0,
    parent_bone: int = -1,
    masking: int = 0,
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotation_z_deg: float = 0.0,
    origin: Tuple[float, float] = (0.0, 0.0),
    flip_h: bool = False,
    translation_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    scale_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
    rotation_z_keys_deg: Sequence[Tuple[int, float, int]] = (),
) -> Dict[str, Any]:
    """Create a native Moho 13/14 `GroupLayer` (supports `group_mask=2` Hide-All masking!)."""
    layer: Dict[str, Any] = {
        "type": "GroupLayer",
        "expanded": True,
        "group_mask": int(group_mask),
        "depth_sort": False,
        "distance_sort": False,
        "layers": child_layers,
    }
    layer.update(
        _base_layer_fields(
            name,
            translation=translation,
            scale=scale,
            rotation_z_deg=rotation_z_deg,
            origin=origin,
            parent_bone=parent_bone,
            flip_h=flip_h,
            translation_keys=translation_keys,
            scale_keys=scale_keys,
            rotation_z_keys_deg=rotation_z_keys_deg,
        )
    )
    layer["masking"] = int(masking)
    return layer


class VectorMeshBuilder:
    """Ergonomic builder for Moho 14 native `MeshLayer` (Bezier curves + cel fills + variable ink strokes)."""

    def __init__(self) -> None:
        self._points: List[Dict[str, Any]] = []
        self._curves: List[Dict[str, Any]] = []
        self._shapes: List[Dict[str, Any]] = []
        self._shape_order: List[int] = []
        self._next_shape_id = 0

    def add_polygon(
        self,
        pts: Sequence[Tuple[float, float]],
        *,
        fill_rgba: Optional[RGBA] = None,
        line_rgba: Optional[RGBA] = None,
        line_width: float = 0.0085,
        closed: bool = True,
        smoothness: float = 0.35,
        point_smoothness: Optional[Sequence[float]] = None,
        point_widths: Optional[Sequence[float]] = None,
        parent_bone: int = -2,
        point_parents: Optional[Sequence[int]] = None,
        shape_name: str = "",
    ) -> int:
        """Add a Bezier curve + optional Fill/Outline shape to this vector layer; returns shape_id."""
        n = len(pts)
        if n < 2:
            return -1
        c_idx = len(self._curves)
        pt_indices: List[int] = []

        for local_i, (x, y) in enumerate(pts):
            p_idx = len(self._points)
            w_val = float(point_widths[local_i]) if (point_widths and local_i < len(point_widths)) else 1.0
            pb = int(point_parents[local_i]) if (point_parents and local_i < len(point_parents)) else int(parent_bone)
            self._points.append(
                {
                    "type": "Point",
                    "position": vec2_channel((round(float(x), 6), round(float(y), 6))),
                    "width": val_channel(w_val),
                    "parent": pb,
                    "selected": False,
                    "colored": False,
                    "color": color_channel((1.0, 1.0, 1.0, 1.0)),
                    "color_strength": val_channel(1.0),
                    "curves": [{"curve": c_idx, "curve_points": local_i}],
                }
            )
            pt_indices.append(p_idx)

        curve_pts: List[Dict[str, Any]] = []
        for local_i, p_idx in enumerate(pt_indices):
            sm = float(point_smoothness[local_i]) if (point_smoothness and local_i < len(point_smoothness)) else float(smoothness)
            curve_pts.append(
                {
                    "point": p_idx,
                    "segments_on": True,
                    "smoothness": val_channel(round(sm, 5)),
                    "weight_in": val_channel(1.0),
                    "weight_out": val_channel(1.0),
                    "offset_in": val_channel(0.0),
                    "offset_out": val_channel(0.0),
                }
            )

        self._curves.append(
            {
                "type": "Curve",
                "num_points": n,
                "closed": bool(closed),
                "profile_layer_uuid": "",
                "profile_curve_id": -1,
                "profile_repeat": 16,
                "points": curve_pts,
                "start_percent": val_channel(-0.1),
                "end_percent": val_channel(1.1),
            }
        )

        has_fill = fill_rgba is not None and closed
        has_outline = line_rgba is not None and line_width > 0.0
        if not has_fill and not has_outline:
            return -1

        seg_count = n if closed else (n - 1)
        sid = self._next_shape_id
        self._next_shape_id += 1
        eff_fill = fill_rgba if fill_rgba is not None else (0.0, 0.0, 0.0, 0.0)
        eff_line = line_rgba if line_rgba is not None else (0.14, 0.10, 0.08, 1.0)

        self._shapes.append(
            {
                "type": "Shape",
                "name": shape_name or f"S{sid + 1}",
                "id": sid,
                "selected": False,
                "has_fill": bool(has_fill),
                "has_outline": bool(has_outline),
                "fill_allowed": bool(closed),
                "effect_scale": val_channel(1.0),
                "effect_rotation": val_channel(0.0),
                "effect_offset": vec2_channel((0.0, 0.0)),
                "3d_thickness": val_channel(0.125),
                "edges": {
                    "curve": [c_idx] * seg_count,
                    "segment": list(range(seg_count)),
                    "flag": [0] * seg_count,
                },
                "style": {
                    "type": "Style",
                    "name": "",
                    "uuid": str(uuid.uuid4()),
                    "define_fill_color": False,
                    "fill_color": color_channel(eff_fill),
                    "define_line_width": False,
                    "line_width": round(float(line_width), 6),
                    "define_line_col": False,
                    "line_color": color_channel(eff_line),
                    "line_caps": 1,
                    "brush_name": "",
                    "brush_align": False,
                    "brush_jitter": 6.283185,
                    "brush_spacing": 0.25,
                    "brush_angle_drift": 0.0,
                    "brush_randomize": False,
                    "brush_merged_alpha": False,
                    "brush_tint": True,
                    "brush_rand_order": False,
                },
                "inherited_style_name": "",
                "inherited_style2_name": "",
            }
        )
        self._shape_order.append(sid)
        return sid

    def add_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        *,
        n: int = 12,
        rot_deg: float = 0.0,
        fill_rgba: Optional[RGBA] = None,
        line_rgba: Optional[RGBA] = None,
        line_width: float = 0.0085,
        parent_bone: int = -2,
        shape_name: str = "",
    ) -> int:
        rad = math.radians(rot_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        pts: List[Tuple[float, float]] = []
        for i in range(max(6, n)):
            th = 2.0 * math.pi * i / float(max(6, n))
            lx = rx * math.cos(th)
            ly = ry * math.sin(th)
            pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
        return self.add_polygon(
            pts,
            fill_rgba=fill_rgba,
            line_rgba=line_rgba,
            line_width=line_width,
            closed=True,
            smoothness=0.33,
            parent_bone=parent_bone,
            shape_name=shape_name,
        )

    def add_capsule(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        r0: float,
        r1: Optional[float] = None,
        *,
        fill_rgba: Optional[RGBA] = None,
        line_rgba: Optional[RGBA] = None,
        line_width: float = 0.0085,
        parent_bone: int = -2,
        shape_name: str = "",
    ) -> int:
        """Add a smoothly tapered limb/tail capsule with rounded overlapping joint caps (zero joint cracks!)."""
        r_end = r0 if r1 is None else r1
        dx, dy = x1 - x0, y1 - y0
        ln = max(1e-5, math.hypot(dx, dy))
        ux, uy = dx / ln, dy / ln
        nx, ny = -uy, ux

        pts: List[Tuple[float, float]] = []
        # Rounded cap around (x0, y0)
        for deg in (-90, -135, 180, 135, 90):
            a = math.radians(deg)
            ca, sa = math.cos(a), math.sin(a)
            pts.append((x0 + r0 * (ca * ux + sa * nx), y0 + r0 * (ca * uy + sa * ny)))
        # Rounded cap around (x1, y1)
        for deg in (90, 45, 0, -45, -90):
            a = math.radians(deg)
            ca, sa = math.cos(a), math.sin(a)
            pts.append((x1 + r_end * (ca * ux + sa * nx), y1 + r_end * (ca * uy + sa * ny)))

        return self.add_polygon(
            pts,
            fill_rgba=fill_rgba,
            line_rgba=line_rgba,
            line_width=line_width,
            closed=True,
            smoothness=0.32,
            parent_bone=parent_bone,
            shape_name=shape_name,
        )

    def add_stroke(
        self,
        pts: Sequence[Tuple[float, float]],
        *,
        line_rgba: RGBA,
        line_width: float = 0.007,
        smoothness: float = 0.35,
        taper_ends: bool = True,
        parent_bone: int = -2,
        shape_name: str = "",
    ) -> int:
        """Add an open hand-inked stroke (stripes, scar, whiskers, brows, creases) with optional tapered tips."""
        n = len(pts)
        widths = None
        if taper_ends and n >= 3:
            widths = [0.35 if (i == 0 or i == n - 1) else 1.0 for i in range(n)]
        return self.add_polygon(
            pts,
            fill_rgba=None,
            line_rgba=line_rgba,
            line_width=line_width,
            closed=False,
            smoothness=smoothness,
            point_widths=widths,
            parent_bone=parent_bone,
            shape_name=shape_name,
        )

    def build(
        self,
        name: str,
        *,
        parent_bone: int = -1,
        flexi_bone_subset: str = "",
        masking: int = 0,
        exclude_lines_from_mask: bool = False,
        translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        rotation_z_deg: float = 0.0,
        origin: Tuple[float, float] = (0.0, 0.0),
        visible: bool = True,
        translation_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
        scale_keys: Sequence[Tuple[int, Tuple[float, float, float], int]] = (),
        rotation_z_keys_deg: Sequence[Tuple[int, float, int]] = (),
    ) -> Dict[str, Any]:
        layer: Dict[str, Any] = {
            "type": "MeshLayer",
            "antialiasing": True,
            "noisy_shapes": False,
            "noisy_lines": False,
            "animated_noise": False,
            "extra_lines": 0,
            "extra_sketchy": False,
            "gap_filling": True,
            "exclude_lines_from_mask": bool(exclude_lines_from_mask),
            "noise_amp": 0.015,
            "noise_scale": 0.08,
            "noise_interval": 1,
            "follow_curve": -1,
            "follow_bending": False,
            "follow_layer_uuid": "",
            "distortion_layer_uuid": "",
            "mesh": {
                "type": "Mesh",
                "curve_interpretation": 1,
                "next_shape_id": self._next_shape_id,
                "points": self._points,
                "curves": self._curves,
                "shapes": self._shapes,
                "shape_order": string_channel(" ".join(str(i) for i in self._shape_order)),
                "anim_shape_order": False,
                "groups": [],
            },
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
                translation_keys=translation_keys,
                scale_keys=scale_keys,
                rotation_z_keys_deg=rotation_z_keys_deg,
            )
        )
        layer["masking"] = int(masking)
        return layer


def build_masked_eye_rig(
    name: str,
    *,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    iris_rgba: RGBA,
    sclera_rgba: RGBA = (0.99, 0.98, 0.94, 1.0),
    pupil_rgba: RGBA = (0.08, 0.06, 0.05, 1.0),
    eyelid_rgba: RGBA = (0.88, 0.56, 0.25, 1.0),
    ink_rgba: RGBA = (0.16, 0.11, 0.08, 1.0),
    line_width: float = 0.0075,
    parent_bone: int = -1,
    slit_pupil: bool = False,
) -> Dict[str, Any]:
    """Build a universal studio-grade Masked 2D Eye GroupLayer (real moving pupil + eyelids clipped cleanly!).

    Child layers (accessible by name for `acting_animator.py`):
    - `Sclera_Mask` (`masking=2` Add to mask)
    - `Pupil` (`masking=0` Masked — translate `(x, y)` to look anywhere without leaving sclera!)
    - `Upper_Eyelid` (`masking=0` Masked — translate `y` & rotate `z` for blinks, glares & fierce slants!)
    - `Lower_Eyelid` (`masking=0` Masked — translate `y` up for angry squint or happy smile!)
    - `Eye_Outline` (`masking=1` Don't mask — crisp ink border always cleanly on top!)
    """
    # 1. Sclera Mask (origin at eye center `(cx, cy)` so local coords are symmetric around `(0, 0)`)
    m_sclera = VectorMeshBuilder()
    m_sclera.add_ellipse(0.0, 0.0, rx, ry, n=14, fill_rgba=sclera_rgba, line_rgba=None, shape_name="Sclera")
    lyr_sclera = m_sclera.build("Sclera_Mask", masking=2)

    # 2. Iris + Pupil + Dual Anime Catchlight Sparkles
    m_pupil = VectorMeshBuilder()
    ir_rx = rx * 0.52
    ir_ry = ry * 0.64
    m_pupil.add_ellipse(0.0, 0.0, ir_rx, ir_ry, n=12, fill_rgba=iris_rgba, line_rgba=ink_rgba, line_width=line_width * 0.55, shape_name="Iris")
    p_rx = ir_rx * (0.34 if slit_pupil else 0.54)
    p_ry = ir_ry * (0.76 if slit_pupil else 0.56)
    m_pupil.add_ellipse(0.0, 0.0, p_rx, p_ry, n=10, fill_rgba=pupil_rgba, line_rgba=None, shape_name="PupilCore")
    # Crisp anime white specular highlights
    m_pupil.add_ellipse(-ir_rx * 0.34, ir_ry * 0.32, ir_rx * 0.24, ir_ry * 0.22, n=8, fill_rgba=(1.0, 1.0, 1.0, 0.96), line_rgba=None, shape_name="SpecBig")
    m_pupil.add_ellipse(ir_rx * 0.28, -ir_ry * 0.26, ir_rx * 0.12, ir_ry * 0.12, n=8, fill_rgba=(1.0, 1.0, 1.0, 0.85), line_rgba=None, shape_name="SpecSmall")
    lyr_pupil = m_pupil.build("Pupil", masking=0)

    # 3. Upper Eyelid (rests just above top of eye at `y = +ry * 1.45`; drops down to `y = 0` for blink/glare!)
    lid_w = rx * 1.65
    lid_h = ry * 1.40
    m_ulid = VectorMeshBuilder()
    m_ulid.add_polygon(
        [(-lid_w, 0.0), (lid_w, 0.0), (lid_w, lid_h), (-lid_w, lid_h)],
        fill_rgba=eyelid_rgba,
        line_rgba=ink_rgba,
        line_width=line_width * 0.95,
        smoothness=0.05,
        shape_name="UpperLid",
    )
    lyr_ulid = m_ulid.build("Upper_Eyelid", masking=0, translation=(0.0, ry * 1.12, 0.0))

    # 4. Lower Eyelid (rests below bottom of eye at `y = -ry * 1.15`; rises up for squint/smirk!)
    m_llid = VectorMeshBuilder()
    m_llid.add_polygon(
        [(-lid_w, -lid_h), (lid_w, -lid_h), (lid_w, 0.0), (-lid_w, 0.0)],
        fill_rgba=eyelid_rgba,
        line_rgba=ink_rgba,
        line_width=line_width * 0.80,
        smoothness=0.05,
        shape_name="LowerLid",
    )
    lyr_llid = m_llid.build("Lower_Eyelid", masking=0, translation=(0.0, -ry * 1.14, 0.0))

    # 5. Crisp Unmasked Eye Outline on top
    m_out = VectorMeshBuilder()
    m_out.add_ellipse(0.0, 0.0, rx, ry, n=14, fill_rgba=None, line_rgba=ink_rgba, line_width=line_width, shape_name="EyeBorder")
    lyr_out = m_out.build("Eye_Outline", masking=1)

    return make_group_layer(
        name,
        [lyr_sclera, lyr_pupil, lyr_ulid, lyr_llid, lyr_out],
        group_mask=2,  # Hide All (clipped strictly to Sclera_Mask!)
        parent_bone=parent_bone,
        translation=(cx, cy, 0.0),
    )


def build_viseme_mouth_switch(
    name: str,
    *,
    cx: float,
    cy: float,
    scale: float = 1.0,
    ink_rgba: RGBA = (0.16, 0.11, 0.08, 1.0),
    inner_rgba: RGBA = (0.56, 0.16, 0.22, 1.0),
    tongue_rgba: RGBA = (0.86, 0.44, 0.48, 1.0),
    teeth_rgba: RGBA = (0.99, 0.98, 0.95, 1.0),
    line_width: float = 0.0046,
    parent_bone: int = -1,
    has_fangs: bool = True,
    canine_profile: bool = False,
) -> Dict[str, Any]:
    """Build a universal 8-state native vector `Mouth_Switch` (`rest/a/i/u/e/o/roar/smirk`) for lip-sync."""
    s = float(scale)
    children: List[Dict[str, Any]] = []

    # 1. mouth_rest (sleek noble line for canine profile, classic feline "w" muzzle for cat/mouse)
    m = VectorMeshBuilder()
    if canine_profile:
        m.add_stroke([(-0.048 * s, 0.002 * s), (0.0, -0.003 * s), (0.046 * s, 0.004 * s)], line_rgba=ink_rgba, line_width=line_width, taper_ends=True)
    else:
        m.add_stroke([(-0.042 * s, -0.005 * s), (-0.016 * s, 0.004 * s), (0.0, -0.004 * s), (0.016 * s, 0.004 * s), (0.042 * s, -0.005 * s)], line_rgba=ink_rgba, line_width=line_width, taper_ends=True)
    children.append(m.build("mouth_rest"))

    # 2. mouth_a (wide open speaking/shouting with tongue & upper teeth/fangs)
    m = VectorMeshBuilder()
    m.add_ellipse(0.0, -0.012 * s, 0.044 * s, 0.036 * s, n=12, fill_rgba=inner_rgba, line_rgba=ink_rgba, line_width=line_width)
    m.add_ellipse(0.0, -0.030 * s, 0.026 * s, 0.014 * s, n=10, fill_rgba=tongue_rgba, line_rgba=None)
    if has_fangs:
        m.add_polygon([(-0.030 * s, 0.014 * s), (-0.022 * s, -0.004 * s), (-0.014 * s, 0.014 * s)], fill_rgba=teeth_rgba, line_rgba=ink_rgba, line_width=line_width * 0.5, smoothness=0.0)
        m.add_polygon([(0.014 * s, 0.014 * s), (0.022 * s, -0.004 * s), (0.030 * s, 0.014 * s)], fill_rgba=teeth_rgba, line_rgba=ink_rgba, line_width=line_width * 0.5, smoothness=0.0)
    children.append(m.build("mouth_a"))

    # 3. mouth_i (wide bright grin / tight teeth)
    m = VectorMeshBuilder()
    m.add_polygon([(-0.048 * s, 0.010 * s), (0.048 * s, 0.010 * s), (0.044 * s, -0.014 * s), (-0.044 * s, -0.014 * s)], fill_rgba=teeth_rgba, line_rgba=ink_rgba, line_width=line_width, smoothness=0.22)
    m.add_stroke([(-0.040 * s, -0.002 * s), (0.040 * s, -0.002 * s)], line_rgba=ink_rgba, line_width=line_width * 0.5, taper_ends=False)
    children.append(m.build("mouth_i"))

    # 4. mouth_u (small rounded pursed lips)
    m = VectorMeshBuilder()
    m.add_ellipse(0.0, -0.008 * s, 0.020 * s, 0.020 * s, n=10, fill_rgba=inner_rgba, line_rgba=ink_rgba, line_width=line_width)
    children.append(m.build("mouth_u"))

    # 5. mouth_e (medium horizontal open)
    m = VectorMeshBuilder()
    m.add_ellipse(0.0, -0.010 * s, 0.042 * s, 0.022 * s, n=12, fill_rgba=inner_rgba, line_rgba=ink_rgba, line_width=line_width)
    m.add_polygon([(-0.030 * s, 0.008 * s), (0.030 * s, 0.008 * s), (0.028 * s, -0.002 * s), (-0.028 * s, -0.002 * s)], fill_rgba=teeth_rgba, line_rgba=None, smoothness=0.1)
    children.append(m.build("mouth_e"))

    # 6. mouth_o (tall rounded oval)
    m = VectorMeshBuilder()
    m.add_ellipse(0.0, -0.012 * s, 0.028 * s, 0.034 * s, n=12, fill_rgba=inner_rgba, line_rgba=ink_rgba, line_width=line_width)
    m.add_ellipse(0.0, -0.032 * s, 0.016 * s, 0.010 * s, n=8, fill_rgba=tongue_rgba, line_rgba=None)
    children.append(m.build("mouth_o"))

    # 7. mouth_roar (dramatic huge fierce snarl with sharp fangs!)
    m = VectorMeshBuilder()
    m.add_polygon(
        [(-0.062 * s, 0.004 * s), (-0.022 * s, 0.022 * s), (0.022 * s, 0.022 * s), (0.062 * s, 0.004 * s), (0.052 * s, -0.046 * s), (0.0, -0.054 * s), (-0.052 * s, -0.046 * s)],
        fill_rgba=inner_rgba, line_rgba=ink_rgba, line_width=line_width * 1.1, smoothness=0.28,
    )
    m.add_ellipse(0.0, -0.036 * s, 0.032 * s, 0.015 * s, n=10, fill_rgba=tongue_rgba, line_rgba=None)
    if has_fangs:
        for fx in (-0.034 * s, 0.034 * s):
            m.add_polygon([(fx - 0.010 * s, 0.014 * s), (fx, -0.012 * s), (fx + 0.010 * s, 0.014 * s)], fill_rgba=teeth_rgba, line_rgba=ink_rgba, line_width=line_width * 0.55, smoothness=0.0)
            m.add_polygon([(fx - 0.008 * s, -0.044 * s), (fx, -0.024 * s), (fx + 0.008 * s, -0.044 * s)], fill_rgba=teeth_rgba, line_rgba=ink_rgba, line_width=line_width * 0.55, smoothness=0.0)
    children.append(m.build("mouth_roar"))

    # 8. mouth_smirk (cocky/gentle sideways smile)
    m = VectorMeshBuilder()
    m.add_stroke([(-0.038 * s, -0.006 * s), (0.0, -0.002 * s), (0.038 * s, 0.014 * s)], line_rgba=ink_rgba, line_width=line_width, taper_ends=True)
    children.append(m.build("mouth_smirk"))

    return make_switch_layer(
        name,
        children,
        "mouth_rest",
        parent_bone=parent_bone,
        translation=(cx, cy, 0.0),
    )
