"""Universal API-Backed 2D High-Res Layered Puppet Forge (`layered_2d_puppet_v1`).

Bridges Text-to-Image APIs (OpenAI-compatible `gpt-image-1` / Volcengine Ark Seedream / Flux API)
OR local character PNG/PSD sheets into permanent, character-agnostic rigged 2D assets that work
across BOTH:
  1. Native Moho Pro `.moho` ImageLayer + 14-bone Humanoid Skeleton + `Mouth_Switch` / `Eye_Switch`
  2. Blender 2.5D Textured Multiplane Cutout Rigs (watermark-free open-source fallback!)

Key anti-artifact engineering (solving the #1 AI-to-2D-animation failure modes):
- Engineered A-Pose non-occluding character sheet prompt for T2I APIs
- Border flood-fill chroma/white background removal with smooth anti-aliased edge feathering
- Joint Overlap Padding (elliptical rounded joint caps at shoulders/elbows/hips/neck so limbs never tear!)
- Automatic `mouth_{rest,a,i,u,e,o}` & `eye_{open,half,blink}` switch sprite synthesis when absent
"""

from __future__ import annotations

import base64
import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
from PIL import Image, ImageDraw, ImageFilter

from backend.config import AppConfig, PROJECT_ROOT, load_config
from backend.moho.rig_builder import forge_moho_layered_humanoid

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,60}$")

# Canonical normalized bounding boxes (x0, y0, x1, y1 in [0..1] of cropped character bbox) for an A-Pose front sheet.
# Deliberately includes generous joint overlap so limb rotations never expose white cracks!
APOSE_SLICE_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    "head": (0.30, 0.00, 0.70, 0.25),
    "hair_front": (0.29, 0.00, 0.71, 0.20),
    "hair_back": (0.24, 0.02, 0.76, 0.34),
    "torso": (0.31, 0.20, 0.69, 0.56),
    "cape_back": (0.22, 0.21, 0.78, 0.80),
    "arm_r": (0.14, 0.21, 0.37, 0.41),
    "forearm_r": (0.04, 0.34, 0.28, 0.55),
    "arm_l": (0.63, 0.21, 0.86, 0.41),
    "forearm_l": (0.72, 0.34, 0.96, 0.55),
    "leg_r": (0.30, 0.50, 0.52, 1.00),
    "leg_l": (0.48, 0.50, 0.70, 1.00),
}

MOUTH_SWITCH_STATES: Tuple[str, ...] = ("mouth_rest", "mouth_a", "mouth_i", "mouth_u", "mouth_e", "mouth_o")
EYE_SWITCH_STATES: Tuple[str, ...] = ("eye_open", "eye_half", "eye_blink")


@dataclass
class Layered2DForgeResult:
    asset_id: str
    uri: str
    source_mode: str
    puppet_rig_json: str
    moho_path: str
    parts_dir: str
    parts_created: List[str]
    manifest: Dict[str, Any]
    blender_25d_blend: Optional[str] = None


def build_apose_t2i_prompt(character_prompt: str, style_tag: str = "high-budget Japanese anime cel shading") -> str:
    """Wrap any character description into a rigging-friendly A-Pose non-occluding T2I prompt."""
    return (
        f"Full-body front-facing character design sheet in clean symmetric A-pose, "
        f"arms angled 35 degrees away from torso with clear gaps under armpits, legs slightly apart, "
        f"neutral calm face looking straight ahead, pure solid white #FFFFFF background, "
        f"zero props blocking body, crisp clean anime ink lineart, {style_tag}. "
        f"Character: {character_prompt.strip()}"
    )


def generate_apose_sheet_via_t2i_api(
    character_prompt: str,
    out_png: Path,
    *,
    cfg: Optional[AppConfig] = None,
    api_base: str = "",
    api_key: str = "",
    model: str = "",
    size: str = "1024x1536",
    style_tag: str = "high-budget Japanese anime cel shading",
    timeout_sec: float = 120.0,
) -> Path:
    """Call the project's configured T2I API (OpenAI-compatible / Volcengine Ark Seedream) to generate an A-Pose sheet."""
    app_cfg = cfg or load_config(root=PROJECT_ROOT)
    eff_base = (api_base or app_cfg.i2v.t2i_api_base or "https://api.openai.com/v1").rstrip("/")
    eff_key = (api_key or app_cfg.i2v.t2i_api_key or app_cfg.llm.api_key or app_cfg.audio_v2.volcengine_ark_api_key).strip()
    eff_model = (model or app_cfg.i2v.t2i_model or "gpt-image-1").strip()

    if not eff_key:
        raise RuntimeError(
            "No T2I API key configured. Set `T2I_API_KEY` (or `OPENAI_API_KEY` / `VOLCENGINE_ARK_API_KEY`) in `.env`."
        )

    prompt = build_apose_t2i_prompt(character_prompt, style_tag=style_tag)
    url = eff_base if eff_base.endswith("/images/generations") else f"{eff_base}/images/generations"
    headers = {"Authorization": f"Bearer {eff_key}", "Content-Type": "application/json"}
    payload: Dict[str, Any] = {
        "model": eff_model,
        "prompt": prompt,
        "n": 1,
        "size": size,
        "response_format": "b64_json",
    }

    with httpx.Client(timeout=timeout_sec) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code == 400 and "response_format" in resp.text:
            # Some OpenAI-compatible gateways reject `response_format` for gpt-image-1
            payload.pop("response_format", None)
            resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        body = resp.json()

        items = body.get("data") or []
        if not items:
            raise RuntimeError(f"T2I API returned empty image list: {body}")
        first = items[0]
        if first.get("b64_json"):
            img_bytes = base64.b64decode(first["b64_json"])
        elif first.get("url"):
            dl = client.get(str(first["url"]))
            dl.raise_for_status()
            img_bytes = dl.content
        else:
            raise RuntimeError(f"T2I API response missing both b64_json and url: {first.keys()}")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_png.write_bytes(img_bytes)
    return out_png


def remove_solid_background(img: Image.Image, tolerance: int = 32) -> Image.Image:
    """Border flood-fill background remover turning solid white/chroma backdrop into clean soft-feathered alpha."""
    rgba = img.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()

    # Sample average corner color as backdrop key
    corners = [px[0, 0], px[w - 1, 0], px[0, h - 1], px[w - 1, h - 1]]
    if all(c[3] < 20 for c in corners):
        return rgba  # Already transparent PNG!

    bg_r = sum(c[0] for c in corners) / 4.0
    bg_g = sum(c[1] for c in corners) / 4.0
    bg_b = sum(c[2] for c in corners) / 4.0

    def _is_bg(r: int, g: int, b: int, a: int) -> bool:
        if a < 16:
            return True
        return abs(r - bg_r) <= tolerance and abs(g - bg_g) <= tolerance and abs(b - bg_b) <= tolerance

    visited = bytearray(w * h)
    q: deque[Tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if _is_bg(*px[x, y]):
                idx = y * w + x
                if not visited[idx]:
                    visited[idx] = 1
                    q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            if _is_bg(*px[x, y]):
                idx = y * w + x
                if not visited[idx]:
                    visited[idx] = 1
                    q.append((x, y))

    while q:
        cx, cy = q.popleft()
        r, g, b, _a = px[cx, cy]
        px[cx, cy] = (r, g, b, 0)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h:
                nidx = ny * w + nx
                if not visited[nidx] and _is_bg(*px[nx, ny]):
                    visited[nidx] = 1
                    q.append((nx, ny))

    # Subtle 1px alpha feather to remove stair-step fringe on anime lineart
    alpha = rgba.getchannel("A").filter(ImageFilter.SMOOTH_MORE)
    rgba.putalpha(alpha)
    return rgba


def _apply_joint_overlap_feather(crop_rgba: Image.Image, pad_px: int = 12) -> Image.Image:
    """Apply soft elliptical border rounding on cut edges to prevent hard seam gaps during bone rotation."""
    w, h = crop_rgba.size
    if w < 16 or h < 16:
        return crop_rgba
    out = Image.new("RGBA", (w + pad_px * 2, h + pad_px * 2), (0, 0, 0, 0))
    # Build soft rounded-rect mask so sliced joint boundaries blend smoothly instead of hard razor lines
    mask = Image.new("L", (w, h), 0)
    drw = ImageDraw.Draw(mask)
    rad = max(4, min(w, h) // 6)
    drw.rounded_rectangle((1, 1, w - 2, h - 2), radius=rad, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=1.5))

    orig_a = crop_rgba.getchannel("A")
    combined_a = Image.new("L", (w, h), 0)
    oa_px = orig_a.load()
    m_px = mask.load()
    ca_px = combined_a.load()
    for y in range(h):
        for x in range(w):
            ca_px[x, y] = (oa_px[x, y] * m_px[x, y]) // 255
    soft = crop_rgba.copy()
    soft.putalpha(combined_a)
    out.paste(soft, (pad_px, pad_px), soft)
    return out


def _synthesize_default_mouth_sprites(parts_dir: Path, size: Tuple[int, int] = (140, 96)) -> None:
    """Generate crisp anime cel-shaded 6-state mouth sprites (`rest/a/i/u/e/o`) if not already supplied."""
    w, h = size
    cx, cy = w // 2, h // 2
    ink = (36, 26, 30, 255)
    inner = (158, 52, 68, 255)
    tongue = (224, 118, 128, 255)
    teeth = (252, 249, 246, 255)

    for state in MOUTH_SWITCH_STATES:
        dst = parts_dir / f"{state}.png"
        if dst.is_file():
            continue
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        if state == "mouth_rest":
            d.line([(cx - 24, cy + 2), (cx, cy + 5), (cx + 24, cy + 1)], fill=ink, width=4)
        elif state == "mouth_a":
            d.ellipse((cx - 26, cy - 22, cx + 26, cy + 26), fill=inner, outline=ink, width=4)
            d.chord((cx - 20, cy + 4, cx + 20, cy + 24), start=0, end=180, fill=tongue)
            d.rectangle((cx - 18, cy - 19, cx + 18, cy - 11), fill=teeth)
        elif state == "mouth_i":
            d.rounded_rectangle((cx - 32, cy - 10, cx + 32, cy + 10), radius=8, fill=teeth, outline=ink, width=4)
            d.line([(cx - 26, cy), (cx + 26, cy)], fill=ink, width=2)
        elif state == "mouth_u":
            d.ellipse((cx - 14, cy - 14, cx + 14, cy + 14), fill=inner, outline=ink, width=4)
        elif state == "mouth_e":
            d.rounded_rectangle((cx - 28, cy - 14, cx + 28, cy + 14), radius=10, fill=inner, outline=ink, width=4)
            d.rectangle((cx - 22, cy - 12, cx + 22, cy - 4), fill=teeth)
        elif state == "mouth_o":
            d.ellipse((cx - 19, cy - 22, cx + 19, cy + 22), fill=inner, outline=ink, width=4)
            d.chord((cx - 13, cy + 5, cx + 13, cy + 20), start=0, end=180, fill=tongue)
        img.save(dst)


def _synthesize_default_eye_sprites(parts_dir: Path, size: Tuple[int, int] = (240, 100)) -> None:
    """Generate crisp anime cel-shaded 3-state eye pair sprites (`open/half/blink`) if not already supplied."""
    w, h = size
    ink = (30, 24, 34, 255)
    sclera = (250, 250, 252, 255)
    iris = (72, 138, 224, 255)
    pupil = (24, 28, 44, 255)
    spec = (255, 255, 255, 255)

    for state in EYE_SWITCH_STATES:
        dst = parts_dir / f"{state}.png"
        if dst.is_file():
            continue
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        for ex in (w // 2 - 58, w // 2 + 58):
            ey = h // 2
            if state == "eye_blink":
                d.arc((ex - 28, ey - 8, ex + 28, ey + 18), start=195, end=345, fill=ink, width=5)
            elif state == "eye_half":
                d.ellipse((ex - 26, ey - 10, ex + 26, ey + 14), fill=sclera, outline=ink, width=4)
                d.ellipse((ex - 11, ey - 8, ex + 11, ey + 12), fill=iris)
                d.ellipse((ex - 5, ey - 2, ex + 5, ey + 8), fill=pupil)
                d.line([(ex - 28, ey - 8), (ex + 28, ey - 8)], fill=ink, width=5)
            else:
                d.ellipse((ex - 26, ey - 22, ex + 26, ey + 22), fill=sclera, outline=ink, width=4)
                d.ellipse((ex - 13, ey - 15, ex + 13, ey + 16), fill=iris)
                d.ellipse((ex - 6, ey - 6, ex + 6, ey + 8), fill=pupil)
                d.ellipse((ex - 9, ey - 12, ex - 2, ey - 5), fill=spec)
                d.line([(ex - 28, ey - 20), (ex + 28, ey - 20)], fill=ink, width=6)
        img.save(dst)


def slice_apose_sheet_to_parts(
    sheet_path: Path,
    parts_out_dir: Path,
    *,
    bg_tolerance: int = 34,
    joint_pad_px: int = 12,
    slice_boxes: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
) -> Dict[str, Any]:
    """Slice a full-body A-Pose character image into joint-padded reusable `layered_2d_puppet_v1` PNG parts."""
    parts_out_dir.mkdir(parents=True, exist_ok=True)
    src = Image.open(sheet_path)
    cutout = remove_solid_background(src, tolerance=bg_tolerance)
    bbox = cutout.getbbox()
    if bbox is None:
        raise ValueError(f"Character image became fully empty after background removal: {sheet_path}")

    cropped = cutout.crop(bbox)
    cw, ch = cropped.size
    boxes = slice_boxes or APOSE_SLICE_BOXES
    parts_meta: Dict[str, Any] = {}

    for part_name, (fx0, fy0, fx1, fy1) in boxes.items():
        x0 = max(0, min(cw - 2, int(round(fx0 * cw))))
        y0 = max(0, min(ch - 2, int(round(fy0 * ch))))
        x1 = max(x0 + 2, min(cw, int(round(fx1 * cw))))
        y1 = max(y0 + 2, min(ch, int(round(fy1 * ch))))
        part_img = cropped.crop((x0, y0, x1, y1))
        padded = _apply_joint_overlap_feather(part_img, pad_px=joint_pad_px)
        out_p = parts_out_dir / f"{part_name}.png"
        padded.save(out_p)
        parts_meta[part_name] = {
            "file": out_p.name,
            "size_px": [padded.width, padded.height],
            "norm_bbox": [fx0, fy0, fx1, fy1],
            "joint_pad_px": joint_pad_px,
        }

    # Always guarantee reusable mouth & eye switch layers exist for Module 1 lip-sync!
    _synthesize_default_mouth_sprites(parts_out_dir)
    _synthesize_default_eye_sprites(parts_out_dir)

    return {
        "schema": "layered_2d_puppet_v1",
        "source_sheet": str(sheet_path.resolve()),
        "cropped_size_px": [cw, ch],
        "parts": parts_meta,
        "mouth_switch": list(MOUTH_SWITCH_STATES),
        "eye_switch": list(EYE_SWITCH_STATES),
    }


class Layered2DCharacterForge:
    """Universal 2D High-Res Character Asset Forge (T2I API / Sheet Image / Pre-sliced Parts -> Moho + 2.5D)."""

    def __init__(self, project_root: Path = PROJECT_ROOT, cfg: Optional[AppConfig] = None) -> None:
        self.project_root = project_root.resolve()
        self.cfg = cfg

    def forge_character(
        self,
        *,
        asset_id: str,
        mode: str = "sheet_image",
        character_prompt: str = "",
        sheet_image: Optional[Path] = None,
        parts_dir: Optional[Path] = None,
        style_tag: str = "high-budget Japanese anime cel shading",
        api_base: str = "",
        api_key: str = "",
        api_model: str = "",
        enable_hair_cape_dynamics: bool = True,
        commercial_use: bool = True,
    ) -> Layered2DForgeResult:
        if not _SAFE_ID_RE.match(asset_id):
            raise ValueError(f"Invalid asset_id: {asset_id!r}")
        if mode not in ("t2i_api", "sheet_image", "parts_dir"):
            raise ValueError(f"Unsupported mode: {mode!r} (expected 't2i_api' | 'sheet_image' | 'parts_dir')")

        work_dir = (self.project_root / "assets" / "characters" / asset_id).resolve()
        staged_parts = work_dir / "parts_staged"
        staged_parts.mkdir(parents=True, exist_ok=True)
        rig_meta: Dict[str, Any]

        if mode == "t2i_api":
            if not character_prompt.strip():
                raise ValueError("mode='t2i_api' requires non-empty character_prompt")
            raw_sheet = work_dir / f"{asset_id}_apose_sheet.png"
            generate_apose_sheet_via_t2i_api(
                character_prompt,
                raw_sheet,
                cfg=self.cfg,
                api_base=api_base,
                api_key=api_key,
                model=api_model,
                style_tag=style_tag,
            )
            rig_meta = slice_apose_sheet_to_parts(raw_sheet, staged_parts)
        elif mode == "sheet_image":
            if sheet_image is None or not Path(sheet_image).is_file():
                raise FileNotFoundError(f"sheet_image not found: {sheet_image}")
            rig_meta = slice_apose_sheet_to_parts(Path(sheet_image), staged_parts)
        else:
            if parts_dir is None or not Path(parts_dir).is_dir():
                raise FileNotFoundError(f"parts_dir not found: {parts_dir}")
            for png in sorted(Path(parts_dir).glob("*.png")):
                Image.open(png).convert("RGBA").save(staged_parts / png.name)
            _synthesize_default_mouth_sprites(staged_parts)
            _synthesize_default_eye_sprites(staged_parts)
            rig_meta = {
                "schema": "layered_2d_puppet_v1",
                "source_parts_dir": str(Path(parts_dir).resolve()),
                "parts": {p.stem: {"file": p.name} for p in sorted(staged_parts.glob("*.png"))},
                "mouth_switch": list(MOUTH_SWITCH_STATES),
                "eye_switch": list(EYE_SWITCH_STATES),
            }

        # Build reusable native Moho 14-bone humanoid rig with ImageLayers + Mouth_Switch + Eye_Switch!
        moho_res = forge_moho_layered_humanoid(
            asset_id=asset_id,
            parts_dir=staged_parts,
            project_root=self.project_root,
            enable_hair_cape_dynamics=enable_hair_cape_dynamics,
            commercial_use=commercial_use,
        )

        rig_meta["asset_id"] = asset_id
        rig_meta["uri"] = moho_res["uri"]
        rig_meta["moho_path"] = moho_res["moho_path"]
        rig_json = work_dir / "puppet_rig.json"
        rig_json.write_text(json.dumps(rig_meta, indent=2, ensure_ascii=False), encoding="utf-8")

        return Layered2DForgeResult(
            asset_id=asset_id,
            uri=moho_res["uri"],
            source_mode=mode,
            puppet_rig_json=str(rig_json),
            moho_path=moho_res["moho_path"],
            parts_dir=moho_res["parts_dir"],
            parts_created=sorted(p.stem for p in Path(moho_res["parts_dir"]).glob("*.png")),
            manifest=moho_res["manifest"],
        )
