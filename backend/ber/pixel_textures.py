"""Procedural 16x16 PBR Minecraft-Style Pixel-Art Block Textures, 64x64 Skins & Rain/Door Foley.

100% pure-Python PNG encoder (`zlib` + `struct`) with ZERO external dependencies (`PIL` not required),
so this module executes identically inside both Host Python and Portable Blender 5.3's embedded Python.
Generates razor-sharp PNG textures (`Closest` interpolation ready) with companion height/bump maps
and specular/roughness maps for Squared-Media-style rim highlights, crevices, and rain puddles.
"""

from __future__ import annotations

import math
import random
import struct
import wave
import zlib
from pathlib import Path
from typing import Dict, List, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RGBA = Tuple[int, int, int, int]


def _clamp8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _tint(col: Tuple[int, int, int], factor: float, alpha: int = 255) -> RGBA:
    return (_clamp8(col[0] * factor), _clamp8(col[1] * factor), _clamp8(col[2] * factor), alpha)


class MiniPNGCanvas:
    """Zero-dependency pure-Python RGBA / Grayscale PNG canvas for deterministic pixel-art generation."""

    def __init__(self, mode: str, size: Tuple[int, int], default: Union[int, RGBA] = 0) -> None:
        self.mode = mode
        self.width, self.height = size
        if mode == "RGBA":
            init_px: RGBA = default if isinstance(default, tuple) else (0, 0, 0, 0)
            self._rgba: List[List[RGBA]] = [[init_px for _ in range(self.width)] for _ in range(self.height)]
            self._gray: List[List[int]] = []
        elif mode == "L":
            init_g = int(default) if isinstance(default, (int, float)) else 0
            self._gray = [[_clamp8(init_g) for _ in range(self.width)] for _ in range(self.height)]
            self._rgba = []
        else:
            raise ValueError(f"Unsupported canvas mode: {mode}")

    def putpixel(self, xy: Tuple[int, int], val: Union[int, RGBA]) -> None:
        x, y = xy
        if not (0 <= x < self.width and 0 <= y < self.height):
            return
        if self.mode == "RGBA":
            assert isinstance(val, tuple)
            self._rgba[y][x] = (_clamp8(val[0]), _clamp8(val[1]), _clamp8(val[2]), _clamp8(val[3]))
        else:
            assert isinstance(val, (int, float))
            self._gray[y][x] = _clamp8(val)

    def line(self, pts: List[Tuple[int, int]], fill: Union[int, RGBA]) -> None:
        (x0, y0), (x1, y1) = pts[0], pts[1]
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            x = int(round(x0 + (x1 - x0) * (i / float(steps))))
            y = int(round(y0 + (y1 - y0) * (i / float(steps))))
            self.putpixel((x, y), fill)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = bytearray()
        if self.mode == "RGBA":
            color_type = 6
            for y in range(self.height):
                raw.append(0)  # PNG filter type 0 (None)
                for r, g, b, a in self._rgba[y]:
                    raw.extend((r, g, b, a))
        else:
            color_type = 0
            for y in range(self.height):
                raw.append(0)
                raw.extend(self._gray[y])

        def chunk(tag: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, color_type, 0, 0, 0)
        png_bytes = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), level=9))
            + chunk(b"IEND", b"")
        )
        path.write_bytes(png_bytes)


def build_block_textures(out_dir: Path | None = None) -> Dict[str, Dict[str, Path]]:
    """Generate 16x16 albedo, bump, and roughness pixel-art PNGs for voxel architecture."""
    tex_dir = (out_dir or (PROJECT_ROOT / "assets" / "materials" / "atlases")).resolve()
    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261125)
    result: Dict[str, Dict[str, Path]] = {}

    def save_pbr(name: str, albedo: MiniPNGCanvas, bump: MiniPNGCanvas, rough: MiniPNGCanvas) -> None:
        a_p = tex_dir / f"{name}_albedo.png"
        b_p = tex_dir / f"{name}_bump.png"
        r_p = tex_dir / f"{name}_rough.png"
        albedo.save(a_p)
        bump.save(b_p)
        rough.save(r_p)
        result[name] = {"albedo": a_p, "bump": b_p, "rough": r_p}

    # 1. Wet Cobblestone Path (with glossy rain puddles!)
    alb = MiniPNGCanvas("RGBA", (16, 16))
    bmp = MiniPNGCanvas("L", (16, 16), 180)
    rgh = MiniPNGCanvas("L", (16, 16), 190)
    mortar_mask = {
        (x, y)
        for x in range(16)
        for y in range(16)
        if y in (0, 5, 10, 15) or (x in (0, 7) and y < 5) or (x in (3, 11) and 5 <= y < 10) or (x in (5, 13) and y >= 10)
    }
    for y in range(16):
        for x in range(16):
            is_puddle = (3 <= x <= 9 and 6 <= y <= 12) or (10 <= x <= 14 and 1 <= y <= 4)
            if (x, y) in mortar_mask:
                alb.putpixel((x, y), (34, 38, 44, 255))
                bmp.putpixel((x, y), 65)
                rgh.putpixel((x, y), 22 if is_puddle else 210)
            else:
                v = rng.uniform(0.86, 1.16)
                base = (68, 74, 84) if not is_puddle else (48, 55, 66)
                alb.putpixel((x, y), _tint(base, v))
                bmp.putpixel((x, y), _clamp8(175 * v))
                rgh.putpixel((x, y), 16 if is_puddle else 150)
    save_pbr("cobble_wet", alb, bmp, rgh)

    # 2. Mossy Stone Foundation
    alb = MiniPNGCanvas("RGBA", (16, 16))
    bmp = MiniPNGCanvas("L", (16, 16), 170)
    rgh = MiniPNGCanvas("L", (16, 16), 210)
    for y in range(16):
        for x in range(16):
            if y in (0, 8) or (x in (0, 8) and y < 8) or (x in (4, 12) and y >= 8):
                alb.putpixel((x, y), (36, 54, 34, 255))
                bmp.putpixel((x, y), 70)
            else:
                mossy = rng.random() < 0.28
                base = (48, 86, 44) if mossy else (78, 82, 86)
                v = rng.uniform(0.88, 1.12)
                alb.putpixel((x, y), _tint(base, v))
                bmp.putpixel((x, y), _clamp8(180 * v))
    save_pbr("stone_brick_mossy", alb, bmp, rgh)

    # 3. Oak Planks (horizontal wood grain + plank seams)
    alb = MiniPNGCanvas("RGBA", (16, 16))
    bmp = MiniPNGCanvas("L", (16, 16), 180)
    rgh = MiniPNGCanvas("L", (16, 16), 185)
    for y in range(16):
        plank_row = y // 4
        for x in range(16):
            is_v_seam = x == ((3 + plank_row * 6) % 16)
            if y % 4 == 0 or is_v_seam:
                alb.putpixel((x, y), (74, 48, 28, 255))
                bmp.putpixel((x, y), 75)
            else:
                streak = math.sin((x + plank_row * 3) * 0.65) * 0.06 + rng.uniform(-0.05, 0.05)
                alb.putpixel((x, y), _tint((138, 94, 54), 1.0 + streak))
                bmp.putpixel((x, y), _clamp8(185 + streak * 120))
    save_pbr("oak_planks", alb, bmp, rgh)

    # 4. Spruce Log Bark (vertical deep ridges)
    alb = MiniPNGCanvas("RGBA", (16, 16))
    bmp = MiniPNGCanvas("L", (16, 16), 160)
    rgh = MiniPNGCanvas("L", (16, 16), 215)
    for y in range(16):
        for x in range(16):
            ridge = 0.82 if x % 3 == 0 else (1.08 if x % 3 == 1 else 0.96)
            v = ridge + rng.uniform(-0.07, 0.07)
            alb.putpixel((x, y), _tint((58, 38, 23), v))
            bmp.putpixel((x, y), _clamp8(150 * v))
    save_pbr("spruce_log", alb, bmp, rgh)

    # 5. Dark Oak Roof Shingles (wet rain sheen!)
    alb = MiniPNGCanvas("RGBA", (16, 16))
    bmp = MiniPNGCanvas("L", (16, 16), 175)
    rgh = MiniPNGCanvas("L", (16, 16), 90)
    for y in range(16):
        for x in range(16):
            edge = (y % 4 == 3) or ((x + (y // 4) * 2) % 4 == 0)
            v = 0.72 if edge else rng.uniform(0.92, 1.12)
            alb.putpixel((x, y), _tint((44, 29, 20), v))
            bmp.putpixel((x, y), 80 if edge else _clamp8(190 * v))
    save_pbr("dark_roof_tile", alb, bmp, rgh)

    # 6. Lush Night Grass / Forest Moss
    alb = MiniPNGCanvas("RGBA", (16, 16))
    bmp = MiniPNGCanvas("L", (16, 16), 160)
    rgh = MiniPNGCanvas("L", (16, 16), 145)
    for y in range(16):
        for x in range(16):
            v = rng.uniform(0.84, 1.18)
            base = (34, 72, 38) if rng.random() > 0.2 else (26, 58, 32)
            alb.putpixel((x, y), _tint(base, v))
            bmp.putpixel((x, y), _clamp8(150 * v))
    save_pbr("forest_grass", alb, bmp, rgh)

    # 7. Pine Foliage
    alb = MiniPNGCanvas("RGBA", (16, 16))
    bmp = MiniPNGCanvas("L", (16, 16), 160)
    rgh = MiniPNGCanvas("L", (16, 16), 165)
    for y in range(16):
        for x in range(16):
            v = rng.uniform(0.78, 1.22)
            alb.putpixel((x, y), _tint((24, 64, 42), v))
            bmp.putpixel((x, y), _clamp8(160 * v))
    save_pbr("pine_leaves", alb, bmp, rgh)

    # 8. Carved Crimson Door (panelled dark crimson wood + iron studs, 16x32 pixel art!)
    d_alb = MiniPNGCanvas("RGBA", (16, 32))
    d_bmp = MiniPNGCanvas("L", (16, 32), 185)
    d_rgh = MiniPNGCanvas("L", (16, 32), 135)
    for y in range(32):
        for x in range(16):
            is_frame = x in (0, 1, 14, 15) or y in (0, 1, 14, 15, 16, 30, 31) or x in (7, 8)
            is_recess = (3 <= x <= 6 or 9 <= x <= 12) and (3 <= y <= 12 or 18 <= y <= 28)
            is_stud = y in (2, 15, 29) and x in (2, 13)
            if is_stud:
                d_alb.putpixel((x, y), (72, 76, 84, 255))
                d_bmp.putpixel((x, y), 245)
                d_rgh.putpixel((x, y), 70)
            elif is_frame:
                v = rng.uniform(0.92, 1.08)
                d_alb.putpixel((x, y), _tint((152, 28, 25), v))
                d_bmp.putpixel((x, y), 205)
            elif is_recess:
                v = rng.uniform(0.86, 1.02)
                d_alb.putpixel((x, y), _tint((104, 16, 16), v))
                d_bmp.putpixel((x, y), 105)
            else:
                d_alb.putpixel((x, y), (128, 22, 20, 255))
                d_bmp.putpixel((x, y), 160)
    save_pbr("crimson_door", d_alb, d_bmp, d_rgh)

    # 9. Mullioned Cottage Window (dark lead frame + warm glowing amber panes)
    w_alb = MiniPNGCanvas("RGBA", (16, 16))
    w_bmp = MiniPNGCanvas("L", (16, 16), 200)
    w_rgh = MiniPNGCanvas("L", (16, 16), 40)
    for y in range(16):
        for x in range(16):
            if x in (0, 1, 7, 8, 14, 15) or y in (0, 1, 7, 8, 14, 15):
                w_alb.putpixel((x, y), (42, 30, 22, 255))
                w_bmp.putpixel((x, y), 235)
                w_rgh.putpixel((x, y), 190)
            else:
                dist = math.hypot(x - 7.5, y - 7.5) / 10.0
                glow = max(0.75, 1.15 - dist * 0.35)
                w_alb.putpixel((x, y), _tint((255, 192, 92), glow))
                w_bmp.putpixel((x, y), 120)
    save_pbr("warm_window", w_alb, w_bmp, w_rgh)

    # 10. Bookshelf & Crying Crimson Obsidian (for Cabin Interior!)
    b_alb = MiniPNGCanvas("RGBA", (16, 16))
    b_bmp = MiniPNGCanvas("L", (16, 16), 175)
    b_rgh = MiniPNGCanvas("L", (16, 16), 185)
    book_cols = [(168, 38, 38), (42, 86, 158), (46, 124, 68), (176, 134, 48), (118, 52, 142)]
    for y in range(16):
        for x in range(16):
            if y in (0, 1, 7, 8, 15) or x in (0, 15):
                b_alb.putpixel((x, y), (122, 82, 46, 255))
                b_bmp.putpixel((x, y), 215)
            else:
                c = book_cols[((x // 2) + (y // 8) * 3) % len(book_cols)]
                spine_div = x % 2 == 0
                b_alb.putpixel((x, y), _tint(c, 0.78 if spine_div else 1.05))
                b_bmp.putpixel((x, y), 125 if spine_div else 175)
    save_pbr("bookshelf", b_alb, b_bmp, b_rgh)

    o_alb = MiniPNGCanvas("RGBA", (16, 16))
    o_bmp = MiniPNGCanvas("L", (16, 16), 180)
    o_rgh = MiniPNGCanvas("L", (16, 16), 55)
    for y in range(16):
        for x in range(16):
            vein = ((x * 5 + y * 3) % 13 == 0) or ((x - y) % 9 == 0 and 2 < x < 14)
            if vein:
                o_alb.putpixel((x, y), (255, 42, 36, 255))
                o_bmp.putpixel((x, y), 110)
            else:
                v = rng.uniform(0.85, 1.2)
                o_alb.putpixel((x, y), _tint((26, 18, 36), v))
                o_bmp.putpixel((x, y), _clamp8(190 * v))
    save_pbr("crimson_obsidian", o_alb, o_bmp, o_rgh)

    # 11. Swirling Pixel-Art Crimson Portal Vortex (`16x32` so portal never clips to flat white!)
    p_alb = MiniPNGCanvas("RGBA", (16, 32))
    p_bmp = MiniPNGCanvas("L", (16, 32), 160)
    p_rgh = MiniPNGCanvas("L", (16, 32), 35)
    for y in range(32):
        for x in range(16):
            dx = (x - 7.5) / 7.5
            dy = (y - 15.5) / 15.5
            r = math.hypot(dx, dy)
            ang = math.atan2(dy, dx) + r * 4.2
            swirl = 0.5 + 0.5 * math.sin(ang * 3.0 - r * 6.0)
            core = max(0.0, 1.0 - r * 0.85)
            col_r = _clamp8(85 + 165 * (swirl * 0.65 + core * 0.55))
            col_g = _clamp8(8 + 52 * (core ** 2) * swirl)
            col_b = _clamp8(18 + 44 * (1.0 - swirl) * core)
            p_alb.putpixel((x, y), (col_r, col_g, col_b, 255))
            p_bmp.putpixel((x, y), _clamp8(120 + 110 * swirl))
    save_pbr("crimson_portal", p_alb, p_bmp, p_rgh)

    # 12. Heroic Dark-Forged Iron Plate with Silver Pixel-Bevel Trim (`16x16`)
    fi_alb = MiniPNGCanvas("RGBA", (16, 16))
    fi_bmp = MiniPNGCanvas("L", (16, 16), 175)
    fi_rgh = MiniPNGCanvas("L", (16, 16), 88)
    for y in range(16):
        for x in range(16):
            is_outer = x in (0, 15) or y in (0, 15)
            is_inner_trim = x in (1, 14) or y in (1, 14)
            is_rivet = (x in (2, 13)) and (y in (2, 13))
            if is_outer:
                fi_alb.putpixel((x, y), (42, 46, 54, 255))
                fi_bmp.putpixel((x, y), 95)
                fi_rgh.putpixel((x, y), 115)
            elif is_inner_trim or is_rivet:
                hi = 1.12 if (x == 1 or y == 1 or is_rivet) else 0.94
                fi_alb.putpixel((x, y), _tint((152, 160, 174), hi))
                fi_bmp.putpixel((x, y), 235)
                fi_rgh.putpixel((x, y), 58)
            else:
                hammer = 0.86 + 0.28 * (((x * 7 + y * 13 + (x ^ y) * 3) % 13) / 12.0)
                fi_alb.putpixel((x, y), _tint((78, 84, 95), hammer))
                fi_bmp.putpixel((x, y), _clamp8(170 * hammer))
                fi_rgh.putpixel((x, y), _clamp8(96 - 20 * (hammer - 0.86)))
    save_pbr("dark_forged_iron", fi_alb, fi_bmp, fi_rgh)

    # 12b. Chiseled Brushed Steel Trim (`16x16` — replaces flat white trim with authentic pixel steel!)
    st_alb = MiniPNGCanvas("RGBA", (16, 16))
    st_bmp = MiniPNGCanvas("L", (16, 16), 205)
    st_rgh = MiniPNGCanvas("L", (16, 16), 72)
    for y in range(16):
        for x in range(16):
            edge_dark = x in (0, 15) or y in (0, 15)
            hi_line = y in (1, 2) or x == 1
            grain = 0.90 + 0.20 * (((x * 11 + y * 5) % 9) / 8.0)
            base_s = (92, 98, 110) if edge_dark else ((166, 174, 188) if hi_line else (136, 144, 158))
            st_alb.putpixel((x, y), _tint(base_s, grain))
            st_bmp.putpixel((x, y), 115 if edge_dark else _clamp8(205 * grain))
    save_pbr("steel_bevel_trim", st_alb, st_bmp, st_rgh)

    # 13. Weathered Bronze / Heraldic Gold Trim (`16x16`)
    bz_alb = MiniPNGCanvas("RGBA", (16, 16))
    bz_bmp = MiniPNGCanvas("L", (16, 16), 195)
    bz_rgh = MiniPNGCanvas("L", (16, 16), 58)
    for y in range(16):
        for x in range(16):
            border = x in (0, 15) or y in (0, 15)
            shine = 1.14 if (x in (1, 2) or y in (1, 2)) else (0.82 if border else rng.uniform(0.92, 1.08))
            bz_alb.putpixel((x, y), _tint((168, 134, 92), shine))
            bz_bmp.putpixel((x, y), 120 if border else _clamp8(195 * shine))
    save_pbr("bronze_trim", bz_alb, bz_bmp, bz_rgh)

    # 14. Multi-Tone Weathered Fortress Ashlar Stone Bricks (`16x16`)
    fa_alb = MiniPNGCanvas("RGBA", (16, 16))
    fa_bmp = MiniPNGCanvas("L", (16, 16), 185)
    fa_rgh = MiniPNGCanvas("L", (16, 16), 178)
    for y in range(16):
        row = y // 8
        mortar_y = y in (0, 8)
        brick_x_div = 0 if row == 0 else 8
        for x in range(16):
            mortar_x = ((x - brick_x_div) % 16) == 0
            if mortar_y or mortar_x:
                fa_alb.putpixel((x, y), (40, 43, 46, 255))
                fa_bmp.putpixel((x, y), 65)
                fa_rgh.putpixel((x, y), 225)
            else:
                brick_tone = 0.86 if row == 1 else 1.02
                grain = brick_tone * rng.uniform(0.88, 1.12)
                hi_bevel = 1.10 if (y in (1, 9)) else 1.0
                fa_alb.putpixel((x, y), _tint((104, 108, 112), grain * hi_bevel))
                fa_bmp.putpixel((x, y), _clamp8(185 * grain * hi_bevel))
    save_pbr("fortress_ashlar", fa_alb, fa_bmp, fa_rgh)

    # 15. Mixed Courtyard Cobblestone + Moss + Coarse Dirt Road (`32x32` — eliminates repetition!)
    rd_alb = MiniPNGCanvas("RGBA", (32, 32))
    rd_bmp = MiniPNGCanvas("L", (32, 32), 165)
    rd_rgh = MiniPNGCanvas("L", (32, 32), 168)
    for y in range(32):
        for x in range(32):
            # Organic coarse-dirt patches blended with mossy cobblestone
            dirt_w = math.sin(x * 0.28 + 0.7) * math.cos(y * 0.24 - 0.4) + rng.uniform(-0.22, 0.22)
            moss_w = math.cos(x * 0.35 - 1.1) * math.sin(y * 0.31 + 0.9)
            crevice = ((x + (y // 4) * 3) % 6 == 0) or (y % 5 == 0)
            if dirt_w > 0.36:
                v = rng.uniform(0.84, 1.14)
                rd_alb.putpixel((x, y), _tint((118, 84, 54), v))
                rd_bmp.putpixel((x, y), _clamp8(142 * v))
                rd_rgh.putpixel((x, y), 210)
            elif crevice:
                c_base = (56, 74, 48) if moss_w > 0.2 else (48, 50, 52)
                rd_alb.putpixel((x, y), _tint(c_base, rng.uniform(0.88, 1.08)))
                rd_bmp.putpixel((x, y), 78)
                rd_rgh.putpixel((x, y), 195)
            else:
                v = rng.uniform(0.86, 1.14)
                base_st = (96, 104, 88) if moss_w > 0.32 else (108, 110, 112)
                rd_alb.putpixel((x, y), _tint(base_st, v))
                rd_bmp.putpixel((x, y), _clamp8(190 * v))
                rd_rgh.putpixel((x, y), 148)
    save_pbr("courtyard_mixed_road", rd_alb, rd_bmp, rd_rgh)

    # 16. Glowing Amber-Orange Pixel Lantern Glass (`16x16` — avoids white clipping, preserves pixel frame!)
    ln_alb = MiniPNGCanvas("RGBA", (16, 16))
    ln_bmp = MiniPNGCanvas("L", (16, 16), 210)
    ln_rgh = MiniPNGCanvas("L", (16, 16), 45)
    for y in range(16):
        for x in range(16):
            cx_d = abs(x - 7.5) / 7.5
            cy_d = abs(y - 7.5) / 7.5
            rad_d = max(cx_d, cy_d)
            if x in (0, 15) or y in (0, 15, 7):
                ln_alb.putpixel((x, y), (58, 38, 24, 255))
                ln_bmp.putpixel((x, y), 90)
                ln_rgh.putpixel((x, y), 140)
            elif rad_d < 0.38:
                ln_alb.putpixel((x, y), (255, 226, 128, 255))
            elif rad_d < 0.68:
                ln_alb.putpixel((x, y), (252, 168, 54, 255))
            else:
                ln_alb.putpixel((x, y), (218, 108, 26, 255))
    save_pbr("warm_lantern_glass", ln_alb, ln_bmp, ln_rgh)

    return result


def build_character_skin_64x64(
    skin_path: Path,
    skin_tone: Tuple[int, int, int],
    hair_col: Tuple[int, int, int],
    jacket_col: Tuple[int, int, int],
    shirt_col: Tuple[int, int, int],
    pants_col: Tuple[int, int, int],
    boot_col: Tuple[int, int, int],
    seed: int = 101,
) -> Path:
    """Paint a genuine 64x64 Minecraft skin PNG with pixel shading, collar, belt, boots & recessed eye sockets."""
    rng = random.Random(seed)
    img = MiniPNGCanvas("RGBA", (64, 64), (0, 0, 0, 0))

    def fill_shaded(x0: int, y0: int, w: int, h: int, col: Tuple[int, int, int], noise_amt: float = 0.06) -> None:
        for dy in range(h):
            for dx in range(w):
                edge_darken = 0.91 if (dx in (0, w - 1) or dy == h - 1) else (1.06 if dy == 0 else 1.0)
                v = edge_darken + rng.uniform(-noise_amt, noise_amt)
                img.putpixel((x0 + dx, y0 + dy), _tint(col, v))

    # 1. Head (0..32, 0..16): Front is (8, 8, 8, 8)
    fill_shaded(8, 0, 8, 8, hair_col, 0.08)   # Top hair
    fill_shaded(16, 0, 8, 8, skin_tone, 0.03)  # Bottom chin/neck
    fill_shaded(0, 8, 8, 8, skin_tone, 0.04)   # Right cheek
    fill_shaded(8, 8, 8, 8, skin_tone, 0.03)   # Front face
    fill_shaded(16, 8, 8, 8, skin_tone, 0.04)  # Left cheek
    fill_shaded(24, 8, 8, 8, hair_col, 0.08)  # Back hair

    # Hair bangs & sideburns on head
    fill_shaded(0, 8, 8, 3, hair_col, 0.08)
    fill_shaded(16, 8, 8, 3, hair_col, 0.08)
    fill_shaded(8, 8, 8, 2, hair_col, 0.08)
    img.putpixel((8, 10), _tint(hair_col, 0.9))
    img.putpixel((15, 10), _tint(hair_col, 0.9))
    img.putpixel((11, 13), _tint(skin_tone, 0.86))
    img.putpixel((12, 13), _tint(skin_tone, 0.86))

    # 2. Torso (16..40, 16..32): Front is (20, 20, 8, 12)
    fill_shaded(20, 16, 8, 4, jacket_col, 0.05)
    fill_shaded(28, 16, 8, 4, pants_col, 0.05)
    fill_shaded(16, 20, 4, 12, jacket_col, 0.06)
    fill_shaded(20, 20, 8, 12, jacket_col, 0.06)
    fill_shaded(28, 20, 4, 12, jacket_col, 0.06)
    fill_shaded(32, 20, 8, 12, jacket_col, 0.06)
    fill_shaded(23, 20, 2, 10, shirt_col, 0.04)
    img.line([(22, 20), (22, 30)], fill=_tint(jacket_col, 0.72))
    img.line([(25, 20), (25, 30)], fill=_tint(jacket_col, 0.72))
    fill_shaded(16, 30, 24, 2, (48, 34, 24), 0.04)
    img.putpixel((23, 30), (235, 192, 68, 255))
    img.putpixel((24, 30), (235, 192, 68, 255))

    # 3. Arms: Right Arm (40, 16), Left Arm (32, 48)
    for ux, uy in ((40, 16), (32, 48)):
        fill_shaded(ux + 4, uy, 4, 4, jacket_col, 0.05)
        fill_shaded(ux + 8, uy, 4, 4, skin_tone, 0.04)
        fill_shaded(ux, uy + 4, 16, 9, jacket_col, 0.06)
        fill_shaded(ux, uy + 12, 16, 1, _tint(jacket_col, 0.75)[:3], 0.02)
        fill_shaded(ux, uy + 13, 16, 3, skin_tone, 0.04)

    # 4. Legs: Right Leg (0, 16), Left Leg (16, 48)
    for ux, uy in ((0, 16), (16, 48)):
        fill_shaded(ux + 4, uy, 4, 4, pants_col, 0.05)
        fill_shaded(ux + 8, uy, 4, 4, _tint(boot_col, 0.7)[:3], 0.03)
        fill_shaded(ux, uy + 4, 16, 8, pants_col, 0.06)
        fill_shaded(ux, uy + 12, 16, 4, boot_col, 0.05)
        img.line([(ux + 4, uy + 12), (ux + 7, uy + 12)], fill=_tint(boot_col, 1.25))

    img.save(skin_path)
    return skin_path


def ensure_cinematic_foley_sfx(sfx_dir: Path | None = None) -> Dict[str, Path]:
    """Synthesize rich rain ambience & heavy wooden door creak WAVs if not yet present."""
    target_dir = (sfx_dir or (PROJECT_ROOT / "assets" / "sfx")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    sr = 24000
    rng = random.Random(9911)

    rain_wav = target_dir / "rain_ambience.wav"
    if not rain_wav.is_file():
        n = sr * 6
        samples: List[int] = []
        lp_state = 0.0
        hp_prev = 0.0
        for i in range(n):
            white = rng.uniform(-1.0, 1.0)
            lp_state = lp_state * 0.84 + white * 0.16
            patter = white - hp_prev
            hp_prev = white
            drop = rng.uniform(-0.45, 0.45) if rng.random() < 0.004 else 0.0
            wind_swell = 0.75 + 0.25 * math.sin(2.0 * math.pi * i / float(sr * 3.0))
            val = (lp_state * 0.55 + patter * 0.18 + drop) * wind_swell * 6500.0
            samples.append(max(-32760, min(32760, int(val))))
        with wave.open(str(rain_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    creak_wav = target_dir / "door_creak_open.wav"
    if not creak_wav.is_file():
        n = int(sr * 2.2)
        samples = []
        phase = 0.0
        for i in range(n):
            t = i / float(sr)
            env = math.sin(math.pi * min(1.0, t / 2.2)) ** 0.6
            freq = 115.0 + 48.0 * math.sin(t * 9.5) + 18.0 * math.sin(t * 27.0)
            phase += 2.0 * math.pi * freq / float(sr)
            creak = 0.45 * math.sin(phase) + 0.25 * math.sin(phase * 2.02) + 0.12 * math.sin(phase * 3.1)
            portal_hum = 0.38 * math.sin(2.0 * math.pi * 58.0 * t)
            val = (creak * 0.65 + portal_hum * 0.55) * env * 12000.0
            samples.append(max(-32760, min(32760, int(val))))
        with wave.open(str(creak_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    # 3. Universal Surface-Matched Footstep & Winter Wind Foley Library
    def _write_pcm(p: Path, arr: List[int]) -> None:
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{len(arr)}h", *arr))

    wet_step = target_dir / "footstep_stone_wet.wav"
    if not wet_step.is_file():
        n = int(sr * 0.24)
        arr = []
        lp = 0.0
        for i in range(n):
            t = i / float(sr)
            heel = math.exp(-t * 48.0) * math.sin(2.0 * math.pi * 135.0 * t)
            splash = math.exp(-max(0.0, t - 0.012) * 26.0) * rng.uniform(-0.8, 0.8)
            lp = lp * 0.65 + splash * 0.35
            arr.append(max(-32760, min(32760, int((heel * 0.75 + lp * 0.55) * 18500.0))))
        _write_pcm(wet_step, arr)

    snow_step = target_dir / "footstep_snow.wav"
    if not snow_step.is_file():
        n = int(sr * 0.28)
        arr = []
        bp = 0.0
        for i in range(n):
            t = i / float(sr)
            crunch_env = math.sin(min(1.0, t / 0.26) * math.pi) ** 1.4 * math.exp(-t * 7.5)
            grain = rng.uniform(-1.0, 1.0) * (0.6 + 0.4 * math.sin(t * 210.0))
            bp = bp * 0.52 + grain * 0.48
            thud = math.exp(-t * 32.0) * math.sin(2.0 * math.pi * 92.0 * t)
            arr.append(max(-32760, min(32760, int((bp * 0.72 * crunch_env + thud * 0.40) * 17000.0))))
        _write_pcm(snow_step, arr)

    wood_step = target_dir / "footstep_wood.wav"
    if not wood_step.is_file():
        n = int(sr * 0.22)
        arr = []
        for i in range(n):
            t = i / float(sr)
            hollow = math.exp(-t * 36.0) * (0.65 * math.sin(2.0 * math.pi * 108.0 * t) + 0.35 * math.sin(2.0 * math.pi * 242.0 * t))
            tap = math.exp(-t * 90.0) * rng.uniform(-0.4, 0.4)
            arr.append(max(-32760, min(32760, int((hollow + tap) * 19000.0))))
        _write_pcm(wood_step, arr)

    grass_step = target_dir / "footstep_grass.wav"
    if not grass_step.is_file():
        n = int(sr * 0.24)
        arr = []
        lp = 0.0
        for i in range(n):
            t = i / float(sr)
            env = math.sin(min(1.0, t / 0.22) * math.pi) * math.exp(-t * 11.0)
            lp = lp * 0.72 + rng.uniform(-1.0, 1.0) * 0.28
            arr.append(max(-32760, min(32760, int(lp * env * 14500.0))))
        _write_pcm(grass_step, arr)

    snow_wind = target_dir / "snow_wind_ambience.wav"
    if not snow_wind.is_file():
        n = sr * 6
        arr = []
        lp1, lp2 = 0.0, 0.0
        for i in range(n):
            t = i / float(sr)
            w = rng.uniform(-1.0, 1.0)
            lp1 = lp1 * 0.95 + w * 0.05
            lp2 = lp2 * 0.985 + lp1 * 0.015
            howl = 0.65 + 0.35 * math.sin(2.0 * math.pi * t / 3.0)
            whistle = 0.14 * math.sin(2.0 * math.pi * (290.0 + 35.0 * math.sin(2.0 * math.pi * t / 6.0)) * t)
            arr.append(max(-32760, min(32760, int(((lp1 - lp2) * 2.4 + whistle * 0.4) * howl * 8500.0))))
        _write_pcm(snow_wind, arr)

    return {
        "rain_ambience": rain_wav,
        "door_creak_open": creak_wav,
        "footstep_stone_wet": wet_step,
        "footstep_snow": snow_step,
        "footstep_wood": wood_step,
        "footstep_grass": grass_step,
        "snow_wind_ambience": snow_wind,
    }


if __name__ == "__main__":
    tex = build_block_textures()
    sfx = ensure_cinematic_foley_sfx()
    print(f"PIXEL_PBR_READY: {len(tex)} block materials, {len(sfx)} foley tracks")
