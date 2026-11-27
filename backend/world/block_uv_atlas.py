"""Standard `1m = 16px` 6-Face Minecraft Block Texture Atlas & Non-Full-Block Shaped Geometry Engine.

100% Pure-Python (`zlib` + `struct` + `math` + `zipfile`) — runs identically inside Host Python AND
Portable Blender 5.3's isolated Python runtime without PIL/Pillow!

Capabilities:
1. Synthesizes razor-sharp `256x256` (`16x16` grid of `16x16px` tiles) authentic Minecraft block atlases
   (`mc_atlas_alpha.png` for gloomy Alpha dead-archive grass/foliage and `mc_atlas_lush.png` for vibrant
   new-version worlds), with optional direct tile override from any Modrinth / vanilla Resource Pack `.zip`!
2. Maps `minecraft:<block>[prop=val,...]` across all 6 faces (`top`, `bottom`, `north`, `south`, `east`, `west`)
   with half-texel inset UVs so `Closest` pixel filtering NEVER bleeds across tile seams.
3. Emits exact sub-voxel non-cube geometry (`stairs`, `slab`, `fence`, `wall`, `torch`, `lantern`, `chest`,
   `door`, `glass_pane`, `iron_bars`, `cross_plant` grass/flowers/dead_bush) alongside hidden-face-culled
   opaque/cutout/emissive full blocks!
"""

from __future__ import annotations

import math
import random
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Set, Tuple

RGBA = Tuple[int, int, int, int]
Vec3f = Tuple[float, float, float]
Vec2f = Tuple[float, float]

ATLAS_GRID = 16          # 16 x 16 tiles
TILE_PX = 16             # 16 x 16 pixels per block face (1m = 16px!)
ATLAS_PX = ATLAS_GRID * TILE_PX  # 256 x 256 pixels

# Tile slot indices `(col, row)` in the 16x16 atlas grid (`0..255`)
TILE_SLOTS: Dict[str, Tuple[int, int]] = {
    "grass_top": (0, 0),
    "grass_side": (1, 0),
    "dirt": (2, 0),
    "coarse_dirt": (3, 0),
    "podzol_top": (4, 0),
    "podzol_side": (5, 0),
    "stone": (6, 0),
    "cobblestone": (7, 0),
    "mossy_cobblestone": (8, 0),
    "andesite": (9, 0),
    "deepslate": (10, 0),
    "deepslate_top": (11, 0),
    "bedrock": (12, 0),
    "gravel": (13, 0),
    "sand": (14, 0),
    "snow": (15, 0),
    # Row 1: Ores & Bricks
    "coal_ore": (0, 1),
    "iron_ore": (1, 1),
    "gold_ore": (2, 1),
    "diamond_ore": (3, 1),
    "deepslate_diamond_ore": (4, 1),
    "redstone_ore": (5, 1),
    "stone_bricks": (6, 1),
    "mossy_stone_bricks": (7, 1),
    "cracked_stone_bricks": (8, 1),
    "obsidian": (9, 1),
    "crying_obsidian": (10, 1),
    "quartz_block": (11, 1),
    "bricks": (12, 1),
    "netherrack": (13, 1),
    "blackstone": (14, 1),
    "end_stone": (15, 1),
    # Row 2: Woods & Logs
    "oak_planks": (0, 2),
    "spruce_planks": (1, 2),
    "dark_oak_planks": (2, 2),
    "birch_planks": (3, 2),
    "oak_log": (4, 2),
    "oak_log_top": (5, 2),
    "spruce_log": (6, 2),
    "spruce_log_top": (7, 2),
    "dark_oak_log": (8, 2),
    "stripped_oak_log": (9, 2),
    "crafting_table_top": (10, 2),
    "crafting_table_front": (11, 2),
    "crafting_table_side": (12, 2),
    "bookshelf": (13, 2),
    "chest_front": (14, 2),
    "chest_side": (15, 2),
    # Row 3: Interiors, Doors, Cutouts & Foliage
    "chest_top": (0, 3),
    "furnace_front": (1, 3),
    "furnace_side": (2, 3),
    "furnace_top": (3, 3),
    "oak_door_upper": (4, 3),
    "oak_door_lower": (5, 3),
    "glass": (6, 3),
    "iron_bars": (7, 3),
    "oak_leaves": (8, 3),
    "spruce_leaves": (9, 3),
    "short_grass": (10, 3),
    "dead_bush": (11, 3),
    "poppy": (12, 3),
    "dandelion": (13, 3),
    "cobweb": (14, 3),
    "water": (15, 3),
    # Row 4: Emissives, Tech & Missing-Texture Glitch
    "torch": (0, 4),
    "soul_torch": (1, 4),
    "lantern": (2, 4),
    "soul_lantern": (3, 4),
    "glowstone": (4, 4),
    "sea_lantern": (5, 4),
    "lava": (6, 4),
    "redstone_block": (7, 4),
    "command_block": (8, 4),
    "missing_glitch": (9, 4),
    "corrupted_dirt": (10, 4),
    "void_matrix": (11, 4),
    "iron_block": (12, 4),
    "gold_block": (13, 4),
    "diamond_block": (14, 4),
    "barrel_side": (15, 4),
}

CUTOUT_NON_OCCLUDING_KEYWORDS = (
    "leaves",
    "glass",
    "stairs",
    "slab",
    "fence",
    "wall",
    "torch",
    "lantern",
    "chest",
    "door",
    "bars",
    "pane",
    "grass",
    "fern",
    "bush",
    "poppy",
    "dandelion",
    "flower",
    "cobweb",
    "water",
)


def _clamp8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _tint(rgb: Tuple[int, int, int], mul: float, a: int = 255) -> RGBA:
    return (_clamp8(rgb[0] * mul), _clamp8(rgb[1] * mul), _clamp8(rgb[2] * mul), a)


def parse_block_state_spec(raw: str) -> Tuple[str, Dict[str, str]]:
    """Parse `'minecraft:oak_stairs[facing=north,half=bottom]'` -> `('minecraft:oak_stairs', {'facing': 'north', ...})`."""
    s = raw.strip()
    if "[" not in s:
        name = s if ":" in s else f"minecraft:{s}"
        return name.lower(), {}
    base, rest = s.split("[", 1)
    name = base.strip()
    if ":" not in name:
        name = f"minecraft:{name}"
    props: Dict[str, str] = {}
    for item in rest.rstrip("]").split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            props[k.strip().lower()] = v.strip().lower()
    return name.lower(), props


def _decode_png_rgba_16x16(png_bytes: bytes) -> Optional[List[List[RGBA]]]:
    """Minimal pure-Python 8-bit RGB/RGBA/Palette PNG decoder for importing 16x16/32x32 Resource Pack tiles."""
    if len(png_bytes) < 32 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = bit_depth = color_type = 0
    plte: List[ Tuple[int, int, int] ] = []
    trns: bytes = b""
    idat: List[bytes] = []
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunk = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"PLTE":
            plte = [(chunk[i], chunk[i + 1], chunk[i + 2]) for i in range(0, len(chunk) - 2, 3)]
        elif ctype == b"tRNS":
            trns = chunk
        elif ctype == b"IDAT":
            idat.append(chunk)
        elif ctype == b"IEND":
            break

    if w <= 0 or h <= 0 or bit_depth != 8 or color_type not in (2, 3, 6):
        return None
    bpp = 4 if color_type == 6 else (3 if color_type == 2 else 1)
    stride = w * bpp + 1
    try:
        raw = zlib.decompress(b"".join(idat))
    except Exception:
        return None

    use_h = min(h, w)  # Animated MC strips have h = N * w; take first square frame!
    rows_rgba: List[List[RGBA]] = []
    prev = bytearray(w * bpp)
    for y in range(use_h):
        rs = y * stride
        if rs + stride > len(raw):
            return None
        ft = raw[rs]
        cur = bytearray(raw[rs + 1 : rs + stride])
        if ft == 1:
            for i in range(bpp, len(cur)):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ft == 2:
            for i in range(len(cur)):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(len(cur)):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(len(cur)):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        prev = cur

        row_px: List[RGBA] = []
        for x in range(w):
            if color_type == 6:
                o = x * 4
                row_px.append((cur[o], cur[o + 1], cur[o + 2], cur[o + 3]))
            elif color_type == 2:
                o = x * 3
                row_px.append((cur[o], cur[o + 1], cur[o + 2], 255))
            else:
                idx = cur[x]
                rgb = plte[idx] if idx < len(plte) else (128, 128, 128)
                alp = trns[idx] if idx < len(trns) else 255
                row_px.append((rgb[0], rgb[1], rgb[2], alp))
        rows_rgba.append(row_px)

    # Nearest-neighbor resample to `16x16`
    out16: List[List[RGBA]] = []
    for ty in range(16):
        sy = min(use_h - 1, int(ty * use_h / 16))
        out_r: List[RGBA] = []
        for tx in range(16):
            sx = min(w - 1, int(tx * w / 16))
            out_r.append(rows_rgba[sy][sx])
        out16.append(out_r)
    return out16


def _encode_png_rgba(pixels: List[List[RGBA]]) -> bytes:
    h = len(pixels)
    w = len(pixels[0]) if h else 0
    raw = bytearray()
    for row in pixels:
        raw.append(0)
        for r, g, b, a in row:
            raw.extend((r, g, b, a))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=9))
        + _chunk(b"IEND", b"")
    )


def build_mc_block_atlas(
    output_png: Path,
    palette_style: str = "lush",  # "alpha_dead" | "lush" | "nether_dark"
    resource_pack_zip: Optional[Path] = None,
) -> Path:
    """Synthesize a crisp `256x256` (`16x16` tiles of `16x16px`) Minecraft block texture atlas."""
    rng = random.Random(20261126 + (17 if palette_style == "alpha_dead" else 0))
    canvas: List[List[RGBA]] = [[(0, 0, 0, 0) for _ in range(ATLAS_PX)] for _ in range(ATLAS_PX)]

    grass_rgb = (106, 134, 68) if palette_style == "alpha_dead" else (78, 152, 54)
    leaf_rgb = (78, 104, 52) if palette_style == "alpha_dead" else (52, 124, 38)
    spruce_leaf_rgb = (44, 72, 48) if palette_style == "alpha_dead" else (38, 86, 54)

    def put_tile(slot_name: str, gen_px: List[List[RGBA]]) -> None:
        col, row = TILE_SLOTS[slot_name]
        ox, oy = col * TILE_PX, row * TILE_PX
        for y in range(16):
            for x in range(16):
                canvas[oy + y][ox + x] = gen_px[y][x]

    def noisy_tile(base: Tuple[int, int, int], spread: float = 0.12, seed_off: int = 0) -> List[List[RGBA]]:
        r_loc = random.Random(9001 + seed_off)
        return [
            [_tint(base, 1.0 + r_loc.uniform(-spread, spread)) for _ in range(16)]
            for _ in range(16)
        ]

    # Terrain & Strata
    put_tile("grass_top", noisy_tile(grass_rgb, 0.14, 1))
    dirt_px = noisy_tile((122, 85, 56), 0.16, 2)
    for y in range(16):
        for x in range(16):
            if (x * 7 + y * 13) % 19 == 0:
                dirt_px[y][x] = (92, 64, 42, 255)
    put_tile("dirt", dirt_px)
    put_tile("coarse_dirt", noisy_tile((102, 70, 46), 0.22, 3))
    put_tile("podzol_top", noisy_tile((94, 62, 34), 0.16, 4))

    g_side = [list(r) for r in dirt_px]
    for x in range(16):
        lip = 3 + ((x * 5 + 3) % 3)
        for y in range(lip):
            g_side[y][x] = _tint(grass_rgb, 0.92 + ((x + y) % 3) * 0.06)
    put_tile("grass_side", g_side)

    p_side = [list(r) for r in dirt_px]
    for x in range(16):
        for y in range(3 + (x % 2)):
            p_side[y][x] = _tint((98, 64, 34), 0.95)
    put_tile("podzol_side", p_side)

    # Stone, Cobble, Deepslate, Bedrock
    stone_px = noisy_tile((118, 120, 124), 0.10, 10)
    for y in range(16):
        for x in range(16):
            if y % 4 == 1 and (x + y) % 5 != 0:
                stone_px[y][x] = _tint((102, 104, 108), 1.0)
    put_tile("stone", stone_px)
    put_tile("andesite", noisy_tile((132, 134, 136), 0.14, 11))
    put_tile("gravel", noisy_tile((126, 120, 118), 0.20, 12))
    put_tile("sand", noisy_tile((216, 204, 156), 0.08, 13))
    put_tile("snow", noisy_tile((238, 244, 248), 0.04, 14))

    def cobble_tile(mossy: bool) -> List[List[RGBA]]:
        out = [[(52, 54, 58, 255) for _ in range(16)] for _ in range(16)]
        r_c = random.Random(404 if mossy else 401)
        for y in range(16):
            for x in range(16):
                mortar = (y in (0, 5, 10, 15)) or (x in (0, 7) and y < 5) or (x in (3, 11) and 5 <= y < 10) or (x in (5, 13) and y >= 10)
                if mortar:
                    out[y][x] = (42, 68, 38, 255) if (mossy and r_c.random() < 0.65) else (56, 58, 62, 255)
                else:
                    base = (68, 108, 56) if (mossy and r_c.random() < 0.30) else (112, 114, 118)
                    out[y][x] = _tint(base, r_c.uniform(0.84, 1.15))
        return out

    put_tile("cobblestone", cobble_tile(False))
    put_tile("mossy_cobblestone", cobble_tile(True))

    ds_px = noisy_tile((54, 54, 60), 0.14, 18)
    for y in range(16):
        for x in range(16):
            if (x + y * 2) % 6 == 0:
                ds_px[y][x] = (38, 38, 44, 255)
    put_tile("deepslate", ds_px)
    put_tile("deepslate_top", noisy_tile((62, 62, 68), 0.12, 19))
    put_tile("bedrock", noisy_tile((36, 36, 38), 0.38, 20))

    # Ores
    def ore_tile(host: List[List[RGBA]], speck: Tuple[int, int, int], seed_o: int) -> List[List[RGBA]]:
        out = [list(r) for r in host]
        pts = [(3, 3), (4, 3), (3, 4), (10, 5), (11, 5), (10, 6), (5, 11), (6, 11), (6, 12), (12, 11), (13, 12)]
        for ox_p, oy_p in pts:
            sx = (ox_p + seed_o * 3) % 14 + 1
            sy = (oy_p + seed_o * 5) % 14 + 1
            out[sy][sx] = _tint(speck, 1.05)
        return out

    put_tile("coal_ore", ore_tile(stone_px, (24, 24, 26), 1))
    put_tile("iron_ore", ore_tile(stone_px, (212, 174, 146), 2))
    put_tile("gold_ore", ore_tile(stone_px, (248, 212, 62), 3))
    put_tile("diamond_ore", ore_tile(stone_px, (78, 238, 232), 4))
    put_tile("deepslate_diamond_ore", ore_tile(ds_px, (78, 242, 238), 5))
    put_tile("redstone_ore", ore_tile(stone_px, (224, 36, 36), 6))

    # Stone Bricks & Dimension Blocks
    def brick_tile(base: Tuple[int, int, int], mortar_col: Tuple[int, int, int], mossy: bool = False, cracked: bool = False) -> List[List[RGBA]]:
        out = noisy_tile(base, 0.09, sum(base))
        for y in range(16):
            for x in range(16):
                if y in (0, 8) or (x in (0, 8) and y < 8) or (x in (4, 12) and y >= 8):
                    out[y][x] = (*mortar_col, 255)
                elif mossy and ((x * 5 + y * 3) % 11 == 0):
                    out[y][x] = (68, 112, 54, 255)
                elif cracked and ((x == y and 3 <= x <= 7) or (x + y == 19 and 9 <= y <= 13)):
                    out[y][x] = (*mortar_col, 255)
        return out

    put_tile("stone_bricks", brick_tile((122, 124, 128), (68, 70, 74)))
    put_tile("mossy_stone_bricks", brick_tile((118, 122, 120), (54, 78, 50), mossy=True))
    put_tile("cracked_stone_bricks", brick_tile((116, 118, 122), (58, 60, 64), cracked=True))
    put_tile("obsidian", noisy_tile((24, 18, 36), 0.22, 30))
    put_tile("crying_obsidian", ore_tile(noisy_tile((24, 18, 36), 0.18, 31), (168, 48, 248), 2))
    put_tile("quartz_block", brick_tile((234, 228, 220), (206, 198, 188)))
    put_tile("bricks", brick_tile((154, 78, 62), (186, 174, 162)))
    put_tile("netherrack", noisy_tile((104, 42, 42), 0.22, 34))
    put_tile("blackstone", brick_tile((42, 38, 46), (24, 22, 28)))
    put_tile("end_stone", noisy_tile((218, 222, 164), 0.12, 36))

    # Planks & Logs
    def planks_tile(rgb: Tuple[int, int, int], seam: Tuple[int, int, int]) -> List[List[RGBA]]:
        out = noisy_tile(rgb, 0.08, sum(rgb))
        for y in range(16):
            pr = y // 4
            for x in range(16):
                if y % 4 == 0 or x == ((4 + pr * 6) % 16):
                    out[y][x] = (*seam, 255)
        return out

    put_tile("oak_planks", planks_tile((162, 130, 78), (104, 78, 44)))
    put_tile("spruce_planks", planks_tile((114, 84, 48), (68, 48, 28)))
    put_tile("dark_oak_planks", planks_tile((66, 43, 22), (38, 24, 12)))
    put_tile("birch_planks", planks_tile((196, 178, 122), (148, 132, 86)))

    def bark_tile(rgb: Tuple[int, int, int]) -> List[List[RGBA]]:
        out = noisy_tile(rgb, 0.10, sum(rgb) + 7)
        for y in range(16):
            for x in range(16):
                if x % 3 == 0:
                    out[y][x] = _tint(rgb, 0.74)
                elif x % 3 == 1:
                    out[y][x] = _tint(rgb, 1.12)
        return out

    def log_top_tile(bark: Tuple[int, int, int], heart: Tuple[int, int, int]) -> List[List[RGBA]]:
        out = [[(*heart, 255) for _ in range(16)] for _ in range(16)]
        for y in range(16):
            for x in range(16):
                d = max(abs(x - 7.5), abs(y - 7.5))
                if d >= 6.5:
                    out[y][x] = (*bark, 255)
                elif int(round(d)) in (2, 4):
                    out[y][x] = _tint(heart, 0.84)
                else:
                    out[y][x] = _tint(heart, 1.04)
        return out

    put_tile("oak_log", bark_tile((104, 82, 50)))
    put_tile("oak_log_top", log_top_tile((104, 82, 50), (168, 138, 86)))
    put_tile("spruce_log", bark_tile((58, 38, 22)))
    put_tile("spruce_log_top", log_top_tile((58, 38, 22), (118, 88, 52)))
    put_tile("dark_oak_log", bark_tile((44, 32, 20)))
    put_tile("stripped_oak_log", bark_tile((172, 142, 88)))

    # Crafting Table, Bookshelf, Chest, Furnace
    ct_top = planks_tile((156, 122, 72), (88, 62, 36))
    for y in range(2, 14):
        for x in range(2, 14):
            if x in (2, 6, 9, 13) or y in (2, 6, 9, 13):
                ct_top[y][x] = (72, 46, 26, 255)
    put_tile("crafting_table_top", ct_top)

    ct_front = planks_tile((152, 118, 68), (84, 58, 32))
    for y in range(4, 13):
        for x in range(4, 7):
            ct_front[y][x] = (168, 174, 182, 255)  # Iron saw silhouette
    put_tile("crafting_table_front", ct_front)
    put_tile("crafting_table_side", ct_front)

    bs = planks_tile((162, 130, 78), (104, 78, 44))
    book_cols = [(164, 38, 38), (38, 116, 72), (46, 78, 158), (168, 132, 42), (118, 48, 138)]
    for row_b in ((3, 7), (9, 13)):
        for y in range(row_b[0], row_b[1]):
            for x in range(1, 15):
                bc = book_cols[(x // 3 + row_b[0]) % len(book_cols)]
                bs[y][x] = (*bc, 255) if x % 3 != 0 else (32, 24, 18, 255)
    put_tile("bookshelf", bs)

    ch_side = noisy_tile((164, 116, 48), 0.08, 55)
    for y in range(16):
        for x in range(16):
            if x in (0, 15) or y in (0, 5, 15):
                ch_side[y][x] = (58, 40, 20, 255)
    ch_front = [list(r) for r in ch_side]
    for y in range(4, 8):
        for x in range(7, 9):
            ch_front[y][x] = (214, 218, 224, 255)
    put_tile("chest_side", ch_side)
    put_tile("chest_front", ch_front)
    put_tile("chest_top", ch_side)
    put_tile("barrel_side", planks_tile((132, 96, 54), (68, 48, 26)))

    fn_side = brick_tile((112, 114, 118), (64, 66, 70))
    fn_front = [list(r) for r in fn_side]
    for y in range(4, 13):
        for x in range(4, 12):
            if y in (8,):
                fn_front[y][x] = (72, 74, 78, 255)
            else:
                fn_front[y][x] = (24, 22, 26, 255) if y < 8 else (238, 112, 28, 255)
    put_tile("furnace_side", fn_side)
    put_tile("furnace_front", fn_front)
    put_tile("furnace_top", noisy_tile((98, 100, 104), 0.08, 60))

    # Doors, Glass, Bars, Leaves & Flora (with true Alpha transparency!)
    door_up = planks_tile((148, 112, 62), (88, 62, 34))
    for y in range(3, 12):
        for x in range(3, 13):
            if x not in (7, 8) and y not in (7,):
                door_up[y][x] = (0, 0, 0, 0)  # Open window grille!
    put_tile("oak_door_upper", door_up)
    put_tile("oak_door_lower", planks_tile((142, 106, 58), (82, 58, 30)))

    glass_px = [[(190, 228, 245, 22) for _ in range(16)] for _ in range(16)]
    for i in range(16):
        glass_px[0][i] = glass_px[15][i] = glass_px[i][0] = glass_px[i][15] = (196, 232, 246, 255)
    glass_px[3][3] = glass_px[4][4] = glass_px[3][4] = (240, 252, 255, 230)
    put_tile("glass", glass_px)

    bars_px = [[(0, 0, 0, 0) for _ in range(16)] for _ in range(16)]
    for y in range(16):
        for x in (3, 4, 7, 8, 11, 12):
            bars_px[y][x] = (142, 148, 156, 255)
    for x in range(16):
        for y in (7, 8):
            bars_px[y][x] = (122, 128, 136, 255)
    put_tile("iron_bars", bars_px)

    def leaves_tile(rgb: Tuple[int, int, int], seed_l: int) -> List[List[RGBA]]:
        r_l = random.Random(seed_l)
        out: List[List[RGBA]] = []
        for y in range(16):
            row_l: List[RGBA] = []
            for x in range(16):
                if r_l.random() < 0.22 and x not in (0, 15) and y not in (0, 15):
                    row_l.append((0, 0, 0, 0))
                else:
                    row_l.append(_tint(rgb, r_l.uniform(0.76, 1.20)))
            out.append(row_l)
        return out

    put_tile("oak_leaves", leaves_tile(leaf_rgb, 71))
    put_tile("spruce_leaves", leaves_tile(spruce_leaf_rgb, 72))

    # Cross plants (short_grass, dead_bush, poppy, dandelion)
    sg_px = [[(0, 0, 0, 0) for _ in range(16)] for _ in range(16)]
    for blade_x, top_y in ((2, 6), (5, 3), (8, 4), (11, 2), (13, 7)):
        for y in range(top_y, 16):
            sx = min(15, max(0, blade_x + ((y - top_y) // 5) * (1 if blade_x % 2 == 0 else -1)))
            sg_px[y][sx] = _tint(grass_rgb, 0.90 + (16 - y) * 0.015)
    put_tile("short_grass", sg_px)

    db_px = [[(0, 0, 0, 0) for _ in range(16)] for _ in range(16)]
    for y in range(5, 16):
        db_px[y][8] = (112, 78, 44, 255)
    for bx, by in ((5, 7), (6, 8), (7, 9), (11, 6), (10, 7), (9, 8), (4, 10), (12, 9)):
        db_px[by][bx] = (124, 88, 50, 255)
    put_tile("dead_bush", db_px)

    for fl_name, petal_col in (("poppy", (224, 38, 34)), ("dandelion", (246, 216, 42))):
        fl = [[(0, 0, 0, 0) for _ in range(16)] for _ in range(16)]
        for y in range(8, 16):
            fl[y][8] = (54, 128, 42, 255)
        for y in range(4, 9):
            for x in range(6, 11):
                if abs(x - 8) + abs(y - 6) <= 3:
                    fl[y][x] = (*petal_col, 255)
        fl[6][8] = (248, 224, 72, 255)
        put_tile(fl_name, fl)

    cw_px = [[(0, 0, 0, 0) for _ in range(16)] for _ in range(16)]
    for i in range(16):
        cw_px[i][i] = cw_px[i][15 - i] = cw_px[8][i] = cw_px[i][8] = (232, 236, 240, 220)
    put_tile("cobweb", cw_px)
    put_tile("water", [[(44, 108, 218, 185) for _ in range(16)] for _ in range(16)])

    # Emissive Torches, Lanterns, Lava & Missing-Texture Glitch (`#F800F8` / `#000000` 2x2)
    for t_name, flame_hi, flame_lo in (("torch", (255, 236, 132), (255, 148, 32)), ("soul_torch", (148, 248, 255), (42, 188, 238))):
        tp = [[(0, 0, 0, 0) for _ in range(16)] for _ in range(16)]
        for y in range(6, 16):
            tp[y][7] = tp[y][8] = (128, 92, 50, 255)
        tp[4][7] = tp[4][8] = (*flame_lo, 255)
        tp[5][7] = tp[5][8] = (*flame_hi, 255)
        put_tile(t_name, tp)

    for l_name, core_c in (("lantern", (255, 198, 78)), ("soul_lantern", (82, 228, 248))):
        lp = [[(42, 46, 54, 255) for _ in range(16)] for _ in range(16)]
        for y in range(3, 13):
            for x in range(3, 13):
                lp[y][x] = (*core_c, 255) if (x not in (7, 8)) else (52, 56, 64, 255)
        put_tile(l_name, lp)

    put_tile("glowstone", noisy_tile((244, 198, 96), 0.22, 81))
    put_tile("sea_lantern", noisy_tile((184, 238, 232), 0.14, 82))
    put_tile("lava", noisy_tile((246, 98, 18), 0.24, 83))
    put_tile("redstone_block", noisy_tile((186, 24, 18), 0.14, 84))
    put_tile("command_block", brick_tile((198, 128, 88), (112, 74, 54)))
    put_tile("iron_block", brick_tile((218, 222, 226), (178, 182, 188)))
    put_tile("gold_block", brick_tile((246, 206, 58), (196, 154, 28)))
    put_tile("diamond_block", brick_tile((92, 238, 228), (52, 188, 182)))

    # Iconic Source/Minecraft `2x2` Magenta-Black Missing Texture (`#F800F8` & `#000000`)!
    glitch_px = [
        [(248, 0, 248, 255) if ((x // 8 + y // 8) % 2 == 0) else (8, 0, 10, 255) for x in range(16)]
        for y in range(16)
    ]
    put_tile("missing_glitch", glitch_px)

    corr_px = [list(r) for r in dirt_px]
    for y in range(16):
        for x in range(16):
            if ((x // 4 + y // 4) % 3 == 0) or (x + y) % 7 == 0:
                corr_px[y][x] = (248, 0, 248, 255) if ((x // 2 + y // 2) % 2 == 0) else (10, 0, 14, 255)
    put_tile("corrupted_dirt", corr_px)

    vm_px = [[(4, 14, 8, 255) for _ in range(16)] for _ in range(16)]
    for x in range(1, 16, 3):
        for y in range(16):
            if (x * 5 + y * 3) % 4 != 0:
                vm_px[y][x] = (48, 255, 112, 255) if y % 5 != 0 else (225, 255, 235, 255)
    put_tile("void_matrix", vm_px)

    # Optional Modrinth / Vanilla Resource Pack `.zip` Tile Override!
    if resource_pack_zip and resource_pack_zip.is_file():
        rp_aliases = {
            "grass_top": ("grass_block_top.png",),
            "grass_side": ("grass_block_side.png",),
            "dirt": ("dirt.png",),
            "stone": ("stone.png",),
            "cobblestone": ("cobblestone.png",),
            "mossy_cobblestone": ("mossy_cobblestone.png",),
            "deepslate": ("deepslate.png",),
            "bedrock": ("bedrock.png",),
            "oak_planks": ("oak_planks.png",),
            "spruce_planks": ("spruce_planks.png",),
            "oak_log": ("oak_log.png",),
            "oak_log_top": ("oak_log_top.png",),
            "spruce_log": ("spruce_log.png",),
            "spruce_log_top": ("spruce_log_top.png",),
            "stone_bricks": ("stone_bricks.png",),
            "crafting_table_top": ("crafting_table_top.png",),
            "crafting_table_front": ("crafting_table_front.png",),
            "bookshelf": ("bookshelf.png",),
            "glass": ("glass.png",),
            "oak_leaves": ("oak_leaves.png",),
            "glowstone": ("glowstone.png",),
        }
        try:
            with zipfile.ZipFile(resource_pack_zip, "r") as zf:
                by_basename = {
                    Path(n).name.lower(): n
                    for n in zf.namelist()
                    if "/textures/block/" in n.replace("\\", "/").lower() and n.lower().endswith(".png")
                }
                for slot_k, fnames in rp_aliases.items():
                    for fn in fnames:
                        if fn in by_basename:
                            decoded = _decode_png_rgba_16x16(zf.read(by_basename[fn]))
                            if decoded is not None:
                                put_tile(slot_k, decoded)
                            break
        except Exception:
            pass

    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_png.write_bytes(_encode_png_rgba(canvas))
    return output_png


def resolve_block_6face_tiles(block_name: str) -> Tuple[Dict[str, str], str]:
    """Return `({'top', 'bottom', 'north', 'south', 'east', 'west'} -> slot_name, mat_bucket)`.

    `mat_bucket` is one of `'MC_Opaque_Atlas' | 'MC_Cutout_Atlas' | 'MC_Emissive_Atlas' | 'MC_Glitch_Atlas'`.
    """
    b = block_name.lower().replace("minecraft:", "")

    def all6(slot: str) -> Dict[str, str]:
        return {"top": slot, "bottom": slot, "north": slot, "south": slot, "east": slot, "west": slot}

    def pillar(side_s: str, top_s: str) -> Dict[str, str]:
        return {"top": top_s, "bottom": top_s, "north": side_s, "south": side_s, "east": side_s, "west": side_s}

    if "missing" in b or "glitch" in b:
        return all6("missing_glitch"), "MC_Glitch_Atlas"
    if "corrupted" in b:
        return all6("corrupted_dirt"), "MC_Glitch_Atlas"
    if b in ("grass_block",):
        return {"top": "grass_top", "bottom": "dirt", "north": "grass_side", "south": "grass_side", "east": "grass_side", "west": "grass_side"}, "MC_Opaque_Atlas"
    if "podzol" in b:
        return {"top": "podzol_top", "bottom": "dirt", "north": "podzol_side", "south": "podzol_side", "east": "podzol_side", "west": "podzol_side"}, "MC_Opaque_Atlas"
    if "coarse_dirt" in b:
        return all6("coarse_dirt"), "MC_Opaque_Atlas"
    if "dirt" in b or "farmland" in b:
        return all6("dirt"), "MC_Opaque_Atlas"
    if "spruce_log" in b or "spruce_wood" in b:
        return pillar("spruce_log", "spruce_log_top"), "MC_Opaque_Atlas"
    if "dark_oak_log" in b:
        return pillar("dark_oak_log", "spruce_log_top"), "MC_Opaque_Atlas"
    if "stripped" in b and "log" in b:
        return pillar("stripped_oak_log", "oak_log_top"), "MC_Opaque_Atlas"
    if "log" in b or "wood" in b:
        return pillar("oak_log", "oak_log_top"), "MC_Opaque_Atlas"
    if "crafting_table" in b:
        return {"top": "crafting_table_top", "bottom": "oak_planks", "north": "crafting_table_front", "south": "crafting_table_front", "east": "crafting_table_side", "west": "crafting_table_side"}, "MC_Opaque_Atlas"
    if "bookshelf" in b:
        return pillar("bookshelf", "oak_planks"), "MC_Opaque_Atlas"
    if "chest" in b:
        return {"top": "chest_top", "bottom": "chest_top", "north": "chest_front", "south": "chest_side", "east": "chest_side", "west": "chest_side"}, "MC_Opaque_Atlas"
    if "furnace" in b or "smoker" in b:
        return {"top": "furnace_top", "bottom": "furnace_top", "north": "furnace_front", "south": "furnace_side", "east": "furnace_side", "west": "furnace_side"}, "MC_Opaque_Atlas"
    if "barrel" in b:
        return pillar("barrel_side", "spruce_planks"), "MC_Opaque_Atlas"
    if "spruce" in b and ("plank" in b or "stairs" in b or "slab" in b or "fence" in b or "trapdoor" in b):
        return all6("spruce_planks"), "MC_Opaque_Atlas"
    if "dark_oak" in b and ("plank" in b or "stairs" in b or "slab" in b or "fence" in b):
        return all6("dark_oak_planks"), "MC_Opaque_Atlas"
    if "birch" in b and ("plank" in b or "stairs" in b or "slab" in b):
        return all6("birch_planks"), "MC_Opaque_Atlas"
    if any(k in b for k in ("plank", "oak", "stairs", "slab", "fence", "sign", "trapdoor")):
        if "stone_brick" in b:
            return all6("mossy_stone_bricks" if "mossy" in b else "stone_bricks"), "MC_Opaque_Atlas"
        if "cobble" in b:
            return all6("mossy_cobblestone" if "mossy" in b else "cobblestone"), "MC_Opaque_Atlas"
        return all6("oak_planks"), "MC_Opaque_Atlas"
    if "door" in b:
        return all6("oak_door_upper"), "MC_Cutout_Atlas"
    if "glass" in b:
        return all6("glass"), "MC_Cutout_Atlas"
    if "bars" in b or "chain" in b:
        return all6("iron_bars"), "MC_Cutout_Atlas"
    if "leaves" in b or "vine" in b:
        return all6("spruce_leaves" if "spruce" in b else "oak_leaves"), "MC_Cutout_Atlas"
    if b in ("short_grass", "grass", "tall_grass", "fern"):
        return all6("short_grass"), "MC_Cutout_Atlas"
    if "dead_bush" in b:
        return all6("dead_bush"), "MC_Cutout_Atlas"
    if "poppy" in b or "rose" in b or "tulip" in b:
        return all6("poppy"), "MC_Cutout_Atlas"
    if "dandelion" in b or "flower" in b:
        return all6("dandelion"), "MC_Cutout_Atlas"
    if "cobweb" in b:
        return all6("cobweb"), "MC_Cutout_Atlas"
    if "water" in b:
        return all6("water"), "MC_Cutout_Atlas"
    if "soul_torch" in b:
        return all6("soul_torch"), "MC_Emissive_Atlas"
    if "torch" in b:
        return all6("torch"), "MC_Emissive_Atlas"
    if "soul_lantern" in b:
        return all6("soul_lantern"), "MC_Emissive_Atlas"
    if "lantern" in b:
        return all6("lantern"), "MC_Emissive_Atlas"
    if "glowstone" in b or "shroomlight" in b or "froglight" in b:
        return all6("glowstone"), "MC_Emissive_Atlas"
    if "sea_lantern" in b:
        return all6("sea_lantern"), "MC_Emissive_Atlas"
    if "lava" in b or "magma" in b or "campfire" in b:
        return all6("lava"), "MC_Emissive_Atlas"
    if "deepslate" in b and "diamond" in b:
        return all6("deepslate_diamond_ore"), "MC_Opaque_Atlas"
    if "diamond_ore" in b:
        return all6("diamond_ore"), "MC_Opaque_Atlas"
    if "coal_ore" in b:
        return all6("coal_ore"), "MC_Opaque_Atlas"
    if "iron_ore" in b:
        return all6("iron_ore"), "MC_Opaque_Atlas"
    if "gold_ore" in b:
        return all6("gold_ore"), "MC_Opaque_Atlas"
    if "redstone_ore" in b:
        return all6("redstone_ore"), "MC_Opaque_Atlas"
    if "deepslate" in b:
        return pillar("deepslate", "deepslate_top"), "MC_Opaque_Atlas"
    if "bedrock" in b:
        return all6("bedrock"), "MC_Opaque_Atlas"
    if "mossy_stone_brick" in b:
        return all6("mossy_stone_bricks"), "MC_Opaque_Atlas"
    if "cracked_stone_brick" in b:
        return all6("cracked_stone_bricks"), "MC_Opaque_Atlas"
    if "stone_brick" in b:
        return all6("stone_bricks"), "MC_Opaque_Atlas"
    if "mossy_cobble" in b:
        return all6("mossy_cobblestone"), "MC_Opaque_Atlas"
    if "cobble" in b or "wall" in b:
        return all6("cobblestone"), "MC_Opaque_Atlas"
    if "crying_obsidian" in b:
        return all6("crying_obsidian"), "MC_Emissive_Atlas"
    if "obsidian" in b:
        return all6("obsidian"), "MC_Opaque_Atlas"
    if "quartz" in b or "calcite" in b:
        return all6("quartz_block"), "MC_Opaque_Atlas"
    if "brick" in b:
        return all6("bricks"), "MC_Opaque_Atlas"
    if "netherrack" in b:
        return all6("netherrack"), "MC_Opaque_Atlas"
    if "blackstone" in b:
        return all6("blackstone"), "MC_Opaque_Atlas"
    if "end_stone" in b:
        return all6("end_stone"), "MC_Opaque_Atlas"
    if "gravel" in b:
        return all6("gravel"), "MC_Opaque_Atlas"
    if "sand" in b:
        return all6("sand"), "MC_Opaque_Atlas"
    if "snow" in b:
        return all6("snow"), "MC_Opaque_Atlas"
    if "iron_block" in b or "anvil" in b:
        return all6("iron_block"), "MC_Opaque_Atlas"
    if "gold_block" in b or "bell" in b:
        return all6("gold_block"), "MC_Opaque_Atlas"
    if "diamond_block" in b:
        return all6("diamond_block"), "MC_Opaque_Atlas"
    if "command_block" in b:
        return all6("command_block"), "MC_Opaque_Atlas"
    if "andesite" in b or "tuff" in b:
        return all6("andesite"), "MC_Opaque_Atlas"
    return all6("stone"), "MC_Opaque_Atlas"


def tile_uv_subrect(
    slot_name: str,
    su0: float = 0.0,
    sv0: float = 0.0,
    su1: float = 1.0,
    sv1: float = 1.0,
) -> Tuple[float, float, float, float]:
    """Return `(u0, v0, u1, v1)` in Blender UV space (`V=1` at image top) with half-texel seam guard."""
    col, row = TILE_SLOTS.get(slot_name, (6, 0))
    eps = 0.12 / float(ATLAS_PX)
    u0 = (col + su0) / float(ATLAS_GRID) + eps
    u1 = (col + su1) / float(ATLAS_GRID) - eps
    # PNG row 0 is at UV V=1.0; inside a tile, `sv=0` is bottom of block face (`y_px=16`) and `sv=1` is top (`y_px=0`)
    v_top = 1.0 - (row + (1.0 - sv1)) / float(ATLAS_GRID) - eps
    v_bot = 1.0 - (row + (1.0 - sv0)) / float(ATLAS_GRID) + eps
    return (round(u0, 6), round(v_bot, 6), round(u1, 6), round(v_top, 6))


@dataclass
class TexturedVoxelMesh:
    vertices: List[Vec3f] = field(default_factory=list)
    uvs: List[Vec2f] = field(default_factory=list)
    # `(mat_bucket, [(v_idx, uv_idx), ...])` 1-based or 0-based? 0-based internal, exported 1-based in OBJ!
    faces: List[Tuple[str, List[Tuple[int, int]]]] = field(default_factory=list)
    bounds_m: Vec3f = (0.0, 0.0, 0.0)
    anchors: Dict[str, Dict[str, object]] = field(default_factory=dict)

    def export_obj_with_atlas(self, obj_path: Path, atlas_png: Path) -> Tuple[Path, Path]:
        obj_path = obj_path.resolve()
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        mtl_path = obj_path.with_suffix(".mtl")
        dst_atlas = obj_path.parent / atlas_png.name
        if atlas_png.resolve() != dst_atlas.resolve():
            dst_atlas.write_bytes(atlas_png.read_bytes())

        mtl_lines = [
            "# MC-AutoStudio 1m=16px 6-Face Block Atlas MTL",
            "newmtl MC_Opaque_Atlas",
            "Kd 1.0 1.0 1.0",
            f"map_Kd {dst_atlas.name}",
            "",
            "newmtl MC_Cutout_Atlas",
            "Kd 1.0 1.0 1.0",
            f"map_Kd {dst_atlas.name}",
            f"map_d {dst_atlas.name}",
            "",
            "newmtl MC_Emissive_Atlas",
            "Kd 1.0 1.0 1.0",
            "Ke 1.0 0.85 0.45",
            f"map_Kd {dst_atlas.name}",
            f"map_d {dst_atlas.name}",
            "",
            "newmtl MC_Glitch_Atlas",
            "Kd 1.0 1.0 1.0",
            "Ke 0.95 0.0 0.95",
            f"map_Kd {dst_atlas.name}",
            "",
        ]
        mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")

        lines = [
            f"# MC-AutoStudio Textured Voxel World ({len(self.vertices)} verts, {len(self.faces)} quads)",
            f"mtllib {mtl_path.name}",
            f"o {obj_path.stem}",
        ]
        for vx, vy, vz in self.vertices:
            lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}")
        for u, v in self.uvs:
            lines.append(f"vt {u:.6f} {v:.6f}")

        by_mat: Dict[str, List[List[Tuple[int, int]]]] = {}
        for mat_b, loops in self.faces:
            by_mat.setdefault(mat_b, []).append(loops)

        for mat_b in sorted(by_mat.keys()):
            lines.append(f"usemtl {mat_b}")
            for loops in by_mat[mat_b]:
                toks = " ".join(f"{vi + 1}/{ti + 1}" for vi, ti in loops)
                lines.append(f"f {toks}")

        obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return obj_path, mtl_path


def is_full_opaque_occluder(block_name: str, props: Mapping[str, str]) -> bool:
    b = block_name.lower().replace("minecraft:", "")
    if b in ("air", "cave_air", "void_air", "structure_void", "light"):
        return False
    if "slab" in b and props.get("type") == "double":
        return True
    if any(k in b for k in CUTOUT_NON_OCCLUDING_KEYWORDS):
        return False
    return True


def build_textured_world_mesh(
    blocks_zup: Mapping[Tuple[int, int, int], Tuple[str, Dict[str, str]]],
    block_scale_m: float = 1.0,
    center_xy: bool = True,
    ground_z: bool = True,
) -> TexturedVoxelMesh:
    """Compile `(gx, gy, gz) -> (block_name, props)` in Z-up VSDL grid into a 6-face UV + shaped-block mesh!"""
    if not blocks_zup:
        return TexturedVoxelMesh()

    xs = [k[0] for k in blocks_zup]
    ys = [k[1] for k in blocks_zup]
    zs = [k[2] for k in blocks_zup]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    s = float(block_scale_m)
    off_x = -((min_x + max_x + 1) * 0.5) * s if center_xy else 0.0
    off_y = -((min_y + max_y + 1) * 0.5) * s if center_xy else 0.0
    off_z = -min_z * s if ground_z else 0.0

    occluders: Set[Tuple[int, int, int]] = {
        pos for pos, (bn, pr) in blocks_zup.items() if is_full_opaque_occluder(bn, pr)
    }

    v_map: Dict[Vec3f, int] = {}
    uv_map: Dict[Vec2f, int] = {}
    out = TexturedVoxelMesh()

    def get_v(wx: float, wy: float, wz: float) -> int:
        key = (round(wx * s + off_x, 5), round(wy * s + off_y, 5), round(wz * s + off_z, 5))
        idx = v_map.get(key)
        if idx is None:
            idx = len(out.vertices)
            v_map[key] = idx
            out.vertices.append(key)
        return idx

    def get_uv(u: float, v: float) -> int:
        key = (round(u, 6), round(v, 6))
        idx = uv_map.get(key)
        if idx is None:
            idx = len(out.uvs)
            uv_map[key] = idx
            out.uvs.append(key)
        return idx

    def emit_quad(
        pts: List[Vec3f],
        slot: str,
        mat_b: str,
        su0: float = 0.0,
        sv0: float = 0.0,
        su1: float = 1.0,
        sv1: float = 1.0,
    ) -> None:
        u0, v0, u1, v1 = tile_uv_subrect(slot, su0, sv0, su1, sv1)
        uv_idxs = [get_uv(u0, v0), get_uv(u1, v0), get_uv(u1, v1), get_uv(u0, v1)]
        v_idxs = [get_v(*p) for p in pts]
        out.faces.append((mat_b, list(zip(v_idxs, uv_idxs))))

    def emit_subbox(
        gx: int,
        gy: int,
        gz: int,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        fmap: Dict[str, str],
        mat_b: str,
        cull_neighbors: bool = False,
    ) -> None:
        X0, X1 = gx + x0, gx + x1
        Y0, Y1 = gy + y0, gy + y1
        Z0, Z1 = gz + z0, gz + z1
        # +Y (`north` in VSDL grid since `gy = -mc_z`)
        if not (cull_neighbors and y1 >= 0.999 and (gx, gy + 1, gz) in occluders):
            emit_quad([(X1, Y1, Z0), (X0, Y1, Z0), (X0, Y1, Z1), (X1, Y1, Z1)], fmap["north"], mat_b, 1.0 - x1, z0, 1.0 - x0, z1)
        # -Y (`south` front face)
        if not (cull_neighbors and y0 <= 0.001 and (gx, gy - 1, gz) in occluders):
            emit_quad([(X0, Y0, Z0), (X1, Y0, Z0), (X1, Y0, Z1), (X0, Y0, Z1)], fmap["south"], mat_b, x0, z0, x1, z1)
        # +X (`east`)
        if not (cull_neighbors and x1 >= 0.999 and (gx + 1, gy, gz) in occluders):
            emit_quad([(X1, Y0, Z0), (X1, Y1, Z0), (X1, Y1, Z1), (X1, Y0, Z1)], fmap["east"], mat_b, y0, z0, y1, z1)
        # -X (`west`)
        if not (cull_neighbors and x0 <= 0.001 and (gx - 1, gy, gz) in occluders):
            emit_quad([(X0, Y1, Z0), (X0, Y0, Z0), (X0, Y0, Z1), (X0, Y1, Z1)], fmap["west"], mat_b, 1.0 - y1, z0, 1.0 - y0, z1)
        # +Z (`top`)
        if not (cull_neighbors and z1 >= 0.999 and (gx, gy, gz + 1) in occluders):
            emit_quad([(X0, Y0, Z1), (X1, Y0, Z1), (X1, Y1, Z1), (X0, Y1, Z1)], fmap["top"], mat_b, x0, y0, x1, y1)
        # -Z (`bottom`)
        if not (cull_neighbors and z0 <= 0.001 and (gx, gy, gz - 1) in occluders):
            emit_quad([(X0, Y1, Z0), (X1, Y1, Z0), (X1, Y0, Z0), (X0, Y0, Z0)], fmap["bottom"], mat_b, x0, y0, x1, y1)

    for (gx, gy, gz), (bname, props) in blocks_zup.items():
        b_short = bname.lower().replace("minecraft:", "")
        if b_short in ("air", "cave_air", "void_air", "structure_void", "light"):
            continue
        fmap, mat_b = resolve_block_6face_tiles(bname)

        # 1. Crossed Diagonal Flora (`short_grass`, `dead_bush`, `poppy`, `dandelion`, `cobweb`)
        if b_short in ("short_grass", "grass", "fern", "dead_bush", "poppy", "dandelion", "cobweb"):
            sl = fmap["north"]
            emit_quad([(gx + 0.1, gy + 0.1, gz), (gx + 0.9, gy + 0.9, gz), (gx + 0.9, gy + 0.9, gz + 0.9), (gx + 0.1, gy + 0.1, gz + 0.9)], sl, "MC_Cutout_Atlas")
            emit_quad([(gx + 0.9, gy + 0.9, gz), (gx + 0.1, gy + 0.1, gz), (gx + 0.1, gy + 0.1, gz + 0.9), (gx + 0.9, gy + 0.9, gz + 0.9)], sl, "MC_Cutout_Atlas")
            emit_quad([(gx + 0.1, gy + 0.9, gz), (gx + 0.9, gy + 0.1, gz), (gx + 0.9, gy + 0.1, gz + 0.9), (gx + 0.1, gy + 0.9, gz + 0.9)], sl, "MC_Cutout_Atlas")
            emit_quad([(gx + 0.9, gy + 0.1, gz), (gx + 0.1, gy + 0.9, gz), (gx + 0.1, gy + 0.9, gz + 0.9), (gx + 0.9, gy + 0.1, gz + 0.9)], sl, "MC_Cutout_Atlas")
            continue

        # 2. Shaped Stairs (`bottom` or `top` half + directional step ridge!)
        if b_short.endswith("_stairs"):
            half = props.get("half", "bottom")
            facing = props.get("facing", "north")
            if half == "top":
                emit_subbox(gx, gy, gz, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, fmap, mat_b)
                sz0, sz1 = 0.0, 0.5
            else:
                emit_subbox(gx, gy, gz, 0.0, 0.0, 0.0, 1.0, 1.0, 0.5, fmap, mat_b)
                sz0, sz1 = 0.5, 1.0
            # Note: `gy = -mc_z`, so MC `north (-Z)` is `+Y`, `south (+Z)` is `-Y`, `east (+X)` is `+X`, `west (-X)` is `-X`
            if facing == "north":
                emit_subbox(gx, gy, gz, 0.0, 0.5, sz0, 1.0, 1.0, sz1, fmap, mat_b)
            elif facing == "south":
                emit_subbox(gx, gy, gz, 0.0, 0.0, sz0, 1.0, 0.5, sz1, fmap, mat_b)
            elif facing == "east":
                emit_subbox(gx, gy, gz, 0.5, 0.0, sz0, 1.0, 1.0, sz1, fmap, mat_b)
            else:
                emit_subbox(gx, gy, gz, 0.0, 0.0, sz0, 0.5, 1.0, sz1, fmap, mat_b)
            continue

        # 3. Shaped Slabs
        if b_short.endswith("_slab") and props.get("type") != "double":
            if props.get("type") == "top":
                emit_subbox(gx, gy, gz, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, fmap, mat_b)
            else:
                emit_subbox(gx, gy, gz, 0.0, 0.0, 0.0, 1.0, 1.0, 0.5, fmap, mat_b)
            continue

        # 4. Shaped Fences & Stone Walls (Central post + auto-connecting rails to neighbors!)
        if b_short.endswith("_fence") or b_short.endswith("_wall"):
            pw = 0.25 if b_short.endswith("_wall") else 0.125
            emit_subbox(gx, gy, gz, 0.5 - pw, 0.5 - pw, 0.0, 0.5 + pw, 0.5 + pw, 1.0, fmap, mat_b)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = blocks_zup.get((gx + dx, gy + dy, gz))
                if nb is not None and nb[0].replace("minecraft:", "") not in ("air", "short_grass", "poppy", "dandelion"):
                    rx0 = 0.5 - 0.0625 if dx == 0 else (0.5 if dx > 0 else 0.0)
                    rx1 = 0.5 + 0.0625 if dx == 0 else (1.0 if dx > 0 else 0.5)
                    ry0 = 0.5 - 0.0625 if dy == 0 else (0.5 if dy > 0 else 0.0)
                    ry1 = 0.5 + 0.0625 if dy == 0 else (1.0 if dy > 0 else 0.5)
                    emit_subbox(gx, gy, gz, rx0, ry0, 0.375, rx1, ry1, 0.5625, fmap, mat_b)
                    emit_subbox(gx, gy, gz, rx0, ry0, 0.75, rx1, ry1, 0.9375, fmap, mat_b)
            continue

        # 5. Torches & Lanterns
        if "torch" in b_short:
            emit_subbox(gx, gy, gz, 0.4375, 0.4375, 0.0, 0.5625, 0.5625, 0.625, fmap, "MC_Emissive_Atlas")
            continue
        if "lantern" in b_short:
            emit_subbox(gx, gy, gz, 0.3125, 0.3125, 0.0, 0.6875, 0.6875, 0.45, fmap, "MC_Emissive_Atlas")
            emit_subbox(gx, gy, gz, 0.375, 0.375, 0.45, 0.625, 0.625, 0.58, fmap, "MC_Opaque_Atlas")
            continue

        # 6. Chests (`14x14x14 px` inset box)
        if "chest" in b_short:
            emit_subbox(gx, gy, gz, 0.0625, 0.0625, 0.0, 0.9375, 0.9375, 0.875, fmap, mat_b)
            continue

        # 7. Doors (`3px` thick slab with upper/lower panel tile)
        if b_short.endswith("_door"):
            d_slot = "oak_door_upper" if props.get("half") == "upper" else "oak_door_lower"
            dfmap = {k: d_slot for k in fmap}
            facing = props.get("facing", "south")
            if facing in ("north", "south"):
                y_a, y_b = (0.8125, 1.0) if facing == "north" else (0.0, 0.1875)
                emit_subbox(gx, gy, gz, 0.0, y_a, 0.0, 1.0, y_b, 1.0, dfmap, "MC_Cutout_Atlas")
            else:
                x_a, x_b = (0.8125, 1.0) if facing == "east" else (0.0, 0.1875)
                emit_subbox(gx, gy, gz, x_a, 0.0, 0.0, x_b, 1.0, 1.0, dfmap, "MC_Cutout_Atlas")
            continue

        # 8. Thin Glass Panes & Iron Bars
        if b_short.endswith("_pane") or b_short == "iron_bars":
            conn_x = (gx - 1, gy, gz) in blocks_zup or (gx + 1, gy, gz) in blocks_zup
            conn_y = (gx, gy - 1, gz) in blocks_zup or (gx, gy + 1, gz) in blocks_zup
            if conn_x or not conn_y:
                emit_subbox(gx, gy, gz, 0.0, 0.4375, 0.0, 1.0, 0.5625, 1.0, fmap, "MC_Cutout_Atlas")
            if conn_y:
                emit_subbox(gx, gy, gz, 0.4375, 0.0, 0.0, 0.5625, 1.0, 1.0, fmap, "MC_Cutout_Atlas")
            continue

        # 9. Standard Full `1x1x1` Block with Hidden-Face Culling & 6-Face Independent Tile UVs!
        is_cutout = mat_b == "MC_Cutout_Atlas"
        if is_cutout:
            # Cutout blocks (leaves/glass/water) cull only against full opaque blocks or identical neighbor
            for face_dir, (dx, dy, dz), pts_fn in (
                ("north", (0, 1, 0), lambda: [(gx + 1, gy + 1, gz), (gx, gy + 1, gz), (gx, gy + 1, gz + 1), (gx + 1, gy + 1, gz + 1)]),
                ("south", (0, -1, 0), lambda: [(gx, gy, gz), (gx + 1, gy, gz), (gx + 1, gy, gz + 1), (gx, gy, gz + 1)]),
                ("east", (1, 0, 0), lambda: [(gx + 1, gy, gz), (gx + 1, gy + 1, gz), (gx + 1, gy + 1, gz + 1), (gx + 1, gy, gz + 1)]),
                ("west", (-1, 0, 0), lambda: [(gx, gy + 1, gz), (gx, gy, gz), (gx, gy, gz + 1), (gx, gy + 1, gz + 1)]),
                ("top", (0, 0, 1), lambda: [(gx, gy, gz + 1), (gx + 1, gy, gz + 1), (gx + 1, gy + 1, gz + 1), (gx, gy + 1, gz + 1)]),
                ("bottom", (0, 0, -1), lambda: [(gx, gy + 1, gz), (gx + 1, gy + 1, gz), (gx + 1, gy, gz), (gx, gy, gz)]),
            ):
                nb_pos = (gx + dx, gy + dy, gz + dz)
                if nb_pos in occluders:
                    continue
                if "water" in b_short and nb_pos in blocks_zup and "water" in blocks_zup[nb_pos][0]:
                    continue
                emit_quad(pts_fn(), fmap[face_dir], mat_b)
        else:
            emit_subbox(gx, gy, gz, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, fmap, mat_b, cull_neighbors=True)

    out.bounds_m = (
        round((max_x - min_x + 1) * s, 4),
        round((max_y - min_y + 1) * s, 4),
        round((max_z - min_z + 1) * s, 4),
    )
    return out
