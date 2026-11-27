"""Generate authentic 64x64 Minecraft pixel-art skin PNGs (Steve, Herobrine, etc.).

These standard-layout 64x64 PNGs live in `assets/skins/` and can be freely replaced
with ANY official Minecraft 64x64 skin PNG (from NameMC, Mojang API, or custom art).
"""

from __future__ import annotations

import random
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

RGBA = Tuple[int, int, int, int]


def write_rgba_png(path: Path, width: int, height: int, pixels: List[List[RGBA]]) -> Path:
    """Write a crisp uncompressed-filter RGBA PNG using pure Python stdlib."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(pixels[y][x])

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _jitter(color: Tuple[int, int, int], rng: random.Random, spread: int = 8) -> RGBA:
    return (
        max(0, min(255, color[0] + rng.randint(-spread, spread))),
        max(0, min(255, color[1] + rng.randint(-spread, spread))),
        max(0, min(255, color[2] + rng.randint(-spread, spread))),
        255,
    )


def _fill_rect(
    grid: List[List[RGBA]],
    x0: int,
    y0: int,
    w: int,
    h: int,
    base_rgb: Tuple[int, int, int],
    rng: random.Random,
    spread: int = 7,
) -> None:
    for y in range(y0, y0 + h):
        for x in range(x0, x0 + w):
            if 0 <= y < len(grid) and 0 <= x < len(grid[0]):
                grid[y][x] = _jitter(base_rgb, rng, spread)


def generate_mc_skin_png(
    output_path: Path,
    *,
    is_herobrine: bool = False,
    seed: int = 42,
    shirt_rgb: Tuple[int, int, int] = (14, 155, 168),
    pants_rgb: Tuple[int, int, int] = (46, 52, 134),
    skin_rgb: Tuple[int, int, int] = (196, 146, 112),
    hair_rgb: Tuple[int, int, int] = (48, 30, 18),
) -> Path:
    """Generate a rich, pixel-shaded 64x64 standard Minecraft skin texture."""
    rng = random.Random(seed)
    grid: List[List[RGBA]] = [[(0, 0, 0, 0) for _ in range(64)] for _ in range(64)]

    # --- HEAD (base box: 8x8 faces at x=0..32, y=0..16) ---
    # Top (8,0,8,8), Bottom (16,0,8,8), Right (0,8,8,8), Front (8,8,8,8), Left (16,8,8,8), Back (24,8,8,8)
    _fill_rect(grid, 8, 0, 8, 8, hair_rgb, rng, 10)   # Top hair
    _fill_rect(grid, 16, 0, 8, 8, skin_rgb, rng, 6)   # Chin underside
    _fill_rect(grid, 0, 8, 8, 8, skin_rgb, rng, 7)    # Right face
    _fill_rect(grid, 8, 8, 8, 8, skin_rgb, rng, 6)    # Front face
    _fill_rect(grid, 16, 8, 8, 8, skin_rgb, rng, 7)   # Left face
    _fill_rect(grid, 24, 8, 8, 8, hair_rgb, rng, 10)  # Back hair

    # Hair bangs & sideburns
    _fill_rect(grid, 8, 8, 8, 2, hair_rgb, rng, 8)
    _fill_rect(grid, 8, 10, 1, 1, hair_rgb, rng, 5)
    _fill_rect(grid, 15, 10, 1, 1, hair_rgb, rng, 5)
    _fill_rect(grid, 0, 8, 8, 2, hair_rgb, rng, 8)
    _fill_rect(grid, 0, 10, 4, 2, hair_rgb, rng, 8)
    _fill_rect(grid, 16, 8, 8, 2, hair_rgb, rng, 8)
    _fill_rect(grid, 20, 10, 4, 2, hair_rgb, rng, 8)

    # Eyes on Front face (row y=12, cols x=9..10 and x=13..14)
    if is_herobrine:
        for x in (9, 10, 13, 14):
            grid[12][x] = (255, 255, 255, 255)
    else:
        grid[12][9] = (245, 245, 250, 255)
        grid[12][10] = (54, 62, 168, 255)
        grid[12][13] = (54, 62, 168, 255)
        grid[12][14] = (245, 245, 250, 255)

    # Nose + Goatee/Beard
    _fill_rect(grid, 11, 13, 2, 1, (158, 108, 80), rng, 4)
    for x, y in [(10, 14), (13, 14), (10, 15), (11, 15), (12, 15), (13, 15)]:
        grid[y][x] = _jitter((72, 46, 30), rng, 6)
    grid[14][11] = (140, 86, 68, 255)
    grid[14][12] = (140, 86, 68, 255)

    # --- TORSO (x=16..40, y=16..32) ---
    _fill_rect(grid, 16, 16, 24, 16, shirt_rgb, rng, 10)
    # Collar V-neck on front torso (20..28, 20..32)
    grid[20][23] = _jitter(skin_rgb, rng, 4)
    grid[20][24] = _jitter(skin_rgb, rng, 4)
    grid[21][23] = _jitter((168, 120, 90), rng, 4)
    grid[21][24] = _jitter((168, 120, 90), rng, 4)
    # Shirt hem shadow
    _fill_rect(grid, 16, 30, 24, 2, (max(0, shirt_rgb[0] - 8), max(0, shirt_rgb[1] - 32), max(0, shirt_rgb[2] - 32)), rng, 6)

    # --- ARMS (Right Arm: x=40..56, y=16..32; Left Arm: x=32..48, y=48..64) ---
    for ax, ay in [(40, 16), (32, 48)]:
        _fill_rect(grid, ax, ay, 16, 4, shirt_rgb, rng, 8)         # Shoulder cap
        _fill_rect(grid, ax, ay + 4, 16, 4, shirt_rgb, rng, 10)    # Upper sleeve
        _fill_rect(grid, ax, ay + 8, 16, 8, skin_rgb, rng, 8)      # Forearm skin

    # --- LEGS (Right Leg: x=0..16, y=16..32; Left Leg: x=16..32, y=48..64) ---
    shoe_rgb = (56, 56, 62)
    for lx, ly in [(0, 16), (16, 48)]:
        _fill_rect(grid, lx, ly, 16, 14, pants_rgb, rng, 10)       # Jeans
        _fill_rect(grid, lx, ly + 14, 16, 2, shoe_rgb, rng, 6)     # Shoes

    return write_rgba_png(output_path, 64, 64, grid)


def ensure_default_skins(skins_dir: Path) -> Dict[str, Path]:
    """Ensure `steve.png` and `herobrine.png` exist in `assets/skins/`."""
    skins_dir.mkdir(parents=True, exist_ok=True)
    steve = skins_dir / "steve.png"
    herobrine = skins_dir / "herobrine.png"
    if not steve.is_file():
        generate_mc_skin_png(steve, is_herobrine=False, seed=101)
    if not herobrine.is_file():
        generate_mc_skin_png(herobrine, is_herobrine=True, seed=202)
    return {"steve": steve, "herobrine": herobrine}
