"""Chunk-Scale Complex Minecraft World & Strata Setpiece Generator (`chunk_world_generator.py`).

Builds rich, multi-chunk `16x16` Minecraft 1.20.4 Anvil worlds (`level.dat` + `region/r.X.Z.mca`)
with:
- Multi-biome 2D fractal elevation terrain + cliff fractures & floating void islands;
- Authentic underground geological strata (`grass/podzol -> dirt -> stone/andesite -> coal/iron/diamond
  ore veins -> deepslate -> jagged bedrock underside`) exposed along cliff edges;
- Detailed interior/exterior architectural prefabs (pitched `oak_stairs` roofs with rafters & sky-holes,
  log corner posts, glass-pane windows, hinged doors, interior chests, crafting tables, furnaces,
  bookshelves, torches/lanterns, fenced yards, cobblestone paths, lush oak canopies, leafless Herobrine
  oaks, and magenta-black `missing_glitch` corruption veins);
- Direct compilation via `MinecraftWorldImporter` (Mineways CLI or `1m=16px` 6-Face Block UV Atlas)
  into packed Blender 5.3 `.blend` cinema environments!
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from backend.world.anvil_reader import write_blocks_to_anvil_world
from backend.world.block_uv_atlas import parse_block_state_spec

if TYPE_CHECKING:
    from backend.world.minecraft_importer import MinecraftImportResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

BlockMap = Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]]


def _value_noise_2d(x: float, z: float, seed: int) -> float:
    ix, iz = math.floor(x), math.floor(z)
    fx, fz = x - ix, z - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uz = fz * fz * (3.0 - 2.0 * fz)

    def _h(gx: int, gz: int) -> float:
        n = (gx * 374761393 + gz * 668265263 + seed * 1442695041) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0

    v00, v10 = _h(ix, iz), _h(ix + 1, iz)
    v01, v11 = _h(ix, iz + 1), _h(ix + 1, iz + 1)
    a = v00 + (v10 - v00) * ux
    b = v01 + (v11 - v01) * ux
    return a + (b - a) * uz


def fbm_height(x: int, z: int, seed: int, scale: float = 22.0) -> float:
    return (
        0.62 * _value_noise_2d(x / scale, z / scale, seed)
        + 0.26 * _value_noise_2d(x / (scale * 0.48), z / (scale * 0.48), seed + 31)
        + 0.12 * _value_noise_2d(x / (scale * 0.22), z / (scale * 0.22), seed + 97)
    )


class ChunkWorldBuilder:
    """Imperative + procedural multi-chunk Minecraft block builder (`(mc_x, mc_y, mc_z)` coordinates)."""

    def __init__(self, seed: int = 2026) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.blocks: BlockMap = {}

    def set_block(self, x: int, y: int, z: int, spec: str) -> None:
        if spec in ("air", "minecraft:air"):
            self.blocks.pop((int(x), int(y), int(z)), None)
            return
        self.blocks[(int(x), int(y), int(z))] = parse_block_state_spec(spec)

    def fill(self, x0: int, y0: int, z0: int, x1: int, y1: int, z1: int, spec: str) -> None:
        for x in range(min(x0, x1), max(x0, x1) + 1):
            for y in range(min(y0, y1), max(y0, y1) + 1):
                for z in range(min(z0, z1), max(z0, z1) + 1):
                    self.set_block(x, y, z, spec)

    def generate_strata_column(
        self,
        x: int,
        z: int,
        top_y: int,
        bottom_y: int,
        surface_block: str = "minecraft:grass_block",
    ) -> None:
        """Populate realistic MC underground geological cross-section from `bottom_y` to `top_y`."""
        for y in range(bottom_y, top_y + 1):
            depth = top_y - y
            if depth == 0:
                self.set_block(x, y, z, surface_block)
            elif depth <= 2:
                self.set_block(x, y, z, "minecraft:coarse_dirt" if (x + y + z) % 7 == 0 else "minecraft:dirt")
            elif y <= bottom_y + 1:
                self.set_block(x, y, z, "minecraft:bedrock" if y == bottom_y or (x * 3 + z * 5) % 3 == 0 else "minecraft:deepslate")
            elif depth >= 6:
                r = ((x * 73 + y * 37 + z * 91 + self.seed) & 0xFF) / 255.0
                if r < 0.055:
                    self.set_block(x, y, z, "minecraft:deepslate_diamond_ore")
                elif r < 0.12:
                    self.set_block(x, y, z, "minecraft:redstone_ore")
                else:
                    self.set_block(x, y, z, "minecraft:deepslate")
            else:
                r = ((x * 53 + y * 19 + z * 43 + self.seed) & 0xFF) / 255.0
                if r < 0.065:
                    self.set_block(x, y, z, "minecraft:coal_ore")
                elif r < 0.115:
                    self.set_block(x, y, z, "minecraft:iron_ore")
                elif r < 0.28:
                    self.set_block(x, y, z, "minecraft:andesite")
                else:
                    self.set_block(x, y, z, "minecraft:stone")

    def stamp_oak_tree(self, tx: int, base_y: int, tz: int, height: int = 6, leafless: bool = False) -> None:
        """Stamp an authentic Minecraft Oak Tree (leaf canopy kept >=3m above ground so actors never clip!)."""
        eff_h = max(5, int(height)) if not leafless else int(height)
        for dy in range(eff_h):
            self.set_block(tx, base_y + dy, tz, "minecraft:oak_log")
        if leafless:
            # Bare gnarled branches for iconic Herobrine silhouette!
            self.set_block(tx - 1, base_y + eff_h - 2, tz, "minecraft:oak_log")
            self.set_block(tx + 1, base_y + eff_h - 1, tz, "minecraft:oak_log")
            self.set_block(tx, base_y + eff_h - 2, tz - 1, "minecraft:oak_log")
            return

        crown_base = max(base_y + 3, base_y + eff_h - 3)
        for ly in range(4):
            rad = 2 if ly < 2 else 1
            for dx in range(-rad, rad + 1):
                for dz in range(-rad, rad + 1):
                    if dx == 0 and dz == 0 and ly < 3:
                        continue
                    if abs(dx) == rad and abs(dz) == rad and (ly >= 2 or (dx + dz + ly) % 2 == 0):
                        continue
                    self.set_block(tx + dx, crown_base + ly, tz + dz, "minecraft:oak_leaves")

    def stamp_detailed_cabin(
        self,
        cx: int,
        floor_y: int,
        cz: int,
        ruined: bool = False,
    ) -> None:
        """Stamp a spacious `11x11` Minecraft Homestead Cabin with timber pilasters, rafters, lanterns & stairs roof!

        Designed for `48–58mm` cinema Bokeh interiors (`7–10m` diagonal sightlines behind actors) and crisp
        overhead timber-rafter sunbeam shadows (`gobos`).
        """
        x0, x1 = cx - 5, cx + 5
        z0, z1 = cz - 5, cz + 5

        # 1. Cobblestone foundation & oak plank interior floor
        self.fill(x0, floor_y, z0, x1, floor_y, z1, "minecraft:cobblestone")
        self.fill(x0 + 1, floor_y, z0 + 1, x1 - 1, floor_y, z1 - 1, "minecraft:oak_planks")

        # 2. Walls (`5m` clear height `dy=1..5`): stone-brick wainscot, oak planks, spruce log pillars + pilasters
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                if x not in (x0, x1) and z not in (z0, z1):
                    continue
                is_corner = x in (x0, x1) and z in (z0, z1)
                is_pilaster = (x == cx and z in (z0, z1)) or (z == cz and x in (x0, x1))
                for dy in range(1, 6):
                    if is_corner or (is_pilaster and (dy >= 4 or not (x == cx and z == z1))):
                        self.set_block(x, floor_y + dy, z, "minecraft:spruce_log")
                    elif dy == 1:
                        self.set_block(
                            x,
                            floor_y + dy,
                            z,
                            "minecraft:mossy_stone_bricks" if ruined and (x + z) % 3 == 0 else "minecraft:stone_bricks",
                        )
                    elif dy == 5:
                        self.set_block(x, floor_y + dy, z, "minecraft:spruce_log")
                    else:
                        self.set_block(x, floor_y + dy, z, "minecraft:oak_planks")

        # Carve spacious `9x9x5` interior air cleanly
        self.fill(x0 + 1, floor_y + 1, z0 + 1, x1 - 1, floor_y + 5, z1 - 1, "minecraft:air")

        # Exposed interior spruce cross-rafters at `y+5` (cast crisp diagonal shadow stripes when backlit!)
        for rx in range(x0 + 1, x1):
            self.set_block(rx, floor_y + 5, cz - 2, "minecraft:spruce_slab[type=top]")
            self.set_block(rx, floor_y + 5, cz + 2, "minecraft:spruce_slab[type=top]")

        # 3. Front Doorway on South (`+Z = z1` -> VSDL `-Y`) + Porch & Iron Lanterns
        self.set_block(cx, floor_y + 1, z1, "minecraft:oak_door[facing=south,half=lower]")
        self.set_block(cx, floor_y + 2, z1, "minecraft:oak_door[facing=south,half=upper]")
        self.set_block(cx, floor_y, z1 + 1, "minecraft:cobblestone_stairs[facing=north,half=bottom]")
        self.set_block(cx - 2, floor_y + 1, z1 + 1, "minecraft:oak_fence")
        self.set_block(cx + 2, floor_y + 1, z1 + 1, "minecraft:oak_fence")
        self.set_block(cx - 2, floor_y + 2, z1 + 1, "minecraft:lantern")
        self.set_block(cx + 2, floor_y + 2, z1 + 1, "minecraft:lantern")

        # Tall mullioned glass-pane windows on all 4 flanks (so exterior daylight & backlight slice through!)
        for wx in (cx - 3, cx - 2, cx + 2, cx + 3):
            for dy in (2, 3):
                self.set_block(wx, floor_y + dy, z1, "minecraft:glass_pane")
                self.set_block(wx, floor_y + dy, z0, "minecraft:glass_pane")
        for wz in (cz - 3, cz - 2, cz + 2, cz + 3):
            for dy in (2, 3):
                self.set_block(x0, floor_y + dy, wz, "minecraft:glass_pane")
                self.set_block(x1, floor_y + dy, wz, "minecraft:glass_pane")

        if ruined:
            # Open dramatic front-right wall breach & ceiling rafter gaps for pixel-dust roof collapse!
            for rx in range(cx + 1, x1):
                for dy in range(2, 5):
                    self.set_block(rx, floor_y + dy, z1, "minecraft:air")

        # 4. High Pitched Gable Roof using genuine directional `spruce_stairs` (`6` stepped courses)
        for step in range(6):
            ry = floor_y + 5 + step
            zl = z0 - 1 + step
            zr = z1 + 1 - step
            for x in range(x0 - 1, x1 + 2):
                if ruined and ((x - cx) in (1, 2, 3) and step >= 1):
                    continue  # Sky holes letting dramatic God-Rays pierce down into interior!
                if zl <= zr:
                    self.set_block(x, ry, zl, "minecraft:spruce_stairs[facing=south,half=bottom]")
                    self.set_block(x, ry, zr, "minecraft:spruce_stairs[facing=north,half=bottom]")
            for gz in range(zl + 1, zr):
                if gz in (cz - 1, cz + 1) and ry in (floor_y + 6, floor_y + 7):
                    self.set_block(x0, ry, gz, "minecraft:glass_pane")
                    self.set_block(x1, ry, gz, "minecraft:glass_pane")
                else:
                    self.set_block(x0, ry, gz, "minecraft:oak_planks")
                    self.set_block(x1, ry, gz, "minecraft:oak_planks")

        for x in range(x0 - 1, x1 + 2):
            if not (ruined and (x - cx) in (0, 1, 2, 3)):
                self.set_block(x, floor_y + 11, cz, "minecraft:spruce_slab[type=bottom]")

        # 5. Authentic Interior Props & Warm Hanging Lanterns (`bokeh orbs on 56mm close-ups!`)
        self.set_block(x0 + 1, floor_y + 1, z0 + 1, "minecraft:chest")
        self.set_block(x0 + 2, floor_y + 1, z0 + 1, "minecraft:crafting_table")
        self.set_block(x1 - 1, floor_y + 1, z0 + 1, "minecraft:furnace")
        self.set_block(x1 - 1, floor_y + 1, z0 + 2, "minecraft:bookshelf")
        self.set_block(x1 - 1, floor_y + 2, z0 + 2, "minecraft:bookshelf")
        # Connect hanging lanterns cleanly to the ceiling rafters (`floor_y + 5`)
        self.set_block(x0 + 1, floor_y + 4, cz, "minecraft:oak_fence")
        self.set_block(x0 + 1, floor_y + 3, cz, "minecraft:oak_fence")
        self.set_block(x0 + 1, floor_y + 2, cz, "minecraft:lantern[hanging=true]")
        self.set_block(x1 - 1, floor_y + 4, z0 + 2, "minecraft:oak_fence")
        self.set_block(x1 - 1, floor_y + 3, z0 + 2, "minecraft:oak_fence")
        self.set_block(x1 - 1, floor_y + 2, z0 + 2, "minecraft:lantern[hanging=true]")

    def stamp_ruined_watchtower_arch(
        self,
        cx: int,
        floor_y: int,
        cz: int,
    ) -> None:
        """Stamp a universal Medieval Stone-Brick Watchtower & Archway usable across fantasy/adventure biomes."""
        for dx in range(-4, 5):
            for dz in range(-4, 5):
                self.set_block(cx + dx, floor_y, cz + dz, "minecraft:mossy_stone_bricks" if (dx + dz) % 3 == 0 else "minecraft:stone_bricks")
        # Twin flanking stone towers (`dx = -4..-2` and `dx = 2..4`, `dz = -1..1`) + central arch (`y+4..y+6`)
        for side_x0, side_x1 in ((-4, -2), (2, 4)):
            for x in range(side_x0, side_x1 + 1):
                for z in (-1, 0, 1):
                    for dy in range(1, 8):
                        is_pil = (x in (side_x0, side_x1) and z in (-1, 1))
                        blk = "minecraft:spruce_log" if is_pil and dy <= 6 else ("minecraft:mossy_stone_bricks" if (x + dy + z) % 4 == 0 else "minecraft:stone_bricks")
                        self.set_block(cx + x, floor_y + dy, cz + z, blk)
            # Crenellations
            for x in (side_x0, side_x1):
                for z in (-1, 1):
                    self.set_block(cx + x, floor_y + 8, cz + z, "minecraft:stone_bricks")
        # Archway lintel + portcullis iron bars + grounded stone-brick lantern plinths on both approaches
        for x in range(-1, 2):
            self.set_block(cx + x, floor_y + 4, cz, "minecraft:iron_bars")
            self.set_block(cx + x, floor_y + 5, cz, "minecraft:stone_bricks")
            self.set_block(cx + x, floor_y + 6, cz, "minecraft:stone_bricks")
        for z_off in (-2, 2):
            self.set_block(cx - 2, floor_y + 1, cz + z_off, "minecraft:stone_brick_wall")
            self.set_block(cx - 2, floor_y + 2, cz + z_off, "minecraft:lantern")
            self.set_block(cx + 2, floor_y + 1, cz + z_off, "minecraft:stone_brick_wall")
            self.set_block(cx + 2, floor_y + 2, cz + z_off, "minecraft:lantern")

    def stamp_ruined_stone_sanctum(
        self,
        cx: int,
        floor_y: int,
        cz: int,
    ) -> None:
        """Stamp a 15x17 Ruined Stone-Brick Sanctum with buttressed clerestory arches, altar & roof skylights.

        Designed for Cycles volumetric Tyndall shafts slicing down through broken stone vault ribs onto
        a central stepped altar, flanked by grounded stone-brick lantern plinths.
        """
        x0, x1 = cx - 7, cx + 7
        z0, z1 = cz - 8, cz + 8

        # 1. Mixed ashlar / mossy / cracked stone-brick nave floor
        for x in range(x0, x1 + 1):
            for z in range(z0, z1 + 1):
                blk = (
                    "minecraft:chiseled_stone_bricks"
                    if (abs(x - cx) == 2 and (z - cz) % 3 == 0)
                    else ("minecraft:mossy_stone_bricks" if (x * 3 + z * 5) % 6 == 0 else (
                        "minecraft:cracked_stone_bricks" if (x * 7 + z * 2) % 9 == 0 else "minecraft:stone_bricks"
                    ))
                )
                self.set_block(x, floor_y, z, blk)

        # 2. Buttressed side nave walls (`7m` high) with tall 4m arched clerestory openings for angled shafts
        for z in range(z0, z1 + 1):
            is_pier = (z - z0) % 4 == 0
            for side_x in (x0, x1):
                for dy in range(1, 8):
                    if not is_pier and 2 <= dy <= 5:
                        continue
                    blk = "minecraft:mossy_stone_bricks" if (dy <= 2 and (z + side_x) % 2 == 0) else "minecraft:stone_bricks"
                    self.set_block(side_x, floor_y + dy, z, blk)
                    if is_pier and dy <= 6:
                        out_x = side_x - 1 if side_x == x0 else side_x + 1
                        self.set_block(out_x, floor_y + dy, z, "minecraft:stone_bricks")

        # 3. North monumental sanctuary wall (`z = z0`, +Y in VSDL? Wait: mc_-z -> VSDL +Y; back sanctuary at z0)
        for x in range(x0 + 1, x1):
            in_arch = abs(x - cx) <= 2
            for dy in range(1, 9):
                if in_arch and 1 <= dy <= 5:
                    continue
                if abs(x - cx) == 4 and 2 <= dy <= 5:
                    self.set_block(x, floor_y + dy, z0, "minecraft:iron_bars")
                    continue
                blk = "minecraft:mossy_stone_bricks" if (x + dy) % 5 == 0 else "minecraft:stone_bricks"
                self.set_block(x, floor_y + dy, z0, blk)

        # 4. Partial stone-brick vault ribs & stepped gable roof with deliberate overhead skylight breaches
        for step in range(4):
            ry = floor_y + 7 + step
            xl = x0 + step
            xr = x1 - step
            for z in range(z0, z1 + 1):
                # Deliberate roof skylight bays around `(cz - 3 .. cz + 2)` so sun/spot rays slice to altar!
                in_skylight = (cz - 3 <= z <= cz + 2) and step >= 1
                if in_skylight and (z - cz) % 3 != 0:
                    continue
                self.set_block(xl, ry, z, "minecraft:stone_bricks")
                self.set_block(xr, ry, z, "minecraft:stone_bricks")

        # 5. Stepped central Sanctum Altar & grounded wrought-iron lantern pedestals
        for dx in range(-2, 3):
            for dz in range(-2, 3):
                self.set_block(cx + dx, floor_y + 1, cz + dz - 2, "minecraft:stone_bricks")
        for dx in range(-1, 2):
            for dz in range(-1, 2):
                self.set_block(cx + dx, floor_y + 2, cz + dz - 2, "minecraft:chiseled_stone_bricks")
        for px, pz in ((cx - 4, cz - 4), (cx + 4, cz - 4), (cx - 4, cz + 2), (cx + 4, cz + 2)):
            self.set_block(px, floor_y + 1, pz, "minecraft:stone_brick_wall")
            self.set_block(px, floor_y + 2, pz, "minecraft:lantern")

    def stamp_missing_glitch_corruption(self, gx: int, gy: int, gz: int, radius: int = 2) -> None:
        """Stamp flickering purple-black missing-texture (`#F800F8`) flush vein + 1x1 exposed glitch core."""
        for dx in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                for dy in (-1, 0):
                    d = abs(dx) + abs(dy) + abs(dz)
                    if d <= 1:
                        self.set_block(gx + dx, gy + dy, gz + dz, "minecraft:missing_glitch")
                    elif d <= radius and (dx + dy + dz) % 2 == 0:
                        self.set_block(gx + dx, gy + dy, gz + dz, "minecraft:corrupted_dirt")
        # Single central exposed glitch block (`1x1`) instead of a 5x5 wall burying nearby characters
        self.set_block(gx, gy + 1, gz, "minecraft:missing_glitch")

    def export_as_registered_environment(
        self,
        asset_id: str,
        mood: str = "night_fog",
        palette_style: str = "lush",
        commercial_use: bool = True,
        version: str = "2.0.0",
        custom_anchors: Optional[Dict[str, Dict[str, Any]]] = None,
        project_root: Path = PROJECT_ROOT,
        prefer_mineways_cli: bool = True,
    ) -> "MinecraftImportResult":
        """Write `.mca` Anvil world to disk and compile into a registered Blender `.blend` environment."""
        from backend.world.minecraft_importer import MinecraftWorldImporter
        if not self.blocks:
            raise ValueError("ChunkWorldBuilder has no blocks to export")
        xs = [k[0] for k in self.blocks]
        ys = [k[1] for k in self.blocks]
        zs = [k[2] for k in self.blocks]
        bbox = (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))
        spawn = ((min(xs) + max(xs)) // 2, max(ys), (min(zs) + max(zs)) // 2)

        save_dir = project_root / "assets" / "environments" / "anvil_saves" / asset_id
        write_blocks_to_anvil_world(save_dir, self.blocks, level_name=asset_id, spawn_xyz=spawn)

        importer = MinecraftWorldImporter(project_root=project_root)
        return importer.import_world_save(
            world_dir=save_dir,
            asset_id=asset_id,
            bbox=bbox,
            mood=mood,
            prefer_mineways_cli=prefer_mineways_cli,
            build_blend=True,
            commercial_use=commercial_use,
            version=version,
            palette_style=palette_style,
            custom_anchors=custom_anchors,
        )
