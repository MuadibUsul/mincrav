"""Zero-Dependency Minecraft Java Edition Anvil (`.mca`) & NBT Region Reader (1.13–1.21+).

Reads standard Minecraft Java save folders (`<world>/region/r.X.Z.mca`):
- Parses binary Named Binary Tag (NBT) streams (`gzip` or `zlib` compressed).
- Unpacks 1.13–1.21+ palette-indexed `sections[].block_states.{palette, data}` 64-bit long arrays
  (handling both 1.16+ non-spanning bit-packing and legacy 1.13–1.15 spanning bit-packing).
- Maps `minecraft:<block>` IDs to VSDL `VoxelGrid` materials, auto-detects emissive blocks
  (`lantern`, `torch`, `glowstone`, `lava`, `campfire`) and door blocks (`*_door`), and produces
  a greedy-meshed `GreedyMeshResult` + semantic anchors ready for Blender `.blend` scene assembly.

Also includes `write_sample_anvil_world()` to generate a genuine binary `.mca` Minecraft save
for deterministic offline testing and one-click Studio demoing.
"""

from __future__ import annotations

import gzip
import io
import math
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from backend.world.block_uv_atlas import (
    TexturedVoxelMesh,
    build_textured_world_mesh,
    parse_block_state_spec,
)
from backend.world.voxel_generator import GreedyMeshResult, VoxelGrid

ARCHITECTURAL_POI_KEYWORDS = (
    "planks",
    "stairs",
    "slab",
    "stone_bricks",
    "mossy_stone_bricks",
    "quartz",
    "bricks",
    "lantern",
    "torch",
    "chest",
    "barrel",
    "crafting_table",
    "furnace",
    "bookshelf",
    "door",
    "glass",
    "fence",
    "iron_bars",
    "anvil",
    "bell",
)

# NBT Tag Type Constants
TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_DOUBLE = 6
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11
TAG_LONG_ARRAY = 12

AIR_BLOCKS = {
    "minecraft:air",
    "minecraft:cave_air",
    "minecraft:void_air",
    "minecraft:structure_void",
    "minecraft:light",
}

EMISSIVE_MC_BLOCKS = {
    "minecraft:lantern",
    "minecraft:soul_lantern",
    "minecraft:torch",
    "minecraft:wall_torch",
    "minecraft:soul_torch",
    "minecraft:glowstone",
    "minecraft:sea_lantern",
    "minecraft:shroomlight",
    "minecraft:lava",
    "minecraft:campfire",
    "minecraft:soul_campfire",
    "minecraft:redstone_lamp",
    "minecraft:ochre_froglight",
    "minecraft:verdant_froglight",
    "minecraft:pearlescent_froglight",
}


def map_mc_block_to_material(block_name: str) -> str:
    b = block_name.lower().replace("minecraft:", "")
    if any(k in b for k in ("crimson", "red_wool", "red_terracotta", "mangrove_door", "nether_wart")):
        return "crimson"
    if any(k in b for k in ("lantern", "torch", "glowstone", "shroomlight", "campfire", "lava")):
        return "glow_amber"
    if any(k in b for k in ("soul_lantern", "soul_torch", "sea_lantern", "diamond", "ice")):
        return "glow_cyan"
    if any(k in b for k in ("spruce", "dark_oak", "log", "bark", "barrel")):
        return "dark_timber"
    if any(k in b for k in ("plank", "oak", "birch", "wood", "fence", "stairs", "slab", "bookshelf", "chest")):
        return "oak_plank"
    if "moss" in b:
        return "moss_stone"
    if any(k in b for k in ("grass_block", "grass", "dirt", "podzol")):
        return "grass"
    if "leaves" in b or "vine" in b:
        return "pine_leaf" if "spruce" in b else "oak_leaf"
    if "snow" in b or "quartz" in b or "calcite" in b:
        return "snow"
    if "cobble" in b or " gravel" in b or "andesite" in b:
        return "cobble"
    if "brick" in b and "stone" not in b and "deepslate" not in b:
        return "brick_red"
    if "obsidian" in b or "deepslate" in b or "blackstone" in b:
        return "obsidian"
    if "gold" in b or "bell" in b or "brass" in b:
        return "brass"
    if "iron" in b or "anvil" in b or "chain" in b:
        return "iron"
    if "water" in b:
        return "cloth_blue"
    return "stone_brick"


# ==============================================================================
# Pure-Python Minimal NBT Decoder & Encoder
# ==============================================================================
def _read_utf8(buf: BinaryIO) -> str:
    (length,) = struct.unpack(">H", buf.read(2))
    return buf.read(length).decode("utf-8", errors="replace")


def _read_payload(buf: BinaryIO, tag_type: int) -> Any:
    if tag_type == TAG_BYTE:
        return struct.unpack(">b", buf.read(1))[0]
    if tag_type == TAG_SHORT:
        return struct.unpack(">h", buf.read(2))[0]
    if tag_type == TAG_INT:
        return struct.unpack(">i", buf.read(4))[0]
    if tag_type == TAG_LONG:
        return struct.unpack(">q", buf.read(8))[0]
    if tag_type == TAG_FLOAT:
        return struct.unpack(">f", buf.read(4))[0]
    if tag_type == TAG_DOUBLE:
        return struct.unpack(">d", buf.read(8))[0]
    if tag_type == TAG_BYTE_ARRAY:
        (n,) = struct.unpack(">i", buf.read(4))
        return list(struct.unpack(f">{n}b", buf.read(n)))
    if tag_type == TAG_STRING:
        return _read_utf8(buf)
    if tag_type == TAG_LIST:
        elem_type = struct.unpack(">b", buf.read(1))[0]
        (n,) = struct.unpack(">i", buf.read(4))
        return [_read_payload(buf, elem_type) for _ in range(max(0, n))]
    if tag_type == TAG_COMPOUND:
        out: Dict[str, Any] = {}
        while True:
            raw_t = buf.read(1)
            if not raw_t:
                break
            t = struct.unpack(">b", raw_t)[0]
            if t == TAG_END:
                break
            name = _read_utf8(buf)
            out[name] = _read_payload(buf, t)
        return out
    if tag_type == TAG_INT_ARRAY:
        (n,) = struct.unpack(">i", buf.read(4))
        return list(struct.unpack(f">{n}i", buf.read(4 * n)))
    if tag_type == TAG_LONG_ARRAY:
        (n,) = struct.unpack(">i", buf.read(4))
        # Read as unsigned 64-bit integers for clean bit-shifting
        return list(struct.unpack(f">{n}Q", buf.read(8 * n)))
    raise ValueError(f"Unsupported NBT tag type: {tag_type}")


def decode_nbt_bytes(raw: bytes) -> Dict[str, Any]:
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    buf = io.BytesIO(raw)
    root_type = struct.unpack(">b", buf.read(1))[0]
    if root_type != TAG_COMPOUND:
        raise ValueError(f"Expected root TAG_COMPOUND (10), got {root_type}")
    _ = _read_utf8(buf)
    return _read_payload(buf, TAG_COMPOUND)


@dataclass
class AnvilExtractSummary:
    world_dir: str
    bbox_mc: Tuple[int, int, int, int, int, int]
    non_air_blocks: int
    emissive_lights: List[Tuple[float, float, float, str]] = field(default_factory=list)
    door_positions: List[Tuple[float, float, float, str]] = field(default_factory=list)
    mesh: Optional[GreedyMeshResult] = None
    textured_mesh: Optional[TexturedVoxelMesh] = None
    walkable_z_shift_m: float = 0.0


def read_level_spawn(world_dir: Path) -> Tuple[int, int, int]:
    """Read `(SpawnX, SpawnY, SpawnZ)` from `level.dat` if present, defaulting to `(0, 64, 0)`."""
    lvl = (world_dir / "level.dat") if world_dir.is_dir() else world_dir
    if not lvl.is_file():
        return (0, 64, 0)
    try:
        nbt = decode_nbt_bytes(lvl.read_bytes())
        data = nbt.get("Data") if isinstance(nbt.get("Data"), dict) else nbt
        sx = int(data.get("SpawnX", 0))
        sy = int(data.get("SpawnY", 64))
        sz = int(data.get("SpawnZ", 0))
        return (sx, sy, sz)
    except Exception:
        return (0, 64, 0)


def scan_architectural_poi_bbox(
    world_dir: Path,
    radius_blocks: int = 24,
    max_regions: int = 8,
) -> Tuple[int, int, int, int, int, int]:
    """Architectural Coordinate Radar: locate highest-density man-made build cluster in `region/*.mca`."""
    world_dir = world_dir.resolve()
    reg_dir = world_dir / "region"
    sx, sy, sz = read_level_spawn(world_dir)
    if not reg_dir.is_dir():
        return (sx - radius_blocks, max(-64, sy - 8), sz - radius_blocks, sx + radius_blocks, sy + 24, sz + radius_blocks)

    reader = MinecraftAnvilReader(world_dir)
    best_score = -1
    best_center = (sx, sy, sz)

    mca_files = sorted(reg_dir.glob("r.*.*.mca"))[:max_regions]
    for mca in mca_files:
        parts = mca.stem.split(".")
        if len(parts) != 3:
            continue
        try:
            rx, rz = int(parts[1]), int(parts[2])
        except ValueError:
            continue
        raw_hdr = mca.read_bytes()[:4096]
        for slot in range(1024):
            off = slot * 4
            if off + 4 > len(raw_hdr) or raw_hdr[off + 3] == 0:
                continue
            off_sec = (raw_hdr[off] << 16) | (raw_hdr[off + 1] << 8) | raw_hdr[off + 2]
            if off_sec == 0:
                continue
            cx = (rx << 5) + (slot & 31)
            cz = (rz << 5) + (slot >> 5)
            chunk = reader._read_chunk_nbt(cx, cz)
            if not chunk:
                continue
            sections = chunk.get("sections") or chunk.get("Level", {}).get("Sections") or []
            chunk_score = 0
            peak_y = sy
            for sec in sections:
                bs = sec.get("block_states") or {}
                pal = bs.get("palette") or sec.get("Palette") or []
                sec_hits = 0
                for p_entry in pal:
                    bname = str(p_entry.get("Name", "")).lower()
                    if any(kw in bname for kw in ARCHITECTURAL_POI_KEYWORDS):
                        sec_hits += 5
                    elif bname not in AIR_BLOCKS and "stone" not in bname and "dirt" not in bname and "deepslate" not in bname:
                        sec_hits += 1
                if sec_hits > 0:
                    chunk_score += sec_hits
                    peak_y = int(sec.get("Y", 4)) * 16 + 4
            if chunk_score > best_score:
                best_score = chunk_score
                best_center = (cx * 16 + 8, peak_y, cz * 16 + 8)

    bx, by, bz = best_center
    r = max(8, int(radius_blocks))
    return (bx - r, max(-64, by - 12), bz - r, bx + r - 1, min(319, by + 26), bz + r - 1)


def compute_walkable_ground_z_shift(
    blocks_zup: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]],
    ground_z: bool = True,
) -> float:
    """Compute vertical shift (m) so the dominant walkable surface sits at `Z = 0.0m` even with underground strata!

    Scans every `(gx, gy)` column for the highest solid walkable block with `>= 2` air blocks above
    (excluding foliage/torches/stairs) and returns the modal top surface Z offset relative to `min_z`.
    """
    if not blocks_zup:
        return 0.0
    non_floor_kw = ("leaves", "air", "torch", "lantern", "grass_plant", "short_grass", "poppy", "dandelion", "dead_bush", "door", "fence", "glass_pane", "iron_bars")
    floor_pref = ("grass_block", "podzol", "dirt_path", "stone_bricks", "mossy_stone_bricks", "cobblestone", "oak_planks", "spruce_planks", "sand", "deepslate_tiles")
    min_z = min(k[2] for k in blocks_zup)
    by_col: Dict[Tuple[int, int], List[Tuple[int, str]]] = {}
    for (gx, gy, gz), (bname, _pr) in blocks_zup.items():
        by_col.setdefault((gx, gy), []).append((gz, bname))

    hist: Dict[int, float] = {}
    for (_gx, _gy), col in by_col.items():
        occ = {z for z, _ in col}
        for gz, bname in sorted(col, reverse=True):
            low = bname.lower()
            if any(k in low for k in non_floor_kw):
                continue
            if (gz + 1) not in occ and (gz + 2) not in occ:
                weight = 3.0 if any(fp in low for fp in floor_pref) else 1.0
                hist[gz + 1] = hist.get(gz + 1, 0.0) + weight
                break

    if not hist:
        return 0.0
    walk_top = max(hist.items(), key=lambda kv: (kv[1], kv[0]))[0]
    base_z = min_z if ground_z else 0
    return -float(walk_top - base_z)


def _unpack_section_indices(palette_len: int, data_longs: List[int], data_version: int = 3465) -> List[int]:
    if palette_len <= 1 or not data_longs:
        return [0] * 4096
    bits = max(4, (palette_len - 1).bit_length())
    mask = (1 << bits) - 1
    indices: List[int] = []

    # Minecraft 1.16+ (DataVersion >= 2529): entries never span across two 64-bit longs
    per_long = 64 // bits
    expected_non_spanning_len = math.ceil(4096 / per_long)
    if data_version >= 2529 or len(data_longs) == expected_non_spanning_len:
        for word in data_longs:
            for slot in range(per_long):
                if len(indices) >= 4096:
                    break
                indices.append((word >> (slot * bits)) & mask)
        while len(indices) < 4096:
            indices.append(0)
        return indices[:4096]

    # Legacy 1.13–1.15 spanning bit-stream
    for i in range(4096):
        bit_index = i * bits
        start_long = bit_index // 64
        start_offset = bit_index % 64
        if start_long >= len(data_longs):
            indices.append(0)
            continue
        val = (data_longs[start_long] >> start_offset) & mask
        if start_offset + bits > 64 and start_long + 1 < len(data_longs):
            rem = 64 - start_offset
            val |= (data_longs[start_long + 1] << rem) & mask
        indices.append(val)
    return indices


class MinecraftAnvilReader:
    """Extracts a 3D bounding box `(x1, y1, z1) .. (x2, y2, z2)` from a Minecraft Java save directory."""

    def __init__(self, world_dir: Path) -> None:
        self.world_dir = world_dir.resolve()
        self.region_dir = self.world_dir / "region"
        if not self.region_dir.is_dir():
            raise FileNotFoundError(f"Minecraft region directory not found: {self.region_dir}")

    def _read_chunk_nbt(self, cx: int, cz: int) -> Optional[Dict[str, Any]]:
        rx, rz = cx >> 5, cz >> 5
        mca_path = self.region_dir / f"r.{rx}.{rz}.mca"
        if not mca_path.is_file():
            return None
        header_idx = ((cx & 31) + (cz & 31) * 32) * 4
        with mca_path.open("rb") as f:
            f.seek(header_idx)
            loc_bytes = f.read(4)
            if len(loc_bytes) < 4:
                return None
            offset_sectors = (loc_bytes[0] << 16) | (loc_bytes[1] << 8) | loc_bytes[2]
            sector_count = loc_bytes[3]
            if offset_sectors == 0 or sector_count == 0:
                return None
            f.seek(offset_sectors * 4096)
            (byte_len,) = struct.unpack(">I", f.read(4))
            comp_type = struct.unpack(">B", f.read(1))[0]
            payload = f.read(max(0, byte_len - 1))

        if comp_type == 1:
            raw_nbt = gzip.decompress(payload)
        elif comp_type == 2:
            raw_nbt = zlib.decompress(payload)
        elif comp_type == 3:
            raw_nbt = payload
        else:
            return None
        return decode_nbt_bytes(raw_nbt)

    def extract_region_to_mesh(
        self,
        bbox: Tuple[int, int, int, int, int, int],
        block_scale_m: float = 1.0,
    ) -> AnvilExtractSummary:
        x1, y1, z1, x2, y2, z2 = bbox
        min_x, max_x = min(x1, x2), max(x1, x2)
        min_y, max_y = min(y1, y2), max(y1, y2)
        min_z, max_z = min(z1, z2), max(z1, z2)

        grid = VoxelGrid(voxel_size_m=block_scale_m)
        blocks_zup: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]] = {}
        raw_emissives: List[Tuple[int, int, int, str]] = []
        raw_doors: List[Tuple[int, int, int, str]] = []

        cx_min, cx_max = min_x >> 4, max_x >> 4
        cz_min, cz_max = min_z >> 4, max_z >> 4

        for cx in range(cx_min, cx_max + 1):
            for cz in range(cz_min, cz_max + 1):
                chunk = self._read_chunk_nbt(cx, cz)
                if not chunk:
                    continue
                data_ver = int(chunk.get("DataVersion", 3465))
                sections = chunk.get("sections") or chunk.get("Level", {}).get("Sections") or []
                for sec in sections:
                    sec_y = int(sec.get("Y", 0))
                    base_y = sec_y * 16
                    if base_y + 15 < min_y or base_y > max_y:
                        continue

                    bs = sec.get("block_states")
                    if bs:
                        palette = bs.get("palette", [])
                        data_longs = bs.get("data", [])
                    else:
                        palette = sec.get("Palette", [])
                        data_longs = sec.get("BlockStates", [])
                    if not palette:
                        continue

                    idxs = _unpack_section_indices(len(palette), data_longs, data_ver)
                    for local_y in range(16):
                        wy = base_y + local_y
                        if wy < min_y or wy > max_y:
                            continue
                        for local_z in range(16):
                            wz = cz * 16 + local_z
                            if wz < min_z or wz > max_z:
                                continue
                            for local_x in range(16):
                                wx = cx * 16 + local_x
                                if wx < min_x or wx > max_x:
                                    continue
                                flat_i = (local_y << 8) | (local_z << 4) | local_x
                                pal_entry = palette[idxs[flat_i]] if idxs[flat_i] < len(palette) else palette[0]
                                bname = str(pal_entry.get("Name", "minecraft:air"))
                                if bname in AIR_BLOCKS:
                                    continue
                                raw_props = pal_entry.get("Properties") or {}
                                clean_props = {str(k).lower(): str(v).lower() for k, v in raw_props.items()}
                                # Convert MC (X=East, Y=Up, Z=South) -> VSDL grid (X=Right, Y=-Z=Forward, Z=Y=Up)
                                gx, gy, gz = wx, -wz, wy
                                grid.set(gx, gy, gz, map_mc_block_to_material(bname))
                                blocks_zup[(gx, gy, gz)] = (bname, clean_props)
                                if bname in EMISSIVE_MC_BLOCKS:
                                    raw_emissives.append((gx, gy, gz, bname))
                                if bname.endswith("_door"):
                                    if clean_props.get("half", "lower") == "lower":
                                        raw_doors.append((gx, gy, gz, bname))

        if grid.count == 0:
            raise ValueError(f"No non-air blocks found in {self.world_dir} within bbox {bbox}")

        (gmin_x, gmin_y, gmin_z), (gmax_x, gmax_y, _) = grid.bounds_grid()
        off_x = -((gmin_x + gmax_x + 1) * 0.5) * block_scale_m
        off_y = -((gmin_y + gmax_y + 1) * 0.5) * block_scale_m
        off_z = -gmin_z * block_scale_m

        emissives_m = [
            (
                round((gx + 0.5) * block_scale_m + off_x, 4),
                round((gy + 0.5) * block_scale_m + off_y, 4),
                round((gz + 0.5) * block_scale_m + off_z, 4),
                bname,
            )
            for gx, gy, gz, bname in raw_emissives[:32]
        ]
        doors_m = [
            (
                round(gx * block_scale_m + off_x, 4),
                round(gy * block_scale_m + off_y, 4),
                round(gz * block_scale_m + off_z, 4),
                bname,
            )
            for gx, gy, gz, bname in raw_doors[:8]
        ]

        grid.add_anchor("stand_point", (0.0, -2.5 * block_scale_m, 0.0), forward=[0.0, 1.0, 0.0])
        if doors_m:
            dx, dy, dz, _ = doors_m[0]
            grid.add_anchor("front_door", (dx, round(dy - 1.0, 4), dz), forward=[0.0, 1.0, 0.0])
            grid.add_anchor(
                "door_handle",
                (round(dx + 0.35, 4), round(dy - 0.1, 4), round(dz + 1.0, 4)),
                hinge_object="prop_front_door",
                light_object="Door_RedGlow_Light",
            )

        mesh = grid.greedy_mesh(center_xy=True, ground_z=True)
        tex_mesh = build_textured_world_mesh(blocks_zup, block_scale_m=block_scale_m, center_xy=True, ground_z=True)
        tex_mesh.anchors = dict(mesh.anchors)
        z_shift = compute_walkable_ground_z_shift(blocks_zup, ground_z=True) * block_scale_m
        return AnvilExtractSummary(
            world_dir=str(self.world_dir),
            bbox_mc=bbox,
            non_air_blocks=grid.count,
            emissive_lights=emissives_m,
            door_positions=doors_m,
            mesh=mesh,
            textured_mesh=tex_mesh,
            walkable_z_shift_m=z_shift,
        )


# ==============================================================================
# Minimal Binary NBT & `.mca` Writer (Generates genuine sample Minecraft save)
# ==============================================================================
def _pack_utf8(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack(">H", len(b)) + b


def _pack_tag(tag_type: int, name: str, payload: bytes) -> bytes:
    return struct.pack(">b", tag_type) + _pack_utf8(name) + payload


def write_sample_anvil_world(target_world_dir: Path) -> Path:
    """Create a genuine Minecraft 1.20.4 Anvil save (`level.dat` + `region/r.0.0.mca`) inside `examples/`."""
    target_world_dir = target_world_dir.resolve()
    reg_dir = target_world_dir / "region"
    reg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write valid gzipped `level.dat` (with Anvil `version=19133` + `Version` compound for Mineways compatibility!)
    ver_compound = (
        _pack_tag(TAG_INT, "Id", struct.pack(">i", 3700))
        + _pack_tag(TAG_STRING, "Name", _pack_utf8("1.20.4"))
        + struct.pack(">b", TAG_END)
    )
    data_compound = (
        _pack_tag(TAG_STRING, "LevelName", _pack_utf8("VAS Sample Village Outpost"))
        + _pack_tag(TAG_INT, "version", struct.pack(">i", 19133))
        + _pack_tag(TAG_INT, "DataVersion", struct.pack(">i", 3700))
        + _pack_tag(TAG_COMPOUND, "Version", ver_compound)
        + _pack_tag(TAG_INT, "SpawnX", struct.pack(">i", 8))
        + _pack_tag(TAG_INT, "SpawnY", struct.pack(">i", 65))
        + _pack_tag(TAG_INT, "SpawnZ", struct.pack(">i", 8))
        + struct.pack(">b", TAG_END)
    )
    level_root = _pack_tag(TAG_COMPOUND, "", _pack_tag(TAG_COMPOUND, "Data", data_compound) + struct.pack(">b", TAG_END))
    (target_world_dir / "level.dat").write_bytes(gzip.compress(level_root))

    # 2. Build chunk (0, 0), section Y=4 (world Y = 64..79): stone plaza, timber watch-hut, lantern, crimson door, oak tree
    palette_names = [
        ("minecraft:air", {}),
        ("minecraft:grass_block", {}),
        ("minecraft:cobblestone", {}),
        ("minecraft:oak_planks", {}),
        ("minecraft:spruce_log", {}),
        ("minecraft:crimson_door", {"half": "lower"}),
        ("minecraft:lantern", {}),
        ("minecraft:oak_leaves", {}),
    ]
    blocks = [0] * 4096

    def set_b(lx: int, ly: int, lz: int, pidx: int) -> None:
        if 0 <= lx < 16 and 0 <= ly < 16 and 0 <= lz < 16:
            blocks[(ly << 8) | (lz << 4) | lx] = pidx

    # Ground (y=0 -> world Y=64) + cobble path
    for x in range(16):
        for z in range(16):
            set_b(x, 0, z, 1)
    for z in range(6, 15):
        for x in range(7, 10):
            set_b(x, 0, z, 2)

    # Watch-hut walls (x=5..11, z=3..7, y=1..4)
    for x in range(5, 12):
        for z in range(3, 8):
            for y in range(1, 5):
                if x in (5, 11) or z in (3, 7):
                    set_b(x, y, z, 3)
    # Corner logs + pitched roof
    for cx, cz in ((5, 3), (11, 3), (5, 7), (11, 7)):
        for y in range(1, 5):
            set_b(cx, y, cz, 4)
    for x in range(4, 13):
        for z in range(2, 9):
            set_b(x, 5, z, 4)
    for x in range(6, 11):
        for z in range(3, 8):
            set_b(x, 6, z, 4)

    # Doorway at front south wall (x=8, z=7) + glowing lantern at (6, 3, 8)
    set_b(8, 1, 7, 5)  # minecraft:crimson_door (lower)
    set_b(8, 2, 7, 0)
    set_b(6, 3, 8, 6)  # minecraft:lantern

    # Oak tree at (2, *, 11)
    for y in range(1, 5):
        set_b(2, y, 11, 4)
    for x in range(1, 4):
        for z in range(10, 13):
            set_b(x, 5, z, 7)
    set_b(2, 6, 11, 7)

    # Pack 4096 4-bit indices into 256 64-bit unsigned longs (16 blocks per long)
    longs: List[int] = []
    for i in range(0, 4096, 16):
        w = 0
        for slot in range(16):
            w |= (blocks[i + slot] & 0xF) << (slot * 4)
        longs.append(w)

    pal_items_bin = b""
    for name, props in palette_names:
        item = _pack_tag(TAG_STRING, "Name", _pack_utf8(name))
        if props:
            p_bin = b"".join(_pack_tag(TAG_STRING, k, _pack_utf8(v)) for k, v in props.items()) + struct.pack(">b", TAG_END)
            item += _pack_tag(TAG_COMPOUND, "Properties", p_bin)
        pal_items_bin += item + struct.pack(">b", TAG_END)

    pal_list_payload = struct.pack(">bi", TAG_COMPOUND, len(palette_names)) + pal_items_bin
    data_array_payload = struct.pack(">i", len(longs)) + struct.pack(f">{len(longs)}Q", *longs)
    bs_compound = (
        _pack_tag(TAG_LIST, "palette", pal_list_payload)
        + _pack_tag(TAG_LONG_ARRAY, "data", data_array_payload)
        + struct.pack(">b", TAG_END)
    )
    sec_compound = (
        _pack_tag(TAG_BYTE, "Y", struct.pack(">b", 4))
        + _pack_tag(TAG_COMPOUND, "block_states", bs_compound)
        + struct.pack(">b", TAG_END)
    )
    sections_list = struct.pack(">bi", TAG_COMPOUND, 1) + sec_compound
    chunk_nbt = _pack_tag(
        TAG_COMPOUND,
        "",
        _pack_tag(TAG_INT, "DataVersion", struct.pack(">i", 3700))
        + _pack_tag(TAG_INT, "xPos", struct.pack(">i", 0))
        + _pack_tag(TAG_INT, "zPos", struct.pack(">i", 0))
        + _pack_tag(TAG_LIST, "sections", sections_list)
        + struct.pack(">b", TAG_END),
    )

    compressed = zlib.compress(chunk_nbt)
    chunk_record = struct.pack(">IB", len(compressed) + 1, 2) + compressed
    sector_count = max(1, math.ceil(len(chunk_record) / 4096))
    padded_chunk = chunk_record.ljust(sector_count * 4096, b"\x00")

    # Header: 4096 bytes locations + 4096 bytes timestamps; chunk (0,0) at sector offset 2
    loc_header = bytearray(4096)
    loc_header[0:4] = bytes([0, 0, 2, sector_count])
    ts_header = bytearray(4096)

    mca_file = reg_dir / "r.0.0.mca"
    mca_file.write_bytes(bytes(loc_header) + bytes(ts_header) + padded_chunk)
    return target_world_dir


def write_blocks_to_anvil_world(
    target_world_dir: Path,
    blocks_mc_xyz: Dict[Tuple[int, int, int], str | Tuple[str, Dict[str, str]]],
    level_name: str = "MC-AutoStudio Multi-Chunk Set",
    spawn_xyz: Tuple[int, int, int] = (0, 68, 0),
) -> Path:
    """Write an arbitrary multi-chunk Minecraft 1.20.4 Anvil world (`level.dat` + `region/r.X.Z.mca`)!

    Supports unlimited block palette entries per 16x16x16 section with full BlockState `Properties`
    (`facing`, `half`, `type`), compatible with both `MinecraftAnvilReader` and portable `Mineways.exe`.
    """
    target_world_dir = target_world_dir.resolve()
    reg_dir = target_world_dir / "region"
    reg_dir.mkdir(parents=True, exist_ok=True)

    sx, sy, sz = spawn_xyz
    ver_compound = (
        _pack_tag(TAG_INT, "Id", struct.pack(">i", 3700))
        + _pack_tag(TAG_STRING, "Name", _pack_utf8("1.20.4"))
        + struct.pack(">b", TAG_END)
    )
    data_compound = (
        _pack_tag(TAG_STRING, "LevelName", _pack_utf8(level_name))
        + _pack_tag(TAG_INT, "version", struct.pack(">i", 19133))
        + _pack_tag(TAG_INT, "DataVersion", struct.pack(">i", 3700))
        + _pack_tag(TAG_COMPOUND, "Version", ver_compound)
        + _pack_tag(TAG_INT, "SpawnX", struct.pack(">i", int(sx)))
        + _pack_tag(TAG_INT, "SpawnY", struct.pack(">i", int(sy)))
        + _pack_tag(TAG_INT, "SpawnZ", struct.pack(">i", int(sz)))
        + struct.pack(">b", TAG_END)
    )
    level_root = _pack_tag(TAG_COMPOUND, "", _pack_tag(TAG_COMPOUND, "Data", data_compound) + struct.pack(">b", TAG_END))
    (target_world_dir / "level.dat").write_bytes(gzip.compress(level_root))

    # Partition blocks by `(rx, rz) -> (cx, cz) -> sec_y -> [(lx, ly, lz, name, props)]`
    by_region: Dict[Tuple[int, int], Dict[Tuple[int, int], Dict[int, List[Tuple[int, int, int, str, Dict[str, str]]]]]] = {}
    for (wx, wy, wz), spec in blocks_mc_xyz.items():
        if isinstance(spec, tuple):
            bname, props = spec[0], dict(spec[1])
        else:
            bname, props = parse_block_state_spec(str(spec))
        if bname in AIR_BLOCKS:
            continue
        cx, cz = wx >> 4, wz >> 4
        sec_y = wy >> 4
        if not (-4 <= sec_y <= 19):
            continue
        rx, rz = cx >> 5, cz >> 5
        lx, ly, lz = wx & 15, wy & 15, wz & 15
        by_region.setdefault((rx, rz), {}).setdefault((cx, cz), {}).setdefault(sec_y, []).append((lx, ly, lz, bname, props))

    for (rx, rz), chunks_map in by_region.items():
        loc_header = bytearray(4096)
        ts_header = bytearray(4096)
        body = bytearray()
        cur_sector = 2

        for (cx, cz), secs_map in sorted(chunks_map.items()):
            sec_blobs: List[bytes] = []
            for sec_y in sorted(secs_map.keys()):
                palette_list: List[Tuple[str, Dict[str, str]]] = [("minecraft:air", {})]
                pal_lookup: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], int] = {("minecraft:air", ()): 0}
                indices = [0] * 4096

                for lx, ly, lz, bname, props in secs_map[sec_y]:
                    key = (bname, tuple(sorted(props.items())))
                    pidx = pal_lookup.get(key)
                    if pidx is None:
                        pidx = len(palette_list)
                        pal_lookup[key] = pidx
                        palette_list.append((bname, props))
                    indices[(ly << 8) | (lz << 4) | lx] = pidx

                bits = max(4, (len(palette_list) - 1).bit_length())
                per_long = 64 // bits
                longs: List[int] = []
                for i in range(0, 4096, per_long):
                    w = 0
                    for slot in range(per_long):
                        if i + slot < 4096:
                            w |= (indices[i + slot] & ((1 << bits) - 1)) << (slot * bits)
                    longs.append(w)

                pal_bin = b""
                for p_name, p_props in palette_list:
                    entry = _pack_tag(TAG_STRING, "Name", _pack_utf8(p_name))
                    if p_props:
                        pr_bin = b"".join(_pack_tag(TAG_STRING, k, _pack_utf8(v)) for k, v in sorted(p_props.items())) + struct.pack(">b", TAG_END)
                        entry += _pack_tag(TAG_COMPOUND, "Properties", pr_bin)
                    pal_bin += entry + struct.pack(">b", TAG_END)

                bs_comp = (
                    _pack_tag(TAG_LIST, "palette", struct.pack(">bi", TAG_COMPOUND, len(palette_list)) + pal_bin)
                    + _pack_tag(TAG_LONG_ARRAY, "data", struct.pack(">i", len(longs)) + struct.pack(f">{len(longs)}Q", *longs))
                    + struct.pack(">b", TAG_END)
                )
                sec_comp = (
                    _pack_tag(TAG_BYTE, "Y", struct.pack(">b", sec_y))
                    + _pack_tag(TAG_COMPOUND, "block_states", bs_comp)
                    + struct.pack(">b", TAG_END)
                )
                sec_blobs.append(sec_comp)

            sections_payload = struct.pack(">bi", TAG_COMPOUND, len(sec_blobs)) + b"".join(sec_blobs)
            chunk_nbt = _pack_tag(
                TAG_COMPOUND,
                "",
                _pack_tag(TAG_INT, "DataVersion", struct.pack(">i", 3700))
                + _pack_tag(TAG_STRING, "Status", _pack_utf8("minecraft:full"))
                + _pack_tag(TAG_INT, "xPos", struct.pack(">i", cx))
                + _pack_tag(TAG_INT, "zPos", struct.pack(">i", cz))
                + _pack_tag(TAG_LIST, "sections", sections_payload)
                + struct.pack(">b", TAG_END),
            )
            comp_bytes = zlib.compress(chunk_nbt)
            rec = struct.pack(">IB", len(comp_bytes) + 1, 2) + comp_bytes
            sec_cnt = max(1, math.ceil(len(rec) / 4096))
            padded = rec.ljust(sec_cnt * 4096, b"\x00")

            hdr_slot = ((cx & 31) + (cz & 31) * 32) * 4
            loc_header[hdr_slot : hdr_slot + 4] = bytes([(cur_sector >> 16) & 0xFF, (cur_sector >> 8) & 0xFF, cur_sector & 0xFF, min(255, sec_cnt)])
            body.extend(padded)
            cur_sector += sec_cnt

        (reg_dir / f"r.{rx}.{rz}.mca").write_bytes(bytes(loc_header) + bytes(ts_header) + bytes(body))

    return target_world_dir
