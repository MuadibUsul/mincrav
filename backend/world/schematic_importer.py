"""Universal Open Minecraft Schematic, Litematica & Structure Importer (`.schem`, `.schematic`, `.litematic`, `.nbt`).

Upgraded with:
1. Full `.litematic` (Litematica 64-bit spanning bit-stream + multi-region) support!
2. Complete BlockState preservation (`facing`, `half`, `type` for stairs, slabs, doors, fences, torches).
3. Crisp `1m = 16px` 6-Face Standard Block UV Atlas + Shaped Non-Cube Geometry (`block_uv_atlas.py`)
   AND optional `.blend` compilation with Modrinth Resource Pack overrides!
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.config import PROJECT_ROOT, load_config
from backend.world.anvil_reader import (
    AIR_BLOCKS,
    EMISSIVE_MC_BLOCKS,
    TAG_BYTE_ARRAY,
    TAG_COMPOUND,
    TAG_END,
    TAG_INT,
    TAG_LIST,
    TAG_SHORT,
    TAG_STRING,
    decode_nbt_bytes,
    map_mc_block_to_material,
    write_blocks_to_anvil_world,
)
from backend.world.block_uv_atlas import (
    TexturedVoxelMesh,
    build_mc_block_atlas,
    build_textured_world_mesh,
    parse_block_state_spec,
)
from backend.world.voxel_generator import GreedyMeshResult, VoxelGrid

MAX_SCHEMATIC_BLOCKS = 768_000


@dataclass
class SchematicExtractSummary:
    source_path: str
    format_detected: str  # "sponge_schem" | "litematic" | "vanilla_structure_nbt" | "mcedit_legacy"
    dimensions_xzy: Tuple[int, int, int]
    non_air_blocks: int
    emissive_lights: List[Tuple[float, float, float, str]] = field(default_factory=list)
    door_positions: List[Tuple[float, float, float, str]] = field(default_factory=list)
    mesh: Optional[GreedyMeshResult] = None
    textured_mesh: Optional[TexturedVoxelMesh] = None
    blocks_mc: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]] = field(default_factory=dict)


def _decode_varint_stream(raw_bytes: List[int] | bytes, expected_count: int) -> List[int]:
    b_data = bytes(b & 0xFF for b in raw_bytes) if isinstance(raw_bytes, list) else raw_bytes
    out: List[int] = []
    idx = 0
    n = len(b_data)
    while idx < n and len(out) < expected_count:
        val = 0
        shift = 0
        while idx < n:
            byte = b_data[idx]
            idx += 1
            val |= (byte & 0x7F) << shift
            if (byte & 0x80) == 0:
                break
            shift += 7
        out.append(val)
    while len(out) < expected_count:
        out.append(0)
    return out


def _unpack_litematic_bitstream(palette_len: int, data_longs: List[int], total_blocks: int) -> List[int]:
    """Unpack Litematica tightly-packed spanning 64-bit unsigned integer stream (`bits = max(2, ceil(log2(P)))`)."""
    if palette_len <= 1 or not data_longs:
        return [0] * total_blocks
    bits = max(2, (palette_len - 1).bit_length())
    mask = (1 << bits) - 1
    u_longs = [w & 0xFFFFFFFFFFFFFFFF for w in data_longs]
    out: List[int] = []
    n_longs = len(u_longs)
    for i in range(total_blocks):
        bit_idx = i * bits
        l_idx = bit_idx >> 6
        off = bit_idx & 63
        if l_idx >= n_longs:
            out.append(0)
            continue
        val = (u_longs[l_idx] >> off) & mask
        if off + bits > 64 and l_idx + 1 < n_longs:
            val |= (u_longs[l_idx + 1] << (64 - off)) & mask
        out.append(val)
    return out


LEGACY_MCEDIT_ID_MAP: Dict[int, str] = {
    0: "minecraft:air",
    1: "minecraft:stone",
    2: "minecraft:grass_block",
    3: "minecraft:dirt",
    4: "minecraft:cobblestone",
    5: "minecraft:oak_planks",
    17: "minecraft:spruce_log",
    18: "minecraft:spruce_leaves",
    45: "minecraft:bricks",
    48: "minecraft:mossy_cobblestone",
    50: "minecraft:torch",
    64: "minecraft:oak_door",
    89: "minecraft:glowstone",
    98: "minecraft:stone_bricks",
}


class OpenSchematicImporter:
    """Zero-dependency reader & `1m=16px` 6-face UV + `.blend` compiler for `.schem`, `.litematic`, `.schematic`, `.nbt`."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()

    def parse_schematic_file(self, path: Path) -> SchematicExtractSummary:
        raw_bytes = path.read_bytes()
        nbt = decode_nbt_bytes(raw_bytes)
        if "Schematic" in nbt and isinstance(nbt["Schematic"], dict):
            nbt = nbt["Schematic"]

        # Case 0: Litematica `.litematic` (`Regions` compound)
        if "Regions" in nbt and isinstance(nbt["Regions"], dict):
            return self._extract_litematic(path, nbt)

        # Case 1: Sponge Schematic v2 / v3 or Legacy MCEdit
        if "Width" in nbt and "Height" in nbt and "Length" in nbt and ("Palette" in nbt or "Blocks" in nbt):
            if isinstance(nbt.get("Blocks"), dict) and "Palette" in nbt["Blocks"]:
                return self._extract_sponge(path, nbt, nbt["Blocks"]["Palette"], nbt["Blocks"].get("Data", []))
            if "Palette" in nbt and "BlockData" in nbt:
                return self._extract_sponge(path, nbt, nbt["Palette"], nbt["BlockData"])
            if "Blocks" in nbt and isinstance(nbt["Blocks"], list):
                return self._extract_legacy_mcedit(path, nbt)

        # Case 2: Vanilla Structure `.nbt`
        if "size" in nbt and "palette" in nbt and "blocks" in nbt:
            return self._extract_vanilla_structure(path, nbt)

        raise ValueError(f"Unrecognized schematic/litematic/structure NBT layout in {path.name}: keys={list(nbt.keys())}")

    def _finalize_from_mc_blocks(
        self,
        path: Path,
        fmt_name: str,
        dims_xzy: Tuple[int, int, int],
        blocks_mc: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]],
    ) -> SchematicExtractSummary:
        width, length, height = dims_xzy
        grid = VoxelGrid(voxel_size_m=1.0)
        blocks_zup: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]] = {}
        ox, oy = -int(width // 2), -int(length // 2)
        emissives: List[Tuple[float, float, float, str]] = []
        doors: List[Tuple[float, float, float, str]] = []

        for (mc_x, mc_y, mc_z), (b_name, props) in blocks_mc.items():
            if b_name in AIR_BLOCKS:
                continue
            gx, gy, gz = mc_x + ox, mc_z + oy, mc_y
            grid.set(gx, gy, gz, map_mc_block_to_material(b_name))
            blocks_zup[(gx, gy, gz)] = (b_name, props)
            wx, wy, wz = gx + 0.5, gy + 0.5, gz + 0.5
            if b_name in EMISSIVE_MC_BLOCKS or "lantern" in b_name or "torch" in b_name:
                emissives.append((wx, wy, wz, b_name))
            if "_door" in b_name and props.get("half", "lower") == "lower":
                doors.append((wx, wy, wz, b_name))

        tex_mesh = build_textured_world_mesh(blocks_zup, block_scale_m=1.0, center_xy=True, ground_z=True)
        return SchematicExtractSummary(
            source_path=str(path),
            format_detected=fmt_name,
            dimensions_xzy=dims_xzy,
            non_air_blocks=len(blocks_zup),
            emissive_lights=emissives,
            door_positions=doors,
            mesh=grid.greedy_mesh(),
            textured_mesh=tex_mesh,
            blocks_mc=blocks_mc,
        )

    def _extract_litematic(self, path: Path, nbt: Dict[str, Any]) -> SchematicExtractSummary:
        blocks_mc: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]] = {}
        for _rname, reg in (nbt.get("Regions") or {}).items():
            if not isinstance(reg, dict):
                continue
            pos = reg.get("Position") or {"x": 0, "y": 0, "z": 0}
            sz = reg.get("Size") or {"x": 1, "y": 1, "z": 1}
            px, py, pz = int(pos.get("x", 0)), int(pos.get("y", 0)), int(pos.get("z", 0))
            sx, sy, sz_z = int(sz.get("x", 1)), int(sz.get("y", 1)), int(sz.get("z", 1))
            ax, ay, az = abs(sx), abs(sy), abs(sz_z)
            total = ax * ay * az
            if total <= 0 or total > MAX_SCHEMATIC_BLOCKS:
                raise ValueError(f"Litematic region {ax}x{ay}x{az} out of safe bounds")

            min_rx = px + sx + 1 if sx < 0 else px
            min_ry = py + sy + 1 if sy < 0 else py
            min_rz = pz + sz_z + 1 if sz_z < 0 else pz

            pal_raw = reg.get("BlockStatePalette") or []
            pal: List[Tuple[str, Dict[str, str]]] = []
            for entry in pal_raw:
                nm = str(entry.get("Name", "minecraft:air")).lower()
                pr = {str(k).lower(): str(v).lower() for k, v in (entry.get("Properties") or {}).items()}
                pal.append((nm, pr))
            if not pal:
                continue

            idxs = _unpack_litematic_bitstream(len(pal), reg.get("BlockStates") or [], total)
            for ly in range(ay):
                for lz in range(az):
                    for lx in range(ax):
                        flat_i = (ly * az + lz) * ax + lx
                        b_name, b_props = pal[idxs[flat_i]] if idxs[flat_i] < len(pal) else pal[0]
                        if b_name not in AIR_BLOCKS:
                            blocks_mc[(min_rx + lx, min_ry + ly, min_rz + lz)] = (b_name, b_props)

        if not blocks_mc:
            raise ValueError(f"Litematic {path.name} contains no non-air blocks")
        xs = [k[0] for k in blocks_mc]
        ys = [k[1] for k in blocks_mc]
        zs = [k[2] for k in blocks_mc]
        mx0, my0, mz0 = min(xs), min(ys), min(zs)
        norm_mc = {(x - mx0, y - my0, z - mz0): v for (x, y, z), v in blocks_mc.items()}
        dims = (max(xs) - mx0 + 1, max(zs) - mz0 + 1, max(ys) - my0 + 1)
        return self._finalize_from_mc_blocks(path, "litematic", dims, norm_mc)

    def _extract_sponge(
        self,
        path: Path,
        nbt: Dict[str, Any],
        palette_dict: Dict[str, int],
        block_data: List[int],
    ) -> SchematicExtractSummary:
        width, height, length = int(nbt["Width"]), int(nbt["Height"]), int(nbt["Length"])
        total = width * height * length
        if total <= 0 or total > MAX_SCHEMATIC_BLOCKS:
            raise ValueError(f"Schematic dimensions {width}x{height}x{length} ({total}) out of safe bounds")

        inv_palette: Dict[int, Tuple[str, Dict[str, str]]] = {
            int(v): parse_block_state_spec(str(k)) for k, v in palette_dict.items()
        }
        indices = _decode_varint_stream(block_data, total)
        blocks_mc: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]] = {}
        for mc_y in range(height):
            for mc_z in range(length):
                for mc_x in range(width):
                    flat_i = (mc_y * length + mc_z) * width + mc_x
                    b_name, b_props = inv_palette.get(indices[flat_i], ("minecraft:air", {}))
                    if b_name not in AIR_BLOCKS:
                        blocks_mc[(mc_x, mc_y, mc_z)] = (b_name, b_props)
        return self._finalize_from_mc_blocks(path, "sponge_schem", (width, length, height), blocks_mc)

    def _extract_vanilla_structure(self, path: Path, nbt: Dict[str, Any]) -> SchematicExtractSummary:
        sx, sy, sz = (int(v) for v in nbt["size"])
        if sx * sy * sz > MAX_SCHEMATIC_BLOCKS:
            raise ValueError(f"Structure size {sx}x{sy}x{sz} exceeds safe cap")
        pal = [
            (
                str(entry.get("Name", "minecraft:air")).lower(),
                {str(k).lower(): str(v).lower() for k, v in (entry.get("Properties") or {}).items()},
            )
            for entry in nbt["palette"]
        ]
        blocks_mc: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]] = {}
        for blk in nbt["blocks"]:
            st_idx = int(blk.get("state", 0))
            b_name, b_props = pal[st_idx] if 0 <= st_idx < len(pal) else ("minecraft:air", {})
            if b_name in AIR_BLOCKS:
                continue
            bx, by, bz = (int(v) for v in blk["pos"])
            if 0 <= bx < sx and 0 <= by < sy and 0 <= bz < sz:
                blocks_mc[(bx, by, bz)] = (b_name, b_props)
        return self._finalize_from_mc_blocks(path, "vanilla_structure_nbt", (sx, sz, sy), blocks_mc)

    def _extract_legacy_mcedit(self, path: Path, nbt: Dict[str, Any]) -> SchematicExtractSummary:
        width, height, length = int(nbt["Width"]), int(nbt["Height"]), int(nbt["Length"])
        blocks_raw = nbt["Blocks"]
        blocks_mc: Dict[Tuple[int, int, int], Tuple[str, Dict[str, str]]] = {}
        for mc_y in range(height):
            for mc_z in range(length):
                for mc_x in range(width):
                    flat_i = (mc_y * length + mc_z) * width + mc_x
                    bid = int(blocks_raw[flat_i]) & 0xFF
                    b_name = LEGACY_MCEDIT_ID_MAP.get(bid, "minecraft:stone_bricks" if bid != 0 else "minecraft:air")
                    if b_name not in AIR_BLOCKS:
                        blocks_mc[(mc_x, mc_y, mc_z)] = (b_name, {})
        return self._finalize_from_mc_blocks(path, "mcedit_legacy", (width, length, height), blocks_mc)

    def import_schematic_to_registry(
        self,
        schematic_path: Path,
        asset_id: str,
        tags: Optional[List[str]] = None,
        palette_style: str = "lush",
        resource_pack_zip: Optional[Path] = None,
        build_blend: bool = False,
        mood: str = "daylight",
    ) -> Dict[str, Any]:
        """Convert `.schem / .litematic / .schematic / .nbt` into a `1m=16px` 6-face UV Studio Environment."""
        summary = self.parse_schematic_file(schematic_path)
        assert summary.textured_mesh is not None
        out_dir = self.project_root / "assets" / "environments" / "imported" / asset_id
        out_dir.mkdir(parents=True, exist_ok=True)
        atlas_png = build_mc_block_atlas(out_dir / f"{asset_id}_atlas.png", palette_style=palette_style, resource_pack_zip=resource_pack_zip)
        obj_path = out_dir / f"{asset_id}.obj"
        summary.textured_mesh.export_obj_with_atlas(obj_path, atlas_png)

        primary_file = obj_path
        fmt = "obj"
        if build_blend:
            from backend.world.minecraft_importer import MinecraftWorldImporter

            meta_file = out_dir / f"{asset_id}.meta.json"
            meta_file.write_text(
                json.dumps({"emissive_lights": summary.emissive_lights[:24], "door_positions": summary.door_positions[:8]}, indent=2),
                encoding="utf-8",
            )
            cand_blend = self.project_root / "assets" / "environments" / "buildings" / f"{asset_id}.blend"
            compiled = MinecraftWorldImporter(self.project_root)._compile_blend_scene(
                obj_path, cand_blend, mood=mood, already_zup=True, meta_path=meta_file
            )
            if compiled and compiled.is_file():
                primary_file = compiled
                fmt = "blend"

        sha = hashlib.sha256(primary_file.read_bytes()).hexdigest()
        rel_file = primary_file.relative_to(self.project_root).as_posix()
        wx, wy, wz = summary.dimensions_xzy

        anchors: Dict[str, Any] = {
            "courtyard_center": {"position": [0.0, -max(2.0, wy * 0.25), 0.0]},
            "front_door": {"position": [0.0, 0.0, 1.1]},
            "interior_focal": {"position": [0.0, max(2.5, wy * 0.25), 1.4]},
        }
        if summary.door_positions:
            dx, dy, dz, _ = summary.door_positions[0]
            anchors["door_handle"] = {"position": [round(dx, 3), round(dy, 3), round(dz, 3)]}

        manifest = {
            "asset_id": asset_id,
            "type": "environment",
            "version": "1.0.0",
            "uri": f"asset://environments/{asset_id}@1.0.0",
            "file_path": rel_file,
            "format": fmt,
            "content_sha256": sha,
            "bounds_m": [float(wx), float(wy), float(wz)],
            "capabilities": ["imported_schematic", "practical_lights", "uv_atlas_16px"],
            "dependencies": [],
            "anchors": anchors,
            "tags": tags or ["imported", "schematic", summary.format_detected, mood],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {
                "source": "open_schematic_importer",
                "author": "Voxel Studio Schematic Pipeline",
                "evidence_uri": f"schematic://{schematic_path.name}",
            },
        }
        manifest_file = self.project_root / "assets" / "registry" / f"{asset_id}.manifest.json"
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        idx_file = self.project_root / "assets" / "registry" / "index.json"
        if idx_file.is_file():
            idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
            assets = [a for a in idx_data.get("assets", []) if a.get("asset_id") != asset_id]
            assets.append(manifest)
            idx_data["assets"] = assets
            idx_file.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")

        return {
            "asset_id": asset_id,
            "uri": manifest["uri"],
            "format_detected": summary.format_detected,
            "dimensions_xzy": list(summary.dimensions_xzy),
            "non_air_blocks": summary.non_air_blocks,
            "emissive_lights_detected": len(summary.emissive_lights),
            "file_path": rel_file,
            "manifest": manifest,
        }


def _nbt_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack(">H", len(b)) + b


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while True:
        byte = v & 0x7F
        v >>= 7
        if v:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def write_sample_fortress_schem(output_path: Path) -> Path:
    """Write a genuine binary GZip-compressed Sponge v2 `.schem` Watchtower Gatehouse for testing & demoing!"""
    w, h, l = 15, 10, 11
    palette = {
        "minecraft:air": 0,
        "minecraft:cobblestone": 1,
        "minecraft:stone_bricks": 2,
        "minecraft:mossy_stone_bricks": 3,
        "minecraft:spruce_log": 4,
        "minecraft:lantern": 5,
        "minecraft:iron_bars": 6,
    }
    blocks = [[[0 for _ in range(w)] for _ in range(l)] for _ in range(h)]
    for z in range(l):
        for x in range(w):
            blocks[0][z][x] = 1 if abs(x - 7) <= 2 else 3
    for y in range(1, 8):
        for tx in (2, 3, 4, 10, 11, 12):
            for tz in (4, 5, 6):
                blocks[y][tz][tx] = 4 if tx in (2, 4, 10, 12) and tz in (4, 6) else 2
        for gx in range(5, 10):
            if y >= 5:
                blocks[y][5][gx] = 2
            elif y == 4:
                blocks[y][5][gx] = 6
    for tx in (2, 4, 10, 12):
        for tz in (4, 6):
            blocks[8][tz][tx] = 2
    blocks[3][3][4] = 5
    blocks[3][3][10] = 5

    varints = bytearray()
    for y in range(h):
        for z in range(l):
            for x in range(w):
                varints.extend(_encode_varint(blocks[y][z][x]))

    buf = io.BytesIO()
    buf.write(struct.pack(">b", TAG_COMPOUND) + _nbt_str("Schematic"))
    buf.write(struct.pack(">b", TAG_INT) + _nbt_str("Version") + struct.pack(">i", 2))
    buf.write(struct.pack(">b", TAG_INT) + _nbt_str("DataVersion") + struct.pack(">i", 3465))
    buf.write(struct.pack(">b", TAG_SHORT) + _nbt_str("Width") + struct.pack(">h", w))
    buf.write(struct.pack(">b", TAG_SHORT) + _nbt_str("Height") + struct.pack(">h", h))
    buf.write(struct.pack(">b", TAG_SHORT) + _nbt_str("Length") + struct.pack(">h", l))
    buf.write(struct.pack(">b", TAG_COMPOUND) + _nbt_str("Palette"))
    for k, idx in palette.items():
        buf.write(struct.pack(">b", TAG_INT) + _nbt_str(k) + struct.pack(">i", idx))
    buf.write(struct.pack(">b", TAG_END))
    buf.write(struct.pack(">b", TAG_BYTE_ARRAY) + _nbt_str("BlockData") + struct.pack(">i", len(varints)))
    buf.write(bytes(varints))
    buf.write(struct.pack(">b", TAG_END))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(gzip.compress(buf.getvalue()))
    return output_path
