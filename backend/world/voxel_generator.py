"""Native Voxel Generator with Hidden-Face Culling & 2D Greedy Meshing (Master Plan §6.2).

Converts high-level parametric architectural/prop semantics (`cabin`, `wall`, `roof`,
`door`, `window`, `path`, `tree`, `ground`, `watchtower`, `bridge`, `altar`, props)
into optimized quad meshes with semantic anchors, bounding boxes, and OBJ/MTL exports
without asking an LLM to enumerate raw voxel coordinates.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

Vec3i = Tuple[int, int, int]
Vec3f = Tuple[float, float, float]
RGB = Tuple[float, float, float]

DEFAULT_VOXEL_PALETTE: Dict[str, RGB] = {
    "oak_plank": (0.46, 0.31, 0.18),
    "dark_timber": (0.22, 0.14, 0.08),
    "stone_brick": (0.42, 0.44, 0.47),
    "cobble": (0.31, 0.33, 0.36),
    "moss_stone": (0.22, 0.35, 0.22),
    "grass": (0.18, 0.38, 0.19),
    "snow": (0.88, 0.92, 0.96),
    "crimson": (0.68, 0.12, 0.11),
    "emerald": (0.14, 0.62, 0.34),
    "brass": (0.86, 0.68, 0.24),
    "iron": (0.58, 0.61, 0.65),
    "obsidian": (0.10, 0.08, 0.14),
    "glow_amber": (1.00, 0.76, 0.32),
    "glow_red": (0.96, 0.16, 0.12),
    "glow_cyan": (0.24, 0.82, 0.96),
    "pine_leaf": (0.10, 0.26, 0.16),
    "oak_leaf": (0.18, 0.42, 0.16),
    "cloth_red": (0.72, 0.16, 0.18),
    "cloth_blue": (0.18, 0.32, 0.68),
    "paper": (0.88, 0.84, 0.72),
    "brick_red": (0.56, 0.24, 0.18),
}


@dataclass
class GreedyMeshResult:
    vertices: List[Vec3f]
    quads: List[Tuple[int, int, int, int]]
    quad_materials: List[str]
    voxel_count: int
    raw_exposed_faces: int
    merged_quad_count: int
    bounds_m: Vec3f
    anchors: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @property
    def compression_ratio(self) -> float:
        if self.raw_exposed_faces == 0:
            return 1.0
        return round(self.merged_quad_count / float(self.raw_exposed_faces), 4)


class VoxelGrid:
    """Sparse 3D integer voxel grid in right-handed Z-up space."""

    def __init__(self, voxel_size_m: float = 0.25) -> None:
        if voxel_size_m <= 0:
            raise ValueError("voxel_size_m must be positive")
        self.voxel_size_m = float(voxel_size_m)
        self._voxels: Dict[Vec3i, str] = {}
        self.anchors: Dict[str, Dict[str, Any]] = {}

    def set(self, x: int, y: int, z: int, material: str) -> None:
        self._voxels[(int(x), int(y), int(z))] = material

    def clear_cell(self, x: int, y: int, z: int) -> None:
        self._voxels.pop((int(x), int(y), int(z)), None)

    def get(self, x: int, y: int, z: int) -> Optional[str]:
        return self._voxels.get((int(x), int(y), int(z)))

    def fill_box(self, x0: int, y0: int, z0: int, x1: int, y1: int, z1: int, material: str) -> None:
        for x in range(min(x0, x1), max(x0, x1) + 1):
            for y in range(min(y0, y1), max(y0, y1) + 1):
                for z in range(min(z0, z1), max(z0, z1) + 1):
                    self._voxels[(x, y, z)] = material

    def carve_box(self, x0: int, y0: int, z0: int, x1: int, y1: int, z1: int) -> None:
        for x in range(min(x0, x1), max(x0, x1) + 1):
            for y in range(min(y0, y1), max(y0, y1) + 1):
                for z in range(min(z0, z1), max(z0, z1) + 1):
                    self._voxels.pop((x, y, z), None)

    def add_anchor(self, name: str, pos_m: Vec3f, **extra: Any) -> None:
        self.anchors[name] = {"position": [round(float(c), 4) for c in pos_m], **extra}

    @property
    def count(self) -> int:
        return len(self._voxels)

    def bounds_grid(self) -> Tuple[Vec3i, Vec3i]:
        if not self._voxels:
            return (0, 0, 0), (0, 0, 0)
        xs = [k[0] for k in self._voxels]
        ys = [k[1] for k in self._voxels]
        zs = [k[2] for k in self._voxels]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def greedy_mesh(self, center_xy: bool = True, ground_z: bool = True) -> GreedyMeshResult:
        """Run hidden-face culling + 2D slice greedy meshing across all 6 cardinal directions."""
        if not self._voxels:
            return GreedyMeshResult([], [], [], 0, 0, 0, (0.0, 0.0, 0.0), dict(self.anchors))

        (min_x, min_y, min_z), (max_x, max_y, max_z) = self.bounds_grid()
        s = self.voxel_size_m
        off_x = -((min_x + max_x + 1) * 0.5) * s if center_xy else 0.0
        off_y = -((min_y + max_y + 1) * 0.5) * s if center_xy else 0.0
        off_z = -min_z * s if ground_z else 0.0

        vert_index: Dict[Tuple[int, int, int], int] = {}
        vertices: List[Vec3f] = []
        quads: List[Tuple[int, int, int, int]] = []
        quad_mats: List[str] = []
        raw_faces = 0

        def v_idx(gx: int, gy: int, gz: int) -> int:
            key = (gx, gy, gz)
            idx = vert_index.get(key)
            if idx is None:
                idx = len(vertices)
                vert_index[key] = idx
                vertices.append((round(gx * s + off_x, 5), round(gy * s + off_y, 5), round(gz * s + off_z, 5)))
            return idx

        # 6 directions: (axis, sign, u_axis, v_axis)
        directions = [
            (0, 1, 1, 2),   # +X
            (0, -1, 1, 2),  # -X
            (1, 1, 0, 2),   # +Y
            (1, -1, 0, 2),  # -Y
            (2, 1, 0, 1),   # +Z
            (2, -1, 0, 1),  # -Z
        ]
        mins = [min_x, min_y, min_z]
        maxs = [max_x, max_y, max_z]

        for d_axis, sign, u_axis, v_axis in directions:
            u_min, u_max = mins[u_axis], maxs[u_axis]
            v_min, v_max = mins[v_axis], maxs[v_axis]
            u_len = u_max - u_min + 1
            v_len = v_max - v_min + 1

            for d_val in range(mins[d_axis], maxs[d_axis] + 1):
                mask: List[List[Optional[str]]] = [[None] * v_len for _ in range(u_len)]
                for ui in range(u_len):
                    for vi in range(v_len):
                        coord = [0, 0, 0]
                        coord[d_axis] = d_val
                        coord[u_axis] = u_min + ui
                        coord[v_axis] = v_min + vi
                        mat = self._voxels.get((coord[0], coord[1], coord[2]))
                        if mat is None:
                            continue
                        nb = list(coord)
                        nb[d_axis] += sign
                        if (nb[0], nb[1], nb[2]) in self._voxels:
                            continue  # Hidden internal face culled!
                        mask[ui][vi] = mat
                        raw_faces += 1

                # Greedy merge 2D mask into maximal rectangles of identical material
                for ui in range(u_len):
                    vi = 0
                    while vi < v_len:
                        mat = mask[ui][vi]
                        if mat is None:
                            vi += 1
                            continue
                        # Expand width along v
                        w = 1
                        while vi + w < v_len and mask[ui][vi + w] == mat:
                            w += 1
                        # Expand height along u
                        h = 1
                        while ui + h < u_len:
                            if all(mask[ui + h][vi + k] == mat for k in range(w)):
                                h += 1
                            else:
                                break
                        # Clear merged region
                        for du in range(h):
                            for dv in range(w):
                                mask[ui + du][vi + dv] = None

                        plane = d_val + (1 if sign > 0 else 0)
                        u0, u1 = u_min + ui, u_min + ui + h
                        v0, v1 = v_min + vi, v_min + vi + w

                        def mk_pt(u_c: int, v_c: int) -> Tuple[int, int, int]:
                            p = [0, 0, 0]
                            p[d_axis] = plane
                            p[u_axis] = u_c
                            p[v_axis] = v_c
                            return (p[0], p[1], p[2])

                        p00 = v_idx(*mk_pt(u0, v0))
                        p10 = v_idx(*mk_pt(u1, v0))
                        p11 = v_idx(*mk_pt(u1, v1))
                        p01 = v_idx(*mk_pt(u0, v1))

                        # Consistent outward counter-clockwise winding
                        flip = (d_axis == 1 and sign > 0) or (d_axis != 1 and sign < 0)
                        if flip:
                            quads.append((p00, p01, p11, p10))
                        else:
                            quads.append((p00, p10, p11, p01))
                        quad_mats.append(mat)
                        vi += w

        bounds_m = (
            round((max_x - min_x + 1) * s, 4),
            round((max_y - min_y + 1) * s, 4),
            round((max_z - min_z + 1) * s, 4),
        )
        return GreedyMeshResult(
            vertices=vertices,
            quads=quads,
            quad_materials=quad_mats,
            voxel_count=len(self._voxels),
            raw_exposed_faces=raw_faces,
            merged_quad_count=len(quads),
            bounds_m=bounds_m,
            anchors=dict(self.anchors),
        )


class NativeVoxelGenerator:
    """Parametric Voxel Grammar Builder (§6.2) supporting buildings, terrain, and 50+ props."""

    SUPPORTED_PRIMITIVES = (
        "ground",
        "path",
        "wall",
        "door",
        "window",
        "roof",
        "tree",
        "cabin",
        "watchtower",
        "bridge",
        "altar",
        "prop",
    )

    @staticmethod
    def build_from_grammar(spec: Dict[str, Any]) -> Tuple[VoxelGrid, GreedyMeshResult]:
        voxel_size = float(spec.get("voxel_size_m", 0.25))
        grid = VoxelGrid(voxel_size_m=voxel_size)
        ops: Iterable[Dict[str, Any]] = spec.get("primitives", [])

        for op in ops:
            kind = str(op.get("kind", "")).lower()
            if kind == "ground":
                rx = int(op.get("radius_x", 12))
                ry = int(op.get("radius_y", 12))
                mat = str(op.get("material", "grass"))
                grid.fill_box(-rx, -ry, -1, rx, ry, -1, mat)
            elif kind == "path":
                x0, y0 = int(op.get("x0", -1)), int(op.get("y0", -12))
                x1, y1 = int(op.get("x1", 1)), int(op.get("y1", 0))
                grid.fill_box(x0, y0, 0, x1, y1, 0, str(op.get("material", "cobble")))
            elif kind == "wall":
                x0, y0, z0 = op.get("from", [0, 0, 0])
                x1, y1, z1 = op.get("to", [4, 0, 6])
                grid.fill_box(int(x0), int(y0), int(z0), int(x1), int(y1), int(z1), str(op.get("material", "oak_plank")))
            elif kind == "window":
                x0, y0, z0 = op.get("from", [-3, 0, 3])
                x1, y1, z1 = op.get("to", [-2, 0, 4])
                grid.carve_box(int(x0), int(y0), int(z0), int(x1), int(y1), int(z1))
            elif kind == "door":
                cx, cy, z0 = int(op.get("x", 0)), int(op.get("y", 0)), int(op.get("z", 0))
                grid.carve_box(cx - 1, cy, z0, cx + 1, cy, z0 + 4)
                grid.fill_box(cx - 1, cy, z0, cx + 1, cy, z0 + 4, str(op.get("material", "crimson")))
                grid.set(cx + 1, cy - 1, z0 + 2, "brass")
                grid.add_anchor(
                    str(op.get("anchor_name", "front_door")),
                    (cx * voxel_size, (cy - 2) * voxel_size, z0 * voxel_size),
                    forward=[0.0, 1.0, 0.0],
                )
                grid.add_anchor(
                    "door_handle",
                    ((cx + 1) * voxel_size, (cy - 1) * voxel_size, (z0 + 2) * voxel_size),
                )
            elif kind == "roof":
                x0, y0, z_base = int(op.get("x0", -6)), int(op.get("y0", 0)), int(op.get("z", 7))
                x1, y1 = int(op.get("x1", 6)), int(op.get("y1", 8))
                layers = int(op.get("layers", 3))
                mat = str(op.get("material", "dark_timber"))
                for lv in range(layers):
                    grid.fill_box(x0 + lv, y0, z_base + lv, x1 - lv, y1, z_base + lv, mat)
            elif kind == "tree":
                tx, ty = int(op.get("x", -8)), int(op.get("y", -4))
                h = int(op.get("height", 8))
                grid.fill_box(tx, ty, 0, tx, ty, h - 3, "dark_timber")
                grid.fill_box(tx - 2, ty - 2, h - 3, tx + 2, ty + 2, h - 2, str(op.get("leaf_material", "pine_leaf")))
                grid.fill_box(tx - 1, ty - 1, h - 1, tx + 1, ty + 1, h, str(op.get("leaf_material", "pine_leaf")))
            elif kind == "cabin":
                w = int(op.get("half_width", 5))
                d = int(op.get("depth", 8))
                h = int(op.get("height", 6))
                wall_mat = str(op.get("wall_material", "oak_plank"))
                roof_mat = str(op.get("roof_material", "dark_timber"))
                grid.fill_box(-w, 0, 0, w, d, h, wall_mat)
                grid.carve_box(-(w - 1), 1, 1, w - 1, d - 1, h - 1)
                grid.carve_box(-1, 0, 0, 1, 0, 4)
                grid.fill_box(-1, 0, 0, 1, 0, 4, str(op.get("door_material", "crimson")))
                grid.set(1, -1, 2, "brass")
                for lv in range(3):
                    grid.fill_box(-(w + 1) + lv, -1, h + 1 + lv, (w + 1) - lv, d + 1, h + 1 + lv, roof_mat)
                grid.add_anchor("front_door", (0.0, -3.0 * voxel_size, 0.0), forward=[0.0, 1.0, 0.0])
                grid.add_anchor("door_handle", (1.0 * voxel_size, -1.0 * voxel_size, 2.5 * voxel_size))
            elif kind == "watchtower":
                grid.fill_box(-3, -3, 0, 3, 3, 12, "stone_brick")
                grid.carve_box(-2, -2, 1, 2, 2, 11)
                grid.carve_box(-1, -3, 0, 1, -3, 4)
                for bx in range(-4, 5, 2):
                    grid.set(bx, -4, 13, "stone_brick")
                    grid.set(bx, 4, 13, "stone_brick")
                grid.add_anchor("tower_gate", (0.0, -4.0 * voxel_size, 0.0), forward=[0.0, 1.0, 0.0])
            elif kind == "bridge":
                length = int(op.get("length", 14))
                grid.fill_box(-2, -length // 2, 2, 2, length // 2, 2, "oak_plank")
                grid.fill_box(-2, -length // 2, 3, -2, length // 2, 4, "dark_timber")
                grid.fill_box(2, -length // 2, 3, 2, length // 2, 4, "dark_timber")
                grid.add_anchor("bridge_center", (0.0, 0.0, 3.0 * voxel_size), forward=[0.0, 1.0, 0.0])
            elif kind == "altar":
                grid.fill_box(-3, -3, 0, 3, 3, 1, "stone_brick")
                grid.fill_box(-1, -1, 2, 1, 1, 4, "obsidian")
                grid.set(0, 0, 5, str(op.get("gem_material", "glow_red")))
                grid.add_anchor("altar_core", (0.0, -2.0 * voxel_size, 4.0 * voxel_size), forward=[0.0, 1.0, 0.0])
            elif kind == "prop":
                NativeVoxelGenerator._populate_prop(grid, str(op.get("preset", "crate_small")), voxel_size)
            else:
                raise ValueError(f"Unsupported voxel primitive kind: {kind!r}")

        mesh = grid.greedy_mesh(
            center_xy=bool(spec.get("center_xy", True)),
            ground_z=bool(spec.get("ground_z", True)),
        )
        return grid, mesh

    @staticmethod
    def _populate_prop(grid: VoxelGrid, preset: str, s: float) -> None:
        """Deterministic voxel shapes + semantic anchors for 50 reusable prop archetypes."""
        p = preset.lower()
        if "lantern" in p or "torch" in p:
            grid.fill_box(-1, -1, 0, 1, 1, 0, "iron")
            grid.fill_box(-1, -1, 1, 1, 1, 3, "glow_amber")
            grid.fill_box(-1, -1, 4, 1, 1, 4, "iron")
            grid.add_anchor("grip", (0.0, 0.0, 4.5 * s))
        elif "chest" in p:
            body_mat = "iron" if "iron" in p else "oak_plank"
            grid.fill_box(-2, -1, 0, 2, 1, 2, body_mat)
            grid.fill_box(-2, -1, 3, 2, 1, 3, "dark_timber")
            grid.set(0, -2, 2, "brass")
            grid.add_anchor("latch", (0.0, -2.0 * s, 2.0 * s))
        elif "door" in p:
            mat = "crimson" if "red" in p else "oak_plank"
            grid.fill_box(-2, 0, 0, 2, 0, 8, mat)
            grid.set(1, -1, 4, "brass")
            grid.add_anchor("door_handle", (1.5 * s, -1.0 * s, 4.0 * s))
        elif "campfire" in p:
            grid.fill_box(-2, -2, 0, 2, 2, 0, "cobble")
            grid.fill_box(-1, -1, 1, 1, 1, 1, "dark_timber")
            grid.set(0, 0, 2, "glow_amber")
            grid.add_anchor("warmth_point", (0.0, -3.0 * s, 0.0))
        elif "anvil" in p:
            grid.fill_box(-2, -1, 0, 2, 1, 1, "iron")
            grid.fill_box(-1, -1, 2, 1, 1, 2, "iron")
            grid.fill_box(-3, -1, 3, 3, 1, 4, "iron")
            grid.add_anchor("strike_top", (0.0, 0.0, 4.5 * s))
        elif "bookshelf" in p:
            grid.fill_box(-3, -1, 0, 3, 1, 7, "oak_plank")
            grid.fill_box(-2, -1, 1, 2, -1, 2, "cloth_red")
            grid.fill_box(-2, -1, 4, 2, -1, 5, "cloth_blue")
            grid.add_anchor("shelf_mid", (0.0, -1.5 * s, 4.0 * s))
        elif "crystal" in p or "potion" in p:
            glow = "glow_red" if "red" in p else "glow_cyan"
            grid.fill_box(-1, -1, 0, 1, 1, 3, glow)
            grid.set(0, 0, 4, "paper" if "potion" in p else glow)
            grid.add_anchor("pickup", (0.0, 0.0, 2.0 * s))
        elif "sword" in p or "pickaxe" in p or "staff" in p:
            grid.fill_box(0, 0, 0, 0, 0, 5, "dark_timber")
            head_mat = "glow_cyan" if "staff" in p else "iron"
            grid.fill_box(-1, 0, 6, 1, 0, 7, head_mat)
            grid.add_anchor("grip", (0.0, 0.0, 2.0 * s))
        elif "tree" in p:
            leaf = "oak_leaf" if "oak" in p else "pine_leaf"
            grid.fill_box(0, 0, 0, 0, 0, 5, "dark_timber")
            grid.fill_box(-2, -2, 5, 2, 2, 8, leaf)
            grid.add_anchor("base", (0.0, 0.0, 0.0))
        else:
            # Generic structured voxel furniture/crate/stone prop seeded deterministically by name
            digest = hashlib.sha256(p.encode("utf-8")).digest()
            hx = 1 + (digest[0] % 3)
            hy = 1 + (digest[1] % 2)
            hz = 2 + (digest[2] % 4)
            mats = ["oak_plank", "stone_brick", "dark_timber", "moss_stone", "brick_red", "iron", "brass"]
            primary = mats[digest[3] % len(mats)]
            accent = mats[digest[4] % len(mats)]
            grid.fill_box(-hx, -hy, 0, hx, hy, hz, primary)
            grid.set(0, -hy, hz, accent)
            grid.add_anchor("interact", (0.0, -(hy + 1) * s, (hz * 0.5) * s))

    @staticmethod
    def export_obj_mtl(
        mesh: GreedyMeshResult,
        obj_path: Path,
        palette: Optional[Dict[str, RGB]] = None,
    ) -> Tuple[Path, Path]:
        pal = {**DEFAULT_VOXEL_PALETTE, **(palette or {})}
        obj_path = obj_path.resolve()
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        mtl_path = obj_path.with_suffix(".mtl")

        used_mats = sorted(set(mesh.quad_materials))
        mtl_lines = ["# Native Voxel Generator Material Library"]
        for m in used_mats:
            r, g, b = pal.get(m, (0.6, 0.6, 0.6))
            mtl_lines.extend(
                [
                    f"newmtl {m}",
                    f"Kd {r:.4f} {g:.4f} {b:.4f}",
                    "Ks 0.0500 0.0500 0.0500",
                    "Ns 20.0",
                    "d 1.0",
                    "",
                ]
            )
        mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")

        obj_lines = [
            "# Native Voxel Generator Greedy Mesh",
            f"mtllib {mtl_path.name}",
            f"o {obj_path.stem}",
        ]
        for vx, vy, vz in mesh.vertices:
            obj_lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}")

        current_mat = None
        for (i0, i1, i2, i3), mat in zip(mesh.quads, mesh.quad_materials):
            if mat != current_mat:
                obj_lines.append(f"usemtl {mat}")
                current_mat = mat
            obj_lines.append(f"f {i0 + 1} {i1 + 1} {i2 + 1} {i3 + 1}")

        obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
        return obj_path, mtl_path

    @staticmethod
    def save_manifest(
        asset_id: str,
        category: str,
        asset_type: str,
        file_path: Path,
        project_root: Path,
        mesh: GreedyMeshResult,
        tags: List[str],
        capabilities: List[str],
        version: str = "1.0.0",
    ) -> Dict[str, Any]:
        h = hashlib.sha256(file_path.read_bytes()).hexdigest()
        fmt = file_path.suffix.lstrip(".").lower()
        manifest = {
            "asset_id": asset_id,
            "version": version,
            "uri": f"asset://{category}/{asset_id}@{version}",
            "content_sha256": h,
            "file_path": file_path.resolve().relative_to(project_root.resolve()).as_posix(),
            "type": asset_type,
            "format": fmt if fmt in ("blend", "glb", "obj") else "obj",
            "rig_profile": None,
            "tags": tags,
            "bounds_m": list(mesh.bounds_m),
            "anchors": mesh.anchors,
            "capabilities": capabilities,
            "dependencies": [],
            "license": {"type": "CC0-1.0", "commercial_use": True},
            "provenance": {
                "source": "native_voxel_generator_v1",
                "author": "voxel-animation-studio",
                "evidence_uri": "",
            },
        }
        reg_file = project_root.resolve() / "assets" / "registry" / f"{asset_id}.manifest.json"
        reg_file.parent.mkdir(parents=True, exist_ok=True)
        reg_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
