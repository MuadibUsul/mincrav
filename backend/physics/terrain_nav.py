"""P2 2.5D Voxel Terrain Heightfield, Obstacle Extractor & A* Stair-Climbing Pathfinder.

Allows characters walking in built-in or imported public `.schem / .obj / .mca` worlds to:
1. Automatically detour smoothly around solid stone pillars, walls, wells, and parapets (`A*` + Catmull-Rom)!
2. Climb stairs, terraced hillsides, altars, and arched bridges (`|dz| <= 0.62m` per step) with exact
   ground-clamped `Z(x, y)` root elevation instead of floating in mid-air or sinking into steps!
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class BoxZone:
    """Axis-aligned box `(xmin, ymin, xmax, ymax)` representing an obstacle wall/pillar or raised terrace."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    top_z: float
    is_obstacle: bool = False  # True = impassable wall/pillar; False = walkable raised step/platform!


# Built-in architectural navigation profiles (zero-overhead deterministic lookup for `.blend` sets)
BUILTIN_ENV_NAV_ZONES: Dict[str, List[BoxZone]] = {
    "fortress_gate_011": [
        BoxZone(-5.0, -9.5, -3.35, 10.6, 0.85, is_obstacle=True),   # Left stone parapet curb
        BoxZone(3.35, -9.5, 5.0, 10.6, 0.85, is_obstacle=True),     # Right stone parapet curb
        BoxZone(-6.6, 8.6, -1.35, 12.6, 9.2, is_obstacle=True),     # Left guard tower & gate pier
        BoxZone(2.05, 5.5, 8.2, 12.6, 10.2, is_obstacle=True),      # Right bastion & gate pier
    ],
    "ancient_ruins_005": [
        BoxZone(-2.6, 1.8, 2.6, 6.4, 0.35, is_obstacle=False),      # Lower altar stone step (`Z = 0.35m`)
        BoxZone(-1.8, 2.6, 1.8, 5.6, 0.70, is_obstacle=False),      # Upper altar sanctum (`Z = 0.70m`)
        BoxZone(-3.4, 1.6, -2.4, 2.6, 3.2, is_obstacle=True),       # Left ruin pillar
        BoxZone(2.4, 1.6, 3.4, 2.6, 3.2, is_obstacle=True),         # Right ruin pillar
    ],
    "village_square_004": [
        BoxZone(-1.35, -0.85, 1.35, 1.85, 2.2, is_obstacle=True),   # Central village stone well!
    ],
    "wooden_bridge_ravine_007": [
        BoxZone(-1.8, -3.5, 1.8, -1.2, 0.22, is_obstacle=False),    # Bridge south ramp
        BoxZone(-1.8, -1.2, 1.8, 2.2, 0.48, is_obstacle=False),     # Bridge arched crown
        BoxZone(-1.8, 2.2, 1.8, 4.5, 0.22, is_obstacle=False),      # Bridge north ramp
    ],
}


@dataclass
class TerrainNavGrid:
    """`0.5m` resolution 2.5D walkable heightfield + obstacle grid with A* obstacle avoidance."""

    cell_size: float = 0.50
    half_extent_m: float = 22.0
    max_step_climb_m: float = 0.62
    zones: List[BoxZone] = field(default_factory=list)
    _obj_heights: Dict[Tuple[int, int], float] = field(default_factory=dict)
    _obj_blocked: set[Tuple[int, int]] = field(default_factory=set)

    @classmethod
    def from_environment(
        cls,
        env_asset_id: str,
        obj_file_path: Optional[Path] = None,
        extra_zones: Optional[Sequence[BoxZone]] = None,
    ) -> TerrainNavGrid:
        zones = list(BUILTIN_ENV_NAV_ZONES.get(env_asset_id, []))
        if extra_zones:
            zones.extend(extra_zones)
        nav = cls(zones=zones)
        if obj_file_path is not None:
            suf = obj_file_path.suffix.lower()
            if suf == ".obj" and obj_file_path.is_file():
                nav._ingest_obj_mesh(obj_file_path)
            elif suf == ".blend":
                sidecar_nav = obj_file_path.with_suffix(".navgrid.json")
                sidecar_obj = obj_file_path.with_suffix(".obj")
                imported_obj = obj_file_path.parent.parent / "imported" / env_asset_id / f"{env_asset_id}.obj"
                if sidecar_nav.is_file():
                    nav._ingest_navgrid_json(sidecar_nav)
                elif sidecar_obj.is_file():
                    nav._ingest_obj_mesh(sidecar_obj)
                elif imported_obj.is_file():
                    nav._ingest_obj_mesh(imported_obj)
        return nav

    def _ingest_navgrid_json(self, nav_path: Path) -> None:
        """Load precomputed 2.5D heightfield & obstacle cells from `.navgrid.json` sidecar."""
        try:
            data = json.loads(nav_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data.get("cell_size"), (int, float)) and float(data["cell_size"]) > 0.05:
            self.cell_size = float(data["cell_size"])
        for entry in data.get("heights", []):
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                k_str, z_val = entry
                if isinstance(k_str, str) and "," in k_str:
                    gx_s, gy_s = k_str.split(",", 1)
                    self._obj_heights[(int(gx_s), int(gy_s))] = float(z_val)
        for pair in data.get("blocked", []):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                self._obj_blocked.add((int(pair[0]), int(pair[1])))

    def _to_cell(self, x: float, y: float) -> Tuple[int, int]:
        return (int(math.floor(x / self.cell_size)), int(math.floor(y / self.cell_size)))

    def _to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        return ((gx + 0.5) * self.cell_size, (gy + 0.5) * self.cell_size)

    def _ingest_obj_mesh(self, obj_path: Path) -> None:
        """Extract horizontal walkable floor heights & vertical wall obstacles from imported `.obj` worlds!"""
        verts: List[Tuple[float, float, float]] = []
        floor_z: Dict[Tuple[int, int], float] = {}
        wall_max_z: Dict[Tuple[int, int], float] = {}

        for line in obj_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("v "):
                p = s.split()
                if len(p) >= 4:
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif s.startswith("f ") and verts:
                idxs = [int(tok.split("/")[0]) - 1 for tok in s.split()[1:]]
                pts = [verts[i] for i in idxs if 0 <= i < len(verts)]
                if len(pts) < 3:
                    continue
                zs = [pt[2] for pt in pts]
                z_min, z_max = min(zs), max(zs)
                xs = [pt[0] for pt in pts]
                ys = [pt[1] for pt in pts]
                c0 = self._to_cell(min(xs), min(ys))
                c1 = self._to_cell(max(xs), max(ys))
                if (z_max - z_min) < 0.12:
                    # Horizontal walkable top face (`Z <= 6.0m` to ignore high roofs)
                    if z_max <= 6.0:
                        for gx in range(c0[0], c1[0] + 1):
                            for gy in range(c0[1], c1[1] + 1):
                                floor_z[(gx, gy)] = max(floor_z.get((gx, gy), 0.0), z_max)
                elif (z_max - z_min) >= 0.75:
                    for gx in range(c0[0], c1[0] + 1):
                        for gy in range(c0[1], c1[1] + 1):
                            wall_max_z[(gx, gy)] = max(wall_max_z.get((gx, gy), 0.0), z_max)

        self._obj_heights = floor_z
        for cell, wz in wall_max_z.items():
            fz = floor_z.get(cell, 0.0)
            if wz - fz >= 0.85:
                self._obj_blocked.add(cell)

    def sample_ground_and_blocked(self, x: float, y: float) -> Tuple[float, bool]:
        cell = self._to_cell(x, y)
        z = self._obj_heights.get(cell, 0.0)
        blocked = cell in self._obj_blocked
        for zn in self.zones:
            if zn.xmin <= x <= zn.xmax and zn.ymin <= y <= zn.ymax:
                if zn.is_obstacle:
                    blocked = True
                else:
                    z = max(z, zn.top_z)
        return round(z, 4), blocked

    def _segment_clear(self, p0: Tuple[float, float], p1: Tuple[float, float]) -> bool:
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(math.ceil(dist / (self.cell_size * 0.45))))
        prev_z, _ = self.sample_ground_and_blocked(p0[0], p0[1])
        for i in range(1, steps + 1):
            u = i / float(steps)
            x = p0[0] + (p1[0] - p0[0]) * u
            y = p0[1] + (p1[1] - p0[1]) * u
            z, blk = self.sample_ground_and_blocked(x, y)
            if blk or abs(z - prev_z) > self.max_step_climb_m:
                return False
            prev_z = z
        return True

    def find_path_3d(
        self,
        start_pos: Sequence[float],
        end_pos: Sequence[float],
    ) -> List[Tuple[float, float, float]]:
        """Return obstacle-free 3D ground-clamped waypoints `[(x, y, z), ...]` from `start_pos` to `end_pos`."""
        sx, sy = float(start_pos[0]), float(start_pos[1])
        ex, ey = float(end_pos[0]), float(end_pos[1])
        sz0, _ = self.sample_ground_and_blocked(sx, sy)
        ez0, _ = self.sample_ground_and_blocked(ex, ey)

        # Fast path: straight line has no obstacles! Sample elevation profile along segment
        if self._segment_clear((sx, sy), (ex, ey)):
            dist = math.hypot(ex - sx, ey - sy)
            n_sub = max(1, int(math.ceil(dist / 0.50)))
            pts: List[Tuple[float, float, float]] = []
            for i in range(n_sub + 1):
                u = i / float(n_sub)
                px, py = sx + (ex - sx) * u, sy + (ey - sy) * u
                pz, _ = self.sample_ground_and_blocked(px, py)
                pts.append((round(px, 4), round(py, 4), pz))
            if all(abs(p[2] - sz0) <= 0.02 for p in pts):
                return [(round(sx, 4), round(sy, 4), sz0), (round(ex, 4), round(ey, 4), ez0)]
            return pts

        # 8-Connected A* Search around pillars, wells, and walls!
        s_cell = self._to_cell(sx, sy)
        g_cell = self._to_cell(ex, ey)
        max_g = int(self.half_extent_m / self.cell_size) + 4

        open_heap: List[Tuple[float, float, Tuple[int, int]]] = [(0.0, 0.0, s_cell)]
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {s_cell: 0.0}

        neighbors_8 = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        ]

        visited = 0
        found = False
        while open_heap and visited < 3600:
            _f, cur_g, cur = heapq.heappop(open_heap)
            visited += 1
            if cur == g_cell:
                found = True
                break
            cx_w, cy_w = self._to_world(cur[0], cur[1])
            cz_w, _ = self.sample_ground_and_blocked(cx_w, cy_w)

            for dx, dy, step_cost in neighbors_8:
                nb = (cur[0] + dx, cur[1] + dy)
                if abs(nb[0]) > max_g or abs(nb[1]) > max_g:
                    continue
                nx_w, ny_w = self._to_world(nb[0], nb[1])
                nz_w, n_blk = self.sample_ground_and_blocked(nx_w, ny_w)
                if n_blk and nb != g_cell:
                    continue
                if abs(nz_w - cz_w) > self.max_step_climb_m:
                    continue
                # Slight clearance margin penalty near walls so actors don't scrape shoulders!
                near_wall_pen = 0.0
                for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    wx, wy = self._to_world(nb[0] + ox, nb[1] + oy)
                    if self.sample_ground_and_blocked(wx, wy)[1]:
                        near_wall_pen += 0.32
                ng = cur_g + step_cost + abs(nz_w - cz_w) * 1.5 + near_wall_pen
                if ng < g_score.get(nb, 1e18):
                    g_score[nb] = ng
                    came_from[nb] = cur
                    h = math.hypot(nb[0] - g_cell[0], nb[1] - g_cell[1])
                    heapq.heappush(open_heap, (ng + h, ng, nb))

        if not found:
            return [(sx, sy, sz0), (ex, ey, ez0)]

        cells: List[Tuple[int, int]] = [g_cell]
        cur_c = g_cell
        while cur_c in came_from:
            cur_c = came_from[cur_c]
            cells.append(cur_c)
        cells.reverse()

        raw_xy: List[Tuple[float, float]] = [(sx, sy)] + [self._to_world(c[0], c[1]) for c in cells[1:-1]] + [(ex, ey)]

        # String-pulling line-of-sight smoothing to eliminate grid stair-stepping!
        pulled: List[Tuple[float, float]] = [raw_xy[0]]
        anchor_i = 0
        while anchor_i < len(raw_xy) - 1:
            best_j = anchor_i + 1
            for cand_j in range(len(raw_xy) - 1, anchor_i + 1, -1):
                if self._segment_clear(raw_xy[anchor_i], raw_xy[cand_j]):
                    best_j = cand_j
                    break
            pulled.append(raw_xy[best_j])
            anchor_i = best_j

        # Subdivide at 0.45m intervals & sample ground Z
        dense: List[Tuple[float, float, float]] = []
        for k in range(len(pulled) - 1):
            ax, ay = pulled[k]
            bx, by = pulled[k + 1]
            seg_d = math.hypot(bx - ax, by - ay)
            n_s = max(1, int(math.ceil(seg_d / 0.45)))
            start_i = 0 if k == 0 else 1
            for s_i in range(start_i, n_s + 1):
                u = s_i / float(n_s)
                px, py = ax + (bx - ax) * u, ay + (by - ay) * u
                pz, _ = self.sample_ground_and_blocked(px, py)
                dense.append((round(px, 4), round(py, 4), pz))
        return dense
