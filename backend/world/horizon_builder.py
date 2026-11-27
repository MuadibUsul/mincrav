"""360-Degree Horizon Mountain/Citadel Ring & Instanced Background Crowd Spawner (`Songs of War` World Scale).

Solves Gap #5A — Eliminates stage-edge void leaks on wide, crane, and 360° orbit shots:
1. `ensure_360_horizon_vista`:
   - Measures the active environment's XY stage footprint and surrounds it with two lightweight
     instanced concentric voxel rings (`< 4,800` total triangles, zero collision interference):
     * Ring 1 (`R = 32m .. 64m`): Biome-matched rolling terrain skirt, distant medieval watchtowers,
       and multi-tier pagoda spruce silhouettes.
     * Ring 2 (`R = 78m .. 155m`): Towering stepped Ardonia mountain peaks (`16m .. 44m` tall) catching
       volumetric mist and crepuscular God-Ray rims!
2. `spawn_instanced_background_crowd`:
   - Spawns lightweight phase-staggered background sentinels/villagers along battlements or streets.

Pure Python stdlib + `bpy / bmesh / mathutils` — 100% safe inside isolated Blender 5.3!
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Sequence, Tuple


def _make_horizon_mat(bpy_mod: Any, name: str, rgba: Tuple[float, float, float, float], roughness: float = 0.88) -> Any:
    m = bpy_mod.data.materials.get(name)
    if m is not None:
        return m
    m = bpy_mod.data.materials.new(name=name)
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
    m["vas_ao_upgraded"] = True
    return m


def ensure_360_horizon_vista(
    bpy_mod: Any,
    scene: Any,
    env_asset_id: str,
    preset_id: str = "epic_godrays",
    weather: str = "clear",
) -> int:
    """Surround any indoor-exterior or outdoor voxel stage with a 360° mid/far mountain & citadel horizon."""
    env_low = (env_asset_id or "").lower()
    # Skip enclosed pure interior rooms (`dungeon`, `tavern_interior`, `throne_room`, `library`) so walls aren't wrapped unnecessarily
    if any(k in env_low for k in ("dungeon", "interior", "cave", "crypt")) or preset_id == "interior_red_glow":
        return 0

    import bmesh  # type: ignore[import-not-found]
    from mathutils import Matrix  # type: ignore[import-not-found]

    is_snow = weather == "snow" or preset_id == "snow_overcast" or "snow" in env_low
    is_night = preset_id in ("night_rain", "interior_red_glow", "interior_lantern", "end_void") or weather == "embers"
    is_alpha = preset_id == "alpha_chiaroscuro"

    ground_col = (0.78, 0.84, 0.90, 1.0) if is_snow else ((0.10, 0.16, 0.10, 1.0) if is_alpha else ((0.14, 0.20, 0.14, 1.0) if not is_night else (0.09, 0.12, 0.11, 1.0)))
    rock_col = (0.20, 0.23, 0.24, 1.0) if is_alpha else ((0.28, 0.31, 0.36, 1.0) if not is_night else (0.14, 0.16, 0.20, 1.0))
    snow_cap_col = (0.42, 0.50, 0.46, 1.0) if is_alpha else ((0.86, 0.90, 0.96, 1.0) if (is_snow or not is_night) else (0.30, 0.36, 0.46, 1.0))
    pine_col = (0.08, 0.19, 0.12, 1.0) if is_alpha else ((0.10, 0.22, 0.14, 1.0) if not is_snow else (0.22, 0.34, 0.32, 1.0))

    m_skirt = _make_horizon_mat(bpy_mod, "VAS_Horizon_Ground", ground_col, roughness=0.92)
    m_rock = _make_horizon_mat(bpy_mod, "VAS_Horizon_Cliff", rock_col, roughness=0.88)
    m_cap = _make_horizon_mat(bpy_mod, "VAS_Horizon_PeakCap", snow_cap_col, roughness=0.78)
    m_pine = _make_horizon_mat(bpy_mod, "VAS_Horizon_Pine", pine_col, roughness=0.86)

    # Measure stage horizontal radius so Ring 1 starts safely outside existing set geometry!
    max_stage_r = 22.0
    for o in scene.objects:
        if o.type == "MESH" and not o.name.startswith("Weather_"):
            loc = o.location
            r_xy = math.hypot(float(loc.x), float(loc.y)) + max(float(o.dimensions.x), float(o.dimensions.y)) * 0.5
            if r_xy < 65.0:
                max_stage_r = max(max_stage_r, r_xy)

    r_inner = max(26.0, min(42.0, max_stage_r + 2.5))
    rng = random.Random(4099 + sum(ord(c) for c in env_low))

    # Build 1: Outer Ground Skirt Ring (`Z_top = -0.58m`, slightly below stage floor `0.0m` so zero Z-fighting!)
    skirt_mesh = bpy_mod.data.meshes.new("VAS_Horizon_SkirtMesh")
    bm_s = bmesh.new()
    n_sec = 24
    for i in range(n_sec):
        ang = (2.0 * math.pi * i) / n_sec
        rad = r_inner + 46.0
        w_arc = (2.0 * math.pi * rad / n_sec) * 1.18
        ret = bmesh.ops.create_cube(bm_s, size=1.0)
        vs = ret["verts"]
        bmesh.ops.scale(bm_s, vec=(w_arc, 92.0, 1.2), verts=vs)
        bmesh.ops.rotate(bm_s, cent=(0.0, 0.0, 0.0), matrix=Matrix.Rotation(ang, 3, "Z"), verts=vs)
        bmesh.ops.translate(bm_s, vec=(math.sin(ang) * rad, math.cos(ang) * rad, -1.18), verts=vs)
    bm_s.to_mesh(skirt_mesh)
    bm_s.free()
    skirt_mesh.materials.append(m_skirt)
    skirt_obj = bpy_mod.data.objects.new("VAS_Horizon_Skirt", skirt_mesh)
    skirt_obj["semantic_role"] = "horizon_vista"
    scene.collection.objects.link(skirt_obj)

    # Build 2: Reusable Stepped Voxel Mountain Peak Archetype Mesh (instanced 20x around 360°!)
    peak_mesh = bpy_mod.data.meshes.new("VAS_Horizon_PeakArchetype")
    bm_p = bmesh.new()
    # Slot 0 = cliff rock, Slot 1 = snow/mist ridge cap
    tiers_p = [
        (0.0, 0.0, 5.0, 26.0, 22.0, 10.0, 0),
        (1.2, -0.8, 13.5, 18.0, 15.5, 9.0, 0),
        (-0.8, 0.6, 21.0, 11.5, 10.5, 7.5, 0),
        (-0.4, 0.4, 26.5, 7.2, 6.8, 5.2, 1),
        (0.0, 0.2, 30.2, 3.8, 3.8, 3.4, 1),
    ]
    for ox, oy, oz, sx, sy, sz, m_slot in tiers_p:
        ret = bmesh.ops.create_cube(bm_p, size=1.0)
        vs = ret["verts"]
        bmesh.ops.scale(bm_p, vec=(sx, sy, sz), verts=vs)
        bmesh.ops.translate(bm_p, vec=(ox, oy, oz), verts=vs)
        for f in bm_p.faces:
            if all(v in vs for v in f.verts):
                f.material_index = m_slot
    bm_p.to_mesh(peak_mesh)
    bm_p.free()
    peak_mesh.materials.append(m_rock)
    peak_mesh.materials.append(m_cap)

    # Build 3: Reusable Mid-Ground Citadel Watchtower + Spruce Cluster Archetype!
    mid_mesh = bpy_mod.data.meshes.new("VAS_Horizon_MidCluster")
    bm_m = bmesh.new()
    # Rolling hill base + distant battlement watchtower + 2 spruce silhouettes
    parts_m = [
        (0.0, 0.0, 1.8, 16.0, 12.0, 3.8, 0),    # Hill terrace
        (-3.2, 0.5, 6.2, 3.4, 3.4, 6.8, 0),     # Distant stone watchtower
        (-3.2, 0.5, 9.9, 4.0, 4.0, 0.8, 0),     # Battlement crown
        (3.2, -0.8, 5.5, 3.2, 3.2, 4.2, 1),     # Pagoda spruce lower
        (3.2, -0.8, 8.2, 2.0, 2.0, 3.2, 1),     # Pagoda spruce upper
    ]
    for ox, oy, oz, sx, sy, sz, m_slot in parts_m:
        ret = bmesh.ops.create_cube(bm_m, size=1.0)
        vs = ret["verts"]
        bmesh.ops.scale(bm_m, vec=(sx, sy, sz), verts=vs)
        bmesh.ops.translate(bm_m, vec=(ox, oy, oz), verts=vs)
        for f in bm_m.faces:
            if all(v in vs for v in f.verts):
                f.material_index = m_slot
    bm_m.to_mesh(mid_mesh)
    bm_m.free()
    mid_mesh.materials.append(m_rock)
    mid_mesh.materials.append(m_pine)

    spawned = 1
    # Ring 1: 14 Mid-Ground Hill/Watchtower/Pine Clusters (`R = r_inner + 14..26m`)
    for k in range(14):
        ang = (2.0 * math.pi * k) / 14.0 + rng.uniform(-0.08, 0.08)
        rad = r_inner + rng.uniform(14.0, 26.0)
        inst = bpy_mod.data.objects.new(f"VAS_Horizon_Mid_{k:02d}", mid_mesh)
        inst["semantic_role"] = "horizon_vista"
        inst.location = (math.sin(ang) * rad, math.cos(ang) * rad, -0.6)
        inst.rotation_euler = (0.0, 0.0, -ang + rng.uniform(-0.4, 0.4))
        sc = rng.uniform(0.85, 1.30)
        inst.scale = (sc, sc, rng.uniform(0.80, 1.25))
        scene.collection.objects.link(inst)
        spawned += 1

    # Ring 2: 20 Far-Ground Towering Mountain Peaks (`R = 88..142m`) — leaves a subtle valley saddle at `+Y` so sun God-Rays stream through!
    for k in range(20):
        ang = (2.0 * math.pi * k) / 20.0 + rng.uniform(-0.06, 0.06)
        rad = rng.uniform(92.0, 138.0)
        # Keep `+Y` sun gate slightly lower (`0.62x`) so low-angle God-Rays shine cleanly between twin peaks!
        sun_gate_dip = 0.58 if abs(math.sin(ang)) < 0.24 and math.cos(ang) > 0.7 else 1.0
        inst = bpy_mod.data.objects.new(f"VAS_Horizon_Peak_{k:02d}", peak_mesh)
        inst["semantic_role"] = "horizon_vista"
        inst.location = (math.sin(ang) * rad, math.cos(ang) * rad, -1.2)
        inst.rotation_euler = (0.0, 0.0, -ang + rng.uniform(-0.5, 0.5))
        inst.scale = (rng.uniform(1.1, 1.65), rng.uniform(1.0, 1.5), rng.uniform(0.85, 1.48) * sun_gate_dip)
        scene.collection.objects.link(inst)
        spawned += 1

    return spawned


def spawn_instanced_background_crowd(
    bpy_mod: Any,
    scene: Any,
    crowd_specs: Sequence[Dict[str, Any]],
    fps: int,
    frame_end: int,
    bind_action_fn: Callable[[Any, Any], None],
    new_fcurve_fn: Callable[[Any, str, int], Any],
) -> int:
    """Spawn ultra-lightweight instanced voxel background sentinels/villagers with staggered breathing & patrol!"""
    if not crowd_specs:
        return 0

    import bmesh  # type: ignore[import-not-found]

    # Single 4-box silhouette sentinel mesh shared across all crowd instances!
    c_mesh = bpy_mod.data.meshes.new("VAS_CrowdSentinelMesh")
    bm = bmesh.new()
    for oz, sx, sy, sz in (
        (0.34, 0.42, 0.24, 0.68),  # Legs
        (1.02, 0.48, 0.28, 0.68),  # Armored Torso
        (1.56, 0.44, 0.44, 0.44),  # Helm Head
        (1.35, 0.05, 0.05, 2.25),  # Upright Halberd Spear (`X_off` applied below)
    ):
        ret = bmesh.ops.create_cube(bm, size=1.0)
        vs = ret["verts"]
        bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=vs)
        bmesh.ops.translate(bm, vec=(0.30 if sz > 1.5 else 0.0, 0.0, oz), verts=vs)
    bm.to_mesh(c_mesh)
    bm.free()
    c_mat = _make_horizon_mat(bpy_mod, "VAS_CrowdArmorMat", (0.18, 0.21, 0.26, 1.0), roughness=0.55)
    c_mesh.materials.append(c_mat)

    count = 0
    for idx, sp in enumerate(crowd_specs):
        pos = sp.get("position") or [0.0, 8.0, 0.0]
        patrol_dx = float(sp.get("patrol_dx", 0.0))
        yaw_deg = float(sp.get("yaw_deg", 180.0))
        obj = bpy_mod.data.objects.new(f"VAS_CrowdActor_{idx:02d}", c_mesh)
        obj["semantic_role"] = "background_crowd"
        obj.location = (float(pos[0]), float(pos[1]), float(pos[2]))
        obj.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
        scene.collection.objects.link(obj)

        act = bpy_mod.data.actions.new(name=f"VAS_CrowdAct_{idx:02d}")
        fc_x = new_fcurve_fn(act, "location", 0)
        fc_z = new_fcurve_fn(act, "location", 2)
        phase = idx * 1.37
        for f in range(1, frame_end + 1, 4):
            t = (f - 1) / float(max(12, fps))
            bob = 0.025 * abs(math.sin(t * 4.2 + phase)) if abs(patrol_dx) > 0.05 else 0.012 * math.sin(t * 1.8 + phase)
            px = float(pos[0]) + patrol_dx * (f - 1) / float(max(1, frame_end - 1))
            fc_x.keyframe_points.insert(float(f), px).interpolation = "LINEAR"
            fc_z.keyframe_points.insert(float(f), float(pos[2]) + bob).interpolation = "BEZIER"
        bind_action_fn(obj, act)
        count += 1

    return count
