"""Build & Register `herobrine_him_v2`, `steve_miner_v2` & `veteran_hunter_v2` (`voxel_humanoid_v2`).

Executed inside portable Blender 5.3.0:
    ./runtime/blender/blender.exe --background --factory-startup --python-exit-code 1 \
        --python backend/rig_factory/build_herobrine_cast_v2.py

Features:
1. `herobrine_him_v2`: Classic cyan-teal tunic & deep indigo trousers, weathered ominous dark trim,
   3-bone dark shadow cloak, and recessed 3D eye sockets filled with **pure featureless blazing white
   emissive eyes** (`Emission = (0.94, 0.98, 1.0)`, `Strength = 28.0`, zero dark pupil) + head-locked
   supernatural cyan-white face-glow `POINT` light!
2. `steve_miner_v2`: Expressive protagonist miner/explorer (iconic cyan shirt, indigo-denim trousers,
   chestnut 3D hair, sapphire-blue pupils + dual catchlights, leather explorer belt & diagonal baldric,
   full 12 Phoneme/Emotion ShapeKeys).
3. `veteran_hunter_v2`: Grizzled lore woodsman/narrator (dark pine-leather coat, ash-silver hair &
   3D sculpted voxel beard, amber-gold eyes, forest cloak, full 12 Phoneme/Emotion ShapeKeys).

100% pure Python stdlib + `bpy / bmesh / mathutils` inside Blender 5.3!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.rig_factory.recessed_face_v2 import (
    _render_asset_thumb,
    _sha256_file,
    build_voxel_humanoid_v2,
)


def _customize_herobrine_emissive_eyes(blend_path: Path, asset_id: str = "herobrine_him_v2") -> None:
    """Convert Herobrine's recessed eyes into iconic featureless blazing white emissive beacons + subtle aura light."""
    import bpy  # type: ignore[import-not-found]
    from mathutils import Matrix  # type: ignore[import-not-found]

    from backend.ber.build_p0_assets import PX, make_flat_mat

    bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
    col = bpy.data.collections.get(f"Char_{asset_id}") or bpy.context.scene.collection
    arm = bpy.data.objects.get(f"{asset_id}_rig")

    # Remove dark PupilCore & small catchlights so the entire recessed eye socket blazes pure white!
    to_remove = [
        o
        for o in list(bpy.data.objects)
        if any(tag in o.name for tag in ("_PupilCore_", "_SparkHi_", "_SparkLo_"))
    ]
    for o in to_remove:
        bpy.data.objects.remove(o, do_unlink=True)

    him_eye_mat = make_flat_mat(
        f"{asset_id}_BlazingWhiteEyes",
        (0.96, 0.99, 1.0, 1.0),
        roughness=0.04,
        emission_rgba=(0.93, 0.98, 1.0, 1.0),
        emission_strength=28.0,
    )

    for o in bpy.data.objects:
        if any(tag in o.name for tag in ("_ScleraL", "_ScleraR", "_Iris_L", "_Iris_R")) and o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(him_eye_mat)

    # Add subtle supernatural head-bone-parented point light right in front of the recessed eyes
    # so HIM's eyes visibly illuminate his own brow ridge and nearby fog!
    if arm is not None and "head" in arm.data.bones:
        ld = bpy.data.lights.new(f"{asset_id}_EyeAura", type="POINT")
        ld.energy = 3.2
        ld.color = (0.80, 0.93, 1.0)
        ld.shadow_soft_size = 0.09
        lo = bpy.data.objects.new(f"{asset_id}_EyeAura", ld)
        lo.location = (0.0, 4.75 * PX, 27.60 * PX)
        col.objects.link(lo)
        bpy.context.view_layer.update()
        w = lo.matrix_world.copy()
        lo.parent = arm
        lo.parent_type = "BONE"
        lo.parent_bone = "head"
        bn = arm.data.bones["head"]
        lo.matrix_parent_inverse = (
            arm.matrix_world @ bn.matrix_local @ Matrix.Translation((0.0, bn.length, 0.0))
        ).inverted()
        lo.matrix_world = w

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))


def _add_veteran_hunter_beard(blend_path: Path, asset_id: str = "veteran_hunter_v2") -> None:
    """Add sculpted 3D voxel jawline beard & weathered scar/hood rim onto `veteran_hunter_v2`."""
    import bpy  # type: ignore[import-not-found]

    from backend.ber.build_p0_assets import _add_plain_bone_part, make_flat_mat

    bpy.ops.wm.open_mainfile(filepath=str(blend_path.resolve()))
    col = bpy.data.collections.get(f"Char_{asset_id}") or bpy.context.scene.collection
    arm = bpy.data.objects.get(f"{asset_id}_rig")
    if arm is not None:
        beard_mat = make_flat_mat(f"{asset_id}_BeardVoxel", (0.28, 0.26, 0.24, 1.0), roughness=0.82)
        # Jawline sideburns & chin beard framing the recessed mouth without blocking ShapeKey lips!
        _add_plain_bone_part(f"{asset_id}_BeardChin", (0.0, 4.10, 24.32), (4.20, 0.44, 0.72), beard_mat, arm, "head", col)
        _add_plain_bone_part(f"{asset_id}_BeardSideL", (-2.85, 4.08, 25.25), (1.85, 0.40, 2.35), beard_mat, arm, "head", col)
        _add_plain_bone_part(f"{asset_id}_BeardSideR", (2.85, 4.08, 25.25), (1.85, 0.40, 2.35), beard_mat, arm, "head", col)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()))


def register_herobrine_legend_cast() -> None:
    from backend.ber.pixel_textures import build_block_textures
    from backend.ber.render_thumbnails import render_character_thumb

    pbr = build_block_textures()
    c_dir = PROJECT_ROOT / "assets" / "characters"
    t_dir = PROJECT_ROOT / "assets" / "thumbnails"

    cast_specs = [
        (
            "herobrine_him_v2",
            (192, 146, 118),
            ((0.06, 0.42, 0.48, 1.0), (0.09, 0.52, 0.58, 1.0)),  # Classic weathered cyan tunic
            ((0.12, 0.13, 0.36, 1.0), (0.16, 0.18, 0.46, 1.0)),  # Deep indigo trousers
            (0.16, 0.10, 0.07, 1.0),                              # Dark brown voxel hair
            (0.96, 0.99, 1.0),                                    # Pure blazing white eyes
            True,
            (0.06, 0.07, 0.11, 1.0),                              # Ominous abyssal shadow cloak
            "light_hero",
            "mythic_entity",
            ["herobrine", "him", "legend", "boss", "entity", "glowing_eyes", "v2", "expressive", "cape"],
        ),
        (
            "steve_miner_v2",
            (214, 166, 134),
            ((0.08, 0.56, 0.64, 1.0), (0.12, 0.68, 0.76, 1.0)),  # Iconic bright cyan explorer shirt
            ((0.16, 0.19, 0.50, 1.0), (0.22, 0.25, 0.60, 1.0)),  # Classic indigo-denim pants
            (0.24, 0.15, 0.09, 1.0),                              # Chestnut brown 3D hair
            (0.22, 0.46, 0.94),                                   # Sapphire-indigo eyes + catchlights
            False,
            (0.14, 0.28, 0.54, 1.0),
            "light_hero",
            "explorer_hero",
            ["steve", "miner", "explorer", "protagonist", "hero", "v2", "expressive"],
        ),
        (
            "veteran_hunter_v2",
            (206, 160, 130),
            ((0.15, 0.22, 0.14, 1.0), (0.21, 0.30, 0.19, 1.0)),  # Weathered pine-leather coat
            ((0.13, 0.12, 0.11, 1.0), (0.18, 0.17, 0.16, 1.0)),  # Dark charcoal boots/trousers
            (0.36, 0.34, 0.32, 1.0),                              # Grizzled ash-silver hair
            (0.92, 0.66, 0.18),                                   # Piercing amber eyes
            True,
            (0.13, 0.18, 0.12, 1.0),                              # Forest ranger cloak
            "light_hero",
            "ranger_agile",
            ["hunter", "woodsman", "veteran", "ranger", "lore", "v2", "expressive", "cape"],
        ),
    ]

    manifests: List[Dict[str, Any]] = []
    for aid, st, jc, pc, hc, er, cape, crgba, astyle, arch, tags in cast_specs:
        bp = c_dir / aid / f"{aid}.blend"
        build_voxel_humanoid_v2(bp, aid, st, jc, pc, hc, er, cape, crgba, astyle, pbr)
        if aid == "herobrine_him_v2":
            _customize_herobrine_emissive_eyes(bp, aid)
        elif aid == "veteran_hunter_v2":
            _add_veteran_hunter_beard(bp, aid)

        try:
            render_character_thumb(bp, t_dir / f"{aid}.png")
        except Exception:
            _render_asset_thumb(bp, t_dir / f"{aid}.png", is_prop=False)

        caps = [
            "locomotion",
            "facial_rig",
            "recessed_face_v2",
            "viseme_shapekeys",
            "weapon_sockets",
            "articulated_hands",
        ]
        if cape:
            caps.append("spring_cape")
        if aid == "herobrine_him_v2":
            caps.append("emissive_eyes")

        manifests.append(
            {
                "asset_id": aid,
                "type": "character",
                "version": "2.0.0",
                "uri": f"asset://characters/{aid}@2.0.0",
                "file_path": bp.relative_to(PROJECT_ROOT).as_posix(),
                "format": "blend",
                "content_sha256": _sha256_file(bp),
                "rig_profile": "voxel_humanoid_v2",
                "archetype": arch,
                "bounds_m": [0.92, 0.62, 1.88],
                "capabilities": caps,
                "dependencies": [],
                "anchors": {
                    "hand_r": {"bone": "forearm_r", "position": [0.34, 0.0, 0.68]},
                    "hand_l": {"bone": "forearm_l", "position": [-0.34, 0.0, 0.68]},
                    "back": {"bone": "torso", "position": [0.0, -0.14, 1.18]},
                    "head": {"bone": "head", "position": [0.0, 0.0, 1.60]},
                },
                "tags": tags,
                "license": {"type": "CC0-1.0", "commercial_use": True},
                "provenance": {
                    "source": "herobrine_legend_v2_foundry",
                    "author": "Voxel Animation Studio",
                    "evidence_uri": "local://build_herobrine_cast_v2",
                },
            }
        )

    reg_dir = PROJECT_ROOT / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    for m in manifests:
        (reg_dir / f"{m['asset_id']}.manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    idx_path = reg_dir / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    new_ids = {m["asset_id"] for m in manifests}
    idx_data["assets"] = [a for a in idx_data.get("assets", []) if a.get("asset_id") not in new_ids] + manifests
    idx_path.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")
    print(f"HEROBRINE_CAST_V2_READY: added={len(manifests)} total={len(idx_data['assets'])}", flush=True)


if __name__ == "__main__":
    register_herobrine_legend_cast()
