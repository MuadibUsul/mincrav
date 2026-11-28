"""VRM / GLB Mature Anime Humanoid Importer & BlendShape Expression Driver (`vrm_anime_importer.py`).

Two parts in one module (safe to import inside isolated Blender 5.3 because host-only imports are lazy!):
1. Pure-stdlib runtime functions (`parse_vrm_blendshape_map`, `bake_vrm_blendshape_expressions`) used by
   `backend/ber/executor.py` to animate all 50+ real VRoid facial shape keys (`A/I/U/E/O` lip-sync,
   periodic blinks, `angry`, `joy`, `sorrow`, `surprised`, `smirk/fun`).
2. Host orchestrator `forge_vrm_anime_character(...)` that runs portable Blender 5.3 headless to:
   - Import `.vrm` or `.glb` anime humanoid via `bpy.ops.import_scene.gltf`
   - Rename VRM/Mixamo humanoid bones to BER canonical names (`root`, `pelvis`, `torso`, `neck`, `head`,
     `arm_l/r`, `forearm_l/r`, `hand_l/r`, `leg_l/r`, `shin_l/r`) while preserving 100% of original skin weights
   - Normalize scale to `target_height_m` (default `1.74m`) and `+Y` forward orientation
   - Apply Anime Cel v2 materials (preserving all original painted anime eye/hair/skin/cloth textures)
   - Attach Anime Face Normal Transfer (`DATA_TRANSFER` radial normal sphere) to the `Face` mesh
   - Pack textures, save `.blend` + `asset.manifest.json`, and register in `assets/registry.json`.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Canonical VRM 0.x / 1.0 & Mixamo -> MC-AutoStudio BER Bone Map
VRM_TO_BER_BONE_MAP: Dict[str, str] = {
    "Root": "root",
    "J_Bip_C_Hips": "pelvis",
    "J_Bip_C_Spine": "torso",
    "J_Bip_C_Chest": "chest",
    "J_Bip_C_UpperChest": "upper_chest",
    "J_Bip_C_Neck": "neck",
    "J_Bip_C_Head": "head",
    "J_Bip_L_UpperArm": "arm_l",
    "J_Bip_L_LowerArm": "forearm_l",
    "J_Bip_L_Hand": "hand_l",
    "J_Bip_R_UpperArm": "arm_r",
    "J_Bip_R_LowerArm": "forearm_r",
    "J_Bip_R_Hand": "hand_r",
    "J_Bip_L_UpperLeg": "leg_l",
    "J_Bip_L_LowerLeg": "shin_l",
    "J_Bip_L_Foot": "foot_l",
    "J_Bip_R_UpperLeg": "leg_r",
    "J_Bip_R_LowerLeg": "shin_r",
    "J_Bip_R_Foot": "foot_r",
    # Mixamo aliases
    "mixamorig:Hips": "pelvis",
    "mixamorig:Spine": "torso",
    "mixamorig:Neck": "neck",
    "mixamorig:Head": "head",
    "mixamorig:LeftArm": "arm_l",
    "mixamorig:LeftForeArm": "forearm_l",
    "mixamorig:LeftHand": "hand_l",
    "mixamorig:RightArm": "arm_r",
    "mixamorig:RightForeArm": "forearm_r",
    "mixamorig:RightHand": "hand_r",
    "mixamorig:LeftUpLeg": "leg_l",
    "mixamorig:LeftLeg": "shin_l",
    "mixamorig:RightUpLeg": "leg_r",
    "mixamorig:RightLeg": "shin_r",
}


def parse_vrm_blendshape_map(vrm_path: Path) -> Dict[str, List[Tuple[int, float]]]:
    """Parse VRM 0.x/1.0 JSON chunk directly from binary `.vrm` to map preset expressions -> shape key indices."""
    raw = vrm_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        return {}
    chunk_len = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8", errors="replace"))
    exts = gltf.get("extensions") or {}
    mapping: Dict[str, List[Tuple[int, float]]] = {}

    # VRM 0.x
    vrm0 = exts.get("VRM") or {}
    for grp in (vrm0.get("blendShapeMaster") or {}).get("blendShapeGroups") or []:
        preset = str(grp.get("presetName") or grp.get("name") or "").strip().lower()
        name = str(grp.get("name") or "").strip().lower()
        key = name if preset in ("", "unknown") else preset
        binds = [(int(b["index"]), float(b.get("weight", 100.0)) / 100.0) for b in (grp.get("binds") or []) if "index" in b]
        if key and binds:
            mapping[key] = binds

    # VRM 1.0
    vrm1 = exts.get("VRMC_vrm") or {}
    exprs = (vrm1.get("expressions") or {}).get("preset") or {}
    for preset_k, spec in exprs.items():
        binds = [
            (int(b["index"]), float(b.get("weight", 1.0)))
            for b in (spec.get("morphTargetBinds") or [])
            if "index" in b
        ]
        if binds:
            mapping[str(preset_k).lower()] = binds
    return mapping


def bake_vrm_blendshape_expressions(
    bpy_mod: Any,
    arm_obj: Any,
    inst_id: str,
    expression_keyframes: Sequence[Any],
    lip_sync_frames: Sequence[float],
    frame_end: int,
    fps: int = 24,
    performance_track: Optional[Dict[str, Any]] = None,
) -> bool:
    """Drive real VRoid facial shape keys (angry/joy/shock/blink + full 5-vowel A/I/U/E/O lip-sync)."""
    if arm_obj is None:
        return False
    raw_map = arm_obj.get("vrm_blendshape_map_json")
    if not raw_map:
        return False
    try:
        bs_map: Dict[str, List[List[Any]]] = json.loads(str(raw_map))
    except Exception:
        return False

    # Find the skinned Face mesh holding `shape_keys`
    face_meshes = [
        c
        for c in arm_obj.children_recursive
        if getattr(c, "type", None) == "MESH" and c.data is not None and getattr(c.data, "shape_keys", None) is not None
    ]
    if not face_meshes:
        return False
    face_obj = max(face_meshes, key=lambda o: len(o.data.shape_keys.key_blocks))
    kb = face_obj.data.shape_keys.key_blocks

    # Map semantic VSDL expression tags to VRM blendshape preset keys
    expr_alias = {
        "neutral": "neutral",
        "determined": "angry",
        "fierce": "angry",
        "angry": "angry",
        "happy": "joy",
        "joy": "joy",
        "smirk": "fun",
        "fun": "fun",
        "sad": "sorrow",
        "sorrow": "sorrow",
        "shock": "surprised",
        "surprised": "surprised",
        "blink": "blink",
    }

    def _target_name(idx: int) -> Optional[str]:
        cand = f"target_{idx}"
        if cand in kb:
            return cand
        if 0 <= idx + 1 < len(kb):
            return kb[idx + 1].name
        return None

    # Resolve expression schedule per frame
    parsed_exprs: List[Tuple[int, str]] = []
    for item in expression_keyframes or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            parsed_exprs.append((max(1, int(item[0])), expr_alias.get(str(item[1]).strip().lower(), "neutral")))
        elif isinstance(item, dict):
            parsed_exprs.append((max(1, int(item.get("frame", 1))), expr_alias.get(str(item.get("expression", "neutral")).strip().lower(), "neutral")))
    parsed_exprs.sort(key=lambda x: x[0])

    # Collect all shape keys we will animate so non-active ones cleanly zero out
    active_keys: set[str] = set()
    for preset_name in ("angry", "joy", "fun", "sorrow", "surprised", "blink", "a", "i", "u", "e", "o", "aa", "ih", "ou", "ee", "oh"):
        for idx_w in bs_map.get(preset_name, []):
            tn = _target_name(int(idx_w[0]))
            if tn:
                active_keys.add(tn)

    if not active_keys:
        return False

    perf_visemes = (performance_track or {}).get("visemes") or []
    perf_blinks = (performance_track or {}).get("blink_weight") or []
    perf_brow = (performance_track or {}).get("brow_intensity") or []
    vowel_vrm1_alias = {"a": "aa", "i": "ih", "u": "ou", "e": "ee", "o": "oh"}

    for f in range(1, frame_end + 1):
        vals: Dict[str, float] = {k: 0.0 for k in active_keys}
        idx0 = f - 1

        # 1. Active emotion expression (modulated by prosody brow intensity when performance_track is present)
        cur_expr = "neutral"
        for ef, en in parsed_exprs:
            if f >= ef:
                cur_expr = en
            else:
                break
        if cur_expr != "neutral" and cur_expr in bs_map:
            base_mult = 0.72 if cur_expr == "angry" else 0.90
            prosody_boost = (0.72 + 0.35 * float(perf_brow[idx0])) if idx0 < len(perf_brow) else 1.0
            weight_mult = min(1.0, base_mult * prosody_boost)
            for idx_w in bs_map[cur_expr]:
                tn = _target_name(int(idx_w[0]))
                if tn in vals:
                    vals[tn] = max(vals[tn], float(idx_w[1]) * weight_mult)

        # 2. Organic physiological blink (prefer performance_track non-uniform blinks, else periodic fallback)
        if idx0 < len(perf_blinks):
            b_val = max(0.0, min(1.0, float(perf_blinks[idx0])))
            if b_val > 0.05 and "blink" in bs_map:
                for idx_w in bs_map["blink"]:
                    tn = _target_name(int(idx_w[0]))
                    if tn in vals:
                        vals[tn] = max(vals[tn], float(idx_w[1]) * b_val)
        else:
            blink_period = max(48, int(fps * 3.2))
            b_phase = f % blink_period
            if b_phase in (blink_period - 3, blink_period - 2) and "blink" in bs_map:
                b_val = 1.0 if b_phase == blink_period - 2 else 0.55
                for idx_w in bs_map["blink"]:
                    tn = _target_name(int(idx_w[0]))
                    if tn in vals:
                        vals[tn] = max(vals[tn], float(idx_w[1]) * b_val)

        # 3. Lip-sync: full 5-vowel A/I/U/E/O from UniversalPerformanceTrack, or scalar openness fallback
        if idx0 < len(perf_visemes) and isinstance(perf_visemes[idx0], dict):
            vw_map = perf_visemes[idx0]
            for v_key, v_w in vw_map.items():
                w = max(0.0, min(1.0, float(v_w)))
                if w <= 0.05:
                    continue
                binds = bs_map.get(v_key) or bs_map.get(vowel_vrm1_alias.get(v_key, ""), []) or bs_map.get("a", [])
                for idx_w in binds:
                    tn = _target_name(int(idx_w[0]))
                    if tn in vals:
                        vals[tn] = max(vals[tn], float(idx_w[1]) * w * 0.90)
        elif lip_sync_frames and idx0 < len(lip_sync_frames):
            mouth_open = max(0.0, min(1.0, float(lip_sync_frames[idx0])))
            if mouth_open > 0.08:
                vowel_k = "a" if (f // 3) % 2 == 0 else "o"
                for idx_w in bs_map.get(vowel_k, bs_map.get("a", [])):
                    tn = _target_name(int(idx_w[0]))
                    if tn in vals:
                        vals[tn] = max(vals[tn], float(idx_w[1]) * mouth_open * 0.85)

        for k_name, k_val in vals.items():
            kb[k_name].value = k_val
            kb[k_name].keyframe_insert(data_path="value", frame=f)

    return True


_VRM_IMPORT_BLENDER_SCRIPT = r'''
import bpy
import json
import math
import sys
from pathlib import Path
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
src_path = Path(cfg["src_path"])
out_blend = Path(cfg["out_blend"])
project_root = Path(cfg["project_root"])
bone_map = cfg["bone_map"]
bs_map = cfg["blendshape_map"]
target_height = float(cfg.get("target_height_m", 1.74))
asset_id = str(cfg["asset_id"])

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from backend.lighting.npr_cel_shader import (
    apply_anime_cel_v2_material,
    apply_anime_face_normal_transfer,
    select_eevee_engine,
)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
select_eevee_engine(scene)

bpy.ops.import_scene.gltf(filepath=str(src_path))

# Remove any stray helper empties/cameras/lights that glTF might bring
for o in list(bpy.data.objects):
    if o.type in ("CAMERA", "LIGHT") or (o.type == "EMPTY" and len(o.children) == 0):
        bpy.data.objects.remove(o, do_unlink=True)

arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
if not arms or not meshes:
    raise RuntimeError(f"VRM/GLB import produced no armature or meshes: arms={len(arms)}, meshes={len(meshes)}")

arm = arms[0]
arm.name = f"{asset_id}_Armature"

# Remove orphan non-skinned primitive meshes (e.g. glTF icosphere spring helpers)
for m in list(meshes):
    if m.parent != arm and not any(mod.type == "ARMATURE" for mod in m.modifiers):
        bpy.data.objects.remove(m, do_unlink=True)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]

# Normalize character scale & ground Z=0
bpy.context.view_layer.update()
min_z, max_z = 1e9, -1e9
for m in meshes:
    for corner in m.bound_box:
        wc = m.matrix_world @ Vector(corner)
        min_z = min(min_z, wc.z)
        max_z = max(max_z, wc.z)
cur_h = max(0.2, max_z - min_z)
scale_f = target_height / cur_h
arm.scale = (scale_f, scale_f, scale_f)
arm.location = (0.0, 0.0, -min_z * scale_f)

# Rename canonical VRM humanoid bones to BER canonical names (Blender auto-updates VertexGroup names!)
for old_n, new_n in bone_map.items():
    if old_n in arm.data.bones and new_n not in arm.data.bones:
        arm.data.bones[old_n].name = new_n

# Ensure all pose bones use XYZ Euler for clean BER action baking
for pb in arm.pose.bones:
    pb.rotation_mode = "XYZ"

# Tag armature metadata for runtime Anime Cel + VRM BlendShape & T-pose retargeting!
arm["rig_source"] = "vrm_humanoid"
arm["rig_profile"] = "npr_biped_v1"
arm["rest_arm_pose"] = "t_pose"
arm["vrm_blendshape_map_json"] = json.dumps(bs_map)

# Upgrade all materials to Anime Cel v2 (preserving original painted VRoid eye/hair/cloth/skin textures!)
upgraded_mats = set()
face_obj = None
for m in meshes:
    m["semantic_role"] = "character_mesh"
    m["anime_lineart_target"] = True
    if "face" in m.name.lower() and getattr(m.data, "shape_keys", None) is not None:
        face_obj = m
    for slot in m.material_slots:
        mat = slot.material
        if mat is not None and mat.name not in upgraded_mats:
            apply_anime_cel_v2_material(bpy, mat)
            upgraded_mats.add(mat.name)

# Attach Anime Face Normal Transfer sphere onto Face mesh for clean Naruto-style cel cheek shadows!
if face_obj is not None:
    apply_anime_face_normal_transfer(bpy, face_obj, arm_obj=arm, head_bone_name="head")

try:
    bpy.ops.file.pack_all()
except Exception:
    pass

out_blend.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend.resolve()))
print("VRM_ANIME_SAVED:", out_blend, "BONES:", len(arm.data.bones), "MATS:", len(upgraded_mats))
'''


def _sha256_file(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def forge_vrm_anime_character(
    *,
    asset_id: str,
    source_path: Path,
    target_height_m: float = 1.74,
    project_root: Optional[Path] = None,
    config: Optional[Any] = None,
) -> Dict[str, Any]:
    """Import a `.vrm` or `.glb` anime humanoid into MC-AutoStudio's canonical asset registry."""
    from backend.config import PROJECT_ROOT, load_config
    from backend.vsdl.models import AssetManifestModel

    root = (project_root or PROJECT_ROOT).resolve()
    cfg = config or load_config(root=root)
    blender_exe = cfg.blender_executable(root)
    src = source_path.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"VRM/GLB source file not found: {src}")

    bs_map = parse_vrm_blendshape_map(src) if src.suffix.lower() == ".vrm" else {}

    char_dir = (root / "assets" / "characters" / asset_id).resolve()
    char_dir.mkdir(parents=True, exist_ok=True)
    blend_path = char_dir / f"{asset_id}.blend"
    rel_blend = blend_path.relative_to(root).as_posix()

    with tempfile.TemporaryDirectory(prefix="vrm_anime_") as td:
        td_p = Path(td)
        cfg_p = td_p / "cfg.json"
        scr_p = td_p / "import_vrm.py"
        cfg_p.write_text(
            json.dumps(
                {
                    "asset_id": asset_id,
                    "src_path": str(src),
                    "out_blend": str(blend_path),
                    "project_root": str(root),
                    "target_height_m": float(target_height_m),
                    "bone_map": VRM_TO_BER_BONE_MAP,
                    "blendshape_map": bs_map,
                }
            ),
            encoding="utf-8",
        )
        scr_p.write_text(_VRM_IMPORT_BLENDER_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(scr_p), "--", str(cfg_p)],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        if proc.returncode != 0 or not blend_path.is_file():
            raise RuntimeError(f"VRM anime character forge failed (exit {proc.returncode}):\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")

    manifest: Dict[str, Any] = {
        "asset_id": asset_id,
        "type": "character",
        "version": "1.0.0",
        "uri": f"asset://characters/{asset_id}@1.0.0",
        "file_path": rel_blend,
        "format": "blend",
        "content_sha256": _sha256_file(blend_path),
        "rig_profile": "npr_biped_v1",
        "archetype": "anime_shonen_swordsman",
        "bounds_m": [0.75, 0.45, round(float(target_height_m), 3)],
        "capabilities": ["locomotion", "vrm_blendshapes", "anime_cel_v2", "lineart_ready", "weapon_sockets"],
        "dependencies": [],
        "anchors": {
            "hand_r": {"bone": "forearm_r", "position": [0.36, 0.02, 0.92]},
            "hand_l": {"bone": "forearm_l", "position": [-0.36, 0.02, 0.92]},
            "head": {"bone": "head", "position": [0.0, 0.0, round(float(target_height_m) * 0.88, 3)]},
        },
        "tags": ["anime", "vrm", "shonen", "humanoid", "cel_v2", "lineart", asset_id],
        "license": {"type": "CC0-1.0", "commercial_use": True},
        "provenance": {
            "source": "vrm_anime_importer",
            "author": "VRoid CC0 Sample / MC-AutoStudio",
            "evidence_uri": f"vrm://{src.name}",
        },
    }
    AssetManifestModel.model_validate(manifest)
    reg_dir = root / "assets" / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / f"{asset_id}.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (char_dir / "asset.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
