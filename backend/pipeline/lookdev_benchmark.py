"""Universal 4-Genre 1920x1080 Cinema Lookdev Benchmark Harness (`python -m backend.pipeline.lookdev_benchmark`)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from backend.ber.daemon_pool import BlenderPersistentDaemonPool
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import load_config
from backend.rig_factory.skin_to_rig import SkinToRigFactory, create_sample_hero_skin_64x64
from backend.security.auditor import SecurityAndLicenseAuditor
from backend.vsdl.models import VSDLDocument
from backend.world.anvil_reader import write_blocks_to_anvil_world
from backend.world.chunk_world_generator import ChunkWorldBuilder, fbm_height
from backend.world.minecraft_importer import MinecraftWorldImporter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "output" / "lookdev_benchmark"


def _build_mineways_sanctum() -> str:
    """Build a Ruined Stone-Brick Sanctum with clerestory arches & roof skylights via Mineways + JG-RTX64."""
    world_dir = OUT_DIR / "_tmp_mw_sanctum"
    if world_dir.exists():
        shutil.rmtree(world_dir)

    cwb = ChunkWorldBuilder(seed=4096)
    for mx in range(-12, 13):
        for mz in range(-12, 13):
            hill = 0
            if abs(mx) > 8 or abs(mz) > 9:
                hill = max(0, min(3, int(round(fbm_height(mx, mz, 91, scale=8.0) * 3.0))))
            surf = "minecraft:mossy_stone_bricks" if (abs(mx) <= 7 and abs(mz) <= 8) else "minecraft:grass_block"
            cwb.generate_strata_column(mx, mz, top_y=63 + hill, bottom_y=60, surface_block=surf)

    cwb.stamp_ruined_stone_sanctum(cx=0, floor_y=63, cz=0)
    write_blocks_to_anvil_world(world_dir, cwb.blocks, level_name="Lookdev MW Ruined Sanctum", spawn_xyz=(0, 64, 0))

    importer = MinecraftWorldImporter(PROJECT_ROOT)
    res = importer.import_world_save(
        world_dir=world_dir,
        asset_id="bench_mw_sanctum_01",
        bbox=(-12, 60, -12, 12, 76, 12),
        mood="interior_lantern",
        prefer_mineways_cli=True,
        build_blend=True,
        commercial_use=True,
        version="1.0.0",
        pbr_pack="jgrtx64",
    )
    if res.backend_used != "mineways_cli":
        raise RuntimeError(f"Expected mineways_cli backend for bench_mw_sanctum_01, got {res.backend_used!r}")
    return str(res.manifest["uri"])


def _build_mineways_cabin() -> str:
    """Build a detailed timber-and-stone cabin with warm lanterns & skylights via Mineways + JG-RTX64."""
    world_dir = OUT_DIR / "_tmp_mw_cabin"
    if world_dir.exists():
        shutil.rmtree(world_dir)

    cwb = ChunkWorldBuilder(seed=2048)
    for mx in range(-10, 11):
        for mz in range(-10, 11):
            cwb.generate_strata_column(mx, mz, top_y=63, bottom_y=60, surface_block="minecraft:grass_block")
    cwb.stamp_detailed_cabin(cx=0, floor_y=63, cz=0, ruined=True)
    write_blocks_to_anvil_world(world_dir, cwb.blocks, level_name="Lookdev MW Timber Cabin", spawn_xyz=(0, 64, 0))

    importer = MinecraftWorldImporter(PROJECT_ROOT)
    res = importer.import_world_save(
        world_dir=world_dir,
        asset_id="bench_mw_cabin_01",
        bbox=(-10, 60, -10, 10, 76, 10),
        mood="interior_lantern",
        prefer_mineways_cli=True,
        build_blend=True,
        commercial_use=True,
        version="1.0.0",
        pbr_pack="jgrtx64",
    )
    if res.backend_used != "mineways_cli":
        raise RuntimeError(f"Expected mineways_cli backend for bench_mw_cabin_01, got {res.backend_used!r}")
    return str(res.manifest["uri"])


def _build_skin_wanderer() -> str:
    """Import a 64x64 Minecraft skin into a commercial-safe `Skin-to-Rig v2` hero asset."""
    skin_png = OUT_DIR / "bench_wanderer_skin_64x64.png"
    skin_png.parent.mkdir(parents=True, exist_ok=True)
    create_sample_hero_skin_64x64(skin_png)
    factory = SkinToRigFactory(PROJECT_ROOT)
    res = factory.import_skin_png(
        asset_id="bench_skin_wanderer_01",
        skin_png_path=skin_png,
        tags=["lookdev", "skin_to_rig_v2", "civilian"],
        commercial_use=True,
    )
    return str(res.manifest["uri"])


def _build_mineways_forest_arch() -> str:
    """Build a mossy stone watchtower arch in an oak clearing via Mineways + JG-RTX64 LabPBR."""
    world_dir = OUT_DIR / "_tmp_mw_world"
    if world_dir.exists():
        shutil.rmtree(world_dir)

    cwb = ChunkWorldBuilder(seed=2026)
    for mx in range(-12, 13):
        for mz in range(-12, 13):
            hill = 0
            if abs(mx) > 8 or abs(mz) > 8:
                hill = max(0, min(3, int(round(fbm_height(mx, mz, 77, scale=7.0) * 3.0))))
            surf = "minecraft:grass_block" if hill > 0 or abs(mx) > 5 else (
                "minecraft:mossy_stone_bricks" if (mx * 5 + mz * 3) % 6 == 0 else (
                    "minecraft:cracked_stone_bricks" if (mx * 3 + mz * 7) % 11 == 0 else "minecraft:stone_bricks"
                )
            )
            cwb.generate_strata_column(mx, mz, top_y=63 + hill, bottom_y=59, surface_block=surf)

    cwb.stamp_ruined_watchtower_arch(cx=0, floor_y=63, cz=-4)
    for tx, tz, th in ((-7, -3, 6), (7, -4, 6), (-8, 5, 6), (7, 6, 6)):
        top_y = max([y for (x, y, z) in cwb.blocks if x == tx and z == tz] or [63])
        cwb.stamp_oak_tree(tx, top_y + 1, tz, height=th, leafless=False)

    write_blocks_to_anvil_world(world_dir, cwb.blocks, level_name="Lookdev MW Forest Arch", spawn_xyz=(0, 64, 0))
    importer = MinecraftWorldImporter(PROJECT_ROOT)
    res = importer.import_world_save(
        world_dir=world_dir,
        asset_id="bench_mw_watchtower_01",
        bbox=(-12, 59, -12, 12, 74, 12),
        mood="golden_hour",
        prefer_mineways_cli=True,
        build_blend=True,
        commercial_use=True,
        version="1.0.0",
        pbr_pack="jgrtx64",
    )
    if res.backend_used != "mineways_cli":
        raise RuntimeError(f"Expected mineways_cli backend for bench_mw_watchtower_01, got {res.backend_used!r}")
    return str(res.manifest["uri"])


def _build_benchmark_vsdl(sanctum_uri: str, cabin_uri: str, skin_uri: str, forest_arch_uri: str) -> Dict[str, Any]:
    return {
        "schema_version": "0.2.0",
        "project_id": "universal_lookdev_benchmark",
        "film": {
            "title": "Universal 3D MC Cinema Cycles OptiX Benchmark",
            "fps": 24,
            "duration_frames": 96,
            "resolution": [1920, 1080],
        },
        "render": {
            "mode": "final",
            "engine": "cycles",
            "score_theme": "none",
        },
        "assets": [
            {"id": "env_fortress", "uri": "asset://environments/fortress_gate_011@1.0.0", "type": "environment"},
            {"id": "env_sanctum", "uri": sanctum_uri, "type": "environment"},
            {"id": "env_cabin", "uri": cabin_uri, "type": "environment"},
            {"id": "env_forest_arch", "uri": forest_arch_uri, "type": "environment"},
            {"id": "char_templar", "uri": "asset://characters/iron_knight_006@1.0.0", "type": "character", "rig_profile": "voxel_humanoid_v1"},
            {"id": "char_him", "uri": "asset://characters/herobrine_him_v2@2.0.0", "type": "character", "rig_profile": "voxel_humanoid_v2"},
            {"id": "char_skin_hero", "uri": skin_uri, "type": "character", "rig_profile": "voxel_humanoid_v2"},
            {"id": "char_steve", "uri": "asset://characters/steve_miner_v2@2.0.0", "type": "character", "rig_profile": "voxel_humanoid_v2"},
            {"id": "char_hunter", "uri": "asset://characters/veteran_hunter_v2@2.0.0", "type": "character", "rig_profile": "voxel_humanoid_v2"},
            {"id": "prop_sword", "uri": "asset://props/prop_greatsword_iron_07@1.0.0", "type": "prop"},
            {"id": "prop_shield", "uri": "asset://props/prop_tower_shield_crest_08@1.0.0", "type": "prop"},
            {"id": "prop_pick", "uri": "asset://props/prop_pickaxe_iron_27@1.0.0", "type": "prop"},
        ],
        "shots": [
            {
                "id": "bench_01_fortress_templar_godrays",
                "range": [0, 24],
                "environment": "env_fortress",
                "horizon_vista": True,
                "camera": {
                    "focal_length_mm": 22.0,
                    "position": [-0.45, -5.05, 0.84],
                    "look_at": [0.12, 2.20, 1.66],
                    "dof_fstop": 5.6,
                    "handheld_sway": 0.0,
                },
                "lighting": {"preset": "epic_godrays", "exposure": 0.24, "weather": "clear"},
                "characters": [
                    {
                        "asset": "char_templar",
                        "instance_id": "actor_knight",
                        "position": [0.02, -1.15, 0.0],
                        "yaw_deg": 166.0,
                        "equipped_props": [
                            {"asset": "prop_sword", "socket": "hand_r", "offset": [0.03, 0.04, 0.02], "rot_deg": [-44.0, 38.0, -52.0], "scale": 1.06},
                            {"asset": "prop_shield", "socket": "hand_l", "offset": [-0.20, 0.14, 0.02], "rot_deg": [-6.0, 0.0, 46.0], "scale": 1.04},
                        ],
                        "actions": [{"clip": "idle", "range": [0, 24]}],
                        "keyframes": [
                            {"frame": 1, "bone": "leg_l", "rot_deg": [4.0, 0.0, 9.0], "interp": "bezier"},
                            {"frame": 1, "bone": "leg_r", "rot_deg": [-5.0, 0.0, -10.0], "interp": "bezier"},
                            {"frame": 1, "bone": "arm_r", "rot_deg": [14.0, 0.0, -12.0], "interp": "bezier"},
                            {"frame": 1, "bone": "arm_l", "rot_deg": [12.0, 0.0, 10.0], "interp": "bezier"},
                        ],
                    }
                ],
            },
            {
                "id": "bench_02_sanctum_skylight_godrays",
                "range": [24, 48],
                "environment": "env_sanctum",
                "horizon_vista": True,
                "camera": {
                    "focal_length_mm": 28.0,
                    "position": [1.85, -6.20, 1.38],
                    "look_at": [0.0, 2.20, 1.65],
                    "dof_fstop": 3.2,
                    "handheld_sway": 0.0,
                },
                "lighting": {"preset": "epic_godrays", "exposure": 0.28, "weather": "clear"},
                "characters": [
                    {
                        "asset": "char_him",
                        "instance_id": "him_01",
                        "position": [-0.35, -1.65, 0.0],
                        "yaw_deg": 152.0,
                        "composure": "stoic",
                        "actions": [{"clip": "idle", "range": [24, 48]}],
                    }
                ],
            },
            {
                "id": "bench_03_cabin_closeup_flush_anatomy",
                "range": [48, 72],
                "environment": "env_cabin",
                "horizon_vista": False,
                "camera": {
                    "focal_length_mm": 52.0,
                    "position": [-1.55, -3.20, 1.46],
                    "look_at": [0.0, -0.35, 1.34],
                    "dof_fstop": 2.2,
                    "handheld_sway": 0.0,
                },
                "lighting": {"preset": "interior_lantern", "exposure": 0.36, "weather": "fog"},
                "characters": [
                    {
                        "asset": "char_skin_hero",
                        "instance_id": "skin_hero_01",
                        "position": [0.0, -0.35, 0.0],
                        "yaw_deg": 152.0,
                        "composure": "alert",
                        "actions": [{"clip": "idle", "range": [48, 72]}],
                    }
                ],
            },
            {
                "id": "bench_04_forest_arch_grounded_pbr",
                "range": [72, 96],
                "environment": "env_forest_arch",
                "horizon_vista": True,
                "camera": {
                    "focal_length_mm": 28.0,
                    "position": [-2.25, -4.90, 1.18],
                    "look_at": [0.20, 2.60, 1.42],
                    "dof_fstop": 4.0,
                    "handheld_sway": 0.0,
                },
                "lighting": {"preset": "golden_hour", "exposure": 0.14, "weather": "clear"},
                "characters": [
                    {
                        "asset": "char_steve",
                        "instance_id": "steve_01",
                        "position": [-0.75, -0.85, 0.0],
                        "yaw_deg": 158.0,
                        "composure": "normal",
                        "equipped_props": [{"asset": "prop_pick", "socket": "hand_r"}],
                        "actions": [{"clip": "idle", "range": [72, 96]}],
                    },
                    {
                        "asset": "char_hunter",
                        "instance_id": "hunter_02",
                        "position": [1.15, 0.55, 0.0],
                        "yaw_deg": 195.0,
                        "composure": "alert",
                        "actions": [{"clip": "look_at", "range": [72, 96]}],
                    },
                ],
            },
        ],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sanctum_uri = _build_mineways_sanctum()
    cabin_uri = _build_mineways_cabin()
    skin_uri = _build_skin_wanderer()
    forest_arch_uri = _build_mineways_forest_arch()

    doc = VSDLDocument.model_validate(_build_benchmark_vsdl(sanctum_uri, cabin_uri, skin_uri, forest_arch_uri))
    compiler = SceneCompiler(PROJECT_ROOT)
    comp = compiler.compile(doc, require_commercial_safe=True)
    build_dir = OUT_DIR / "build"
    artifacts = SceneCompiler.write_build_artifacts(comp, build_dir)
    manifests_dir = artifacts["manifests_dir"]

    rendered_pngs: List[Path] = []
    pool = BlenderPersistentDaemonPool(PROJECT_ROOT, max_workers=1)
    try:
        for sm in comp.shot_manifests:
            manifest_path = manifests_dir / f"{sm.shot_id}.manifest.json"
            blend_out = OUT_DIR / "blends" / f"{sm.shot_id}.blend"
            frames_dir = OUT_DIR / "frames" / sm.shot_id
            insp_out = OUT_DIR / "inspect" / f"{sm.shot_id}.json"
            blend_out.parent.mkdir(parents=True, exist_ok=True)
            frames_dir.mkdir(parents=True, exist_ok=True)
            insp_out.parent.mkdir(parents=True, exist_ok=True)

            elapsed, _, _ = pool.render_shot(
                manifest_path=manifest_path,
                blend_out=blend_out,
                frames_dir=frames_dir,
                inspection_out=insp_out,
                only_frame=12,
                clear_existing_frames=True,
            )
            src_png = frames_dir / "frame_0012.png"
            dst_png = OUT_DIR / f"{sm.shot_id}.png"
            shutil.copy2(src_png, dst_png)
            rendered_pngs.append(dst_png)
            print(f"[OK] Rendered {sm.shot_id} -> {dst_png} ({elapsed:.2f}s)")
    finally:
        pool.shutdown()

    ffmpeg_exe = load_config(root=PROJECT_ROOT).ffmpeg_executable(PROJECT_ROOT)
    grid_out = OUT_DIR / "universal_lookdev_2x2.png"
    ff_cmd = [
        str(ffmpeg_exe),
        "-y",
        "-i", str(rendered_pngs[0]),
        "-i", str(rendered_pngs[1]),
        "-i", str(rendered_pngs[2]),
        "-i", str(rendered_pngs[3]),
        "-filter_complex",
        "[0:v]scale=960:540[a];[1:v]scale=960:540[b];[2:v]scale=960:540[c];[3:v]scale=960:540[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0",
        "-frames:v", "1",
        str(grid_out),
    ]
    subprocess.run(ff_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"[OK] Stitched 2x2 contact sheet -> {grid_out}")

    audit = SecurityAndLicenseAuditor(PROJECT_ROOT).run_full_audit()
    if not audit.passed:
        raise RuntimeError(f"Security/License audit failed after benchmark: {audit.findings}")
    print(f"[OK] Security & License Audit PASSED: {audit.total_assets_scanned} assets verified")


if __name__ == "__main__":
    main()
