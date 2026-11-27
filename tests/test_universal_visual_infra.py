from pathlib import Path

from backend.lighting.director_rig import LIGHTING_PRESETS
from backend.physics.camera_rig_solver import SHOT_SCALE_SPECS
from backend.rig_factory.recessed_face_v2 import _srgb_f_to_lin
from backend.world.anvil_reader import compute_walkable_ground_z_shift, write_sample_anvil_world
from backend.world.chunk_world_generator import ChunkWorldBuilder
from backend.world.minecraft_importer import MinecraftWorldImporter

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_mineways_script_and_headless_pbr_export(tmp_path: Path) -> None:
    importer = MinecraftWorldImporter(PROJECT_ROOT)
    mw_exe = importer.find_mineways_exe()
    assert mw_exe is not None and mw_exe.is_file(), "Portable Mineways.exe must be installed"

    terrain_png = importer.find_terrain_png("jgrtx64")
    assert terrain_png is not None and terrain_png.is_file(), "JG-RTX / PBR terrainExt PNG must be discovered"

    world_dir = tmp_path / "probe_world"
    write_sample_anvil_world(world_dir)

    out_obj = tmp_path / "probe_out" / "probe_scene.obj"
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    bbox = (-6, 56, -6, 6, 72, 6)

    mw_script = importer.build_mwscript(world_dir, bbox, out_obj, terrain_png=terrain_png)
    assert f"Terrain file name: {terrain_png.resolve()}" in mw_script
    assert "File type: Export individual textures to directory tex" in mw_script
    assert "Custom material: YES" in mw_script
    assert "Units for the model vertex data itself: meters" in mw_script
    assert "Selection location min to max:" in mw_script
    assert mw_script.strip().endswith("Close")

    ok = importer.run_mineways_headless(mw_exe, world_dir, bbox, out_obj, terrain_png=terrain_png)
    assert ok, "Mineways -headless should load Anvil world and export OBJ+MTL"
    mtl_path = out_obj.with_suffix(".mtl")
    assert mtl_path.is_file()
    mtl_text = mtl_path.read_text(encoding="utf-8", errors="replace").lower()
    assert "map_kd " in mtl_text
    tex_dir = out_obj.parent / "tex"
    assert tex_dir.is_dir()
    assert any(p.stem.endswith(("_n", "_m", "_s")) for p in tex_dir.glob("*.png"))


def test_scan_mtl_textures_preserves_pbr_maps(tmp_path: Path) -> None:
    importer = MinecraftWorldImporter(PROJECT_ROOT)
    src_dir = tmp_path / "src"
    tex_dir = src_dir / "tex"
    out_dir = tmp_path / "dst"
    tex_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    for fname in ("stone.png", "stone_n.png", "stone_m.png", "stone_s.png"):
        (tex_dir / fname).write_bytes(b"PNGDATA")

    mtl = src_dir / "sample.mtl"
    mtl.write_text(
        "\n".join(
            [
                "newmtl stone_bricks",
                "map_Kd tex/stone.png",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sanitized = importer._scan_and_copy_mtl_textures(mtl, src_dir, out_dir)
    assert "map_Kd stone.png" in sanitized
    for fname in ("stone.png", "stone_n.png", "stone_m.png", "stone_s.png"):
        assert (out_dir / fname).is_file()


def test_walkable_ground_z_shift_multi_strata() -> None:
    blocks_zup = {}
    for x in range(-4, 5):
        for gy in range(-4, 5):
            for gz in range(0, 8):
                blocks_zup[(x, gy, gz)] = ("minecraft:stone" if gz < 7 else "minecraft:grass_block", {})
    # Tall tree trunk / wall should not pull walkable surface upward
    for tz in range(8, 15):
        blocks_zup[(0, 0, tz)] = ("minecraft:oak_log", {})
    shift = compute_walkable_ground_z_shift(blocks_zup, ground_z=True)
    assert shift == -8.0


def test_universal_lighting_camera_prefabs_and_srgb() -> None:
    for preset_name in ("epic_godrays", "alpha_chiaroscuro", "interior_lantern", "golden_hour", "nether_abyss", "end_void"):
        spec = LIGHTING_PRESETS[preset_name]
        assert 0.12 <= spec.sky_strength <= spec.camera_sky_strength

    assert SHOT_SCALE_SPECS["MCU"][0] == 48.0
    assert SHOT_SCALE_SPECS["CU"][0] == 56.0
    assert SHOT_SCALE_SPECS["ECU"][0] == 68.0
    assert abs(_srgb_f_to_lin(0.15) - 0.0196) < 0.003

    cwb = ChunkWorldBuilder(seed=42)
    cwb.stamp_detailed_cabin(cx=0, floor_y=63, cz=0, ruined=True)
    xs = {x for (x, _y, _z) in cwb.blocks}
    zs = {z for (_x, _y, z) in cwb.blocks}
    assert min(xs) <= -5 and max(xs) >= 5
    assert min(zs) <= -5 and max(zs) >= 5
    assert any("lantern" in b[0] for b in cwb.blocks.values())

    cwb2 = ChunkWorldBuilder(seed=7)
    cwb2.stamp_ruined_watchtower_arch(cx=0, floor_y=63, cz=0)
    assert any("lantern" in b[0] for b in cwb2.blocks.values())
    assert len(cwb2.blocks) > 40

    cwb3 = ChunkWorldBuilder(seed=9)
    cwb3.stamp_ruined_stone_sanctum(cx=0, floor_y=63, cz=0)
    assert any("lantern" in b[0] for b in cwb3.blocks.values())
    assert any("chiseled_stone_bricks" in b[0] for b in cwb3.blocks.values())
    assert len(cwb3.blocks) > 250
