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


def test_subtitle_toggle_across_vsdl_cli_overlay_and_compiler(tmp_path: Path) -> None:
    from backend.compiler.scene_compiler import SceneCompiler
    from backend.pipeline.studio_cli import _with_render_options
    from backend.ui.mc_console_overlay import build_mc_console_ass_overlay
    from backend.vsdl.models import VSDLRenderSpec, load_vsdl_file

    # 1. Default VSDLRenderSpec disables both soft & hard subtitles cleanly
    default_spec = VSDLRenderSpec()
    assert default_spec.subtitles_enabled is False
    assert default_spec.burn_subtitles is False

    # 2. Legacy `burn_subtitles=True` auto-enables `subtitles_enabled`, while explicit `subtitles_enabled=False` suppresses burn
    legacy_burn = VSDLRenderSpec(burn_subtitles=True)
    assert legacy_burn.subtitles_enabled is True
    assert legacy_burn.burn_subtitles is True

    explicit_off = VSDLRenderSpec(subtitles_enabled=False, burn_subtitles=True)
    assert explicit_off.subtitles_enabled is False
    assert explicit_off.burn_subtitles is False

    # 3. CLI `--subtitles {off,soft,burn}` & SceneCompiler `TimelineIR` propagation
    vsdl_path = Path("examples/sanctum-dawn-duel/scene.vsdl.yaml")
    doc_base = load_vsdl_file(vsdl_path)
    assert doc_base.render.subtitles_enabled is False
    assert doc_base.render.burn_subtitles is False

    doc_soft = _with_render_options(doc_base, subtitles="soft")
    comp_soft = SceneCompiler().compile(doc_soft)
    assert comp_soft.timeline_ir.subtitles_enabled is True
    assert comp_soft.timeline_ir.burn_subtitles is False

    doc_burn = _with_render_options(doc_base, subtitles="burn")
    comp_burn = SceneCompiler().compile(doc_burn)
    assert comp_burn.timeline_ir.subtitles_enabled is True
    assert comp_burn.timeline_ir.burn_subtitles is True

    doc_off = _with_render_options(doc_burn, subtitles="off")
    comp_off = SceneCompiler().compile(doc_off)
    assert comp_off.timeline_ir.subtitles_enabled is False
    assert comp_off.timeline_ir.burn_subtitles is False

    # 4. ASS overlay omits bottom spoken subtitles when `include_subtitles=False`
    sched = [{"shot_id": "s1", "start_sec": 0.5, "end_sec": 2.5, "speaker": "HIM", "text": "测试字幕开关"}]
    ass_off = build_mc_console_ass_overlay(
        comp_off.shot_manifests, 24.0, sched, tmp_path / "off.ass", include_subtitles=False
    )
    ass_on = build_mc_console_ass_overlay(
        comp_off.shot_manifests, 24.0, sched, tmp_path / "on.ass", include_subtitles=True
    )
    assert "Dialogue: 7," not in ass_off.read_text(encoding="utf-8-sig")
    assert "Dialogue: 7," in ass_on.read_text(encoding="utf-8-sig")


def test_equipped_prop_360_yaw_invariance_and_3d_obb_body_clearance() -> None:
    import math
    from backend.motion.prop_ergonomics import (
        resolve_character_local_offset_world,
        solve_oriented_box_body_clearance,
    )

    # 1. Verify 360-degree yaw invariance of character-local `user_offset`
    local_off = (-0.18, 0.12, 0.02)
    for yaw_deg in (0.0, 45.0, 90.0, 168.0, 180.0, -135.0, 270.0):
        yr = math.radians(yaw_deg)
        # Character `+Y` forward -> `(-sin(yaw), cos(yaw))`; `+X` right -> `(cos(yaw), sin(yaw))`
        right_xy = (math.cos(yr), math.sin(yr))
        fwd_xy = (-math.sin(yr), math.cos(yr))
        wx, wy, wz = resolve_character_local_offset_world(local_off, right_xy, fwd_xy)
        proj_right = wx * right_xy[0] + wy * right_xy[1]
        proj_fwd = wx * fwd_xy[0] + wy * fwd_xy[1]
        assert abs(proj_right - (-0.18)) < 1e-6
        assert abs(proj_fwd - 0.12) < 1e-6
        assert abs(wz - 0.02) < 1e-6

    # 2. Verify 3D OBB body-clearance pushes a `-9 deg` tilted tower shield completely outside Head & Torso
    for yaw_deg in (0.0, 168.0, -90.0):
        yr = math.radians(yaw_deg)
        rx, ry = math.cos(yr), math.sin(yr)
        fx, fy = -math.sin(yr), math.cos(yr)
        slope = math.radians(-9.0)
        # Shield axes: x_ax = right, y_ax = tilted forward, z_ax = right x y_ax
        x_ax = (rx, ry, 0.0)
        y_ax = (fx * math.cos(slope), fy * math.cos(slope), -math.sin(slope))
        z_ax = (
            x_ax[1] * y_ax[2] - x_ax[2] * y_ax[1],
            x_ax[2] * y_ax[0] - x_ax[0] * y_ax[2],
            x_ax[0] * y_ax[1] - x_ax[1] * y_ax[0],
        )
        out_dir = (-rx, -ry, 0.0)
        fwd_dir = (fx, fy, 0.0)

        # Build Greathelm Head (`x in [-0.19, 0.19], y in [-0.18, 0.21], z in [1.34, 1.88]`) + Torso vertices in world space
        body_pts = []
        for lx in (-0.19, 0.0, 0.19):
            for ly in (-0.18, 0.05, 0.21):
                for lz in (1.34, 1.52, 1.88):
                    body_pts.append((rx * lx + fx * ly, ry * lx + fy * ly, lz))
        for lx in (-0.42, -0.22, 0.0, 0.22):
            for ly in (-0.15, 0.18):
                for lz in (0.72, 1.05, 1.35):
                    body_pts.append((rx * lx + fx * ly, ry * lx + fy * ly, lz))

        # Intentionally start shield embedded in the face/cheek (`local x = -0.22m, local y = +0.16m, z = 0.90m`)
        init_pos = (rx * (-0.22) + fx * 0.16, ry * (-0.22) + fy * 0.16, 0.90)
        b_min = (-0.39, -0.09, -0.69)
        b_max = (0.39, 0.09, 0.69)
        s_out, s_fwd = solve_oriented_box_body_clearance(
            box_pos=init_pos,
            x_axis=x_ax,
            y_axis=y_ax,
            z_axis=z_ax,
            local_bounds_min=b_min,
            local_bounds_max=b_max,
            body_points_world=body_pts,
            forward_dir_world=fwd_dir,
            outward_dir_world=out_dir,
            clearance_margin_m=0.025,
        )
        assert s_out > 0.0 or s_fwd > 0.0
        solved_pos = (
            init_pos[0] + out_dir[0] * s_out + fwd_dir[0] * s_fwd,
            init_pos[1] + out_dir[1] * s_out + fwd_dir[1] * s_fwd,
            init_pos[2],
        )
        # Every single Head & Torso point must now lie strictly outside the shield OBB + 2cm margin!
        for vx, vy, vz in body_pts:
            dx, dy, dz = vx - solved_pos[0], vy - solved_pos[1], vz - solved_pos[2]
            px = dx * x_ax[0] + dy * x_ax[1] + dz * x_ax[2]
            py = dx * y_ax[0] + dy * y_ax[1] + dz * y_ax[2]
            pz = dx * z_ax[0] + dy * z_ax[1] + dz * z_ax[2]
            inside = (-0.41 < px < 0.41) and (-0.11 < py < 0.11) and (-0.71 < pz < 0.71)
            assert not inside, f"Body point still inside shield OBB at yaw={yaw_deg}: {(px, py, pz)}"
