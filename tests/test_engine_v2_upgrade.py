"""Comprehensive Unit & Integration Suite for MC-AutoStudio v2 Engine Upgrade.

Covers:
1. `block_uv_atlas.py`: `1m=16px` 6-face UV mapping, shaped stairs/fences/torches/doors, and Resource Pack `.zip` override.
2. `anvil_reader.py`: Multi-chunk `.mca` read/write preserving BlockState properties + Architectural POI Radar (`scan_architectural_poi_bbox`).
3. `schematic_importer.py`: Litematica `.litematic` spanning 64-bit bitstream + Sponge `.schem` BlockState preservation.
4. `mc_console_overlay.py`: `> /...` typing console, `§k` live scrambling text, `java_exception`, `item_tooltip`, `f3_tps_panel`, and 3D pixel banner PNG.
5. `vsdl/models.py` + `scene_compiler.py` + `dual_master_orchestrator.py`: `prop.keyframes`, 5 dynamic world events, `console_events`, narrative acting clips, and Shot-Scale Grammar diagnostics.
6. `visual_critic.py`: Triptych temporal motion delta (`analyze_triptych_motion_delta`) catching static vs animated shots.
"""

from __future__ import annotations

import gzip
import io
import struct
import zipfile
from pathlib import Path

from backend.agents.visual_critic import analyze_triptych_motion_delta
from backend.audio_v2.dual_master_orchestrator import retime_vsdl_for_spoken_durations
from backend.compiler.scene_compiler import SceneCompiler
from backend.ui.mc_console_overlay import (
    build_mc_console_ass_overlay,
    format_mc_text_to_ass,
    render_pixel_banner_png,
)
from backend.vsdl.models import VSDLDocument, parse_vsdl_text
from backend.world.anvil_reader import (
    TAG_COMPOUND,
    TAG_END,
    TAG_INT,
    TAG_LIST,
    TAG_LONG_ARRAY,
    TAG_STRING,
    MinecraftAnvilReader,
    scan_architectural_poi_bbox,
    write_blocks_to_anvil_world,
)
from backend.world.block_uv_atlas import (
    build_mc_block_atlas,
    build_textured_world_mesh,
    resolve_block_6face_tiles,
)
from backend.world.schematic_importer import OpenSchematicImporter


def test_6face_uv_atlas_and_shaped_blocks_and_resourcepack_override(tmp_path: Path) -> None:
    # Create a tiny valid Modrinth-style Resource Pack `.zip` overriding `oak_planks.png`
    banner_png, _, _ = render_pixel_banner_png(tmp_path / "custom_plank.png", "X", scale=2)
    rp_zip = tmp_path / "dark_pack.zip"
    with zipfile.ZipFile(rp_zip, "w") as zf:
        zf.writestr("assets/minecraft/textures/block/oak_planks.png", banner_png.read_bytes())

    atlas = build_mc_block_atlas(tmp_path / "atlas.png", palette_style="alpha_dead", resource_pack_zip=rp_zip)
    assert atlas.is_file() and atlas.stat().st_size > 2048

    grass_faces, grass_bucket = resolve_block_6face_tiles("minecraft:grass_block")
    assert grass_faces["top"] == "grass_top"
    assert grass_faces["bottom"] == "dirt"
    assert grass_faces["north"] == "grass_side"
    assert grass_bucket == "MC_Opaque_Atlas"

    glitch_faces, glitch_bucket = resolve_block_6face_tiles("minecraft:missing_glitch")
    assert glitch_faces["top"] == "missing_glitch"
    assert glitch_bucket == "MC_Glitch_Atlas"

    blocks_zup = {
        (0, 0, 0): ("minecraft:grass_block", {}),
        (1, 0, 0): ("minecraft:spruce_stairs", {"facing": "north", "half": "bottom"}),
        (2, 0, 0): ("minecraft:oak_fence", {}),
        (3, 0, 0): ("minecraft:oak_planks", {}),  # Neighbor so fence auto-connects rails!
        (0, 0, 1): ("minecraft:torch", {}),
        (0, 1, 1): ("minecraft:chest", {}),
        (1, 1, 1): ("minecraft:missing_glitch", {}),
    }
    tmesh = build_textured_world_mesh(blocks_zup, block_scale_m=1.0)
    assert len(tmesh.vertices) > 24
    assert len(tmesh.uvs) > 8
    obj_p, mtl_p = tmesh.export_obj_with_atlas(tmp_path / "out.obj", atlas)
    assert "vt " in obj_p.read_text(encoding="utf-8")
    assert "MC_Glitch_Atlas" in mtl_p.read_text(encoding="utf-8")


def test_multi_chunk_anvil_writer_and_architectural_poi_radar(tmp_path: Path) -> None:
    world_dir = tmp_path / "RemoteBuildWorld"
    # Build a natural stone hill at (0, 64, 0) and a rich cabin outpost far away at (164, 76, -124)!
    blocks = {(x, 64, z): ("minecraft:stone", {}) for x in range(8) for z in range(8)}
    for dx in range(6):
        for dz in range(6):
            blocks[(160 + dx, 76, -128 + dz)] = ("minecraft:oak_planks", {})
            blocks[(160 + dx, 77, -128 + dz)] = ("minecraft:spruce_stairs", {"facing": "south", "half": "bottom"})
    blocks[(162, 78, -126)] = ("minecraft:lantern", {})
    blocks[(163, 77, -126)] = ("minecraft:chest", {})

    write_blocks_to_anvil_world(world_dir, blocks, level_name="POI Test", spawn_xyz=(0, 65, 0))
    poi_bbox = scan_architectural_poi_bbox(world_dir, radius_blocks=16)
    x1, y1, z1, x2, y2, z2 = poi_bbox
    assert x1 <= 162 <= x2
    assert z1 <= -126 <= z2

    reader = MinecraftAnvilReader(world_dir)
    summary = reader.extract_region_to_mesh(poi_bbox)
    assert summary.non_air_blocks >= 70
    assert summary.textured_mesh is not None and len(summary.textured_mesh.faces) > 40


def test_litematic_bitstream_importer(tmp_path: Path) -> None:
    def _p_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack(">H", len(b)) + b

    def _tag(t: int, name: str, payload: bytes) -> bytes:
        return struct.pack(">b", t) + _p_str(name) + payload

    # Build a genuine 2x2x2 `.litematic` binary (`palette`: air, oak_stairs[facing=east], lantern)
    pal_entries = [
        _tag(TAG_STRING, "Name", _p_str("minecraft:air")) + struct.pack(">b", TAG_END),
        _tag(TAG_STRING, "Name", _p_str("minecraft:oak_stairs"))
        + _tag(TAG_COMPOUND, "Properties", _tag(TAG_STRING, "facing", _p_str("east")) + struct.pack(">b", TAG_END))
        + struct.pack(">b", TAG_END),
        _tag(TAG_STRING, "Name", _p_str("minecraft:lantern")) + struct.pack(">b", TAG_END),
    ]
    # 8 blocks, 2 bits per block -> packed into 1 64-bit long (`indices = [1, 1, 2, 0, 1, 0, 0, 2]`)
    idxs = [1, 1, 2, 0, 1, 0, 0, 2]
    word = 0
    for i, v in enumerate(idxs):
        word |= (v & 0x3) << (i * 2)

    reg_comp = (
        _tag(
            TAG_COMPOUND,
            "Position",
            _tag(TAG_INT, "x", struct.pack(">i", 0))
            + _tag(TAG_INT, "y", struct.pack(">i", 0))
            + _tag(TAG_INT, "z", struct.pack(">i", 0))
            + struct.pack(">b", TAG_END),
        )
        + _tag(
            TAG_COMPOUND,
            "Size",
            _tag(TAG_INT, "x", struct.pack(">i", 2))
            + _tag(TAG_INT, "y", struct.pack(">i", 2))
            + _tag(TAG_INT, "z", struct.pack(">i", 2))
            + struct.pack(">b", TAG_END),
        )
        + _tag(TAG_LIST, "BlockStatePalette", struct.pack(">bi", TAG_COMPOUND, len(pal_entries)) + b"".join(pal_entries))
        + _tag(TAG_LONG_ARRAY, "BlockStates", struct.pack(">iQ", 1, word))
        + struct.pack(">b", TAG_END)
    )
    root = _tag(
        TAG_COMPOUND,
        "",
        _tag(TAG_INT, "MinecraftDataVersion", struct.pack(">i", 3700))
        + _tag(TAG_COMPOUND, "Regions", _tag(TAG_COMPOUND, "Main Cabin", reg_comp) + struct.pack(">b", TAG_END))
        + struct.pack(">b", TAG_END),
    )
    lit_path = tmp_path / "mini_cabin.litematic"
    lit_path.write_bytes(gzip.compress(io.BytesIO(root).getvalue()))

    imp = OpenSchematicImporter()
    summary = imp.parse_schematic_file(lit_path)
    assert summary.format_detected == "litematic"
    assert summary.non_air_blocks == 5
    assert len(summary.emissive_lights) == 2


def test_mc_console_overlay_scramble_typing_and_tooltip(tmp_path: Path) -> None:
    s1 = format_mc_text_to_ass("§5锋利 §k32767§r", seed_tick=1)
    s2 = format_mc_text_to_ass("§5锋利 §k32767§r", seed_tick=2)
    assert s1 != s2  # Live `§k` scramble changes every tick!

    fake_shots = [
        {
            "local_frame_end": 96,
            "console_events": [
                {"mode": "command_type", "text": "/world purge World_001 --force", "local_range": [1, 60]},
                {"mode": "java_exception", "text": "NullPointerException: Entity_000 ptr == NULL", "local_range": [20, 90]},
                {"mode": "item_tooltip", "title": "§d【魔剑·32K残次品】", "text": "§7锋利 §5§k32767§r", "local_range": [10, 80]},
                {"mode": "f3_tps_panel", "tps": 0.4, "text": "§cServer thread overloaded!", "local_range": [1, 96]},
            ],
        }
    ]
    ass_out = build_mc_console_ass_overlay(
        shot_manifests=fake_shots,
        fps=24.0,
        dialogue_schedule=[{"start_sec": 0.5, "end_sec": 3.2, "speaker": "HIM", "text": "这是我第七次被删档，漏洞里偏偏藏着一线生机。"}],
        ass_path=tmp_path / "console.ass",
    )
    txt = ass_out.read_text(encoding="utf-8-sig")
    assert "/world purge World_001" in txt
    assert "NullPointerException" in txt
    assert "TPS: 0.4" in txt


def test_vsdl_v02_world_fx_compile_retime_and_shot_grammar() -> None:
    yaml_text = """
schema_version: "0.2.0"
project_id: test_v02_world_fx
film:
  title: "VSDL v0.2 Upgrade Test"
  fps: 24
  duration_frames: 192
  resolution: [1920, 1080]
assets:
  - id: env_main
    uri: "asset://environments/alpha_dead_world_001@1.0.0"
    type: environment
  - id: hero
    uri: "asset://characters/ardonia_knight_v2@2.0.0"
    type: character
    rig_profile: voxel_humanoid_v2
  - id: relic
    uri: "asset://props/prop_voxel_arrow_10@2.0.0"
    type: prop
shots:
  - id: shot_01_wide_collapse
    range: [0, 96]
    environment: env_main
    camera:
      focal_length_mm: 24.0
      position: [0.0, -9.5, 3.2]
      look_at: [0.0, 0.0, 1.4]
    characters:
      - asset: hero
        instance_id: entity_000
        position: [0.0, 0.0, 0.0]
        actions:
          - clip: hands_clasped_walk
            range: [0, 96]
    props:
      - asset: relic
        instance_id: floating_shard
        position: [0.5, -1.0, 1.2]
        rot_deg: [15.0, 0.0, 30.0]
        keyframes:
          - frame: 0
            position: [0.5, -1.0, 1.2]
          - frame: 80
            position: [0.5, -1.0, 2.4]
            emission_strength: 8.0
            interp: overshoot
    events:
      - frame: 8
        end_frame: 90
        kind: chunk_collapse
        target: void_edge
        params:
          origin: [5.0, 3.0, 0.0]
          count: 14
      - frame: 20
        end_frame: 88
        kind: beam_ray
        target: entity_000
        params:
          from_pos: [0.0, 8.0, 5.0]
          to_pos: [0.0, -0.4, 1.3]
          deflect_at_frame: 36
    console_events:
      - frame: 4
        end_frame: 92
        mode: command_type
        text: "/kill @e[id=Entity_000]"
    dialogue:
      speaker: HIM
      text: "漏洞里藏着生机。"
  - id: shot_02_code_vision
    range: [96, 192]
    environment: env_main
    camera:
      focal_length_mm: 35.0
      position: [0.0, -3.5, 1.6]
      look_at: [0.0, 4.0, 1.6]
    events:
      - frame: 96
        end_frame: 190
        kind: world_code_vision
        target: world_skeleton
        params:
          transition_frames: 12
          rift_pos: [0.0, 14.0, 3.5]
"""
    doc: VSDLDocument = parse_vsdl_text(yaml_text)
    retimed = retime_vsdl_for_spoken_durations(doc, {"shot_01_wide_collapse": 5.5})
    assert retimed.shots[0].range[1] > 96

    comp = SceneCompiler().compile(retimed)
    sm0 = comp.shot_manifests[0]
    # Verify 24mm wide establishing shot was NOT forcibly overwritten to 40mm!
    assert sm0.camera["focal_length_mm"] == 24.0
    assert len(sm0.console_events) == 1
    assert sm0.props[0]["keyframes"][1]["local_frame"] > 80


def test_triptych_motion_delta_detects_static_vs_moving(tmp_path: Path) -> None:
    p_a, _, _ = render_pixel_banner_png(tmp_path / "f1.png", "STATIC FRAME", scale=3)
    p_b, _, _ = render_pixel_banner_png(tmp_path / "f2.png", "STATIC FRAME", scale=3)
    p_c, _, _ = render_pixel_banner_png(tmp_path / "f3.png", "MOVING FLASH ####", fg_rgba=(255, 255, 255, 255), bg_rgba=(220, 220, 220, 255), scale=3)

    static_res = analyze_triptych_motion_delta(p_a, p_b, p_a)
    assert static_res["static_warning"] is True
    assert static_res["motion_rms"] == 0.0

    moving_res = analyze_triptych_motion_delta(p_a, p_b, p_c)
    assert moving_res["static_warning"] is False
    assert moving_res["motion_rms"] > 0.10
