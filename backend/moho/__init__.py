"""Native Moho Pro 13/14 2D Animation Backend Module (`backend/moho`).

Provides first-class incremental 2D animation support inside MC-AutoStudio while reusing
100% of VSDL compilation, SHA-256 shot caching, Doubao-Seed-TTS-3.0 / audio_v2 dubbing &
lip-sync, FFmpeg mastering, Technical QA, CLI/MCP tools, and Web Review Studio.
"""

from backend.moho.acting_animator import (
    animate_acting_gestures,
    animate_biped_walk,
    animate_chewing,
    animate_jump_and_crash,
    animate_quadruped_reach_and_lower,
    animate_quadruped_sit,
    animate_quadruped_walk,
    animate_tail_slap,
    drive_facial_performance,
    set_bone_angle_delta,
    set_rig_placement,
)
from backend.moho.document import (
    MOHO_DOC_VERSION,
    build_moho_document,
    inspect_moho_file,
    load_moho_document,
    make_bone,
    make_bone_layer,
    make_image_layer,
    make_switch_layer,
    save_moho_file,
)
from backend.moho.renderer import MohoShotExecutor, resolve_moho_executable
from backend.moho.rig_builder import (
    forge_moho_character_from_parts,
    forge_moho_prop,
    forge_moho_stage,
    import_moho_character_rig,
)
from backend.moho.rig_templates import (
    BipedCharacterStyle,
    QuadrupedCharacterStyle,
    WorldBoneSpec,
    build_articulated_biped_rig,
    build_articulated_quadruped_rig,
    compile_world_bones_to_moho,
    preset_fat_orange_cat_style,
    preset_gentle_doberman_style,
    preset_mouse_knight_style,
)
from backend.moho.vector_layers import (
    VectorMeshBuilder,
    build_masked_eye_rig,
    build_viseme_mouth_switch,
    make_group_layer,
    rgba_u8,
)

__all__ = [
    "BipedCharacterStyle",
    "MOHO_DOC_VERSION",
    "MohoShotExecutor",
    "QuadrupedCharacterStyle",
    "VectorMeshBuilder",
    "WorldBoneSpec",
    "animate_acting_gestures",
    "animate_biped_walk",
    "animate_chewing",
    "animate_jump_and_crash",
    "animate_quadruped_reach_and_lower",
    "animate_quadruped_sit",
    "animate_quadruped_walk",
    "animate_tail_slap",
    "build_articulated_biped_rig",
    "build_articulated_quadruped_rig",
    "build_masked_eye_rig",
    "build_moho_document",
    "build_viseme_mouth_switch",
    "compile_world_bones_to_moho",
    "drive_facial_performance",
    "forge_moho_character_from_parts",
    "forge_moho_prop",
    "forge_moho_stage",
    "import_moho_character_rig",
    "inspect_moho_file",
    "load_moho_document",
    "make_bone",
    "make_bone_layer",
    "make_group_layer",
    "make_image_layer",
    "make_switch_layer",
    "preset_fat_orange_cat_style",
    "preset_gentle_doberman_style",
    "preset_mouse_knight_style",
    "resolve_moho_executable",
    "rgba_u8",
    "save_moho_file",
    "set_bone_angle_delta",
    "set_rig_placement",
]
