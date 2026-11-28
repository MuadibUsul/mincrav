"""Studio Cinema Audio, 3D Spatial Soundstage, Anime Seiyuu Acting, Multi-Layer Sound Bus & Adaptive Score."""

from backend.audio.performance_driver import (
    UniversalPerformanceTrack,
    build_moho_switch_keys,
    extract_performance_track_from_wav,
)

try:
    from backend.audio.adaptive_score import (
        EMOTION_STEM_WEIGHTS,
        STEM_NAMES,
        AdaptiveStemComposer,
        SilenceDropInterval,
        infer_score_theme,
    )
    from backend.audio.anime_sound_bus import (
        build_3tier_spatial_soundscape,
        plan_anime_silence_drops_and_stingers,
        synthesize_4layer_combat_impact_wav,
        synthesize_anime_stinger_wav,
    )
    from backend.audio.elevenlabs_studio import (
        DEFAULT_ELEVENLABS_VOICE_MAP,
        EMOTION_ELEVENLABS_SETTINGS,
        ElevenLabsAudioStudio,
        get_elevenlabs_voice_settings,
        resolve_elevenlabs_voice_id,
    )
    from backend.audio.foley_and_acoustics import (
        ACOUSTIC_PRESETS,
        AcousticSpaceSpec,
        build_acoustic_ir,
        compute_camera_relative_spatial,
        infer_acoustic_space,
        pick_round_robin_sfx,
        solve_shot_auto_foley,
    )
    from backend.audio.pcm_bus import (
        SAMPLE_RATE_HZ,
        AmbienceRegion,
        AudioClipPlacement,
        BGMRegion,
        StreamingPCMAudioBus,
        measure_integrated_lufs,
    )
    from backend.audio.seiyuu_performance import (
        ELEVEN_V3_EMOTION_SETTINGS,
        SEIYUU_VOICE_BLUEPRINTS,
        SeiyuuVoiceBlueprint,
        compile_seiyuu_emotional_script,
        ensure_seiyuu_voice_cast,
        extract_prosody_acting_curves,
        strip_seiyuu_tags_for_subtitles,
        synthesize_physiological_breath_pcm,
    )
    from backend.audio.spatial_soundstage import (
        SpatialAudioTrajectory,
        SpatialControlFrame,
        build_character_mouth_trajectory,
        build_projectile_or_sfx_trajectory,
        build_shot_camera_pose_table,
        compute_3d_acoustic_frame,
        render_spatial_trajectory_stereo_48k,
    )
    from backend.audio.viseme_extractor import (
        EXPRESSION_KEYS,
        VISEME_KEYS,
        classify_text_syllable_visemes,
        extract_viseme_and_expression_curves,
    )
    from backend.audio.voice_director import (
        VOICE_CAST_PROFILES,
        VoiceCastingDirector,
        VoiceProfile,
        align_vsdl_shots_to_dialogue,
        apply_character_voice_dsp,
        extract_expressive_lip_and_brow_curves,
        resolve_voice_profile,
    )
except ImportError:
    # Isolated Blender 5.3 runtime has no numpy/scipy; pure-stdlib `performance_driver` remains available!
    pass

__all__ = [
    "ACOUSTIC_PRESETS",
    "AcousticSpaceSpec",
    "AdaptiveStemComposer",
    "AmbienceRegion",
    "AudioClipPlacement",
    "BGMRegion",
    "DEFAULT_ELEVENLABS_VOICE_MAP",
    "ELEVEN_V3_EMOTION_SETTINGS",
    "EMOTION_ELEVENLABS_SETTINGS",
    "EMOTION_STEM_WEIGHTS",
    "EXPRESSION_KEYS",
    "ElevenLabsAudioStudio",
    "SAMPLE_RATE_HZ",
    "SEIYUU_VOICE_BLUEPRINTS",
    "STEM_NAMES",
    "SeiyuuVoiceBlueprint",
    "SilenceDropInterval",
    "SpatialAudioTrajectory",
    "SpatialControlFrame",
    "StreamingPCMAudioBus",
    "VISEME_KEYS",
    "VOICE_CAST_PROFILES",
    "VoiceCastingDirector",
    "VoiceProfile",
    "align_vsdl_shots_to_dialogue",
    "apply_character_voice_dsp",
    "build_3tier_spatial_soundscape",
    "build_acoustic_ir",
    "build_character_mouth_trajectory",
    "build_projectile_or_sfx_trajectory",
    "build_shot_camera_pose_table",
    "classify_text_syllable_visemes",
    "compile_seiyuu_emotional_script",
    "compute_3d_acoustic_frame",
    "compute_camera_relative_spatial",
    "ensure_seiyuu_voice_cast",
    "extract_expressive_lip_and_brow_curves",
    "extract_prosody_acting_curves",
    "extract_viseme_and_expression_curves",
    "get_elevenlabs_voice_settings",
    "infer_acoustic_space",
    "infer_score_theme",
    "measure_integrated_lufs",
    "pick_round_robin_sfx",
    "plan_anime_silence_drops_and_stingers",
    "render_spatial_trajectory_stereo_48k",
    "resolve_elevenlabs_voice_id",
    "resolve_voice_profile",
    "solve_shot_auto_foley",
    "strip_seiyuu_tags_for_subtitles",
    "synthesize_4layer_combat_impact_wav",
    "synthesize_anime_stinger_wav",
    "synthesize_physiological_breath_pcm",
]
