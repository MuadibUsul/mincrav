"""Cinema Audio v2: Optimal Dual-Master (`zh` + `en`) Multi-Vendor Anime Audio Architecture."""

from backend.audio_v2.acting_director import (
    DialogueActingBeat,
    LanguageCode,
    build_scene_acting_plan,
    detect_text_language,
    infer_role_archetype,
    strip_acting_tags,
)
from backend.audio_v2.bilingual_transcreator import BilingualScriptTranscreator
from backend.audio_v2.dual_master_orchestrator import (
    DualMasterBuildReport,
    DualMasterOrchestrator,
    SingleLanguageMasterArtifact,
    inject_acting_visemes_into_manifests,
    retime_vsdl_for_spoken_durations,
)
from backend.audio_v2.providers import (
    DEFAULT_ELEVENLABS_ANIME_VOICE_MAP,
    DEFAULT_MINIMAX_VOICE_MAP,
    DEFAULT_OPENAI_ACTING_VOICE_MAP,
    DEFAULT_VOLCENGINE_VOICE_MAP,
    ElevenLabsV3AndSTSProvider,
    FishAudioDramaProvider,
    IndexTTS2Provider,
    MiniMaxSpeech02Provider,
    MultiVendorDialogueEngine,
    OpenAISceneActingGuideProvider,
    VoiceSynthesisResult,
    VolcengineSeedTTSProvider,
)
from backend.audio_v2.voice_bank import (
    DEFAULT_SEED_TTS_V3_SPEAKER_MAP,
    CharacterVoiceBank,
    ResolvedVoiceReference,
)
from backend.audio_v2.sfx_and_score import (
    STEM_ROLES,
    CuratedSFXPool,
    FourStemScoreEngine,
    V2AFoleySynchronizer,
    V2AFoleyTrack,
    decompose_stereo_track_to_4_stems,
)

__all__ = [
    "BilingualScriptTranscreator",
    "CharacterVoiceBank",
    "CuratedSFXPool",
    "DEFAULT_ELEVENLABS_ANIME_VOICE_MAP",
    "DEFAULT_MINIMAX_VOICE_MAP",
    "DEFAULT_OPENAI_ACTING_VOICE_MAP",
    "DEFAULT_SEED_TTS_V3_SPEAKER_MAP",
    "DEFAULT_VOLCENGINE_VOICE_MAP",
    "DialogueActingBeat",
    "DualMasterBuildReport",
    "DualMasterOrchestrator",
    "ElevenLabsV3AndSTSProvider",
    "FishAudioDramaProvider",
    "FourStemScoreEngine",
    "IndexTTS2Provider",
    "LanguageCode",
    "MiniMaxSpeech02Provider",
    "MultiVendorDialogueEngine",
    "OpenAISceneActingGuideProvider",
    "ResolvedVoiceReference",
    "STEM_ROLES",
    "SingleLanguageMasterArtifact",
    "V2AFoleySynchronizer",
    "V2AFoleyTrack",
    "VoiceSynthesisResult",
    "VolcengineSeedTTSProvider",
    "build_scene_acting_plan",
    "decompose_stereo_track_to_4_stems",
    "detect_text_language",
    "infer_role_archetype",
    "inject_acting_visemes_into_manifests",
    "retime_vsdl_for_spoken_durations",
    "strip_acting_tags",
]
