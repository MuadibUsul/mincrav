"""Scene-Level Anime Acting Director & Paralinguistic Performance Compiler (`acting_director.py`).

Eliminates isolated "audiobook reading" (`僵硬朗诵`) by modeling dialogue at the **Scene Context** level:
1. Tracks emotional momentum across consecutive speakers (`prev_line -> current_line -> next_line`).
2. Compiles vendor-specific paralinguistic stage directions & breath/pause cues:
   - Volcengine Seed-TTS 2.0 `context_texts` natural-language acting prompts (`"压低声音喘息，随后咬牙怒吼"`),
   - Fish Audio S1 / Drama inline markers (`(whispering)`, `(panting)`, `(angry)`, `(shouting)`, `(sighing)`),
   - ElevenLabs `eleven_v3` theatrical tags (`[whispers]`, `[gasps]`, `[trembling]`, `[shouting]`, `[coldly]`),
   - MiniMax Speech-02 HD discrete emotion vectors + dynamic speed/pitch modulation,
   - OpenAI `gpt-4o-audio-preview` full-scene theatrical voice-acting director prompt for STS guide generation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

LanguageCode = Literal["zh", "en"]

_TAG_STRIP_RE = re.compile(r"(\[[A-Za-z][A-Za-z0-9 _-]{1,32}\]|\([A-Za-z][A-Za-z0-9 _-]{1,32}\))\s*")


def strip_acting_tags(text: str) -> str:
    """Remove all `[tag]` and `(tag)` inline acting markers so subtitles and viseme text stay clean."""
    cleaned = _TAG_STRIP_RE.sub("", text or "")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def detect_text_language(text: str) -> LanguageCode:
    """Detect whether a line is primarily Chinese (`zh`) or English (`en`)."""
    clean = strip_acting_tags(text)
    cjk_count = sum(1 for ch in clean if "\u4e00" <= ch <= "\u9fff")
    latin_count = sum(1 for ch in clean if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    if cjk_count >= max(1, int(latin_count * 0.25)):
        return "zh"
    return "en"


@dataclass(frozen=True)
class DialogueActingBeat:
    """Contextual acting specification for a single shot's spoken line within a continuous scene."""

    shot_id: str
    scene_id: str
    language: LanguageCode
    speaker: str
    role_archetype: str
    raw_text: str
    clean_text: str
    emotion: str
    intensity: float  # 0.0 (whisper/calm) .. 1.0 (explosive battle roar)
    prev_speaker: Optional[str] = None
    prev_text: Optional[str] = None
    prev_emotion: Optional[str] = None
    next_speaker: Optional[str] = None
    next_text: Optional[str] = None
    volcengine_context_prompt: str = ""
    fish_tagged_text: str = ""
    eleven_v3_tagged_text: str = ""
    openai_acting_instruction: str = ""
    minimax_emotion: str = "neutral"
    speed_multiplier: float = 1.0
    pitch_semitones: float = 0.0
    requires_sts_guide: bool = False
    clause_arcs: List[Tuple[str, str]] = field(default_factory=list)


# Maps VSDL emotion -> `(intensity, minimax_emotion, speed_zh, speed_en, pitch_semi)`
_EMOTION_ACTING_PROFILE: Dict[str, Tuple[float, str, float, float, float]] = {
    "neutral": (0.30, "neutral", 1.00, 1.00, 0.0),
    "calm": (0.22, "neutral", 0.94, 0.95, -0.3),
    "relieved": (0.35, "happy", 0.96, 0.97, 0.2),
    "smirk": (0.48, "happy", 0.98, 0.99, 0.4),
    "cold": (0.55, "disgusted", 0.90, 0.92, -0.8),
    "solemn": (0.52, "sad", 0.91, 0.93, -0.6),
    "mysterious": (0.46, "fearful", 0.89, 0.91, -0.7),
    "serious": (0.50, "neutral", 0.96, 0.98, -0.3),
    "cautious": (0.58, "fearful", 0.95, 0.96, -0.2),
    "whisper": (0.40, "fearful", 0.88, 0.90, -0.4),
    "sad": (0.62, "sad", 0.87, 0.89, -0.5),
    "determined": (0.76, "angry", 1.04, 1.03, 0.5),
    "dramatic": (0.80, "surprised", 1.02, 1.02, 0.6),
    "startled": (0.86, "surprised", 1.10, 1.08, 1.1),
    "surprised": (0.82, "surprised", 1.08, 1.06, 0.9),
    "angry": (0.92, "angry", 1.08, 1.06, 0.8),
    "climax": (0.98, "angry", 1.09, 1.07, 1.0),
}

_ZH_ACTING_DIRECTIONS: Dict[str, str] = {
    "neutral": "以自然鲜活的国漫角色口吻说话，带真实呼吸气口与口语重音，切忌播音朗诵腔。",
    "calm": "声音沉稳内敛、气息悠长，尾音自然轻落，带有电影画外音或智者的克制质感。",
    "relieved": "先轻轻呼出一口气如释重负，语气温暖放松，带一丝劫后余生的轻笑感。",
    "smirk": "嘴角带一丝自信不羁的冷笑气音，重音轻挑，充满少年漫高手的游刃有余。",
    "cold": "声线压低冰冷刺骨，字字清晰缓慢，停顿处带着令人窒息的压迫感与威慑力。",
    "solemn": "语气凝重肃穆，胸腔共鸣浑厚，像在立下生死誓言般字字千钧。",
    "mysterious": "压低嗓音在迷雾深处幽幽低语，语速缓慢，留白停顿充满悬疑与未知恐惧。",
    "serious": "语气果断紧迫，咬字干脆利落，充满临战前的专注与警觉。",
    "cautious": "压低呼吸声、带着警觉的紧绷气声，像在黑暗遗迹中发现了致命危险。",
    "whisper": "极近距离的紧张气声耳语，夹杂轻微屏息感，生怕惊动暗处的敌人。",
    "sad": "声音微微沙哑发颤，句中带着压抑不住的哽咽吸气声与悲痛情绪。",
    "determined": "从咬牙坚定的低沉蓄力开始，逐句推高胸腔力量，充满绝不退缩的热血信念！",
    "dramatic": "情绪张力拉满的番剧重头戏演绎，停顿顿挫分明，重音极具穿透力！",
    "startled": "先倒吸一口凉气惊骇失声，语速急促紧绷，声音因震惊而微微颤抖！",
    "surprised": "充满不可思议的惊愕感，起音突然拔高，气息急促！",
    "angry": "咬牙切齿压抑怒火到极点后猛然爆发怒吼，声线带着撕裂感与强烈压迫力！",
    "climax": "燃系少年漫终极高潮嘶吼！前半句咬牙蓄力，换气后用尽全力热血破音咆哮！",
}

_EN_ACTING_DIRECTIONS: Dict[str, str] = {
    "neutral": "Natural cinematic anime dubbing with grounded conversational cadence and subtle breath, zero flat narration.",
    "calm": "Measured, resonant, grounded delivery with unhurried pauses and quiet authority.",
    "relieved": "Soft audible exhale of relief followed by warm, relaxed reassurance.",
    "smirk": "Slight wry chuckle under the breath, confident and sharp-edged anime rival cadence.",
    "cold": "Sub-zero menacing baritone, icy deliberate pacing, chilling stillness between clauses.",
    "solemn": "Heavy oath-bound gravitas, deep chest resonance, weighted dramatic pauses.",
    "mysterious": "Haunting low dread, eerie hushed phrasing as if echoing from deep fog.",
    "serious": "Tactical, urgent, crisp articulation with high battlefield focus.",
    "cautious": "Tense hushed voice, quick shallow breath, scanning the dark for danger.",
    "whisper": "Close-mic urgent whisper with audible held breath, terrified of waking something.",
    "sad": "Voice cracking with suppressed grief, trembling exhale, raw emotional vulnerability.",
    "determined": "Gritted teeth building into fierce unwavering heroic conviction.",
    "dramatic": "High-stakes theatrical anime performance with sharp dynamic contrast.",
    "startled": "Sharp audible gasp of shock followed by breathless, urgent alarm!",
    "surprised": "Sudden jolt of disbelief, heightened pitch and rapid breath!",
    "angry": "Furious snarl building from clenched-jaw tension into a fierce roar!",
    "climax": "Maximum shonen anime climax battle cry! Gritted-teeth buildup exploding into an all-out heroic shout!",
}


def _split_dramatic_clauses(clean_text: str) -> List[str]:
    """Split a multi-beat line into 1..3 dramatic clauses along natural punctuation boundaries."""
    parts = re.split(r"(?<=[……!！?？。；;—])\s*|(?<=[，,])\s*", clean_text)
    merged: List[str] = []
    buf = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if not buf:
            buf = p
        elif len(buf) < 10:
            buf = f"{buf} {p}" if buf[-1].isascii() else f"{buf}{p}"
        else:
            merged.append(buf)
            buf = p
    if buf:
        merged.append(buf)
    if len(merged) <= 3:
        return merged or [clean_text]
    # Condense into 3 dramatic acts (setup -> turn -> payoff)
    n = len(merged)
    k1 = max(1, n // 3)
    k2 = max(k1 + 1, (2 * n) // 3)
    sep = " " if clean_text[:1].isascii() else ""
    return [
        sep.join(merged[:k1]),
        sep.join(merged[k1:k2]),
        sep.join(merged[k2:]),
    ]


def _compile_fish_and_eleven_tags(
    clean_text: str,
    emotion: str,
    clauses: List[str],
) -> Tuple[str, str, List[Tuple[str, str]]]:
    """Build clause-progressive inline acting markup for Fish Audio S1 `(tags)` and ElevenLabs v3 `[tags]`."""
    emo = emotion.lower().strip()
    arc_map: Dict[str, List[Tuple[str, str, str]]] = {
        # (arc_name, fish_tag, eleven_tag)
        "climax": [
            ("grit_setup", "(tense)", "[trembling]"),
            ("breath_turn", "(panting)", "[gasps]"),
            ("shonen_roar", "(shouting)", "[shouting]"),
        ],
        "angry": [
            ("cold_fury", "(angry)", "[angry]"),
            ("grit_build", "(tense)", "[fiercely]"),
            ("rage_burst", "(shouting)", "[shouting]"),
        ],
        "determined": [
            ("grounded_grit", "(serious)", "[firmly]"),
            ("breath_focus", "(sighing)", "[breathes deeply]"),
            ("heroic_vow", "(confident)", "[shouting]"),
        ],
        "startled": [
            ("shock_gasp", "(gasping)", "[gasps]"),
            ("urgent_alarm", "(panicked)", "[breathlessly]"),
            ("warning_cry", "(shouting)", "[urgently]"),
        ],
        "surprised": [
            ("jolt", "(surprised)", "[gasps]"),
            ("disbelief", "( breathless)", "[surprised]"),
            ("focus", "(urgent)", "[urgently]"),
        ],
        "cautious": [
            ("hushed_alert", "(whispering)", "[whispers]"),
            ("tense_scan", "(nervous)", "[cautiously]"),
            ("sharp_warn", "(urgent)", "[urgently]"),
        ],
        "whisper": [
            ("close_whisper", "(whispering)", "[whispers]"),
            ("held_breath", "(sighing)", "[softly]"),
            ("fading_whisper", "(whispering)", "[whispers]"),
        ],
        "cold": [
            ("icy_open", "(cold)", "[coldly]"),
            ("menacing_pause", "(calm)", "[deliberately]"),
            ("abyssal_threat", "(disdainful)", "[menacingly]"),
        ],
        "mysterious": [
            ("fog_murmur", "(mysterious)", "[softly]"),
            ("haunting_turn", "(sighing)", "[eerily]"),
            ("omen_close", "(whispering)", "[whispers]"),
        ],
        "sad": [
            ("tremble_open", "(sad)", "[sorrowfully]"),
            ("choked_sigh", "(sighing)", "[trembling]"),
            ("quiet_grief", "(tearful)", "[softly]"),
        ],
        "smirk": [
            ("wry_chuckle", "(chuckling)", "[chuckles]"),
            ("sharp_quip", "(confident)", "[smirking]"),
            ("cool_finish", "(confident)", "[confidently]"),
        ],
        "relieved": [
            ("exhale_relief", "(sighing)", "[sighs]"),
            ("warm_smile", "(relaxed)", "[warmly]"),
            ("gentle_close", "(soft)", "[softly]"),
        ],
    }

    beats = arc_map.get(emo)
    if not beats:
        return clean_text, clean_text, [("steady", clean_text)]

    fish_parts: List[str] = []
    el_parts: List[str] = []
    clause_arcs: List[Tuple[str, str]] = []
    if len(clauses) == 1:
        b = beats[-1] if emo in ("climax", "angry", "determined") else beats[0]
        fish_parts.append(f"{b[1]} {clauses[0]}")
        el_parts.append(f"{b[2]} {clauses[0]}")
        clause_arcs.append((b[0], clauses[0]))
    elif len(clauses) == 2:
        for c_txt, b in zip(clauses, (beats[0], beats[-1])):
            fish_parts.append(f"{b[1]} {c_txt}")
            el_parts.append(f"{b[2]} {c_txt}")
            clause_arcs.append((b[0], c_txt))
    else:
        for idx, c_txt in enumerate(clauses):
            b = beats[min(idx, len(beats) - 1)]
            fish_parts.append(f"{b[1]} {c_txt}")
            el_parts.append(f"{b[2]} {c_txt}")
            clause_arcs.append((b[0], c_txt))

    joiner = " " if clean_text[:1].isascii() else " "
    return joiner.join(fish_parts), joiner.join(el_parts), clause_arcs


def infer_role_archetype(speaker: str, asset_id: str = "") -> str:
    """Map speaker name or character asset_id to canonical anime voice archetype."""
    key = f"{speaker} {asset_id}".lower()
    if any(k in key for k in ("旁白", "narrator", "画外音", "announcer")):
        return "narrator_epic"
    if any(k in key for k in ("him", "herobrine", "warlord", "魔王", "深渊", "暗影", "warden", "villain")):
        return "abyssal_antagonist"
    if any(k in key for k in ("mentor", "hunter", "blacksmith", "老猎人", "前辈", "铁匠", "队长", "vanguard", "knight", "铁卫")):
        return "scarred_mentor"
    if any(k in key for k in ("alex", "ranger", "archer", "艾莉克斯", "女", "游侠", "heroine", "companion")):
        return "fierce_heroine"
    if any(k in key for k in ("mage", "scholar", "法师", "学者", "elder")):
        return "scholar_mage"
    return "shonen_protagonist"


def build_scene_acting_plan(
    shots: Sequence[object],
    language: Optional[LanguageCode] = None,
) -> Dict[str, DialogueActingBeat]:
    """Compile scene-contextual `DialogueActingBeat` objects for all spoken shots in a VSDL document."""
    spoken_entries: List[Tuple[str, str, str, str, str, str]] = []
    for idx, shot in enumerate(shots):
        dlg = getattr(shot, "dialogue", None)
        if dlg is None:
            continue
        raw_txt = str(getattr(dlg, "text", "") or "").strip()
        if not raw_txt:
            continue
        shot_id = str(getattr(shot, "id", f"shot_{idx:03d}"))
        scene_id = str(getattr(shot, "scene_id", None) or "scene_default")
        speaker = str(getattr(dlg, "speaker", "Hero") or "Hero").strip()
        emotion = str(getattr(dlg, "emotion", "neutral") or "neutral").strip().lower()

        # Find speaking character's asset_id if present
        asset_id = ""
        spk_inst = getattr(dlg, "speaker_instance_id", None)
        chars = getattr(shot, "characters", None) or []
        for ch in chars:
            if spk_inst and getattr(ch, "instance_id", "") == spk_inst:
                asset_id = str(getattr(ch, "asset", ""))
                break
        if not asset_id and chars:
            asset_id = str(getattr(chars[0], "asset", ""))

        spoken_entries.append((shot_id, scene_id, speaker, asset_id, raw_txt, emotion))

    plan: Dict[str, DialogueActingBeat] = {}
    for i, (shot_id, scene_id, speaker, asset_id, raw_txt, emotion) in enumerate(spoken_entries):
        clean_txt = strip_acting_tags(raw_txt)
        lang: LanguageCode = language or detect_text_language(clean_txt)
        archetype = infer_role_archetype(speaker, asset_id)

        prev_spk = prev_txt = prev_emo = None
        if i > 0 and spoken_entries[i - 1][1] == scene_id:
            prev_spk = spoken_entries[i - 1][2]
            prev_txt = strip_acting_tags(spoken_entries[i - 1][4])
            prev_emo = spoken_entries[i - 1][5]

        next_spk = next_txt = None
        if i + 1 < len(spoken_entries) and spoken_entries[i + 1][1] == scene_id:
            next_spk = spoken_entries[i + 1][2]
            next_txt = strip_acting_tags(spoken_entries[i + 1][4])

        intensity, mm_emo, spd_zh, spd_en, pitch_s = _EMOTION_ACTING_PROFILE.get(
            emotion, _EMOTION_ACTING_PROFILE["neutral"]
        )
        clauses = _split_dramatic_clauses(clean_txt)
        fish_txt, el_txt, clause_arcs = _compile_fish_and_eleven_tags(clean_txt, emotion, clauses)

        # Build rich contextual prompt for Volcengine Seed-TTS 2.0 & OpenAI Audio Acting Director
        if lang == "zh":
            base_dir = _ZH_ACTING_DIRECTIONS.get(emotion, _ZH_ACTING_DIRECTIONS["neutral"])
            ctx_prefix = f"上一句对手（{prev_spk}）刚以{prev_emo}语气说：「{prev_txt[:36]}」。" if prev_txt else ""
            volc_ctx = f"{ctx_prefix}{base_dir}"
            openai_dir = (
                f"你现在是顶级国漫/番剧配音演员，正在棚录角色【{speaker}】（人设：{archetype}）。"
                f"{ctx_prefix}当前镜头情绪：{emotion}（强度 {intensity:.2f}/1.0）。"
                f"表演要求：{base_dir} 只输出角色台词本身的演绎语音，严禁添加任何多余字词或解释！"
            )
        else:
            base_dir = _EN_ACTING_DIRECTIONS.get(emotion, _EN_ACTING_DIRECTIONS["neutral"])
            ctx_prefix = (
                f"Immediately reacting to {prev_spk} ({prev_emo}) saying: \"{prev_txt[:60]}\". "
                if prev_txt
                else ""
            )
            volc_ctx = f"{ctx_prefix}{base_dir}"
            openai_dir = (
                f"You are a top-tier theatrical anime voice actor in the booth playing '{speaker}' ({archetype}). "
                f"{ctx_prefix}Current shot emotion: {emotion} (intensity {intensity:.2f}/1.0). "
                f"Direction: {base_dir} Perform ONLY the exact spoken line with authentic breath and emotional dynamics—do NOT add or omit any words!"
            )

        plan[shot_id] = DialogueActingBeat(
            shot_id=shot_id,
            scene_id=scene_id,
            language=lang,
            speaker=speaker,
            role_archetype=archetype,
            raw_text=raw_txt,
            clean_text=clean_txt,
            emotion=emotion,
            intensity=intensity,
            prev_speaker=prev_spk,
            prev_text=prev_txt,
            prev_emotion=prev_emo,
            next_speaker=next_spk,
            next_text=next_txt,
            volcengine_context_prompt=volc_ctx,
            fish_tagged_text=fish_txt,
            eleven_v3_tagged_text=el_txt,
            openai_acting_instruction=openai_dir,
            minimax_emotion=mm_emo,
            speed_multiplier=spd_zh if lang == "zh" else spd_en,
            pitch_semitones=pitch_s,
            requires_sts_guide=bool(intensity >= 0.45 or lang == "zh"),
            clause_arcs=clause_arcs,
        )

    return plan
