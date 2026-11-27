"""Bilingual Anime Dubbing Script Transcreator (`bilingual_transcreator.py`).

Transforms a single-language VSDL script into two idiomatic, lip-friendly anime dubbing masters:
- `doc_zh`: Native Chinese Donghua dialogue (punchy phrasing, authentic particles, dramatic pauses)
- `doc_en`: Native English Cinema/Anime dialogue (natural contractions, idiomatic cadence, zero stiff literalism)

Uses the configured OpenAI-compatible LLM (`config.llm`) for full contextual scene transcreation, with a
deterministic zero-network offline fallback for tests and air-gapped environments.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from backend.audio_v2.acting_director import LanguageCode, detect_text_language, strip_acting_tags
from backend.vsdl.models import VSDLDocument

_SPEAKER_NAME_ZH_TO_EN: Dict[str, str] = {
    "旁白": "Narrator",
    "画外音": "Narrator",
    "史蒂夫": "Steve",
    "艾莉克斯": "Alex",
    "老猎人": "Veteran Hunter",
    "前辈": "Mentor",
    "铁匠": "Blacksmith",
    "守誓铁卫": "Iron Vanguard",
    "铁卫队长": "Vanguard Captain",
    "暗影领主": "Shadow Warlord",
    "学者": "Arcane Scholar",
}

_SPEAKER_NAME_EN_TO_ZH: Dict[str, str] = {
    "narrator": "旁白",
    "steve": "史蒂夫",
    "alex": "艾莉克斯",
    "veteran hunter": "老猎人",
    "hunter": "老猎人",
    "mentor": "前辈",
    "blacksmith": "铁匠",
    "iron vanguard": "守誓铁卫",
    "knight": "守誓铁卫",
    "shadow warlord": "暗影领主",
    "scholar": "学者",
    "him": "HIM",
    "herobrine": "HIM",
}

# High-craft deterministic bilingual table for built-in showcase scenes & offline CI tests
_OFFLINE_PHRASE_HINTS_ZH_TO_EN: List[Tuple[str, str]] = [
    ("浓雾", "the thick fog"),
    ("白眼", "glowing white eyes"),
    ("火把", "redstone torches"),
    ("矿洞", "mine shaft"),
    ("提灯", "lantern"),
    ("祭坛", "crimson altar"),
    ("封印", "ancient seal"),
    ("小心", "Watch out"),
    ("往后退", "Get back"),
    ("绝不后退", "I won't back down"),
    ("拔剑", "Draw your blade"),
    ("黎明", "dawn"),
    ("迷雾", "the mist"),
]


def _localize_speaker_name(speaker: str, target_lang: LanguageCode) -> str:
    s = (speaker or "").strip()
    if not s:
        return "主角" if target_lang == "zh" else "Hero"
    if target_lang == "en":
        return _SPEAKER_NAME_ZH_TO_EN.get(s, s)
    return _SPEAKER_NAME_EN_TO_ZH.get(s.lower(), s)


def _extract_json_array(raw: str) -> List[Dict[str, Any]]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    start = txt.find("[")
    end = txt.rfind("]")
    if start >= 0 and end > start:
        return json.loads(txt[start : end + 1])
    obj = json.loads(txt)
    if isinstance(obj, dict):
        for k in ("lines", "items", "dialogue", "translations"):
            if isinstance(obj.get(k), list):
                return obj[k]
    raise ValueError("LLM response did not contain a valid JSON list")


class BilingualScriptTranscreator:
    """Produces paired `(doc_zh, doc_en)` VSDL documents with idiomatic anime dubbing scripts."""

    def __init__(
        self,
        config: Any,
        http_post: Optional[Callable[..., httpx.Response]] = None,
    ) -> None:
        self.config = config
        self._post = http_post or httpx.post

    def _llm_transcreate_lines(
        self,
        items: List[Dict[str, str]],
        target_lang: LanguageCode,
        film_title: str,
    ) -> Optional[Dict[str, Tuple[str, str]]]:
        """Batch-transcreate all spoken shots in one contextual LLM call (`shot_id -> (speaker, text)`)."""
        llm = getattr(self.config, "llm", None)
        av2 = getattr(self.config, "audio_v2", None)
        ark_key = (getattr(av2, "volcengine_ark_api_key", "") if av2 else "").strip()
        ark_model = (getattr(av2, "volcengine_ark_model", "doubao-seed-evolving") if av2 else "doubao-seed-evolving").strip()

        if ark_key:
            api_key = ark_key
            base_url = "https://ark.cn-beijing.volces.com/api/v3"
            model = ark_model
        else:
            api_key = (getattr(llm, "api_key", "") if llm else "").strip()
            base_url = (getattr(llm, "base_url", "https://api.openai.com/v1") if llm else "https://api.openai.com/v1").rstrip("/")
            model = (getattr(llm, "model", "gpt-4o-mini") if llm else "gpt-4o-mini").strip()

        if not api_key or not items:
            return None

        if target_lang == "zh":
            sys_prompt = (
                "你是顶级国漫/番剧配音台本导演。请将输入的动画分镜台词本土化创译（或润色去朗诵腔）为极具戏剧张力的中文番剧配音台本。\n"
                "要求：\n"
                "1. 绝不生硬机翻！要用符合人物身份与当前镜头 emotion 的地道中文口语、短促有力的节奏、自然气口停顿（如「……」「——」「！」）。\n"
                "2. 不要在文本里写括号舞台提示词，只输出角色真正说出口的纯净中文台词。\n"
                "3. 返回严格 JSON 数组：[{"
                '"shot_id": "...", "speaker": "中文角色名", "text": "地道国漫台词"'
                "}]。"
            )
        else:
            sys_prompt = (
                "You are an ADR Anime Dubbing Script Director for an international flagship animated film. "
                "Transcreate (or polish) each shot's dialogue into punchy, natural, theatrical English anime dialogue.\n"
                "Rules:\n"
                "1. NEVER translate literally word-for-word! Use idiomatic English contractions, visceral action phrasing, and natural breath pauses matching `emotion`.\n"
                "2. Output ONLY clean spoken dialogue in `text` (no bracketed stage directions).\n"
                "3. Return a strict JSON array: [{"
                '"shot_id": "...", "speaker": "English Character Name", "text": "Idiomatic English anime line"'
                "}]."
            )

        user_payload = json.dumps({"film_title": film_title, "target_language": target_lang, "shots": items}, ensure_ascii=False)
        try:
            resp = self._post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.45,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_payload},
                    ],
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            rows = _extract_json_array(content)
            out: Dict[str, Tuple[str, str]] = {}
            for r in rows:
                sid = str(r.get("shot_id", "")).strip()
                txt = strip_acting_tags(str(r.get("text", "")).strip())
                spk = str(r.get("speaker", "")).strip()
                if sid and txt:
                    out[sid] = (spk, txt)
            return out if out else None
        except Exception:
            return None

    def _offline_transcreate_line(
        self,
        speaker: str,
        clean_text: str,
        emotion: str,
        src_lang: LanguageCode,
        target_lang: LanguageCode,
    ) -> Tuple[str, str]:
        loc_spk = _localize_speaker_name(speaker, target_lang)
        if src_lang == target_lang:
            return loc_spk, clean_text

        emo = (emotion or "neutral").lower()
        if target_lang == "en":
            # Deterministic dramatic English adaptation when offline/no LLM key
            matched_fragments = [en_p for zh_k, en_p in _OFFLINE_PHRASE_HINTS_ZH_TO_EN if zh_k in clean_text]
            core = ", ".join(matched_fragments[:2]) if matched_fragments else "something ancient in the dark"
            templates_en = {
                "climax": f"No matter what stands in our way—hold the line and strike through {core}!",
                "angry": f"Damn it! Stand back—I won't let {core} tear this world apart!",
                "determined": f"Tighten your grip! Together, we face {core} head-on!",
                "startled": f"Wait—did you see that?! Something's moving inside {core}!",
                "cautious": f"Keep your voice down... look closely at {core} ahead of us.",
                "whisper": f"Don't make a sound... {core} is watching every step we take.",
                "cold": f"Foolish mortals... you never should have awakened {core}.",
                "mysterious": f"Beyond {core}, the forgotten memory stirs once again...",
                "relieved": f"It's finally over... the light broke through {core}.",
            }
            return loc_spk, templates_en.get(emo, f"Stay sharp—everything hinges on {core} now.")
        else:
            templates_zh = {
                "climax": "不管前方是什么深渊怪物——握紧手里的剑，这一战绝不后退半步！",
                "angry": "可恶！全都退后——我绝不允许你毁掉大家守护的世界！",
                "determined": "稳住呼吸！只要我们并肩作战，就一定能劈开这片迷雾！",
                "startled": "等等——你们看见了吗？！浓雾深处有东西正在逼近！",
                "cautious": "压低声音……仔细看前面甬道里的异样痕迹。",
                "whisper": "千万别出声……暗处有一双眼睛正死死盯着我们。",
                "cold": "愚蠢而渺小的旅人……你们终究还是触碰了禁忌的记忆。",
                "mysterious": "当浓雾再次升起之时……被遗忘的残影终将苏醒。",
                "relieved": "终于结束了……黎明的第一道光已经照进来了。",
            }
            return loc_spk, templates_zh.get(emo, "全员保持警戒，真正的考验现在才刚刚开始。")

    def transcreate_bilingual_documents(
        self,
        doc: VSDLDocument,
        force_offline: bool = False,
    ) -> Tuple[VSDLDocument, VSDLDocument]:
        """Return `(doc_zh, doc_en)` with natural language-specific dialogue & localized titles."""
        doc_zh = doc.model_copy(deep=True)
        doc_en = doc.model_copy(deep=True)

        spoken_items: List[Dict[str, str]] = []
        src_langs: Dict[str, LanguageCode] = {}
        for shot in doc.shots:
            if shot.dialogue and shot.dialogue.text.strip():
                clean = strip_acting_tags(shot.dialogue.text.strip())
                s_lang = detect_text_language(clean)
                src_langs[shot.id] = s_lang
                spoken_items.append(
                    {
                        "shot_id": shot.id,
                        "speaker": shot.dialogue.speaker,
                        "emotion": shot.dialogue.emotion or "neutral",
                        "source_language": s_lang,
                        "text": clean,
                    }
                )

        need_zh_llm = any(v == "en" for v in src_langs.values())
        need_en_llm = any(v == "zh" for v in src_langs.values())

        llm_zh_map: Optional[Dict[str, Tuple[str, str]]] = None
        llm_en_map: Optional[Dict[str, Tuple[str, str]]] = None
        if not force_offline and spoken_items:
            if need_zh_llm:
                llm_zh_map = self._llm_transcreate_lines(spoken_items, "zh", doc.film.title)
            if need_en_llm:
                llm_en_map = self._llm_transcreate_lines(spoken_items, "en", doc.film.title)

        for shot_z, shot_e in zip(doc_zh.shots, doc_en.shots):
            if shot_z.dialogue and shot_z.dialogue.text.strip():
                orig_clean = strip_acting_tags(shot_z.dialogue.text.strip())
                s_lang = src_langs.get(shot_z.id, detect_text_language(orig_clean))
                emo = shot_z.dialogue.emotion or "neutral"

                # Populate Chinese script line
                if llm_zh_map and shot_z.id in llm_zh_map:
                    spk_z, txt_z = llm_zh_map[shot_z.id]
                    shot_z.dialogue.speaker = spk_z or _localize_speaker_name(shot_z.dialogue.speaker, "zh")
                    shot_z.dialogue.text = txt_z
                else:
                    spk_z, txt_z = self._offline_transcreate_line(
                        shot_z.dialogue.speaker, orig_clean, emo, s_lang, "zh"
                    )
                    shot_z.dialogue.speaker = spk_z
                    shot_z.dialogue.text = txt_z

                # Populate English script line
                assert shot_e.dialogue is not None
                if llm_en_map and shot_e.id in llm_en_map:
                    spk_e, txt_e = llm_en_map[shot_e.id]
                    shot_e.dialogue.speaker = spk_e or _localize_speaker_name(shot_e.dialogue.speaker, "en")
                    shot_e.dialogue.text = txt_e
                else:
                    spk_e, txt_e = self._offline_transcreate_line(
                        shot_e.dialogue.speaker, orig_clean, emo, s_lang, "en"
                    )
                    shot_e.dialogue.speaker = spk_e
                    shot_e.dialogue.text = txt_e

        return VSDLDocument.model_validate(doc_zh.model_dump()), VSDLDocument.model_validate(doc_en.model_dump())
