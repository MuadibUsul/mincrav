"""Studio Character Voice Bank, Persistent Casting Registry & Zero-Shot Reference Anchors (`voice_bank.py`).

Provides deterministic, cross-shot & cross-project vocal identity locking for `Doubao-Seed-TTS-3.0`:
1. **Persistent Character Voice Binding Registry (`assets/voices/character_bindings.json`)**:
   - Binds any Speaker Name (e.g. `"史蒂夫"`, `"老猎人"`, `"Boss Cat"`, `"影刃"`) or Character Asset ID
     (e.g. `"steve_miner_v2"`, `"boss_orange_cat"`, `"shonen_swordsman_vrm"`) to an official `uranus_bigtts`
     speaker OR a zero-shot reference audio sample (`anchor:<stem>`).
2. **Official `Doubao-Seed-TTS-3.0` (`uranus_bigtts`) Speaker Catalog**:
   - Verified 3.0 voices via `references=[{"speaker": ...}]`.
3. **Zero-Shot Reference Audio Anchors (`references=[{"audio_data": <base64>}]`)**:
   - Any `.mp3` or `.wav` placed in `assets/voices/<key>.(mp3|wav)` locks 100% of that actor's vocal timbre.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Official `Doubao-Seed-TTS-3.0` (`POST /api/v3/tts/create`) verified `uranus_bigtts` speaker cast
DEFAULT_SEED_TTS_V3_SPEAKER_MAP: Dict[str, str] = {
    "shonen_protagonist": "zh_male_taocheng_uranus_bigtts",
    "scarred_mentor": "zh_male_m191_uranus_bigtts",
    "abyssal_antagonist": "zh_male_ruyayichen_uranus_bigtts",
    "fierce_heroine": "zh_female_vv_uranus_bigtts",
    "scholar_mage": "zh_male_ruyayichen_uranus_bigtts",
    "narrator_epic": "zh_male_m191_uranus_bigtts",
}

OFFICIAL_SEED_TTS_V3_CATALOG: List[Dict[str, str]] = [
    {
        "voice_id": "zh_male_taocheng_uranus_bigtts",
        "label": "陶成 · 阳光清朗青年男声",
        "gender": "male",
        "archetype": "shonen_protagonist",
        "tags": "主角, 少年, 坚毅, 3D/2D通用",
    },
    {
        "voice_id": "zh_male_m191_uranus_bigtts",
        "label": "M191 · 浑厚沧桑历战男低音",
        "gender": "male",
        "archetype": "scarred_mentor",
        "tags": "长者, 导师, 橘猫老大, 史诗旁白",
    },
    {
        "voice_id": "zh_male_ruyayichen_uranus_bigtts",
        "label": "儒雅逸辰 · 低沉磁性反派/智者",
        "gender": "male",
        "archetype": "abyssal_antagonist",
        "tags": "反派, HIM, 剑客, 奥术学者",
    },
    {
        "voice_id": "zh_female_vv_uranus_bigtts",
        "label": "VV · 清亮干练女主声线",
        "gender": "female",
        "archetype": "fierce_heroine",
        "tags": "女主, 精灵游侠, 飒爽少女",
    },
]

_B64_CACHE: Dict[str, Tuple[float, str]] = {}

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_\u4e00-\u9fff-]+")


def sanitize_voice_key(raw: str) -> str:
    cleaned = _SAFE_KEY_RE.sub("_", (raw or "").strip()).strip("_")
    return cleaned[:64] or "default_actor"


@dataclass(frozen=True)
class ResolvedVoiceReference:
    """Resolved `Doubao-Seed-TTS-3.0` `references[0]` descriptor (`audio_data` or `speaker`)."""

    mode: str  # "audio_data" | "speaker"
    voice_label: str
    reference_obj: Dict[str, str]


class CharacterVoiceBank:
    """Manages Studio voice anchors (`assets/voices/`), character bindings, and `Doubao-Seed-TTS-3.0` speakers."""

    def __init__(
        self,
        project_root: Path,
        speaker_overrides: Optional[Dict[str, str]] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.voices_dir = self.project_root / "assets" / "voices"
        self.minted_dir = self.project_root / "output" / ".voice_anchors"
        self.bindings_file = self.voices_dir / "character_bindings.json"
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.minted_dir.mkdir(parents=True, exist_ok=True)
        self.v3_speaker_map: Dict[str, str] = {
            **DEFAULT_SEED_TTS_V3_SPEAKER_MAP,
            **{
                k: v
                for k, v in (speaker_overrides or {}).items()
                if isinstance(v, str) and v.strip().endswith("_uranus_bigtts")
            },
        }

    def list_local_anchors(self) -> List[str]:
        found: List[str] = []
        for d in (self.voices_dir, self.minted_dir):
            if d.is_dir():
                for ext in ("*.mp3", "*.wav"):
                    for p in sorted(d.glob(ext)):
                        if p.stat().st_size > 512 and p.stem not in found:
                            found.append(p.stem)
        return found

    def list_bindings(self) -> Dict[str, Dict[str, Any]]:
        if not self.bindings_file.is_file():
            return {}
        try:
            data = json.loads(self.bindings_file.read_text(encoding="utf-8"))
            raw_b = data.get("bindings", data) if isinstance(data, dict) else {}
            return {str(k): dict(v) for k, v in raw_b.items() if isinstance(v, dict)}
        except Exception:
            return {}

    def set_binding(
        self,
        character_key: str,
        target_voice: str,
        default_emotion: str = "determined",
        character_asset_id: Optional[str] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        key = (character_key or "").strip()
        target = (target_voice or "").strip()
        if not key or not target:
            raise ValueError("character_key and target_voice are required")
        bindings = self.list_bindings()
        entry = {
            "character_key": key,
            "target_voice": target,
            "default_emotion": (default_emotion or "neutral").strip(),
            "character_asset_id": (character_asset_id or "").strip() or None,
            "notes": (notes or "").strip(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        bindings[key] = entry
        self.bindings_file.write_text(
            json.dumps({"version": "1.0", "bindings": bindings}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return entry

    def delete_binding(self, character_key: str) -> bool:
        bindings = self.list_bindings()
        key = (character_key or "").strip()
        if key not in bindings:
            return False
        del bindings[key]
        self.bindings_file.write_text(
            json.dumps({"version": "1.0", "bindings": bindings}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return True

    def resolve_bound_target(self, speaker_name: str) -> Optional[str]:
        if not speaker_name:
            return None
        bindings = self.list_bindings()
        spk = speaker_name.strip()
        if spk in bindings:
            return str(bindings[spk].get("target_voice") or "").strip() or None
        # Case-insensitive / sanitized fallback match
        spk_lower = spk.lower()
        for k, val in bindings.items():
            if k.lower() == spk_lower or (val.get("character_asset_id") or "").lower() == spk_lower:
                return str(val.get("target_voice") or "").strip() or None
        return None

    def _load_anchor_b64(self, key: str) -> Optional[Tuple[str, str]]:
        raw_k = key[len("anchor:") :] if key.startswith("anchor:") else key
        safe = sanitize_voice_key(raw_k)
        for base_dir in (self.voices_dir, self.minted_dir):
            for suffix in (".mp3", ".wav"):
                cand = base_dir / f"{safe}{suffix}"
                if cand.is_file() and cand.stat().st_size > 512:
                    mtime = cand.stat().st_mtime
                    ckey = str(cand.resolve())
                    cached = _B64_CACHE.get(ckey)
                    if cached is not None and abs(cached[0] - mtime) < 1e-3:
                        return cand.stem, cached[1]
                    b64 = base64.b64encode(cand.read_bytes()).decode("ascii")
                    _B64_CACHE[ckey] = (mtime, b64)
                    return cand.stem, b64
        return None

    def _resolve_target_string(self, target: str) -> Optional[ResolvedVoiceReference]:
        ev = (target or "").strip()
        if not ev:
            return None
        if ev.endswith("_uranus_bigtts") or ev.startswith(("S_", "ICL_")):
            return ResolvedVoiceReference(
                mode="speaker",
                voice_label=ev,
                reference_obj={"speaker": ev},
            )
        hit = self._load_anchor_b64(ev)
        if hit is not None:
            return ResolvedVoiceReference(
                mode="audio_data",
                voice_label=f"anchor:{hit[0]}",
                reference_obj={"audio_data": hit[1]},
            )
        return None

    def resolve_v3_reference(
        self,
        role_archetype: str,
        speaker_name: str = "",
        explicit_voice_id: Optional[str] = None,
    ) -> ResolvedVoiceReference:
        """Resolve optimal `references[0]` for `Doubao-Seed-TTS-3.0` (Explicit -> Bound -> Local Anchor -> Preset)."""
        # 1. Explicit voice override on the shot/call
        if explicit_voice_id:
            res_ev = self._resolve_target_string(explicit_voice_id)
            if res_ev is not None:
                return res_ev

        # 2. Persistent Character Voice Binding (`assets/voices/character_bindings.json`)
        bound_target = self.resolve_bound_target(speaker_name)
        if bound_target:
            res_bound = self._resolve_target_string(bound_target)
            if res_bound is not None:
                return res_bound

        # 3. Direct character-name audio file in `assets/voices/<speaker_name>.(mp3|wav)`
        if speaker_name:
            hit_spk = self._load_anchor_b64(speaker_name)
            if hit_spk is not None:
                return ResolvedVoiceReference(
                    mode="audio_data",
                    voice_label=f"anchor:{hit_spk[0]}",
                    reference_obj={"audio_data": hit_spk[1]},
                )

        # 4. Role-archetype studio voice anchor in `assets/voices/<role_archetype>.(mp3|wav)`
        hit_arch = self._load_anchor_b64(role_archetype)
        if hit_arch is not None:
            return ResolvedVoiceReference(
                mode="audio_data",
                voice_label=f"anchor:{hit_arch[0]}",
                reference_obj={"audio_data": hit_arch[1]},
            )

        # 5. Official `Doubao-Seed-TTS-3.0` `uranus_bigtts` speaker cast
        spk_id = self.v3_speaker_map.get(
            role_archetype,
            DEFAULT_SEED_TTS_V3_SPEAKER_MAP["shonen_protagonist"],
        )
        return ResolvedVoiceReference(
            mode="speaker",
            voice_label=spk_id,
            reference_obj={"speaker": spk_id},
        )
