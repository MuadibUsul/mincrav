"""4-Stem Adaptive Film Score Composer & Dramatic Silence-Drop / Beat-Hit Engine.

Replaces static single-loop background music with dynamic, emotion-driven film scoring:
1. 3 Cinema Score Themes (`epic_vanguard`, `mystery_red_door`, `frost_alliance`), each composed of
   4 phase-locked stereo stems (`pad`, `ostinato`, `taiko`, `brass`):
   - `calm / neutral` -> `Pad` + gentle `Ostinato`
   - `determined / cautious / tension` -> `Pad` + `Ostinato` + `Taiko` pulse
   - `climax / startled / angry` -> Full 4-stem orchestral climax (`Pad + Ostinato + Taiko + Heroic Brass`)!
2. Dramatic `SilenceDropInterval` + `impact_braaam_hit.wav`:
   - Automatically ducks the score into tense near-silence `0.38s` right before major story reveals
     (`door_open` or first `climax` cut) and detonates a deep brass/taiko Braaam hit on the reveal frame!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SilenceDropInterval:
    start_sec: float
    end_sec: float
    floor_gain: float = 0.06


STEM_NAMES: Tuple[str, str, str, str] = ("pad", "ostinato", "taiko", "brass")

# Per-emotion 4-stem mix weights `(pad, ostinato, taiko, brass)`
EMOTION_STEM_WEIGHTS: Dict[str, Tuple[float, float, float, float]] = {
    "calm": (0.95, 0.26, 0.0, 0.0),
    "relieved": (0.95, 0.30, 0.0, 0.12),
    "sad": (0.95, 0.32, 0.0, 0.16),
    "whisper": (0.72, 0.16, 0.0, 0.0),
    "mysterious": (0.88, 0.34, 0.14, 0.0),
    "cold": (0.86, 0.38, 0.22, 0.10),
    "solemn": (0.92, 0.44, 0.28, 0.18),
    "neutral": (0.90, 0.46, 0.12, 0.0),
    "smirk": (0.88, 0.56, 0.24, 0.12),
    "serious": (0.90, 0.64, 0.38, 0.14),
    "cautious": (0.92, 0.72, 0.42, 0.0),
    "determined": (0.88, 0.86, 0.68, 0.45),
    "dramatic": (0.88, 0.90, 0.80, 0.65),
    "surprised": (0.85, 0.92, 0.88, 0.78),
    "startled": (0.85, 0.95, 0.92, 0.85),
    "angry": (0.85, 1.00, 1.00, 0.90),
    "climax": (0.90, 1.00, 1.00, 1.00),
}


def infer_score_theme(
    context_hint: str,
    explicit_theme: Optional[str] = None,
    legacy_bgm_asset: Optional[str] = None,
) -> str:
    """Select the best 4-stem score theme from explicit config, legacy BGM name, or environment/title keywords."""
    if explicit_theme and explicit_theme not in ("auto", ""):
        return explicit_theme

    hint = f"{context_hint} {legacy_bgm_asset or ''}".lower()
    if any(k in hint for k in ("vanguard", "knight", "fortress", "citadel", "黑铁", "要塞", "守誓")):
        return "epic_vanguard"
    if any(k in hint for k in ("horror", "red_door", "heartbeat", "dungeon", "红门", "惊悚", "诡异")):
        return "mystery_red_door"
    return "frost_alliance"


class AdaptiveStemComposer:
    """Plans 4-stem synchronized BGM regions, dramatic pre-reveal silence drops, and Braaam hit accents."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.stems_dir = self.project_root / "assets" / "bgm" / "stems"
        self.sfx_dir = self.project_root / "assets" / "sfx"

    def has_theme_stems(self, theme_id: str) -> bool:
        return all((self.stems_dir / f"{theme_id}_{st}.wav").is_file() for st in STEM_NAMES)

    def build_adaptive_score_plan(
        self,
        shot_manifests: Sequence[Any],
        fps: int,
        base_bgm_volume: float = 0.24,
        theme_id: str = "frost_alliance",
    ) -> Tuple[List[Dict[str, Any]], List[SilenceDropInterval], List[Dict[str, Any]]]:
        """Return `(bgm_region_dicts, silence_drops, braaam_accent_dicts)` across the full film timeline."""
        if theme_id == "none" or base_bgm_volume <= 1e-4 or not self.has_theme_stems(theme_id):
            return [], [], []

        bgm_regions: List[Dict[str, Any]] = []
        silence_drops: List[SilenceDropInterval] = []
        accents: List[Dict[str, Any]] = []

        cursor_f = 0
        climax_accented = False
        braaam_wav = self.sfx_dir / "impact_braaam_hit.wav"

        # Group contiguous shots with identical effective emotion into smooth merged stem regions!
        shot_spans: List[Tuple[float, float, str]] = []
        for idx, sm in enumerate(shot_manifests):
            sm_d = sm if isinstance(sm, dict) else sm.__dict__
            s_len = int(sm_d.get("local_frame_end", 48))
            s_sec = cursor_f / float(fps)
            e_sec = (cursor_f + s_len) / float(fps)

            dlg = sm_d.get("dialogue") or {}
            emo = str(dlg.get("emotion") or "").strip().lower()
            if not emo:
                preset = str((sm_d.get("lighting") or {}).get("preset") or "")
                if preset in ("interior_red_glow",):
                    emo = "climax"
                elif preset in ("epic_godrays",):
                    emo = "determined" if idx == 0 else "climax"
                else:
                    emo = "cautious" if idx > 0 else "calm"

            # Check for dramatic reveal events (`door_open` or first `climax` cut after t >= 1.8s)
            reveal_sec: Optional[float] = None
            for ev in sm_d.get("events") or []:
                if ev.get("kind") == "door_open":
                    gf = int(ev.get("global_frame", cursor_f))
                    reveal_sec = gf / float(fps)
                    emo = "climax"
                    break
            if reveal_sec is None and emo == "climax" and not climax_accented and s_sec >= 1.8:
                reveal_sec = s_sec

            if reveal_sec is not None and reveal_sec > 0.45:
                climax_accented = True
                silence_drops.append(
                    SilenceDropInterval(
                        start_sec=max(0.0, reveal_sec - 0.38),
                        end_sec=reveal_sec,
                        floor_gain=0.06,
                    )
                )
                if braaam_wav.is_file():
                    accents.append(
                        {
                            "wav_path": braaam_wav,
                            "start_sec": reveal_sec,
                            "volume": min(0.68, base_bgm_volume * 2.4),
                            "pan": 0.0,
                            "reverb_send": 0.25,
                        }
                    )

            if shot_spans and shot_spans[-1][2] == emo:
                shot_spans[-1] = (shot_spans[-1][0], e_sec, emo)
            else:
                shot_spans.append((s_sec, e_sec, emo))

            cursor_f += s_len

        for span_s, span_e, emo in shot_spans:
            weights = EMOTION_STEM_WEIGHTS.get(emo, EMOTION_STEM_WEIGHTS["neutral"])
            dur = span_e - span_s
            fade_t = min(1.1, max(0.18, dur * 0.22))
            for st_name, w in zip(STEM_NAMES, weights):
                if w <= 0.02:
                    continue
                st_path = self.stems_dir / f"{theme_id}_{st_name}.wav"
                bgm_regions.append(
                    {
                        "wav_path": st_path,
                        "start_sec": span_s,
                        "end_sec": span_e,
                        "volume": round(base_bgm_volume * w * 0.72, 4),
                        "fade_sec": fade_t,
                        "phase_locked": True,
                    }
                )

        return bgm_regions, silence_drops, accents
