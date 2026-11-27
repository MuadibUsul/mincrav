"""LLM Director: converts a story idea into a strictly validated ProjectScript JSON.

Supports pluggable multi-genre Asset Packs (`assets/packs/<pack_id>/pack.json`),
uses any OpenAI-compatible Chat Completions endpoint via `httpx`, validates strictly
with Pydantic v2 `ProjectScript`, and includes a pack-aware offline template fallback
when no API key is configured.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from pydantic import ValidationError

from backend.config import AppConfig, PROJECT_ROOT
from backend.pipeline.asset_packs import AssetPackRegistry, ResolvedPack
from backend.schemas import ProjectScript, RenderPreset


class DirectorError(RuntimeError):
    """Raised when the LLM Director cannot produce a valid ProjectScript."""


def discover_assets(project_root: Path = PROJECT_ROOT, pack_id: str = "minecraft_voxel") -> Dict[str, List[str]]:
    """Discover assets for the active pack (pack-scoped first, then shared `assets/`)."""
    pack = AssetPackRegistry(project_root).get_pack(pack_id)
    return pack.discover_assets()


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise DirectorError(f"LLM response did not contain a JSON object: {raw_text[:200]}")
    return json.loads(cleaned[start : end + 1])


def generate_template_script(
    idea: str,
    render_preset: RenderPreset = "fast",
    resolution: Tuple[int, int] = (1080, 1920),
    fps: int = 30,
    scene_asset: Optional[str] = None,
    asset_pack: str = "minecraft_voxel",
    pack: Optional[ResolvedPack] = None,
) -> ProjectScript:
    """Deterministic zero-API-key fallback script generator tailored to the chosen Asset Pack."""
    short_id = f"proj_{uuid.uuid4().hex[:8]}"
    clean_idea = idea.strip() or "Two characters face an unexpected twist"
    title = clean_idea[:60]

    resolved_pack = pack or AssetPackRegistry(PROJECT_ROOT).get_pack(asset_pack)
    manifest = resolved_pack.manifest
    chosen_scene = scene_asset or manifest.default_scene
    rigs = manifest.default_rigs or ["hero.blend", "partner.blend"]
    rig_a = rigs[0]
    rig_b = rigs[1] if len(rigs) > 1 else rigs[0]

    # Genre-tailored character names, positions, and dialogue cadence
    if manifest.coordinate_mode == "voxel_int":
        char_a, char_b = "Steve", "Villager_1"
        pos_a_field = {"grid_pos": [0, 0, 0]}
        pos_b_field = {"grid_pos": [2, 0, 1]}
        line1 = f"Hold on! Look what just happened: {clean_idea[:90]}!"
        line2 = "Hrmm! That does not look safe at all!"
        line3 = "Grab your diamond sword and follow me!"
        act3 = "swing_sword"
    elif manifest.pack_id == "cyberpunk_scifi":
        char_a, char_b = "Kael", "Nova_AI"
        pos_a_field = {"world_pos": [-0.8, 0.0, 0.2], "move_to": [-0.2, 0.0, 0.6]}
        pos_b_field = {"world_pos": [1.4, 0.0, 0.8]}
        line1 = f"The neon grid just locked down: {clean_idea[:85]}."
        line2 = "Firewall breach confirmed. We have ninety seconds to extract."
        line3 = "Stay close. We cut through Sector Four right now."
        act3 = "walk"
    elif manifest.pack_id == "anime_cel":
        char_a, char_b = "Ren", "Aoi"
        pos_a_field = {"world_pos": [-0.9, 0.0, 0.0]}
        pos_b_field = {"world_pos": [1.1, 0.0, 0.5]}
        line1 = f"Wait... did you really mean it about {clean_idea[:80]}?"
        line2 = "Of course! We promised we would never back down."
        line3 = "Then let's finish this before sunset!"
        act3 = "talk"
    elif manifest.pack_id == "studio_podcast":
        char_a, char_b = "Host_Alex", "Guest_Maya"
        pos_a_field = {"world_pos": [-1.0, 0.0, 0.0]}
        pos_b_field = {"world_pos": [1.0, 0.0, 0.0]}
        line1 = f"Welcome back to the studio! Today we are unpacking: {clean_idea[:85]}."
        line2 = "Thanks for having me! The biggest surprise is how fast everything is shifting."
        line3 = "Let's break down the three key takeaways for everyone watching."
        act3 = "talk"
    else:
        char_a, char_b = "Lead_1", "Partner_2"
        pos_a_field = {"world_pos": [-1.0, 0.0, 0.0]}
        pos_b_field = {"world_pos": [1.2, 0.0, 0.5]}
        line1 = f"Look at this: {clean_idea[:90]}."
        line2 = "I did not expect that at all!"
        line3 = "Let's see what happens next."
        act3 = "walk"

    return ProjectScript.model_validate(
        {
            "project_id": short_id,
            "title": title,
            "render_preset": render_preset,
            "resolution": list(resolution),
            "fps": fps,
            "asset_pack": manifest.pack_id,
            "scene_asset": chosen_scene,
            "shots": [
                {
                    "shot_id": 1,
                    "duration_sec": 3.0,
                    "dialogue": {
                        "character": char_a,
                        "text": line1,
                        "emotion": "surprised",
                    },
                    "camera": {"preset": "wide", "target_char": char_a},
                    "actors": [
                        {
                            "name": char_a,
                            "rig_asset": rig_a,
                            **pos_a_field,
                            "facing": "N",
                            "action": "talk",
                        },
                        {
                            "name": char_b,
                            "rig_asset": rig_b,
                            **pos_b_field,
                            "facing": "W",
                            "action": "idle",
                        },
                    ],
                    "sfx": [],
                },
                {
                    "shot_id": 2,
                    "duration_sec": 2.5,
                    "dialogue": {
                        "character": char_b,
                        "text": line2,
                        "emotion": "angry" if manifest.coordinate_mode == "voxel_int" else "neutral",
                    },
                    "camera": {"preset": "close_up", "target_char": char_b},
                    "actors": [
                        {
                            "name": char_a,
                            "rig_asset": rig_a,
                            **{k: v for k, v in pos_a_field.items() if k != "move_to"},
                            "facing": "E",
                            "action": "shock",
                        },
                        {
                            "name": char_b,
                            "rig_asset": rig_b,
                            **pos_b_field,
                            "facing": "W",
                            "action": "talk",
                        },
                    ],
                    "sfx": [],
                },
                {
                    "shot_id": 3,
                    "duration_sec": 2.5,
                    "dialogue": {
                        "character": char_a,
                        "text": line3,
                        "emotion": "happy",
                    },
                    "camera": {"preset": "slow_push_in", "target_char": char_a},
                    "actors": [
                        {
                            "name": char_a,
                            "rig_asset": rig_a,
                            **pos_a_field,
                            "facing": "N",
                            "action": act3,
                        },
                        {
                            "name": char_b,
                            "rig_asset": rig_b,
                            **pos_b_field,
                            "facing": "N",
                            "action": "idle",
                        },
                    ],
                    "sfx": [],
                },
            ],
        }
    )


class LLMDirector:
    """Generates validated `ProjectScript` JSON tailored to any installed Asset Pack."""

    def __init__(self, config: AppConfig, project_root: Path = PROJECT_ROOT) -> None:
        self.config = config
        self.project_root = project_root.resolve()
        self.registry = AssetPackRegistry(self.project_root)

    def _build_system_prompt(
        self,
        project_id: str,
        pack: ResolvedPack,
        render_preset: RenderPreset,
        resolution: Tuple[int, int],
        fps: int,
        scene_asset: str,
        assets: Dict[str, List[str]],
    ) -> str:
        schema_json = json.dumps(ProjectScript.model_json_schema(), indent=2)
        coord_rule = (
            "- All actors MUST use integer `grid_pos: [x, y, z]` with y=0 for ground."
            if pack.manifest.coordinate_mode == "voxel_int"
            else "- Actors should use smooth float `world_pos: [x, 0.0, z]` (and optional `move_to: [x, 0.0, z]`)."
        )
        return (
            f"You are the 3D Animation Director for Asset Pack: {pack.manifest.name} ({pack.manifest.category}).\n"
            f"Style Direction: {pack.manifest.director_style_prompt}\n"
            "Convert the user's story idea into a SINGLE JSON object strictly conforming to this Pydantic v2 JSON schema.\n"
            "Rules:\n"
            f"- Set project_id to {project_id!r}, asset_pack to {pack.manifest.pack_id!r}, "
            f"render_preset to {render_preset!r}, resolution to [{resolution[0]}, {resolution[1]}], "
            f"fps to {fps}, scene_asset to {scene_asset!r}.\n"
            "- Output 3 to 6 punchy shots with ascending shot_id starting at 1.\n"
            f"{coord_rule}\n"
            "- camera.target_char MUST exactly match one of the actors' name in that shot.\n"
            "- Allowed camera presets: wide, close_up, over_shoulder, slow_push_in, shake.\n"
            "- Allowed emotions: neutral, happy, angry, surprised, sad.\n"
            "- Allowed facing: N, S, E, W.\n"
            f"- Preferred rig_asset filenames: {assets['rigs']}.\n"
            f"- Preferred actions: {assets['actions']}.\n"
            f"- Available SFX files (only use if listed, otherwise []): {assets['sfx']}.\n"
            f"- Available BGM files (optional): {assets['bgm']}.\n"
            "- Return ONLY valid JSON with no markdown or extra fields.\n\n"
            f"JSON Schema:\n{schema_json}"
        )

    def _call_openai_compatible(self, messages: List[Dict[str, str]]) -> str:
        base_url = self.config.llm.base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.llm.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.config.llm.model,
            "temperature": self.config.llm.temperature,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        resp = httpx.post(url, headers=headers, json=payload, timeout=60.0)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    def generate_script(
        self,
        idea: str,
        render_preset: Optional[RenderPreset] = None,
        resolution: Optional[Tuple[int, int]] = None,
        fps: Optional[int] = None,
        scene_asset: Optional[str] = None,
        asset_pack: str = "minecraft_voxel",
        use_template_if_no_key: bool = True,
    ) -> ProjectScript:
        preset = render_preset or self.config.render_preset
        res = resolution or self.config.resolution
        target_fps = fps or self.config.fps
        pack = self.registry.get_pack(asset_pack)
        assets = pack.discover_assets()
        chosen_scene = scene_asset or assets["scenes"][0]

        if not self.config.llm.api_key.strip():
            if use_template_if_no_key:
                return generate_template_script(
                    idea=idea,
                    render_preset=preset,
                    resolution=res,
                    fps=target_fps,
                    scene_asset=chosen_scene,
                    asset_pack=pack.manifest.pack_id,
                    pack=pack,
                )
            raise DirectorError("LLM API key is not configured in config.json or .env")

        project_id = f"proj_{uuid.uuid4().hex[:8]}"
        system_prompt = self._build_system_prompt(
            project_id=project_id,
            pack=pack,
            render_preset=preset,
            resolution=res,
            fps=target_fps,
            scene_asset=chosen_scene,
            assets=assets,
        )
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Story idea: {idea.strip()}"},
        ]

        last_err: Optional[Exception] = None
        for attempt in range(2):
            try:
                raw = self._call_openai_compatible(messages)
                parsed = _extract_json_object(raw)
                return ProjectScript.model_validate(parsed)
            except (ValidationError, json.JSONDecodeError, KeyError, httpx.HTTPError) as exc:
                last_err = exc
                if attempt == 0:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Your JSON failed validation with error: {exc}. "
                            "Fix the JSON and return ONLY the corrected valid JSON object.",
                        }
                    )
                else:
                    break

        raise DirectorError(f"Failed to generate valid ProjectScript after retry: {last_err}")
