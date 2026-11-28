"""Reusable Character-Locked Keyframe-to-Cinema 2D Anime Pipeline (`backend/render_cloud/keyframed_anime_cinema.py`).

Industrial Route B infrastructure for MC-AutoStudio:
1. `CharacterIdentity` & `SceneEnvironmentBible`: Character-agnostic visual DNA + reference sheet registry.
   Works for ANY cast, ANY world, and ANY hand-drawn 2D/2.5D anime style.
2. Multi-Reference Keyframe Forging (`doubao-seedream-5-5-261028`):
   Locks exact character design, markings, outfits, proportions, and scene lighting from the user's
   reference design boards into full-bleed 16:9 2K anime film stills (`first_frame.png` + optional `last_frame.png`),
   with explicit anti-grid / anti-text / single-frame director guardrails.
3. Fluid Cinema Acting & Camera Motion (`doubao-seedance-2-5-260628` / `doubao-seedance-2-5-flash-261115`):
   Generates natural physics, fur/cloth secondary motion, expressive facial acting, and complex camera
   choreography (whip-pans, low-angle tilts, tracking shots) anchored by `first_frame` (+ optional `last_frame`).
4. Content-Addressed SHA-256 Caching + Portable FFmpeg Conformance + `CinemaMixBus` Audio Mastering:
   Zero wasted API credits on re-runs; seamless integration with local `IndexTTS-2` voices & subtitles.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.config import AppConfig, PROJECT_ROOT, load_config
from backend.render_cloud.google_flow_adapter import (
    DEFAULT_GFLOW_VIDEO_MODEL,
    GoogleFlowCLIAdapter,
)
from backend.render_cloud.google_gemini_media import (
    DEFAULT_GEMINI_IMAGE_MODEL,
    DEFAULT_VEO_MODEL,
    GoogleGeminiMediaClient,
    resolve_gemini_api_key,
)
from backend.render_cloud.volcengine_ark_i2v import (
    DEFAULT_ARK_BASE_URL,
    DEFAULT_SEEDANCE_PRO_MODEL,
    DEFAULT_SEEDREAM_MODEL,
    VolcengineArkMediaClient,
)


SINGLE_FILM_STILL_GUARDRAIL = (
    "IMPORTANT: The reference images include character turnaround sheets and/or scene art ONLY for identity and "
    "style consistency. Output ONE single full-bleed 16:9 theatrical 2D animated film still. "
    "STRICTLY NO character sheet grid, NO split panels, NO multiple views of the same character, NO text, "
    "NO Chinese/English labels, NO captions, NO watermarks, NO white margins or borders."
)


@dataclass(frozen=True)
class CharacterIdentity:
    """Reusable character identity card binding reference art sheets + canonical visual DNA."""

    character_id: str
    display_name: str
    reference_images: Tuple[Path, ...]
    visual_dna: str
    voice_ref_wav: Optional[Path] = None


@dataclass(frozen=True)
class SceneEnvironmentBible:
    """Reusable stage/world style bible ensuring identical set design, palette & lighting across all shots."""

    scene_id: str
    style_bible: str
    lighting_dna: str
    reference_image: Optional[Path] = None
    negative_constraints: str = (
        "no 3D CGI plastic sheen, no flat geometric vector clipart, no text or subtitles, "
        "no character turnaround sheet layout, no split screen"
    )


@dataclass(frozen=True)
class CinemaShotSpec:
    """Character-agnostic specification for one keyframed anime cinema shot."""

    shot_id: str
    duration_sec: int
    characters: Tuple[str, ...]
    first_frame_prompt: str
    motion_prompt: str
    last_frame_prompt: Optional[str] = None
    extra_ref_images: Tuple[Path, ...] = ()
    include_characters_in_first_frame: bool = True
    include_characters_in_last_frame: bool = True
    include_scene_ref_in_first: bool = True
    include_scene_ref_in_last: bool = True
    image_model: str = DEFAULT_SEEDREAM_MODEL
    video_model: str = DEFAULT_SEEDANCE_PRO_MODEL
    resolution: str = "1080p"
    generate_native_audio: bool = False
    target_width: int = 1920
    target_height: int = 1080
    target_fps: int = 24


@dataclass
class KeyframedShotResult:
    shot_id: str
    first_frame_png: Path
    last_frame_png: Optional[Path]
    raw_video_mp4: Path
    conformed_mp4: Path
    qa_frames: List[Path] = field(default_factory=list)
    cache_hit_keyframes: bool = False
    cache_hit_video: bool = False
    video_task_id: str = ""
    elapsed_sec: float = 0.0
    metadata_json: Optional[Path] = None


def _file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _payload_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


class KeyframedAnimeCinemaPipeline:
    """Reusable production engine: Character Bible -> Seedream 5.5 Keyframes -> Seedance 2.5 Video -> FFmpeg Conform."""

    def __init__(
        self,
        *,
        scene_bible: SceneEnvironmentBible,
        characters: Sequence[CharacterIdentity],
        output_dir: Path,
        provider: str = "auto",  # "auto" | "google_gemini" | "google_flow" | "volcengine_ark"
        flow_project_id: str = "",
        client: Optional[Any] = None,
        cfg: Optional[AppConfig] = None,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.project_root = project_root.resolve()
        self.cfg = cfg or load_config(root=self.project_root)
        self.scene_bible = scene_bible
        self.characters: Dict[str, CharacterIdentity] = {c.character_id: c for c in characters}
        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ffmpeg_exe = self.cfg.ffmpeg_executable(self.project_root)
        self.ffprobe_exe = self.cfg.ffprobe_executable(self.project_root)

        if client is not None:
            self.client = client
            if isinstance(client, GoogleGeminiMediaClient):
                self.provider = "google_gemini"
            elif isinstance(client, GoogleFlowCLIAdapter):
                self.provider = "google_flow"
            else:
                self.provider = "volcengine_ark"
        else:
            gem_key = resolve_gemini_api_key(self.project_root)
            ark_key = (
                self.cfg.audio_v2.volcengine_ark_api_key
                or self.cfg.i2v.i2v_api_key
                or self.cfg.i2v.t2i_api_key
            ).strip()
            chosen = provider.strip().lower()
            if chosen == "auto":
                chosen = "google_gemini" if gem_key else "volcengine_ark"
            self.provider = chosen
            if chosen == "google_gemini":
                self.client = GoogleGeminiMediaClient(api_key=gem_key, timeout_sec=180.0, project_root=self.project_root)
            elif chosen == "google_flow":
                self.client = GoogleFlowCLIAdapter(
                    gflow_bin=self.cfg.render_cluster.gflow_executable,
                    project_id=flow_project_id,
                    project_root=self.project_root,
                    min_interval_sec=self.cfg.render_cluster.gflow_min_interval_sec,
                    max_shots_per_run=self.cfg.render_cluster.gflow_max_shots_per_run,
                )
            else:
                self.client = VolcengineArkMediaClient(
                    api_key=ark_key,
                    base_url=DEFAULT_ARK_BASE_URL,
                    timeout_sec=180.0,
                )

    def _collect_refs(
        self,
        shot: CinemaShotSpec,
        *,
        include_scene: bool,
        include_characters: bool,
        extra_paths: Sequence[Path] = (),
    ) -> Tuple[List[Path], List[str]]:
        refs: List[Path] = []
        dna_lines: List[str] = []
        if include_scene and self.scene_bible.reference_image and self.scene_bible.reference_image.is_file():
            refs.append(self.scene_bible.reference_image.resolve())
        if include_characters:
            for cid in shot.characters:
                ch = self.characters.get(cid)
                if ch is None:
                    raise KeyError(f"Unknown character_id {cid!r} in shot {shot.shot_id!r}")
                for rp in ch.reference_images:
                    if rp.is_file():
                        refs.append(rp.resolve())
                dna_lines.append(f"- {ch.display_name}: {ch.visual_dna.strip()}")
        for ep in list(shot.extra_ref_images) + list(extra_paths):
            if ep is not None and ep.is_file():
                p = ep.resolve()
                if p not in refs:
                    refs.append(p)
        return refs, dna_lines

    def build_keyframe_prompt(
        self,
        shot: CinemaShotSpec,
        frame_prompt: str,
        *,
        include_characters: bool,
        dna_lines: Sequence[str],
    ) -> str:
        parts = [
            f"Art Style: {self.scene_bible.style_bible.strip()}.",
            f"Lighting & Atmosphere: {self.scene_bible.lighting_dna.strip()}.",
        ]
        if include_characters and dna_lines:
            parts.append("Character Identity Lock (match reference design sheets faithfully):\n" + "\n".join(dna_lines))
        parts.append(f"Shot Composition & Acting: {frame_prompt.strip()}.")
        parts.append(SINGLE_FILM_STILL_GUARDRAIL)
        if self.scene_bible.negative_constraints:
            parts.append(f"Avoid: {self.scene_bible.negative_constraints.strip()}.")
        return "\n".join(parts)

    def forge_shot_keyframes(
        self,
        shot: CinemaShotSpec,
        *,
        prev_shot_last_frame: Optional[Path] = None,
        force_regenerate: bool = False,
    ) -> Tuple[Path, Optional[Path], bool]:
        """Generate (or return cached) 2K Seedream 5.5 `first_frame.png` and optional `last_frame.png`."""
        shot_dir = self.output_dir / shot.shot_id
        shot_dir.mkdir(parents=True, exist_ok=True)
        first_png = shot_dir / "first_frame.png"
        last_png = (shot_dir / "last_frame.png") if shot.last_frame_prompt else None
        cache_meta_path = shot_dir / "keyframes_cache.json"

        extra_first = [prev_shot_last_frame] if (prev_shot_last_frame and prev_shot_last_frame.is_file()) else []
        refs_first, dna_first = self._collect_refs(
            shot,
            include_scene=shot.include_scene_ref_in_first,
            include_characters=shot.include_characters_in_first_frame,
            extra_paths=extra_first,
        )
        prompt_first = self.build_keyframe_prompt(
            shot,
            shot.first_frame_prompt,
            include_characters=shot.include_characters_in_first_frame,
            dna_lines=dna_first,
        )

        refs_last: List[Path] = []
        prompt_last = ""
        if shot.last_frame_prompt:
            refs_last, dna_last = self._collect_refs(
                shot,
                include_scene=shot.include_scene_ref_in_last,
                include_characters=shot.include_characters_in_last_frame,
            )
            prompt_last = self.build_keyframe_prompt(
                shot,
                shot.last_frame_prompt,
                include_characters=shot.include_characters_in_last_frame,
                dna_lines=dna_last,
            )

        sig = _payload_hash(
            {
                "image_model": shot.image_model,
                "w": shot.target_width,
                "h": shot.target_height,
                "prompt_first": prompt_first,
                "refs_first": [_file_sha256_short(p) for p in refs_first],
                "prompt_last": prompt_last,
                "refs_last": [_file_sha256_short(p) for p in refs_last],
            }
        )
        if not force_regenerate and cache_meta_path.is_file() and first_png.is_file():
            cached = json.loads(cache_meta_path.read_text(encoding="utf-8"))
            if cached.get("sig") == sig and (last_png is None or last_png.is_file()):
                return first_png, last_png, True

        eff_img_model = shot.image_model
        if self.provider == "google_gemini" and eff_img_model.startswith("doubao-"):
            eff_img_model = DEFAULT_GEMINI_IMAGE_MODEL

        self.client.generate_anime_image(
            prompt=prompt_first,
            out_png=first_png,
            model=eff_img_model,
            width=shot.target_width,
            height=shot.target_height,
            reference_image=refs_first[0] if refs_first else None,
            extra_reference_images=refs_first[1:] if len(refs_first) > 1 else None,
            watermark=False,
        )

        if last_png is not None and shot.last_frame_prompt:
            # Also pass freshly generated `first_frame.png` as an anchor so wall/cabinet/lighting stay 100% identical!
            last_refs_with_first = [first_png] + [r for r in refs_last if r != first_png]
            self.client.generate_anime_image(
                prompt=prompt_last,
                out_png=last_png,
                model=eff_img_model,
                width=shot.target_width,
                height=shot.target_height,
                reference_image=last_refs_with_first[0],
                extra_reference_images=last_refs_with_first[1:] if len(last_refs_with_first) > 1 else None,
                watermark=False,
            )

        cache_meta_path.write_text(
            json.dumps(
                {
                    "sig": sig,
                    "image_model": shot.image_model,
                    "prompt_first": prompt_first,
                    "prompt_last": prompt_last,
                    "first_frame": str(first_png),
                    "last_frame": str(last_png) if last_png else None,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return first_png, last_png, False

    def render_shot(
        self,
        shot: CinemaShotSpec,
        *,
        first_frame_override: Optional[Path] = None,
        last_frame_override: Optional[Path] = None,
        prev_shot_last_frame: Optional[Path] = None,
        force_regenerate_keyframes: bool = False,
        force_regenerate_video: bool = False,
    ) -> KeyframedShotResult:
        """Full end-to-end shot generation: Keyframes -> Seedance 2.5 Video -> 1080p 24fps Conform + QA Frames."""
        t0 = time.monotonic()
        shot_dir = self.output_dir / shot.shot_id
        shot_dir.mkdir(parents=True, exist_ok=True)

        if first_frame_override and first_frame_override.is_file():
            first_png = first_frame_override.resolve()
            last_png = last_frame_override.resolve() if (last_frame_override and last_frame_override.is_file()) else None
            kf_hit = True
        else:
            first_png, last_png, kf_hit = self.forge_shot_keyframes(
                shot,
                prev_shot_last_frame=prev_shot_last_frame,
                force_regenerate=force_regenerate_keyframes,
            )

        raw_mp4 = shot_dir / "seedance_raw.mp4"
        conformed_mp4 = shot_dir / f"{shot.shot_id}_1080p24.mp4"
        vid_cache_path = shot_dir / "video_cache.json"

        full_motion_prompt = (
            f"{shot.motion_prompt.strip()} "
            f"Style: {self.scene_bible.style_bible.strip()}, smooth theatrical 2D animation, "
            "natural weight and follow-through, consistent character model, crisp hand-drawn ink lines."
        )
        vid_sig = _payload_hash(
            {
                "video_model": shot.video_model,
                "duration_sec": shot.duration_sec,
                "resolution": shot.resolution,
                "generate_native_audio": shot.generate_native_audio,
                "motion_prompt": full_motion_prompt,
                "first_sha": _file_sha256_short(first_png),
                "last_sha": _file_sha256_short(last_png) if last_png else "",
            }
        )

        vid_hit = False
        task_id = ""
        if not force_regenerate_video and vid_cache_path.is_file() and conformed_mp4.is_file() and raw_mp4.is_file():
            vc = json.loads(vid_cache_path.read_text(encoding="utf-8"))
            if vc.get("sig") == vid_sig:
                vid_hit = True
                task_id = str(vc.get("task_id") or "")

        if not vid_hit:
            if self.provider == "google_flow":
                eff_flow_model = shot.video_model
                if eff_flow_model.startswith("doubao-"):
                    eff_flow_model = DEFAULT_GFLOW_VIDEO_MODEL
                flow_res = self.client.generate_video_shot(
                    prompt=full_motion_prompt,
                    out_dir=shot_dir / "gflow_work",
                    frames_dir=shot_dir / "gflow_frames",
                    clip_out=conformed_mp4,
                    ffmpeg_exe=self.ffmpeg_exe,
                    target_width=shot.target_width,
                    target_height=shot.target_height,
                    target_fps=shot.target_fps,
                    target_frame_count=max(24, int(shot.duration_sec * shot.target_fps)),
                    first_frame_png=first_png,
                    last_frame_png=last_png,
                    mode="i2v_direct",
                    model=eff_flow_model,
                )
                raw_src = Path(flow_res.raw_video_mp4)
                if raw_src.is_file():
                    raw_mp4.write_bytes(raw_src.read_bytes())
                task_id = f"gflow-{eff_flow_model}"
            else:
                ratio = "adaptive" if (first_png and last_png) else "16:9"
                eff_vid_model = shot.video_model
                if self.provider == "google_gemini" and eff_vid_model.startswith("doubao-"):
                    eff_vid_model = DEFAULT_VEO_MODEL
                task_id = self.client.create_i2v_task(
                    prompt=full_motion_prompt,
                    first_frame_png=first_png,
                    last_frame_png=last_png,
                    model=eff_vid_model,
                    duration_sec=shot.duration_sec,
                    ratio=ratio,
                    resolution=shot.resolution,
                    generate_audio=shot.generate_native_audio,
                    watermark=False,
                )
                result = self.client.poll_i2v_task(task_id, poll_interval_sec=4.0, max_wait_sec=420.0)
                content = result.get("content") or {}
                video_url = str(content.get("video_url") or "")
                video_b64 = str(content.get("video_b64") or "")
                if video_url:
                    raw_mp4.write_bytes(self.client._download_bytes(video_url))
                elif video_b64:
                    import base64
                    raw_mp4.write_bytes(base64.b64decode(video_b64))
                else:
                    raise RuntimeError(f"Video task {task_id} succeeded without video_url/video_b64: {result}")
                self._conform_mp4(raw_mp4, conformed_mp4, shot.target_width, shot.target_height, shot.target_fps)
            vid_cache_path.write_text(
                json.dumps(
                    {
                        "sig": vid_sig,
                        "task_id": task_id,
                        "video_model": shot.video_model,
                        "duration_sec": shot.duration_sec,
                        "resolution": shot.resolution,
                        "motion_prompt": full_motion_prompt,
                        "raw_mp4": str(raw_mp4),
                        "conformed_mp4": str(conformed_mp4),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        qa_frames = self.extract_qa_frames(conformed_mp4, shot_dir / "qa_frames", count=5)
        return KeyframedShotResult(
            shot_id=shot.shot_id,
            first_frame_png=first_png,
            last_frame_png=last_png,
            raw_video_mp4=raw_mp4,
            conformed_mp4=conformed_mp4,
            qa_frames=qa_frames,
            cache_hit_keyframes=kf_hit,
            cache_hit_video=vid_hit,
            video_task_id=task_id,
            elapsed_sec=round(time.monotonic() - t0, 2),
            metadata_json=vid_cache_path,
        )

    def _conform_mp4(self, raw_mp4: Path, out_mp4: Path, width: int, height: int, fps: int) -> Path:
        cmd = [
            str(self.ffmpeg_exe),
            "-y",
            "-i",
            str(raw_mp4.resolve()),
            "-vf",
            f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(out_mp4.resolve()),
            "-loglevel",
            "error",
        ]
        subprocess.run(cmd, check=True)
        return out_mp4

    def probe_duration_sec(self, media_path: Path) -> float:
        out = subprocess.check_output(
            [
                str(self.ffprobe_exe),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path.resolve()),
            ],
            text=True,
        ).strip()
        return float(out or 0.0)

    def extract_qa_frames(self, video_mp4: Path, qa_dir: Path, count: int = 5) -> List[Path]:
        qa_dir.mkdir(parents=True, exist_ok=True)
        dur = max(0.5, self.probe_duration_sec(video_mp4))
        out_paths: List[Path] = []
        for idx in range(max(1, count)):
            frac = 0.05 + 0.90 * (idx / float(max(1, count - 1)))
            ts = round(dur * frac, 3)
            p = qa_dir / f"qa_{idx + 1:02d}_{ts:.2f}s.png"
            subprocess.run(
                [
                    str(self.ffmpeg_exe),
                    "-y",
                    "-ss",
                    str(ts),
                    "-i",
                    str(video_mp4.resolve()),
                    "-frames:v",
                    "1",
                    str(p.resolve()),
                    "-loglevel",
                    "error",
                ],
                check=True,
            )
            if p.is_file():
                out_paths.append(p)
        return out_paths

    def mux_with_audio_and_subtitles(
        self,
        *,
        video_mp4: Path,
        audio_wav: Path,
        out_mp4: Path,
        srt_path: Optional[Path] = None,
        fade_in_sec: float = 0.25,
        fade_out_sec: float = 0.35,
    ) -> Path:
        """Mux conformed 1080p24 shot or assembled film with mastered `-16 LUFS` CinemaMixBus audio & subtitles."""
        out_mp4 = out_mp4.resolve()
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        dur = self.probe_duration_sec(video_mp4)
        filters: List[str] = []
        if srt_path and srt_path.is_file():
            srt_esc = srt_path.resolve().as_posix().replace(":", "\\:")
            filters.append(
                f"subtitles='{srt_esc}':force_style='FontName=Microsoft YaHei,FontSize=18,Bold=1,"
                "PrimaryColour=&H00FFFFFF,OutlineColour=&H0018120C,BackColour=&H65000000,"
                "BorderStyle=1,Outline=2,Shadow=1,MarginV=34'"
            )
        if fade_in_sec > 0:
            filters.append(f"fade=t=in:st=0:d={fade_in_sec:.2f}")
        if fade_out_sec > 0 and dur > fade_out_sec + 0.4:
            filters.append(f"fade=t=out:st={max(0.0, dur - fade_out_sec):.2f}:d={fade_out_sec:.2f}")

        cmd = [str(self.ffmpeg_exe), "-y", "-i", str(video_mp4.resolve()), "-i", str(audio_wav.resolve())]
        if filters:
            cmd.extend(["-vf", ",".join(filters)])
        cmd.extend(
            [
                "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(out_mp4), "-loglevel", "error",
            ]
        )
        subprocess.run(cmd, check=True)
        return out_mp4
