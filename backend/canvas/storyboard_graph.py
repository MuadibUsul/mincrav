"""Bi-Directional Infinite Story & Storyboard Canvas Engine (`Act -> Scene -> Shot` Spatial Graph).

Powers a Figma / Storyboard-Pro / Node-Graph style Infinite Canvas on top of deterministic VSDL v0.2:
1. **Deterministic Auto-Layout + Persistent User Coordinates (`canvas_layout.json`)**:
   - Maps `Story Root -> Act Nodes -> Scene Swimlane Containers -> Visual Shot Nodes` onto a 2D infinite
     plane (`x, y, width, height`) with typed cubic-bezier edges (`story_to_act`, `act_to_scene`,
     `scene_to_shot`, `shot_sequence`) and free-form Director Sticky Notes (`notes[]`).
2. **Atomic Story & Shot Graph Mutations (`apply_mutation`)**:
   - Supports `update_story`, `update_act`, `add_scene`, `update_scene`, `update_shot`,
     `insert_shot_after`, `duplicate_shot`, `delete_shot`, and `move_shot` while automatically
     re-normalizing contiguous global shot `[start, end)` ranges, localizing action/event frames,
     updating `scenes[].frame_range` and `film.duration_frames`, and preserving SHA-256 `shot_hash`
     cache hits on all untouched shots!
3. **Fast Storyboard Thumbnail Extraction (`resolve_or_extract_shot_thumbnail`)**:
   - Serves middle keyframe PNG from `frames/{shot_id}/`, or extracts the mid-point frame from
     `shots/{shot_id}.mp4` via FFmpeg in `<150ms` (even when intermediate PNGs were pruned!),
     and supports headless Blender single-frame on-demand storyboard sketching (`render_single_shot_board_frame`).
"""

from __future__ import annotations

import copy
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from backend.audio.voice_director import resolve_voice_profile
from backend.compiler.scene_compiler import SceneCompiler
from backend.vsdl.models import VSDLDocument, parse_vsdl_text


class CanvasMutationError(ValueError):
    """Raised when a requested canvas graph edit violates VSDL structural invariants."""


def _fmt_smpte(frame_idx: int, fps: int) -> str:
    fps_i = max(1, int(fps))
    total_s, ff = divmod(max(0, int(frame_idx)), fps_i)
    mm, ss = divmod(total_s, 60)
    return f"{mm:02d}:{ss:02d}:{ff:02d}"


def _evaluate_shot_continuity(sh: Any, prev_sh: Optional[Any]) -> Dict[str, str]:
    """Compute Laper-style 180-degree screen axis & optical lens continuity badge for `sh`."""
    focal = float(sh.camera.focal_length_mm or 35.0)
    kfs = sh.camera.keyframes or []
    if len(kfs) >= 2:
        fs = [float(k.focal_length_mm or focal) for k in kfs if k.focal_length_mm is not None]
        if len(fs) >= 2 and (max(fs) - min(fs)) >= 8.0:
            return {"status": "fx", "label": "Dolly-Zoom 变焦"}

    cx, cy = float(sh.camera.position[0]), float(sh.camera.position[1])
    lx, ly = float(sh.camera.look_at[0]), float(sh.camera.look_at[1])
    side = "R轴" if (cx - lx) >= 0.0 else "L轴"

    if prev_sh is not None and prev_sh.scene_id == sh.scene_id:
        pcx = float(prev_sh.camera.position[0]) - float(prev_sh.camera.look_at[0])
        ccx = cx - lx
        # Flag sharp 180-degree cross within the same dialogue scene when neither shot is centered
        if abs(pcx) > 0.65 and abs(ccx) > 0.65 and (pcx * ccx) < 0 and sh.dialogue and prev_sh.dialogue:
            return {"status": "warn", "label": f"越轴提示 · {side}"}

    scale_hint = "特写" if focal >= 48 else ("中景" if focal >= 35 else "广角")
    return {"status": "ok", "label": f"{scale_hint} {int(round(focal))}mm · {side}"}


def _localize_shot_internals(shot_dict: Dict[str, Any], old_start: int, old_end: int, new_len: int) -> None:
    """Convert any global-frame actions/keyframes/events inside `shot_dict` into clean `[0..new_len]` local frames."""
    old_len = max(1, old_end - old_start)
    for ch in shot_dict.get("characters") or []:
        for act in ch.get("actions") or []:
            a0, a1 = int(act["range"][0]), int(act["range"][1])
            if a0 >= old_start and a1 <= old_end and old_start > 0:
                a0, a1 = a0 - old_start, a1 - old_start
            if a1 >= old_len - 1:
                a1 = new_len
            a0 = max(0, min(new_len - 1, a0))
            a1 = max(a0 + 1, min(new_len, a1))
            act["range"] = [a0, a1]

        for kf in ch.get("keyframes") or []:
            f = int(kf["frame"])
            if f >= old_start and old_start > 0:
                f -= old_start
            kf["frame"] = max(0, min(new_len - 1, f))

    cam = shot_dict.get("camera") or {}
    for ckf in cam.get("keyframes") or []:
        cf = int(ckf["frame"])
        if cf >= old_start and old_start > 0:
            cf -= old_start
        ckf["frame"] = max(1, min(new_len, cf))

    for ev in shot_dict.get("events") or []:
        ef = int(ev["frame"])
        if ef >= old_start and old_start > 0:
            ef -= old_start
        ev["frame"] = max(0, min(new_len - 1, ef))
        if ev.get("end_frame") is not None:
            ee = int(ev["end_frame"])
            if ee >= old_start and old_start > 0:
                ee -= old_start
            ev["end_frame"] = max(ev["frame"] + 1, min(new_len, ee))


def _reflow_timeline(raw_doc: Dict[str, Any], shot_lengths: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Recompute contiguous `[start, end)` shot ranges, scene `frame_range`s, and `film.duration_frames`."""
    shots = raw_doc.get("shots") or []
    if not shots:
        raise CanvasMutationError("At least one shot must remain on the storyboard.")

    cursor = 0
    scene_spans: Dict[str, List[int]] = {}
    for idx, sh in enumerate(shots):
        old_s, old_e = int(sh["range"][0]), int(sh["range"][1])
        target_len = (shot_lengths or {}).get(sh["id"], max(12, min(720, old_e - old_s)))
        target_len = max(12, min(720, int(target_len)))
        _localize_shot_internals(sh, old_s, old_e, target_len)
        new_s, new_e = cursor, cursor + target_len
        sh["range"] = [new_s, new_e]
        sc_id = sh.get("scene_id")
        if sc_id:
            if sc_id not in scene_spans:
                scene_spans[sc_id] = [new_s, new_e]
            else:
                scene_spans[sc_id][0] = min(scene_spans[sc_id][0], new_s)
                scene_spans[sc_id][1] = max(scene_spans[sc_id][1], new_e)
        cursor = new_e

    raw_doc["film"]["duration_frames"] = cursor

    # Update or prune scene ranges so every scene covers its member shots cleanly
    if raw_doc.get("scenes"):
        kept_scenes: List[Dict[str, Any]] = []
        for sc in raw_doc["scenes"]:
            sid = sc["scene_id"]
            if sid in scene_spans:
                sc["frame_range"] = scene_spans[sid]
                kept_scenes.append(sc)
        raw_doc["scenes"] = kept_scenes

    return raw_doc


class InfiniteStoryboardEngine:
    """Builds, persists, thumbnails, and mutates 2D Infinite Story & Storyboard Graphs."""

    SHOT_CARD_W = 310
    SHOT_CARD_H = 318
    SHOT_GAP_X = 56
    LANE_PAD_X = 36
    LANE_PAD_TOP = 74
    LANE_PAD_BOTTOM = 30
    LANE_GAP_Y = 76

    def __init__(self, project_root: Path, ffmpeg_exe: Optional[Path] = None, blender_exe: Optional[Path] = None) -> None:
        self.project_root = project_root.resolve()
        self.ffmpeg_exe = ffmpeg_exe or (self.project_root / "runtime" / "ffmpeg" / "ffmpeg.exe")
        self.blender_exe = blender_exe or (self.project_root / "runtime" / "blender" / "blender.exe")

    @staticmethod
    def layout_file(build_dir: Path) -> Path:
        return build_dir.resolve() / "canvas_layout.json"

    def load_saved_layout(self, build_dir: Path) -> Dict[str, Any]:
        lf = self.layout_file(build_dir)
        if lf.is_file():
            try:
                return json.loads(lf.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save_layout(self, build_dir: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
        lf = self.layout_file(build_dir)
        lf.parent.mkdir(parents=True, exist_ok=True)
        existing = self.load_saved_layout(build_dir)
        if "positions" in payload and isinstance(payload["positions"], dict):
            merged_pos = dict(existing.get("positions") or {})
            for k, v in payload["positions"].items():
                if isinstance(v, (list, tuple)) and len(v) >= 2:
                    merged_pos[str(k)] = [round(float(v[0]), 1), round(float(v[1]), 1)]
            existing["positions"] = merged_pos
        if "notes" in payload and isinstance(payload["notes"], list):
            existing["notes"] = payload["notes"][:80]
        if "viewport" in payload and isinstance(payload["viewport"], dict):
            existing["viewport"] = payload["viewport"]
        lf.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        return existing

    def has_rendered_thumbnail(self, build_dir: Path, shot_id: str) -> bool:
        board_png = build_dir / "shots" / f"{shot_id}_board.png"
        if board_png.is_file():
            return True
        gate_raw = build_dir / "storyboard_gate" / "raw_shots" / shot_id
        if gate_raw.is_dir() and any(gate_raw.glob("frame_*.png")):
            return True
        fdir = build_dir / "frames" / shot_id
        if fdir.is_dir() and any(fdir.glob("frame_*.png")):
            return True
        if (build_dir / "shots" / f"{shot_id}.mp4").is_file():
            return True
        return False

    def has_triptych_frames(self, build_dir: Path, shot_id: str) -> bool:
        s_png = build_dir / "shots" / f"{shot_id}_board_start.png"
        e_png = build_dir / "shots" / f"{shot_id}_board_end.png"
        if s_png.is_file() and e_png.is_file():
            return True
        gate_raw = build_dir / "storyboard_gate" / "raw_shots" / shot_id
        return gate_raw.is_dir() and len(list(gate_raw.glob("frame_*.png"))) >= 3

    @staticmethod
    def resolve_prebuilt_shot_voice(build_dir: Path, shot_id: str) -> Optional[Path]:
        vdir = build_dir / "audio_v2"
        if not vdir.is_dir():
            return None
        for suffix in ("_robotic.wav", "_bitcrush.wav", "_awakened_void.wav", ".wav"):
            cand = vdir / f"{shot_id}{suffix}"
            if cand.is_file() and cand.stat().st_size > 256:
                return cand
        matches = sorted(vdir.glob(f"*{shot_id}*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        return matches[0] if matches else None

    def resolve_or_extract_shot_thumbnail(
        self,
        build_dir: Path,
        shot_id: str,
        env_asset_id: str = "",
        phase: str = "mid",
    ) -> Optional[Path]:
        """Return best available visual storyboard frame PNG for `shot_id` (`phase` = `start` | `mid` | `end`)."""
        norm_phase = phase.strip().lower() if phase else "mid"
        if norm_phase in ("start", "mid", "end"):
            ph_png = build_dir / "shots" / f"{shot_id}_board_{norm_phase}.png"
            if ph_png.is_file() and ph_png.stat().st_size > 256:
                return ph_png

        board_png = build_dir / "shots" / f"{shot_id}_board.png"
        if norm_phase == "mid" and board_png.is_file() and board_png.stat().st_size > 256:
            return board_png

        gate_raw = build_dir / "storyboard_gate" / "raw_shots" / shot_id
        if gate_raw.is_dir():
            g_pngs = sorted(gate_raw.glob("frame_*.png"))
            if g_pngs:
                if norm_phase == "start":
                    return g_pngs[0]
                if norm_phase == "end":
                    return g_pngs[-1]
                return g_pngs[len(g_pngs) // 2]

        if board_png.is_file() and board_png.stat().st_size > 256:
            return board_png

        fdir = build_dir / "frames" / shot_id
        if fdir.is_dir():
            pngs = sorted(fdir.glob("frame_*.png"))
            if pngs:
                if norm_phase == "start":
                    return pngs[0]
                if norm_phase == "end":
                    return pngs[-1]
                return pngs[len(pngs) // 2]

        clip_mp4 = build_dir / "shots" / f"{shot_id}.mp4"
        if clip_mp4.is_file() and self.ffmpeg_exe.is_file():
            board_png.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [
                    str(self.ffmpeg_exe),
                    "-y",
                    "-ss",
                    "0.6",
                    "-i",
                    str(clip_mp4),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=640:-2",
                    str(board_png),
                ],
                capture_output=True,
                timeout=12,
                check=False,
            )
            if proc.returncode != 0 or not board_png.is_file():
                subprocess.run(
                    [str(self.ffmpeg_exe), "-y", "-i", str(clip_mp4), "-frames:v", "1", "-vf", "scale=640:-2", str(board_png)],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
            if board_png.is_file() and board_png.stat().st_size > 256:
                return board_png

        if env_asset_id:
            env_thumb = self.project_root / "assets" / "thumbnails" / f"{env_asset_id}.png"
            if env_thumb.is_file():
                return env_thumb
        return None

    def render_single_shot_board_frame(self, doc: VSDLDocument, build_dir: Path, shot_id: str) -> Path:
        """Render ONLY the middle keyframe of `shot_id` in headless Blender 5.3 or Moho Pro for fast storyboard visualization!"""
        raw = doc.model_dump(mode="json")
        orig_engine = str(raw.get("render", {}).get("engine") or "eevee")
        raw["render"]["mode"] = "preview"
        if orig_engine != "moho":
            raw["render"]["engine"] = "eevee"
        preview_doc = VSDLDocument.model_validate(raw)

        comp = SceneCompiler(self.project_root).compile(preview_doc)
        sm = next((m for m in comp.shot_manifests if m.shot_id == shot_id), None)
        if sm is None:
            raise CanvasMutationError(f"Shot {shot_id!r} not found in VSDL")

        mid_f = max(1, sm.local_frame_end // 2)
        tmp_dir = build_dir / "shots" / "_board_tmp" / shot_id
        tmp_dir.mkdir(parents=True, exist_ok=True)
        m_file = tmp_dir / f"{shot_id}.board_manifest.json"
        m_file.write_text(json.dumps(asdict(sm), indent=2), encoding="utf-8")
        rendered_png = tmp_dir / f"frame_{mid_f:04d}.png"
        rendered_png.unlink(missing_ok=True)

        if orig_engine == "moho":
            from backend.config import load_config
            from backend.moho import MohoShotExecutor, resolve_moho_executable

            cfg = load_config(root=self.project_root)
            moho_exe = resolve_moho_executable(cfg.moho.executable, self.project_root)
            if moho_exe is None:
                raise RuntimeError("Moho.exe not found for render.engine='moho' storyboard sketch")
            m_exec = MohoShotExecutor(moho_exe=moho_exe, project_root=self.project_root)
            m_exec.render_shot(
                manifest_path=m_file,
                moho_out=tmp_dir / f"{shot_id}_board.moho",
                frames_dir=tmp_dir,
                inspection_out=tmp_dir / f"{shot_id}_board.insp.json",
                clear_existing_frames=False,
                only_frame=mid_f,
            )
            board_out = build_dir / "shots" / f"{shot_id}_board.png"
            board_out.parent.mkdir(parents=True, exist_ok=True)
            if rendered_png.is_file():
                board_out.write_bytes(rendered_png.read_bytes())
            return board_out

        # P4 Warm Persistent Blender Daemon Pool (`<0.8s` single-frame storyboard sketch!), with CLI fallback
        used_daemon = False
        try:
            from backend.ber.daemon_pool import get_shared_blender_daemon_pool

            pool = get_shared_blender_daemon_pool(self.project_root)
            pool.render_shot(
                manifest_path=m_file,
                blend_out=tmp_dir / f"{shot_id}_board.blend",
                frames_dir=tmp_dir,
                inspection_out=tmp_dir / f"{shot_id}_board.insp.json",
                only_frame=mid_f,
                clear_existing_frames=False,
                timeout_sec=60.0,
            )
            used_daemon = rendered_png.is_file()
        except Exception:
            used_daemon = False

        if not used_daemon:
            exec_py = self.project_root / "backend" / "ber" / "executor.py"
            proc = subprocess.run(
                [
                    str(self.blender_exe),
                    "--background",
                    "--python",
                    str(exec_py),
                    "--",
                    "--manifest",
                    str(m_file),
                    "--project-root",
                    str(self.project_root),
                    "--frames-dir",
                    str(tmp_dir),
                    "--blend-out",
                    str(tmp_dir / f"{shot_id}_board.blend"),
                    "--inspection-out",
                    str(tmp_dir / f"{shot_id}_board.insp.json"),
                    "--only-frame",
                    str(mid_f),
                ],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if proc.returncode != 0 or not rendered_png.is_file():
                raise RuntimeError(f"Single-frame storyboard render failed for {shot_id}: {proc.stdout[-500:]} {proc.stderr[-500:]}")

        board_png = build_dir / "shots" / f"{shot_id}_board.png"
        board_png.parent.mkdir(parents=True, exist_ok=True)
        board_png.write_bytes(rendered_png.read_bytes())
        return board_png

    def build_canvas_graph(
        self,
        project: Dict[str, Any],
        doc: VSDLDocument,
        build_dir: Path,
        cache_forecast: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Serialize `VSDLDocument` + saved layout into a complete 2D Infinite Story & Storyboard Graph."""
        saved = self.load_saved_layout(build_dir)
        pos_overrides: Dict[str, List[float]] = saved.get("positions") or {}
        fps = doc.film.fps
        forecast = cache_forecast or {}
        shot_hashes = project.get("shot_hashes") or {}

        asset_lookup: Dict[str, str] = {}
        for a in doc.assets:
            aid = a.uri.split("/")[-1].split("@")[0]
            asset_lookup[a.id] = aid

        # Synthesize virtual single-act / single-scene hierarchy when flat short-film VSDL has empty `acts`/`scenes`
        acts_raw = [a.model_dump() for a in doc.acts]
        scenes_raw = [sc.model_dump() for sc in doc.scenes]
        if not scenes_raw:
            first_env = doc.shots[0].environment if doc.shots else "env"
            scenes_raw = [
                {
                    "scene_id": "scene_main",
                    "act_id": "act_01",
                    "title": "主场景分镜泳道 · Main Sequence",
                    "environment": first_env,
                    "frame_range": [0, doc.film.duration_frames],
                    "bgm_asset": doc.render.bgm_asset,
                    "bgm_volume": doc.render.bgm_volume,
                    "summary": (project.get("brief") or {}).get("prompt", "")[:140],
                    "is_virtual": True,
                }
            ]
        if not acts_raw:
            acts_raw = [
                {
                    "act_id": "act_01",
                    "title": "第一幕 · 核心叙事弧线",
                    "summary": doc.film.title,
                    "scene_ids": [sc["scene_id"] for sc in scenes_raw],
                    "is_virtual": True,
                }
            ]

        # Group shots by scene_id
        shots_by_scene: Dict[str, List[Tuple[int, Any]]] = {sc["scene_id"]: [] for sc in scenes_raw}
        fallback_sc_id = scenes_raw[0]["scene_id"]
        for g_idx, sh in enumerate(doc.shots):
            sid = sh.scene_id if (sh.scene_id and sh.scene_id in shots_by_scene) else fallback_sc_id
            shots_by_scene[sid].append((g_idx, sh))

        nodes: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []

        def _xy(node_id: str, def_x: float, def_y: float) -> Tuple[float, float]:
            if node_id in pos_overrides and len(pos_overrides[node_id]) >= 2:
                return float(pos_overrides[node_id][0]), float(pos_overrides[node_id][1])
            return round(def_x, 1), round(def_y, 1)

        # Layout vertical swimlanes per Scene, with Act nodes to their left (`x = 420`) and Story Root at `x = 40`
        lane_x = 800.0
        cur_y = 80.0
        scene_centers_y: Dict[str, float] = {}

        for sc_i, sc in enumerate(scenes_raw):
            sc_id = sc["scene_id"]
            sc_shots = shots_by_scene.get(sc_id) or []
            n_cards = max(1, len(sc_shots))
            lane_w = self.LANE_PAD_X * 2 + n_cards * self.SHOT_CARD_W + max(0, n_cards - 1) * self.SHOT_GAP_X
            lane_h = self.LANE_PAD_TOP + self.SHOT_CARD_H + self.LANE_PAD_BOTTOM

            lx, ly = _xy(f"scene:{sc_id}", lane_x, cur_y)
            env_aid = asset_lookup.get(sc["environment"], sc["environment"])
            sc_dur = round((int(sc["frame_range"][1]) - int(sc["frame_range"][0])) / float(fps), 1)
            scene_centers_y[sc_id] = ly + lane_h * 0.5

            nodes.append(
                {
                    "id": f"scene:{sc_id}",
                    "kind": "scene",
                    "scene_id": sc_id,
                    "act_id": sc.get("act_id") or acts_raw[0]["act_id"],
                    "title": sc["title"],
                    "summary": sc.get("summary") or "",
                    "environment_ref": sc["environment"],
                    "environment_asset_id": env_aid,
                    "env_thumb_url": f"/v1/assets/{env_aid}/thumbnail",
                    "frame_range": list(sc["frame_range"]),
                    "duration_sec": sc_dur,
                    "shot_count": len(sc_shots),
                    "is_virtual": bool(sc.get("is_virtual", False)),
                    "x": lx,
                    "y": ly,
                    "w": lane_w,
                    "h": lane_h,
                }
            )

            prev_shot_node_id: Optional[str] = None
            for local_i, (g_idx, sh) in enumerate(sc_shots):
                sx_def = lx + self.LANE_PAD_X + local_i * (self.SHOT_CARD_W + self.SHOT_GAP_X)
                sy_def = ly + self.LANE_PAD_TOP
                sn_id = f"shot:{sh.id}"
                sx, sy = _xy(sn_id, sx_def, sy_def)

                s_env_aid = asset_lookup.get(sh.environment, sh.environment)
                has_real_thumb = self.has_rendered_thumbnail(build_dir, sh.id)
                has_triptych = self.has_triptych_frames(build_dir, sh.id)
                prebuilt_wav = self.resolve_prebuilt_shot_voice(build_dir, sh.id)
                base_q = f"rev={project.get('current_revision', 1)}&h={(shot_hashes.get(sh.id) or '')[:8]}"
                base_shot_thumb = f"/v1/projects/{project['project_id']}/shots/{sh.id}/thumbnail"
                thumb_url = (
                    f"{base_shot_thumb}?{base_q}"
                    if has_real_thumb
                    else f"/v1/assets/{s_env_aid}/thumbnail"
                )
                triptych_urls = (
                    {
                        "start": f"{base_shot_thumb}?phase=start&{base_q}",
                        "mid": f"{base_shot_thumb}?phase=mid&{base_q}",
                        "end": f"{base_shot_thumb}?phase=end&{base_q}",
                    }
                    if has_triptych
                    else None
                )
                prebuilt_voice_url = (
                    f"/v1/projects/{project['project_id']}/shots/{sh.id}/voice?{base_q}"
                    if prebuilt_wav is not None
                    else None
                )
                ch0 = sh.characters[0] if sh.characters else None
                ch0_aid = asset_lookup.get(ch0.asset, ch0.asset) if ch0 else ""
                voice_prof = (
                    resolve_voice_profile(sh.dialogue.speaker, sh.dialogue.voice_id, asset_id=ch0_aid).profile_id
                    if sh.dialogue
                    else None
                )
                c_status = forecast.get(sh.id, "WILL_RENDER")
                s_dur = round((sh.range[1] - sh.range[0]) / float(fps), 2)
                prev_sh_obj = doc.shots[g_idx - 1] if g_idx > 0 else None
                cont_info = _evaluate_shot_continuity(sh, prev_sh_obj)
                start_sec = round(sh.range[0] / float(fps), 3)
                end_sec = round(sh.range[1] / float(fps), 3)

                nodes.append(
                    {
                        "id": sn_id,
                        "kind": "shot",
                        "shot_id": sh.id,
                        "shot_index": g_idx,
                        "scene_id": sc_id,
                        "range": list(sh.range),
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "timecode": f"{_fmt_smpte(sh.range[0], fps)} – {_fmt_smpte(sh.range[1], fps)}",
                        "continuity": cont_info,
                        "duration_sec": s_dur,
                        "environment_ref": sh.environment,
                        "environment_asset_id": s_env_aid,
                        "thumb_url": thumb_url,
                        "has_rendered_frame": has_real_thumb,
                        "has_triptych": has_triptych,
                        "triptych_urls": triptych_urls,
                        "prebuilt_voice_url": prebuilt_voice_url,
                        "cache_status": c_status,
                        "shot_hash": (shot_hashes.get(sh.id) or "")[:8],
                        "camera": sh.camera.model_dump(),
                        "lighting": sh.lighting.model_dump(),
                        "dialogue": sh.dialogue.model_dump() if sh.dialogue else None,
                        "voice_profile": voice_prof,
                        "characters": [c.model_dump() for c in sh.characters],
                        "events": [e.model_dump() for e in sh.events],
                        "x": sx,
                        "y": sy,
                        "w": self.SHOT_CARD_W,
                        "h": self.SHOT_CARD_H,
                    }
                )
                if local_i == 0:
                    edges.append({"from": f"scene:{sc_id}", "to": sn_id, "kind": "scene_entry"})
                if prev_shot_node_id is not None:
                    edges.append({"from": prev_shot_node_id, "to": sn_id, "kind": "shot_sequence"})
                prev_shot_node_id = sn_id

            # Connect cross-scene continuity flow from last shot of previous scene to next scene!
            if sc_i > 0:
                prev_sc_id = scenes_raw[sc_i - 1]["scene_id"]
                prev_list = shots_by_scene.get(prev_sc_id) or []
                if prev_list:
                    edges.append(
                        {
                            "from": f"shot:{prev_list[-1][1].id}",
                            "to": f"scene:{sc_id}",
                            "kind": "scene_transition",
                        }
                    )

            cur_y = ly + lane_h + self.LANE_GAP_Y

        # Place Act Nodes aligned to the average Y of their member scenes!
        act_ys: List[float] = []
        for a_i, act in enumerate(acts_raw):
            aid = act["act_id"]
            member_ys = [scene_centers_y[sid] for sid in (act.get("scene_ids") or []) if sid in scene_centers_y]
            if not member_ys:
                member_ys = [scene_centers_y[sc["scene_id"]] for sc in scenes_raw if sc.get("act_id") == aid]
            avg_y = (sum(member_ys) / len(member_ys) - 70.0) if member_ys else (120.0 + a_i * 260.0)
            ax, ay = _xy(f"act:{aid}", 410.0, avg_y)
            act_ys.append(ay + 70.0)
            nodes.append(
                {
                    "id": f"act:{aid}",
                    "kind": "act",
                    "act_id": aid,
                    "title": act["title"],
                    "summary": act.get("summary") or "",
                    "scene_ids": list(act.get("scene_ids") or []),
                    "is_virtual": bool(act.get("is_virtual", False)),
                    "x": ax,
                    "y": ay,
                    "w": 280,
                    "h": 146,
                }
            )
            edges.append({"from": "story:root", "to": f"act:{aid}", "kind": "story_to_act"})
            target_sids = act.get("scene_ids") or [sc["scene_id"] for sc in scenes_raw if sc.get("act_id") == aid]
            for sid in target_sids:
                if sid in scene_centers_y:
                    edges.append({"from": f"act:{aid}", "to": f"scene:{sid}", "kind": "act_to_scene"})

        # Place Story Bible Root Node at far left (`x = 40`)
        root_y_def = (sum(act_ys) / len(act_ys) - 110.0) if act_ys else 160.0
        rx, ry = _xy("story:root", 40.0, root_y_def)
        brief = project.get("brief") or {}
        cast_assets = [
            {"ref_id": a.id, "asset_id": asset_lookup[a.id], "thumb_url": f"/v1/assets/{asset_lookup[a.id]}/thumbnail"}
            for a in doc.assets
            if a.type == "character"
        ]
        nodes.insert(
            0,
            {
                "id": "story:root",
                "kind": "story",
                "project_id": project["project_id"],
                "title": doc.film.title,
                "prompt": brief.get("prompt") or doc.film.title,
                "fps": fps,
                "duration_frames": doc.film.duration_frames,
                "duration_sec": round(doc.film.duration_frames / float(fps), 1),
                "resolution": list(doc.film.resolution),
                "score_theme": doc.render.score_theme,
                "reverb_preset": doc.render.reverb_preset,
                "cast": cast_assets,
                "x": rx,
                "y": ry,
                "w": 300,
                "h": 240,
            },
        )

        return {
            "project_id": project["project_id"],
            "revision": project.get("current_revision", 1),
            "nodes": nodes,
            "edges": edges,
            "notes": saved.get("notes") or [],
            "viewport": saved.get("viewport") or None,
            "assets": [
                {
                    "id": a.id,
                    "type": a.type,
                    "uri": a.uri,
                    "asset_id": asset_lookup[a.id],
                }
                for a in doc.assets
            ],
        }

    def apply_mutation(self, vsdl_yaml: str, op: str, params: Dict[str, Any]) -> Tuple[VSDLDocument, str, str]:
        """Apply an atomic Script/Storyboard Canvas edit and return `(validated_doc, new_yaml, summary)`."""
        raw_doc = yaml.safe_load(vsdl_yaml)
        if not isinstance(raw_doc, dict):
            raise CanvasMutationError("Invalid VSDL document object")
        raw_doc = copy.deepcopy(raw_doc)
        shots: List[Dict[str, Any]] = raw_doc.setdefault("shots", [])
        fps = int(raw_doc.get("film", {}).get("fps", 24))
        shot_lengths: Dict[str, int] = {}
        summary = f"Canvas {op}"

        if op == "update_story":
            if "title" in params and str(params["title"]).strip():
                raw_doc["film"]["title"] = str(params["title"]).strip()[:120]
            if "score_theme" in params:
                raw_doc.setdefault("render", {})["score_theme"] = str(params["score_theme"])
            if "reverb_preset" in params:
                raw_doc.setdefault("render", {})["reverb_preset"] = str(params["reverb_preset"])
            summary = f"更新剧本总纲《{raw_doc['film']['title']}》与音画母版配置"

        elif op == "update_act":
            act_id = str(params.get("act_id") or "")
            acts = raw_doc.setdefault("acts", [])
            target_act = next((a for a in acts if a.get("act_id") == act_id), None)
            if target_act is None:
                # Materialize virtual act_01 into real VSDL acts[]!
                sc_ids = [sc["scene_id"] for sc in (raw_doc.get("scenes") or [])]
                target_act = {"act_id": act_id or "act_01", "title": "第一幕", "summary": "", "scene_ids": sc_ids}
                acts.append(target_act)
            if "title" in params and str(params["title"]).strip():
                target_act["title"] = str(params["title"]).strip()[:80]
            if "summary" in params:
                target_act["summary"] = str(params["summary"])[:300]
            summary = f"更新幕大纲：{target_act['title']}"

        elif op == "update_scene":
            sc_id = str(params.get("scene_id") or "")
            scenes = raw_doc.setdefault("scenes", [])
            target_sc = next((s for s in scenes if s.get("scene_id") == sc_id), None)
            if target_sc is None:
                first_env = shots[0]["environment"] if shots else "env"
                target_sc = {
                    "scene_id": sc_id or "scene_01",
                    "act_id": "act_01",
                    "title": "第一场",
                    "environment": first_env,
                    "frame_range": [0, int(raw_doc["film"]["duration_frames"])],
                    "summary": "",
                }
                scenes.append(target_sc)
                for sh in shots:
                    if not sh.get("scene_id"):
                        sh["scene_id"] = target_sc["scene_id"]
            if "title" in params and str(params["title"]).strip():
                target_sc["title"] = str(params["title"]).strip()[:80]
            if "summary" in params:
                target_sc["summary"] = str(params["summary"])[:300]
            if "environment_asset_id" in params and params["environment_asset_id"]:
                new_env_aid = str(params["environment_asset_id"]).strip()
                env_ref = self._ensure_environment_asset_ref(raw_doc, new_env_aid)
                target_sc["environment"] = env_ref
                for sh in shots:
                    if sh.get("scene_id") == target_sc["scene_id"] or len(scenes) == 1:
                        sh["environment"] = env_ref
            summary = f"更新场次泳道：{target_sc['title']}"

        elif op == "add_scene":
            # Ensure existing shots have an explicit scene if flat
            scenes = raw_doc.setdefault("scenes", [])
            acts = raw_doc.setdefault("acts", [])
            if not scenes:
                base_env = shots[0]["environment"]
                scenes.append(
                    {
                        "scene_id": "scene_001",
                        "act_id": "act_01",
                        "title": "第 1 场 · 开篇",
                        "environment": base_env,
                        "frame_range": [0, int(raw_doc["film"]["duration_frames"])],
                        "summary": "",
                    }
                )
                for sh in shots:
                    sh["scene_id"] = "scene_001"
            if not acts:
                acts.append(
                    {
                        "act_id": "act_01",
                        "title": "第一幕 · 核心叙事",
                        "summary": raw_doc["film"]["title"],
                        "scene_ids": [s["scene_id"] for s in scenes],
                    }
                )

            new_idx = len(scenes) + 1
            new_sc_id = f"scene_{new_idx:03d}"
            while any(s["scene_id"] == new_sc_id for s in scenes):
                new_idx += 1
                new_sc_id = f"scene_{new_idx:03d}"

            env_aid = str(params.get("environment_asset_id") or "fortress_gate_011")
            env_ref = self._ensure_environment_asset_ref(raw_doc, env_aid)
            act_id = acts[-1]["act_id"]
            sc_title = str(params.get("title") or f"第 {new_idx} 场 · 新场景").strip()

            # Clone template character from last shot so cast stays 100% continuous!
            tmpl = copy.deepcopy(shots[-1])
            new_shot_id = self._next_shot_id(shots)
            dur_f = max(24, min(240, int(round(float(params.get("duration_sec", 3.5)) * fps))))
            new_shot: Dict[str, Any] = {
                "id": new_shot_id,
                "scene_id": new_sc_id,
                "range": [0, dur_f],
                "environment": env_ref,
                "camera": {
                    "projection": "perspective",
                    "focal_length_mm": 28.0,
                    "position": [-0.6, -4.5, 1.35],
                    "look_at": [0.0, 0.5, 1.4],
                    "dof_fstop": 4.0,
                    "handheld_sway": 0.14,
                    "rig": {
                        "preset": "establishing_dolly",
                        "subject": f"{tmpl['characters'][0]['instance_id']}.head" if tmpl.get("characters") else "hero.head",
                        "shot_scale": "MLS",
                        "dolly_push_m": 0.65,
                    },
                },
                "lighting": {
                    "preset": str(params.get("lighting_preset") or "epic_godrays"),
                    "exposure": 0.2,
                    "weather": str(params.get("weather") or "clear"),
                },
                "characters": copy.deepcopy(tmpl.get("characters") or []),
                "dialogue": {
                    "speaker": str(params.get("speaker") or "旁白"),
                    "text": str(params.get("dialogue_text") or "新的篇章在此展开。"),
                    "emotion": "determined",
                },
                "events": [],
            }
            for ch in new_shot["characters"]:
                ch["move_to"] = None
                ch["keyframes"] = []
                ch["actions"] = [{"clip": "idle", "range": [0, dur_f], "body_mask": "full"}]

            shots.append(new_shot)
            shot_lengths[new_shot_id] = dur_f
            scenes.append(
                {
                    "scene_id": new_sc_id,
                    "act_id": act_id,
                    "title": sc_title,
                    "environment": env_ref,
                    "frame_range": [0, dur_f],
                    "summary": str(params.get("summary") or ""),
                }
            )
            if new_sc_id not in acts[-1].setdefault("scene_ids", []):
                acts[-1]["scene_ids"].append(new_sc_id)
            _reflow_timeline(raw_doc, shot_lengths)
            summary = f"画布新增场次「{sc_title}」及首镜 {new_shot_id}"

        elif op == "update_shot":
            shot_id = str(params.get("shot_id") or "")
            sh = next((s for s in shots if s.get("id") == shot_id), None)
            if sh is None:
                raise CanvasMutationError(f"Shot {shot_id!r} not found")

            if "duration_sec" in params and params["duration_sec"] is not None:
                shot_lengths[shot_id] = max(12, min(720, int(round(float(params["duration_sec"]) * fps))))

            # Dialogue update (supports clearing dialogue when text is empty)
            if "dialogue_text" in params or "speaker" in params or "emotion" in params or "voice_id" in params:
                cur_dlg = sh.get("dialogue") or {"speaker": "旁白", "text": "", "emotion": "neutral"}
                new_txt = str(params.get("dialogue_text", cur_dlg.get("text", ""))).strip()
                if not new_txt:
                    sh["dialogue"] = None
                else:
                    cur_dlg["text"] = new_txt[:380]
                    if params.get("speaker"):
                        cur_dlg["speaker"] = str(params["speaker"]).strip()[:60]
                    if params.get("emotion"):
                        cur_dlg["emotion"] = str(params["emotion"]).strip()[:32]
                    if "voice_id" in params:
                        cur_dlg["voice_id"] = str(params["voice_id"]).strip() or None
                    sh["dialogue"] = cur_dlg

            # Lighting & Weather update
            lt = sh.setdefault("lighting", {})
            if params.get("lighting_preset"):
                lt["preset"] = str(params["lighting_preset"])
            if params.get("weather"):
                lt["weather"] = str(params["weather"])
            if params.get("exposure") is not None:
                lt["exposure"] = float(params["exposure"])

            # Camera & Semantic Rig update
            cam = sh.setdefault("camera", {})
            if params.get("focal_length_mm") is not None:
                cam["focal_length_mm"] = float(params["focal_length_mm"])
                if isinstance(cam.get("rig"), dict):
                    cam["rig"]["focal_length_mm"] = float(params["focal_length_mm"])
            if params.get("roll_deg") is not None:
                cam["roll_deg"] = float(params["roll_deg"])
            if params.get("dof_fstop") is not None:
                cam["dof_fstop"] = float(params["dof_fstop"])
            if params.get("camera_position") is not None:
                cam["position"] = [float(x) for x in params["camera_position"]]
            if params.get("camera_look_at") is not None:
                cam["look_at"] = [float(x) for x in params["camera_look_at"]]
            if "rig_preset" in params:
                rp = str(params["rig_preset"] or "").strip()
                if rp == "manual":
                    cam.pop("rig", None)
                elif rp:
                    rig_d = cam.get("rig") if isinstance(cam.get("rig"), dict) else {}
                    rig_d["preset"] = rp
                    if not rig_d.get("subject"):
                        inst0 = sh["characters"][0]["instance_id"] if sh.get("characters") else "hero"
                        rig_d["subject"] = f"{inst0}.head"
                    if params.get("shot_scale"):
                        rig_d["shot_scale"] = str(params["shot_scale"])
                    if params.get("axis_side"):
                        rig_d["axis_side"] = str(params["axis_side"])
                    cam["rig"] = rig_d
            elif isinstance(cam.get("rig"), dict):
                if params.get("shot_scale"):
                    cam["rig"]["shot_scale"] = str(params["shot_scale"])
                if params.get("axis_side"):
                    cam["rig"]["axis_side"] = str(params["axis_side"])

            # Primary Character Motion Clip update
            if params.get("primary_clip") and sh.get("characters"):
                clip_id = str(params["primary_clip"]).strip()
                cur_len = shot_lengths.get(shot_id, int(sh["range"][1]) - int(sh["range"][0]))
                acts_list = sh["characters"][0].get("actions") or []
                if acts_list:
                    acts_list[0]["clip"] = clip_id
                    acts_list[0]["range"] = [0, cur_len]
                else:
                    sh["characters"][0]["actions"] = [{"clip": clip_id, "range": [0, cur_len], "body_mask": "full"}]

            _reflow_timeline(raw_doc, shot_lengths)
            summary = f"画布精修分镜 {shot_id}"

        elif op in ("insert_shot_after", "duplicate_shot"):
            anchor_id = str(params.get("shot_id") or "")
            idx = next((i for i, s in enumerate(shots) if s.get("id") == anchor_id), len(shots) - 1)
            if idx < 0:
                raise CanvasMutationError("Cannot insert shot into empty storyboard")
            src = copy.deepcopy(shots[idx])
            new_id = self._next_shot_id(shots)
            old_s, old_e = int(src["range"][0]), int(src["range"][1])
            dur_f = old_e - old_s if op == "duplicate_shot" else max(36, min(144, int(round(float(params.get("duration_sec", 3.0)) * fps))))
            _localize_shot_internals(src, old_s, old_e, dur_f)
            src["id"] = new_id
            src["range"] = [0, dur_f]
            if op == "insert_shot_after":
                src["events"] = [e for e in (src.get("events") or []) if e.get("kind") != "fade_out"]
                for ch in src.get("characters") or []:
                    if ch.get("move_to"):
                        ch["position"] = list(ch["move_to"])
                        ch["move_to"] = None
                    ch["keyframes"] = []
                    ch["actions"] = [{"clip": "idle", "range": [0, dur_f], "body_mask": "full"}]
                src["dialogue"] = {
                    "speaker": str(params.get("speaker") or (src.get("dialogue") or {}).get("speaker") or "旁白"),
                    "text": str(params.get("dialogue_text") or "（点击在右侧检查器输入新分镜台词或运镜指令）"),
                    "emotion": "neutral",
                }
            shots.insert(idx + 1, src)
            shot_lengths[new_id] = dur_f
            _reflow_timeline(raw_doc, shot_lengths)
            summary = f"在 {anchor_id} 后{'复制' if op == 'duplicate_shot' else '插入'}分镜 {new_id}"

        elif op == "delete_shot":
            shot_id = str(params.get("shot_id") or "")
            if len(shots) <= 1:
                raise CanvasMutationError("全片至少需要保留 1 个分镜节点")
            before_n = len(shots)
            raw_doc["shots"] = [s for s in shots if s.get("id") != shot_id]
            if len(raw_doc["shots"]) == before_n:
                raise CanvasMutationError(f"Shot {shot_id!r} not found")
            _reflow_timeline(raw_doc)
            summary = f"删除分镜节点 {shot_id}"

        elif op == "move_shot":
            shot_id = str(params.get("shot_id") or "")
            direction = int(params.get("delta", 1))
            idx = next((i for i, s in enumerate(shots) if s.get("id") == shot_id), -1)
            if idx < 0:
                raise CanvasMutationError(f"Shot {shot_id!r} not found")
            new_idx = max(0, min(len(shots) - 1, idx + direction))
            if new_idx != idx:
                item = shots.pop(idx)
                shots.insert(new_idx, item)
                if params.get("target_scene_id"):
                    item["scene_id"] = str(params["target_scene_id"])
                _reflow_timeline(raw_doc)
            summary = f"调整分镜 {shot_id} 顺序 (#{idx + 1} -> #{new_idx + 1})"

        else:
            raise CanvasMutationError(f"Unsupported canvas mutation op: {op!r}")

        validated = VSDLDocument.model_validate(raw_doc)
        new_yaml = yaml.safe_dump(raw_doc, sort_keys=False, allow_unicode=True)
        return validated, new_yaml, summary

    @staticmethod
    def _next_shot_id(shots: List[Dict[str, Any]]) -> str:
        existing = {str(s.get("id")) for s in shots}
        n = len(shots) + 1
        cand = f"shot_{n:03d}"
        while cand in existing:
            n += 1
            cand = f"shot_{n:03d}"
        return cand

    @staticmethod
    def _ensure_environment_asset_ref(raw_doc: Dict[str, Any], env_asset_id: str) -> str:
        assets = raw_doc.setdefault("assets", [])
        for a in assets:
            if a.get("type") == "environment" and (a.get("id") == env_asset_id or f"/{env_asset_id}@" in str(a.get("uri"))):
                return str(a["id"])
        ref_id = f"env_{env_asset_id.split('_')[0]}_{len(assets) + 1}"
        assets.append(
            {
                "id": ref_id,
                "uri": f"asset://environments/{env_asset_id}@1.0.0",
                "type": "environment",
            }
        )
        return ref_id
