"""Standard Model Context Protocol (MCP) Server over JSON-RPC 2.0 Stdio (`backend/mcp_server.py`).

Zero external SDK lock-in: implements the official MCP JSON-RPC 2.0 stdio transport
(`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) directly on
Python stdlib + Studio core modules, so Claude Code, OpenAI Codex, Google Antigravity, Cursor,
and Windsurf can invoke the entire Voxel Animation Studio out-of-the-box via `.mcp.json`!
"""

from __future__ import annotations

import io
import json
import sys
import traceback
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.agents.visual_critic import evaluate_and_optionally_repair_project
from backend.audio_v2 import MultiVendorDialogueEngine, detect_text_language, infer_role_archetype
from backend.audio_v2.acting_director import DialogueActingBeat
from backend.ber.worker import BERWorker
from backend.canvas import InfiniteStoryboardEngine
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT, load_config
from backend.render_cloud import ColabComputePackManager, resolve_colab_sync_workspace
from backend.vsdl.models import load_vsdl_file, parse_vsdl_text
from backend.workflow.job_manager import StudioRepository, WorkflowState

PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "studio_status",
        "description": "Inspect MC-AutoStudio runtimes (Blender 5.3, FFmpeg), Doubao-Seed-TTS-3.0 voice bank, multi-channel cloud/Colab status, and asset counts.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "studio_search_assets",
        "description": "Search immutable SHA-256 3D characters, environments, props, semantic anchors, and motion clips before authoring VSDL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword filter (e.g. knight, hunter, forest, sword)"},
                "asset_type": {"type": "string", "enum": ["", "character", "environment", "prop"]},
                "limit": {"type": "integer", "default": 40},
            },
        },
    },
    {
        "name": "studio_list_projects",
        "description": "List all animation projects registered in the Web Review Studio database (`studio_v1.db`).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "studio_sync_project",
        "description": "Validate a VSDL YAML file on disk and register/update it in the Web Studio database so the human user can immediately review it at http://127.0.0.1:8000.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vsdl_path": {"type": "string", "description": "Path to scene.vsdl.yaml"},
                "title": {"type": "string", "description": "Optional display title override"},
            },
            "required": ["vsdl_path"],
        },
    },
    {
        "name": "studio_compile_vsdl",
        "description": "Compile and validate a VSDL YAML file (enforcing 3D world physics, swept-capsule anti-clipping, optical lens guard, and SHA-256 shot_hash cache forecast).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vsdl_path": {"type": "string"},
                "build_dir": {"type": "string", "description": "Optional output build directory"},
            },
            "required": ["vsdl_path"],
        },
    },
    {
        "name": "studio_sketch_shot",
        "description": "Render a fast (<1s via daemon) single-frame 3D storyboard PNG for one shot so a multimodal AI agent can visually verify framing, lighting, and props.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vsdl_path": {"type": "string"},
                "shot_id": {"type": "string"},
                "build_dir": {"type": "string"},
            },
            "required": ["vsdl_path", "shot_id"],
        },
    },
    {
        "name": "studio_preview_voice",
        "description": "Synthesize a single character line with Doubao-Seed-TTS-3.0 + CharacterVoiceBank and return the generated WAV path and duration.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "speaker": {"type": "string", "default": "史蒂夫"},
                "text": {"type": "string"},
                "emotion": {"type": "string", "default": "determined"},
                "voice_id": {"type": "string"},
                "force_offline": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
    {
        "name": "studio_remaster_audio",
        "description": "Losslessly remaster all character voices (Doubao-Seed-TTS-3.0), 3D spatial soundstage, 4-stem adaptive BGM, and -14 LUFS film.mp4 in <5s without re-rendering 3D video.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vsdl_path": {"type": "string"},
                "build_dir": {"type": "string"},
                "force_offline_tts": {"type": "boolean", "default": False},
            },
            "required": ["vsdl_path", "build_dir"],
        },
    },
    {
        "name": "studio_build_film",
        "description": "Execute full incremental DAG build (rendering only CACHE_MISS shots via active channel local/remote_worker/serverless/hybrid) and mux final MP4.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vsdl_path": {"type": "string"},
                "build_dir": {"type": "string"},
            },
            "required": ["vsdl_path", "build_dir"],
        },
    },
    {
        "name": "studio_critic_review",
        "description": "Run deterministic 6-dimension Visual Critic + 3D interpenetration & facial-pierce QA across rendered shots.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vsdl_path": {"type": "string"},
                "build_dir": {"type": "string"},
            },
            "required": ["vsdl_path", "build_dir"],
        },
    },
    {
        "name": "studio_colab_pack",
        "description": "Export a minimal self-contained Google Colab L4 GPU render bundle (+ .ipynb) to Google Drive Desktop, or import finished Colab shots to finalize film.mp4.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["export", "import"]},
                "vsdl_path": {"type": "string"},
                "build_dir": {"type": "string"},
            },
            "required": ["action", "vsdl_path", "build_dir"],
        },
    },
    {
        "name": "studio_manage_projects",
        "description": "Multi-project management: list enriched 3D/2D projects, rename/archive a project, duplicate a project, or delete one.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "rename", "archive", "duplicate", "delete"]},
                "project_id": {"type": "string"},
                "title": {"type": "string"},
                "archived": {"type": "boolean"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "studio_bind_character_voice",
        "description": "List or bind a character/speaker name (3D or 2D) to a Doubao-Seed-TTS-3.0 speaker ID or local zero-shot voice sample (`anchor:<stem>`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "bind", "unbind"]},
                "character_key": {"type": "string", "description": "Speaker name or character asset_id"},
                "target_voice": {"type": "string", "description": "e.g. zh_male_m191_uranus_bigtts or anchor:shonen_protagonist"},
                "default_emotion": {"type": "string", "default": "determined"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "studio_forge_2d_asset",
        "description": "Forge unified 2D / 2.5D / NPR Cel animation assets (`character_npr`, `puppet_25d`, `stage_25d`, or `prop_card_2d`) into the Studio registry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["character_npr", "puppet_25d", "stage_25d", "prop_card_2d"]},
                "asset_id": {"type": "string"},
                "archetype": {"type": "string", "default": "chubby_cat"},
                "source_path": {"type": "string", "description": "Optional bg image, prop PNG, or puppet parts_dir"},
                "faces_dir": {"type": "string"},
            },
            "required": ["kind", "asset_id"],
        },
    },
]


def _resolve_repo_path(p_str: str, root: Path = PROJECT_ROOT) -> Path:
    p = Path(p_str)
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def sync_vsdl_file_to_studio_db(
    vsdl_path: Path,
    root: Path = PROJECT_ROOT,
    title_override: Optional[str] = None,
    build_dir_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ensure any agent-authored `scene.vsdl.yaml` is registered & up-to-date in `output/studio_v1.db` for Web Review!"""
    raw_yaml = vsdl_path.read_text(encoding="utf-8")
    doc = parse_vsdl_text(raw_yaml, fmt="yaml" if vsdl_path.suffix.lower() in (".yaml", ".yml") else "json")
    comp = SceneCompiler(root).compile(doc)
    pid = doc.project_id
    title = (title_override or doc.film.title or pid).strip()
    bdir = build_dir_override or (root / "output" / "projects" / pid)

    store = StudioRepository(root / "output" / "studio_v1.db")
    existing = store.get_project(pid)
    brief_dict = {
        "title": title,
        "prompt": (existing.get("brief") or {}).get("prompt", title) if existing else title,
        "duration_frames": doc.film.duration_frames,
        "fps": doc.film.fps,
        "resolution": list(doc.film.resolution),
    }
    if existing is None:
        store.create_project(project_id=pid, title=title, brief=brief_dict)
    proj = store.save_revision(
        project_id=pid,
        kind="agent_sync",
        summary=f"Synced from {vsdl_path.name} ({len(doc.shots)} shots)",
        brief=brief_dict,
        vsdl_yaml=raw_yaml,
        shot_hashes=comp.project_lock["shot_hashes"],
    )
    has_film = (bdir / "film.mp4").is_file() or (bdir / "preview.mp4").is_file()
    target_state = WorkflowState.COMPLETED if has_film else WorkflowState.REVIEW
    try:
        store.transition_state(pid, target_state)
    except Exception:
        pass
    return {
        "project_id": pid,
        "title": title,
        "revision": proj["current_revision"],
        "shots": len(doc.shots),
        "has_rendered_media": has_film,
        "web_review_url": f"http://127.0.0.1:8000/?project={pid}",
    }


def dispatch_mcp_tool(name: str, arguments: Dict[str, Any], root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Execute an MCP tool call while capturing any stray stdout so stdio JSON-RPC stays 100% pure!"""
    buf = io.StringIO()
    with redirect_stdout(buf):
        cfg = load_config(root=root)
        if name == "studio_status":
            idx = json.loads((root / "assets" / "registry" / "index.json").read_text(encoding="utf-8"))
            assets = idx.get("assets") or []
            drive = resolve_colab_sync_workspace(root, cfg.render_cluster.colab_drive_sync_dir)
            store = StudioRepository(root / "output" / "studio_v1.db")
            from backend.moho import resolve_moho_executable
            from backend.render_cloud import probe_colab_cli_status, probe_gflow_status

            moho_exe = resolve_moho_executable(cfg.moho.executable, root)
            return {
                "status": "ready",
                "project_root": str(root),
                "runtimes": {
                    "blender": cfg.blender_executable(root).is_file(),
                    "ffmpeg": cfg.ffmpeg_executable(root).is_file(),
                    "moho": moho_exe is not None,
                    "moho_path": str(moho_exe) if moho_exe else None,
                    "colab_cli": probe_colab_cli_status(wsl_distro=cfg.render_cluster.colab_wsl_distro).to_dict(),
                    "gflow_cli": probe_gflow_status(cfg.render_cluster.gflow_executable).to_dict(),
                },
                "audio_v2": {
                    "enabled": cfg.audio_v2.enabled,
                    "volcengine_model": cfg.audio_v2.volcengine_resource_id,
                    "volcengine_configured": bool(cfg.audio_v2.volcengine_access_token),
                    "elevenlabs_configured": bool(cfg.tts.elevenlabs_api_key),
                    "indextts2_configured": bool(cfg.audio_v2.indextts2_base_url),
                    "indextts2_cfm_steps": cfg.audio_v2.indextts2_cfm_steps,
                    "enable_afftdn_denoise": cfg.audio_v2.enable_afftdn_denoise,
                },
                "render_cluster": {
                    "active_mode": cfg.render_cluster.mode,
                    "drive_sync": drive.to_dict(),
                },
                "registry_counts": {
                    "total_assets": len(assets),
                    "characters": sum(1 for a in assets if a.get("type") == "character"),
                    "environments": sum(1 for a in assets if a.get("type") == "environment"),
                    "props": sum(1 for a in assets if a.get("type") == "prop"),
                },
                "registered_projects": len(store.list_projects()),
            }

        if name == "studio_search_assets":
            idx = json.loads((root / "assets" / "registry" / "index.json").read_text(encoding="utf-8"))
            q_str = str(arguments.get("query") or "").lower().strip()
            a_type = str(arguments.get("asset_type") or "").strip()
            lim = max(1, min(200, int(arguments.get("limit") or 40)))
            matches = []
            for a in idx.get("assets") or []:
                if a_type and a.get("type") != a_type:
                    continue
                hay = f"{a.get('asset_id','')} {a.get('archetype','')} {' '.join(a.get('tags') or [])}".lower()
                if q_str and q_str not in hay:
                    continue
                matches.append(
                    {
                        "asset_id": a["asset_id"],
                        "uri": a["uri"],
                        "type": a["type"],
                        "archetype": a.get("archetype"),
                        "rig_profile": a.get("rig_profile"),
                        "anchors": list((a.get("anchors") or {}).keys()),
                    }
                )
                if len(matches) >= lim:
                    break
            cat_p = root / "assets" / "motions" / "catalog.json"
            motions = list((json.loads(cat_p.read_text(encoding="utf-8")).get("clips") or {}).keys()) if cat_p.is_file() else []
            return {"count": len(matches), "items": matches, "motion_clips": motions}

        if name == "studio_list_projects":
            store = StudioRepository(root / "output" / "studio_v1.db")
            return {"projects": store.list_projects()}

        if name == "studio_sync_project":
            vp = _resolve_repo_path(arguments["vsdl_path"], root)
            return sync_vsdl_file_to_studio_db(vp, root=root, title_override=arguments.get("title"))

        if name == "studio_compile_vsdl":
            vp = _resolve_repo_path(arguments["vsdl_path"], root)
            doc = load_vsdl_file(vp)
            comp = SceneCompiler(root).compile(doc)
            bdir = _resolve_repo_path(arguments["build_dir"], root) if arguments.get("build_dir") else (root / "output" / "projects" / doc.project_id)
            paths = SceneCompiler(root).write_build_artifacts(comp, bdir)
            cache_f = bdir / "cache_index.json"
            c_idx = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.is_file() else {}
            forecast = {
                sm.shot_id: ("CACHE_HIT" if c_idx.get(sm.shot_id, {}).get("shot_hash") == sm.shot_hash else "WILL_RENDER")
                for sm in comp.shot_manifests
            }
            return {
                "status": "COMPILED",
                "project_id": doc.project_id,
                "shots": len(comp.shot_manifests),
                "duration_frames": doc.film.duration_frames,
                "cache_forecast": forecast,
                "diagnostics": [asdict(d) for d in comp.diagnostics],
                "manifests_dir": str(paths["manifests_dir"]),
            }

        if name == "studio_sketch_shot":
            vp = _resolve_repo_path(arguments["vsdl_path"], root)
            doc = load_vsdl_file(vp)
            bdir = _resolve_repo_path(arguments["build_dir"], root) if arguments.get("build_dir") else (root / "output" / "projects" / doc.project_id)
            eng = InfiniteStoryboardEngine(root, ffmpeg_exe=cfg.ffmpeg_executable(root), blender_exe=cfg.blender_executable(root))
            png = eng.render_single_shot_board_frame(doc, bdir, str(arguments["shot_id"]))
            return {"status": "RENDERED", "shot_id": arguments["shot_id"], "png_path": str(png)}

        if name == "studio_preview_voice":
            txt = str(arguments["text"]).strip()
            spk = str(arguments.get("speaker") or "史蒂夫")
            emo = str(arguments.get("emotion") or "determined")
            vid = arguments.get("voice_id")
            lang = detect_text_language(txt)
            beat = DialogueActingBeat(
                shot_id="mcp_preview",
                scene_id="mcp_scene",
                language=lang,
                speaker=spk,
                role_archetype=infer_role_archetype(spk, vid),
                raw_text=txt,
                clean_text=txt,
                emotion=emo,
                intensity=0.75,
            )
            eng_v = MultiVendorDialogueEngine(root, cfg)
            out_w = root / "output" / ".audio_v2_tts_cache" / "mcp_preview_latest.wav"
            res_v = eng_v.synthesize_beat(beat, out_w, explicit_voice_id=vid, force_offline=bool(arguments.get("force_offline", False)))
            return {
                "status": "READY",
                "wav_path": str(res_v.wav_path),
                "duration_sec": round(res_v.duration_sec, 3),
                "provider_used": res_v.provider_used,
                "voice_id_used": res_v.voice_id_used,
            }

        if name == "studio_remaster_audio":
            vp = _resolve_repo_path(arguments["vsdl_path"], root)
            bdir = _resolve_repo_path(arguments["build_dir"], root)
            doc = load_vsdl_file(vp)
            res_r = BERWorker(project_root=root).remaster_project_audio(
                doc=doc,
                build_dir=bdir,
                force_offline_tts=bool(arguments.get("force_offline_tts", False)),
            )
            sync_vsdl_file_to_studio_db(vp, root=root, build_dir_override=bdir)
            return res_r

        if name == "studio_build_film":
            vp = _resolve_repo_path(arguments["vsdl_path"], root)
            bdir = _resolve_repo_path(arguments["build_dir"], root)
            raw_y = vp.read_text(encoding="utf-8")
            doc = load_vsdl_file(vp)
            res_b = BERWorker(project_root=root).build_project(doc=doc, build_dir=bdir, vsdl_source_text=raw_y)
            sync_vsdl_file_to_studio_db(vp, root=root, build_dir_override=bdir)
            return asdict(res_b)

        if name == "studio_critic_review":
            vp = _resolve_repo_path(arguments["vsdl_path"], root)
            bdir = _resolve_repo_path(arguments["build_dir"], root)
            doc = load_vsdl_file(vp)
            rep = evaluate_and_optionally_repair_project(doc=doc, build_dir=bdir, auto_repair=False, use_vlm=False)
            return asdict(rep)

        if name == "studio_colab_pack":
            vp = _resolve_repo_path(arguments["vsdl_path"], root)
            bdir = _resolve_repo_path(arguments["build_dir"], root)
            doc = load_vsdl_file(vp)
            worker = BERWorker(project_root=root)
            mgr = ColabComputePackManager(
                project_root=root,
                configured_drive_dir=cfg.render_cluster.colab_drive_sync_dir,
                auto_unassign=cfg.render_cluster.colab_auto_unassign_runtime,
            )
            if arguments["action"] == "export":
                return mgr.export_project_colab_pack(doc=doc, build_dir=bdir, worker=worker).to_dict()
            out_i = mgr.import_colab_results_and_finalize(doc=doc, build_dir=bdir, worker=worker)
            sync_vsdl_file_to_studio_db(vp, root=root, build_dir_override=bdir)
            return out_i

        if name == "studio_manage_projects":
            store = StudioRepository(root / "output" / "studio_v1.db")
            act = arguments["action"]
            if act == "list":
                return {"projects": store.list_projects(limit=200, include_archived=bool(arguments.get("archived", False)))}
            pid = str(arguments.get("project_id") or "").strip()
            if act == "rename":
                return store.update_project_meta(pid, title=str(arguments.get("title") or pid))
            if act == "archive":
                return store.update_project_meta(pid, archived=bool(arguments.get("archived", True)))
            if act == "duplicate":
                return store.duplicate_project(pid, new_title=arguments.get("title"))
            if act == "delete":
                return {"deleted": store.delete_project(pid), "project_id": pid}

        if name == "studio_bind_character_voice":
            from backend.audio_v2.voice_bank import CharacterVoiceBank, OFFICIAL_SEED_TTS_V3_CATALOG

            vb = CharacterVoiceBank(root, speaker_overrides=cfg.audio_v2.volcengine_voice_map)
            act = arguments["action"]
            if act == "list":
                return {
                    "bindings": vb.list_bindings(),
                    "official_voices": OFFICIAL_SEED_TTS_V3_CATALOG,
                    "zero_shot_samples": vb.list_local_anchors(),
                }
            ck = str(arguments.get("character_key") or "").strip()
            if act == "bind":
                return vb.set_binding(
                    character_key=ck,
                    target_voice=str(arguments.get("target_voice") or ""),
                    default_emotion=str(arguments.get("default_emotion") or "determined"),
                )
            return {"removed": vb.delete_binding(ck), "character_key": ck}

        if name == "studio_forge_2d_asset":
            from backend.rig_factory.npr_character_forge import NPRCharacterForge
            from backend.world.multiplane_25d_stage import Multiplane25DStageBuilder

            kind = arguments["kind"]
            aid = str(arguments["asset_id"]).strip()
            src = _resolve_repo_path(arguments["source_path"], root) if arguments.get("source_path") else None
            if kind == "character_npr":
                res_f = NPRCharacterForge(project_root=root).forge_character(
                    asset_id=aid,
                    mode="procedural_organic",
                    archetype=str(arguments.get("archetype") or "chubby_cat"),
                )
                return asdict(res_f)
            if kind == "puppet_25d":
                fdir = _resolve_repo_path(arguments["faces_dir"], root) if arguments.get("faces_dir") else None
                res_p = NPRCharacterForge(project_root=root).forge_character(
                    asset_id=aid,
                    mode="rig_25d_parts",
                    parts_dir=src or (root / "assets" / "source_art" / "boss_cat" / "parts"),
                    faces_dir=fdir or (root / "assets" / "source_art" / "boss_cat" / "faces"),
                )
                return asdict(res_p)
            if kind == "stage_25d":
                res_s = Multiplane25DStageBuilder(project_root=root).build_stage(
                    asset_id=aid,
                    bg_image_path=src or (root / "assets" / "source_art" / "boss_cat" / "ghibli_veranda_bg.png"),
                )
                return asdict(res_s)
            res_c = Multiplane25DStageBuilder(project_root=root).build_npr_prop_card(
                asset_id=aid,
                image_path=src or (root / "assets" / "source_art" / "boss_cat" / "grilled_fish.png"),
            )
            return asdict(res_c)

        raise ValueError(f"Unknown MCP tool: {name!r}")


def handle_jsonrpc_message(msg: Dict[str, Any], root: Path = PROJECT_ROOT) -> Optional[Dict[str, Any]]:
    """Process a single MCP JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if req_id is None:
        # JSON-RPC notification (e.g. `notifications/initialized`)
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "mc-autostudio-mcp", "version": "2.0.0"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": MCP_TOOLS}
        elif method == "tools/call":
            t_name = str(params.get("name") or "")
            t_args = params.get("arguments") or {}
            payload = dispatch_mcp_tool(t_name, t_args, root=root)
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                "isError": False,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": f"Error: {exc}\n{traceback.format_exc()[-600:]}"}],
                "isError": True,
            },
        }


def run_stdio_mcp_server() -> None:
    """Run MCP JSON-RPC 2.0 loop over stdin/stdout (newline-delimited JSON)."""
    sys.stdin.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_jsonrpc_message(msg, root=PROJECT_ROOT)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_mcp_server()
