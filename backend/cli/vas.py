"""Agent-Native Voxel Animation Studio CLI (`vas`) — inspired by HKUDS/CLI-Anything.

Adopts CLI-Anything's agent-ergonomic patterns (`--json` structured output, stateful
undo/redo history stack, composable shot/camera/session commands) while strictly
enforcing the Engineering Master Plan's VSDL + Deterministic Compiler + Isolated BER
architecture (ADR-005, ADR-006, ADR-007, ADR-010: zero arbitrary Python codegen).

Examples:
    python -m backend.cli.vas --json schema export
    python -m backend.cli.vas --json validate examples/vertical-slice/scene.vsdl.yaml
    python -m backend.cli.vas --json shot list --project examples/vertical-slice/scene.vsdl.yaml
    python -m backend.cli.vas --json shot set-camera --project examples/vertical-slice/scene.vsdl.yaml \
        --shot shot_002 --pos 1.6,-2.8,1.7 --fov 42.0
    python -m backend.cli.vas --json session undo --project examples/vertical-slice/scene.vsdl.yaml
    python -m backend.cli.vas --json build examples/vertical-slice/scene.vsdl.yaml -o output/p0_slice
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from backend.ber.worker import BERWorker
from backend.compiler.scene_compiler import SceneCompiler
from backend.config import PROJECT_ROOT
from backend.rig_factory.npr_character_forge import NPRCharacterForge
from backend.vsdl.models import VSDLDocument, export_json_schemas, load_vsdl_file
from backend.world.minecraft_importer import MinecraftWorldImporter
from backend.world.multiplane_25d_stage import Multiplane25DStageBuilder

MAX_UNDO = 50


def _parse_vec3_arg(val: str) -> Tuple[float, float, float]:
    parts = [float(x.strip()) for x in val.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated floats x,y,z, got {val!r}")
    return (parts[0], parts[1], parts[2])


class VASSessionStore:
    """Persistent undo/redo stack stored alongside a VSDL file (`<file>.vas-session.json`)."""

    def __init__(self, vsdl_path: Path) -> None:
        self.vsdl_path = vsdl_path.resolve()
        self.sidecar = self.vsdl_path.with_suffix(self.vsdl_path.suffix + ".vas-session.json")

    def _load(self) -> Dict[str, List[Dict[str, str]]]:
        if self.sidecar.is_file():
            return json.loads(self.sidecar.read_text(encoding="utf-8"))
        return {"undo": [], "redo": []}

    def _save(self, data: Dict[str, List[Dict[str, str]]]) -> None:
        self.sidecar.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def snapshot(self, description: str) -> None:
        state = self._load()
        state["undo"].append(
            {
                "content": self.vsdl_path.read_text(encoding="utf-8"),
                "description": description,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        if len(state["undo"]) > MAX_UNDO:
            state["undo"] = state["undo"][-MAX_UNDO:]
        state["redo"].clear()
        self._save(state)

    def undo(self) -> str:
        state = self._load()
        if not state["undo"]:
            raise RuntimeError("Nothing to undo.")
        current_text = self.vsdl_path.read_text(encoding="utf-8")
        entry = state["undo"].pop()
        state["redo"].append(
            {
                "content": current_text,
                "description": entry["description"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        self.vsdl_path.write_text(entry["content"], encoding="utf-8")
        self._save(state)
        return entry["description"]

    def redo(self) -> str:
        state = self._load()
        if not state["redo"]:
            raise RuntimeError("Nothing to redo.")
        current_text = self.vsdl_path.read_text(encoding="utf-8")
        entry = state["redo"].pop()
        state["undo"].append(
            {
                "content": current_text,
                "description": entry["description"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        self.vsdl_path.write_text(entry["content"], encoding="utf-8")
        self._save(state)
        return entry["description"]

    def history(self) -> Dict[str, Any]:
        state = self._load()
        return {
            "project": str(self.vsdl_path),
            "undo_count": len(state["undo"]),
            "redo_count": len(state["redo"]),
            "undo_stack": [
                {"description": e["description"], "timestamp": e["timestamp"]}
                for e in reversed(state["undo"])
            ],
        }


def _emit(payload: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")


def run_cli(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vas", description="Voxel Animation Studio Agent CLI")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    sub = parser.add_subparsers(dest="group", required=True)

    # schema export
    p_schema = sub.add_parser("schema", help="Export JSON Schemas")
    p_schema_sub = p_schema.add_subparsers(dest="action", required=True)
    p_exp = p_schema_sub.add_parser("export")
    p_exp.add_argument("-o", "--out-dir", default=str(PROJECT_ROOT / "schemas"))

    # validate
    p_val = sub.add_parser("validate", help="Validate a VSDL YAML/JSON document")
    p_val.add_argument("vsdl_path")

    # compile
    p_comp = sub.add_parser("compile", help="Compile VSDL into Timeline IR, Manifests & Lockfile")
    p_comp.add_argument("vsdl_path")
    p_comp.add_argument("-o", "--out-dir", required=True)

    # build
    p_build = sub.add_parser("build", help="Compile, run cached BER shots, composite MP4, and run QA")
    p_build.add_argument("vsdl_path")
    p_build.add_argument("-o", "--out-dir", required=True)

    # shot commands
    p_shot = sub.add_parser("shot", help="Inspect or mutate individual VSDL shots")
    p_shot_sub = p_shot.add_subparsers(dest="action", required=True)

    p_slist = p_shot_sub.add_parser("list")
    p_slist.add_argument("--project", required=True)

    p_scam = p_shot_sub.add_parser("set-camera")
    p_scam.add_argument("--project", required=True)
    p_scam.add_argument("--shot", required=True)
    p_scam.add_argument("--pos", help="x,y,z camera position")
    p_scam.add_argument("--look-at", help="x,y,z look_at target")
    p_scam.add_argument("--fov", type=float, help="focal_length_mm")
    p_scam.add_argument("--dolly-to", help="x,y,z dolly end position")

    # session undo/redo/history
    p_sess = sub.add_parser("session", help="Stateful undo/redo history")
    p_sess_sub = p_sess.add_subparsers(dest="action", required=True)
    for act in ("undo", "redo", "history"):
        p_a = p_sess_sub.add_parser(act)
        p_a.add_argument("--project", required=True)

    # world import-mc (Minecraft Java Save .mca / Mineways .obj -> Blender .blend + Registry)
    p_world = sub.add_parser("world", help="Import Minecraft saves or Mineways OBJ exports")
    p_world_sub = p_world.add_subparsers(dest="action", required=True)
    p_wimp = p_world_sub.add_parser("import-mc")
    p_wimp.add_argument("--source", required=True, help="Path to Minecraft world save directory or Mineways .obj")
    p_wimp.add_argument("--asset-id", required=True, help="Target VSDL environment asset_id")
    p_wimp.add_argument("--bbox", default="0,64,0,15,75,15", help="x1,y1,z1,x2,y2,z2 when importing a world save")
    p_wimp.add_argument("--mood", default="night_fog", choices=["night_fog", "daylight"])
    p_wimp.add_argument("--no-blend", action="store_true", help="Skip Blender .blend compilation")
    p_wimp.add_argument("--commercial", action="store_true", help="Mark as original commercial-safe build")

    # forge commands (NPR Characters, 2.5D Watercolor Stages & 2D Prop Cards)
    p_forge = sub.add_parser("forge", help="Forge 2D/2.5D/NPR Blender assets without manual drawing")
    p_forge_sub = p_forge.add_subparsers(dest="action", required=True)

    p_fchar = p_forge_sub.add_parser("character")
    p_fchar.add_argument("--asset-id", required=True)
    p_fchar.add_argument("--mode", default="procedural_organic", choices=["procedural_organic", "import_glb", "tripo3d", "rig_25d_parts"])
    p_fchar.add_argument("--archetype", default="chubby_cat", choices=["chubby_cat", "stylized_biped"])
    p_fchar.add_argument("--glb-path", default="")
    p_fchar.add_argument("--concept-image", default="")
    p_fchar.add_argument("--parts-dir", default="")
    p_fchar.add_argument("--faces-dir", default="")
    p_fchar.add_argument("--height-m", type=float, default=1.38)
    p_fchar.add_argument("--outline-thickness", type=float, default=0.0085)
    p_fchar.add_argument("--commercial", action="store_true", default=True)

    p_fstage = p_forge_sub.add_parser("stage-25d")
    p_fstage.add_argument("--asset-id", required=True)
    p_fstage.add_argument("--bg-image", default="")
    p_fstage.add_argument("--layers-json", default="")
    p_fstage.add_argument("--focal-mm", type=float, default=38.0)
    p_fstage.add_argument("--stage-width-m", type=float, default=22.0)
    p_fstage.add_argument("--commercial", action="store_true", default=True)

    p_fprop = p_forge_sub.add_parser("prop-card")
    p_fprop.add_argument("--asset-id", required=True)
    p_fprop.add_argument("--image", required=True)
    p_fprop.add_argument("--width-m", type=float, default=0.55)
    p_fprop.add_argument("--commercial", action="store_true", default=True)

    p_fvrm = p_forge_sub.add_parser("vrm-character", help="Import CC0/custom .vrm or .glb anime humanoid with Cel v2 + Face Normal Transfer")
    p_fvrm.add_argument("--asset-id", required=True)
    p_fvrm.add_argument("--source", required=True)
    p_fvrm.add_argument("--height-m", type=float, default=1.74)

    p_fascene = p_forge_sub.add_parser("anime-scene", help="Build 3D stylized anime shrine forest environment + katana prop")
    p_fascene.add_argument("--asset-id", default="anime_shrine_forest_01")
    p_fascene.add_argument("--katana-id", default="katana_shonen_01")

    p_ark = sub.add_parser("ark", help="Volcengine Ark Seedream 5.5 + Seedance 2.5 hybrid anime media tools")
    p_ark_sub = p_ark.add_subparsers(dest="action", required=True)
    p_ark_sub.add_parser("models", help="List available Volcengine Ark video & image models")

    # Native Moho Pro 13/14 2D Animation Engine commands
    p_moho = sub.add_parser("moho", help="Native Moho Pro 13/14 2D rig, stage, prop, inspect & status commands")
    p_moho_sub = p_moho.add_subparsers(dest="action", required=True)
    p_moho_sub.add_parser("status", help="Detect installed Moho.exe and list registered Moho 2D assets")

    p_minsp = p_moho_sub.add_parser("inspect", help="Inspect bones, SwitchLayers, and images inside a .moho/.mohoproj file")
    p_minsp.add_argument("moho_path")

    p_mrig = p_moho_sub.add_parser("forge-rig", help="Build a native Moho 13 .moho character rig from sliced PNG parts or import an existing .moho rig")
    p_mrig.add_argument("--asset-id", required=True)
    p_mrig.add_argument("--parts-dir", default="", help="Directory of sliced PNG body/face parts")
    p_mrig.add_argument("--source-moho", default="", help="Existing artist-rigged .moho/.mohoproj file to import")
    p_mrig.add_argument("--archetype", default="chubby_cat_2d")
    p_mrig.add_argument("--tail-dynamics", action="store_true", default=False)

    p_mstage = p_moho_sub.add_parser("forge-stage", help="Build a native Moho 13 .moho 2D/2.5D parallax background stage")
    p_mstage.add_argument("--asset-id", required=True)
    p_mstage.add_argument("--bg-image", required=True)

    p_mprop = p_moho_sub.add_parser("forge-prop", help="Build a native Moho 13 .moho 2D prop asset")
    p_mprop.add_argument("--asset-id", required=True)
    p_mprop.add_argument("--image", required=True)
    p_mprop.add_argument("--pixel-scale", type=float, default=0.48)

    # Universal Cross-Agent Commands (Codex / Claude Code / Antigravity / Cursor)
    sub.add_parser("status", help="Inspect Studio runtimes, Doubao-Seed-TTS-3.0, Cloud/Colab channels & asset counts")
    sub.add_parser("mcp", help="Run Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio")

    p_assets = sub.add_parser("assets", help="Search SHA-256 3D characters, environments, props & motion clips")
    p_assets.add_argument("-q", "--query", default="")
    p_assets.add_argument("-t", "--type", default="", choices=["", "character", "environment", "prop"])
    p_assets.add_argument("-n", "--limit", type=int, default=40)

    p_proj = sub.add_parser("project", help="List or sync projects into the Web Review Studio database")
    p_proj_sub = p_proj.add_subparsers(dest="action", required=True)
    p_proj_sub.add_parser("list")
    p_psync = p_proj_sub.add_parser("sync")
    p_psync.add_argument("vsdl_path")
    p_psync.add_argument("--title", default=None)

    p_sketch = sub.add_parser("sketch", help="Render fast single-frame 3D storyboard PNG for multimodal visual check")
    p_sketch.add_argument("vsdl_path")
    p_sketch.add_argument("--shot", required=True)
    p_sketch.add_argument("-o", "--out-dir", default="")

    p_audio = sub.add_parser("audio", help="Doubao-Seed-TTS-3.0 voice preview & <4s lossless film audio remaster")
    p_audio_sub = p_audio.add_subparsers(dest="action", required=True)
    p_aprev = p_audio_sub.add_parser("preview-line")
    p_aprev.add_argument("--speaker", default="史蒂夫")
    p_aprev.add_argument("--emotion", default="determined")
    p_aprev.add_argument("--voice-id", default=None)
    p_aprev.add_argument("--text", required=True)
    p_aprev.add_argument("--offline", action="store_true")
    p_arem = p_audio_sub.add_parser("remaster")
    p_arem.add_argument("vsdl_path")
    p_arem.add_argument("-o", "--out-dir", required=True)
    p_arem.add_argument("--offline", action="store_true")
    p_audio_sub.add_parser("indextts2-status", help="Inspect IndexTTS-2 local/cloud URL, fp16/CFM steps & afftdn status")

    p_crit = sub.add_parser("critic", help="Run 6D Visual Critic + 3D interpenetration & facial-pierce QA")
    p_crit.add_argument("vsdl_path")
    p_crit.add_argument("-o", "--out-dir", required=True)

    p_cloud = sub.add_parser("cloud", help="Google Colab CLI (WSL2), Google Flow (gflow-cli) & Colab Compute Packs")
    p_cloud_sub = p_cloud.add_subparsers(dest="action", required=True)
    for c_act in ("colab-export", "colab-import"):
        pc_a = p_cloud_sub.add_parser(c_act)
        pc_a.add_argument("vsdl_path")
        pc_a.add_argument("-o", "--out-dir", required=True)
    p_cloud_sub.add_parser("colab-cli-status", help="Check official google-colab-cli readiness (native or WSL2)")
    p_cloud_sub.add_parser("gflow-status", help="Check gflow-cli (Google Flow Veo 3.1 / Nano Banana) readiness")

    args = parser.parse_args(argv)

    if args.group == "schema" and args.action == "export":
        v_s, a_s = export_json_schemas(Path(args.out_dir))
        _emit({"status": "ok", "vsdl_schema": str(v_s), "asset_manifest_schema": str(a_s)}, args.as_json)
        return 0

    if args.group == "validate":
        p = Path(args.vsdl_path)
        doc = load_vsdl_file(p)
        comp = SceneCompiler(PROJECT_ROOT).compile(doc)
        _emit(
            {
                "status": "valid",
                "project_id": doc.project_id,
                "duration_frames": doc.film.duration_frames,
                "shot_hashes": comp.project_lock["shot_hashes"],
            },
            args.as_json,
        )
        return 0

    if args.group == "compile":
        p = Path(args.vsdl_path)
        doc = load_vsdl_file(p)
        compiler = SceneCompiler(PROJECT_ROOT)
        comp = compiler.compile(doc)
        paths = compiler.write_build_artifacts(comp, Path(args.out_dir))
        _emit(
            {
                "status": "compiled",
                "project_id": doc.project_id,
                "shot_hashes": comp.project_lock["shot_hashes"],
                "artifacts": {k: str(v) for k, v in paths.items()},
            },
            args.as_json,
        )
        return 0

    if args.group == "build":
        p = Path(args.vsdl_path)
        raw_text = p.read_text(encoding="utf-8")
        doc = load_vsdl_file(p)
        worker = BERWorker(project_root=PROJECT_ROOT)
        res = worker.build_project(doc, Path(args.out_dir), vsdl_source_text=raw_text)
        _emit(asdict(res), args.as_json)
        return 0 if res.qa_passed else 2

    if args.group == "shot":
        proj_path = Path(args.project)
        doc = load_vsdl_file(proj_path)
        if args.action == "list":
            comp = SceneCompiler(PROJECT_ROOT).compile(doc)
            _emit(
                {
                    "project_id": doc.project_id,
                    "shots": [
                        {
                            "id": sm.shot_id,
                            "range": list(sm.global_frame_range),
                            "shot_hash": sm.shot_hash,
                            "camera_pos": sm.camera["position"],
                            "focal_length_mm": sm.camera["focal_length_mm"],
                        }
                        for sm in comp.shot_manifests
                    ],
                },
                args.as_json,
            )
            return 0

        if args.action == "set-camera":
            raw_obj = yaml.safe_load(proj_path.read_text(encoding="utf-8"))
            target_shot = next((s for s in raw_obj["shots"] if s["id"] == args.shot), None)
            if target_shot is None:
                raise ValueError(f"Shot {args.shot!r} not found in {proj_path}")

            sess = VASSessionStore(proj_path)
            sess.snapshot(f"shot set-camera {args.shot}")

            cam = target_shot["camera"]
            if args.pos:
                cam["position"] = list(_parse_vec3_arg(args.pos))
            if args.look_at:
                cam["look_at"] = list(_parse_vec3_arg(args.look_at))
            if args.fov is not None:
                cam["focal_length_mm"] = float(args.fov)
            if args.dolly_to:
                cam.setdefault("movement", {"type": "dolly", "easing": "ease_in_out"})
                cam["movement"]["type"] = "dolly"
                cam["movement"]["to"] = list(_parse_vec3_arg(args.dolly_to))

            # Validate before saving so invalid edits never corrupt the VSDL file
            validated = VSDLDocument.model_validate(raw_obj)
            proj_path.write_text(yaml.safe_dump(raw_obj, sort_keys=False, allow_unicode=True), encoding="utf-8")
            comp = SceneCompiler(PROJECT_ROOT).compile(validated)
            _emit(
                {
                    "status": "updated",
                    "shot": args.shot,
                    "new_shot_hash": comp.project_lock["shot_hashes"][args.shot],
                    "all_shot_hashes": comp.project_lock["shot_hashes"],
                },
                args.as_json,
            )
            return 0

    if args.group == "session":
        sess = VASSessionStore(Path(args.project))
        if args.action == "undo":
            desc = sess.undo()
            _emit({"status": "undone", "action": desc}, args.as_json)
        elif args.action == "redo":
            desc = sess.redo()
            _emit({"status": "redone", "action": desc}, args.as_json)
        else:
            _emit(sess.history(), args.as_json)
        return 0

    if args.group == "world" and args.action == "import-mc":
        src = Path(args.source)
        imp = MinecraftWorldImporter(PROJECT_ROOT)
        if src.is_dir() or src.name == "level.dat":
            coords = [int(x.strip()) for x in args.bbox.split(",")]
            if len(coords) != 6:
                raise ValueError("--bbox requires 6 comma-separated integers: x1,y1,z1,x2,y2,z2")
            res = imp.import_world_save(
                world_dir=src,
                asset_id=args.asset_id,
                bbox=(coords[0], coords[1], coords[2], coords[3], coords[4], coords[5]),
                mood=args.mood,
                build_blend=not args.no_blend,
                commercial_use=args.commercial,
            )
        else:
            res = imp.import_obj_region(
                source_obj=src,
                asset_id=args.asset_id,
                mood=args.mood,
                build_blend=not args.no_blend,
                commercial_use=args.commercial,
            )
        _emit(asdict(res), args.as_json)
        return 0

    if args.group == "forge":
        if args.action == "character":
            forge = NPRCharacterForge(project_root=PROJECT_ROOT)
            res = forge.forge_character(
                asset_id=args.asset_id,
                mode=args.mode,
                archetype=args.archetype,
                glb_path=Path(args.glb_path) if args.glb_path else None,
                concept_image=Path(args.concept_image) if args.concept_image else None,
                parts_dir=Path(args.parts_dir) if args.parts_dir else None,
                faces_dir=Path(args.faces_dir) if args.faces_dir else None,
                height_m=args.height_m,
                outline_thickness=args.outline_thickness,
                commercial_use=args.commercial,
            )
            _emit(asdict(res), args.as_json)
            return 0
        if args.action == "stage-25d":
            builder = Multiplane25DStageBuilder(project_root=PROJECT_ROOT)
            layers_data = json.loads(Path(args.layers_json).read_text(encoding="utf-8")) if args.layers_json else None
            res = builder.build_stage(
                asset_id=args.asset_id,
                bg_image_path=Path(args.bg_image) if args.bg_image else None,
                layers=layers_data,
                focal_length_mm=args.focal_mm,
                stage_width_m=args.stage_width_m,
                commercial_use=args.commercial,
            )
            _emit(asdict(res), args.as_json)
            return 0
        if args.action == "prop-card":
            builder = Multiplane25DStageBuilder(project_root=PROJECT_ROOT)
            res = builder.build_npr_prop_card(
                asset_id=args.asset_id,
                image_path=Path(args.image),
                width_m=args.width_m,
                commercial_use=args.commercial,
            )
            _emit(asdict(res), args.as_json)
            return 0

        if args.action == "vrm-character":
            from backend.rig_factory.vrm_anime_importer import forge_vrm_anime_character

            res = forge_vrm_anime_character(
                asset_id=args.asset_id,
                source_path=Path(args.source),
                target_height_m=args.height_m,
                project_root=PROJECT_ROOT,
            )
            _emit(res, args.as_json)
            return 0

        if args.action == "anime-scene":
            from backend.world.anime_3d_scene_builder import (
                build_anime_katana_prop,
                build_anime_shrine_forest_scene,
            )

            env_m = build_anime_shrine_forest_scene(asset_id=args.asset_id, project_root=PROJECT_ROOT)
            kat_m = build_anime_katana_prop(asset_id=args.katana_id, project_root=PROJECT_ROOT)
            _emit({"environment": env_m, "katana": kat_m}, args.as_json)
            return 0

    if args.group == "ark" and args.action == "models":
        from backend.config import load_config
        from backend.render_cloud.volcengine_ark_i2v import VolcengineArkMediaClient

        cfg = load_config(root=PROJECT_ROOT)
        client = VolcengineArkMediaClient(api_key=cfg.audio_v2.volcengine_ark_api_key)
        _emit({"models": client.list_media_models()}, args.as_json)
        return 0

    if args.group == "moho":
        from backend.config import load_config
        from backend.moho import (
            forge_moho_character_from_parts,
            forge_moho_prop,
            forge_moho_stage,
            import_moho_character_rig,
            inspect_moho_file,
            resolve_moho_executable,
        )

        cfg = load_config(root=PROJECT_ROOT)
        if args.action == "status":
            m_exe = resolve_moho_executable(cfg.moho.executable, PROJECT_ROOT)
            reg_dir = PROJECT_ROOT / "assets" / "registry"
            moho_assets = []
            for mp in sorted(reg_dir.glob("*.manifest.json")):
                try:
                    d = json.loads(mp.read_text(encoding="utf-8"))
                    if d.get("format") == "moho":
                        moho_assets.append({"asset_id": d["asset_id"], "type": d["type"], "uri": d["uri"]})
                except Exception:
                    continue
            _emit(
                {
                    "moho_installed": m_exe is not None,
                    "moho_executable": str(m_exe) if m_exe else None,
                    "registered_moho_assets": moho_assets,
                },
                args.as_json,
            )
            return 0
        if args.action == "inspect":
            _emit(inspect_moho_file(Path(args.moho_path)), args.as_json)
            return 0
        if args.action == "forge-rig":
            if args.source_moho:
                res = import_moho_character_rig(
                    asset_id=args.asset_id,
                    source_moho=Path(args.source_moho),
                    project_root=PROJECT_ROOT,
                    archetype=args.archetype,
                )
            elif args.parts_dir:
                res = forge_moho_character_from_parts(
                    asset_id=args.asset_id,
                    parts_dir=Path(args.parts_dir),
                    project_root=PROJECT_ROOT,
                    archetype=args.archetype,
                    enable_tail_dynamics=args.tail_dynamics,
                )
            else:
                raise ValueError("Provide either --parts-dir or --source-moho for `moho forge-rig`")
            _emit(res, args.as_json)
            return 0
        if args.action == "forge-stage":
            res = forge_moho_stage(
                asset_id=args.asset_id,
                bg_image=Path(args.bg_image),
                project_root=PROJECT_ROOT,
            )
            _emit(res, args.as_json)
            return 0
        if args.action == "forge-prop":
            res = forge_moho_prop(
                asset_id=args.asset_id,
                image_path=Path(args.image),
                pixel_scale=args.pixel_scale,
                project_root=PROJECT_ROOT,
            )
            _emit(res, args.as_json)
            return 0

    from backend.mcp_server import dispatch_mcp_tool, run_stdio_mcp_server

    if args.group == "mcp":
        run_stdio_mcp_server()
        return 0

    if args.group == "status":
        _emit(dispatch_mcp_tool("studio_status", {}, root=PROJECT_ROOT), args.as_json)
        return 0

    if args.group == "assets":
        _emit(
            dispatch_mcp_tool(
                "studio_search_assets",
                {"query": args.query, "asset_type": args.type, "limit": args.limit},
                root=PROJECT_ROOT,
            ),
            args.as_json,
        )
        return 0

    if args.group == "project":
        if args.action == "list":
            _emit(dispatch_mcp_tool("studio_list_projects", {}, root=PROJECT_ROOT), args.as_json)
        else:
            _emit(
                dispatch_mcp_tool(
                    "studio_sync_project",
                    {"vsdl_path": args.vsdl_path, "title": args.title},
                    root=PROJECT_ROOT,
                ),
                args.as_json,
            )
        return 0

    if args.group == "sketch":
        _emit(
            dispatch_mcp_tool(
                "studio_sketch_shot",
                {"vsdl_path": args.vsdl_path, "shot_id": args.shot, "build_dir": args.out_dir},
                root=PROJECT_ROOT,
            ),
            args.as_json,
        )
        return 0

    if args.group == "audio":
        if args.action == "preview-line":
            _emit(
                dispatch_mcp_tool(
                    "studio_preview_voice",
                    {
                        "speaker": args.speaker,
                        "emotion": args.emotion,
                        "voice_id": args.voice_id,
                        "text": args.text,
                        "force_offline": args.offline,
                    },
                    root=PROJECT_ROOT,
                ),
                args.as_json,
            )
        elif args.action == "indextts2-status":
            from backend.audio_v2.providers import IndexTTS2Provider
            from backend.config import load_config

            cfg = load_config(root=PROJECT_ROOT)
            av2 = cfg.audio_v2
            prov = IndexTTS2Provider(
                base_url=av2.indextts2_base_url,
                api_key=av2.indextts2_api_key,
                cfm_steps=av2.indextts2_cfm_steps,
                use_fp16=av2.indextts2_fp16,
                default_emo_alpha=av2.indextts2_default_emo_alpha,
                voice_map=av2.indextts2_voice_map,
                project_root=PROJECT_ROOT,
            )
            live_ok = False
            if prov.base_url:
                try:
                    import httpx

                    live_ok = httpx.get(f"{prov.base_url}/health", timeout=1.5).status_code == 200
                except Exception:
                    live_ok = False
            _emit(
                {
                    "configured": prov.is_configured,
                    "base_url": prov.base_url or None,
                    "portable_runtime_ready": prov._portable_py is not None and prov._portable_ckpt is not None,
                    "server_listening": live_ok,
                    "cfm_steps": prov.cfm_steps,
                    "fp16": prov.use_fp16,
                    "default_emo_alpha": prov.default_emo_alpha,
                    "enable_afftdn_denoise": av2.enable_afftdn_denoise,
                    "server_script": "scripts/run_indextts2_server.py",
                },
                args.as_json,
            )
            return 0
        else:
            _emit(
                dispatch_mcp_tool(
                    "studio_remaster_audio",
                    {"vsdl_path": args.vsdl_path, "build_dir": args.out_dir, "force_offline_tts": args.offline},
                    root=PROJECT_ROOT,
                ),
                args.as_json,
            )
        return 0

    if args.group == "critic":
        _emit(
            dispatch_mcp_tool(
                "studio_critic_review",
                {"vsdl_path": args.vsdl_path, "build_dir": args.out_dir},
                root=PROJECT_ROOT,
            ),
            args.as_json,
        )
        return 0

    if args.group == "cloud":
        if args.action == "colab-cli-status":
            from backend.config import load_config
            from backend.render_cloud import probe_colab_cli_status

            cfg = load_config(root=PROJECT_ROOT)
            _emit(probe_colab_cli_status(wsl_distro=cfg.render_cluster.colab_wsl_distro).to_dict(), args.as_json)
            return 0
        if args.action == "gflow-status":
            from backend.config import load_config
            from backend.render_cloud import probe_gflow_status

            cfg = load_config(root=PROJECT_ROOT)
            _emit(probe_gflow_status(cfg.render_cluster.gflow_executable).to_dict(), args.as_json)
            return 0
        act = "export" if args.action == "colab-export" else "import"
        _emit(
            dispatch_mcp_tool(
                "studio_colab_pack",
                {"action": act, "vsdl_path": args.vsdl_path, "build_dir": args.out_dir},
                root=PROJECT_ROOT,
            ),
            args.as_json,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
