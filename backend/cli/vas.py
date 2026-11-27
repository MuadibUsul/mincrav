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
from backend.vsdl.models import VSDLDocument, export_json_schemas, load_vsdl_file
from backend.world.minecraft_importer import MinecraftWorldImporter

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

    return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
