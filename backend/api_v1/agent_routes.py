"""Universal Agent Discovery, Disk Hot-Sync & `/llms.txt` Routes (`agent_routes.py`).

Bridges external CLI / MCP agents (Codex, Claude Code, Antigravity, Cursor) with the Web Review Studio:
- `GET /v1/agent/manifest`: Machine-readable JSON descriptor of CLI commands, MCP tools, REST endpoints & guardrails.
- `POST /v1/agent/sync-disk`: Scans `output/projects/*/scene.vsdl.yaml` and `examples/*/scene.vsdl.yaml`, importing
  or updating any agent-created/modified films directly into `studio_v1.db` so the Web Review UI stays 100% live!
- `GET /llms.txt`: Standard plain-text LLM discovery guide served at `/v1/agent/llms.txt` (and `/llms.txt`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from backend.mcp_server import MCP_TOOLS, sync_vsdl_file_to_studio_db


def register_agent_routes(
    router: APIRouter,
    root: Path,
    store: Any,
) -> None:
    """Mount Universal Agent Hub & Disk-Sync endpoints onto `/v1`."""

    @router.get("/agent/manifest")
    def get_agent_manifest() -> Dict[str, Any]:
        return {
            "studio": "MC-AutoStudio / Voxel Studio PRO",
            "version": "2.0.0",
            "agent_native": True,
            "supported_agents": ["OpenAI Codex", "Claude Code", "Google Antigravity", "Cursor", "Windsurf", "Any MCP Client"],
            "entry_docs": ["AGENTS.md", "CLAUDE.md", ".mcp.json", ".agents/skills/mc-autostudio-operator/SKILL.md"],
            "cli_entrypoint": "python studio.py --json <command>",
            "mcp_stdio_command": "python studio.py mcp",
            "web_studio_role": {
                "review": "Spatial Infinite Canvas, Laper Continuity Table & Synchronized Master Monitor",
                "assets": "SHA-256 3D Asset Registry, Minecraft/Skin/BVH Importers & Doubao-Seed-TTS-3.0 Voice Bank",
                "settings": "LLM, Audio v2, Multi-Channel Cloud Render & Local .env Secret Management",
            },
            "mcp_tools": [
                {"name": t["name"], "description": t["description"]}
                for t in MCP_TOOLS
            ],
            "cli_examples": [
                "python studio.py --json status",
                "python studio.py --json assets -t character",
                "python studio.py --json compile examples/legend-of-herobrine-90s/scene.vsdl.yaml -o output/projects/legend_of_herobrine_90s",
                "python studio.py --json sketch examples/legend-of-herobrine-90s/scene.vsdl.yaml --shot shot_005_unnatural_tunnel",
                "python studio.py --json audio remaster examples/legend-of-herobrine-90s/scene.vsdl.yaml -o output/projects/legend_of_herobrine_90s",
                "python studio.py --json project sync examples/legend-of-herobrine-90s/scene.vsdl.yaml",
            ],
        }

    @router.post("/agent/sync-disk")
    def sync_agent_projects_from_disk() -> Dict[str, Any]:
        """Scan `output/projects/*/scene.vsdl.yaml` & `examples/*/scene.vsdl.yaml` to sync external CLI/MCP agent work!"""
        synced: List[Dict[str, Any]] = []
        errors: List[str] = []

        candidates: List[Path] = []
        proj_root = root / "output" / "projects"
        if proj_root.is_dir():
            candidates.extend(sorted(proj_root.glob("*/scene.vsdl.yaml")))
        ex_root = root / "examples"
        if ex_root.is_dir():
            candidates.extend(sorted(ex_root.glob("*/scene.vsdl.yaml")))

        seen_pids: set[str] = set()
        for vp in candidates:
            try:
                # Prefer `output/projects/<id>/scene.vsdl.yaml` first if both exist
                info = sync_vsdl_file_to_studio_db(vp, root=root)
                if info["project_id"] not in seen_pids:
                    seen_pids.add(info["project_id"])
                    synced.append(info)
            except Exception as exc:
                errors.append(f"{vp.relative_to(root).as_posix()}: {str(exc)[:140]}")

        store.log_audit(None, "AGENT_DISK_SYNC", {"synced_count": len(synced)})
        return {
            "status": "SYNCED",
            "synced_count": len(synced),
            "projects": synced,
            "skipped_errors": errors,
        }

    @router.get("/agent/llms.txt", response_class=PlainTextResponse)
    def get_llms_txt() -> str:
        agents_md = root / "AGENTS.md"
        if agents_md.is_file():
            return agents_md.read_text(encoding="utf-8")
        return "# MC-AutoStudio\nRun `python studio.py --json status` or connect MCP via `.mcp.json`.\n"
