"""Verification Suite for Universal Cross-Agent Protocol & Stitch × Laper Studio PRO (`test_agent_and_studio_pro.py`).

Tests:
1. Universal root CLI (`python studio.py --json status`, `python studio.py --json assets -t character`).
2. Standard JSON-RPC 2.0 MCP Server (`initialize`, `tools/list` with 11 tools, `tools/call` for `studio_status`,
   `studio_search_assets`, and `studio_compile_vsdl`).
3. FastAPI Agent Hub & Review Studio APIs (`/v1/agent/manifest`, `/v1/agent/sync-disk`, `/llms.txt`,
   and enriched `/v1/projects/legend_of_herobrine_90s/canvas` SMPTE `timecode` + 180-deg `continuity`).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import PROJECT_ROOT
from backend.main import app
from backend.mcp_server import MCP_TOOLS, handle_jsonrpc_message


def test_1_studio_cli_json_protocol() -> None:
    """Any agent (Codex / Claude / Antigravity) can invoke `python studio.py --json ...` and parse pure JSON."""
    proc_status = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "studio.py"), "--json", "status"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    status_data = json.loads(proc_status.stdout)
    assert status_data["status"] == "ready"
    assert status_data["runtimes"]["blender"] is True
    assert status_data["runtimes"]["ffmpeg"] is True
    assert status_data["audio_v2"]["volcengine_model"] == "seed-tts-3.0"
    assert status_data["registry_counts"]["total_assets"] >= 65

    proc_assets = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "studio.py"), "--json", "assets", "-t", "character"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assets_data = json.loads(proc_assets.stdout)
    assert assets_data["count"] >= 5
    uris = {item["uri"] for item in assets_data["items"]}
    assert any("steve_miner_v2" in u or "boy_explorer_001" in u for u in uris)


def test_2_mcp_jsonrpc_stdio_protocol() -> None:
    """MCP JSON-RPC 2.0 server supports `initialize`, `tools/list`, and `tools/call` without external SDK lock-in."""
    init_resp = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        root=PROJECT_ROOT,
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "mc-autostudio-mcp"

    # Notification returns None per JSON-RPC 2.0 spec
    notif_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}, root=PROJECT_ROOT)
    assert notif_resp is None

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, root=PROJECT_ROOT)
    assert list_resp is not None
    tools = list_resp["result"]["tools"]
    assert len(tools) == len(MCP_TOOLS) >= 14
    tool_names = {t["name"] for t in tools}
    assert {
        "studio_status",
        "studio_search_assets",
        "studio_sync_project",
        "studio_compile_vsdl",
        "studio_sketch_shot",
        "studio_preview_voice",
        "studio_remaster_audio",
        "studio_colab_pack",
    }.issubset(tool_names)

    call_status = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "studio_status", "arguments": {}}},
        root=PROJECT_ROOT,
    )
    assert call_status is not None
    assert call_status["result"]["isError"] is False
    parsed_status = json.loads(call_status["result"]["content"][0]["text"])
    assert parsed_status["status"] == "ready"
    assert parsed_status["audio_v2"]["volcengine_model"] == "seed-tts-3.0"

    call_compile = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "studio_compile_vsdl",
                "arguments": {"vsdl_path": "examples/legend-of-herobrine-90s/scene.vsdl.yaml"},
            },
        },
        root=PROJECT_ROOT,
    )
    assert call_compile is not None
    assert call_compile["result"]["isError"] is False
    parsed_comp = json.loads(call_compile["result"]["content"][0]["text"])
    assert parsed_comp["status"] == "COMPILED"
    assert parsed_comp["shots"] == 16


def test_3_agent_hub_and_spatial_review_routes() -> None:
    """Verify `/v1/agent/manifest`, `/v1/agent/sync-disk`, `/llms.txt`, and enriched Spatial Canvas metadata."""
    assert (PROJECT_ROOT / ".mcp.json").is_file()
    assert (PROJECT_ROOT / "AGENTS.md").is_file()
    assert (PROJECT_ROOT / "CLAUDE.md").is_file()

    client = TestClient(app)

    r_llms = client.get("/llms.txt")
    assert r_llms.status_code == 200
    assert "studio.py" in r_llms.text

    r_man = client.get("/v1/agent/manifest")
    assert r_man.status_code == 200
    man = r_man.json()
    assert man["agent_native"] is True
    assert "OpenAI Codex" in man["supported_agents"]
    assert "Claude Code" in man["supported_agents"]
    assert len(man["mcp_tools"]) >= 14

    r_sync = client.post("/v1/agent/sync-disk")
    assert r_sync.status_code == 200
    sync_payload = r_sync.json()
    assert sync_payload["status"] == "SYNCED"
    assert sync_payload["synced_count"] >= 1
    synced_ids = {p["project_id"] for p in sync_payload["projects"]}
    assert "legend_of_herobrine_90s" in synced_ids

    r_canvas = client.get("/v1/projects/legend_of_herobrine_90s/canvas")
    assert r_canvas.status_code == 200
    graph = r_canvas.json()
    shot_nodes = [n for n in graph["nodes"] if n["kind"] == "shot"]
    assert len(shot_nodes) == 16
    first_shot = shot_nodes[0]
    assert "timecode" in first_shot and ":" in first_shot["timecode"]
    assert "continuity" in first_shot and "status" in first_shot["continuity"]
