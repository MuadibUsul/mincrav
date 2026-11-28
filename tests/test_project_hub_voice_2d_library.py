"""Integration Test Suite for Multi-Project Hub, Character Voice Binding, 2D/2.5D Integration & Universal Library."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.audio_v2.voice_bank import CharacterVoiceBank
from backend.config import PROJECT_ROOT
from backend.main import app
from backend.mcp_server import handle_jsonrpc_message


def test_1_multi_project_hub_3d_and_2d_lifecycle() -> None:
    """Verify disk sync discovers both 3D Voxel & 2D/2.5D NPR projects, and clone/rename/archive/delete work."""
    client = TestClient(app)

    r_sync = client.post("/v1/agent/sync-disk")
    assert r_sync.status_code == 200

    r_hub = client.get("/v1/projects-hub")
    assert r_hub.status_code == 200
    hub = r_hub.json()
    assert hub["count"] >= 2
    by_id = {p["project_id"]: p for p in hub["items"]}

    assert "legend_of_herobrine_90s" in by_id
    assert by_id["legend_of_herobrine_90s"]["pipeline_style"] == "3d_voxel"

    if "ghibli_boss_cat_demo" in by_id:
        assert by_id["ghibli_boss_cat_demo"]["pipeline_style"] == "2d_npr"

    # Test duplicate -> rename -> archive -> delete lifecycle
    src_id = "ghibli_boss_cat_demo" if "ghibli_boss_cat_demo" in by_id else "legend_of_herobrine_90s"
    r_dup = client.post(
        f"/v1/projects/{src_id}/duplicate",
        json={"new_title": "Automated Test Clone", "new_project_id": "test_hub_clone_tmp"},
    )
    if r_dup.status_code != 200:
        client.delete("/v1/projects/test_hub_clone_tmp")
        r_dup = client.post(
            f"/v1/projects/{src_id}/duplicate",
            json={"new_title": "Automated Test Clone", "new_project_id": "test_hub_clone_tmp"},
        )
    assert r_dup.status_code == 200
    assert r_dup.json()["project_id"] == "test_hub_clone_tmp"

    r_meta = client.patch(
        "/v1/projects/test_hub_clone_tmp/meta",
        json={"title": "Renamed Clone 2D", "archived": True, "tags": ["2d", "branch"]},
    )
    assert r_meta.status_code == 200
    assert r_meta.json()["title"] == "Renamed Clone 2D"
    assert r_meta.json()["archived"] is True

    r_del = client.delete("/v1/projects/test_hub_clone_tmp")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "DELETED"


def test_2_character_voice_casting_and_voice_bank_resolution() -> None:
    """Verify binding a character speaker persists and resolves inside `CharacterVoiceBank`."""
    client = TestClient(app)

    r_board = client.get("/v1/voice-casting")
    assert r_board.status_code == 200
    board = r_board.json()
    assert len(board["official_voices"]) >= 4
    char_ids = {c["asset_id"] for c in board["character_assets"]}
    assert "steve_miner_v2" in char_ids or "boy_explorer_001" in char_ids

    r_bind = client.put(
        "/v1/voice-casting/bind",
        json={
            "character_key": "测试橘猫角色",
            "target_voice": "zh_male_m191_uranus_bigtts",
            "default_emotion": "angry",
            "character_asset_id": "boss_orange_cat",
        },
    )
    assert r_bind.status_code == 200
    assert r_bind.json()["status"] == "BOUND"

    vb = CharacterVoiceBank(PROJECT_ROOT)
    resolved = vb.resolve_v3_reference("shonen_protagonist", speaker_name="测试橘猫角色")
    assert resolved.mode == "speaker"
    assert resolved.voice_label == "zh_male_m191_uranus_bigtts"

    r_unbind = client.delete("/v1/voice-casting/bind/测试橘猫角色")
    assert r_unbind.status_code == 200
    assert r_unbind.json()["status"] == "REMOVED"


def test_3_universal_audio_and_2d_source_art_library_and_mcp() -> None:
    """Verify universal BGM/SFX/Voice library streaming, 2D source_art gallery, and new MCP tools."""
    client = TestClient(app)

    r_aud = client.get("/v1/library/audio")
    assert r_aud.status_code == 200
    aud = r_aud.json()
    assert aud["count"] >= 30
    assert aud["counts"]["bgm"] >= 5
    assert aud["counts"]["sfx"] >= 20

    first_stream = aud["items"][0]["stream_url"]
    r_stream = client.get(first_stream)
    assert r_stream.status_code == 200
    assert len(r_stream.content) > 256

    r_art = client.get("/v1/library/source-art")
    assert r_art.status_code == 200
    art = r_art.json()
    if art["count"] > 0:
        img_item = next((x for x in art["items"] if x["preview_url"]), None)
        if img_item:
            r_prev = client.get(img_item["preview_url"])
            assert r_prev.status_code == 200

    # Verify new MCP tools `studio_manage_projects` and `studio_bind_character_voice`
    mcp_proj = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "studio_manage_projects", "arguments": {"action": "list"}}},
        root=PROJECT_ROOT,
    )
    assert mcp_proj is not None and mcp_proj["result"]["isError"] is False
    proj_payload = json.loads(mcp_proj["result"]["content"][0]["text"])
    assert len(proj_payload["projects"]) >= 2

    mcp_voice = handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "studio_bind_character_voice", "arguments": {"action": "list"}}},
        root=PROJECT_ROOT,
    )
    assert mcp_voice is not None and mcp_voice["result"]["isError"] is False
