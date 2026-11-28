# CLAUDE.md — Claude Code Integration Guide

Please read **[AGENTS.md](./AGENTS.md)** first—it defines the single canonical CLI (`python studio.py --json ...`) and MCP (`.mcp.json`) contract shared identically across Claude Code, OpenAI Codex, and Google Antigravity.

## Quick Start for Claude Code
1. **MCP Tools**: `.mcp.json` in the repo root automatically registers the `mc-autostudio` stdio MCP server (`studio_status`, `studio_search_assets`, `studio_compile_vsdl`, `studio_sketch_shot`, `studio_preview_voice`, `studio_remaster_audio`, `studio_build_film`, `studio_critic_review`, `studio_colab_pack`, `studio_sync_project`).
2. **CLI Fallback**: Every MCP tool has a 1:1 `--json` CLI command via `python studio.py --json <command>`.
3. **Web Studio Hand-Off**: The web UI (`python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`) is designed for human **Film/Storyboard Review**, **Asset Management**, and **Settings**. Always run `python studio.py --json project sync <vsdl_path>` after modifying VSDL or rendering so the user sees live updates in the browser.
4. **Tests**: Run `pytest tests/test_multi_channel_render_cloud.py tests/test_audio_v2_dual_master.py tests/test_anime_audio_and_world_physics.py -q`.
