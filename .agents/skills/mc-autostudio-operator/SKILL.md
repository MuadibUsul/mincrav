---
name: mc-autostudio-operator
description: Universal standardized workflow for operating MC-AutoStudio across Claude Code, OpenAI Codex, Google Antigravity, and Cursor via `python studio.py --json` or MCP tools.
---

# MC-AutoStudio Universal Operator Skill

Use this skill whenever creating, editing, previewing, dubbing, or rendering 3D Voxel / NPR animated films in this repository.

## Standard 6-Step Production Loop
1. **Discover Assets**: Run `python studio.py --json assets` (or MCP `studio_search_assets`) to obtain exact `asset://...` URIs, character `rig_profile`, semantic `anchors`, and `motion_clips`.
2. **Author / Edit VSDL**: Write or update `scene.vsdl.yaml` (`schema_version: "0.2.0"`). Keep co-actors `>= 1.15m` apart unless dueling, and use `>= 38mm` focal length on close-ups (`< 2.35m`).
3. **Compile & Check Physics**: Run `python studio.py --json compile <vsdl> -o <build_dir>` (or MCP `studio_compile_vsdl`) to verify 0 errors and inspect `cache_forecast`.
4. **Visual & Audio Spot-Check**:
   - Render keyframe PNGs in `<1s`: `python studio.py --json sketch <vsdl> --shot <shot_id>` and view the PNG to verify framing and zero clipping.
   - Audition `Doubao-Seed-TTS-3.0` lines: `python studio.py --json audio preview-line --speaker "..." --emotion "..." --text "..."` and inspect the WAV.
5. **Render or Colab Offload**:
   - Local / Hybrid / Serverless: `python studio.py --json build <vsdl> -o <build_dir>`
   - Audio-only `<4s` remaster: `python studio.py --json audio remaster <vsdl> -o <build_dir>`
   - Google One Colab L4 offload: `python studio.py --json cloud colab-export <vsdl> -o <build_dir>`
6. **QA & Web Review Sync**:
   - Run `python studio.py --json critic <vsdl> -o <build_dir>`
   - Run `python studio.py --json project sync <vsdl>` so the human director can review on `http://127.0.0.1:8000`.
