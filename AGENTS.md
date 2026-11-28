# AGENTS.md — MC-AutoStudio Universal AI Agent Contract

This repository (`MC-AutoStudio / Voxel Studio PRO`) is **100% Agent-Native**. Whether you are **OpenAI Codex**, **Claude Code**, **Google Antigravity**, **Cursor**, or a custom MCP/HTTP agent, use the exact same standardized protocol below—zero reverse-engineering required.

---

## 1. Division of Responsibilities (Agent vs. Web Studio)
- **AI Agents (CLI / MCP)**: Author & edit `scene.vsdl.yaml` screenplays, query 3D assets/motions, render `<1s` single-frame storyboard sketches to visually verify framing, synthesize `Doubao-Seed-TTS-3.0` dialogue, trigger incremental DAG renders (Local / Remote Cloud / RunPod / Modal / Google Colab), and run 6D Visual Critic QA.
- **Human Web Studio (`http://127.0.0.1:8000`)**: Used primarily for **Visual Film & Spatial Canvas Review (审片)**, **Asset & Voice Bank Management (资产管理)**, and **API/Cloud Configuration (全局设置)**.
- **Always Sync After Edits**: After creating or modifying a VSDL file or rendering a film, run `python studio.py --json project sync <path/to/scene.vsdl.yaml>` so the Web Studio immediately reflects your work!

---

## 2. Two Standardized Interfaces (Identical Semantics)

### Option A: Universal JSON CLI (`python studio.py --json ...`)
```bash
# 1. Inspect runtime readiness, Doubao-Seed-TTS-3.0 voice bank & cloud channels
python studio.py --json status

# 2. Search valid 3D characters, environments, props & motion clips (NEVER guess URIs!)
python studio.py --json assets -t character -q v2
python studio.py --json assets -t environment

# 3. Validate & compile VSDL (checks 3D world physics, swept-capsule separation & cache forecast)
python studio.py --json compile examples/legend-of-herobrine-90s/scene.vsdl.yaml -o output/projects/legend_of_herobrine_90s

# 4. Render a fast (<1s) single-frame 3D PNG to visually inspect camera framing & props
python studio.py --json sketch examples/legend-of-herobrine-90s/scene.vsdl.yaml --shot shot_005_unnatural_tunnel

# 5. Audition a line on Doubao-Seed-TTS-3.0 (`seed-tts-3.0`) or remaster full film audio in <4s
python studio.py --json audio preview-line --speaker "史蒂夫" --emotion climax --text "我们也绝不会向恐惧低头！"
python studio.py --json audio remaster examples/legend-of-herobrine-90s/scene.vsdl.yaml -o output/projects/legend_of_herobrine_90s

# 6. Incremental DAG render (only CACHE_MISS shots re-render!) & sync to Web Studio
python studio.py --json build examples/legend-of-herobrine-90s/scene.vsdl.yaml -o output/projects/legend_of_herobrine_90s
python studio.py --json project sync examples/legend-of-herobrine-90s/scene.vsdl.yaml

# 7. Run 6D Visual Critic & 3D interpenetration QA
python studio.py --json critic examples/legend-of-herobrine-90s/scene.vsdl.yaml -o output/projects/legend_of_herobrine_90s

# 8. Export/Import Google Colab L4 GPU Compute-Unit Pack (auto-syncs with Google Drive Desktop)
python studio.py --json cloud colab-export examples/legend-of-herobrine-90s/scene.vsdl.yaml -o output/projects/legend_of_herobrine_90s
python studio.py --json cloud colab-import examples/legend-of-herobrine-90s/scene.vsdl.yaml -o output/projects/legend_of_herobrine_90s
```

### Option B: Model Context Protocol (`.mcp.json` -> `python studio.py mcp`)
Root `.mcp.json` automatically exposes 14 typed MCP tools over JSON-RPC 2.0 stdio (covering both **3D Voxel Cinema** and **2D / 2.5D Cel & Multiplane Animation**):
`studio_status`, `studio_search_assets`, `studio_list_projects`, `studio_manage_projects`, `studio_sync_project`, `studio_compile_vsdl`, `studio_sketch_shot`, `studio_preview_voice`, `studio_bind_character_voice`, `studio_remaster_audio`, `studio_forge_2d_asset`, `studio_build_film`, `studio_critic_review`, `studio_colab_pack`.

---

## 3. Hard Architectural Guardrails (Must Follow)
1. **Portable Runtimes Only**: Always use `./runtime/blender/blender.exe` (Blender 5.3) and `./runtime/ffmpeg/ffmpeg.exe` via `AppConfig`—never rely on global `PATH`.
2. **Blender 5.3 Pure-Stdlib Isolation**: Every module imported by `backend/ber/executor.py` MUST use pure Python stdlib + `bpy / bmesh / mathutils` ONLY (no `numpy`, `scipy`, `pydantic`, or `httpx` inside `executor.py` imports).
3. **Secret Hygiene**: API keys (`VOLCENGINE_ACCESS_TOKEN`, `ELEVENLABS_API_KEY`, `OPENAI_API_KEY`, `RUNPOD_API_KEY`, `MODAL_AUTH_TOKEN`) MUST stay strictly in gitignored `.env`—never write raw keys into `config.json` or tracked files.
4. **Coordinate System**: Z-up, `+Y` character forward (`yaw_deg: 0` faces `+Y`, `yaw_deg: 180` faces `-Y`), units in meters (`1.80m` humanoid height). Close character shots (`< 2.35m`) should use `>= 38mm` portrait focal lengths to avoid wide-angle distortion.

## 4. Specialized Domain Skills
Read `.agents/skills/` when directing choreography or cinema shots:
- `.agents/skills/mc-autostudio-operator/SKILL.md` (End-to-end production workflow)
- `.agents/skills/squared-cinematic-director/SKILL.md` (180° axis, OTS dialogue, chiaroscuro lighting)
- `.agents/skills/action-fight-director/SKILL.md` (Hit-stop, whip-pans, combat causality)
- `.agents/skills/suspense-thriller-director/SKILL.md` (Dolly-zoom contrazoom, negative space)
- `.agents/skills/voxel-kframe-animator/SKILL.md` (Disney 12 principles bone keyframes)
