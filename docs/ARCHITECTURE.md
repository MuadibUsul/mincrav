# AI-Native Voxel Animation Studio — Architecture & Specification

## 1. Core Architectural Separation (ADR-005 / ADR-006 / ADR-007 / ADR-010)

```mermaid
flowchart TD
    Brief["Creative Brief (Natural Language)"] --> Agents["7 Structured Agents (backend/agents/)"]
    Agents -->|"Capability Whitelist + Bounded <=2 Repair"| VSDL["VSDL 0.1.0 YAML/JSON (backend/vsdl/models.py)"]
    VSDL --> Compiler["Deterministic Scene Compiler (backend/compiler/scene_compiler.py)"]
    Registry["SHA-256 Asset Registry (65 Assets + 30 Motions)"] --> Compiler
    Compiler --> IR["Timeline IR + Dependency DAG + ShotBuildManifests"]
    IR --> Worker["BER Host Worker & Shot Cache (backend/ber/worker.py)"]
    Worker -->|"CACHE_HIT -> 0.0s skip"| Mux["FFmpeg Audio/Subtitle/MP4 Compositor"]
    Worker -->|"CACHE_MISS / RESUMED"| Blender["Isolated Headless Blender 5.3.0 (backend/ber/executor.py)"]
    Blender -->|"shots/*.blend + frames/shot_*/frame_XXXX.png"| Mux
    Mux --> QA["Deterministic Technical QA + Provenance Bundle (.zip)"]
```

## 2. Module Map
- `backend/vsdl/` — Pydantic v2 VSDL `0.1.0` & `AssetManifestModel` + JSON Schema exporter (`schemas/`).
- `backend/compiler/` — Deterministic compiler, `1e-4` quantized `shot_hash`, foot-lock cadence solver, and DAG invalidation closure.
- `backend/ber/` — Isolated headless Blender 5.3.0 Manifest executor (Slotted Actions NLA, 30 motion clips, `.blend`/`.obj` sandboxed loader) & resumable worker.
- `backend/world/` — `NativeVoxelGenerator` (Hidden-Face Culling + 2D Greedy Meshing) & `MinecraftWorldImporter` (Y-up to Z-up normalization + MTL path sanitization).
- `backend/agents/` — `LLMProviderAdapter` + 7 Agents (`director`, `screenwriter`, `storyboard`, `world`, `animation`, `cinematography`, `qa`), `CapabilityWhitelist`, `<=2` round auto-repair, and `OfflineTextToMotionPipeline`.
- `backend/workflow/` — SQLite `StudioRepository` & `WorkflowState` state machine with idempotency keys.
- `backend/api_v1/` — FastAPI `/v1/*` Control Plane REST API + `frontend/studio_v1.js` Web Studio Workbench.
- `backend/security/` — `SecurityAndLicenseAuditor` enforcing `./assets/` confinement, SHA-256 immutability, ADR-010 static checks, and `CC0-1.0` commercial safety.
- `backend/cli/vas.py` — `CLI-Anything`-inspired `--json` stateful Agent CLI with persistent `undo/redo`.
