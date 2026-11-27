# VSDL (Voxel Scene Description Language) v0.1.0 Specification

- **Schema File**: `schemas/vsdl-0.1.schema.json`
- **Asset Manifest Schema**: `schemas/asset-manifest.schema.json`
- **Coordinate System**: Right-handed `Z-up`, `+Y forward`, unit `meter` (`1 voxel block = 1.0m`; humanoid height `1.80m = 32 voxel px`).
- **Time Base**: Integer frames `[start, end)` half-open intervals at `fps=24` (`1..1440` frames max = `60s`).

## Diagnostic & Error Codes
| Code | Layer | Meaning |
| :--- | :--- | :--- |
| `E_ASSET_NOT_FOUND` | Compiler | Versioned `asset://` URI missing from `assets/registry/` |
| `E_ASSET_FILE_MISSING` | Compiler | Registered binary file missing on disk |
| `E_ASSET_HASH_MISMATCH` | Compiler | On-disk SHA-256 differs from locked `content_sha256` |
| `E_RIG_PROFILE_MISMATCH` | Compiler | Character `rig_profile` does not match asset manifest |
| `E_LICENSE_NON_COMMERCIAL` | Compiler | Non-commercial asset used when `require_commercial_safe=True` |
| `E_ACTOR_CONTINUITY_BROKEN` | Compiler | Same `instance_id` switches character asset across shots |
| `E_UNSUPPORTED_MOTION_CLIP` | Compiler | Action `clip` not in 30-clip `assets/motions/catalog.json` |
| `E_ANCHOR_NOT_FOUND` | Compiler | `target_anchor` missing on target asset manifest |
| `E_MISSING_REQUIRED_ANCHOR` | Compiler | Interactive clip (`reach`, `open_door`, `pick_up`, etc.) missing `target_anchor` |
| `E_EVENT_TARGET_UNKNOWN` | Compiler | Event target anchor cannot be resolved |
| `W_INTERACTION_REACH_DISTANCE` | Compiler | Actor XY distance to `target_anchor` exceeds `2.5m` |
