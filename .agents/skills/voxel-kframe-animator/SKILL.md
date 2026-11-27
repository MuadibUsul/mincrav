---
name: voxel-kframe-animator
description: >-
  Disney 12-Principles K-Frame animation guide for `voxel_humanoid_v1` rigs:
  pose-to-pose blocking, anticipation wind-ups, spring overshoot & settle,
  spine-to-head overlapping follow-through, and facial micro-expressions.
---

# Voxel K-Frame Animator Skill (`voxel_humanoid_v1`)

## 1. Exact Bone Coordinate Laws (`XYZ` Euler)
- **Spine & Head (`pelvis`, `torso`, `neck`, `head`)**:
  - `X` (`rot_deg[0]`): Pitch (`-deg` = lean/nod forward, `+deg` = arch back/look up).
  - `Y` (`rot_deg[1]`): Yaw (`+deg` = turn left `-X`, `-deg` = turn right `+X`).
  - `Z` (`rot_deg[2]`): Roll (inquisitive sideways head cock).
- **Arms & Legs (`arm_l/r`, `forearm_l/r`, `leg_l/r`, `shin_l/r`)**:
  - `X` (`rot_deg[0]`): `+deg` swings arm/elbow/thigh forward (`+Y`); `-deg` bends knee backward (`-Y`).
  - `Z` (`rot_deg[2]`): `+deg` abducts `arm_l` outward (`-X`), `-deg` abducts `arm_r` outward (`+X`).
- **3D Facial Rig (`brow_l`, `brow_r`, `eye_l`, `eye_r`, `mouth`)**:
  - `loc[0]` (`±0.018m`): Pupil horizontal gaze shift; `loc[2]` (`±0.016m`): Brow raise/lower.
  - `rot_deg[1]` (`±14°`): Angry/determined V-furrow vs worried arch.

## 2. Disney 12-Principles K-Frame Rules
1. **Anticipation (`interp: anticipation`)**: 4–6 frames before any reach, push, or turn, key a 15% counter-movement (e.g., torso leans back `+4°` before lunging `-12°` into the door).
2. **Overshoot & Settle (`interp: overshoot`)**: Fast head turns and arm reaches overshoot their target pose by 10–16% for 4 frames, then settle smoothly into the hold pose.
3. **Overlapping Action (`overlap_frames: 2..4`)**: Never hit keyframes simultaneously across the chain—`pelvis` leads at `t`, `torso` at `t+2f`, `head` at `t+4f`, `forearm` at `t+3f`.
4. **Never Freeze (`breathing_intensity > 0`)**: Maintain subtle chest breathing, blink cadence every 45–70 frames, and 2-frame eye saccades during holds.
