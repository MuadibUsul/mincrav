---
name: action-fight-director
description: >-
  High-energy Black Plasma / Squared Media action choreography directing skill:
  whip-pan and fast-push camera K-frames, dynamic Dutch tilt angles, anticipation wind-ups,
  and stepped hit-stop to spline burst timing.
---

# Voxel Action & Dynamic Impact Director Skill (`action_choreography`)

## 1. Dynamic Framing & Lens Energy
- **Wide Close-Ups (`20–24mm` close to subject)**: Exaggerate perspective depth when limbs reach, swing, or push heavy doors/weapons.
- **Motivated Dutch Roll (`roll_deg: -5.5°` to `+6.0°`)**: Tilt the horizon on sudden turns, threat awareness, and climax impacts, settling back toward `0°` during resolution.
- **3-Stage Whip Push Camera K-Frames**:
  - `f = 0..40%`: Slow creeping drift (`ease_in`).
  - `f = 40%..65%`: Rapid whip-dolly compression toward subject (`overshoot` / `ease_out`).
  - `f = 65%..100%`: High-energy handheld vibration (`handheld_sway: 0.38`).

## 2. Action Timing Laws
- Precede every major action with an explicit `anticipation` K-frame (`6–8` frames of reverse torso coil + lowered brows).
- Use `overshoot` interpolation (`overshoot_factor: 0.20`) on fast head snaps and arm strikes so blocky voxel limbs feel weighty and explosive.
