---
name: squared-cinematic-director
description: >-
  Squared Media (Black Plasma Studios) narrative Minecraft cinema directing skill:
  enforces 180-degree axis continuity, shot-reverse-shot facial coverage, lens progression,
  chiaroscuro warm/cool lighting contrast, and organic handheld camera breathing.
---

# Squared Media Narrative Cinema Director Skill (`squared_cinematic`)

## 1. Visual Storytelling & Coverage Grammar
- **Never Hide the Protagonist's Eyes**: At least 50% of shots MUST frame the character from a 3/4 front or profile-front angle (`camera` positioned on the `+Y` face hemisphere relative to the character's facing vector) so 3D pupils, eye catchlights, eyebrows, and mouth lip-sync carry the emotion.
- **Strict 180-Degree Line of Action**: Maintain consistent screen direction across cuts; if the protagonist walks bottom-left to center-right in Shot 1, reverse-tracking close-ups must stay on the same side of the motion axis.
- **4-Beat Lens & Depth-of-Field Progression**:
  1. **Establishing Wide (`24–26mm`, `f/4.5`)**: Reveal environment silhouette, weather particles, ground puddle reflections, and warm/cool light contrast with the character occupying 20–30% of frame height.
  2. **Reverse-Tracking Medium Close-Up (`26–32mm`, `f/2.2`)**: Track ahead of the walking protagonist; punctuate the end of the walk with a motivated pause and an `overshoot` head/eye reaction K-frame.
  3. **Tactile Insert / Two-Shot (`27–35mm`, `f/2.0`)**: Frame BOTH the character's determined eyes/brows AND the interactive hand/prop anchor in one diagonal composition.
  4. **Low-Angle Climax Reveal (`26–28mm`, `f/2.8`, subtle `1.5°` Dutch roll)**: Shoot slightly below chest height (`Z = 1.32–1.40m`) past the character's rim-lit shoulder into the revealed interior/portal depth.

## 2. Semantic Camera Rig Infrastructure (Mandatory for Mass Generation)
- **NEVER guess blind world `[x, y, z]` camera coordinates** when `camera.rig` can express the shot semantically:
  - `preset: establishing_dolly` (`shot_scale: LS`, `focal_length_mm: 24`, `end_focal_length_mm: 28`, `secondary_target: <env>.front_door`, `rack_focus` from foreground prop to `<actor>.head`)
  - `preset: lead_follow` (`shot_scale: MS`, `focal_length_mm: 32`, `end_focal_length_mm: 36`, phase-locked front-3/4 Steadicam that settles smoothly when the actor stops walking!)
  - `preset: ots_anchor` (`shot_scale: MCU`, `focal_length_mm: 38`, `secondary_target: <env>.door_handle`, `handheld_profile: handheld_organic` — frames both 3D eyes/brows and interactive prop!)
  - `preset: portal_reveal_ots` (`shot_scale: MS`, `focal_length_mm: 32`, `end_focal_length_mm: 28`, `secondary_target: <env>.interior_focal` — automatic Rack Focus from hero into the revealed interior!)
- Keep `axis_side: right` (or `left`) consistent across consecutive cuts to honor the 180-degree rule, and set `damping_sec: 0.32–0.45` for fluid-head physical inertia.
