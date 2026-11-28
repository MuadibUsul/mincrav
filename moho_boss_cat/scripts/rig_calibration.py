import os
import json
import math
import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = r"e:\Codes\mincrav\moho_boss_cat"
PARTS_DIR = os.path.join(BASE_DIR, "assets", "parts")

# Character assembly layout in a 1920x1080 frame (pixels from center, +Y up like Moho!)
# 1 Moho unit = 540 px (for 1080p height where canvas spans [-1, +1] vertically)
MOHO_UNIT_PX = 540.0

# Scale factor applied uniformly to character parts so Boss Cat stands ~620 px tall in 1080p frame
CHAR_SCALE = 0.78

# Layer stack (back to front) & local joint pivot within each part image (u, v in [0..1] from top-left of PNG)
# Plus attachment point relative to Character Root (pelvis/belly base at (0, 0) in character space, +Y up, +X right)
RIG_SPEC = {
    "char_scale": CHAR_SCALE,
    "world_pos_px": (-120.0, -155.0),  # Standing on the sunlit courtyard stone/veranda foreground
    "parts": {
        "tail": {
            "pivot_uv": (0.08, 0.50),       # Left rounded base of horizontal tail
            "attach_px": (85.0, -55.0),     # Attached behind lower right hip
            "scale": 0.72,
            "base_deg": 22.0,               # Angled slightly upward behind body
            "z_order": 0,
        },
        "leg_R": {
            "pivot_uv": (0.52, 0.16),       # Upper hip cap
            "attach_px": (-68.0, -95.0),    # Viewer-left hip
            "scale": 0.74,
            "base_deg": 0.0,
            "z_order": 1,
        },
        "leg_L": {
            "pivot_uv": (0.48, 0.16),       # Upper hip cap
            "attach_px": (68.0, -95.0),     # Viewer-right hip
            "scale": 0.74,
            "base_deg": 0.0,
            "z_order": 2,
        },
        "arm_R": {
            "pivot_uv": (0.68, 0.16),       # Viewer-left shoulder (open claws arm!)
            "attach_px": (-94.0, 68.0),
            "scale": 0.78,
            "base_deg": 8.0,
            "z_order": 3,
        },
        "torso": {
            "pivot_uv": (0.50, 0.78),       # Lower belly/pelvis root
            "attach_px": (0.0, -85.0),
            "scale": 0.88,
            "base_deg": 0.0,
            "z_order": 4,
        },
        "ear_R": {
            "pivot_uv": (0.68, 0.82),       # Base of viewer-left ear
            "attach_px": (-88.0, 224.0),
            "scale": 0.90,
            "base_deg": 8.0,
            "z_order": 5,
        },
        "ear_L": {
            "pivot_uv": (0.32, 0.82),       # Base of viewer-right ear (above scarred eye)
            "attach_px": (90.0, 226.0),
            "scale": 0.90,
            "base_deg": -8.0,
            "z_order": 6,
        },
        "head": {
            "pivot_uv": (0.50, 0.78),       # Neck/chin pivot seated snugly on shoulders
            "attach_px": (0.0, 108.0),
            "scale": 0.76,
            "base_deg": 0.0,
            "z_order": 7,
        },
        "arm_L": {
            "pivot_uv": (0.32, 0.16),       # Viewer-right shoulder (in front of torso edge for 3/4 depth!)
            "attach_px": (92.0, 66.0),
            "scale": 0.78,
            "base_deg": -8.0,
            "z_order": 8,
        },
    }
}


def render_pose_preview(pose_name: str, face_name: str, joint_angles_deg: dict, fish_pos=None):
    bg = Image.open(os.path.join(PARTS_DIR, "ghibli_veranda_bg.png")).convert("RGBA")
    W, H = bg.size
    cx_world = W * 0.5 + RIG_SPEC["world_pos_px"][0]
    cy_world = H * 0.5 - RIG_SPEC["world_pos_px"][1]

    body_deg = joint_angles_deg.get("torso", 0.0)
    head_deg = body_deg + joint_angles_deg.get("head", 0.0)

    # Compute transformed attachment points following parent hierarchy
    torso_attach = RIG_SPEC["parts"]["torso"]["attach_px"]

    def rot2d(dx, dy, deg):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return dx * c - dy * s, dx * s + dy * c

    def paste_part(img_file: str, pivot_uv, world_anchor_xy, total_deg: float, scale: float):
        im = Image.open(os.path.join(PARTS_DIR, img_file)).convert("RGBA")
        sw = max(1, int(round(im.width * scale)))
        sh = max(1, int(round(im.height * scale)))
        im_s = im.resize((sw, sh), Image.Resampling.LANCZOS)

        # Pad onto square canvas centered at pivot so rotation orbits exact joint pivot!
        px = sw * pivot_uv[0]
        py = sh * pivot_uv[1]
        max_r = int(math.ceil(math.hypot(max(px, sw - px), max(py, sh - py)))) + 4
        pad_c = Image.new("RGBA", (max_r * 2, max_r * 2), (0, 0, 0, 0))
        pad_c.paste(im_s, (int(round(max_r - px)), int(round(max_r - py))))
        # Positive Moho angle = counter-clockwise
        rotated = pad_c.rotate(total_deg, resample=Image.Resampling.BICUBIC, expand=False)
        wx, wy = world_anchor_xy
        bg.alpha_composite(rotated, dest=(int(round(wx - max_r)), int(round(wy - max_r))))

    ordered = sorted(RIG_SPEC["parts"].items(), key=lambda kv: kv[1]["z_order"])
    head_anchor_rel = RIG_SPEC["parts"]["head"]["attach_px"]
    hx_rel, hy_rel = rot2d(head_anchor_rel[0] - torso_attach[0], head_anchor_rel[1] - torso_attach[1], body_deg)
    head_world = (torso_attach[0] + hx_rel, torso_attach[1] + hy_rel)

    for pname, spec in ordered:
        img_file = f"{face_name}.png" if pname == "head" else f"{pname}.png"
        ax, ay = spec["attach_px"]
        if pname in ("leg_L", "leg_R"):
            wx_rel, wy_rel = ax, ay
            tot_deg = spec["base_deg"] + joint_angles_deg.get(pname, 0.0)
        elif pname == "torso":
            wx_rel, wy_rel = ax, ay
            tot_deg = spec["base_deg"] + body_deg
        elif pname in ("arm_L", "arm_R", "tail"):
            rx, ry = rot2d(ax - torso_attach[0], ay - torso_attach[1], body_deg)
            wx_rel, wy_rel = torso_attach[0] + rx, torso_attach[1] + ry
            tot_deg = spec["base_deg"] + body_deg + joint_angles_deg.get(pname, 0.0)
        elif pname == "head":
            wx_rel, wy_rel = head_world
            tot_deg = spec["base_deg"] + head_deg
        elif pname in ("ear_L", "ear_R"):
            rx, ry = rot2d(ax - head_anchor_rel[0], ay - head_anchor_rel[1], head_deg)
            wx_rel, wy_rel = head_world[0] + rx, head_world[1] + ry
            tot_deg = spec["base_deg"] + head_deg + joint_angles_deg.get(pname, 0.0)

        screen_xy = (cx_world + wx_rel, cy_world - wy_rel)
        paste_part(img_file, spec["pivot_uv"], screen_xy, tot_deg, spec["scale"])

    if fish_pos is not None:
        paste_part("grilled_fish.png", (0.5, 0.5), fish_pos, -12.0, 0.44)

    out_path = os.path.join(BASE_DIR, "assets", f"pose_check_{pose_name}.png")
    bg.convert("RGB").save(out_path, quality=92)
    print(f"Saved pose preview: {out_path}")


if __name__ == "__main__":
    # Pose 1: Grumpy Boss Bragging
    render_pose_preview("1_boss_talk", "face_talk", {
        "torso": -3.0, "head": 5.0, "ear_R": 4.0, "ear_L": -4.0,
        "arm_R": -32.0, "arm_L": 18.0, "tail": 10.0
    })
    # Pose 2: Startled Angry Swiping + Flattened Ears + Lashed Tail
    render_pose_preview("2_angry_swipe", "face_roar", {
        "torso": 8.0, "head": -6.0, "ear_R": 38.0, "ear_L": -38.0,
        "arm_R": -115.0, "arm_L": 42.0, "tail": -35.0
    })
    # Pose 3: Instant Food Compromise (Grilled Fish!)
    render_pose_preview("3_food_compromise", "face_food_love", {
        "torso": -2.0, "head": 8.0, "ear_R": -12.0, "ear_L": 12.0,
        "arm_R": 28.0, "arm_L": -28.0, "tail": 32.0
    }, fish_pos=(1260, 650))
