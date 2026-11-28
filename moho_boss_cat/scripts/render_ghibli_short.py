import os
import math
import json
import wave
import struct
import zipfile
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = r"e:\Codes\mincrav\moho_boss_cat"
PARTS_DIR = os.path.join(BASE_DIR, "assets", "parts")
OUT_DIR = os.path.join(BASE_DIR, "output")
FRAMES_DIR = os.path.join(OUT_DIR, "frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

FPS = 24
TOTAL_FRAMES = 288  # 12.0 seconds @ 24 fps
W, H = 1920, 1080


# ---------- Easing & Keyframe Evaluation ----------
def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def eval_curve(keys, frame: float) -> float:
    """keys: sorted list of (frame, value, mode='smooth'|'step'|'out_back')"""
    if frame <= keys[0][0]:
        return float(keys[0][1])
    if frame >= keys[-1][0]:
        return float(keys[-1][1])
    for i in range(len(keys) - 1):
        f0, v0 = keys[i][0], keys[i][1]
        mode = keys[i][2] if len(keys[i]) > 2 else "smooth"
        f1, v1 = keys[i + 1][0], keys[i + 1][1]
        if f0 <= frame <= f1:
            if mode == "step" or f1 == f0:
                return float(v0)
            u = (frame - f0) / float(f1 - f0)
            if mode == "linear":
                k = u
            elif mode == "snap":
                # Fast explosive out with slight overshoot
                c1 = 1.70158
                c3 = c1 + 1.0
                k = 1.0 + c3 * ((u - 1.0) ** 3) + c1 * ((u - 1.0) ** 2)
            else:
                k = smoothstep(u)
            return float(v0 + (v1 - v0) * k)
    return float(keys[-1][1])


def eval_switch(keys, frame: int) -> str:
    cur = keys[0][1]
    for kf, name in keys:
        if frame >= kf:
            cur = name
        else:
            break
    return cur


# ---------- Mesh Spine Warp for 3-Bone Curved Tail (Moho Flexi-Bind Equivalent) ----------
def render_curved_tail(tail_rgba: np.ndarray, base_xy, scale: float, deg1: float, deg2: float, deg3: float) -> tuple:
    """
    Deforms the straight horizontal tail PNG along a 3-bone smooth spline chain
    (root -> mid -> tip) using piecewise affine triangle strip warping, producing
    organic S-curves and whip motion with zero joint seams.
    """
    th, tw = tail_rgba.shape[:2]
    L_tot = tw * scale * 0.90
    half_thick = th * scale * 0.58

    n_seg = 18
    # Cumulative tangent angles along normalized spine s in [0, 1]
    pts_center = [np.array(base_xy, dtype=np.float32)]
    step_len = L_tot / n_seg
    for i in range(1, n_seg + 1):
        s = i / float(n_seg)
        if s < 0.5:
            u = s / 0.5
            ang = deg1 * (1.0 - u) + (deg1 + deg2) * u
        else:
            u = (s - 0.5) / 0.5
            ang = (deg1 + deg2) * (1.0 - u) + (deg1 + deg2 + deg3) * u
        # Screen space: +X right, -Y up
        rad = math.radians(ang)
        tangent = np.array([math.cos(rad), -math.sin(rad)], dtype=np.float32)
        pts_center.append(pts_center[-1] + tangent * step_len)

    pts_center = np.array(pts_center, dtype=np.float32)
    top_pts = []
    bot_pts = []
    for i in range(n_seg + 1):
        if i == 0:
            t_vec = pts_center[1] - pts_center[0]
        elif i == n_seg:
            t_vec = pts_center[-1] - pts_center[-2]
        else:
            t_vec = pts_center[i + 1] - pts_center[i - 1]
        norm = max(1e-5, float(np.linalg.norm(t_vec)))
        t_vec = t_vec / norm
        # Perpendicular upward in screen space
        n_vec = np.array([t_vec[1], -t_vec[0]], dtype=np.float32)
        top_pts.append(pts_center[i] + n_vec * half_thick)
        bot_pts.append(pts_center[i] - n_vec * half_thick)

    all_pts = np.vstack([top_pts, bot_pts])
    min_xy = np.floor(all_pts.min(axis=0)) - 6
    max_xy = np.ceil(all_pts.max(axis=0)) + 6
    bw = max(4, int(max_xy[0] - min_xy[0]))
    bh = max(4, int(max_xy[1] - min_xy[1]))

    out_patch = np.zeros((bh, bw, 4), dtype=np.float32)
    weight_sum = np.zeros((bh, bw, 1), dtype=np.float32)

    for i in range(n_seg):
        u0 = (i / float(n_seg)) * (tw - 1)
        u1 = ((i + 1) / float(n_seg)) * (tw - 1)
        src_quad = np.array([
            [u0, 0],
            [u1, 0],
            [u1, th - 1],
            [u0, th - 1],
        ], dtype=np.float32)
        dst_quad = np.array([
            top_pts[i] - min_xy,
            top_pts[i + 1] - min_xy,
            bot_pts[i + 1] - min_xy,
            bot_pts[i] - min_xy,
        ], dtype=np.float32)

        for tri_idx in ([0, 1, 2], [0, 2, 3]):
            st = src_quad[tri_idx]
            dt = dst_quad[tri_idx]
            x0 = max(0, int(math.floor(dt[:, 0].min())) - 1)
            y0 = max(0, int(math.floor(dt[:, 1].min())) - 1)
            x1 = min(bw, int(math.ceil(dt[:, 0].max())) + 2)
            y1 = min(bh, int(math.ceil(dt[:, 1].max())) + 2)
            if x1 <= x0 or y1 <= y0:
                continue

            M = cv2.getAffineTransform(st, dt - np.array([[x0, y0]], dtype=np.float32))
            warped = cv2.warpAffine(
                tail_rgba, M, (x1 - x0, y1 - y0),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
            )
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            cv2.fillConvexPoly(mask, np.round((dt - np.array([[x0, y0]])) * 16).astype(np.int32), 1.0, lineType=cv2.LINE_AA, shift=4)
            m3 = mask[:, :, None]
            out_patch[y0:y1, x0:x1] += warped.astype(np.float32) * m3
            weight_sum[y0:y1, x0:x1] += m3

    valid = weight_sum > 1e-3
    final_patch = np.zeros((bh, bw, 4), dtype=np.uint8)
    np.divide(out_patch, np.maximum(weight_sum, 1e-3), out=out_patch)
    final_patch[:, :, :] = np.clip(out_patch * (weight_sum > 0.05), 0, 255).astype(np.uint8)
    return Image.fromarray(final_patch), int(min_xy[0]), int(min_xy[1])


# ---------- Build Full 288-Frame Choreography Timeline ----------
def build_choreography():
    # SwitchLayer keys for Face_Switch (6 expressions + rapid grumpy lip-sync!)
    face_keys = [
        # Beat 1 (0..78): Boss bragging & complaining fast
        (0, "face_glare"),
        (6, "face_talk"), (10, "face_glare"), (14, "face_talk"), (19, "face_glare"),
        (23, "face_talk"), (28, "face_glare"), (32, "face_talk"),
        (37, "face_blink"), (40, "face_glare"),
        (44, "face_talk"), (48, "face_roar"), (53, "face_talk"), (58, "face_glare"),
        (62, "face_talk"), (67, "face_glare"), (71, "face_talk"), (76, "face_glare"),

        # Beat 2 (79..156): Startled -> Puff up -> Airplane ears + Furious Roar & Claw Swipes!
        (79, "face_shock"),
        (88, "face_roar"),
        (100, "face_talk"), (105, "face_roar"),
        (118, "face_talk"), (123, "face_roar"),
        (136, "face_talk"), (141, "face_roar"),
        (151, "face_glare"),

        # Beat 3 (157..222): Grilled Fish enters -> Shocked sniff -> Instant Sparkling Food Love!
        (157, "face_shock"),
        (165, "face_blink"),
        (168, "face_food_love"),

        # Beat 4 (223..288): Ominous danger -> Scowls & Barks while shielding companion!
        (223, "face_shock"),
        (227, "face_roar"),
        (238, "face_talk"), (243, "face_roar"), (249, "face_talk"),
        (256, "face_glare"), (268, "face_blink"), (271, "face_glare"),
    ]

    # World X / Y character position offsets (pixels)
    root_x = [
        (0, -140), (78, -130),
        (80, -130), (86, -155, "snap"), (155, -145),
        (168, -145), (182, -85), (220, -80),
        (223, -80), (231, -20, "snap"), (288, -20),
    ]
    root_y = [
        (0, 0),
        # Startled jump in Beat 2!
        (79, 0), (84, 52, "snap"), (90, -10), (95, 0),
        # Swipe hops
        (104, 12), (109, -4), (114, 0),
        (122, 14), (127, -4), (132, 0),
        # Happy food bounces in Beat 3!
        (168, 0), (175, 14), (182, 0), (189, 14), (196, 0), (203, 12), (210, 0), (217, 10), (222, 0),
        # Heavy protective stomp in Beat 4!
        (225, 18), (231, -12, "snap"), (237, 0), (288, 0),
    ]

    # Torso squash/stretch & fur puff-up!
    torso_sx = [
        (0, 1.0),
        (79, 1.0), (83, 0.90), (89, 1.15, "snap"),  # PUFF UP FUR (+15% width!)
        (152, 1.12), (168, 1.00),
        (225, 1.00), (231, 1.09, "snap"), (288, 1.06),
    ]
    torso_sy = [
        (0, 1.0),
        (79, 1.0), (83, 1.12), (89, 0.92, "snap"),  # Impact squash!
        (96, 1.03), (152, 1.02), (168, 1.00),
        (225, 1.06), (231, 0.93), (238, 1.01), (288, 1.00),
    ]

    torso_deg = [
        (0, -2), (18, 3), (36, -3), (54, 4), (76, -2),
        (80, -8), (90, 6, "snap"),
        (102, -7), (107, 10, "snap"), (114, 2),
        (120, -8), (125, 11, "snap"), (132, 2),
        (138, -7), (143, 10, "snap"), (152, 0),
        # Cute sway in Beat 3
        (170, -4), (180, 4), (190, -4), (200, 4), (210, -4), (220, 3),
        # Protective lean in Beat 4
        (224, 4), (231, -7, "snap"), (255, -4), (288, -4),
    ]

    head_deg = [
        (0, 3), (15, -5), (30, 6), (48, -6), (65, 4), (78, 0),
        (82, 8), (90, -7, "snap"), (107, -9), (125, -10), (143, -8), (155, 0),
        (160, -8), (170, 9, "snap"), (182, -6), (194, 8), (206, -5), (218, 7),
        (226, 5), (232, -6, "snap"), (260, -3), (288, -2),
    ]

    # Ears: positive ear_R / negative ear_L = FLATTENED AIRPLANE EARS!
    ear_R_deg = [
        (0, 4), (45, 8), (78, 4),
        (81, 44, "snap"), (154, 42),             # Flattened airplane ears during rage!
        (160, 18), (168, -14, "snap"),           # Perked straight up at grilled fish!
        (180, -8), (184, -16), (202, -10), (206, -16), (221, -12),
        (227, 28, "snap"), (288, 24),            # Combat alert ears in Beat 4!
    ]
    ear_L_deg = [(f, -v, *(m[2:] if len(m) > 2 else ())) for m in ear_R_deg for f, v in [(m[0], m[1])]]

    # Viewer-left Clawed Arm (arm_R): Boss gestures -> 3 rapid claw swipes -> polite belly tuck -> guard!
    arm_R_deg = [
        (0, -18), (14, -46), (26, -15), (42, -52), (56, -20), (70, -42), (78, -18),
        (82, 32, "snap"), (89, 24),
        # 3 Rapid Boss Claw Swipes!
        (101, 28), (106, -112, "snap"), (114, -25),
        (119, 32), (124, -118, "snap"), (132, -22),
        (137, 28), (142, -110, "snap"), (152, -20),
        # Polite greedy paws tucked in Beat 3
        (162, -35), (170, 26, "snap"), (185, 20), (200, 28), (218, 22),
        # Raised claw guard in Beat 4
        (225, 15), (231, -72, "snap"), (250, -64), (288, -60),
    ]

    # Viewer-right Arm (arm_L): Hip swagger -> recoil -> polite belly tuck -> WIDE PROTECTIVE SHIELD!
    arm_L_deg = [
        (0, 14), (24, 28), (48, 10), (78, 16),
        (83, -38, "snap"), (92, 32), (107, 45), (125, 48), (143, 42), (156, 18),
        # Tucked politely over fat cream belly in Beat 3
        (170, -26, "snap"), (185, -20), (200, -28), (220, -22),
        # Beat 4: Extends arm WIDE OUT (+88 deg) to shield companion behind him!
        (224, -15), (230, 88, "snap"), (245, 82), (288, 84),
    ]

    # 3-Bone Tail angles (deg1 base, deg2 mid, deg3 tip with overlapping wave!)
    tail_1 = [
        (0, 22), (24, 34), (48, 14), (76, 26),
        # Furious fast tail lashing in Beat 2!
        (82, 55, "snap"), (92, -28), (100, 38), (108, -32), (116, 40), (124, -30), (132, 36), (140, -26), (150, 18),
        # Happy rhythmic S-wag in Beat 3!
        (168, 42), (178, 22), (188, 46), (198, 20), (208, 45), (218, 24),
        # Low tense guard sweep in Beat 4
        (228, -8), (255, 6), (288, 2),
    ]

    # Grilled fish prop X/Y in screen pixels
    fish_x = [
        (0, 2250), (154, 2250),
        (167, 1255, "snap"), (195, 1235), (218, 1245),
        (226, 2250), (288, 2250),
    ]
    fish_y = [
        (0, 650), (167, 655), (182, 640), (198, 658), (215, 642), (288, 650),
    ]

    # Camera zoom & subtle handheld/impact shake
    cam_zoom = [
        (0, 1.00), (78, 1.03),
        (84, 1.07, "snap"), (154, 1.05),
        (170, 1.10), (220, 1.12),
        (229, 1.04, "snap"), (288, 1.06),
    ]

    subtitles = [
        (4,  76,  "“想当年本老大叱咤江湖的时候，你们还没断奶呢！少磨蹭！”"),
        (81, 154, "“谁？！鬼鬼祟祟找拍是不是？！吃本老大两爪子！！”"),
        (160, 220, "“呃……香烤盐烧鱼？！咳、既然你诚心孝敬本老大……喵呜~”"),
        (226, 285, "“啧！真麻烦……快躲本老大身后去，别伤着一根毛！”"),
    ]

    return {
        "face_keys": face_keys,
        "root_x": root_x, "root_y": root_y,
        "torso_sx": torso_sx, "torso_sy": torso_sy,
        "torso_deg": torso_deg, "head_deg": head_deg,
        "ear_R_deg": ear_R_deg, "ear_L_deg": ear_L_deg,
        "arm_R_deg": arm_R_deg, "arm_L_deg": arm_L_deg,
        "tail_1": tail_1,
        "fish_x": fish_x, "fish_y": fish_y,
        "cam_zoom": cam_zoom,
        "subtitles": subtitles,
    }


# ---------- Ghibli Cel Effects & Subtitles ----------
def draw_claw_swipe_fx(canvas: Image.Image, center_xy, progress: float):
    """Draws warm ivory/amber Studio Ghibli hand-drawn cel claw-arc motion smear."""
    fx = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(fx)
    cx, cy = center_xy
    alpha = int(220 * (1.0 - progress))
    for k, r_off in enumerate([-26, 0, 26]):
        bbox = [cx - 210 + r_off, cy - 155 + k * 14, cx + 90 + r_off, cy + 165 + k * 14]
        d.arc(bbox, start=145, end=255, fill=(255, 244, 205, alpha), width=9 - k * 2)
        d.arc(bbox, start=150, end=250, fill=(235, 130, 45, int(alpha * 0.7)), width=4)
    canvas.alpha_composite(fx)


def draw_angry_mark(canvas: Image.Image, xy, scale: float = 1.0):
    fx = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(fx)
    x, y = xy
    s = 16 * scale
    # Classic anime/Ghibli 4-tick cross vein mark
    pts = [
        [(x - s, y - s * 0.35), (x - s * 0.35, y - s * 0.35), (x - s * 0.35, y - s)],
        [(x + s, y - s * 0.35), (x + s * 0.35, y - s * 0.35), (x + s * 0.35, y - s)],
        [(x - s, y + s * 0.35), (x - s * 0.35, y + s * 0.35), (x - s * 0.35, y + s)],
        [(x + s, y + s * 0.35), (x + s * 0.35, y + s * 0.35), (x + s * 0.35, y + s)],
    ]
    for seg in pts:
        d.line(seg, fill=(90, 30, 20, 245), width=6)
        d.line(seg, fill=(235, 72, 58, 245), width=3)
    canvas.alpha_composite(fx)


def draw_sparkle(canvas: Image.Image, xy, radius: float, alpha: int = 235):
    fx = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(fx)
    x, y = xy
    r = radius
    r_in = r * 0.24
    poly = [
        (x, y - r), (x + r_in, y - r_in),
        (x + r, y), (x + r_in, y + r_in),
        (x, y + r), (x - r_in, y + r_in),
        (x - r, y), (x - r_in, y - r_in),
    ]
    d.polygon(poly, fill=(255, 250, 195, alpha), outline=(215, 145, 45, alpha))
    canvas.alpha_composite(fx)


def get_cjk_font(size: int):
    for fp in [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]:
        try:
            if os.path.exists(fp):
                return ImageFont.truetype(fp, size)
        except Exception:
            continue
    return ImageFont.load_default()


# ---------- Synthesize Courtyard Ambiance & Action SFX ----------
def generate_audio_wav(wav_path: str):
    sr = 44100
    dur = TOTAL_FRAMES / float(FPS)
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    # Warm gentle summer breeze / garden ambiance
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.008, n).astype(np.float32)
    # Simple moving-average lowpass for soft breeze
    kernel = np.ones(32, dtype=np.float32) / 32.0
    audio = np.convolve(noise, kernel, mode="same")

    def add_tone(t_start, length, f0, f1, amp, wave_kind="sine"):
        i0 = int(t_start * sr)
        i1 = min(n, int((t_start + length) * sr))
        if i1 <= i0:
            return
        lt = np.linspace(0.0, length, i1 - i0, endpoint=False, dtype=np.float32)
        freq = f0 + (f1 - f0) * (lt / length)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = np.sin(np.pi * np.clip(lt / length, 0, 1)) ** 0.7
        if wave_kind == "sine":
            sig = np.sin(phase)
        elif wave_kind == "cat":
            sig = 0.65 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.10 * np.sin(3 * phase)
        else:
            sig = rng.normal(0, 1.0, i1 - i0).astype(np.float32) * np.exp(-lt * 18.0)
        audio[i0:i1] += amp * env * sig

    # Wind chime gentle notes at 0.3s and 7.2s
    for ct, cf in [(0.25, 1568.0), (0.42, 1975.5), (7.05, 1568.0), (7.22, 2093.0), (7.40, 2637.0)]:
        add_tone(ct, 0.65, cf, cf * 0.998, 0.055, "sine")

    # Beat 1 fast boss cat chatter syllables
    for fr in [6, 14, 23, 32, 44, 50, 62, 71]:
        add_tone(fr / 24.0, 0.11, 210.0, 275.0, 0.09, "cat")

    # Beat 2 startled pop + 3 crisp paw-swipe whooshes!
    add_tone(80 / 24.0, 0.18, 180.0, 520.0, 0.18, "cat")
    for sf in [105, 123, 141]:
        add_tone(sf / 24.0, 0.16, 420.0, 120.0, 0.24, "whoosh")
        add_tone((sf + 1) / 24.0, 0.12, 320.0, 190.0, 0.13, "cat")

    # Beat 3 grilled fish sparkle + happy purr-meow!
    for idx, cf in enumerate([1046.5, 1318.5, 1568.0, 2093.0]):
        add_tone(168 / 24.0 + idx * 0.07, 0.35, cf, cf * 1.01, 0.08, "sine")
    add_tone(176 / 24.0, 0.42, 360.0, 520.0, 0.12, "cat")

    # Beat 4 ominous low thud + protective boss growl!
    add_tone(225 / 24.0, 0.45, 95.0, 52.0, 0.22, "sine")
    add_tone(230 / 24.0, 0.28, 195.0, 155.0, 0.14, "cat")

    audio = np.clip(audio, -0.95, 0.95)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------- Main Frame Renderer ----------
def render_all():
    print("Loading Studio Ghibli parts...")
    bg_orig = Image.open(os.path.join(PARTS_DIR, "ghibli_veranda_bg.png")).convert("RGBA")
    parts_cache = {}
    for fn in os.listdir(PARTS_DIR):
        if fn.endswith(".png") and fn != "ghibli_veranda_bg.png":
            parts_cache[fn[:-4]] = Image.open(os.path.join(PARTS_DIR, fn)).convert("RGBA")

    tail_np = np.array(parts_cache["tail"])
    font_sub = get_cjk_font(38)
    choreo = build_choreography()

    # Calibrated anatomical offsets & pivots (chin snugly overlaps shoulder collar, ears perched on crown)
    part_defs = {
        "leg_R": {"pivot": (0.52, 0.16), "attach": (-68.0, -95.0), "scale": 0.74, "base_deg": 0.0},
        "leg_L": {"pivot": (0.48, 0.16), "attach": (68.0, -95.0),  "scale": 0.74, "base_deg": 0.0},
        "arm_R": {"pivot": (0.68, 0.16), "attach": (-92.0, 66.0),  "scale": 0.78, "base_deg": 8.0},
        "torso": {"pivot": (0.50, 0.78), "attach": (0.0, -85.0),   "scale": 0.88, "base_deg": 0.0},
        "ear_R": {"pivot": (0.68, 0.82), "attach": (-80.0, 246.0), "scale": 0.90, "base_deg": 8.0},
        "ear_L": {"pivot": (0.32, 0.82), "attach": (82.0, 248.0),  "scale": 0.90, "base_deg": -8.0},
        "head":  {"pivot": (0.50, 0.78), "attach": (0.0, 98.0),    "scale": 0.76, "base_deg": 0.0},
        "arm_L": {"pivot": (0.32, 0.16), "attach": (90.0, 64.0),   "scale": 0.78, "base_deg": -8.0},
    }

    def rot2d(dx, dy, deg):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return dx * c - dy * s, dx * s + dy * c

    def paste_part(canvas: Image.Image, im: Image.Image, pivot_uv, screen_xy, total_deg: float, sx: float, sy: float):
        sw = max(2, int(round(im.width * sx)))
        sh = max(2, int(round(im.height * sy)))
        im_s = im.resize((sw, sh), Image.Resampling.BILINEAR)
        px = sw * pivot_uv[0]
        py = sh * pivot_uv[1]
        max_r = int(math.ceil(math.hypot(max(px, sw - px), max(py, sh - py)))) + 3
        pad_c = Image.new("RGBA", (max_r * 2, max_r * 2), (0, 0, 0, 0))
        pad_c.paste(im_s, (int(round(max_r - px)), int(round(max_r - py))))
        rotated = pad_c.rotate(total_deg, resample=Image.Resampling.BICUBIC, expand=False)
        canvas.alpha_composite(rotated, dest=(int(round(screen_xy[0] - max_r)), int(round(screen_xy[1] - max_r))))

    for f in range(TOTAL_FRAMES):
        frame_canvas = bg_orig.copy()

        # Breathing subtle oscillation
        breath = math.sin(f * 0.22) * 0.015
        rx = eval_curve(choreo["root_x"], f)
        ry = eval_curve(choreo["root_y"], f)
        cx_world = W * 0.5 + rx
        cy_world = H * 0.5 + 158.0 - ry

        # 1. Ground contact shadow under Boss Cat (shrinks when jumping!)
        jump_h = max(0.0, ry)
        sh_scale = max(0.55, 1.0 - jump_h / 130.0)
        sh_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh_layer)
        ground_y = H * 0.5 + 158.0 + 225.0
        sw_rad = int(165 * sh_scale)
        sh_rad = int(28 * sh_scale)
        sd.ellipse(
            [int(cx_world - sw_rad), int(ground_y - sh_rad), int(cx_world + sw_rad), int(ground_y + sh_rad)],
            fill=(52, 42, 28, int(92 * sh_scale))
        )
        frame_canvas.alpha_composite(sh_layer)

        # Evaluate skeletal channels
        t_sx = eval_curve(choreo["torso_sx"], f) * (1.0 - breath)
        t_sy = eval_curve(choreo["torso_sy"], f) * (1.0 + breath)
        b_deg = eval_curve(choreo["torso_deg"], f)
        h_deg = b_deg + eval_curve(choreo["head_deg"], f)
        face_name = eval_switch(choreo["face_keys"], f)

        torso_att = part_defs["torso"]["attach"]
        # 2. Render 3-Bone Curved Spline Tail behind torso!
        t1 = eval_curve(choreo["tail_1"], f)
        # Overlapping follow-through phase lag on tail_2 & tail_3!
        t1_lag1 = eval_curve(choreo["tail_1"], max(0.0, f - 2.5))
        t1_lag2 = eval_curve(choreo["tail_1"], max(0.0, f - 5.0))
        d2 = (t1 - t1_lag1) * 1.15 + math.sin(f * 0.35) * 8.0
        d3 = (t1_lag1 - t1_lag2) * 1.35 + math.cos(f * 0.35) * 12.0

        tx_rel, ty_rel = rot2d((72.0 - torso_att[0]) * t_sx, (-48.0 - torso_att[1]) * t_sy, b_deg)
        tail_screen = (cx_world + torso_att[0] + tx_rel, cy_world - (torso_att[1] + ty_rel))
        tail_patch, tpx, tpy = render_curved_tail(tail_np, tail_screen, 0.72, b_deg + t1, d2, d3)
        frame_canvas.alpha_composite(tail_patch, dest=(tpx, tpy))

        # 3. Hind Legs (slight knee compression when landing/stomping)
        leg_comp = 1.0 + min(0.0, ry) / 140.0
        for lname in ("leg_R", "leg_L"):
            spec = part_defs[lname]
            sxy = (cx_world + spec["attach"][0], cy_world - (spec["attach"][1] + ry * 0.15))
            paste_part(frame_canvas, parts_cache[lname], spec["pivot"], sxy, spec["base_deg"], spec["scale"], spec["scale"] * leg_comp)

        # 4. Arm_R (Clawed Swipe Arm)
        ar_spec = part_defs["arm_R"]
        arx, ary = rot2d((ar_spec["attach"][0] - torso_att[0]) * t_sx, (ar_spec["attach"][1] - torso_att[1]) * t_sy, b_deg)
        ar_screen = (cx_world + torso_att[0] + arx, cy_world - (torso_att[1] + ary))
        ar_deg = ar_spec["base_deg"] + b_deg + eval_curve(choreo["arm_R_deg"], f)
        paste_part(frame_canvas, parts_cache["arm_R"], ar_spec["pivot"], ar_screen, ar_deg, ar_spec["scale"], ar_spec["scale"])

        # 5. Torso (with Fur Puff-up & Squash/Stretch!)
        t_screen = (cx_world + torso_att[0], cy_world - torso_att[1])
        paste_part(
            frame_canvas, parts_cache["torso"], part_defs["torso"]["pivot"],
            t_screen, b_deg, part_defs["torso"]["scale"] * t_sx, part_defs["torso"]["scale"] * t_sy
        )

        # 6. Head & Ears
        h_att = part_defs["head"]["attach"]
        hx_r, hy_r = rot2d((h_att[0] - torso_att[0]) * t_sx, (h_att[1] - torso_att[1]) * t_sy, b_deg)
        h_world = (torso_att[0] + hx_r, torso_att[1] + hy_r)

        for ename, ecurve in (("ear_R", "ear_R_deg"), ("ear_L", "ear_L_deg")):
            espec = part_defs[ename]
            ex_r, ey_r = rot2d(espec["attach"][0] - h_att[0], espec["attach"][1] - h_att[1], h_deg)
            escreen = (cx_world + h_world[0] + ex_r, cy_world - (h_world[1] + ey_r))
            edeg = espec["base_deg"] + h_deg + eval_curve(choreo[ecurve], f)
            paste_part(frame_canvas, parts_cache[ename], espec["pivot"], escreen, edeg, espec["scale"], espec["scale"])

        h_screen = (cx_world + h_world[0], cy_world - h_world[1])
        paste_part(frame_canvas, parts_cache[face_name], part_defs["head"]["pivot"], h_screen, h_deg, part_defs["head"]["scale"], part_defs["head"]["scale"])

        # 7. Front-most Arm_L (Swagger / Belly Tuck / Protective Shield!)
        al_spec = part_defs["arm_L"]
        alx, aly = rot2d((al_spec["attach"][0] - torso_att[0]) * t_sx, (al_spec["attach"][1] - torso_att[1]) * t_sy, b_deg)
        al_screen = (cx_world + torso_att[0] + alx, cy_world - (torso_att[1] + aly))
        al_deg = al_spec["base_deg"] + b_deg + eval_curve(choreo["arm_L_deg"], f)
        paste_part(frame_canvas, parts_cache["arm_L"], al_spec["pivot"], al_screen, al_deg, al_spec["scale"], al_spec["scale"])

        # 8. Cel-shaded Swipe Smear FX & Angry Vein Mark in Beat 2
        for sf in (105, 123, 141):
            if sf <= f <= sf + 3:
                draw_claw_swipe_fx(frame_canvas, (ar_screen[0] - 85, ar_screen[1] + 25), (f - sf) / 3.5)
        if 88 <= f <= 152:
            pulse = 1.0 + 0.18 * math.sin(f * 0.8)
            draw_angry_mark(frame_canvas, (h_screen[0] - 88, h_screen[1] - 135), pulse)

        # 9. Grilled Fish Prop & Ghibli Sparkles in Beat 3
        fx_pos = eval_curve(choreo["fish_x"], f)
        fy_pos = eval_curve(choreo["fish_y"], f)
        if fx_pos < 2080:
            paste_part(frame_canvas, parts_cache["grilled_fish"], (0.5, 0.5), (fx_pos, fy_pos), -12.0 + math.sin(f * 0.25) * 3.0, 0.44, 0.44)
        if 168 <= f <= 220:
            sp1 = 16 + 7 * abs(math.sin(f * 0.35))
            sp2 = 13 + 6 * abs(math.cos(f * 0.42))
            draw_sparkle(frame_canvas, (h_screen[0] - 145, h_screen[1] - 120), sp1)
            draw_sparkle(frame_canvas, (h_screen[0] + 150, h_screen[1] - 95), sp2)
            draw_sparkle(frame_canvas, (fx_pos - 120, fy_pos - 75), 14 + 5 * abs(math.sin(f * 0.5)))

        # 10. Ominous Danger Edge Shadow in Beat 4 (shows what he's shielding you from!)
        if f >= 223:
            omen_u = min(1.0, (f - 223) / 10.0)
            grad = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
            omen_alpha = np.clip((grad - 0.62) / 0.38, 0.0, 1.0) * (135.0 * omen_u)
            omen_arr = np.zeros((H, W, 4), dtype=np.uint8)
            omen_arr[:, :, 0] = 22
            omen_arr[:, :, 1] = 24
            omen_arr[:, :, 2] = 42
            omen_arr[:, :, 3] = np.broadcast_to(omen_alpha.astype(np.uint8), (H, W))
            frame_canvas.alpha_composite(Image.fromarray(omen_arr))

        # 11. Camera Push-in + Paw-Slap Impact Shake
        zoom = eval_curve(choreo["cam_zoom"], f)
        shake_x, shake_y = 0.0, 0.0
        for impact_f in (84, 106, 124, 142, 231):
            if impact_f <= f <= impact_f + 4:
                decay = 1.0 - (f - impact_f) / 5.0
                shake_x = math.sin(f * 3.7) * 14.0 * decay
                shake_y = math.cos(f * 4.3) * 10.0 * decay

        if zoom > 1.001 or abs(shake_x) > 0.5:
            crop_w = W / zoom
            crop_h = H / zoom
            focus_x = W * 0.48 + shake_x
            focus_y = H * 0.52 + shake_y
            x0 = max(0.0, min(W - crop_w, focus_x - crop_w * 0.5))
            y0 = max(0.0, min(H - crop_h, focus_y - crop_h * 0.5))
            rgb_out = frame_canvas.convert("RGB").transform(
                (W, H), Image.Transform.EXTENT, (x0, y0, x0 + crop_w, y0 + crop_h), resample=Image.Resampling.BILINEAR
            )
        else:
            rgb_out = frame_canvas.convert("RGB")

        # 12. Burn-in Ghibli Cinema Subtitles
        active_sub = None
        for s0, s1, stxt in choreo["subtitles"]:
            if s0 <= f <= s1:
                active_sub = stxt
                break
        if active_sub:
            d_sub = ImageDraw.Draw(rgb_out)
            bbox = d_sub.textbbox((0, 0), active_sub, font=font_sub)
            tw_s = bbox[2] - bbox[0]
            tx = (W - tw_s) // 2
            ty = H - 86
            d_sub.text((tx, ty), active_sub, font=font_sub, fill=(255, 248, 228), stroke_width=4, stroke_fill=(56, 34, 18))

        frame_path = os.path.join(FRAMES_DIR, f"frame_{f:04d}.jpg")
        rgb_out.save(frame_path, quality=94)
        if f % 48 == 0 or f == TOTAL_FRAMES - 1:
            print(f"  Rendered frame {f + 1}/{TOTAL_FRAMES}")

    # Synthesize audio & mux into MP4 + preview GIF
    wav_path = os.path.join(OUT_DIR, "boss_cat_audio.wav")
    generate_audio_wav(wav_path)

    mp4_path = os.path.join(OUT_DIR, "boss_cat_ghibli_demo.mp4")
    subprocess.run([
        "ffmpeg", "-y",
        "-framerate", str(FPS),
        "-i", os.path.join(FRAMES_DIR, "frame_%04d.jpg"),
        "-i", wav_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", mp4_path
    ], check=True)
    print(f"Saved MP4: {mp4_path} ({os.path.getsize(mp4_path)} bytes)")

    # Also save a valid Moho 13 .moho archive (Project.mohoproj + preview.jpg)
    moho_proj = {
        "mime_type": "application/x-vnd.lm_mohodoc",
        "version": 1030,
        "created_date": "Fri Nov 27 09:45:00 2026",
        "modified_date": "Fri Nov 27 09:45:00 2026",
        "styles": [],
        "layers": [
            {
                "type": "MeshLayer",
                "name": "Run_Scripts_Build_BossCat_Rig_From_Menu"
            }
        ]
    }
    mohoproj_path = os.path.join(BASE_DIR, "Project.mohoproj")
    with open(mohoproj_path, "w", encoding="utf-8") as mf:
        json.dump(moho_proj, mf, indent=2)
    moho_zip_path = os.path.join(BASE_DIR, "boss_cat_starter.moho")
    with zipfile.ZipFile(moho_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(mohoproj_path, arcname="Project.mohoproj")
        zf.write(os.path.join(FRAMES_DIR, "frame_0180.jpg"), arcname="preview.jpg")
    os.remove(mohoproj_path)
    print(f"Saved starter .moho container: {moho_zip_path}")


if __name__ == "__main__":
    render_all()
