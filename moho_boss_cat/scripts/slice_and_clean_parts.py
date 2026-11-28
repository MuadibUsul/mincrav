import os
import json
import cv2
import numpy as np
from PIL import Image

BASE_DIR = r"e:\Codes\mincrav\moho_boss_cat"
RAW_DIR = os.path.join(BASE_DIR, "assets", "raw")
PARTS_DIR = os.path.join(BASE_DIR, "assets", "parts")
os.makedirs(PARTS_DIR, exist_ok=True)


def remove_exterior_white_bg(rgba_arr: np.ndarray, white_thresh: int = 232, chroma_thresh: int = 26) -> np.ndarray:
    """
    Removes only the exterior white background connected to the border,
    preserving interior whites (paws, muzzle, fangs, eye highlights) enclosed
    by dark Ghibli ink outlines, and decontaminating anti-aliased edges.
    """
    rgb = rgba_arr[:, :, :3].astype(np.float32)
    h, w = rgb.shape[:2]

    min_c = np.min(rgb, axis=2)
    max_c = np.max(rgb, axis=2)
    chroma = max_c - min_c

    # Candidate background pixels: near-white and low-saturation
    bg_cand = ((min_c >= white_thresh) & (chroma <= chroma_thresh)).astype(np.uint8)

    # Connected components on bg_cand; keep only components touching image border
    num_labels, labels = cv2.connectedComponents(bg_cand, connectivity=8)
    border_labels = set()
    border_labels.update(np.unique(labels[0, :]))
    border_labels.update(np.unique(labels[h - 1, :]))
    border_labels.update(np.unique(labels[:, 0]))
    border_labels.update(np.unique(labels[:, w - 1]))
    border_labels.discard(0)

    ext_bg = np.isin(labels, list(border_labels)).astype(np.uint8)

    # Remove tiny isolated exterior dust specks (< 80 px) by keeping only large foreground islands
    fg_raw = (1 - ext_bg).astype(np.uint8)
    num_fg, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(fg_raw, connectivity=8)
    clean_fg = np.zeros_like(fg_raw)
    for lbl in range(1, num_fg):
        if fg_stats[lbl, cv2.CC_STAT_AREA] >= 150:
            clean_fg[fg_labels == lbl] = 1
    ext_bg = 1 - clean_fg

    # Compute distance from exterior background into foreground for anti-aliased edge feathering
    dist_into_fg = cv2.distanceTransform(clean_fg, cv2.DIST_L2, 3)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    alpha = clean_fg.astype(np.float32)
    # Within 2.2 px of exterior bg, soften bright fringe pixels smoothly
    edge_zone = (dist_into_fg > 0) & (dist_into_fg <= 2.2) & (luma > 135.0) & (chroma < 45.0)
    ramp = np.clip((242.0 - luma) / (242.0 - 135.0), 0.0, 1.0)
    alpha[edge_zone] = np.minimum(alpha[edge_zone], ramp[edge_zone])

    # Un-premultiply white from semi-transparent edge pixels to eliminate white halos
    out_rgb = rgb.copy()
    semi = (alpha > 0.02) & (alpha < 0.99)
    a_exp = alpha[semi][:, None]
    decontam = (out_rgb[semi] - (1.0 - a_exp) * 255.0) / np.maximum(a_exp, 0.15)
    out_rgb[semi] = np.clip(decontam, 0.0, 255.0)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return out


def extract_islands(rgba: np.ndarray, min_area: int = 1500, pad: int = 12):
    mask = (rgba[:, :, 3] > 20).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    islands = []
    h, w = rgba.shape[:2]
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)

        crop = rgba[y0:y1, x0:x1].copy()
        sub_mask = (labels[y0:y1, x0:x1] == lbl)
        # Keep semi-transparent border around this specific component
        dilated = cv2.dilate(sub_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        crop[~dilated, 3] = 0

        islands.append({
            "bbox": (x, y, bw, bh),
            "center": (cx, cy),
            "area": area,
            "crop": crop,
        })
    return islands


def process_all():
    meta = {"parts": {}, "faces": []}

    # 1. Process body parts sheet
    parts_img = np.array(Image.open(os.path.join(RAW_DIR, "boss_cat_parts.png")).convert("RGBA"))
    parts_rgba = remove_exterior_white_bg(parts_img)
    H, W = parts_rgba.shape[:2]
    islands = extract_islands(parts_rgba, min_area=1200, pad=10)
    print(f"Found {len(islands)} islands in boss_cat_parts.png ({W}x{H})")

    upper = sorted([it for it in islands if it["center"][1] < H * 0.48], key=lambda k: k["center"][0])
    lower = sorted([it for it in islands if it["center"][1] >= H * 0.48], key=lambda k: k["center"][0])
    print(f"  Upper count={len(upper)}, Lower count={len(lower)}")

    assert len(upper) == 4, f"Expected 4 upper parts (torso, head, ear_R, ear_L), got {len(upper)}"
    assert len(lower) == 5, f"Expected 5 lower parts (arm_R, arm_L, leg_R, leg_L, tail), got {len(lower)}"

    upper_names = ["torso", "head_ref", "ear_R", "ear_L"]
    lower_names = ["arm_R", "arm_L", "leg_R", "leg_L", "tail"]

    for name, item in list(zip(upper_names, upper)) + list(zip(lower_names, lower)):
        out_path = os.path.join(PARTS_DIR, f"{name}.png")
        Image.fromarray(item["crop"]).save(out_path)
        ch, cw = item["crop"].shape[:2]
        meta["parts"][name] = {"file": f"{name}.png", "width": cw, "height": ch}
        print(f"  Saved {name}.png ({cw}x{ch})")

    # 2. Process 6 expression heads onto a strictly registered uniform RGBA canvas
    faces_img = np.array(Image.open(os.path.join(RAW_DIR, "boss_cat_faces.png")).convert("RGBA"))
    faces_rgba = remove_exterior_white_bg(faces_img)
    fH, fW = faces_rgba.shape[:2]
    face_islands = extract_islands(faces_rgba, min_area=4000, pad=8)
    print(f"Found {len(face_islands)} face islands in boss_cat_faces.png ({fW}x{fH})")
    assert len(face_islands) == 6, f"Expected 6 faces, got {len(face_islands)}"

    row0 = sorted([it for it in face_islands if it["center"][1] < fH * 0.5], key=lambda k: k["center"][0])
    row1 = sorted([it for it in face_islands if it["center"][1] >= fH * 0.5], key=lambda k: k["center"][0])
    ordered_faces = row0 + row1
    face_names = ["face_glare", "face_blink", "face_talk", "face_roar", "face_shock", "face_food_love"]

    # Align all 6 faces by upper-skull width & top-crown y onto a uniform canvas
    # Measure upper-half width (25% down from top of tight alpha mask) to normalize scale
    target_skull_w = 340.0
    canvas_w, canvas_h = 460, 460
    crown_y_target = 36

    for name, item in zip(face_names, ordered_faces):
        crop = item["crop"]
        alpha = crop[:, :, 3] > 30
        ys, xs = np.where(alpha)
        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        tight = crop[y_min:y_max + 1, x_min:x_max + 1]
        th, tw = tight.shape[:2]

        # Upper-skull band (15%..45% of width/height) unaffected by open jaw
        band_y0 = int(th * 0.18)
        band_y1 = int(th * 0.42)
        band_alpha = tight[band_y0:band_y1, :, 3] > 30
        _, bxs = np.where(band_alpha)
        skull_w = float(bxs.max() - bxs.min() + 1)
        skull_cx = float(bxs.min() + bxs.max()) * 0.5

        scale = target_skull_w / skull_w
        new_w = int(round(tw * scale))
        new_h = int(round(th * scale))
        resized = cv2.resize(tight, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

        canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
        paste_x = int(round(canvas_w * 0.5 - skull_cx * scale))
        paste_y = crown_y_target

        # Clamp safely into canvas
        x_src0 = max(0, -paste_x)
        y_src0 = max(0, -paste_y)
        x_dst0 = max(0, paste_x)
        y_dst0 = max(0, paste_y)
        copy_w = min(new_w - x_src0, canvas_w - x_dst0)
        copy_h = min(new_h - y_src0, canvas_h - y_dst0)
        canvas[y_dst0:y_dst0 + copy_h, x_dst0:x_dst0 + copy_w] = resized[y_src0:y_src0 + copy_h, x_src0:x_src0 + copy_w]

        out_path = os.path.join(PARTS_DIR, f"{name}.png")
        Image.fromarray(canvas).save(out_path)
        meta["parts"][name] = {"file": f"{name}.png", "width": canvas_w, "height": canvas_h}
        meta["faces"].append(name)
        print(f"  Registered {name}.png -> {canvas_w}x{canvas_h} (scale={scale:.3f})")

    # 3. Process grilled fish prop
    fish_img = np.array(Image.open(os.path.join(RAW_DIR, "grilled_fish_prop.png")).convert("RGBA"))
    fish_rgba = remove_exterior_white_bg(fish_img)
    fish_islands = extract_islands(fish_rgba, min_area=2000, pad=10)
    fish_crop = max(fish_islands, key=lambda k: k["area"])["crop"]
    fish_path = os.path.join(PARTS_DIR, "grilled_fish.png")
    Image.fromarray(fish_crop).save(fish_path)
    meta["parts"]["grilled_fish"] = {"file": "grilled_fish.png", "width": fish_crop.shape[1], "height": fish_crop.shape[0]}
    print(f"  Saved grilled_fish.png ({fish_crop.shape[1]}x{fish_crop.shape[0]})")

    # 4. Resize/save 1920x1080 veranda background
    bg_im = Image.open(os.path.join(RAW_DIR, "ghibli_veranda_bg.png")).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    bg_path = os.path.join(PARTS_DIR, "ghibli_veranda_bg.png")
    bg_im.save(bg_path)
    meta["parts"]["ghibli_veranda_bg"] = {"file": "ghibli_veranda_bg.png", "width": 1920, "height": 1080}
    print("  Saved ghibli_veranda_bg.png (1920x1080)")

    # 5. Build visual QA contact sheet over dark gray checker to verify clean alpha & zero holes
    qa_w, qa_h = 1600, 900
    yy, xx = np.indices((qa_h, qa_w))
    checker = np.where(((xx // 24) + (yy // 24)) % 2 == 0, 58, 78).astype(np.uint8)
    qa = np.stack([checker, checker, checker, np.full_like(checker, 255)], axis=2)

    preview_items = [
        ("torso", 40, 40, 260),
        ("ear_R", 330, 40, 120),
        ("ear_L", 470, 40, 120),
        ("arm_R", 40, 340, 220),
        ("arm_L", 220, 340, 220),
        ("leg_R", 400, 340, 200),
        ("leg_L", 580, 340, 200),
        ("tail", 40, 620, 130),
        ("grilled_fish", 460, 600, 200),
        ("face_glare", 760, 30, 240),
        ("face_blink", 1030, 30, 240),
        ("face_talk", 1300, 30, 240),
        ("face_roar", 760, 300, 240),
        ("face_shock", 1030, 300, 240),
        ("face_food_love", 1300, 300, 240),
    ]
    for pname, px, py, max_dim in preview_items:
        pim = Image.open(os.path.join(PARTS_DIR, f"{pname}.png"))
        scale = min(max_dim / pim.width, max_dim / pim.height)
        nw, nh = int(pim.width * scale), int(pim.height * scale)
        pim_r = np.array(pim.resize((nw, nh), Image.Resampling.LANCZOS))
        a = pim_r[:, :, 3:4].astype(np.float32) / 255.0
        dst = qa[py:py + nh, px:px + nw, :3].astype(np.float32)
        qa[py:py + nh, px:px + nw, :3] = (pim_r[:, :, :3] * a + dst * (1.0 - a)).astype(np.uint8)

    qa_path = os.path.join(BASE_DIR, "assets", "parts_qa_sheet.png")
    Image.fromarray(qa[:, :, :3]).save(qa_path)
    print(f"Saved QA sheet: {qa_path}")

    with open(os.path.join(PARTS_DIR, "parts_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    process_all()
