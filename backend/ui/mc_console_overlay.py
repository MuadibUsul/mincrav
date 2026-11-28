"""Native Minecraft Command-Line / Chat Console, `§k` Live Scramble, Tooltip & F3 TPS HUD Engine.

Provides reusable across all 10 episodes of 《白瞳逆命录》:
1. Authentic bottom-left Minecraft Chat & Command-Line bar (`#88000000` translucent strip, `> /...`
   character-by-character typing animation with blinking `_` cursor, scrolling chat history, and kill-feed).
2. Full `§0–§f` Minecraft 16-color formatting + **`§k` live 12Hz scrambling obfuscated characters**!
3. Java stack-trace red error boxes (`NullPointerException`), classic dark-purple border Item Tooltips
   (e.g. Ep 2 `魔剑·32K残次品 / 锋利 32767`), F3 Debug TPS/MSPT lag bars (Ep 3), and top countdown banners.
4. Built-in 5x7 crisp pixel bitmap font renderer (`render_pixel_banner_png` & `composite_console_hud_on_png`)
   used both by Blender 3D Diegetic Code Banners (`diegetic_holo_ui`) AND by the 15-Second Storyboard Gate!
"""

from __future__ import annotations

import random
import re
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SEIYUU_TAG_RE = re.compile(r"\[[A-Za-z0-9_:-]{1,28}\]")


def _strip_tags_stdlib(text: str) -> str:
    return re.sub(r"\s+", " ", _SEIYUU_TAG_RE.sub("", text)).strip()

# Standard Minecraft `§` Color Codes -> `(R, G, B)` AND ASS BGR `&HBBGGRR&`
MC_COLOR_RGB: Dict[str, Tuple[int, int, int]] = {
    "0": (0, 0, 0),
    "1": (0, 0, 170),
    "2": (0, 170, 0),
    "3": (0, 170, 170),
    "4": (170, 0, 0),
    "5": (170, 0, 170),
    "6": (255, 170, 0),
    "7": (170, 170, 170),
    "8": (85, 85, 85),
    "9": (85, 85, 255),
    "a": (85, 255, 85),
    "b": (85, 255, 255),
    "c": (255, 85, 85),
    "d": (255, 85, 255),
    "e": (255, 255, 85),
    "f": (255, 255, 255),
}

SCRAMBLE_GLYPHS = "@#$%&*+=?0189XZN<>[]{}/\\~"

# Compact 5x7 ASCII Bitmap Font (`32..95` uppercase + digits + symbols) for 3D Holo Banners & Storyboard HUD
FONT_5X7: Dict[str, List[int]] = {
    " ": [0, 0, 0, 0, 0, 0, 0],
    "!": [4, 4, 4, 4, 0, 0, 4],
    '"': [10, 10, 0, 0, 0, 0, 0],
    "#": [10, 31, 10, 10, 31, 10, 0],
    "$": [4, 15, 20, 14, 5, 30, 4],
    "%": [25, 25, 2, 4, 8, 19, 19],
    "&": [12, 18, 20, 8, 21, 18, 13],
    "'": [4, 4, 0, 0, 0, 0, 0],
    "(": [2, 4, 8, 8, 8, 4, 2],
    ")": [8, 4, 2, 2, 2, 4, 8],
    "*": [0, 4, 21, 14, 21, 4, 0],
    "+": [0, 4, 4, 31, 4, 4, 0],
    ",": [0, 0, 0, 0, 4, 4, 8],
    "-": [0, 0, 0, 31, 0, 0, 0],
    ".": [0, 0, 0, 0, 0, 0, 4],
    "/": [1, 2, 2, 4, 8, 8, 16],
    "0": [14, 17, 19, 21, 25, 17, 14],
    "1": [4, 12, 4, 4, 4, 4, 14],
    "2": [14, 17, 1, 6, 8, 16, 31],
    "3": [31, 2, 4, 6, 1, 17, 14],
    "4": [2, 6, 10, 18, 31, 2, 2],
    "5": [31, 16, 30, 1, 1, 17, 14],
    "6": [6, 8, 16, 30, 17, 17, 14],
    "7": [31, 1, 2, 4, 8, 8, 8],
    "8": [14, 17, 17, 14, 17, 17, 14],
    "9": [14, 17, 17, 15, 1, 2, 12],
    ":": [0, 4, 0, 0, 0, 4, 0],
    ";": [0, 4, 0, 0, 4, 4, 8],
    "<": [2, 4, 8, 16, 8, 4, 2],
    "=": [0, 0, 31, 0, 31, 0, 0],
    ">": [8, 4, 2, 1, 2, 4, 8],
    "?": [14, 17, 1, 6, 4, 0, 4],
    "@": [14, 17, 23, 21, 23, 16, 14],
    "A": [14, 17, 17, 31, 17, 17, 17],
    "B": [30, 17, 17, 30, 17, 17, 30],
    "C": [14, 17, 16, 16, 16, 17, 14],
    "D": [28, 18, 17, 17, 17, 18, 28],
    "E": [31, 16, 16, 30, 16, 16, 31],
    "F": [31, 16, 16, 30, 16, 16, 16],
    "G": [14, 17, 16, 23, 17, 17, 15],
    "H": [17, 17, 17, 31, 17, 17, 17],
    "I": [14, 4, 4, 4, 4, 4, 14],
    "J": [7, 2, 2, 2, 2, 18, 12],
    "K": [17, 18, 20, 24, 20, 18, 17],
    "L": [16, 16, 16, 16, 16, 16, 31],
    "M": [17, 27, 21, 21, 17, 17, 17],
    "N": [17, 25, 21, 19, 17, 17, 17],
    "O": [14, 17, 17, 17, 17, 17, 14],
    "P": [30, 17, 17, 30, 16, 16, 16],
    "Q": [14, 17, 17, 17, 21, 18, 13],
    "R": [30, 17, 17, 30, 20, 18, 17],
    "S": [15, 16, 16, 14, 1, 1, 30],
    "T": [31, 4, 4, 4, 4, 4, 4],
    "U": [17, 17, 17, 17, 17, 17, 14],
    "V": [17, 17, 17, 17, 17, 10, 4],
    "W": [17, 17, 17, 21, 21, 27, 17],
    "X": [17, 17, 10, 4, 10, 17, 17],
    "Y": [17, 17, 10, 4, 4, 4, 4],
    "Z": [31, 1, 2, 4, 8, 16, 31],
    "[": [14, 8, 8, 8, 8, 8, 14],
    "\\": [16, 8, 8, 4, 2, 2, 1],
    "]": [14, 2, 2, 2, 2, 2, 14],
    "_": [0, 0, 0, 0, 0, 0, 31],
}


def ass_ts(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100.0)))
    hh, rem = divmod(cs_total, 360000)
    mm, rem = divmod(rem, 6000)
    ss, cs = divmod(rem, 100)
    return f"{hh}:{mm:02d}:{ss:02d}.{cs:02d}"


def _rgb_to_ass_bgr(rgb: Tuple[int, int, int]) -> str:
    return f"&H00{rgb[2]:02X}{rgb[1]:02X}{rgb[0]:02X}&"


def strip_mc_codes(text: str) -> str:
    return re.sub(r"§[0-9a-fk-orA-FK-OR]", "", text)


def format_mc_text_to_ass(raw_text: str, seed_tick: int = 0) -> str:
    """Convert Minecraft `§0–§f` color codes & `§k` scrambling blocks into ASS inline override tags."""
    rng = random.Random(202611 + seed_tick * 977)
    out: List[str] = []
    i = 0
    n = len(raw_text)
    obfuscated = False

    while i < n:
        ch = raw_text[i]
        if ch == "§" and i + 1 < n:
            code = raw_text[i + 1].lower()
            i += 2
            if code in MC_COLOR_RGB:
                obfuscated = False
                out.append(f"{{\\c{_rgb_to_ass_bgr(MC_COLOR_RGB[code])}}}")
            elif code == "k":
                obfuscated = True
            elif code == "l":
                out.append("{\\b1}")
            elif code == "r":
                obfuscated = False
                out.append("{\\b0\\c&H00FFFFFF&}")
            continue

        if ch in ("{", "}"):
            ch = "(" if ch == "{" else ")"
        if obfuscated and ch not in (" ", "\n"):
            out.append(rng.choice(SCRAMBLE_GLYPHS))
        else:
            out.append(ch)
        i += 1

    return "".join(out)


def split_cinema_subtitle_clauses(text: str, max_chars: int = 26) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    raw_parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;])|(?=——)", text) if p.strip()]
    clauses: List[str] = []
    for part in raw_parts:
        if len(part) <= max_chars:
            clauses.append(part)
        else:
            sub_p = [sp.strip() for sp in re.split(r"(?<=[，,、])", part) if sp.strip()]
            buf = ""
            for sp in sub_p:
                if not buf:
                    buf = sp
                elif len(buf) + len(sp) <= max_chars:
                    buf += sp
                else:
                    clauses.append(buf)
                    buf = sp
            if buf:
                clauses.append(buf)
    merged: List[str] = []
    for cl in clauses:
        if merged and len(merged[-1]) + len(cl) <= max_chars:
            merged[-1] += cl
        else:
            merged.append(cl)
    return merged or [text]


def _ass_rect_draw(x0: int, y0: int, x1: int, y1: int, color_bgr: str, alpha_hex: str, layer: int, t0: float, t1: float) -> str:
    w, h = max(2, x1 - x0), max(2, y1 - y0)
    return (
        f"Dialogue: {layer},{ass_ts(t0)},{ass_ts(t1)},HudBox,,0,0,0,,"
        f"{{\\an7\\pos({x0},{y0})\\p1\\1c{color_bgr}\\1a&H{alpha_hex}&\\bord0\\shad0}}"
        f"m 0 0 l {w} 0 l {w} {h} l 0 {h}{{\\p0}}"
    )


def build_mc_console_ass_overlay(
    shot_manifests: Sequence[Any],
    fps: float,
    dialogue_schedule: Sequence[Dict[str, Any]],
    ass_path: Path,
    extra_ass_events: Optional[Sequence[str]] = None,
    include_subtitles: bool = True,
) -> Path:
    """Compile all shot `console_events` + spoken `dialogue_schedule` into a 1920x1080 `.ass` master overlay."""
    header = """[Script Info]
Title: MC-AutoStudio Native Command Console & Cinema Subtitles
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: SubDefault,Microsoft YaHei,40,&H00F8FAFC,&H000000FF,&H00101418,&H9006080C,0,0,0,0,100,100,1.2,0,1,2.8,1.4,2,90,90,42,1
Style: SubRobot,Consolas,38,&H007882FF,&H000000FF,&H00080824,&HA0000010,1,0,0,0,100,100,1.8,0,1,3.0,1.5,2,90,90,42,1
Style: HudBox,Consolas,20,&H00000000,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: McConsole,Consolas,28,&H00F2F2F2,&H000000FF,&H00080808,&H00000000,1,0,0,0,100,100,0.8,0,1,2.0,1.2,7,0,0,0,1
Style: McBanner,Microsoft YaHei UI,29,&H00DCE8F2,&H000000FF,&H7810161D,&H780A0E14,1,0,0,0,100,100,1.8,0,3,10.0,0.0,8,40,40,26,1
Style: McTooltip,Consolas,24,&H00FFFFFF,&H000000FF,&H00120218,&H00000000,1,0,0,0,100,100,1.0,0,1,1.5,1.0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: List[str] = []

    # 1. Process per-shot declarative `console_events`
    cur_global_f = 0
    for sm in shot_manifests:
        s_len = int(sm.local_frame_end if hasattr(sm, "local_frame_end") else sm["local_frame_end"])
        c_list = getattr(sm, "console_events", None) if hasattr(sm, "console_events") else sm.get("console_events", [])
        chat_slot = 0

        for idx_c, cev in enumerate(c_list or []):
            loc_r = cev.get("local_range") or [1, s_len]
            t0 = (cur_global_f + max(0, int(loc_r[0]) - 1)) / fps
            t1 = (cur_global_f + min(s_len, int(loc_r[1]))) / fps
            if t1 - t0 < 0.08:
                continue
            mode = str(cev.get("mode") or "chat_log")
            raw_txt = str(cev.get("text") or "")
            title = str(cev.get("title") or "")
            has_scramble = "§k" in raw_txt.lower()

            if mode == "command_type":
                # Authentic bottom-left MC Command Input Bar (`X: 34..1040, Y: 882..924`) with character-by-character typing!
                events.append(_ass_rect_draw(34, 882, 1060, 924, "&H080808&", "68", 2, t0, t1))
                clean_cmd = strip_mc_codes(raw_txt)
                type_dur = min(max(0.35, (t1 - t0) * 0.58), 2.2)
                n_steps = min(len(clean_cmd), 28)
                for step_i in range(1, n_steps + 1):
                    st_a = t0 + (step_i - 1) * (type_dur / n_steps)
                    st_b = (t0 + step_i * (type_dur / n_steps)) if step_i < n_steps else t1
                    char_cnt = int(round(len(clean_cmd) * step_i / float(n_steps)))
                    part = clean_cmd[:char_cnt]
                    cursor = "_" if (step_i < n_steps or int(st_a * 4) % 2 == 0) else ""
                    events.append(
                        f"Dialogue: 4,{ass_ts(st_a)},{ass_ts(st_b)},McConsole,,0,0,0,,"
                        f"{{\\an7\\pos(46,890)\\c&H0078FF78&}}> {{\\c&H00F8F8F8&}}{part}{{\\c&H0078FF78&}}{cursor}"
                    )

            elif mode in ("chat_log", "kill_feed", "java_exception"):
                # Bottom-left stacked MC Chat History (`Y` stacks upward above command bar: `838, 796, 754...`)
                y_box = max(620, 836 - chat_slot * 42)
                chat_slot += 1
                bg_col = "&H0C0424&" if mode == "java_exception" else "&H060606&"
                bg_alp = "58" if mode == "java_exception" else "74"
                events.append(_ass_rect_draw(34, y_box, 1120, y_box + 38, bg_col, bg_alp, 2, t0, t1))
                if mode == "java_exception" and not raw_txt.startswith("§"):
                    raw_txt = "§c" + raw_txt

                if has_scramble:
                    # Slice into 0.085s ticks so `§k` characters actively scramble every 2 frames!
                    tick_dt = 0.085
                    tc = t0
                    tk = 0
                    while tc < t1 - 0.01:
                        tn = min(t1, tc + tick_dt)
                        fmt_t = format_mc_text_to_ass(raw_txt, seed_tick=cur_global_f + idx_c * 31 + tk)
                        events.append(
                            f"Dialogue: 4,{ass_ts(tc)},{ass_ts(tn)},McConsole,,0,0,0,,"
                            f"{{\\an7\\pos(46,{y_box + 6})}}{fmt_t}"
                        )
                        tc = tn
                        tk += 1
                else:
                    fmt_t = format_mc_text_to_ass(raw_txt, seed_tick=cur_global_f + idx_c)
                    events.append(
                        f"Dialogue: 4,{ass_ts(t0)},{ass_ts(t1)},McConsole,,0,0,0,,"
                        f"{{\\an7\\pos(46,{y_box + 6})\\fad(60,120)}}{fmt_t}"
                    )

            elif mode == "item_tooltip":
                # Iconic Minecraft Dark-Purple Tooltip Box (`#100010` fill + `#5000FF` inner border)!
                bx0, by0, bx1, by1 = 1260, 660, 1860, 820
                events.append(_ass_rect_draw(bx0 - 3, by0 - 3, bx1 + 3, by1 + 3, "&H240028&", "28", 3, t0, t1))
                events.append(_ass_rect_draw(bx0, by0, bx1, by1, "&HFF0058&", "30", 4, t0, t1))
                events.append(_ass_rect_draw(bx0 + 3, by0 + 3, bx1 - 3, by1 - 3, "&H140214&", "18", 5, t0, t1))
                t_head = format_mc_text_to_ass(title or "§d【禁忌残器】", seed_tick=1)
                events.append(f"Dialogue: 6,{ass_ts(t0)},{ass_ts(t1)},McTooltip,,0,0,0,,{{\\an7\\pos({bx0 + 18},{by0 + 16})}}{t_head}")
                tc = t0
                tk = 0
                step_dt = 0.085 if has_scramble else (t1 - t0)
                while tc < t1 - 0.01:
                    tn = min(t1, tc + step_dt)
                    body_ass = format_mc_text_to_ass(raw_txt, seed_tick=tk + 7)
                    events.append(
                        f"Dialogue: 6,{ass_ts(tc)},{ass_ts(tn)},McTooltip,,0,0,0,,"
                        f"{{\\an7\\pos({bx0 + 18},{by0 + 62})}}{body_ass}"
                    )
                    tc = tn
                    tk += 1

            elif mode == "f3_tps_panel":
                tps_v = float(cev.get("tps") if cev.get("tps") is not None else 20.0)
                mspt = round(1000.0 / max(0.15, tps_v), 1)
                col_c = "§a" if tps_v >= 16.0 else ("§e" if tps_v >= 8.0 else "§c")
                events.append(_ass_rect_draw(28, 24, 680, 108, "&H080808&", "64", 2, t0, t1))
                line1 = format_mc_text_to_ass(f"§fMinecraft Server Telemetry  {col_c}TPS: {tps_v:.1f} §7(MSPT: {mspt} ms)")
                line2 = format_mc_text_to_ass(raw_txt)
                events.append(f"Dialogue: 4,{ass_ts(t0)},{ass_ts(t1)},McConsole,,0,0,0,,{{\\an7\\pos(40,32)}}{line1}")
                events.append(f"Dialogue: 4,{ass_ts(t0)},{ass_ts(t1)},McConsole,,0,0,0,,{{\\an7\\pos(40,68)}}{line2}")

            elif mode == "system_banner":
                fmt_b = format_mc_text_to_ass(raw_txt, seed_tick=idx_c)
                events.append(f"Dialogue: 3,{ass_ts(t0)},{ass_ts(t1)},McBanner,,0,0,0,,{fmt_b}")

            elif mode == "countdown_bar":
                # Top-center semi-transparent black box with crisp 2px crimson border (`3d.md` 三.3.1)
                bx0, by0, bx1, by1 = 450, 22, 1470, 74
                events.append(_ass_rect_draw(bx0 - 2, by0 - 2, bx1 + 2, by1 + 2, "&H2820FF&", "20", 3, t0, t1))
                events.append(_ass_rect_draw(bx0, by0, bx1, by1, "&H08080A&", "42", 4, t0, t1))
                fmt_cd = format_mc_text_to_ass(raw_txt, seed_tick=idx_c)
                events.append(
                    f"Dialogue: 5,{ass_ts(t0)},{ass_ts(t1)},McConsole,,0,0,0,,"
                    f"{{\\an5\\pos(960,48)\\fs27\\c&H00DCE8F8&}}{fmt_cd}"
                )

            elif mode == "lockon_reticle":
                # S09 Red Pixel Aiming Reticle + Dynamic Coordinate Readout (`3d.md` 三.3.2)
                cx, cy, rw, rh = 960, 480, 170, 170
                # 4 crimson reticle corner brackets
                for rx0, ry0, rx1, ry1 in (
                    (cx - rw, cy - rh, cx - rw + 42, cy - rh + 5),
                    (cx - rw, cy - rh, cx - rw + 5, cy - rh + 42),
                    (cx + rw - 42, cy - rh, cx + rw, cy - rh + 5),
                    (cx + rw - 5, cy - rh, cx + rw, cy - rh + 42),
                    (cx - rw, cy + rh - 5, cx - rw + 42, cy + rh),
                    (cx - rw, cy + rh - 42, cx - rw + 5, cy + rh),
                    (cx + rw - 42, cy + rh - 5, cx + rw, cy + rh),
                    (cx + rw - 5, cy + rh - 42, cx + rw, cy + rh),
                    (cx - 14, cy - 2, cx + 14, cy + 2),
                    (cx - 2, cy - 14, cx + 2, cy + 14),
                ):
                    events.append(_ass_rect_draw(rx0, ry0, rx1, ry1, "&H241CFF&", "18", 5, t0, t1))
                tc = t0
                tk = 0
                while tc < t1 - 0.02:
                    tn = min(t1, tc + 0.16)
                    coord_str = f"TARGET_LOCK: ENTITY_000  [XYZ: 0.{64 + (tk * 7) % 35:02d} / 64.00 / 3.{81 + (tk * 13) % 18:02d}]"
                    events.append(
                        f"Dialogue: 6,{ass_ts(tc)},{ass_ts(tn)},McConsole,,0,0,0,,"
                        f"{{\\an2\\pos({cx},{cy + rh + 38})\\fs24\\c&H003838FF&}}{coord_str}"
                    )
                    tc = tn
                    tk += 1

            elif mode == "error_popup_cascade":
                # S13 Overlapping Red-Bordered `ERROR: UNRECOGNIZED NULL POINTER` Popups (`3d.md` 三.3.2)
                popup_specs = [
                    (1120, 210, 1780, 305, 0.00, "ERROR: UNRECOGNIZED NULL POINTER"),
                    (1175, 275, 1835, 370, 0.22, "FATAL: 0x00000000 :: DELETE_RAY_OFFSET"),
                    (1065, 345, 1725, 440, 0.44, "ERROR: UNRECOGNIZED NULL POINTER [RETRY_FAIL]"),
                    (1145, 415, 1805, 510, 0.66, "SYSTEM_EXCEPTION: ENTITY_PTR_CORRUPTED"),
                ]
                for px0, py0, px1, py1, delay_s, ptxt in popup_specs:
                    ps = min(t1 - 0.1, t0 + delay_s)
                    events.append(_ass_rect_draw(px0 - 3, py0 - 3, px1 + 3, py1 + 3, "&H2218FF&", "16", 5, ps, t1))
                    events.append(_ass_rect_draw(px0, py0, px1, py1, "&H080416&", "28", 6, ps, t1))
                    events.append(_ass_rect_draw(px0, py0, px1, py0 + 26, "&H1C12CC&", "18", 7, ps, t1))
                    events.append(
                        f"Dialogue: 8,{ass_ts(ps)},{ass_ts(t1)},McConsole,,0,0,0,,"
                        f"{{\\an7\\pos({px0 + 12},{py0 + 2})\\fs20\\c&H00FFFFFF&}}[SYSTEM_GC :: CRITICAL_FAULT]"
                    )
                    events.append(
                        f"Dialogue: 8,{ass_ts(ps)},{ass_ts(t1)},McConsole,,0,0,0,,"
                        f"{{\\an7\\pos({px0 + 16},{py0 + 44})\\fs25\\c&H004848FF&}}{ptxt}"
                    )

            elif mode == "glitch_crash_screen":
                # S22 Full-Screen Hex Crash Dump & RGB Glitch Tear Bars (`3d.md` 三.3.3)
                rng_g = random.Random(4040 + idx_c)
                tc = t0
                tk = 0
                while tc < t1 - 0.02:
                    tn = min(t1, tc + 0.12)
                    for bar_i in range(6):
                        by0 = rng_g.randint(40, 980)
                        bh = rng_g.randint(18, 68)
                        bx0 = rng_g.randint(0, 420)
                        bx1 = rng_g.randint(1420, 1920)
                        col_b = rng_g.choice(("&HF000F0&", "&H38FF28&", "&HFF2828&", "&HFFFF20&"))
                        events.append(_ass_rect_draw(bx0, by0, bx1, by0 + bh, col_b, "48", 5, tc, tn))
                    hex_line = (
                        f"0xFF00{tk * 17 % 255:02X} :: CHUNK_MIGRATION_OVERFLOW [01001000 01001001 01001101] "
                        f">> SECTOR_RELOCATE_1.20"
                    )
                    events.append(
                        f"Dialogue: 8,{ass_ts(tc)},{ass_ts(tn)},McConsole,,0,0,0,,"
                        f"{{\\an5\\pos(960,{360 + (tk % 4) * 95})\\fs34\\c&H0098FF98&}}{hex_line}"
                    )
                    tc = tn
                    tk += 1

            elif mode == "black_warning_card":
                # S25 Pure-Black Screen Centered Cold-White Typewriter Pixel Warning (`3d.md` 三.3.4)
                events.append(_ass_rect_draw(0, 0, 1920, 1080, "&H000000&", "00", 6, t0, t1))
                clean_w = strip_mc_codes(raw_txt)
                type_span = min(max(1.2, (t1 - t0) * 0.48), 3.0)
                hold_end = max(t0 + type_span + 0.4, t1 - 0.85)
                n_ch = max(1, len(clean_w))
                for ci in range(1, n_ch + 1):
                    ca = t0 + (ci - 1) * (type_span / n_ch)
                    cb = (t0 + ci * (type_span / n_ch)) if ci < n_ch else hold_end
                    part_w = clean_w[:ci]
                    cur_g = "▋" if ci < n_ch else ""
                    events.append(
                        f"Dialogue: 9,{ass_ts(ca)},{ass_ts(cb)},McConsole,,0,0,0,,"
                        f"{{\\an5\\pos(960,540)\\fs38\\c&H00FFF6EB&}}{part_w}{cur_g}"
                    )
                # Subtle micro-flicker vanish at tail (`文字微闪消失，留黑屏余韵`)
                if hold_end + 0.28 < t1:
                    events.append(
                        f"Dialogue: 9,{ass_ts(hold_end + 0.08)},{ass_ts(hold_end + 0.22)},McConsole,,0,0,0,,"
                        f"{{\\an5\\pos(964,540)\\fs38\\c&H00DCE8F8&\\fad(0,90)}}{clean_w}"
                    )

        cur_global_f += s_len

    if extra_ass_events:
        events.extend(extra_ass_events)

    # 2. Spoken Cinema Subtitles (strictly centered at bottom `Y ~ 1038`, zero collision with left console!)
    for row in (dialogue_schedule if include_subtitles else ()):
        st_s = float(row["start_sec"])
        en_s = float(row["end_sec"]) + 0.14
        spk = str(row.get("speaker") or "").strip()
        txt = _strip_tags_stdlib(str(row.get("text") or "").strip())
        if spk == "清道夫":
            events.append(
                f"Dialogue: 7,{ass_ts(st_s)},{ass_ts(en_s)},SubRobot,,0,0,0,,{{\\fad(80,100)}}【系统清道夫】 {txt}"
            )
        else:
            clauses = split_cinema_subtitle_clauses(txt, max_chars=26)
            total_w = max(1, sum(len(c) for c in clauses))
            dur_span = max(0.4, en_s - st_s)
            cur_c = st_s
            for idx_c, cl in enumerate(clauses):
                cl_clean = cl.rstrip("，,")
                c_dur = dur_span * (len(cl) / float(total_w))
                nxt_c = en_s if idx_c == len(clauses) - 1 else (cur_c + c_dur)
                events.append(
                    f"Dialogue: 7,{ass_ts(cur_c)},{ass_ts(nxt_c)},SubDefault,,0,0,0,,{{\\fad(70,90)}}{cl_clean}"
                )
                cur_c = nxt_c

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")
    return ass_path


def render_pixel_banner_png(
    output_png: Path,
    text: str,
    fg_rgba: Tuple[int, int, int, int] = (255, 72, 82, 255),
    border_rgba: Tuple[int, int, int, int] = (255, 48, 64, 235),
    bg_rgba: Tuple[int, int, int, int] = (12, 4, 14, 210),
    scale: int = 3,
) -> Tuple[Path, int, int]:
    """Render crisp 5x7 ASCII pixel text banner into a transparent RGBA PNG (for 3D Diegetic Code Banners!)."""
    clean = strip_mc_codes(text).upper()[:46] or "ERR_0X0000"
    pad_x, pad_y = 6 * scale, 5 * scale
    char_w, char_h = 6 * scale, 7 * scale
    w = max(32, pad_x * 2 + len(clean) * char_w)
    h = max(16, pad_y * 2 + char_h)

    buf: List[List[Tuple[int, int, int, int]]] = [[bg_rgba for _ in range(w)] for _ in range(h)]
    # Outer 2px border
    bw = max(1, scale // 2 + 1)
    for y in range(h):
        for x in range(w):
            if x < bw or x >= w - bw or y < bw or y >= h - bw:
                buf[y][x] = border_rgba

    for ci, ch in enumerate(clean):
        glyph = FONT_5X7.get(ch, FONT_5X7["?"])
        ox = pad_x + ci * char_w
        for gy in range(7):
            bits = glyph[gy]
            for gx in range(5):
                if (bits >> (4 - gx)) & 1:
                    for sy in range(scale):
                        for sx in range(scale):
                            px, py = ox + gx * scale + sx, pad_y + gy * scale + sy
                            if 0 <= px < w and 0 <= py < h:
                                buf[py][px] = fg_rgba

    raw = bytearray()
    for row in buf:
        raw.append(0)
        for r, g, b, a in row:
            raw.extend((r, g, b, a))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_png.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _chunk(b"IEND", b"")
    )
    return output_png, w, h
