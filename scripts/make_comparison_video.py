#!/usr/bin/env python3
"""
Generate pure-white editorial comparison GIFs (+ combined 1280x624 HD MP4):
  - Left   (01 ORIGINAL):            Original raster input + measured comparison scorecard
  - Middle (02 UNLIMITED-SVG-FLASH): Live progressive SVG with stroke-tracking pointer cursor
                                     + scrolling SVG XML source strip underneath
  - Right  (03 OFFICIAL):            Official BF16 (with Baidu | ERNIE logo) drawing live with
                                     stroke-tracking pointer cursor + scrolling XML strip underneath

Usage:
  python scripts/make_comparison_video.py --config cases.json --logo baidu_logo.png --out-dir assets
"""
import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pytorch_engine"))
from eval_svg import flatten_alpha, render_svg_to_pil

W, H = 1280, 624
FPS = 20

WHITE = (255, 255, 255)
INK = (17, 24, 39)
INK_SEC = (71, 85, 105)
MUTED = (148, 163, 184)
LINE_NUM = (203, 213, 225)
BORDER = (226, 232, 240)
DIVIDER = (238, 240, 244)
TRACK = (241, 245, 249)
BLUE_ACCENT = (37, 99, 235)
TEAL = (13, 148, 136)
TEAL_BRIGHT = (20, 184, 166)
TEAL_BG = (240, 253, 250)
TEAL_BD = (153, 246, 228)
TEAL_TXT = (15, 118, 110)
CORAL = (239, 68, 68)
CORAL_BG = (254, 242, 242)
CORAL_BD = (254, 202, 202)
CORAL_TXT = (220, 38, 38)
AMBER_BG = (255, 251, 235)
AMBER_TXT = (180, 83, 9)


def load_font(size: int, kind: str = "regular"):
    paths = {
        "bold": ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
        "medium": ["/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
        "regular": ["/usr/share/fonts/opentype/noto/NotoSansCJK-DemiLight.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
        "mono": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/opentype/noto/NotoSansMonoCJK-Regular.ttc"],
    }
    for p in paths.get(kind, paths["regular"]):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_HEADER = load_font(20, "bold")
F_HEADER_SUB = load_font(14, "regular")
F_MICRO = load_font(10, "bold")
F_CARD_TITLE = load_font(14, "bold")
F_PILL = load_font(11, "medium")
F_METRIC_K = load_font(11, "regular")
F_METRIC_V = load_font(13, "bold")
F_FOOT = load_font(12, "medium")
F_FOOT_B = load_font(12, "bold")
F_CODE = load_font(10, "mono")


def make_pointer_cursor(size: int = 26) -> Image.Image:
    scale = 4
    S = size * scale
    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    pts_norm = [(0.12, 0.06), (0.12, 0.84), (0.32, 0.65), (0.47, 0.93), (0.58, 0.88), (0.43, 0.60), (0.68, 0.60)]
    pts = [(x * S, y * S) for x, y in pts_norm]
    d.polygon([(x + 2 * scale, y + 2.5 * scale) for x, y in pts], fill=(15, 23, 42, 48))
    for dx in (-2.2, 0, 2.2):
        for dy in (-2.2, 0, 2.2):
            d.polygon([(x + dx * scale, y + dy * scale) for x, y in pts], fill=(255, 255, 255, 255))
    d.polygon(pts, fill=(17, 24, 39, 255))
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


CURSOR_IMG = make_pointer_cursor(26)
CURSOR_TIP = (3, 2)


def load_logo(logo_path: Path | None, target_h: int = 19) -> Image.Image | None:
    if not logo_path or not logo_path.exists():
        return None
    im = Image.open(logo_path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    tw = max(1, int(round(im.width * (target_h / im.height))))
    return im.resize((tw, target_h), Image.Resampling.LANCZOS)


def fit_on_white(image_path: Path, box_size: int) -> Image.Image:
    with Image.open(image_path) as im:
        im = flatten_alpha(ImageOps.exif_transpose(im))
        im.thumbnail((box_size, box_size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (box_size, box_size), WHITE)
        canvas.paste(im, ((box_size - im.width) // 2, (box_size - im.height) // 2))
        return canvas


def render_svg_cjk(svg_xml: str, size: int) -> Image.Image:
    if any("\u4e00" <= ch <= "\u9fff" for ch in svg_xml):
        patched = re.sub(r'font-family="[^"]*"', 'font-family="Noto Sans CJK SC"', svg_xml)
        if 'font-family="Noto Sans CJK SC"' not in patched:
            patched = patched.replace("<text ", '<text font-family="Noto Sans CJK SC" ')
        return render_svg_to_pil(patched, size=size)
    return render_svg_to_pil(svg_xml, size=size)


def prepare_svg_code_lines(svg_path: Path, max_chars: int = 52) -> list[tuple[int, str]]:
    raw = svg_path.read_text(encoding="utf-8").strip()
    out = []
    for raw_ln in raw.splitlines():
        s = raw_ln.rstrip()
        if not s:
            continue
        if len(s) <= max_chars:
            out.append((len(out) + 1, s))
        else:
            prefix = " " * min(len(s) - len(s.lstrip(" ")), 4)
            idx = 0
            while s:
                take = max_chars if idx == 0 else max_chars - len(prefix) - 2
                part, s = s[:take], s[take:]
                out.append((len(out) + 1, part if idx == 0 else (prefix + "  " + part)))
                idx += 1
    return out


def parse_svg_progressive_with_cursor(svg_path: Path, n_stages: int = 56, size: int = 316):
    raw = svg_path.read_text(encoding="utf-8")
    blank = Image.new("RGB", (size, size), WHITE)
    if not re.search(r"<svg\b.*?</svg>", raw, re.DOTALL):
        return [(0.0, blank, (size // 2, size // 2)), (1.0, render_svg_cjk(raw, size), (size // 2, size // 2))]
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    try:
        root = ET.fromstring(raw)
    except Exception:
        return [(0.0, blank, (size // 2, size // 2)), (1.0, render_svg_cjk(raw, size), (size // 2, size // 2))]

    skip = {"svg", "g", "defs", "linearGradient", "radialGradient", "stop", "clipPath", "mask", "style", "pattern", "marker", "title"}
    local_tag = lambda el: el.tag.split("}")[-1]
    leaves = [el for el in root.iter() if local_tag(el) not in skip]
    total = max(len(leaves), 1)
    lens = [max(len(ET.tostring(el, encoding="unicode")), 10) for el in leaves]
    cum = np.cumsum(lens) / sum(lens)

    stages = [(0.0, blank, (size * 0.45, size * 0.35))]
    prev_arr = np.asarray(blank, dtype=np.int16)
    last_xy = (size * 0.45, size * 0.35)
    prev_k = 0
    for s in range(1, n_stages + 1):
        k = max(1, min(int(np.searchsorted(cum, s / n_stages, side="right")), total))
        if k == prev_k and s < n_stages:
            continue
        prev_k = k
        r_copy = ET.fromstring(raw)
        lc = [el for el in r_copy.iter() if local_tag(el) not in skip]
        pm = {c: p for p in r_copy.iter() for c in p}
        for el in lc[k:]:
            p = pm.get(el)
            if p is not None:
                try:
                    p.remove(el)
                except ValueError:
                    pass
        img = render_svg_cjk(ET.tostring(r_copy, encoding="unicode"), size)
        cur_arr = np.asarray(img, dtype=np.int16)
        ys, xs = np.where(np.abs(cur_arr - prev_arr).max(axis=2) > 14)
        if len(xs) >= 4:
            last_xy = (float(np.clip(np.median(xs), 18, size - 18)), float(np.clip(np.median(ys), 18, size - 18)))
        prev_arr = cur_arr
        stages.append((float(cum[k - 1]), img, last_xy))
    stages.append((1.0, render_svg_cjk(raw, size), last_xy))
    return stages


def sample_stage_and_cursor(stages, frac: float):
    if frac <= 0.0:
        return stages[0][1], stages[0][2]
    if frac >= 1.0:
        return stages[-1][1], stages[-1][2]
    idx = 0
    for i in range(len(stages) - 1):
        if stages[i][0] <= frac:
            idx = i
        else:
            break
    f0, img0, (x0, y0) = stages[idx]
    f1, _, (x1, y1) = stages[min(idx + 1, len(stages) - 1)]
    u = float(np.clip((frac - f0) / max(f1 - f0, 1e-6), 0.0, 1.0))
    u = u * u * (3.0 - 2.0 * u)
    return img0, (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)


def draw_pill(draw: ImageDraw.ImageDraw, right_x: int, y: int, text: str, bg, border, fg):
    pw = int(draw.textlength(text, font=F_PILL)) + 16
    x0 = right_x - pw
    draw.rounded_rectangle([x0, y, right_x, y + 22], radius=11, fill=bg, outline=border, width=1)
    draw.text((x0 + 8, y + 3), text, fill=fg, font=F_PILL)


def draw_scrolling_code_strip(frame, x, y, w, h, code_lines, frac, accent_col, is_active, frame_idx):
    strip = Image.new("RGB", (w, h), WHITE)
    d = ImageDraw.Draw(strip)
    n = len(code_lines)
    if n == 0 or frac <= 0.0:
        d.text((14, h // 2 - 7), "<!-- Waiting for vision encoder... -->", fill=LINE_NUM, font=F_CODE)
        frame.paste(strip, (x, y))
        return
    line_h = 15
    cur_f = frac * max(n - 1, 1)
    cur_idx = int(cur_f)
    sub_scroll = (cur_f - cur_idx) * line_h
    anchor_y = h - 22
    for offset in range(-7, 2):
        li = cur_idx + offset
        if 0 <= li < n:
            ln_no, txt = code_lines[li]
            py = int(anchor_y + offset * line_h - sub_scroll)
            if -line_h <= py <= h:
                d.text((10, py), f"{ln_no:4d}", fill=LINE_NUM, font=F_CODE)
                disp = txt if not (li == cur_idx and is_active and frac < 0.999) else txt[:max(4, int(len(txt) * max(0.25, cur_f - cur_idx)))]
                col = accent_col if disp.lstrip(" ").startswith("<") else INK_SEC
                d.text((42, py), disp[:54], fill=col, font=F_CODE)
                if li == cur_idx and is_active and (frame_idx // 5) % 2 == 0:
                    tw = int(d.textlength(disp[:54], font=F_CODE))
                    d.rectangle([42 + tw + 1, py + 1, 42 + tw + 3, py + 12], fill=accent_col)
    arr = np.asarray(strip, dtype=np.float32)
    for row in range(24):
        a = row / 24.0
        arr[row] = arr[row] * a + 255.0 * (1.0 - a)
    for row in range(16):
        a = row / 16.0
        arr[h - 1 - row] = arr[h - 1 - row] * a + 255.0 * (1.0 - a)
    frame.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), (x, y))


def paste_cursor(frame, canvas_x, canvas_y, cx, cy, halo_rgb, pulse):
    px, py = int(round(canvas_x + cx)), int(round(canvas_y + cy))
    ov = Image.new("RGBA", (36, 36), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    r = 6 + 3.5 * (0.5 + 0.5 * math.sin(pulse))
    alpha = int(70 - 30 * (0.5 + 0.5 * math.sin(pulse)))
    od.ellipse([18 - r, 18 - r, 18 + r, 18 + r], fill=(*halo_rgb, alpha), outline=(*halo_rgb, min(180, alpha + 70)), width=1)
    frame.paste(ov, (px - 18, py - 18), ov)
    frame.paste(CURSOR_IMG, (px - CURSOR_TIP[0], py - CURSOR_TIP[1]), CURSOR_IMG)


def render_case(cfg: dict, official_logo: Image.Image | None, flash_logo_hdr: Image.Image | None = None, flash_logo_card: Image.Image | None = None) -> list[np.ndarray]:
    tile = 316
    orig_img = fit_on_white(Path(cfg["input_img"]), box_size=tile)
    fl_stages = parse_svg_progressive_with_cursor(Path(cfg["fl_svg"]), n_stages=56, size=tile)
    off_stages = parse_svg_progressive_with_cursor(Path(cfg["off_svg"]), n_stages=56, size=tile)
    fl_code = prepare_svg_code_lines(Path(cfg["fl_svg"]))
    off_code = prepare_svg_code_lines(Path(cfg["off_svg"]))

    fl_pre, fl_tot = cfg["fl_prefill_s"], cfg["fl_wall_s"]
    off_pre, off_tot = cfg["off_prefill_s"], cfg["off_wall_s"]
    fl_toks, off_toks = cfg["fl_tokens"], cfg["off_tokens"]
    fl_tps, off_tps = cfg["fl_tps"], cfg["off_tps"]
    fl_vram_str, off_vram_str = cfg["fl_vram_str"], cfg["off_vram_str"]

    base_pace = 1.0 if fl_tot <= 4.0 else 2.0
    phase1_end = min(off_tot, fl_tot + (1.0 if base_pace == 1.0 else 0.9))
    sim_times = [(0.0, base_pace)] * int(0.35 * FPS)
    t = 0.0
    while t < phase1_end:
        sim_times.append((t, base_pace))
        t += base_pace / FPS
    if off_tot > phase1_end:
        rem = off_tot - phase1_end
        n_ff = int(3.2 * FPS)
        for i in range(1, n_ff + 1):
            sim_times.append((phase1_end + rem * (i / n_ff), rem / 3.2))
    sim_times.extend([(off_tot, 0.0)] * int(2.5 * FPS))

    speed_ratio = off_tot / max(fl_tot, 0.1)
    vram_saved = (1.0 - (cfg["fl_vram_gb"] / max(cfg["off_vram_gb"], 0.1))) * 100.0
    cw, gap, card_y0, card_y1, code_y0, img_y = 398, 19, 92, 586, 472, 140
    code_h = card_y1 - code_y0 - 2
    xs = [24, 24 + cw + gap, 24 + 2 * (cw + gap)]
    frames = []

    for f_idx, (sim_t, pace) in enumerate(sim_times):
        frame = Image.new("RGB", (W, H), WHITE)
        draw = ImageDraw.Draw(frame)

        if flash_logo_hdr is not None:
            frame.paste(flash_logo_hdr, (24, 14), flash_logo_hdr)
            draw.text((60, 15), "Unlimited-SVG-Flash", fill=INK, font=F_HEADER)
            hw = int(draw.textlength("Unlimited-SVG-Flash", font=F_HEADER))
            draw.text((70 + hw, 20), f"  |   {cfg['case_tag']}  ·  {cfg['title']}", fill=INK_SEC, font=F_HEADER_SUB)
        else:
            draw.rectangle([24, 17, 28, 41], fill=TEAL)
            draw.text((38, 15), "Unlimited-SVG-Flash", fill=INK, font=F_HEADER)
            hw = int(draw.textlength("Unlimited-SVG-Flash", font=F_HEADER))
            draw.text((48 + hw, 20), f"  |   {cfg['case_tag']}  ·  {cfg['title']}", fill=INK_SEC, font=F_HEADER_SUB)

        if pace == 0.0:
            p_txt, p_bg, p_fg = "Complete", TRACK, INK_SEC
        elif pace <= 1.05:
            p_txt, p_bg, p_fg = "1.0x Real-Time", TEAL_BG, TEAL_TXT
        elif pace <= 2.1:
            p_txt, p_bg, p_fg = "2.0x Playback", TEAL_BG, TEAL_TXT
        else:
            p_txt, p_bg, p_fg = (f"{pace:.0f}x Fast-Forward" if pace >= 10 else f"{pace:.1f}x Fast-Forward"), AMBER_BG, AMBER_TXT
        draw_pill(draw, W - 24, 18, p_txt, p_bg, DIVIDER, p_fg)
        draw.line([24, 56, W - 24, 56], fill=DIVIDER, width=1)

        draw.text((xs[0] + 2, 70), "01   ORIGINAL INPUT", fill=MUTED, font=F_MICRO)
        draw.text((xs[1] + 2, 70), "02   UNLIMITED-SVG-FLASH  (OURS · 6GB)", fill=TEAL_TXT, font=F_MICRO)
        draw.text((xs[2] + 2, 70), "03   OFFICIAL BF16  (BAIDU ERNIE)", fill=MUTED, font=F_MICRO)

        # Card 1: Original
        x1 = xs[0]
        draw.rounded_rectangle([x1, card_y0, x1 + cw, card_y1], radius=12, fill=WHITE, outline=BORDER, width=1)
        draw.text((x1 + 16, card_y0 + 13), "Original", fill=INK, font=F_CARD_TITLE)
        draw_pill(draw, x1 + cw - 14, card_y0 + 11, "2048px Input", TRACK, BORDER, INK_SEC)
        draw.line([x1 + 1, card_y0 + 42, x1 + cw - 1, card_y0 + 42], fill=DIVIDER, width=1)
        frame.paste(orig_img, (x1 + (cw - tile) // 2, img_y))
        draw.line([x1 + 1, code_y0, x1 + cw - 1, code_y0], fill=DIVIDER, width=1)
        draw.text((x1 + 16, code_y0 + 10), "MEASURED ON RTX 4090", fill=MUTED, font=F_MICRO)
        col_w = (cw - 32) // 3
        for mi, (mk, mv, ms) in enumerate([
            ("Peak VRAM", fl_vram_str, f"-{vram_saved:.0f}% vs {off_vram_str}"),
            ("Throughput", f"{fl_tps:.0f} t/s", f"{fl_tps/max(off_tps,1):.1f}x vs {off_tps:.0f}"),
            ("Wall Time", f"{fl_tot:.2f}s", f"{speed_ratio:.1f}x vs {off_tot:.1f}s"),
        ]):
            mx = x1 + 16 + mi * col_w
            draw.text((mx, code_y0 + 34), mk, fill=MUTED, font=F_METRIC_K)
            draw.text((mx, code_y0 + 52), mv, fill=TEAL_TXT, font=F_METRIC_V)
            draw.text((mx, code_y0 + 74), ms, fill=INK_SEC, font=F_PILL)

        # Card 2: Flash (Middle)
        x2 = xs[1]
        fl_done = sim_t >= fl_tot - 1e-4
        fl_frac = 0.0 if sim_t < fl_pre else min((sim_t - fl_pre) / max(fl_tot - fl_pre, 0.01), 1.0)
        fl_active = (sim_t >= fl_pre) and (not fl_done)
        draw.rounded_rectangle([x2, card_y0, x2 + cw, card_y1], radius=12, fill=WHITE, outline=TEAL_BRIGHT if fl_done else BORDER, width=2 if fl_done else 1)
        if flash_logo_card is not None:
            frame.paste(flash_logo_card, (x2 + 12, card_y0 + 9), flash_logo_card)
            draw.text((x2 + 42, card_y0 + 13), "Unlimited-SVG-Flash", fill=INK, font=F_CARD_TITLE)
        else:
            draw.ellipse([x2 + 16, card_y0 + 17, x2 + 24, card_y0 + 25], fill=TEAL_BRIGHT)
            draw.text((x2 + 30, card_y0 + 13), "Unlimited-SVG-Flash", fill=INK, font=F_CARD_TITLE)
        draw_pill(draw, x2 + cw - 14, card_y0 + 11, f"{fl_vram_str} · 6GB Safe", TEAL_BG, TEAL_BD, TEAL_TXT)
        draw.line([x2 + 1, card_y0 + 42, x2 + cw - 1, card_y0 + 42], fill=DIVIDER, width=1)
        fl_img, (fl_cx, fl_cy) = sample_stage_and_cursor(fl_stages, fl_frac)
        ix2 = x2 + (cw - tile) // 2
        frame.paste(fl_img, (ix2, img_y))
        if fl_active:
            paste_cursor(frame, ix2, img_y, fl_cx, fl_cy, TEAL_BRIGHT, f_idx * 0.45)
        draw.line([x2 + 1, code_y0, x2 + cw - 1, code_y0], fill=DIVIDER, width=1)
        draw_scrolling_code_strip(frame, x2 + 2, code_y0 + 1, cw - 4, code_h - 1, fl_code, fl_frac, TEAL_TXT, fl_active, f_idx)
        draw.rounded_rectangle([x2, 594, x2 + cw, 598], radius=2, fill=TRACK)
        if fl_frac > 0:
            draw.rounded_rectangle([x2, 594, x2 + max(4, int(cw * fl_frac)), 598], radius=2, fill=TEAL)
        if fl_done:
            draw.text((x2 + 2, 603), f"Done in {fl_tot:.2f}s ({speed_ratio:.1f}x faster)  ·  {fl_toks:,} tok", fill=TEAL_TXT, font=F_FOOT_B)
        elif sim_t < fl_pre:
            draw.text((x2 + 2, 603), f"GPU Vision Encode ({fl_vram_str})...", fill=TEAL_TXT, font=F_FOOT)
        else:
            draw.text((x2 + 2, 603), f"{min(sim_t, fl_tot):.1f}s  ·  {int(round(fl_frac*fl_toks)):,} / {fl_toks:,} tok", fill=INK_SEC, font=F_FOOT)
        rt = f"{fl_tps:.0f} tok/s"
        draw.text((x2 + cw - int(draw.textlength(rt, font=F_FOOT_B)) - 2, 603), rt, fill=TEAL_TXT, font=F_FOOT_B)

        # Card 3: Official (Right, with Logo)
        x3 = xs[2]
        off_done = sim_t >= off_tot - 1e-4
        off_frac = 0.0 if sim_t < off_pre else min((sim_t - off_pre) / max(off_tot - off_pre, 0.01), 1.0)
        off_active = (sim_t >= off_pre) and (not off_done)
        draw.rounded_rectangle([x3, card_y0, x3 + cw, card_y1], radius=12, fill=WHITE, outline=BORDER, width=1)
        if official_logo is not None:
            frame.paste(official_logo, (x3 + 14, card_y0 + 12), official_logo)
        else:
            draw.text((x3 + 16, card_y0 + 13), "Official BF16", fill=INK, font=F_CARD_TITLE)
        draw_pill(draw, x3 + cw - 14, card_y0 + 11, f"{off_vram_str} · OOM on 6GB", CORAL_BG, CORAL_BD, CORAL_TXT)
        draw.line([x3 + 1, card_y0 + 42, x3 + cw - 1, card_y0 + 42], fill=DIVIDER, width=1)
        off_img, (off_cx, off_cy) = sample_stage_and_cursor(off_stages, off_frac)
        ix3 = x3 + (cw - tile) // 2
        frame.paste(off_img, (ix3, img_y))
        if off_active:
            paste_cursor(frame, ix3, img_y, off_cx, off_cy, BLUE_ACCENT, f_idx * 0.45)
        draw.line([x3 + 1, code_y0, x3 + cw - 1, code_y0], fill=DIVIDER, width=1)
        draw_scrolling_code_strip(frame, x3 + 2, code_y0 + 1, cw - 4, code_h - 1, off_code, off_frac, BLUE_ACCENT, off_active, f_idx)
        draw.rounded_rectangle([x3, 594, x3 + cw, 598], radius=2, fill=TRACK)
        if off_frac > 0:
            draw.rounded_rectangle([x3, 594, x3 + max(4, int(cw * off_frac)), 598], radius=2, fill=CORAL)
        if off_done:
            draw.text((x3 + 2, 603), f"Done in {off_tot:.2f}s  ·  {off_toks:,} tok", fill=INK, font=F_FOOT)
        elif sim_t < off_pre:
            draw.text((x3 + 2, 603), f"Encoding 2048px ({off_vram_str} spike)...", fill=CORAL_TXT, font=F_FOOT)
        else:
            draw.text((x3 + 2, 603), f"{min(sim_t, off_tot):.1f}s  ·  {int(round(off_frac*off_toks)):,} / {off_toks:,} tok", fill=INK_SEC, font=F_FOOT)
        rt3 = f"{off_tps:.0f} tok/s"
        draw.text((x3 + cw - int(draw.textlength(rt3, font=F_FOOT)) - 2, 603), rt3, fill=MUTED, font=F_FOOT)

        frames.append(np.asarray(frame, dtype=np.uint8))
    return frames


def save_gif_and_mp4(frames, out_mp4: Path, out_gif: Path, gif_width: int = 960, gif_fps: int = 10):
    writer = imageio_ffmpeg.write_frames(str(out_mp4), (W, H), fps=FPS, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8, macro_block_size=16)
    writer.send(None)
    for f in frames:
        writer.send(f)
    writer.close()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    pal = out_gif.with_suffix(".palette.png")
    vf_gen = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,palettegen=max_colors=224:stats_mode=diff"
    vf_use = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3"
    subprocess.run([ff, "-y", "-i", str(out_mp4), "-vf", vf_gen, str(pal)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([ff, "-y", "-i", str(out_mp4), "-i", str(pal), "-lavfi", vf_use, str(out_gif)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pal.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description="Render pure-white vista-style cursor + scrolling-code comparison GIFs")
    ap.add_argument("--config", required=True, help="JSON list of case specs")
    ap.add_argument("--logo", default=None, help="Optional official logo PNG for column 3")
    ap.add_argument("--flash-logo", default="assets/logo.png", help="Flash icon PNG for header & column 2")
    ap.add_argument("--out-dir", default="assets")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logo = load_logo(Path(args.logo) if args.logo else None)
    fl_hdr = load_logo(Path(args.flash_logo), target_h=28) if args.flash_logo else None
    fl_card = load_logo(Path(args.flash_logo), target_h=24) if args.flash_logo else None
    cases = json.loads(Path(args.config).read_text(encoding="utf-8"))

    all_frames = []
    for cfg in cases:
        frames = render_case(cfg, logo, fl_hdr, fl_card)
        all_frames.extend(frames)
        save_gif_and_mp4(frames, out_dir / f"{cfg['id']}.mp4", out_dir / f"{cfg['id']}.gif")

    comb_mp4 = out_dir / "comparison_official_vs_flash.mp4"
    writer = imageio_ffmpeg.write_frames(str(comb_mp4), (W, H), fps=FPS, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8, macro_block_size=16)
    writer.send(None)
    for f in all_frames:
        writer.send(f)
    writer.close()
    print(f"Saved combined HD MP4 -> {comb_mp4}")


if __name__ == "__main__":
    main()
