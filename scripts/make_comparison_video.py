#!/usr/bin/env python3
"""
Generate pure-white minimalist side-by-side comparison GIFs & combined HD MP4:
  - Top-left compact card: Original input thumbnail + case & speedup metrics
  - Middle hero canvas:    Official BF16 (baidu/Unlimited-SVG) progressive SVG draw
  - Right hero canvas:     Unlimited-SVG-Flash progressive SVG draw

Usage:
  python scripts/make_comparison_video.py --data-root ./benchmark_artifacts --out-dir ./assets
"""
import argparse
import json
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

W, H = 1200, 528
FPS = 20

WHITE = (255, 255, 255)
INK = (24, 24, 27)
INK_SEC = (82, 82, 91)
MUTED = (148, 163, 184)
BORDER = (228, 228, 231)
DIVIDER = (241, 245, 249)
TRACK = (241, 245, 249)
CORAL = (239, 68, 68)
CORAL_BG = (254, 242, 242)
CORAL_BD = (254, 202, 202)
CORAL_TXT = (220, 38, 38)
TEAL = (13, 148, 136)
TEAL_BRIGHT = (20, 184, 166)
TEAL_BG = (240, 253, 250)
TEAL_BD = (153, 246, 228)
TEAL_TXT = (15, 118, 110)
AMBER_BG = (255, 251, 235)
AMBER_TXT = (180, 83, 9)


def load_font(size: int, weight: str = "regular"):
    paths = {
        "bold": ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
        "medium": ["/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
        "regular": ["/usr/share/fonts/opentype/noto/NotoSansCJK-DemiLight.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    }
    for p in paths.get(weight, paths["regular"]):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_TITLE = load_font(17, "bold")
F_SUB = load_font(13, "medium")
F_PILL = load_font(11, "medium")
F_LABEL = load_font(11, "bold")
F_METRIC_K = load_font(11, "regular")
F_METRIC_V = load_font(13, "bold")
F_FOOT = load_font(12, "medium")
F_FOOT_B = load_font(12, "bold")


def fit_on_white(image_path: Path, box_size: int) -> Image.Image:
    with Image.open(image_path) as im:
        im = flatten_alpha(ImageOps.exif_transpose(im))
        im.thumbnail((box_size, box_size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (box_size, box_size), WHITE)
        canvas.paste(im, ((box_size - im.width) // 2, (box_size - im.height) // 2))
        return canvas


def parse_svg_progressive_stages(svg_path: Path, n_stages: int = 48, size: int = 384):
    raw = svg_path.read_text(encoding="utf-8")
    if not re.search(r"<svg\b.*?</svg>", raw, re.DOTALL):
        return [(0.0, Image.new("RGB", (size, size), WHITE)), (1.0, render_svg_to_pil(raw, size=size))]
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    try:
        root = ET.fromstring(raw)
    except Exception:
        return [(0.0, Image.new("RGB", (size, size), WHITE)), (1.0, render_svg_to_pil(raw, size=size))]

    skip_tags = {"svg", "g", "defs", "linearGradient", "radialGradient", "stop", "clipPath", "mask", "style"}
    local_tag = lambda el: el.tag.split("}")[-1]
    leaves = [el for el in root.iter() if local_tag(el) not in skip_tags]
    total_leaves = max(len(leaves), 1)
    leaf_lens = [max(len(ET.tostring(el, encoding="unicode")), 10) for el in leaves]
    cum = np.cumsum(leaf_lens) / sum(leaf_lens)

    stages = [(0.0, Image.new("RGB", (size, size), WHITE))]
    prev_k = 0
    for s in range(1, n_stages + 1):
        k = max(1, min(int(np.searchsorted(cum, s / n_stages, side="right")), total_leaves))
        if k == prev_k and s < n_stages:
            continue
        prev_k = k
        r_copy = ET.fromstring(raw)
        leaves_copy = [el for el in r_copy.iter() if local_tag(el) not in skip_tags]
        parent_map = {c: p for p in r_copy.iter() for c in p}
        for el in leaves_copy[k:]:
            p = parent_map.get(el)
            if p is not None:
                try:
                    p.remove(el)
                except ValueError:
                    pass
        stages.append((float(cum[k - 1]), render_svg_to_pil(ET.tostring(r_copy, encoding="unicode"), size=size)))
    stages.append((1.0, render_svg_to_pil(raw, size=size)))
    return stages


def get_stage_img(stages, frac: float) -> Image.Image:
    if frac <= 0.0:
        return stages[0][1]
    if frac >= 1.0:
        return stages[-1][1]
    best = stages[0][1]
    for f, im in stages:
        if f <= frac:
            best = im
        else:
            break
    return best


def draw_pill(draw: ImageDraw.ImageDraw, right_x: int, y: int, text: str, bg, border, fg):
    pw = int(draw.textlength(text, font=F_PILL)) + 18
    x0 = right_x - pw
    draw.rounded_rectangle([x0, y, right_x, y + 24], radius=12, fill=bg, outline=border, width=1)
    draw.text((x0 + 9, y + 4), text, fill=fg, font=F_PILL)


def render_case_frames(cfg: dict) -> list[np.ndarray]:
    orig_thumb = fit_on_white(cfg["input_img"], box_size=184)
    off_stages = parse_svg_progressive_stages(cfg["off_svg"], n_stages=48, size=384)
    fl_stages = parse_svg_progressive_stages(cfg["fl_svg"], n_stages=48, size=384)

    off_pre, off_tot = cfg["off_prefill_s"], cfg["off_wall_s"]
    fl_pre, fl_tot = cfg["fl_prefill_s"], cfg["fl_wall_s"]
    off_toks, fl_toks = cfg["off_tokens"], cfg["fl_tokens"]
    off_tps, fl_tps = cfg["off_tps"], cfg["fl_tps"]
    off_vram_str, fl_vram_str = cfg["off_vram_str"], cfg["fl_vram_str"]

    base_pace = 1.0 if fl_tot <= 4.0 else 2.0
    phase1_end = min(off_tot, fl_tot + (1.2 if base_pace == 1.0 else 1.0))

    sim_times = [(0.0, base_pace)] * int(0.35 * FPS)
    t = 0.0
    while t < phase1_end:
        sim_times.append((t, base_pace))
        t += base_pace / FPS
    if off_tot > phase1_end:
        rem = off_tot - phase1_end
        ff_dur = 3.0
        n_ff = int(ff_dur * FPS)
        for i in range(1, n_ff + 1):
            sim_times.append((phase1_end + rem * (i / n_ff), rem / ff_dur))
    sim_times.extend([(off_tot, 0.0)] * int(2.5 * FPS))

    speed_ratio = off_tot / max(fl_tot, 0.1)
    vram_saved = (1.0 - (cfg["fl_vram_gb"] / max(cfg["off_vram_gb"], 0.1))) * 100.0
    frames = []

    for sim_t, pace in sim_times:
        frame = Image.new("RGB", (W, H), WHITE)
        draw = ImageDraw.Draw(frame)

        # Left compact Original card (top-left) + editorial stats
        lx, lw = 24, 204
        draw.text((lx + 2, 22), "Original", fill=INK, font=F_SUB)
        draw.text((lx + lw - int(draw.textlength("Input", font=F_PILL)), 25), "Input", fill=MUTED, font=F_PILL)
        draw.rounded_rectangle([lx, 50, lx + lw, 254], radius=12, fill=WHITE, outline=BORDER, width=1)
        frame.paste(orig_thumb, (lx + (lw - 184) // 2, 60))

        draw.text((lx + 2, 274), cfg["case_tag"], fill=MUTED, font=F_LABEL)
        draw.text((lx + 2, 294), cfg["title"], fill=INK, font=F_SUB)
        draw.line([lx, 324, lx + lw, 324], fill=DIVIDER, width=1)

        specs = [
            ("Peak VRAM", fl_vram_str, f"-{vram_saved:.0f}% vs {off_vram_str}"),
            ("Throughput", f"{fl_tps:.0f} tok/s", f"{fl_tps/max(off_tps,1):.1f}x vs {off_tps:.0f} t/s"),
            ("Wall Time", f"{fl_tot:.2f}s", f"{speed_ratio:.1f}x vs {off_tot:.1f}s"),
        ]
        sy = 336
        for k_txt, v_txt, sub_txt in specs:
            draw.text((lx + 2, sy), k_txt, fill=MUTED, font=F_METRIC_K)
            draw.text((lx + 2, sy + 14), v_txt, fill=TEAL_TXT, font=F_METRIC_V)
            vw = int(draw.textlength(v_txt, font=F_METRIC_V))
            draw.text((lx + 8 + vw, sy + 16), sub_txt, fill=INK_SEC, font=F_PILL)
            sy += 44

        if pace == 0.0:
            p_txt, p_bg, p_fg = "Complete", DIVIDER, INK_SEC
        elif pace <= 1.05:
            p_txt, p_bg, p_fg = "1.0x Real-Time", TEAL_BG, TEAL_TXT
        elif pace <= 2.1:
            p_txt, p_bg, p_fg = "2.0x Playback", TEAL_BG, TEAL_TXT
        else:
            p_txt, p_bg, p_fg = (f"{pace:.0f}x Fast-Forward" if pace >= 10 else f"{pace:.1f}x Fast-Forward"), AMBER_BG, AMBER_TXT
        pw = int(draw.textlength(p_txt, font=F_PILL)) + 16
        draw.rounded_rectangle([lx, 478, lx + pw, 500], radius=11, fill=p_bg)
        draw.text((lx + 8, 482), p_txt, fill=p_fg, font=F_PILL)

        # Middle: Official BF16
        mx, mw = 256, 450
        off_done = sim_t >= off_tot - 1e-4
        off_frac = 0.0 if sim_t < off_pre else min((sim_t - off_pre) / max(off_tot - off_pre, 0.01), 1.0)
        draw.text((mx + 2, 20), "Official BF16", fill=INK, font=F_TITLE)
        draw_pill(draw, mx + mw, 21, f"{off_vram_str} · OOM on 6GB", CORAL_BG, CORAL_BD, CORAL_TXT)
        draw.rounded_rectangle([mx, 50, mx + mw, 454], radius=14, fill=WHITE, outline=BORDER, width=1)
        frame.paste(get_stage_img(off_stages, off_frac), (mx + (mw - 384) // 2, 60))
        draw.rounded_rectangle([mx, 468, mx + mw, 473], radius=2, fill=TRACK)
        if off_frac > 0:
            draw.rounded_rectangle([mx, 468, mx + max(4, int(mw * off_frac)), 473], radius=2, fill=CORAL)
        left_s = f"Done in {off_tot:.2f}s  ·  {off_toks:,} tokens" if off_done else (
            "Encoding 2048px (14.1 GB spike)..." if sim_t < off_pre else f"{min(sim_t, off_tot):.1f}s  ·  {int(round(off_frac*off_toks)):,} / {off_toks:,} tok"
        )
        draw.text((mx + 2, 482), left_s, fill=INK if off_done else (CORAL_TXT if sim_t < off_pre else INK_SEC), font=F_FOOT)
        r_s = f"{off_tps:.1f} tok/s"
        draw.text((mx + mw - int(draw.textlength(r_s, font=F_FOOT)), 482), r_s, fill=MUTED, font=F_FOOT)

        # Right: Unlimited-SVG-Flash
        rx, rw = 728, 450
        fl_done = sim_t >= fl_tot - 1e-4
        fl_frac = 0.0 if sim_t < fl_pre else min((sim_t - fl_pre) / max(fl_tot - fl_pre, 0.01), 1.0)
        draw.ellipse([rx + 2, 26, rx + 11, 35], fill=TEAL_BRIGHT)
        draw.text((rx + 18, 20), "Unlimited-SVG-Flash", fill=INK, font=F_TITLE)
        draw_pill(draw, rx + rw, 21, f"{fl_vram_str} · 6GB Safe", TEAL_BG, TEAL_BD, TEAL_TXT)
        draw.rounded_rectangle([rx, 50, rx + rw, 454], radius=14, fill=WHITE, outline=TEAL_BRIGHT if fl_done else BORDER, width=2 if fl_done else 1)
        frame.paste(get_stage_img(fl_stages, fl_frac), (rx + (rw - 384) // 2, 60))
        draw.rounded_rectangle([rx, 468, rx + rw, 473], radius=2, fill=TRACK)
        if fl_frac > 0:
            draw.rounded_rectangle([rx, 468, rx + max(4, int(rw * fl_frac)), 473], radius=2, fill=TEAL)
        if fl_done:
            draw.text((rx + 2, 482), f"Done in {fl_tot:.2f}s  ({speed_ratio:.1f}x faster)  ·  {fl_toks:,} tok", fill=TEAL_TXT, font=F_FOOT_B)
        elif sim_t < fl_pre:
            draw.text((rx + 2, 482), f"GPU Vision Encode ({fl_vram_str})...", fill=TEAL_TXT, font=F_FOOT)
        else:
            draw.text((rx + 2, 482), f"{min(sim_t, fl_tot):.1f}s  ·  {int(round(fl_frac*fl_toks)):,} / {fl_toks:,} tok", fill=INK_SEC, font=F_FOOT)
        r_s = f"{fl_tps:.1f} tok/s"
        draw.text((rx + rw - int(draw.textlength(r_s, font=F_FOOT_B)), 482), r_s, fill=TEAL_TXT, font=F_FOOT_B)

        frames.append(np.asarray(frame, dtype=np.uint8))
    return frames


def save_gif_and_mp4(frames: list, out_mp4: Path, out_gif: Path, gif_width: int = 960, gif_fps: int = 10):
    writer = imageio_ffmpeg.write_frames(
        str(out_mp4), (W, H), fps=FPS, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8, macro_block_size=16,
    )
    writer.send(None)
    for f in frames:
        writer.send(f)
    writer.close()

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    pal = out_gif.with_suffix(".palette.png")
    vf_gen = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff"
    vf_use = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3"
    subprocess.run([ff, "-y", "-i", str(out_mp4), "-vf", vf_gen, str(pal)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([ff, "-y", "-i", str(out_mp4), "-i", str(pal), "-lavfi", vf_use, str(out_gif)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pal.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description="Render pure-white Official BF16 vs Unlimited-SVG-Flash comparison GIFs")
    ap.add_argument("--config", required=True, help="JSON file describing cases (input_img, off_svg, fl_svg, timings)")
    ap.add_argument("--out-dir", default="assets")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path(args.config).read_text(encoding="utf-8"))

    all_frames = []
    for cfg in cases:
        cfg["input_img"] = Path(cfg["input_img"])
        cfg["off_svg"] = Path(cfg["off_svg"])
        cfg["fl_svg"] = Path(cfg["fl_svg"])
        frames = render_case_frames(cfg)
        all_frames.extend(frames)
        save_gif_and_mp4(frames, out_dir / f"{cfg['id']}.mp4", out_dir / f"{cfg['id']}.gif")

    comb_mp4 = out_dir / "comparison_official_vs_flash.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(comb_mp4), (W, H), fps=FPS, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8, macro_block_size=16,
    )
    writer.send(None)
    for f in all_frames:
        writer.send(f)
    writer.close()
    print(f"Saved combined HD MP4 -> {comb_mp4}")


if __name__ == "__main__":
    main()
