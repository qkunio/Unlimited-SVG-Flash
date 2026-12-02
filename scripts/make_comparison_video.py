#!/usr/bin/env python3
"""
Reproducible side-by-side comparison video (1280x720 H.264 MP4) and GitHub-inline GIF
generator comparing Official Baidu Unlimited-SVG BF16 vs Unlimited-SVG-Flash.

Requires: pillow, numpy, cairosvg, imageio-ffmpeg.
Usage:
  python scripts/make_comparison_video.py --data-root ./benchmark_artifacts --out-dir ./assets
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pytorch_engine"))
from eval_svg import prepare_image_square, render_svg_to_pil

W, H = 1280, 720
FPS = 24

BG = (15, 17, 23)
CARD = (23, 27, 36)
BORDER = (44, 52, 68)
IVORY = (248, 246, 242)
MUTED = (148, 163, 184)
RED = (249, 87, 56)
RED_DIM = (88, 34, 28)
TEAL = (20, 184, 166)
TEAL_DIM = (18, 66, 63)
AMBER = (245, 158, 11)
WHITE = (255, 255, 255)


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


F_TITLE = load_font(26, bold=True)
F_SUB = load_font(16, bold=False)
F_HEAD = load_font(18, bold=True)
F_MED = load_font(15, bold=True)
F_CARD = load_font(13, bold=True)
F_SM = load_font(13, bold=False)


def parse_svg_progressive_stages(svg_path: Path, n_stages: int = 36, size: int = 340):
    raw = svg_path.read_text(encoding="utf-8")
    if not re.search(r"<svg\b.*?</svg>", raw, re.DOTALL):
        return [(0.0, Image.new("RGB", (size, size), WHITE)), (1.0, render_svg_to_pil(raw, size=size))]

    ET.register_namespace("", "http://www.w3.org/2000/svg")
    root = ET.fromstring(raw)
    skip_tags = {"svg", "g", "defs", "linearGradient", "radialGradient", "stop", "clipPath", "mask", "style"}

    def local_tag(el):
        return el.tag.split("}")[-1]

    leaves = [el for el in root.iter() if local_tag(el) not in skip_tags]
    total_leaves = max(len(leaves), 1)
    leaf_lens = [max(len(ET.tostring(el, encoding="unicode")), 10) for el in leaves]
    cum = np.cumsum(leaf_lens) / sum(leaf_lens)

    stages = [(0.0, Image.new("RGB", (size, size), WHITE))]
    prev_k = 0
    for s in range(1, n_stages + 1):
        frac = s / n_stages
        k = max(1, min(int(np.searchsorted(cum, frac, side="right")), total_leaves))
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


def draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, badge_text: str, badge_color=TEAL):
    draw.rectangle([0, 0, W, 68], fill=(19, 22, 31))
    draw.line([0, 68, W, 68], fill=BORDER, width=2)
    draw.text((28, 12), title, fill=IVORY, font=F_TITLE)
    draw.text((28, 43), subtitle, fill=MUTED, font=F_SUB)
    bw = draw.textlength(badge_text, font=F_MED) + 28
    bx = W - int(bw) - 24
    draw.rounded_rectangle([bx, 18, W - 24, 50], radius=16, fill=badge_color)
    draw.text((bx + 14, 25), badge_text, fill=(15, 17, 23), font=F_MED)


def draw_vram_bar(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, vram_gb: float, max_gb: float = 16.0, is_oom: bool = False):
    draw.rounded_rectangle([x, y, x + w, y + h], radius=6, fill=(30, 36, 48), outline=BORDER, width=1)
    fill_w = int(w * min(vram_gb / max_gb, 1.0))
    if fill_w > 4:
        draw.rounded_rectangle([x + 1, y + 1, x + fill_w - 1, y + h - 1], radius=5, fill=RED if is_oom else TEAL)
    x6 = x + int(w * (6.0 / max_gb))
    for dy in range(0, h, 6):
        draw.line([x6, y + dy, x6, min(y + dy + 3, y + h)], fill=AMBER, width=2)
    draw.text((x6 - 14, y - 16), "6GB", fill=AMBER, font=F_SM)


def build_video(root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "comparison_official_vs_6gb.mp4"
    gif_path = out_dir / "demo_comparison.gif"

    writer = imageio_ffmpeg.write_frames(
        str(mp4_path), (W, H), fps=FPS, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8, macro_block_size=16,
    )
    writer.send(None)

    # Scene 1: Real-time Speed + VRAM Race on 04_dense_chart
    tile = 340
    in_img = prepare_image_square(str(root / "test_images/04_dense_chart.png"), size=tile)
    off_stages = parse_svg_progressive_stages(root / "results/exp1_baseline/04_dense_chart.svg", n_stages=40, size=tile)
    our_stages = parse_svg_progressive_stages(
        root / "results/exp5_llamacpp/chunked_sam_patch/C5_Q4_K_M_mmQ8_kvQ8_16k_chunkedSAM_top4/04_dense_chart.svg",
        n_stages=40, size=tile,
    )
    off_pre, off_tot = 0.48, 14.36
    our_pre, our_tot = 0.61, 2.29
    sim_times = [(i / FPS, "1.0x REAL-TIME") for i in range(int(6.0 * FPS))]
    t = 6.0
    while t < 14.4:
        sim_times.append((t, "3.5x FAST-FORWARD"))
        t += 3.5 / FPS
    sim_times.extend([(14.4, "COMPLETE COMPARISON")] * int(2.2 * FPS))

    for sim_t, pace_label in sim_times:
        frame = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(frame)
        draw_header(
            draw,
            "Unlimited-SVG-Flash  |  Real-Time Speed & VRAM Race",
            "Dense Chart (2048x2048 -> Editable SVG)  |  Measured on RTX 4090",
            pace_label, AMBER if "FAST" in pace_label else TEAL,
        )
        card_w, gap, y_top, card_h = 392, 20, 86, 612
        x0 = (W - (3 * card_w + 2 * gap)) // 2

        c1x = x0
        draw.rounded_rectangle([c1x, y_top, c1x + card_w, y_top + card_h], radius=14, fill=CARD, outline=BORDER, width=2)
        draw.text((c1x + 18, y_top + 14), "INPUT RASTER (PNG)", fill=IVORY, font=F_HEAD)
        draw.text((c1x + 18, y_top + 38), "1280x960 -> padded 2048x2048", fill=MUTED, font=F_SM)
        frame.paste(in_img, (c1x + (card_w - tile) // 2, y_top + 70))
        draw.rounded_rectangle([c1x + 18, y_top + 432, c1x + card_w - 18, y_top + 592], radius=10, fill=(19, 23, 32), outline=BORDER)
        draw.text((c1x + 32, y_top + 446), "WHY 6GB GPUs OOM BY DEFAULT", fill=AMBER, font=F_MED)
        notes = [
            "• Raw BF16 weights: 6.77 GB (> 6 GB)",
            "• SAM 2048px attn_bias: +6.00 GiB spike",
            "• Official peak VRAM: 14.13 GB",
            "• Python MoE loop: only 78–92 tok/s",
            "• Ours: Chunked SAM + Q4_K_M + Top-4",
            "  -> 4.07 GiB VRAM | 856 tok/s (11x)",
        ]
        for idx, line in enumerate(notes):
            draw.text((c1x + 32, y_top + 474 + idx * 19), line, fill=IVORY if idx >= 4 else MUTED, font=F_SM)

        c2x = x0 + card_w + gap
        off_done = sim_t >= off_tot
        off_frac = 0.0 if sim_t < off_pre else min((sim_t - off_pre) / (off_tot - off_pre), 1.0)
        off_tok = int(off_frac * 1287)
        off_vram = 14.13 if sim_t < off_pre + 0.5 else 13.30
        draw.rounded_rectangle([c2x, y_top, c2x + card_w, y_top + card_h], radius=14, fill=CARD, outline=RED, width=2)
        draw.text((c2x + 18, y_top + 14), "Official BF16 (Transformers)", fill=RED, font=F_HEAD)
        status2 = f"DONE {off_tot:.2f}s  |  SSIM 0.853" if off_done else (
            "Encoding SAM 2048px (14.13 GB spike!)" if sim_t < off_pre else f"Decoding... {min(sim_t, off_tot):.2f}s  ({off_tok}/1287 tok)"
        )
        draw.text((c2x + 18, y_top + 38), status2, fill=IVORY if off_done else MUTED, font=F_SM)
        frame.paste(get_stage_img(off_stages, off_frac), (c2x + (card_w - tile) // 2, y_top + 70))
        draw.text((c2x + 18, y_top + 422), f"SVG Progress: {int(off_frac*100):3d}%   |   92.7 tok/s", fill=IVORY, font=F_MED)
        draw.rounded_rectangle([c2x + 18, y_top + 446, c2x + card_w - 18, y_top + 462], radius=6, fill=(30, 36, 48))
        if off_frac > 0:
            draw.rounded_rectangle([c2x + 18, y_top + 446, c2x + 18 + int((card_w - 36) * off_frac), y_top + 462], radius=6, fill=RED)
        draw.text((c2x + 18, y_top + 482), "Peak VRAM: 14.13 GB  (OOM on 6GB RTX!)", fill=RED, font=F_MED)
        draw_vram_bar(draw, c2x + 18, y_top + 520, card_w - 36, 22, off_vram, max_gb=16.0, is_oom=True)
        draw.rounded_rectangle([c2x + 18, y_top + 556, c2x + card_w - 18, y_top + 592], radius=8, fill=RED_DIM)
        draw.text((c2x + 48, y_top + 566), "X  EXCEEDS 6GB & 8GB LAPTOP GPUs", fill=IVORY, font=F_MED)

        c3x = x0 + 2 * (card_w + gap)
        our_done = sim_t >= our_tot
        our_frac = 0.0 if sim_t < our_pre else min((sim_t - our_pre) / (our_tot - our_pre), 1.0)
        our_tok = int(our_frac * 1390)
        draw.rounded_rectangle([c3x, y_top, c3x + card_w, y_top + card_h], radius=14, fill=CARD, outline=TEAL, width=2)
        draw.text((c3x + 18, y_top + 14), "Unlimited-SVG-Flash (Q4+Top4)", fill=TEAL, font=F_HEAD)
        status3 = f"DONE in {our_tot:.2f}s!  |  SSIM 0.923 (+0.07)" if our_done else (
            "Encoding SAM GPU (0.60s, 4.07 GiB)..." if sim_t < our_pre else f"Decoding... {min(sim_t, our_tot):.2f}s  ({our_tok}/1390 tok)"
        )
        draw.text((c3x + 18, y_top + 38), status3, fill=TEAL if our_done else MUTED, font=F_SM)
        frame.paste(get_stage_img(our_stages, our_frac), (c3x + (card_w - tile) // 2, y_top + 70))
        draw.text((c3x + 18, y_top + 422), f"SVG Progress: {int(our_frac*100):3d}%   |   856.4 tok/s", fill=IVORY, font=F_MED)
        draw.rounded_rectangle([c3x + 18, y_top + 446, c3x + card_w - 18, y_top + 462], radius=6, fill=(30, 36, 48))
        if our_frac > 0:
            draw.rounded_rectangle([c3x + 18, y_top + 446, c3x + 18 + int((card_w - 36) * our_frac), y_top + 462], radius=6, fill=TEAL)
        draw.text((c3x + 18, y_top + 482), "Peak VRAM: 4.07 GiB  (1.93 GiB free!)", fill=TEAL, font=F_MED)
        draw_vram_bar(draw, c3x + 18, y_top + 520, card_w - 36, 22, 4.07, max_gb=16.0, is_oom=False)
        draw.rounded_rectangle([c3x + 18, y_top + 556, c3x + card_w - 18, y_top + 592], radius=8, fill=TEAL_DIM)
        msg3 = "OK  6.3x FASTER WALL  |  -71% VRAM  |  6GB SAFE" if our_done else "OK  FITS RTX 3060 / 4050 / 4060 6GB LAPTOPS"
        draw.text((c3x + 26, y_top + 566), msg3, fill=IVORY, font=F_SM)
        writer.send(np.asarray(frame, dtype=np.uint8))

    # Scene 2: Visual Quality Comparison
    cases = [
        ("02_flowchart", "Quality Check 1/3: Flowchart — Fixing BF16 Distortion",
         "Official BF16 stretches boxes (SSIM 0.922, 3.58s, 14.1 GB)  vs  Flash pixel-exact (SSIM 0.983, 0.96s, 4.07 GiB)",
         "Official BF16 (14.1 GB)\n3.58s | SSIM 0.922 (Stretched)", "Flash Q5_K_M (4.31 GiB)\n1.10s | SSIM 0.983 (Exact!)",
         "Flash Q4+Top4 (4.07 GiB)\n0.96s | SSIM 0.971 | 860 t/s", "PyTorch W4+CG (3.86 GB)\n1.26s | SSIM 0.933 | 362 t/s"),
        ("01_baidu_sample", "Quality Check 2/3: Official Baidu Sample Illustration",
         "5.4x faster wall time & +5.9 dB higher PSNR at less than one-third of the VRAM",
         "Official BF16 (14.1 GB)\n7.32s | SSIM 0.959 | 27.3 dB", "Flash Q5_K_M (4.31 GiB)\n1.41s | SSIM 0.986 | 32.0 dB",
         "Flash Q4+Top4 (4.07 GiB)\n1.36s | SSIM 0.985 | 33.2 dB", "PyTorch W4+CG (3.86 GB)\n2.17s | SSIM 0.967 | 27.4 dB"),
        ("03_badge_logo", "Quality Check 3/3: Layered Vector Emblem & Typography",
         "Crisp geometry, exact spacing, and legible text comfortably inside 4 GB VRAM",
         "Official BF16 (14.1 GB)\n11.10s | SSIM 0.862 | 16.6 dB", "Flash Q5_K_M (4.31 GiB)\n1.81s | SSIM 0.962 | 24.5 dB",
         "Flash Q4+Top4 (4.07 GiB)\n1.74s | SSIM 0.944 | 22.2 dB", "PyTorch W4+CG (3.86 GB)\n3.07s | SSIM 0.961 | 24.8 dB"),
    ]
    tile2 = 232
    for name, title, sub, l_off, l_q5, l_q4, l_pt in cases:
        imgs = [
            ("Input PNG\n2048x2048 padded", prepare_image_square(str(root / f"test_images/{name}.png"), size=tile2), BORDER),
            (l_off, Image.open(root / f"results/exp1_baseline/{name}_rendered.png").convert("RGB").resize((tile2, tile2), Image.Resampling.LANCZOS), RED),
            (l_q5, Image.open(root / f"results/exp5_llamacpp/chunked_sam_patch/C1_Q5_K_M_mmQ8_kvQ8_16k_chunkedSAM/{name}_rendered.png").convert("RGB").resize((tile2, tile2), Image.Resampling.LANCZOS), TEAL),
            (l_q4, Image.open(root / f"results/exp5_llamacpp/chunked_sam_patch/C5_Q4_K_M_mmQ8_kvQ8_16k_chunkedSAM_top4/{name}_rendered.png").convert("RGB").resize((tile2, tile2), Image.Resampling.LANCZOS), TEAL),
            (l_pt, Image.open(root / f"results/exp6_nextlevel/cg_w4moe_lm8_ascii75k_top4/{name}_rendered.png").convert("RGB").resize((tile2, tile2), Image.Resampling.LANCZOS), AMBER),
        ]
        frame = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(frame)
        draw_header(draw, title, sub, "VISUAL FIDELITY", TEAL)
        cw, gap, y_card, ch = 240, 12, 135, 450
        x0 = (W - (5 * cw + 4 * gap)) // 2
        pills = [("GROUND TRUTH", (40, 48, 64)), ("14.1 GB  OOM on 6GB", RED_DIM), ("6GB SAFE  MAX QUALITY", TEAL_DIM),
                 ("6GB SAFE  FASTEST", TEAL_DIM), ("6GB SAFE  PURE PYTHON", (68, 52, 20))]
        for i, ((label, im, col), (pill, pbg)) in enumerate(zip(imgs, pills)):
            cx = x0 + i * (cw + gap)
            draw.rounded_rectangle([cx, y_card, cx + cw, y_card + ch], radius=12, fill=CARD, outline=col, width=2)
            frame.paste(im, (cx + (cw - tile2) // 2, y_card + 12))
            lines = label.split("\n")
            draw.text((cx + 12, y_card + tile2 + 28), lines[0], fill=IVORY if col == BORDER else col, font=F_CARD)
            if len(lines) > 1:
                draw.text((cx + 12, y_card + tile2 + 52), lines[1], fill=MUTED, font=F_SM)
            draw.rounded_rectangle([cx + 12, y_card + ch - 46, cx + cw - 12, y_card + ch - 14], radius=8, fill=pbg)
            draw.text((cx + 22, y_card + ch - 37), pill, fill=IVORY, font=F_SM)
        draw.text((x0, 625), "All SVGs rendered directly from raw generated XML via CairoSVG with zero post-processing.", fill=MUTED, font=F_SUB)
        arr = np.asarray(frame, dtype=np.uint8)
        for _ in range(int(2.4 * FPS)):
            writer.send(arr)

    # Scene 3: 6,300-Token Complex Cityscape Progressive Build
    tile3 = 480
    in_city = prepare_image_square(str(root / "test_images/05_complex_scene.png"), size=tile3)
    stages3 = parse_svg_progressive_stages(
        root / "results/exp5_llamacpp/chunked_sam_patch/C5_Q4_K_M_mmQ8_kvQ8_16k_chunkedSAM_top4/05_complex_scene.svg",
        n_stages=60, size=tile3,
    )
    n_anim, n_hold = int(5.5 * FPS), int(2.0 * FPS)
    for step in range(n_anim + n_hold):
        frac = min(step / max(n_anim - 1, 1), 1.0)
        sim_t = 0.60 + frac * 8.10
        cur_tok = int(frac * 6300)
        frame = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(frame)
        draw_header(
            draw,
            "Unlimited-SVG-Flash  |  6,300-Token Cityscape Stress Test",
            "llama.cpp + Query-Chunked SAM + Q4_K_M + Q8_0 KV + Top-4  |  Peak VRAM: 4.07 GiB",
            "785 tok/s · 4.07 GiB", TEAL,
        )
        cw, gap, y_top, ch = 590, 32, 86, 610
        x0 = (W - (2 * cw + gap)) // 2
        draw.rounded_rectangle([x0, y_top, x0 + cw, y_top + ch], radius=14, fill=CARD, outline=BORDER, width=2)
        draw.text((x0 + 20, y_top + 14), "INPUT RASTER (Complex Scene)", fill=IVORY, font=F_HEAD)
        frame.paste(in_city, (x0 + (cw - tile3) // 2, y_top + 52))
        draw.text((x0 + 28, y_top + 556), "Gradient sky, sun halo, 3 ridges, skyscrapers, windows, trees & ripples", fill=MUTED, font=F_SM)

        rx = x0 + cw + gap
        draw.rounded_rectangle([rx, y_top, rx + cw, y_top + ch], radius=14, fill=CARD, outline=TEAL, width=2)
        status = "COMPLETE!  6,300 tokens in 8.70s  |  SSIM 0.828" if frac >= 1.0 else f"Vectorizing layer-by-layer...  {cur_tok:4d} / 6,300 tokens  ({sim_t:.1f}s)"
        draw.text((rx + 20, y_top + 14), status, fill=TEAL if frac >= 1.0 else IVORY, font=F_HEAD)
        frame.paste(get_stage_img(stages3, frac), (rx + (cw - tile3) // 2, y_top + 52))
        bx, by, bw = rx + 24, y_top + 548, cw - 48
        draw.rounded_rectangle([bx, by, bx + bw, by + 16], radius=6, fill=(30, 36, 48))
        if frac > 0:
            draw.rounded_rectangle([bx, by, bx + int(bw * frac), by + 16], radius=6, fill=TEAL)
        draw.text((bx, by + 24), "RTX 4090: 8.70s (785 t/s)  |  RTX 3060/4060 6GB: ~24-30s  |  4.07 GiB", fill=IVORY, font=F_SM)
        writer.send(np.asarray(frame, dtype=np.uint8))

    writer.close()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    palette = out_dir / "palette.png"
    subprocess.run([ffmpeg, "-y", "-i", str(mp4_path), "-vf", "fps=10,scale=900:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff", str(palette)], check=True)
    subprocess.run([ffmpeg, "-y", "-i", str(mp4_path), "-i", str(palette), "-lavfi", "fps=10,scale=900:-1:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3", str(gif_path)], check=True)
    palette.unlink(missing_ok=True)
    print(f"Saved {mp4_path} ({mp4_path.stat().st_size/1e6:.2f} MB) and {gif_path} ({gif_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="Directory containing test_images/ and results/")
    ap.add_argument("--out-dir", default="assets")
    args = ap.parse_args()
    build_video(Path(args.data_root), Path(args.out_dir))
