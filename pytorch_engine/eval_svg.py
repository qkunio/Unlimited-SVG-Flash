import io
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image_square(image_path: str, size: int = 2048) -> Image.Image:
    with Image.open(image_path) as im:
        im = flatten_alpha(ImageOps.exif_transpose(im))
        return ImageOps.pad(
            im, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
        )


def extract_svg(raw_text: str):
    match = re.search(r"<svg\b.*?</svg>", raw_text, re.DOTALL)
    if match is None:
        # Try salvaging truncated SVG for inspection, but mark invalid
        m2 = re.search(r"<svg\b.*", raw_text, re.DOTALL)
        return None, False, (m2.group() + "</svg>" if m2 else None)
    svg = match.group()
    try:
        root = ElementTree.fromstring(svg)
        return svg, True, svg
    except Exception:
        return svg, False, svg


def render_svg_to_pil(svg_str: str, size: int = 512) -> Image.Image:
    try:
        import cairosvg
        png_bytes = cairosvg.svg2png(
            bytestring=svg_str.encode("utf-8"),
            output_width=size,
            output_height=size,
            background_color="white",
        )
        return Image.open(io.BytesIO(png_bytes)).convert("RGB")
    except Exception:
        # Fallback to rsvg-convert if installed
        try:
            res = subprocess.run(
                ["rsvg-convert", "-w", str(size), "-h", str(size), "-b", "white"],
                input=svg_str.encode("utf-8"),
                capture_output=True,
            )
            if res.returncode == 0 and res.stdout:
                return Image.open(io.BytesIO(res.stdout)).convert("RGB")
        except Exception:
            pass
        return Image.new("RGB", (size, size), (255, 255, 255))


def evaluate_svg(raw_text: str, ref_image_path: str, ref_bf16_svg: str = None, eval_size: int = 512):
    svg, valid_xml, renderable = extract_svg(raw_text)
    metrics = {
        "valid_xml": valid_xml,
        "svg_chars": len(svg) if svg else len(raw_text),
        "num_elements": 0,
        "psnr_vs_input": 0.0,
        "ssim_vs_input": 0.0,
        "l1_vs_input": 1.0,
        "psnr_vs_bf16": None,
        "ssim_vs_bf16": None,
    }
    if valid_xml and svg:
        root = ElementTree.fromstring(svg)
        metrics["num_elements"] = sum(1 for _ in root.iter())

    if not renderable:
        return metrics, None

    rendered = render_svg_to_pil(renderable, size=eval_size)
    # Note: Unlimited-SVG outputs a square canvas matching the padded input image (gray 127 pad!)
    # Compare against BOTH padded square input AND crop non-padding region of input!
    ref_sq = prepare_image_square(ref_image_path, size=eval_size)
    arr_gen = np.asarray(rendered, dtype=np.float32) / 255.0
    arr_ref = np.asarray(ref_sq, dtype=np.float32) / 255.0

    # Also evaluate on the active (non-padded) image region!
    with Image.open(ref_image_path) as orig:
        ow, oh = ImageOps.exif_transpose(orig).size
    scale = eval_size / max(ow, oh)
    nw, nh = int(round(ow * scale)), int(round(oh * scale))
    x0 = (eval_size - nw) // 2
    y0 = (eval_size - nh) // 2
    crop_gen = arr_gen[y0:y0+nh, x0:x0+nw]
    crop_ref = arr_ref[y0:y0+nh, x0:x0+nw]

    metrics["psnr_vs_input"] = float(peak_signal_noise_ratio(crop_ref, crop_gen, data_range=1.0))
    metrics["ssim_vs_input"] = float(structural_similarity(crop_ref, crop_gen, channel_axis=2, data_range=1.0))
    metrics["l1_vs_input"] = float(np.mean(np.abs(crop_ref - crop_gen)))

    if ref_bf16_svg:
        bf16_img = render_svg_to_pil(ref_bf16_svg, size=eval_size)
        arr_bf16 = np.asarray(bf16_img, dtype=np.float32) / 255.0
        crop_bf16 = arr_bf16[y0:y0+nh, x0:x0+nw]
        metrics["psnr_vs_bf16"] = float(peak_signal_noise_ratio(crop_bf16, crop_gen, data_range=1.0))
        metrics["ssim_vs_bf16"] = float(structural_similarity(crop_bf16, crop_gen, channel_axis=2, data_range=1.0))

    return metrics, rendered
