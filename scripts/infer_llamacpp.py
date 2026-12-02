#!/usr/bin/env python3
"""
Unlimited-SVG-Flash — Production Client for Patched llama-server.

Applies exact Baidu Unlimited-SVG preprocessing:
  1. EXIF orientation normalization
  2. Alpha-channel compositing onto solid white (255, 255, 255)
  3. Aspect-preserving square pad to 2048x2048 with neutral gray (127, 127, 127)
  4. Sends OpenAI-compatible multimodal request (" SVG:") to llama-server
  5. Extracts & validates the generated <svg>...</svg> XML

Start llama-server first (Recommended 6GB Flash preset — 4.07 GiB VRAM, ~860 tok/s on RTX 4090):
  llama-server \\
    -m models/Unlimited-SVG-Q4_K_M.gguf \\
    --mmproj models/mmproj-Unlimited-SVG-Q8_0.gguf \\
    -ngl 99 -c 16384 -fa on -ctk q8_0 -ctv q8_0 --jinja \\
    --override-kv deepseek2-ocr.expert_used_count=int:4 \\
    --port 8080
"""
import argparse
import base64
import io
import json
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import requests
from PIL import Image, ImageOps


def flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.getchannel("A"))
    return bg


def encode_image_data_uri(image_path: Path, size: int = 2048) -> str:
    with Image.open(image_path) as im:
        im = flatten_alpha(ImageOps.exif_transpose(im))
        padded = ImageOps.pad(im, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    buf = io.BytesIO()
    padded.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def extract_svg(raw_text: str):
    m = re.search(r"<svg\b.*?</svg>", raw_text, re.DOTALL)
    if m is None:
        m2 = re.search(r"<svg\b.*", raw_text, re.DOTALL)
        return None, False, (m2.group() + "</svg>" if m2 else None)
    svg = m.group()
    try:
        ElementTree.fromstring(svg)
        return svg, True, svg
    except Exception:
        return svg, False, svg


def vectorize_image(
    image_path: Path,
    out_path: Path,
    endpoint: str,
    image_size: int = 2048,
    max_tokens: int = 12000,
    temperature: float = 0.0,
    top_p: float = 1.0,
    timeout: int = 600,
    render_preview: bool = False,
):
    data_uri = encode_image_data_uri(image_path, size=image_size)
    payload = {
        "model": "unlimited-svg",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": " SVG:"},
                ],
            }
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }

    t0 = time.perf_counter()
    resp = requests.post(f"{endpoint.rstrip('/')}/v1/chat/completions", json=payload, timeout=timeout)
    resp.raise_for_status()
    wall_s = time.perf_counter() - t0
    data = resp.json()

    raw = data["choices"][0]["message"]["content"]
    timings = data.get("timings", {})
    svg, valid_xml, salvaged = extract_svg(raw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_svg = svg or salvaged
    if final_svg:
        out_path.write_text(final_svg, encoding="utf-8")
    else:
        out_path.with_suffix(".txt").write_text(raw, encoding="utf-8")

    if render_preview and final_svg:
        try:
            import cairosvg
            cairosvg.svg2png(
                bytestring=final_svg.encode("utf-8"),
                write_to=str(out_path.with_suffix(".preview.png")),
                output_width=512,
                output_height=512,
                background_color="white",
            )
        except Exception as e:
            print(f"[Warning] Preview render skipped ({e})", file=sys.stderr)

    stats = {
        "input": str(image_path),
        "output": str(out_path),
        "valid_xml": valid_xml,
        "wall_s": round(wall_s, 3),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 1),
        "predicted_n": timings.get("predicted_n", 0),
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 1),
        "svg_bytes": len(final_svg.encode("utf-8")) if final_svg else 0,
    }
    return stats


def main():
    ap = argparse.ArgumentParser(description="Unlimited-SVG-Flash — llama-server SVG Client")
    ap.add_argument("input", help="Input image file or directory of images")
    ap.add_argument("-o", "--output", default=None, help="Output SVG file (or output directory for batch mode)")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL (default: http://127.0.0.1:8080)")
    ap.add_argument("--image-size", type=int, default=2048, help="Padded square size (recommended: 2048)")
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--temperature", type=float, default=0.0, help="0.0 = deterministic greedy (recommended)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--preview", action="store_true", help="Also render a 512x512 PNG preview via CairoSVG")
    args = ap.parse_args()

    inp = Path(args.input)
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    if inp.is_dir():
        out_dir = Path(args.output) if args.output else inp / "svg_outputs"
        images = sorted(p for p in inp.iterdir() if p.suffix.lower() in exts)
        if not images:
            raise SystemExit(f"No images found in {inp}")
        results = []
        for img_p in images:
            out_p = out_dir / f"{img_p.stem}.svg"
            st = vectorize_image(
                img_p, out_p, args.url, args.image_size, args.max_tokens,
                args.temperature, args.top_p, render_preview=args.preview,
            )
            results.append(st)
            print(f"[OK] {img_p.name} -> {out_p.name} | {st['wall_s']}s | {st['predicted_per_second']} tok/s | xml={st['valid_xml']}")
        print(json.dumps({"count": len(results), "results": results}, indent=2))
    else:
        out_p = Path(args.output) if args.output else inp.with_suffix(".svg")
        st = vectorize_image(
            inp, out_p, args.url, args.image_size, args.max_tokens,
            args.temperature, args.top_p, render_preview=args.preview,
        )
        print(json.dumps(st, indent=2))
        if not st["valid_xml"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
