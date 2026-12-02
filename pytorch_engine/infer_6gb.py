#!/usr/bin/env python3
"""
Unlimited-SVG-Flash — Pure PyTorch + Triton 6GB-VRAM Inference CLI.

Fits Baidu Unlimited-SVG (3.34B MoE + SAM-ViT-B + CLIP-L-14) comfortably inside
3.5–3.9 GB peak VRAM on RTX 3060 / 4050 / 4060 / 4090 laptops (no C++ build required).

Presets:
  - balanced   : 2048px, W4A16 Triton MoE + W8A16 lm_head + BF16 KV (16K) + Lossless SVG N-gram Spec
  - fast       : 2048px, W4A16 Triton MoE + W8A16 lm_head + raw Top-4 experts + Lossless SVG N-gram Spec
  - ultra_low  : 2048px, W4A16 Triton MoE + W8A16 lm_head + INT8 KV (32K ctx in ~3.54 GB VRAM!)
  - turbo_1024 : 1024px (DeepSeek-OCR native 16x16 grid, 4x faster vision, ~2.90 GB VRAM!) + raw Top-4
  - lossless   : Full BF16 weights + Chunked SAM + Vision Offload + SDPA + Stacked MoE + Lossless Spec
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_svg import extract_svg
from optimized_engine import OptimizedUnlimitedSVG


PRESETS = {
    "balanced": dict(
        sam_chunk_size=256,
        offload_vision=True,
        cpu_embed=True,
        moe_mode="w4a16_triton",
        lm_head_bits=8,
        attn_bits=16,
        shared_dense_bits=16,
        kv_dtype="bf16",
        active_top_k=6,
        renorm_topk=False,
        image_size=2048,
        max_ctx_len=16384,
        use_ngram_spec=True,
    ),
    "fast": dict(
        sam_chunk_size=256,
        offload_vision=True,
        cpu_embed=True,
        moe_mode="w4a16_triton",
        lm_head_bits=8,
        attn_bits=16,
        shared_dense_bits=16,
        kv_dtype="bf16",
        active_top_k=4,
        renorm_topk=False,  # Empirical ablation: raw top-4 (no renorm) preserves SVG geometry & quality!
        image_size=2048,
        max_ctx_len=16384,
        use_ngram_spec=True,
    ),
    "ultra_low": dict(
        sam_chunk_size=256,
        offload_vision=True,
        cpu_embed=True,
        moe_mode="w4a16_triton",
        lm_head_bits=8,
        attn_bits=16,
        shared_dense_bits=16,
        kv_dtype="int8",
        active_top_k=6,
        renorm_topk=False,
        image_size=2048,
        max_ctx_len=32768,
        use_ngram_spec=True,
    ),
    "turbo_1024": dict(
        sam_chunk_size=256,
        offload_vision=True,
        cpu_embed=True,
        moe_mode="w4a16_triton",
        lm_head_bits=8,
        attn_bits=16,
        shared_dense_bits=16,
        kv_dtype="int8",
        active_top_k=4,
        renorm_topk=False,
        image_size=1024,  # Avoids 1536px/1280px resolution cliff; preserves DeepSeek-OCR 16x16 grid!
        max_ctx_len=16384,
        use_ngram_spec=True,
    ),
    "lossless": dict(
        sam_chunk_size=256,
        offload_vision=True,
        cpu_embed=True,
        moe_mode="bf16_stacked",
        lm_head_bits=16,
        attn_bits=16,
        shared_dense_bits=16,
        kv_dtype="bf16",
        active_top_k=6,
        renorm_topk=False,
        image_size=2048,
        max_ctx_len=16384,
        use_ngram_spec=True,
    ),
}


def load_cpu_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    options = {"low_cpu_mem_usage": True}
    weights = list(Path(model_path).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            if shard.metadata() is None:
                options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        **options,
    ).eval()
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser(description="Unlimited-SVG-Flash — Pure PyTorch+Triton 6GB CLI")
    ap.add_argument("image", help="Input raster image (PNG/JPG/WebP)")
    ap.add_argument("-o", "--output", default="output.svg", help="Output SVG path")
    ap.add_argument("--model", default="baidu/Unlimited-SVG", help="HuggingFace repo ID or local model directory")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="fast", help="Optimization preset (default: fast)")
    ap.add_argument("--image-size", type=int, default=None, help="Override input size (recommended: 2048 or 1024 only)")
    ap.add_argument("--top-k", type=int, default=None, help="Override active routed experts (recommended: 4 or 6)")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--no-spec", action="store_true", help="Disable lossless SVG N-gram self-speculative decoding")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.image_size is not None:
        if args.image_size not in (2048, 1024):
            print(
                f"[Warning] image_size={args.image_size} can cause 2D layout distortion (resolution cliff). "
                "Prefer 2048 (full quality) or 1024 (4x faster vision, ~2.9 GB VRAM).",
                file=sys.stderr,
            )
        cfg["image_size"] = args.image_size
    if args.top_k is not None:
        cfg["active_top_k"] = args.top_k
        cfg["renorm_topk"] = False
    if args.no_spec:
        cfg["use_ngram_spec"] = False

    gen_keys = ("image_size", "max_ctx_len", "use_ngram_spec")
    gen_kw = {k: cfg.pop(k) for k in gen_keys}
    gen_kw["max_new_tokens"] = args.max_tokens

    model_path = args.model
    if not Path(model_path).exists():
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(model_path)

    print(f"[Unlimited-SVG-Flash] Loading {model_path} with preset='{args.preset}'...", flush=True)
    raw_model, tokenizer = load_cpu_model(model_path)
    engine = OptimizedUnlimitedSVG(raw_model, tokenizer, **cfg)
    del raw_model
    torch.cuda.empty_cache()

    raw, stats = engine.generate_svg(args.image, **gen_kw)
    print(json.dumps(stats, indent=2))

    svg, valid_xml, salvaged = extract_svg(raw)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.with_suffix(".txt").write_text(raw, encoding="utf-8")
    if svg:
        out_p.write_text(svg, encoding="utf-8")
        print(f"Saved valid SVG (xml_valid={valid_xml}) -> {out_p}")
    elif salvaged:
        out_p.write_text(salvaged, encoding="utf-8")
        print(f"WARNING: Incomplete SVG salvaged -> {out_p}")
    else:
        raise RuntimeError(f"No <svg> found; raw output saved to {out_p.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
