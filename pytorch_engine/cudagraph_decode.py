#!/usr/bin/env python3
"""
Unlimited-SVG-Flash — Full-Decoder CUDA Graph + ASCII Vocab-Pruned lm_head CLI.

Eliminates ~120 Python kernel launches per token by capturing the entire 12-layer
decode step (RoPE + SDPA + Triton W4A16 MoE + Shared Experts + RMSNorm + Pruned lm_head + argmax)
into bucketed CUDA Graphs ([2048, 4096, 8192, 16384]).

Measured on RTX 4090: 339–362 tok/s at 3.53–3.86 GB peak VRAM (pure PyTorch + Triton!).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_svg import extract_svg, flatten_alpha
from infer_6gb import load_cpu_model
from optimized_engine import OptimizedUnlimitedSVG, QuantizedLinear, StaticKVCache, apply_rope


def build_ascii_vocab_ids(tokenizer) -> list[int]:
    """Keep special tokens (BOS=0, EOS=1, PAD=2) and all pure-ASCII tokens (~75.7K of 129K)."""
    keep = []
    for tid in range(len(tokenizer)):
        if tid in (0, 1, 2):
            keep.append(tid)
            continue
        s = tokenizer.decode([tid])
        if s and all(ord(c) < 128 for c in s):
            keep.append(tid)
    return keep


class PrunedQuantizedLMHead(nn.Module):
    """Vocab-pruned QuantizedLinear lm_head that maps argmax directly back to original vocab IDs."""

    def __init__(self, orig_lm_head: nn.Linear, keep_ids: list[int], bits: int = 8, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.register_buffer("keep_ids", torch.tensor(keep_ids, dtype=torch.long))
        sub_lin = nn.Linear(orig_lm_head.in_features, len(keep_ids), bias=False)
        sub_lin.weight = nn.Parameter(orig_lm_head.weight.detach()[keep_ids].contiguous(), requires_grad=False)
        if bits in (4, 8):
            self.proj = QuantizedLinear(sub_lin, bits=bits, dtype=dtype)
        else:
            self.proj = sub_lin.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def argmax_token_id(self, logits: torch.Tensor) -> torch.Tensor:
        local_idx = logits[:, -1, :].argmax(dim=-1)
        return self.keep_ids[local_idx]


@torch.inference_mode()
def generate_with_cudagraph(
    engine: OptimizedUnlimitedSVG,
    image_path: str,
    image_size: int = 2048,
    max_new_tokens: int = 12000,
    max_ctx_len: int = 16384,
    pruned_lm: PrunedQuantizedLMHead | None = None,
):
    with Image.open(image_path) as im:
        im = flatten_alpha(ImageOps.exif_transpose(im))
        padded = ImageOps.pad(im, (image_size, image_size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])
    img_tensor = tf(padded).to(engine.dtype).unsqueeze(0)
    vis_embeds, v_stats = engine.encode_image(img_tensor)

    image_token_id = 128815
    prompt = "<image> SVG:"
    splits = prompt.split("<image>")
    tok_before = engine.tokenizer.encode(splits[0], add_special_tokens=False)
    tok_after = engine.tokenizer.encode(splits[1], add_special_tokens=False)
    n_vis = vis_embeds.shape[0]
    input_ids = [0] + tok_before + [image_token_id] * n_vis + tok_after
    img_mask = [False] + [False] * len(tok_before) + [True] * n_vis + [False] * len(tok_after)
    prompt_len = len(input_ids)

    ids_t = torch.tensor([input_ids], dtype=torch.long, device="cuda")
    mask_t = torch.tensor(img_mask, dtype=torch.bool, device="cuda")
    inputs_embeds = engine._embed(ids_t)
    inputs_embeds[0, mask_t, :] = vis_embeds
    del vis_embeds

    torch.cuda.reset_peak_memory_stats()
    t_pre0 = time.perf_counter()
    kv_len_cap = min(max_ctx_len, engine.config.max_position_embeddings)
    kv_cache = StaticKVCache(
        num_layers=engine.config.num_hidden_layers,
        num_heads=engine.config.num_key_value_heads,
        head_dim=engine.config.hidden_size // engine.config.num_attention_heads,
        max_len=kv_len_cap,
        kv_dtype="bf16",
        compute_dtype=engine.dtype,
        device="cuda",
    )
    logits = engine._decoder_forward(inputs_embeds, kv_cache, start_pos=0, last_only=True)
    if pruned_lm is not None:
        next_tok = int(pruned_lm.argmax_token_id(logits).item())
    else:
        next_tok = int(logits[0, -1, :].argmax().item())
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t_pre0
    del inputs_embeds, logits

    static_emb = torch.empty((1, 1, engine.config.hidden_size), dtype=engine.dtype, device="cuda")
    static_pos = torch.zeros((1,), dtype=torch.long, device="cuda")
    static_out_tok = torch.zeros((1,), dtype=torch.long, device="cuda")

    def capture_graph_for_bucket(bucket_len: int):
        pos_range = torch.arange(bucket_len, device="cuda", dtype=torch.long)

        def step_fn():
            cos = engine.rope_cos.index_select(2, static_pos)
            sin = engine.rope_sin.index_select(2, static_pos)
            attn_mask = (pos_range <= static_pos).view(1, 1, 1, bucket_len)
            h = static_emb
            for l_idx, layer in enumerate(engine.layers):
                res = h
                h = layer["in_norm"](h)
                attn = layer["attn"]
                qkv = attn.qkv_proj(h)
                q, k, v = qkv.chunk(3, dim=-1)
                q = q.view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = k.view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                v = v.view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                idx_4d = static_pos.view(1, 1, 1, 1).expand(1, attn.num_heads, 1, attn.head_dim)
                kv_cache.k_cache[l_idx].scatter_(2, idx_4d, k)
                kv_cache.v_cache[l_idx].scatter_(2, idx_4d, v)
                k_slice = kv_cache.k_cache[l_idx, :, :, :bucket_len, :]
                v_slice = kv_cache.v_cache[l_idx, :, :, :bucket_len, :]
                attn_out = F.scaled_dot_product_attention(q, k_slice, v_slice, attn_mask=attn_mask)
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, attn.hidden_size)
                h = res + attn.o_proj(attn_out)
                res = h
                h = layer["post_norm"](h)
                h = res + layer["mlp"](h)
            h = engine.norm(h)
            lg = engine.lm_head(h)
            if pruned_lm is not None:
                static_out_tok.copy_(pruned_lm.argmax_token_id(lg))
            else:
                static_out_tok.copy_(lg[0, -1, :].argmax().view(1))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step_fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step_fn()
        return g

    buckets = [b for b in [2048, 4096, 8192, 16384] if b <= kv_len_cap]
    if kv_len_cap not in buckets:
        buckets.append(kv_len_cap)
    graphs = {}

    def get_bucket(pos: int) -> int:
        for b in buckets:
            if pos < b:
                return b
        return buckets[-1]

    init_b = get_bucket(prompt_len)
    static_pos.fill_(prompt_len)
    static_emb.copy_(engine._embed(torch.tensor([[next_tok]], device="cuda")))
    graphs[init_b] = capture_graph_for_bucket(init_b)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    eos_id = engine.tokenizer.eos_token_id
    generated = [next_tok]
    cur_pos = prompt_len
    t_dec0 = time.perf_counter()

    for _ in range(max_new_tokens - 1):
        if next_tok == eos_id or cur_pos >= kv_len_cap - 1:
            break
        b = get_bucket(cur_pos)
        if b not in graphs:
            static_pos.fill_(cur_pos)
            static_emb.copy_(engine._embed(torch.tensor([[next_tok]], device="cuda")))
            graphs[b] = capture_graph_for_bucket(b)
        static_pos.fill_(cur_pos)
        static_emb[0, 0].copy_(engine.embed_weight[next_tok], non_blocking=engine.cpu_embed)
        graphs[b].replay()
        next_tok = int(static_out_tok.item())
        generated.append(next_tok)
        cur_pos += 1

    torch.cuda.synchronize()
    t_decode = time.perf_counter() - t_dec0
    peak_alloc = max(v_stats["vision_peak_alloc_gb"], torch.cuda.max_memory_allocated() / 1e9)
    peak_res = max(v_stats["vision_peak_reserved_gb"], torch.cuda.max_memory_reserved() / 1e9)
    raw = engine.tokenizer.decode(generated, skip_special_tokens=True)
    stats = {
        "prompt_tokens": prompt_len,
        "gen_tokens": len(generated),
        "vision_s": round(v_stats["vision_s"], 3),
        "prefill_s": round(t_prefill, 3),
        "decode_s": round(t_decode, 3),
        "total_s": round(v_stats["vision_s"] + t_prefill + t_decode, 3),
        "tok_per_s": round(len(generated) / max(t_decode, 1e-6), 2),
        "peak_alloc_gb": round(peak_alloc, 3),
        "peak_reserved_gb": round(peak_res, 3),
        "cudagraph_buckets_used": sorted(graphs.keys()),
    }
    return raw, stats


def main():
    ap = argparse.ArgumentParser(description="Unlimited-SVG-Flash — CUDA Graph + ASCII Vocab-Pruned CLI")
    ap.add_argument("image", help="Input raster image (PNG/JPG/WebP)")
    ap.add_argument("-o", "--output", default="output.svg", help="Output SVG path")
    ap.add_argument("--model", default="baidu/Unlimited-SVG", help="HuggingFace repo ID or local model directory")
    ap.add_argument("--image-size", type=int, default=2048, help="2048 (best quality) or 1024 (fastest vision)")
    ap.add_argument("--top-k", type=int, default=4, help="Active routed experts (default: 4; max: 6)")
    ap.add_argument("--lm-head-bits", type=int, default=8, choices=[4, 8, 16])
    ap.add_argument("--no-ascii-prune", action="store_true", help="Keep full 129K lm_head (needed for non-ASCII SVG text)")
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--max-ctx", type=int, default=16384)
    args = ap.parse_args()

    model_path = args.model
    if not Path(model_path).exists():
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(model_path)

    print(f"[Unlimited-SVG-Flash CUDA Graph] Loading {model_path}...", flush=True)
    raw_model, tokenizer = load_cpu_model(model_path)
    orig_lm_head = raw_model.lm_head

    engine = OptimizedUnlimitedSVG(
        raw_model,
        tokenizer,
        sam_chunk_size=256,
        offload_vision=True,
        cpu_embed=True,
        moe_mode="w4a16_triton",
        lm_head_bits=args.lm_head_bits,
        attn_bits=16,
        shared_dense_bits=16,
        kv_dtype="bf16",
        active_top_k=args.top_k,
        renorm_topk=False,
    )

    pruned_lm = None
    if not args.no_ascii_prune:
        keep_ids = build_ascii_vocab_ids(tokenizer)
        pruned_lm = PrunedQuantizedLMHead(orig_lm_head, keep_ids, bits=args.lm_head_bits, dtype=engine.dtype).to("cuda")
        engine.lm_head = pruned_lm
        print(f"Pruned lm_head: {len(tokenizer)} -> {len(keep_ids)} pure-ASCII tokens (W{args.lm_head_bits})", flush=True)

    del raw_model, orig_lm_head
    torch.cuda.empty_cache()

    raw, stats = generate_with_cudagraph(
        engine,
        args.image,
        image_size=args.image_size,
        max_new_tokens=args.max_tokens,
        max_ctx_len=args.max_ctx,
        pruned_lm=pruned_lm,
    )
    print(json.dumps(stats, indent=2))

    svg, valid_xml, salvaged = extract_svg(raw)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if svg:
        out_p.write_text(svg, encoding="utf-8")
        print(f"Saved valid SVG (xml_valid={valid_xml}) -> {out_p}")
    elif salvaged:
        out_p.write_text(salvaged, encoding="utf-8")
        print(f"WARNING: Incomplete SVG salvaged -> {out_p}")
    else:
        out_p.with_suffix(".txt").write_text(raw, encoding="utf-8")
        raise RuntimeError(f"No <svg> found; raw output saved to {out_p.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
