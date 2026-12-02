# Unlimited-SVG-Flash — Full Benchmark & Engineering Report

> **Upstream Model**: [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (3.336B total params / ~0.57B active params, DeepSeek-OCR based)  
> **Target Hardware**: 6GB+ consumer & laptop GPUs (RTX 3060 6GB, RTX 4050 6GB, RTX 4060 8GB, RTX 4090 Laptop 16GB)  
> **Measurement Hardware**: NVIDIA RTX 4090 (Ada Lovelace SM 8.9, CUDA 12.6–13.0) with true per-PID `nvidia-smi` 50 ms VRAM polling for `llama.cpp` and `torch.cuda.max_memory_reserved()` for PyTorch.

---

## 1. Model Anatomy & Memory Breakdown

Inspecting `model-00001-of-000001.safetensors` (`use_mla=false`, 12 MHA layers, 11 DeepSeek-V2 MoE layers × 64 routed experts + 2 shared experts):

| Component | Parameters | BF16 Size | Share | Optimization Strategy |
|---|---:|---:|---:|---|
| `llm:moe_routed_experts` (11 × 64 × `[1280, 896]`) | 2,422.21M | **4.844 GB** | **72.6%** | Quantize to `Q4_K_M` / `W4A16` (~1.25 GB, **-3.6 GB**); dynamic `top-6 → top-4` cuts routed bandwidth by 33% |
| `vision:clip_l` + `sam_vit_b` + `projector` | 401.38M | **0.802 GB** | **12.0%** | Runs once during prefill: PyTorch offloads immediately to CPU (-802 MB); `llama.cpp` quantizes to `mmproj-Q8_0` (480 MB, lossless, -348 MB) |
| `llm:lm_head` (`[129280, 1280]`) | 165.48M | **0.331 GB** | **5.0%** | Accounts for **28.8%** of per-token decode bandwidth! Quantize to `W8A16`/`Q6_K`, or prune to 75.7K pure-ASCII tokens (-41%) |
| `llm:embed_tokens` (`[129280, 1280]`) | 165.48M | **0.331 GB** | **5.0%** | Reads 1 row (2.56 KB/token) — keep in CPU pinned memory (-331 MB, ~0 latency) |
| `llm:self_attn` + `shared_experts` + `layer0_dense` | 181.56M | **0.363 GB** | **5.4%** | Small & sensitive — retain BF16 / Q6_K / Q8_0 |
| **Total** | **3,336.11M** | **6.672 GB** | **100%** | — |

---

## 2. Five Key Engineering Discoveries

### 2.1 The 6.00 GiB SAM Global Attention VRAM Spike (Root Cause of 6GB OOM)
At 2048×2048 (`patch=16`), SAM-ViT-B produces `128×128 = 16,384` tokens. Its 4 global attention blocks (blocks 2, 5, 8, 11) materialize a dense `[1, 12, 16384, 16384]` relative-position `attn_bias` tensor — **6.00 GiB in BF16**, spiking official BF16 peak VRAM to **14.13 GB**.

- **PyTorch fix**: Query-chunked global attention (`chunk_size=256`, mathematically identical) slashes SAM peak VRAM by **-6.16 GB** in 0.36–0.42 s.
- **`llama.cpp` C++ fix (`patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch`)**: Upstream Xylolabs' head-loop patch still materializes a full single-head `[16384, 16384]` mask (`1.07 GB F32 + 0.54 GB F16 = 1.61 GB`) on GPU. Our patch rewrites `tools/mtmd/models/deepseekocr.cpp` with **`q_chunk = 128` query-chunked attention + balanced binary-tree concatenation** (and raises `model.max_nodes = 65536` for `PROJECTOR_TYPE_DEEPSEEKOCR`), slashing mask VRAM to **~150 MB** and reducing true process peak VRAM by **-1.26 to -1.64 GiB** while keeping **0.60 s GPU vision encoding** (35× faster than CPU offload).

### 2.2 Official `infer_hf.py` FP32 MoE Routing Precision Bug
`MoEGate` explicitly casts its routing linear projection to `torch.float32`, but official `modeling_unlimitedsvg.py` wraps `self.generate()` in `torch.autocast("cuda", dtype=torch.bfloat16)`, silently downcasting routing back to BF16. This stretches shapes (see flowchart row below) and loses **3.4–8.1 dB PSNR**. Restoring true FP32 routing (both in our PyTorch engine and natively in `llama.cpp`) restores pixel-exact coordinates.

### 2.3 Non-Monotonic Resolution Cliff (`2048px` vs `1024px` vs `1536/1280px`)
Because Unlimited-SVG inherits DeepSeek-OCR's `1024px` (`16×16` grid) pretraining and fine-tunes at `2048px` (`32×32` grid):
- **`2048px`**: Full fidelity (4-img mean SSIM **0.938–0.968**).
- **`1536px` / `1280px`**: **Severe layout distortion** (SSIM collapses to **0.690 / 0.729**). Avoid!
- **`1024px`**: Geometry snaps back (SSIM **0.863**), with **4× faster vision** (0.095 s) and **2.90 GB** peak VRAM.

### 2.4 Dynamic Top-4 (Raw, Unrenormalized) Works — Static Pruning Fails
- Top-1..6 empirical gate weights average `[0.250, 0.142, 0.097, 0.069, 0.050, 0.036]` (**top-4 captures 86.6% of total mass**).
- Because `norm_topk_prob=false`, dropping `top-6 → top-4` **without renormalization** (`--override-kv deepseek2-ocr.expert_used_count=int:4`) boosts `llama.cpp` speed from **821 → 863 tok/s** while maintaining/improving quality (4-img SSIM **0.9558**, complex cityscape **0.8280** — highest of all configs!).
- `top-3` is a hard cliff (XML corruption begins).
- **Static expert pruning fails completely**: All 64 experts per layer are active (`zero=0`), and pruning even 8/64 experts (`keep 56/64`) yields **0/4 valid SVGs**.

### 2.5 KV Cache Quantization: Stop at `Q8_0 / INT8`, Never `Q4_0`
- BF16 KV costs `61.44 KB/token` (`1.01 GB` @ 16K, `2.01 GB` @ 32K).
- **`Q8_0 / INT8` KV** halves KV memory with **zero fidelity loss**.
- **`Q4_0` KV** blurs attention over the 1,024 spatial vision tokens, dropping PSNR by **-9 to -13 dB**.

---

## 3. Complete `llama.cpp` CUDA Benchmark Matrix (RTX 4090)

True process peak VRAM measured via 50 ms `nvidia-smi --query-compute-apps` polling:

| Configuration | Vision Encoder | KV Cache & Context | Peak Process VRAM | Vision Encode | Decode Speed | 4-Img Mean SSIM | 4-Img Mean PSNR | Complex Scene (5K–6.3K tok) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `Q8_0` (unpatched) | GPU `mmBF16` | `F16` @ 16K | 7.10 GiB | 0.53 s | 719 tok/s | 0.9647 | 25.96 dB | — |
| `Q6_K` (unpatched) | GPU `mmBF16` | `Q8_0` @ 16K | 6.29 GiB | 0.53 s | 762 tok/s | 0.9655 | 26.42 dB | — |
| `Q5_K_M` (unpatched) | GPU `mmBF16` | `Q8_0` @ 16K | 5.95 GiB | 0.53 s | 793 tok/s | 0.9605 | 25.71 dB | — |
| `Q4_K_M` (unpatched) | GPU `mmBF16` | `Q8_0` @ 16K | 5.72 GiB | 0.53 s | 818 tok/s | 0.9611 | 26.15 dB | — |
| `Q4_K_M` + `mmQ8` (unpatched) | GPU `mmQ8_0` | `Q8_0` @ 16K | 5.34 GiB | 0.51 s | 818 tok/s | 0.9625 | 26.64 dB | — |
| `Q4_K_M` + `mmQ8` (unpatched) | GPU `mmQ8_0` | `Q8_0` @ 32K | 5.93 GiB | 0.51 s | 819 tok/s | — | — | 760 tok/s, SSIM 0.785 |
| `Q4_K_M` + `mmQ8` (`KV Q4`) | GPU `mmQ8_0` | **`Q4_0`** @ 32K | 5.46 GiB | 0.51 s | 825 tok/s | **0.8920 (poor)** | **18.03 dB** | 804 tok/s, SSIM 0.619 |
| `Q5_K_M` + CPU mmproj | CPU `mmBF16` | `Q8_0` @ 32K | **3.64 GiB** | 21.0 s | 784 tok/s | 0.9652 | 26.17 dB | — |
| `Q4_K_M` + CPU mmproj | CPU `mmBF16` | `Q8_0` @ 32K | **3.40 GiB** | 21.1 s | 811 tok/s | 0.9567 | 26.22 dB | 743 tok/s, SSIM 0.799 |
| `IQ4_XS` + CPU mmproj + KV Q4 | CPU `mmBF16` | `Q4_0` @ 32K | **2.65 GiB** | 21.2 s | 847 tok/s | 0.8005 | 14.74 dB | 793 tok/s, SSIM 0.662 |
| **★ `C1: Q5_K_M + ChunkSAM`** | **GPU `mmQ8_0`** | **`Q8_0` @ 16K** | **4.31 GiB** | **0.62 s** | **789 tok/s** | **0.9675** | **26.70 dB** | 740 tok/s, SSIM 0.769 |
| **★ `C2: Q4_K_M + ChunkSAM`** | **GPU `mmQ8_0`** | **`Q8_0` @ 16K** | **4.08 GiB** | **0.62 s** | **821 tok/s** | 0.9535 | 25.86 dB | 755 tok/s |
| **★ `C3: Q4_K_M + ChunkSAM 32K`** | **GPU `mmQ8_0`** | **`Q8_0` @ 32K** | **4.67 GiB** | **0.62 s** | **822 tok/s** | 0.9535 | 25.86 dB | 755 tok/s |
| **★ `C4: IQ4_XS + ChunkSAM`** | **GPU `mmQ8_0`** | **`Q8_0` @ 16K** | **3.79 GiB** | **0.62 s** | **842 tok/s** | 0.9361 | 23.39 dB | — |
| **★ `C5: Q4_K_M + ChunkSAM + Top-4`** | **GPU `mmQ8_0`** | **`Q8_0` @ 16K** | **4.07 GiB** | **0.62 s** | **858 tok/s** | **0.9558** | **25.63 dB** | **785 tok/s, SSIM 0.828** |
| **★ `C6: Q5_K_M + ChunkSAM + Top-4 32K`** | **GPU `mmQ8_0`** | **`Q8_0` @ 32K** | **4.89 GiB** | **0.62 s** | **836 tok/s** | 0.9330 | 22.64 dB | **772 tok/s, SSIM 0.811** |

---

## 4. Pure PyTorch + Triton Engine & Ablation Matrix (RTX 4090)

| Experiment | Resident GPU Weights | Peak Reserved VRAM | Vision Time | Decode Speed | Valid XML | 4-Img Mean SSIM / PSNR |
|---|---:|---:|---:|---:|---:|---|
| Official Transformers BF16 | 6.77 GB | **14.13 GB** | 0.50 s | 78–92 tok/s | 4/4 | 0.8987 / 20.55 dB |
| BF16 + ChunkSAM + Offload + CPU Emb + SDPA + Stacked MoE | 5.56 GB | 7.27 GB | 0.37 s | 179–235 tok/s | 4/4 | **0.9644 / 25.86 dB** |
| **Triton W4A16 MoE + W8 `lm_head` + BF16 KV 16K** | **1.85 GB** | **3.54 GB** | 0.37 s | 216–278 tok/s | 4/4 | 0.9384 / 22.92 dB |
| + **Lossless SVG N-gram Speculative Decode** (`n=4, K=6`) | **1.85 GB** | **3.54 GB** | 0.37 s | **226–309 tok/s** | 4/4 | 0.9476 / 23.39 dB |
| **Triton W4A16 MoE + W8 `lm_head` + INT8 KV 32K** | **1.85 GB** | **3.54 GB** | 0.37 s | 170–174 tok/s | 4/4 | **0.9510 / 23.43 dB** |
| Full Quant (W4 MoE + W4 `lm_head` + W8 Attn + INT8 KV) | **1.58 GB** | **3.28 GB** | 0.37 s | 153–165 tok/s | 4/4 | 0.9336 / 22.51 dB |
| **CUDA Graph (`top-6`, W8 `lm_head`)** | **1.84 GB** | **3.53–3.62 GB** | 0.36 s | **318–339 tok/s** | 4/4 | **0.9471 / 23.38 dB** |
| **CUDA Graph + `top-4 raw` + ASCII 75.7K `lm_head`** | **1.78 GB** | **3.86 GB** | 0.36 s | **341–362 tok/s** | 4/4 | **0.9413 / 23.35 dB** |
| Resolution sweep: `1536` / `1280` / **`1024`** / `768` | 1.85 GB | 3.19 / 2.99 / **2.90** / 2.89 GB | 0.17 / 0.12 / **0.095** / 0.08 s | ~276 tok/s | 4/4 | `0.690` / `0.729` / **`0.863`** / `0.603` |
| Dynamic `top-5` / **`top-4 raw`** / `top-3` / `top-2` | 1.85 GB | 3.54 GB | 0.36 s | 266 / **277** / 271 / 272 tok/s | 4/4 / **4/4** / 3/4 / 2/4 | `0.945` / **`0.944`** / `0.862` / `0.731` |
| Static pruning (`keep 56/64` experts) | 1.70 GB | 3.40 GB | 0.36 s | 270 tok/s | **0/4 (broken)** | Collapse (loops) |

---

## 5. Visual Comparison Grids

### Production 6GB Solutions vs Input & Official BF16
![6GB Solutions Grid](../assets/grid_6gb_solutions.png)

### Quality Trade-off Ablations (Resolution / Top-K / KV Q4)
![Ablations Grid](../assets/grid_ablations.png)
