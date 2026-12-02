![Unlimited-SVG-Flash — 6GB VRAM, 860 tok/s Image-to-SVG Optimization Suite](assets/banner.png)

# Unlimited-SVG-Flash

English · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-14B8A6.svg)](LICENSE)
[![VRAM](https://img.shields.io/badge/Peak%20VRAM-4.07%20GiB-F95738.svg)](#benchmarks)
[![Throughput](https://img.shields.io/badge/Speed-860%20tok%2Fs-F59E0B.svg)](#benchmarks)
[![Base Model](https://img.shields.io/badge/Base-baidu%2FUnlimited--SVG-3B82F6.svg)](https://huggingface.co/baidu/Unlimited-SVG)
[![Models](https://img.shields.io/badge/Google%20Drive-Quantized%20Models-10B981.svg)](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh)

**Unlimited-SVG-Flash** optimizes [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (3.34B DeepSeek-OCR MoE image-to-SVG model) to run comfortably on **6 GB RTX laptop GPUs** (RTX 3060 6GB, RTX 4050 6GB, RTX 4060 8GB, RTX 4090 Laptop) — slashing peak VRAM from **14.13 GB → 4.07 GiB (-71%)** while accelerating generation from **78–92 tok/s → 860 tok/s (~11×)** with higher geometric fidelity than the official BF16 script.

---

## Side-by-Side Comparison: Official BF16 vs. Unlimited-SVG-Flash

All 3 comparisons below were measured on RTX 4090 using the official [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) BF16 pipeline (`infer_hf.py`, **14.1–14.2 GB VRAM**) vs. **Unlimited-SVG-Flash** (`Q4_K_M + mmproj-Q8_0 + Query-Chunked SAM + Q8_0 KV + Top-4`, **4.07 GiB VRAM**), rendered directly from raw generated `<svg>` XML via CairoSVG with zero post-processing.

#### Case 1 — 3D Shaded Character (`8.05 s` vs `48.50 s` · **6.0× faster** · `-71%` VRAM)
![Case 1: 3D Shaded Character — Original vs Official BF16 vs Unlimited-SVG-Flash](assets/case1_character.gif)

#### Case 2 — Anime Sticker & CJK Text (`7.13 s` vs `121.61 s` · **17.1× faster** · fixes BF16 routing artifact)
![Case 2: Anime Sticker — Original vs Official BF16 vs Unlimited-SVG-Flash](assets/case2_anime.gif)

#### Case 3 — Dense Dual-Axis Chart (`2.29 s` vs `14.36 s` · **6.3× faster** · `1.0×` real-time race)
![Case 3: Dense Dual-Axis Chart — Original vs Official BF16 vs Unlimited-SVG-Flash](assets/case3_chart.gif)

> **Full Combined HD Video (1200×528, H.264 MP4):** [Download / Watch `comparison_official_vs_flash.mp4`](https://github.com/qkunio/Unlimited-SVG-Flash/releases/download/v0.1.0/comparison_official_vs_flash.mp4)

---

## Why 6GB Laptops OOM Out-of-the-Box — And How Flash Fixes It

1. **Query-Chunked SAM Global Attention (`-6.0 GiB` PyTorch / `-1.64 GiB` `llama.cpp`):** At 2048×2048 (`128×128 = 16,384` tokens), SAM-ViT-B's 4 global attention layers allocate a `[1, 12, 16384, 16384]` bias tensor (**6.00 GiB in BF16**). Our original C++ patch ([`patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch`](patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch)) chunks queries (`q_chunk = 128`) with balanced binary-tree concatenation, cutting GPU `mmproj` peak memory by **1.26–1.64 GiB** while preserving **0.60 s GPU vision encoding** (35× faster than CPU offload).
2. **Fixes Upstream `torch.autocast` Routing Distortion:** Official `infer_hf.py` wraps `generate()` in BF16 `autocast`, silently downcasting `MoEGate`'s FP32 routing weights and stretching shapes (e.g., flowcharts). Restoring true FP32 routing (native in `llama.cpp` and our PyTorch engine) boosts PSNR by **+3.4 to +8.1 dB**.
3. **Imatrix 4-bit MoE + Lossless `mmproj-Q8_0` + `Q8_0` KV Cache:** Quantizing the 2.42B MoE weights (`72.6%` of model size) with an SVG-calibrated `imatrix` shrinks weights from 6.67 GB to **1.9 GB** (`Q4_K_M`) / **2.1 GB** (`Q5_K_M`), while `mmproj-Q8_0` (480 MB) and `Q8_0` KV cut another ~850 MB with zero fidelity loss.
4. **Dynamic Top-4 Expert Routing (Unrenormalized):** Top-4 of 6 routed experts carry **86.6%** of router mass. Because the model uses `norm_topk_prob=false`, passing `--override-kv deepseek2-ocr.expert_used_count=int:4` cuts routed expert bandwidth by **33%** (`821 → 863 tok/s`) with zero quality penalty — achieving the highest score on the 6,300-token complex cityscape (`SSIM 0.8280` in `8.70 s`).
5. **Pure PyTorch + Triton Fallback:** Need native Python/ComfyUI integration with zero C++ compilation? Our self-contained [`pytorch_engine/`](pytorch_engine/) pairs fused Triton W4A16 MoE, CPU-pinned embeddings, vision CPU offload, lossless SVG N-gram self-speculative decoding, and full-decoder CUDA Graphs (**362 tok/s @ 3.86 GB VRAM**, or **32K INT8 KV @ 3.54 GB**).

---

## Architecture & Optimization Flow

```mermaid
flowchart LR
  Img["Input PNG/JPG\nAlpha->White · Gray-127 Pad\n2048x2048"]
  SAM["SAM-ViT-B + CLIP-L\nmmproj-Q8_0 (480 MB)\nQuery-Chunked Attn (-1.6 GiB)"]
  VisTok["1,024 Vision Tokens\n0.60 s on GPU"]
  MoE["DeepSeek-V2 MoE (12L)\nQ4_K_M / Q5_K_M (1.9–2.1 GB)\nTrue FP32 Gate · Dynamic Top-4"]
  KV["Q8_0 / INT8 KV Cache\n0.5 GB @ 16K · 1.0 GB @ 32K\nFlash Attention"]
  SVG["Editable Vector XML\n4.07 GiB Peak VRAM\nUp to 860 tok/s"]

  Img --> SAM --> VisTok --> MoE
  MoE <--> KV
  MoE --> SVG

  classDef input fill:#1E2430,stroke:#94A3B8,color:#F8F6F2
  classDef opt fill:#133D3A,stroke:#14B8A6,color:#F8F6F2,stroke-width:2px
  classDef core fill:#3D1E18,stroke:#F95738,color:#F8F6F2,stroke-width:2px
  classDef out fill:#3D2E12,stroke:#F59E0B,color:#F8F6F2,stroke-width:2px
  class Img input
  class SAM,VisTok,KV opt
  class MoE core
  class SVG out
```

---

## Benchmarks

All numbers measured on RTX 4090 using **true per-PID `nvidia-smi` VRAM polling** (50 ms interval) for `llama.cpp` and `torch.cuda.max_memory_reserved()` for PyTorch.

| Configuration | Peak VRAM | Vision (2048px) | Decode Speed (RTX 4090) | 4-Img Mean SSIM / PSNR | 6,300-tok Cityscape | 6GB Laptop Status |
|---|---:|---:|---:|---:|---:|---|
| Official Transformers BF16 | **14.13 GB** | 0.50 s | 78–92 tok/s | 0.8987 / 20.55 dB | — | **OOM** (+ autocast bug) |
| Community `Essid/FP8` (TorchAO) | 6.48 GiB | ~0.6 s | < BF16 | ~0.95 | — | **OOM** (no RTX 30 FP8) |
| Unpatched `llama.cpp` (`Q4_K_M` + GPU `mmQ8`) | 5.34–5.93 GiB | 0.51 s | 818 tok/s | 0.9625 / 26.64 dB | 760 t/s · SSIM 0.785 | Tight on Windows 6GB |
| **Flash Recommended (`Q4_K_M` + ChunkSAM + Top-4, 16K)** | **4.07 GiB** | **0.60 s** | **858 tok/s** | **0.9558 / 25.63 dB** | **785 t/s · SSIM 0.828** | **Best overall (1.9 GiB free)** |
| **Flash Max Quality (`Q5_K_M` + ChunkSAM, 16K)** | **4.31 GiB** | **0.62 s** | **789 tok/s** | **0.9675 / 26.70 dB** | 740 t/s · SSIM 0.769 | **Matches/beats BF16** |
| **Flash Long-Context (`Q4_K_M` + ChunkSAM, 32K)** | **4.67 GiB** | **0.62 s** | **822 tok/s** | 0.9535 / 25.86 dB | 755 t/s | **Full 32K inside 6GB** |
| **Flash Ultra-Light (`IQ4_XS` + ChunkSAM, 16K)** | **3.79 GiB** | **0.62 s** | **842 tok/s** | 0.9361 / 23.39 dB | — | **Lowest GPU-vision VRAM** |
| **Flash 4GB Fallback (`Q4_K_M` + CPU mmproj, 32K)** | **3.40 GiB** | 21.1 s (CPU) | **811 tok/s** | 0.9567 / 26.22 dB | 743 t/s · SSIM 0.799 | **Fits 4GB GPUs @ 32K** |
| **Pure PyTorch + Triton (`W4A16` + CUDA Graph + Top-4)** | **3.53–3.86 GB** | **0.36 s** | **339–362 tok/s** | 0.9413 / 23.35 dB | — | **No C++ build required** |

### Estimated RTX Laptop Decode Speed (Memory-Bandwidth Scaled)

Batch-1 autoregressive decoding is memory-bandwidth bound (`RTX 4090 Desktop = 1,008 GB/s`):

| Laptop GPU | VRAM | Memory Bandwidth | Est. Flash Speed (`Q4_K_M + Top-4`) | Typical 2,000-tok SVG Wall Time |
|---|---:|---:|---:|---:|
| RTX 4090 Laptop | 16 GB | 576 GB/s | **~460–500 tok/s** | ~5 s |
| RTX 3060 Laptop | **6 GB** | 336 GB/s | **~250–290 tok/s** | ~8 s |
| RTX 4060 Laptop | 8 GB | 256 GB/s | **~200–230 tok/s** | ~10 s |
| RTX 4050 Laptop | **6 GB** | 192 GB/s | **~155–180 tok/s** | ~13 s |

---

## Quantized Model Package (Public Google Drive)

All imatrix-calibrated GGUF weights, vision projectors (`mmproj`), calibration data, checksums, and the C++ patch are hosted publicly on Google Drive:

- **Full Google Drive Folder:** [`Unlimited-SVG-Flash` Model Package](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh)

| File | Size | Peak VRAM (16K) | 4-Img SSIM | Recommended Use | Download |
|---|---:|---:|---:|---|---|
| `mmproj-Unlimited-SVG-Q8_0.gguf` | 480 MB | *(required)* | Lossless | **Required vision encoder** for all 6GB setups | [Google Drive](https://drive.google.com/file/d/1mAsUW9tqFlIy3LM056nP9aVTncgTmp9i/view?usp=sharing) |
| `Unlimited-SVG-Q4_K_M.gguf` | 1.9 GB | **4.07 GiB** | 0.9558 | **Recommended default** for 6GB RTX laptops | [Google Drive](https://drive.google.com/file/d/1ZLnXOYK4dLZaP5Tg20T76JEOotiyBlyP/view?usp=sharing) |
| `Unlimited-SVG-Q5_K_M.gguf` | 2.1 GB | **4.31 GiB** | **0.9675** | **Max quality** on 6GB–8GB GPUs | [Folder / Direct](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG-IQ4_XS.gguf` | 1.6 GB | **3.79 GiB** | 0.9361 | Tightest 6GB / 4GB VRAM budgets | [Folder / Direct](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `mmproj-Unlimited-SVG-BF16.gguf` | 828 MB | +348 MB | Reference | Unquantized BF16 vision encoder | [Folder / Direct](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG-Q6_K.gguf` | 2.5 GB | ~5.0 GiB | 0.9655 | 8GB+ GPUs | [Folder / Direct](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG-Q8_0.gguf` | 3.0 GB | ~5.8 GiB | 0.9647 | 8GB–12GB near-lossless | [Folder / Direct](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG-Q3_K_M.gguf` | 1.5 GB | ~3.6 GiB | — | Experimental ultra-compact | [Folder / Direct](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG.imatrix` | 20 MB | — | — | SVG importance matrix for custom quantizing | [Google Drive](https://drive.google.com/file/d/1FMaXHMD0BDYVIV221WqRwVkiKtAVosLH/view?usp=sharing) |
| `llama.cpp-unlimited-svg-6gb-chunked-sam.patch` | 15 KB | — | — | Query-Chunked SAM C++ patch (also in [`patches/`](patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch)) | [Google Drive](https://drive.google.com/file/d/1qRAn4twaYFoQCkn4F1fMNwjU4Pi0qdCv/view?usp=sharing) |
| `SHA256SUMS.txt` | 1 KB | — | — | Integrity checksums for all artifacts | [Google Drive](https://drive.google.com/file/d/11TjtP30Zi9JQtywRpS9m4rXBHm1aoIqu/view?usp=sharing) |

One-command model download with SHA-256 verification:

```bash
pip install gdown requests pillow
python scripts/download_models.py --preset recommended --out-dir models
# Or download the entire Google Drive folder directly:
# gdown --folder https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh -O models/
```

---

## Quick Start

### Path A — Patched `llama.cpp` (Recommended: 4.07 GiB VRAM, up to 860 tok/s)

#### 1. Build `llama.cpp` with our Query-Chunked SAM patch

Supports RTX 30-series (`86`) and RTX 40-series (`89`) out of the box (add `75` for Turing/T4, `120` for RTX 50-series):

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout ce94c097bc2e6d8023728ce9f85de8247264d8b7
git apply /path/to/Unlimited-SVG-Flash/patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89" -DLLAMA_CURL=OFF
cmake --build build -j --target llama-server llama-mtmd-cli
```

#### 2. Launch `llama-server`

```bash
# 6GB RTX Recommended (4.07 GiB VRAM · 0.60s GPU encode · 16K ctx · ~860 tok/s on 4090)
./build/bin/llama-server \
  -m models/Unlimited-SVG-Q4_K_M.gguf \
  --mmproj models/mmproj-Unlimited-SVG-Q8_0.gguf \
  -ngl 999 --jinja --parallel 1 --no-context-shift \
  -c 16384 -fa on -ctk q8_0 -ctv q8_0 \
  --override-kv deepseek2-ocr.expert_used_count=int:4 \
  --host 127.0.0.1 --port 8080
```

Other handy presets:
- **Max Quality (4.31 GiB):** Swap `-m models/Unlimited-SVG-Q5_K_M.gguf` and omit `--override-kv`.
- **32K Complex Scenes (4.67 GiB):** Change `-c 16384` to `-c 32768`.
- **4GB GPU Fallback (3.40 GiB @ 32K):** Add `--no-mmproj-offload` (vision runs on CPU in ~15–21 s; GPU decoding remains full speed).

#### 3. Vectorize single images or entire folders

```bash
# Charts / icons / CAD / logos (deterministic greedy)
python scripts/infer_llamacpp.py input.png -o output.svg --url http://127.0.0.1:8080 --temperature 0.0

# Complex photographs / rich illustrations (prevents greedy repetition loops)
python scripts/infer_llamacpp.py photo.png -o photo.svg --url http://127.0.0.1:8080 --temperature 0.6 --top-p 0.95

# Batch vectorize a folder + render 512px PNG previews
python scripts/infer_llamacpp.py ./input_dir -o ./svg_outputs --preview
```

---

### Path B — Pure PyTorch + Triton Engine (No C++ Build, 3.5–3.9 GB VRAM)

Loads HuggingFace [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) directly and quantizes on-the-fly with fused Triton W4A16 MoE kernels:

```bash
pip install -r pytorch_engine/requirements.txt

# Fast 6GB preset (2048px, W4A16 Triton MoE + W8 lm_head + raw Top-4 + lossless SVG N-gram spec)
python pytorch_engine/infer_6gb.py input.png -o output.svg --preset fast

# Maximum Python speed via Full-Decoder CUDA Graph + ASCII 75.7K lm_head (362 tok/s @ 3.86 GB VRAM)
python pytorch_engine/cudagraph_decode.py input.png -o output.svg --top-k 4

# 32K Long-Context Ultra-Low VRAM (3.54 GB with INT8 KV cache)
python pytorch_engine/infer_6gb.py input.png -o output.svg --preset ultra_low

# Ultra-Fast 1024px mode (0.095s vision, 2.90 GB VRAM — avoids the 1536px resolution cliff)
python pytorch_engine/infer_6gb.py input.png -o output.svg --preset turbo_1024
```

---

## Visual Fidelity & Ablation Insights

### Production 6GB Solutions vs. Input & Official BF16
Notice row 2 (Flowchart): Official BF16 (col 2) stretches the boxes vertically because of the upstream `autocast` bug, while all Flash solutions restore pixel-exact alignment. On row 5 (6,300-token cityscape), `Flash Q4+Top4 (4.07 GiB)` reconstructs gradients, mountain ridges, lit skyscraper windows, pine trees, and water ripples in **8.70 s**.

![6GB Solutions Visual Comparison](assets/grid_6gb_solutions.png)

<details>
<summary><b>Click to expand: Quality Trade-off Ablations (Resolution Cliff · Top-K · KV Q4)</b></summary>

- **Resolution Cliff:** Use **`2048px`** (native fine-tuned `32×32` grid, SSIM `0.938–0.968`) or **`1024px`** (DeepSeek-OCR pretrained `16×16` grid, SSIM `0.863`, 4× faster vision). Avoid intermediate `1536px` / `1280px` (SSIM collapses to `0.690 / 0.729`).
- **Expert Routing:** Dynamic raw **`top-4`** is nearly lossless; **`top-3`** breaks XML syntax; **static expert pruning** (`keep 56/64`) fails `0/4` because all 64 experts are load-balanced (`zero=0` dead experts).
- **KV Cache Precision:** **`Q8_0 / INT8`** is lossless; **`Q4_0`** blurs spatial vision-token attention (`-9 to -13 dB` PSNR).

![Ablations Visual Comparison](assets/grid_ablations.png)

</details>

See [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) for the complete 25+ configuration benchmark tables and architectural profiling breakdown.

---

## Repository Layout

```text
Unlimited-SVG-Flash/
├── assets/                          # Banner, comparison GIF, visual benchmark grids
├── patches/
│   └── llama.cpp-unlimited-svg-6gb-chunked-sam.patch   # Query-Chunked SAM C++ patch
├── scripts/
│   ├── download_models.py           # Public Google Drive downloader + SHA256 verifier
│   ├── infer_llamacpp.py            # Production llama-server client (single + batch)
│   └── make_comparison_video.py     # Reproducible HD MP4 + GIF benchmark video generator
├── pytorch_engine/
│   ├── optimized_engine.py          # Triton W4A16 MoE, chunked SAM, INT8 KV, N-gram spec
│   ├── infer_6gb.py                 # One-command PyTorch 6GB CLI
│   ├── cudagraph_decode.py          # Full-decoder CUDA Graph + ASCII vocab-pruned lm_head
│   ├── eval_svg.py                  # CairoSVG rendering & PSNR/SSIM evaluation utilities
│   └── requirements.txt
├── benchmarks/
│   └── RESULTS.md                   # Complete quantitative benchmark & ablation report
├── SHA256SUMS.txt                   # Checksums for all quantized Google Drive artifacts
└── LICENSE                          # MIT License
```

---

## Credits & License

- **Base Model:** [Baidu `Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG)
- **Inference Engine:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
- **Upstream DeepSeek-OCR / Unlimited-SVG `llama.cpp` Port & Imatrix:** [Xylolabs `Unlimited-SVG-GGUF`](https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF)
- **License:** Released under the [MIT License](LICENSE).
