![Unlimited-SVG-Flash — 6GB 显存 860 tok/s 图像转 SVG 极速优化套件](assets/banner.png)

# Unlimited-SVG-Flash

[English](README.md) · 简体中文

[![License: MIT](https://img.shields.io/badge/License-MIT-14B8A6.svg)](LICENSE)
[![VRAM](https://img.shields.io/badge/峰值显存-4.07%20GiB-F95738.svg)](#核心基准实测)
[![Throughput](https://img.shields.io/badge/解码速度-860%20tok%2Fs-F59E0B.svg)](#核心基准实测)
[![Base Model](https://img.shields.io/badge/原模型-baidu%2FUnlimited--SVG-3B82F6.svg)](https://huggingface.co/baidu/Unlimited-SVG)
[![Models](https://img.shields.io/badge/Google%20Drive-量化模型包-10B981.svg)](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh)

**Unlimited-SVG-Flash** 是面向消费级 **6GB 显存 RTX 笔记本显卡**（RTX 3060 6GB / RTX 4050 6GB / RTX 4060 8GB / RTX 4090 Laptop）打造的 [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG)（3.34B DeepSeek-OCR MoE 图像转矢量 SVG 模型）极致显存与速度优化方案及完整量化模型包。

它将推理峰值显存从官方原版的 **14.13 GB 压降至 4.07 GiB（直降 71%）**，解码速度从 **78–92 tok/s 飙升至 860 tok/s（提速约 11×）**，同时顺带修复了官方推理脚本的 `torch.autocast` BF16 路由降精度畸变 Bug，实现**比官方原版更高的几何还原精度**。

---

## 动图对比：官方 BF16 原版 vs. Unlimited-SVG-Flash

以下 3 组对比均在 RTX 4090 实测，左侧为 `Original` 原图缩略参考与实测指标，中间为官方 [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) BF16 原版脚本（`infer_hf.py`，峰值 **14.1–14.2 GB**），右侧为 **Unlimited-SVG-Flash**（`Q4_K_M + mmproj-Q8_0 + Query 分块 SAM + Q8_0 KV + Top-4`，峰值 **4.07 GiB**），全部由模型原始输出 `<svg>` 经 CairoSVG 零后处理逐元素渲染：

#### Case 1 — 3D 质感角色（`8.05 s` vs `48.50 s` · **提速 6.0×** · 显存 **-71%**）
![Case 1: 3D 质感角色 — 原图 vs 官方 BF16 vs Unlimited-SVG-Flash](assets/case1_character.gif)

#### Case 2 — 动漫贴纸与中文气泡（`7.13 s` vs `121.61 s` · **提速 17.1×** · 避开官方路由畸变）
![Case 2: 动漫贴纸 — 原图 vs 官方 BF16 vs Unlimited-SVG-Flash](assets/case2_anime.gif)

#### Case 3 — 高密度双轴数据图表（`2.29 s` vs `14.36 s` · **提速 6.3×** · `1.0×` 实时竞速）
![Case 3: 高密度数据图表 — 原图 vs 官方 BF16 vs Unlimited-SVG-Flash](assets/case3_chart.gif)

> **三合一同屏高清视频（1200×528 H.264 MP4）：** [点击下载 / 观看 `comparison_official_vs_flash.mp4`](https://github.com/qkunio/Unlimited-SVG-Flash/releases/download/v0.1.0/comparison_official_vs_flash.mp4)

---

## 为什么 6GB 笔记本默认必爆显存？我们如何解决

1. **原创 Query 分块 SAM 全局注意力补丁（PyTorch 省 `6.0 GiB` / `llama.cpp` 省 `1.64 GiB`）：** 2048×2048 图像经 patch=16 产生 `16,384` 个视觉 token，SAM-ViT-B 的 4 层全局注意力直接物化 `[1, 12, 16384, 16384]` 偏置张量（**单张量 6.00 GiB**）。我们的原创 C++ 补丁（[`patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch`](patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch)）将其改写为 `q_chunk = 128` 平衡二叉树合并的分块注意力，将 GPU 视觉编码峰值直降 **1.26–1.64 GiB**，同时保留 **0.60 秒 GPU 极速编码**（比 CPU 卸载快 **35×**）。
2. **修复官方 `torch.autocast` 路由降精度畸变 Bug：** 官方 `infer_hf.py` 在 `generate()` 外层包裹了 BF16 `autocast`，悄悄把 `MoEGate` 本应保持 FP32 的路由投影降回了 BF16，导致流程图矩形拉伸等几何错位。恢复真 FP32 路由后（`llama.cpp` 与本项目 PyTorch 引擎均已修复），4 图均值 PSNR 暴涨 **+3.4 ~ +8.1 dB**。
3. **Imatrix 4-bit MoE + 无损 `mmproj-Q8_0` + `Q8_0` KV Cache：** 针对占模型 `72.6%` 体积的 2.42B MoE 专家采用 SVG 领域 `imatrix` 校准量化至 `Q4_K_M`（1.9 GB）/ `Q5_K_M`（2.1 GB）；搭配无损 `mmproj-Q8_0`（480 MB）与 `Q8_0` KV（16K 仅 0.5 GB），兼顾低显存与高坐标精度。
4. **动态 Top-4 路由加速（不重归一化）：** 实测前 4 个活跃专家已承载 **86.6%** 的路由权重质量；由于原模型 `norm_topk_prob=false`，在 `llama-server` 中直接传入 `--override-kv deepseek2-ocr.expert_used_count=int:4` 可砍掉 **33%** 路由专家带宽（**821 → 863 tok/s**），且在 6,300 Token 复杂城市场景上拿下全场最高画质（`SSIM 0.8280`，耗时仅 **8.70 秒**）。
5. **纯 Python / PyTorch + Triton 零编译方案：** 若需在 Python / Gradio / ComfyUI 中直接加载 HuggingFace 权重，项目内置 [`pytorch_engine/`](pytorch_engine/)，集成 Triton W4A16 融合 MoE、视觉用完卸载、CPU Pinned Embedding、无损 SVG N-gram 自投机与全解码器 CUDA Graph（**362 tok/s @ 3.86 GB 显存**，32K INT8 KV 仅 **3.54 GB**）。

---

## 核心优化架构流

```mermaid
flowchart LR
  Img["输入 PNG/JPG\n透明铺白 · 灰底127填充\n2048x2048"]
  SAM["SAM-ViT-B + CLIP-L\nmmproj-Q8_0 (480 MB)\nQuery分块注意力 (-1.6 GiB)"]
  VisTok["1,024 视觉 Token\nGPU 编码 0.60 s"]
  MoE["DeepSeek-V2 MoE (12层)\nQ4_K_M / Q5_K_M (1.9–2.1 GB)\n真 FP32 路由 · 动态 Top-4"]
  KV["Q8_0 / INT8 KV Cache\n16K 占 0.5 GB · 32K 占 1.0 GB\nFlash Attention"]
  SVG["可编辑矢量 SVG\n峰值仅 4.07 GiB\n最高 860 tok/s"]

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

## 核心基准实测

以下数据均在 RTX 4090 实测；`llama.cpp` 显存为 50 ms 间隔 `nvidia-smi` **真实进程峰值显存**，PyTorch 为 `max_memory_reserved()`。

| 方案配置 | 实测峰值显存 | 视觉编码 (2048px) | 解码速度 (RTX 4090) | 4 图均值 SSIM / PSNR | 6,300-tok 复杂城市 | 6GB 笔记本适配结论 |
|---|---:|---:|---:|---:|---:|---|
| 官方 Transformers BF16 原版 | **14.13 GB** | 0.50 s | 78–92 tok/s | 0.8987 / 20.55 dB | — | **直接 OOM**（且有 autocast Bug） |
| 社区 `Essid/FP8` (TorchAO) | 6.48 GiB | ~0.6 s | 慢于 BF16 | ~0.95 | — | **6GB 仍 OOM**，30 系无 FP8 |
| 未打补丁 `llama.cpp` (`Q4_K_M` + GPU `mmQ8`) | 5.34–5.93 GiB | 0.51 s | 818 tok/s | 0.9625 / 26.64 dB | 760 t/s · SSIM 0.785 | 贴近 6GB 红线，Windows 易爆 |
| **Flash 首选 (`Q4_K_M` + 分块SAM + Top-4, 16K)** | **4.07 GiB** | **0.60 s** | **858 tok/s** | **0.9558 / 25.63 dB** | **785 t/s · SSIM 0.828** | **综合最强（留 1.9 GiB 余量）** |
| **Flash 极致画质 (`Q5_K_M` + 分块SAM, 16K)** | **4.31 GiB** | **0.62 s** | **789 tok/s** | **0.9675 / 26.70 dB** | 740 t/s · SSIM 0.769 | **追平/超越 BF16 画质** |
| **Flash 32K 长上下文 (`Q4_K_M` + 分块SAM, 32K)** | **4.67 GiB** | **0.62 s** | **822 tok/s** | 0.9535 / 25.86 dB | 755 t/s | **6GB 稳跑完整 32K 上下文** |
| **Flash 极轻档 (`IQ4_XS` + 分块SAM, 16K)** | **3.79 GiB** | **0.62 s** | **842 tok/s** | 0.9361 / 23.39 dB | — | **GPU 编码最低显存档** |
| **Flash 4GB 保底 (`Q4_K_M` + CPU mmproj, 32K)** | **3.40 GiB** | 21.1 s (CPU) | **811 tok/s** | 0.9567 / 26.22 dB | 743 t/s · SSIM 0.799 | **4GB 显卡也能跑 32K** |
| **纯 PyTorch + Triton (`W4A16` + CUDA Graph + Top-4)** | **3.53–3.86 GB** | **0.36 s** | **339–362 tok/s** | 0.9413 / 23.35 dB | — | **无需编译 C++，Python 直接跑** |

### RTX 笔记本速度按显存带宽折算参考

Batch=1 解码完全受显存带宽支配（RTX 4090 桌面版 `1,008 GB/s`）：

| 笔记本显卡 | 显存 | 显存带宽 | Flash 折算解码速度 (`Q4_K_M + Top-4`) | 生成 2,000-tok SVG 预计耗时 |
|---|---:|---:|---:|---:|
| RTX 4090 Laptop | 16 GB | 576 GB/s | **~460–500 tok/s** | ~5 秒 |
| RTX 3060 Laptop | **6 GB** | 336 GB/s | **~250–290 tok/s** | ~8 秒 |
| RTX 4060 Laptop | 8 GB | 256 GB/s | **~200–230 tok/s** | ~10 秒 |
| RTX 4050 Laptop | **6 GB** | 192 GB/s | **~155–180 tok/s** | ~13 秒 |

---

## 量化模型包下载（Google Drive 公共链接）

完整 imatrix 量化 GGUF 模型、视觉投影权重（`mmproj`）、校准矩阵、SHA-256 校验文件与 C++ 补丁已公开托管于 Google Drive：

- **Google Drive 模型总目录：** [`Unlimited-SVG-Flash` 量化模型包](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh)

| 文件名 | 大小 | 16K 峰值显存 | 4 图 SSIM | 推荐用途 | 下载链接 |
|---|---:|---:|---:|---|---|
| `mmproj-Unlimited-SVG-Q8_0.gguf` | 480 MB | *(必选)* | 无损 | **6GB 必选视觉编码器**（较 BF16 省 348 MB） | [Google Drive](https://drive.google.com/file/d/1mAsUW9tqFlIy3LM056nP9aVTncgTmp9i/view?usp=sharing) |
| `Unlimited-SVG-Q4_K_M.gguf` | 1.9 GB | **4.07 GiB** | 0.9558 | **6GB 笔记本首选**（速度/显存/精度最佳平衡） | [Google Drive](https://drive.google.com/file/d/1ZLnXOYK4dLZaP5Tg20T76JEOotiyBlyP/view?usp=sharing) |
| `Unlimited-SVG-Q5_K_M.gguf` | 2.1 GB | **4.31 GiB** | **0.9675** | **6GB–8GB 极致画质首选** | [模型目录 / 直链](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG-IQ4_XS.gguf` | 1.6 GB | **3.79 GiB** | 0.9361 | 显存最紧张的 6GB / 4GB 场景 | [模型目录 / 直链](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `mmproj-Unlimited-SVG-BF16.gguf` | 828 MB | +348 MB | 参考版 | 未量化 BF16 视觉编码器 | [模型目录 / 直链](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG-Q6_K.gguf` | 2.5 GB | ~5.0 GiB | 0.9655 | 8GB+ 显卡 | [模型目录 / 直链](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG-Q8_0.gguf` | 3.0 GB | ~5.8 GiB | 0.9647 | 8GB–12GB 近无损档 | [模型目录 / 直链](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG-Q3_K_M.gguf` | 1.5 GB | ~3.6 GiB | — | 实验性超小体积档 | [模型目录 / 直链](https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh) |
| `Unlimited-SVG.imatrix` | 20 MB | — | — | SVG 重要性矩阵（用于自定义重新量化） | [Google Drive](https://drive.google.com/file/d/1FMaXHMD0BDYVIV221WqRwVkiKtAVosLH/view?usp=sharing) |
| `llama.cpp-unlimited-svg-6gb-chunked-sam.patch` | 15 KB | — | — | Query 分块 SAM 补丁（仓库 [`patches/`](patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch) 同步包含） | [Google Drive](https://drive.google.com/file/d/1qRAn4twaYFoQCkn4F1fMNwjU4Pi0qdCv/view?usp=sharing) |
| `SHA256SUMS.txt` | 1 KB | — | — | 全套模型 SHA-256 校验值 | [Google Drive](https://drive.google.com/file/d/11TjtP30Zi9JQtywRpS9m4rXBHm1aoIqu/view?usp=sharing) |

一键下载并自动校验 SHA-256：

```bash
pip install gdown requests pillow
python scripts/download_models.py --preset recommended --out-dir models
# 或一键拉取整个 Google Drive 文件夹：
# gdown --folder https://drive.google.com/drive/folders/1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh -O models/
```

---

## 快速开始

### 路线 A — 补丁版 `llama.cpp`（强烈推荐：4.07 GiB 显存、最高 860 tok/s）

#### 1. 编译带 Query 分块 SAM 补丁的 `llama.cpp`

默认支持 RTX 30 系（`86`）与 RTX 40 系（`89`）；Turing/T4 可加 `75`，RTX 50 系可加 `120`：

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout ce94c097bc2e6d8023728ce9f85de8247264d8b7
git apply /path/to/Unlimited-SVG-Flash/patches/llama.cpp-unlimited-svg-6gb-chunked-sam.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89" -DLLAMA_CURL=OFF
cmake --build build -j --target llama-server llama-mtmd-cli
```

#### 2. 启动 `llama-server`

```bash
# 6GB 笔记本首选（4.07 GiB 显存 · 0.60s GPU 编码 · 16K 上下文 · 4090 实测 ~860 tok/s）
./build/bin/llama-server \
  -m models/Unlimited-SVG-Q4_K_M.gguf \
  --mmproj models/mmproj-Unlimited-SVG-Q8_0.gguf \
  -ngl 999 --jinja --parallel 1 --no-context-shift \
  -c 16384 -fa on -ctk q8_0 -ctv q8_0 \
  --override-kv deepseek2-ocr.expert_used_count=int:4 \
  --host 127.0.0.1 --port 8080
```

按需切换：
- **极致画质档（4.31 GiB）：** 改用 `-m models/Unlimited-SVG-Q5_K_M.gguf` 并去掉 `--override-kv`。
- **32K 超长复杂场景（4.67 GiB）：** 将 `-c 16384` 改为 `-c 32768`。
- **4GB 显卡保底（3.40 GiB @ 32K）：** 增加 `--no-mmproj-offload`（首图视觉编码走 CPU 约 15–21 秒，解码仍满速走 GPU）。

#### 3. 单图 / 批量转换 SVG

```bash
# 图表 / 图标 / CAD / Logo（推荐贪心解码 temperature=0.0）
python scripts/infer_llamacpp.py input.png -o output.svg --url http://127.0.0.1:8080 --temperature 0.0

# 复杂照片 / 风景插画（推荐 temperature=0.5~0.7 防止重复循环）
python scripts/infer_llamacpp.py photo.png -o photo.svg --url http://127.0.0.1:8080 --temperature 0.6 --top-p 0.95

# 批量处理整个目录并自动渲染 512px PNG 预览图
python scripts/infer_llamacpp.py ./input_dir -o ./svg_outputs --preview
```

---

### 路线 B — 纯 PyTorch + Triton 引擎（无需编译 C++，3.5–3.9 GB 显存）

直接加载 HuggingFace 官方权重并在加载时自动完成 Triton W4A16 融合量化：

```bash
pip install -r pytorch_engine/requirements.txt

# 6GB 极速预设（2048px，Triton W4A16 MoE + W8 lm_head + 原生 Top-4 + 无损 SVG N-gram 自投机）
python pytorch_engine/infer_6gb.py input.png -o output.svg --preset fast

# 纯 Python 最高速模式：全解码器 CUDA Graph + 纯 ASCII 75.7K 词表剪枝（362 tok/s @ 3.86 GB）
python pytorch_engine/cudagraph_decode.py input.png -o output.svg --top-k 4

# 32K 超长上下文低显存模式（INT8 KV Cache，仅 3.54 GB）
python pytorch_engine/infer_6gb.py input.png -o output.svg --preset ultra_low

# 1024px 极速编码模式（0.095s 编码、2.90 GB 峰值显存，避开 1536px 畸变悬崖）
python pytorch_engine/infer_6gb.py input.png -o output.svg --preset turbo_1024
```

---

## 视觉保真度与关键消融结论

### 5 类基准图实拍对比（输入原图 / 官方 BF16 / 各 6GB 落地方案）
重点观察第 2 行流程图：官方 BF16（第 2 列）因 `autocast` Bug 导致矩形明显拉高，而 Flash 各档均像素级对齐；第 5 行 6,300 Token 复杂城市场景中，`Flash Q4+Top4 (4.07 GiB)` 仅用 **8.70 秒** 就精准重建了渐变天空、太阳光晕、群山、亮灯高楼、松树与水面波纹。

![6GB 落地方案视觉对比](assets/grid_6gb_solutions.png)

<details>
<summary><b>点击展开：效果妥协边界消融（分辨率悬崖 · Top-K · KV Q4）</b></summary>

- **分辨率非单调悬崖：** 仅推荐使用 **`2048px`**（微调 `32×32` 网格，SSIM `0.938–0.968`）或 **`1024px`**（DeepSeek-OCR 预训练 `16×16` 网格，SSIM `0.863`，编码提速 4×）；切勿使用 `1536px` / `1280px`（网格失配，SSIM 骤降至 `0.690 / 0.729`）。
- **专家剪枝边界：** 动态 **`top-4`（不重归一化）** 几乎无损；**`top-3`** 开始出现 XML 语法破损；**静态剪枝冷专家**（哪怕仅裁 8/64）彻底失效（0/4 合法 XML），因为所有 64 个专家均深度参与负载均衡（0 个死专家）。
- **KV Cache 量化下限：** **`Q8_0 / INT8`** 完全无损；**`Q4_0`** 会模糊对视觉 token 的空间注意力（PSNR 暴跌 `-9 ~ -13 dB`）。

![消融对比图](assets/grid_ablations.png)

</details>

完整 25+ 组实验量化表与架构剖析请查阅 [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)。

---

## 致谢与协议

- **原模型：** [Baidu `Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG)
- **推理引擎：** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
- **上游 `llama.cpp` DeepSeek-OCR / Unlimited-SVG 移植与 Imatrix：** [Xylolabs `Unlimited-SVG-GGUF`](https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF)
- **开源协议：** 本项目基于 [MIT License](LICENSE) 发布。
