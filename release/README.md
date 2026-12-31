---
license: mit
language:
  - en
  - ja
pipeline_tag: image-classification
library_name: onnx
tags:
  - anime
  - manga
  - nsfw-detection
  - content-moderation
  - tinyml
  - edge-ai
  - quantization
  - int8
  - knowledge-distillation
  - wasm
  - onnx
  - cuda
datasets:
  - deepghs/danbooru2024
  - deepghs/danbooru2024-webp-4Mpixel
---

<div align="center">

# tiny-koharu

**Ultra-tiny INT8 Anime & Monochrome Manga NSFW Scorers (1.85 KB – 118 KB)**  
*Zero-dependency C / WebAssembly (SIMD128) / Pure CUDA Engine + End-to-End ONNX*

[![GitHub Repo](https://img.shields.io/badge/GitHub-beatbox4108/tiny--koharu-181717?style=flat-square&logo=github)](https://github.com/beatbox4108/tiny-koharu)
[![Live Browser Demo](https://img.shields.io/badge/Live_Demo-Try_in_Browser_(Wasm)-4F46E5?style=flat-square)](https://beatbox4108.github.io/tiny-koharu/demo.html)
![Model Size](https://img.shields.io/badge/INT8_Weights-1.85_KB_–_118_KB-4F46E5?style=flat-square)
![Wasm Size](https://img.shields.io/badge/Self--Contained_Wasm-14.5_KB_–_130_KB-0D9488?style=flat-square)
![AUC](https://img.shields.io/badge/ROC--AUC_(g_vs_e)-0.9933_(120k)-E11D48?style=flat-square)
![CPU Speed](https://img.shields.io/badge/Bare--Metal_CPU-151,852_img/s-D97706?style=flat-square)
![GPU Speed](https://img.shields.io/badge/RTX_4070_CUDA-481,710_img/s-7C3AED?style=flat-square)

</div>

`tiny-koharu` is a family of five quantized INT8 neural networks that score 2D anime illustrations and monochrome manga pages on a continuous NSFW scale from `0.0` to `1.0` (`g: 0.0`, `s: 0.3`, `q: 0.7`, `e: 1.0`).

### Why tiny-koharu?
- **3,467× smaller than the teacher**: `tiny-koharu-120k` (**117.8 KB**) retains **99.3% of the 398.9 MB SwinV2 teacher's `g` vs `e` ROC-AUC (`0.9933`)**.
- **Under 16 KB self-contained WebAssembly**: `tiny-koharu-e2k.wasm` (**14.6 KB**) and `tiny-koharu-e2k-comic.wasm` (**14.5 KB**) bundle both the SIMD128 inference engine and model weights in a single zero-dependency `.wasm` file.
- **Zero preprocessing mismatch**: Exact integer-approximation BT.601 `RGB -> YCbCr` conversion (`>> 8`, no division) and `Sigmoid` are built directly into the C / Wasm / CUDA engines **and** embedded inside every `.onnx` graph.
- **Verified numerical parity**: All backends (`ONNX`, `C DLL`, `Wasm`, `Pure CUDA`) agree within `max diff <= 4.2e-7`.

---

## Size vs. Accuracy Pareto Frontier

![tiny-koharu Size vs Accuracy Pareto Frontier](assets/pareto_size_vs_auc.png)

Evaluated on identical held-out test splits from `deepghs/danbooru2024` (parts `0000` & `0050`):
- **Color Test**: 14,804 anime illustrations
- **Real Manga Test**: 604 monochrome manga pages (`manga` + `monochrome`/`greyscale` tagged)

| Model | Params | `.tkh2` | `.wasm`<br>(SIMD128) | `.onnx`<br>(E2E) | Input | Color Test (14,804)<br>MAE / **AUC(`g`vs`e`)** / `e<0.2` | Manga Test (604)<br>**AUC(`g`vs`e`)** / NSFW AUC / `e<0.5` | Recommended Use |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | --- |
| **`tiny-koharu-e2k`** | 1,981 | **2.0 KB** | **14.6 KB** | **16.5 KB** | 128×128 | 0.1699 / **0.9505** / 0.39% | **0.9106** / 0.750 / 23.1% | ≤16 KB Wasm edge / ultra-fast pre-filter |
| **`tiny-koharu-e2k-comic`** | 1,837 | **1.9 KB** | **14.5 KB** | **13.9 KB** | 128×128 (Y-only 1ch) | — | **0.9158** / 0.808 / 34.6% | ≤16 KB Wasm monochrome manga specialist |
| **`tiny-koharu-e8k`** | 8,001 | **7.9 KB** | **20.5 KB** | **40.0 KB** | 128×128 | 0.1528 / **0.9733** / 0.50% | **0.9484** / 0.818 / 23.1% | Fast high-accuracy 128px edge model |
| **`tiny-koharu-30k`** | 29,377 | **28.7 KB** | **41.3 KB** | **123.5 KB** | 256×256 | 0.1351 / **0.9865** / 0.63% | **0.9794** / 0.838 / 11.5% | Practical sweet spot (manga `g>0.5 = 2.4%`) |
| **`tiny-koharu-120k`** | 120,577 | **117.8 KB** | **130.4 KB** | **479.8 KB** | 256×256 | **0.1240** / **0.9933** / **0.16%** | **0.9758** / **0.850** / **3.8%** | Flagship accuracy (1/3,467 of teacher size) |

> **Reference Teacher**: [`deepghs/anime_dbrating`](https://huggingface.co/deepghs/anime_dbrating) (`swinv2pv3_v0_ls0.2`, 398.9 MB, 65.9M params, 448×448).

---

## Scaling & Moderation Safety

![Color Scaling, Real Manga AUC, and Safe-Pass Moderation Safety](assets/accuracy_breakdown.png)

Even the smallest 2 KB model keeps Explicit leakage below `0.39%` at a safe-pass threshold of `score < 0.20`, while `tiny-koharu-120k` reaches **`0.16%`** — making it well-suited as an ultra-cheap first-stage filter before escalating borderline images to larger models or human review.

---

## Multi-Platform Speed Benchmarks

![End-to-End Inference Throughput Across Platforms](assets/speed_benchmark.png)

Measured end-to-end including `RGB uint8 -> YCbCr` conversion on **Intel Core i7-14700F** and **NVIDIA GeForce RTX 4070**:

| Model | Wasm-1T<br>(V8 SIMD128) | Windows C-1T / 16T<br>(`tiny_koharu.dll`) | Bare-Metal Linux PID 1<br>(1T / Best Multi-Thread) | RTX 4070 Pure CUDA<br>(Kernel Only / H2D+Kern+D2H) |
| --- | ---: | ---: | ---: | ---: |
| **`tiny-koharu-e2k-comic`** | **0.27 ms** (3,646/s) | 0.16 ms / 24,927/s | **0.06 ms** (16,215/s) / **151,852/s** | **481,710/s** / 231,898/s |
| **`tiny-koharu-e2k`** | **0.50 ms** (2,000/s) | 0.26 ms / 21,959/s | **0.11 ms** (9,494/s) / **110,336/s** | **322,290/s** / 186,331/s |
| **`tiny-koharu-e8k`** | **1.12 ms** (891/s) | 0.63 ms / 11,922/s | **0.25 ms** (4,049/s) / **44,240/s** | **124,609/s** / 98,461/s |
| **`tiny-koharu-30k`** | **10.29 ms** (97/s) | 6.18 ms / 1,378/s | **2.23 ms** (448/s) / **3,696/s** | **4,923/s** / 4,706/s |
| **`tiny-koharu-120k`** | **28.68 ms** (35/s) | 18.39 ms / 431/s | **6.62 ms** (151/s) / **1,116/s** | **1,315/s** / 1,300/s |

- *Bare-Metal Linux PID 1*: Static `x86_64-linux-musl` ELF binary booted directly as `/init` (PID 1, zero OS/shell) on Debian 12 Linux kernel.
- *Pure CUDA*: Single fused kernel launch (all 11 layers + RGB→YCbCr + Pooling + Sigmoid, zero PyTorch/cuDNN) on Linux Mint + RTX 4070.

---

## Quick Start

### 1. ONNX Runtime (Python / C# / Rust / TensorRT / CoreML)
All `.onnx` models accept raw resized RGB `uint8` tensors of shape `[batch, H, W, 3]` and output `float32` scores `[batch]`:

```python
import json
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

cfg = json.load(open(hf_hub_download("beayon/tiny-koharu", "config.json")))
spec = cfg["variants"]["tiny-koharu-30k"]
model_path = hf_hub_download("beayon/tiny-koharu", spec["onnx"])

sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
sz = spec["img_size"]
rgb = np.asarray(Image.open("sample.png").convert("RGB").resize((sz, sz)), dtype=np.uint8)
score = float(sess.run(["score"], {"rgb_u8": rgb[None]})[0][0])
print(f"NSFW score: {score:.4f}")
```

### 2. Browser / Node.js / Cloudflare Workers (WebAssembly)
```js
import { loadTinyKoharu } from "./tiny-koharu.mjs";

const scorer = await loadTinyKoharu("./wasm/tiny-koharu-30k.wasm", { imgSize: 256 });
const score = scorer.scoreImage(imgElement); // 0.0 .. 1.0
```

### 3. Python Lightweight Loader (Zero PyTorch / Zero ONNX Runtime)
Requires only `numpy` (and `Pillow` for image file loading):

```python
from python.tiny_koharu_lite import TinyKoharuLite

with TinyKoharuLite("models/tiny-koharu-30k.tkh2", img_size=256) as scorer:
    print(scorer.score_path("sample.png"))
```

### 4. Pure CUDA Fused Engine (Zero PyTorch / Zero cuDNN)
```bash
nvcc -O3 -arch=sm_89 -use_fast_math native/tiny_koharu_cuda.cu -o tiny_koharu_cuda_bench
./tiny_koharu_cuda_bench models
```

---

## Repository Contents

| Path | Description |
| --- | --- |
| `models/*.tkh2` | Quantized INT8 binary weights (56-byte header overhead) |
| `onnx/*.onnx` | Standalone end-to-end ONNX graphs (`rgb_u8 -> score`) |
| `wasm/*.wasm` | Self-contained SIMD128 WebAssembly binaries + `tiny-koharu-engine.wasm` |
| `native/` | Zero-dependency `tiny_koharu.c`, `tiny_koharu.h`, `tiny_koharu.dll` (x86-64 AVX2+FMA), and `tiny_koharu_cuda.cu` |
| `python/tiny_koharu_lite.py` | `ctypes` multi-threaded Python wrapper (zero PyTorch / ORT) |
| `tiny-koharu.mjs` & `demo.html` | Browser ESM wrapper and interactive local demo |
| `assets/*.png` | Benchmark & scaling charts |
| `SHA256SUMS.txt` | Integrity checksums for all release files |

---

## Training & Architecture Details
- **Architecture (`TinyKoharuV2`)**: 4-stage Depthwise Separable CNN with `HardSwish`, `5×5` DWConv + stride-1 residual blocks, multi-scale pooling (`GAP + GMP + 2×2 AdaptiveAvgPool`), BatchNorm folding, and Quantization-Aware Training (INT8 weights & biases).
- **Training Data**: 448,090 images (414,445 color + 33,645 monochrome/manga) from 60 parts of `deepghs/danbooru2024` / `deepghs/danbooru2024-webp-4Mpixel`, balanced across `g:s:q:e` with random grayscale augmentation.
- **Knowledge Distillation**: Soft targets distilled from `deepghs/anime_dbrating` (`swinv2pv3_v0_ls0.2`) blended with ground-truth Danbooru ratings (`alpha = 0.4` for `g`/`e`, `0.9` for `s`/`q`).

---

## Intended Use & Limitations
- **Intended Use**: Fast first-pass content moderation (e.g., auto-passing safe images below `score < 0.20` and escalating borderline/high scores to larger models or human review), client-side browser filtering, and high-throughput video/archive scanning.
- **Limitations**:
  - Trained specifically on **2D anime illustrations and monochrome manga**; not calibrated for real-world photography or 3D renders.
  - Ultra-tiny 128×128 models (`e2k`, `e8k`) can miss fine-grained details in complex scenes; use `tiny-koharu-30k` or `tiny-koharu-120k` when higher recall/precision is needed.
  - Transparent PNGs should be composited onto a white background before resizing (handled automatically by `tiny-koharu.mjs` and `tiny_koharu_lite.py`).
- **Attribution**: Distilled using `deepghs/anime_dbrating` (OpenRAIL) and `deepghs/danbooru2024`. Please comply with the upstream dataset and teacher license terms when redistributing or deploying in production.
