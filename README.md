# tiny-koharu

[![Hugging Face Models](https://img.shields.io/badge/Hugging_Face-beayon/tiny--koharu-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/beayon/tiny-koharu)
[![Live Browser Demo](https://img.shields.io/badge/Live_Demo-WebAssembly_SIMD128-4F46E5?style=flat-square)](https://beatbox4108.github.io/tiny-koharu/demo.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-0D9488?style=flat-square)](LICENSE)

アニメイラストおよびモノクロ漫画のえっち度（NSFW度）を `0.0` 〜 `1.0` でスコアリングする、超極小 INT8 モデル群（**1.85 KB 〜 118 KB**）と依存ゼロの SIMD128 / AVX2 / Pure CUDA 推論エンジン（**Wasm エンジン単体 12.5 KB**）です。

![Size vs Accuracy Pareto Frontier](release/assets/pareto_size_vs_auc.png)

## モデルラインナップ（Release）

すべてのモデルは `deepghs/danbooru2024`（60 part / 学習プール 448,090 枚：カラー 414,445 枚 + モノクロ/漫画 33,645 枚）から `deepghs/anime_dbrating`（`swinv2pv3_v0_ls0.2`, 398.9 MB）を教師として知識蒸留＋QAT（INT8 量子化）しています。

| モデル名 | パラメータ数 | `.tkh2` | `.wasm`<br>(SIMD128) | `.onnx`<br>(E2E) | 入力 | カラー Test (14,804 枚)<br>MAE / **AUC(`g`vs`e`)** / `e<0.2` | 本物漫画 Test (604 枚)<br>**AUC(`g`vs`e`)** / NSFW AUC / `e<0.5` | 用途 |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | --- |
| **`tiny-koharu-e2k`** | 1,981 | **2.0 KB** | **14.6 KB** | **16.5 KB** | 128×128 | 0.1699 / **0.9505** / 0.39% | **0.9106** / 0.750 / 23.1% | **16 KB 以内 Wasm**・超高速一次フィルタ |
| **`tiny-koharu-e2k-comic`** | 1,837 | **1.9 KB** | **14.5 KB** | **13.9 KB** | 128×128 (1ch) | — | **0.9158** / 0.808 / 34.6% | **16 KB 以内 Wasm**・モノクロ漫画特化（Y のみ 1ch） |
| **`tiny-koharu-e8k`** | 8,001 | **7.9 KB** | **20.5 KB** | **40.0 KB** | 128×128 | 0.1528 / **0.9733** / 0.50% | **0.9484** / 0.818 / 23.1% | 128px 高速・高精度エッジモデル |
| **`tiny-koharu-30k`** | 29,377 | **28.7 KB** | **41.3 KB** | **123.5 KB** | 256×256 | 0.1351 / **0.9865** / 0.63% | **0.9794** / 0.838 / 11.5% | 実用スイートスポット（漫画 `g>0.5=2.4%`） |
| **`tiny-koharu-120k`** | 120,577 | **117.8 KB** | **130.4 KB** | **479.8 KB** | 256×256 | **0.1240** / **0.9933** / **0.16%** | **0.9758** / **0.850** / **3.8%** | 高精度フラッグシップ（教師の 1/3,467 サイズ） |

*(参考：教師モデル `swinv2pv3_v0_ls0.2` は 398.9 MB / 6,593 万パラメータ / 448×448)*

## アーキテクチャ & 推論速度
- **色空間**: エンジン内部で整数 BT.601 近似（除算なし `>> 8`）により RGB `uint8` → YCbCr に変換
- **構造**: 4 段 Depthwise Separable CNN（HardSwish + 5×5 DWConv + 残差接続 + `GAP + GMP + 2×2 AvgPool`）
- **最適化**:
  - **CPU / Wasm**: 4×4 L1 タイリング `pwconv`・水平 5 タップ融合 `5×5 DWConv`・ブランチレス `hardswish`・Wasm SIMD128 / x86-64 AVX2+FMA 自動ベクトル化
  - **GPU (CUDA)**: 全 11 層＋RGB→YCbCr＋Pooling＋Sigmoid を 1 カーネル起動に完全融合した依存ゼロ Pure CUDA エンジン（[tiny_koharu_cuda.cu](engine/tiny_koharu_cuda.cu)）
- **速度実測（i7-14700F / RTX 4070、RGB→YCbCr 前処理込み）**:

![End-to-End Inference Throughput Across Platforms](release/assets/speed_benchmark.png)

| モデル名 | Wasm-1T<br>(V8 SIMD128) | Windows C-1T / 16T<br>(`tiny_koharu.dll`) | ベアメタル Linux PID 1<br>(1T / 最速マルチスレッド) | RTX 4070 Pure CUDA<br>(Kernel Only / PCIe 転送込み) |
| --- | ---: | ---: | ---: | ---: |
| **`tiny-koharu-e2k-comic`** | **0.27 ms** (3,646/s) | 0.16 ms / 24,927/s | **0.06 ms** (16,215/s) / **151,852/s** | **481,710/s** / 231,898/s |
| **`tiny-koharu-e2k`** | **0.50 ms** (2,000/s) | 0.26 ms / 21,959/s | **0.11 ms** (9,494/s) / **110,336/s** | **322,290/s** / 186,331/s |
| **`tiny-koharu-e8k`** | **1.12 ms** (891/s) | 0.63 ms / 11,922/s | **0.25 ms** (4,049/s) / **44,240/s** | **124,609/s** / 98,461/s |
| **`tiny-koharu-30k`** | **10.29 ms** (97/s) | 6.18 ms / 1,378/s | **2.23 ms** (448/s) / **3,696/s** | **4,923/s** / 4,706/s |
| **`tiny-koharu-120k`** | **28.68 ms** (35/s) | 18.39 ms / 431/s | **6.62 ms** (151/s) / **1,116/s** | **1,315/s** / 1,300/s |

*(ベアメタル Linux 計測は Debian 12 カーネル直下で静的リンク `/init` を PID 1 として実行、CUDA 計測は Linux Mint + RTX 4070)*

## 使い方

### 1. ブラウザ / JS（ESM ラッパー）
```js
import { loadTinyKoharu } from "./release/tiny-koharu.mjs";

const scorer = await loadTinyKoharu("./release/wasm/tiny-koharu-30k.wasm", { imgSize: 256 });
const score = scorer.scoreImage(imgElement); // 0.0 .. 1.0
```
*(ローカルでデモを試す場合は `cd release && python -m http.server 8000` → `http://localhost:8000/demo.html`)*

### 2. Python（PyTorch / ORT 不要の軽量ローダー）
```python
from release.python.tiny_koharu_lite import TinyKoharuLite

with TinyKoharuLite("release/models/tiny-koharu-30k.tkh2", img_size=256) as scorer:
    print(scorer.score_path("sample.png"))
```

### 3. ONNX Runtime（Python / C# / Rust / TensorRT 等）
全 `.onnx` モデルに BT.601 RGB→YCbCr 変換と Sigmoid が内蔵されているため、リサイズ済み `uint8` RGB 配列 `[batch, H, W, 3]` をそのまま渡すだけで推論できます。
```python
import numpy as np, onnxruntime as ort
from PIL import Image

sess = ort.InferenceSession("release/onnx/tiny-koharu-30k.onnx", providers=["CPUExecutionProvider"])
rgb = np.asarray(Image.open("sample.png").convert("RGB").resize((256, 256)), dtype=np.uint8)
score = float(sess.run(["score"], {"rgb_u8": rgb[None]})[0][0])
```

### 4. Pure CUDA 融合エンジン（Linux / Windows・PyTorch / cuDNN 不要）
```bash
nvcc -O3 -arch=sm_89 -use_fast_math engine/tiny_koharu_cuda.cu -o tiny_koharu_cuda_bench
./tiny_koharu_cuda_bench release/models
```

### リリースビルド（再ビルド）
```powershell
.\scripts\build_release.ps1
```

## ディレクトリ構成
- `release/` — 配布用成果物（`models/*.tkh2`, `onnx/*.onnx`, `wasm/*.wasm`, `native/tiny_koharu.{dll,h,c}`, `native/tiny_koharu_cuda.cu`, `python/tiny_koharu_lite.py`, `tiny-koharu.mjs`, `demo.html`, `SHA256SUMS.txt`）
- `engine/` — 依存ゼロ C / Wasm 推論エンジン（`tiny_koharu.c`）
- `src/tiny_koharu/` — データ前処理・教師ラベリング・モデル定義・QAT・`.tkh2` 量子化・Python 推論エンジン
- `scripts/` — ダウンロード・前処理・蒸留学習・ベンチマーク・リリースビルド CLI

## クレジット・注意事項
- データセット: [`deepghs/danbooru2024`](https://huggingface.co/datasets/deepghs/danbooru2024) / [`deepghs/danbooru2024-webp-4Mpixel`](https://huggingface.co/datasets/deepghs/danbooru2024-webp-4Mpixel)
- 教師モデル: [`deepghs/anime_dbrating`](https://huggingface.co/deepghs/anime_dbrating)（OpenRAIL ライセンス）
- 本モデルはアニメ・漫画イラストの NSFW スコアリングおよび一次モデレーション補助（例：`score < 0.20` での安全側自動通過）を目的としています。
