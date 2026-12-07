# Lab 4: Model Optimization, Post-Training Quantization & Hardware Acceleration (Option B)

Post-Training Optimization & Hardware Acceleration of our Lab 3 champion **`A3: SegFormer-B0 (MiT-B0 + All-MLP decoder, 3.71M params)`** — exporting to **ONNX Runtime**, applying **FP16** and **INT8 Quantization (Dynamic & Static QDQ PTQ)**, systematically investigating **Calibration Methods (`MinMax`, `Entropy`, `Percentile 99.99%`) & Calibration Domains (`POV24` vs `Mixed48`)**, and measuring **warm-up stabilized `P50 / P95 / P99` Latency**, **CPU Thread Scaling**, and **Pareto Frontiers** across both `Mountain-POV-Road-43` (13 Held-out Test frames, native `640×320`) and `CamVid Test` (233 unseen urban roads).

---

## Pareto Frontier: Accuracy vs. Latency & Model Size

![Pareto Frontier](output/figures/fig1_pareto_frontier.png)

---

## Complete Benchmark Results (`SegFormer-B0`, `3.71M` params, Input `1×3×256×512`)

Hardware: **NVIDIA GeForce RTX 3060 Laptop GPU** (`torch 2.7.1+cu118`) & **16-thread x86-64 CPU** (`onnxruntime 1.32.0`, `intra_op_num_threads=8`, `ORT_ENABLE_ALL`). All latency runs preceded by explicit **warm-up passes** (`30` GPU / `10–12` CPU).

| ID | Configuration | Device | Calibration | Size (MB) | Compression | POV Test13 mIoU | `frame_038` | CamVid Test233 mIoU | P50 (ms) | P95 (ms) | P99 (ms) | FPS |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0`** | **PyTorch FP32 (CPU Baseline)** | CPU | None | `14.25` | `1.00×` | `0.9019` | `0.9400` | `0.7424` | `114.96` | `150.65` | `188.89` | `8.7` |
| **`B1`** | **PyTorch FP32 (GPU Baseline)** | GPU | None | `14.25` | `1.00×` | `0.9019` | `0.9400` | `0.7424` | **`13.03`** | **`16.64`** | **`20.65`** | **`76.7`** |
| **`B2`** | **PyTorch FP16 (Tensor Cores)** | GPU | None | `7.15` | `1.99×` | **`0.9020`** | `0.9400` | `0.7425` | `14.29` | `20.82` | `27.85` | `70.0` |
| **`O1`** | **ONNX Runtime FP32** (`ORT_ENABLE_ALL`) | CPU | None | `14.32` | `1.00×` | `0.9019` | `0.9400` | `0.7424` | `74.78` | `98.19` | `111.53` | `13.4` (`1.54×`) |
| **`O2`** | **ONNX Runtime FP16** | CPU | None | `7.24` | `1.97×` | `0.9019` | `0.9401` | `0.7424` | `90.68` | `107.05` | `112.57` | `11.0` |
| **`O3`** | **ONNX INT8 Dynamic** (`MatMul/Gemm`) | CPU | Dynamic | `7.44` | `1.92×` | **`0.9002`** | **`0.9422`** | `0.7443` | `61.89` | `78.28` | `91.08` | `16.2` (`1.86×`) |
| **`O4a`** | **ONNX INT8 Static QDQ** (`MinMax`) | CPU | MinMax (`POV24`) | **`4.20`** | **`3.40×`** | `0.8893` | `0.9407` | `0.7560` | `60.32` | `73.26` | `83.87` | `16.6` (`1.91×`) |
| **`O4b`** | **ONNX INT8 Static QDQ** (`Entropy`) | CPU | Entropy (`POV24`) | **`4.20`** | **`3.40×`** | `0.8893` | `0.9407` | `0.7560` | **`59.68`** | **`68.63`** | `77.15` | **`16.8`** (`1.93×`) |
| **`O4c`** | **ONNX INT8 Static QDQ** (`Percentile`) | CPU | Percentile 99.99% (`POV24`) | **`4.20`** | **`3.40×`** | `0.8919` | `0.9410` | `0.7493` | `64.02` | `79.20` | `101.69` | `15.6` (`1.80×`) |
| **`O4d`** | **ONNX INT8 Static QDQ** (`Mixed48`) | CPU | MinMax (`POV24+CamVid24`) | **`4.20`** | **`3.40×`** | `0.8911` | `0.9382` | **`0.7591`** | `61.32` | `72.75` | **`74.95`** | `16.3` (`1.87×`) |
| *Ref* | *Lab 1: Pure C++17 `SLIC+RAG`* | *CPU* | *Classical (6 scalars)* | *~0.00* | *—* | *0.8621* | *0.6813* | *—* | *56.10* | *—* | *—* | *17.8* |

### Calibration Study, Tail Latency (`P50/P95/P99`) & CPU Thread Scaling

![Calibration and Latency](output/figures/fig2_calibration_and_latency.png)

| CPU Threads (`intra_op`) | ONNX FP32 P50 (ms) | ONNX INT8 Dynamic P50 (ms) | ONNX INT8 Static (`O4d`) P50 (ms) | Static Speedup vs FP32 |
| :---: | :---: | :---: | :---: | :---: |
| **1 thread** *(embedded / edge simulation)* | `172.64` | `229.82` *(runtime overhead!)* | **`126.92`** | **`1.36×`** (`1.81×` vs Dyn) |
| **2 threads** | `113.86` | `117.80` | **`86.91`** | **`1.31×`** |
| **4 threads** | `94.78` | `79.14` | **`63.93`** | **`1.48×`** |
| **8 threads** | `72.20` | `67.38` | **`64.13`** | `1.13×` *(memory-BW saturated)* |

### Visual Quality Verification After Quantization

![Visual Quantization Comparison](output/figures/fig3_visual_quant_comparison.png)

---

## Key Engineering Findings & Production Recommendations

1. **Zero-Cost Graph Optimization (`B0 → O1`):** Simply exporting to ONNX Runtime (`ORT_ENABLE_ALL`) cuts CPU `P50` latency from `114.96 ms` to **`74.78 ms` (`1.54×` faster)** and `P99` tail latency from `188.89 ms` to `111.53 ms` with **`0.0000` accuracy loss**.
2. **Hardware Reality of FP16 (`B2` vs `O2`):** FP16 halves disk/memory footprint (`14.25 → 7.15 MB`) with zero accuracy degradation (`0.9020`). On x86 CPU without native AVX-512 FP16, `O2` casts FP16↔FP32 at runtime (`90.68 ms`, slower than FP32); on RTX 3060 GPU (`B2`), batch-1 inference of a compact `3.71M` ViT is kernel-launch-bound (`14.29 ms`, `70 FPS`) while halving VRAM.
3. **Why Static INT8 Calibration Matters (`O4a–O4d`):** All Static QDQ variants (per-channel `Conv/MatMul/Gemm`, leaving sensitive `LayerNorm/Softmax` in FP32) compress the model **`3.40×` (`14.25 → 4.20 MB`)** and accelerate CPU inference **`1.87–1.93×` (`59.7–61.3 ms`, `P99 = 74.95 ms` — `2.5×` lower tail latency than PyTorch CPU!)**:
   - **`Percentile 99.99%` (`O4c`)** achieves the highest Static PTQ accuracy on POV (`0.8919`, only `-0.010` drop) by clipping extreme Transformer activation outliers.
   - **`Mixed48` (`O4d`, calibrated on 24 POV + 24 CamVid frames)** achieves the best **cross-domain generalization (`0.7591` CamVid mIoU, `+0.0167` above FP32!)** alongside strong POV accuracy (`0.8911`) and the tightest `P99` CPU tail latency (`74.95 ms`).
   - On **1–4 CPU threads**, Static INT8 decisively beats Dynamic INT8 (`126.9 ms` vs `229.8 ms` on 1 thread) because activation scales are precomputed offline rather than computed dynamically on every frame.
4. **Recommended Production Configurations:**
   - **GPU Server / Workstation:** `B1/B2` PyTorch FP32/FP16 on RTX 3060 (**`70–77 FPS`**, `P95 < 21 ms`, `0.902` POV / `0.742` CamVid).
   - **CPU Production (Accuracy-First):** **`O3` ONNX INT8 Dynamic** (`7.44 MB`, `1.92×` smaller, **`0.9002` POV** `-0.0017`, `61.9 ms`, `16.2 FPS`).
   - **Edge / Low-Memory / Embedded CPU (Size & Tail-Latency First):** **`O4d` ONNX INT8 Static (`Mixed48`)** (`4.20 MB`, **`3.40×` smaller**, `0.8911` POV / **`0.7591` CamVid**, `P50 = 61.3 ms`, `P99 = 75.0 ms`, fastest at `1–4` threads!).

---

## Updated Model Card (`SegFormer-B0-CamVid2POV v2.0 — Optimized Deployment Suite`)

- **Base Model:** `SegFormer-B0` (`nvidia/mit-b0` + All-MLP decoder, `3.71M` params), Stage 1 trained on CamVid (`367/101/233`), Stage 2 Few-Shot adapted on `Mountain-POV-Road-43` (`24/6/13`) with Differential LR (`0.2×` encoder).
- **Intended Use:** Research & educational real-time binary road segmentation benchmarking across GPU and CPU/edge runtimes. **Not** certified for safety-critical autonomous driving.
- **Deployment Profiles & Verified Metrics:**
  - **GPU High-FPS (`PyTorch FP16`):** `7.15 MB` | `POV mIoU = 0.9020` | `CamVid = 0.7425` | `P50 = 14.3 ms` (`70.0 FPS`) | `P95 = 20.8 ms`.
  - **CPU High-Accuracy (`ONNX INT8 Dynamic`):** `7.44 MB` (`1.92×`) | `POV mIoU = 0.9002` | `CamVid = 0.7443` | `P50 = 61.9 ms` (`16.2 FPS`) | `P95 = 78.3 ms`.
  - **Edge / Compact CPU (`ONNX INT8 Static Mixed48`):** `4.20 MB` (`3.40×`) | `POV mIoU = 0.8911` | `CamVid = 0.7591` | `P50 = 61.3 ms` (`16.3 FPS`, `126.9 ms` @ 1-thread) | `P95 = 72.8 ms` | `P99 = 75.0 ms`.
- **Calibration Data & Leakage Guarantee:** Static PTQ calibration uses **strictly Train splits** (`24` POV Train frames or `24` POV Train + `24` CamVid Train = `48` frames); Val and Test splits are never exposed during calibration.
- **Limitations:** Batch-1 GPU FP16 is kernel-launch-bound on eager PyTorch (further GPU speedup would require TensorRT engine compilation); x86 CPU lacks native AVX-512 FP16 instructions so FP16 ONNX is intended for storage reduction or mobile/GPU runtimes rather than x86 CPU speed.

---

## Reproduce

```bash
pip install onnx onnxruntime onnxscript
python lab4_optimization/src/optimize_benchmark.py
python lab4_optimization/src/make_figures.py
```
