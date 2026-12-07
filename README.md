# Road Surface Segmentation & Sequence Labeling (Pure C++17)

> **Course Repository (SMoPR — Structural Pattern Recognition Methods, Anton Habuniia, FI-51mn)**
> - **Lab 1 (this directory):** Road Surface Segmentation (`M1` RGB K-Means, `M2` 6D Lab+XY+Texture K-Means++, `M3` SLIC Superpixels + Mahalanobis RAG Region Growing) — `0.8805 mIoU` (`0.8621` Test, Pure C++17).
> - **Lab 2 ([`lab2_sequences/`](lab2_sequences/)):** Driver Road-Attention Sequence Labeling (`671` timesteps @ `5 FPS`, `M1` Gaussian NB, `M2` Causal Window Softmax + Median, `M3` Gaussian HMM + Viterbi / Causal Forward / Full-Cov Cholesky) — `0.8625` Test Macro-F1, `90.84%` Acc, `1.000` Edit Score (Pure C++17).
> - **Lab 3 ([`lab3_neural_cv/`](lab3_neural_cv/)):** Modern Neural CV & Few-Shot Domain Adaptation (`CamVid` 701 frames → `Mountain-POV-Road-43`, Custom **Res-Attention U-Net + ASPP** vs **SegFormer-B0 Vision Transformer**) — `0.9198` CamVid Test mIoU, **`0.9019`** POV Test mIoU, fixes Lab 1's `frame_038` failure (`0.681 -> 0.940` IoU, PyTorch on RTX 3060).
> - **Lab 4 ([`lab4_optimization/`](lab4_optimization/)):** Post-Training Optimization & Hardware Acceleration of `SegFormer-B0 (A3)` — ONNX Runtime (`FP32` / `FP16` / `INT8 Dynamic` / `INT8 Static QDQ` across `MinMax`, `Entropy`, `Percentile`, and `Mixed48` calibration), **`3.40×` compression (`14.25 → 4.20 MB`)**, **`1.93×` CPU speedup (`115.0 → 59.7 ms`, `2.5×` lower P99 tail latency)**, `70–77 FPS` on RTX 3060, and Pareto Frontier analysis.
> - **Lab 5 ([`lab5_reproducibility/`](lab5_reproducibility/)):** Scientific Reproducibility & Continual Test-Time Domain Adaptation (**`CoTTA`, Wang et al., CVPR 2022** vs **`TENT`, ICLR 2021**) on `SegFormer-B0` — **`+6.44%` mIoU** across 4 continual `CamVid-C` shifts (`0.6931` vs `0.6287` Source & `0.6283` TENT) with near-zero forgetting (`0.9151` / `0.9232` vs TENT's `-28.0%` collapse), 7-way Ablation & LR Sensitivity study, `CamVid → POV` zero-label boundary analysis, and live **Dry → Sudden Rain → Heavy Storm** adaptation (`raw_video/rain.mov`, `+4.8%` storm temporal stability, `0.9013` Dry POV retention vs `-39.4%` general-feature collapse without Stochastic Restoration).

From-scratch implementation and comparative evaluation of classical clustering and superpixel segmentation algorithms for binary road asphalt segmentation on first-person (POV) mountain-road driving footage.

Built in **Pure C++17** with zero ML/CV library dependencies (only single-header `stb_image` / `stb_image_write` for PNG I/O and `ffmpeg` for video frame extraction).

---

## Visual Results

![Visual Comparison](output/figures/fig1_visual_comparison.png)

## Benchmark Summary

Evaluated with a strict **chronological 70/30 split** (`30` Dev frames `frame_001`–`frame_039`, `13` unseen Held-out Test frames `frame_040`–`frame_054`) to prevent temporal data leakage.

| Method | Dev mIoU (30f) | Test mIoU (13f) | All mIoU (43f) | All mDice | Precision | Recall | CPU Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1:** Naive RGB K-Means (`K=5`) | `0.3253` | `0.3304` | `0.3269` | `0.4552` | `0.3337` | `0.7567` | `30.9 ms` |
| **M2:** 6D Lab+XY+Texture K-Means++ (`K=12`) | `0.7056` | `0.7320` | `0.7136` | `0.8198` | `0.7471` | `0.9195` | `170.2 ms` |
| **M3a:** SLIC (`N_sp=600`) + Seeded RG (Raw) | `0.8806` | `0.8504` | `0.8715` | `0.9303` | `0.9374` | `0.9265` | `54.6 ms` |
| **M3b:** SLIC + Seeded RG + Topological Post-Proc | **`0.8884`** | **`0.8621`** | **`0.8805`** | **`0.9354`** | **`0.9413`** | **`0.9327`** | **`56.1 ms`** |

![Benchmark Summary](output/figures/fig2_benchmark_summary.png)

### Dev-Set Hyperparameter Ablation

![Ablation Curves](output/figures/fig3_ablation_curves.png)

---

## Key Technical Highlights
- **Domain Discovery (Dev EDA):** Automotive UV-tinted windshield glass shifts exterior asphalt chromaticity in CIE $L^*a^*b^*$ to $(L^* = 65.90 \pm 5.21,\; a^* = -7.04 \pm 2.39,\; b^* = +12.14 \pm 2.42)$, whereas interior matte-gray dashboard plastic sits at median $b^* = +4.70$. A Dev-calibrated diagonal Mahalanobis prior cleanly separates asphalt from both interior dashboard plastic ($>3\sigma$) and surrounding vegetation ($>5\sigma$).
- **SLIC $O(N)$ Superpixels + Region Adjacency Graph BFS:** Enforces topological connectivity so region growing stops cleanly at the dark windshield wiper strip and A-pillar, preventing jumps onto the dashboard or rearview mirror (~17.8 FPS on CPU).
- **Topological Hole Filling vs. Morphological Closing:** Ablation on Dev proved that disk morphological closing (`r = 2..9`) degrades boundary precision on curves (`0.8656 -> 0.8354`), while exterior flood-fill hole filling (`r = 0`) cleanly bridges the white center lane marking without altering outer boundaries.

---

## Project Structure

```text
.
├── CMakeLists.txt           # C++17 build configuration (no OpenCV required)
├── src/
│   ├── extract.cpp          # ROI frame extractor (ffmpeg wrapper)
│   ├── eda_dev.cpp          # Dev-set CIE L*a*b* EDA (calibrates RoadLabPrior)
│   └── segment.cpp          # M1, M2, M3a, M3b implementations + benchmark & ablation runner
├── third_party/             # stb_image.h & stb_image_write.h (public domain)
├── raw_video/               # Place source video here (ignored by git)
├── frames/                  # 43 curated 640x320 windshield-ROI PNG frames
├── masks_gt/                # 43 binary GT masks + MakeSense.ai COCO JSON annotations
└── output/
    ├── metrics.csv          # Full per-frame Dev/Test benchmark results
    ├── ablation.csv         # Dev-set hyperparameter sweep results
    └── figures/             # Report figures (visual comparison, benchmark, ablation)
```

---

## Build & Reproduce

Requires **CMake >= 3.16** and any **C++17** compiler (`g++`, `clang++`, or MSVC):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Reproduce Dev-set CIE L*a*b* prior calibration (Road vs Dashboard vs Background)
./build/eda_dev

# Run full Dev/Test benchmark (writes overlays + output/metrics.csv)
./build/segment

# Run Dev-set hyperparameter ablation (writes output/ablation.csv)
./build/segment --ablation
```

---

## Model Card (`SLIC-RG-RoadSeg v1.0`)
- **Intended Use:** Educational/research road surface segmentation on CPU without GPU/deep-learning dependencies. **Not** intended for safety-critical autonomous driving.
- **Architecture & I/O:** Input `640×320` RGB PNG → sRGB-to-CIE $L^*a^*b^*$ + $7\times 7$ Sobel texture + SLIC (`N_sp=600, m=18, 7 iters`) + RAG multi-seed BFS (`d_M <= 2.6, d_local <= 9.5, T <= 10.0`) + exterior flood-fill hole filling + area filter (`>= 250 px`) → Output `640×320` binary mask.
- **Performance:** Dev `0.8884` mIoU (`0.9398` mDice); Held-out Test `0.8621` mIoU (`0.9254` mDice, `0.9270` Prec, `0.9273` Rec); `56.1 ms/frame` (~17.8 FPS on CPU).
- **Limitations & Ethics:** Sensitive to severe lighting changes (night, wet reflections, harsh sun) and un-tinted exterior views (`frame_038`, open convertible side window). Source footage contains no identifiable faces or license plates.

## Data Card (`Mountain-POV-Road-43`)
- **Source:** Custom `2:14` (`134.15 s`) POV driving video (`1600×2128`, 30 fps, HEVC, `4,024` raw frames).
- **Curation & Labeling:** Sampled every `2.5 s` + windshield ROI crop (`1280×640 -> 640×320`) yielding `54` candidates; manually removed `11` severe head-turn/occluded frames → **`43` curated frames**. Polygon-annotated in [MakeSense.ai](https://www.makesense.ai/) (`80` polygons, class `road`) and rasterized to binary PNG masks.
- **Split & Class Balance:** Chronological `70/30` split (`30` Dev / `13` Test); `11.27%` road pixels vs. `88.73%` background (~`1:8` imbalance).
- **License & Biases:** CC BY-NC 4.0. Single route, overcast spring/summer lighting, single vehicle with UV-tinted windshield, no night scenes or heavy traffic.
