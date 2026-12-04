# Lab 3: Neural Road Surface Segmentation & Few-Shot Domain Adaptation (CNN vs. Vision Transformer)

Comparative study of modern neural Computer Vision architectures (**Custom Residual Attention U-Net** vs. **SegFormer-B0 Vision Transformer**) trained on the official **CamVid** road dataset (`701` frames: `367 Train / 101 Val / 233 Test`) and adapted via **Few-Shot Domain Adaptation** (`24 Train / 6 Val`) to our custom **`Mountain-POV-Road-43`** dataset — evaluated apples-to-apples on the **exact same 13 held-out Test frames (`640×320`)** as Lab 1's classical C++17 SLIC+RAG segmenter.

---

## Visual Comparison: Domain Shift & Few-Shot Adaptation

![Visual Comparison](output/figures/fig1_visual_comparison.png)

> Look at row 4 (`frame_038.png` — Lab 1's hardest failure case caused by an open convertible side window lacking UV windshield tint + glass glare): Lab 1 C++ SLIC+RAG dropped to **`0.681` IoU**, Zero-Shot SegFormer scored **`0.601`**, and Few-Shot Adapted **SegFormer-B0 (`A3`)** solved it cleanly at **`0.940` IoU** (`+0.259` over Lab 1!).

---

## Benchmark Results (NVIDIA RTX 3060 Laptop GPU, AMP FP16)

### Stage 1: Official CamVid Source-Domain Benchmark & Ablation (`233` Test Frames)

| Experiment | Architecture | Params | CamVid Test mIoU | CamVid Test mDice | Precision | Recall | GPU Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1:** `ResUNet` (no Attn/ASPP) + `BCE` + NoAug | Custom CNN | `3.20M` | `0.8654` | `0.9248` | `0.9056` | `0.9514` | `17.6 ms/f` |
| **E2:** `+ Attention Gates + ASPP` + `BCE` + NoAug | Custom CNN | `2.43M` | `0.8780` (`+0.013`) | `0.9324` | `0.9293` | `0.9424` | `19.0 ms/f` |
| **E3:** `+ BCE+Dice` + Train-Only Augmentations | Custom CNN | `2.43M` | `0.8783` | `0.9328` | `0.9152` | `0.9550` | `16.8 ms/f` |
| **E4:** **`SegFormer-B0` (`MiT-B0`)** + `BCE+Dice` + TrainAug | Vision Transformer | `3.71M` | **`0.9198`** (`+0.042`) | **`0.9568`** | **`0.9489`** | **`0.9678`** | **`16.8 ms/f`** |

### Stages 2 & 3: Cross-Domain Zero-Shot vs. Few-Shot Adaptation on `Mountain-POV-Road-43` (`13` Held-out Test Frames, Native `640×320`)

| Stage / Experiment | Adaptation Strategy | POV Test13 mIoU | POV Test13 mDice | Precision | Recall | `frame_038` IoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Lab 1 Reference:** C++17 `SLIC + Mahalanobis RAG` | Classical (6 Lab stats, CPU) | `0.8621` | `0.9254` | `0.9270` | `0.9273` | `0.6813` |
| **Z1 (Before):** `ResAttentionUNet` Zero-Shot | CamVid weights only | `0.0912` | `0.1432` | `0.2272` | `0.1177` | — |
| **Z2 (Before):** `SegFormer-B0` Zero-Shot | CamVid weights only | `0.3935` (`4.3×` CNN) | `0.5266` | `0.5471` | `0.5506` | `0.6015` |
| **A1 (After):** `ResAttentionUNet` Few-Shot Adapted | `24` Train / `6` Val POV + Augs | `0.8900` (`+0.799`) | `0.9411` | `0.9275` | **`0.9578`** | `0.9207` |
| **A2 (Ablation):** `SegFormer-B0` Frozen Encoder | Decoder-only on POV | `0.8712` | `0.9306` | **`0.9457`** | `0.9168` | — |
| **A3 (Proposed):** **`SegFormer-B0` Full Fine-Tune** | Differential LR (`0.2×` enc) + Augs | **`0.9019`** (`+0.040` vs Lab 1) | **`0.9482`** | `0.9418` | `0.9557` | **`0.9400`** |

![Cross-Domain Benchmark](output/figures/fig2_cross_domain_benchmark.png)

### Training & Few-Shot Adaptation Dynamics

![Learning Curves](output/figures/fig3_learning_curves.png)

---

## Project Structure

```text
lab3_neural_cv/
├── src/
│   ├── datasets.py          # CamVid (367/101/233) & POV (24/6/13) loaders + Train-ONLY augmentations
│   ├── losses.py            # BCE, BCE+SoftDice, Focal+Dice loss implementations
│   ├── models.py            # Custom ResAttentionUNet (CNN+ASPP+AttnGates) & SegFormer-B0 (ViT)
│   ├── train_eval.py        # Full 3-stage training, ablation, Zero-Shot & Few-Shot adaptation pipeline
│   └── make_figures.py      # Generates all 3 report figures
└── output/
    ├── metrics.csv          # Complete Stage 1/2/3 benchmark metrics
    ├── history.json         # Epoch-by-epoch training & validation learning curves
    ├── pov_per_frame.json   # Per-frame POV Test & frame_038 IoU comparison
    └── figures/             # Publication-ready figures (fig1..fig3)
```

---

## Reproduce

Requires Python 3.10+, PyTorch with CUDA, `torchvision`, `transformers`, `Pillow`, `matplotlib`:

```bash
# 1. Clone official CamVid (701 frames) into lab3_neural_cv/data/camvid_repo/CamVid
git clone --depth 1 --filter=blob:none --sparse https://github.com/alexgkendall/SegNet-Tutorial.git lab3_neural_cv/data/camvid_repo
git -C lab3_neural_cv/data/camvid_repo sparse-checkout set CamVid

# 2. Run full Stage 1 (CamVid) -> Stage 2 (Zero-Shot) -> Stage 3 (Few-Shot POV) pipeline
python lab3_neural_cv/src/train_eval.py --camvid-epochs 20 --pov-epochs 25 --batch-size 8

# 3. Generate figures
python lab3_neural_cv/src/make_figures.py
```

---

## Model Card (`SegFormer-B0-CamVid2POV v1.0`)
- **Intended Use:** Research/educational binary road segmentation and cross-domain few-shot adaptation study. **Not** certified for safety-critical autonomous driving.
- **Architecture & I/O:** Hierarchical Vision Transformer encoder (`nvidia/mit-b0`) + lightweight All-MLP segmentation decoder (`3.7M` params); input `256×512` ImageNet-normalized RGB, output upsampled binary road probability map (`640×320` native evaluation).
- **Training Data:** Stage 1 — CamVid official Train (`367` frames, Val `101`); Stage 2 — `Mountain-POV-Road-43` chronological Train (`24` frames, Val `6`) with Train-only geometric/photometric augmentations.
- **Performance:** CamVid Test (`233` frames): **`0.9198` mIoU** (`0.9568` mDice); POV Held-out Test (`13` frames): **`0.9019` mIoU** (`0.9482` mDice), **`14.9 ms/frame`** on RTX 3060 GPU; `frame_038`: **`0.9400` IoU**.
- **Limitations & Ethics:** Requires GPU for fast training/inference (~`3.7M` params vs. `6` scalars in Lab 1); Zero-Shot drop (`0.3935`) confirms vulnerability to unseen camera mounts/interiors without few-shot calibration; single-route rural daytime target data.

## Data Card (`CamVid + Mountain-POV-Road-43`)
- **Source Domain (`CamVid`):** Brostow et al. (PRL 2009), SegNet-Tutorial split (`367 Train / 101 Val / 233 Test = 701` frames, `480×360`), UK urban dashcam; binary road extracted from official class ID `3` (`Road`).
- **Target Domain (`Mountain-POV-Road-43`):** Custom `2:14` Ukrainian rural mountain POV convertible footage, `43` curated `640×320` frames with polygon GT masks (chronological `24 Train / 6 Val / 13 Test`, `11.27%` road pixels — zero leakage, Train-only augmentations).
- **Biases:** CamVid is UK urban daytime (left-hand traffic, no cabin interior); POV is Ukrainian rural daytime overcast with convertible cabin occlusion.
