# Lab 5: Reproducibility & Continual Test-Time Domain Adaptation (`CoTTA`, CVPR 2022)

> **Course:** Structural Pattern Recognition Methods (SMoPR) — Anton Habuniia, FI-51mn  
> **Track:** Option В (Domain Adaptation) + Controlled Reproducibility & Ablation Study  
> **Reproduced Paper:** Qin Wang, Olga Fink, Luc Van Gool, Dengxin Dai, *"Continual Test-Time Domain Adaptation"*, **CVPR 2022** ([arXiv:2203.13591](https://arxiv.org/abs/2203.13591))  
> **Comparison TTA Baseline:** Dequan Wang et al., *"Tent: Fully Test-Time Adaptation by Entropy Minimization"*, **ICLR 2021** ([arXiv:2006.10726](https://arxiv.org/abs/2006.10726))  
> **Backbone:** `SegFormer-B0` (`3.71M` params, Lab 3 checkpoints `E4` & `A3`) on **NVIDIA GeForce RTX 3060 Laptop GPU**

---

## 1. Objective & Paper Methodology Reproduced

In continual real-world deployment (such as autonomous driving under sudden weather transitions), target distributions shift non-stationarily over time without ground-truth labels. Standard Test-Time Adaptation (**TENT**, ICLR 2021) minimizes Shannon entropy on normalization layers, but accumulates pseudo-label errors and suffers **catastrophic forgetting** across sequential domain shifts.

We faithfully re-implemented **CoTTA (CVPR 2022)** from scratch in PyTorch (`src/tta_methods.py`) for binary road segmentation on `SegFormer-B0` (`MiT-B0` + MLP Decode Head), preserving all four algorithmic pillars:
1. **Weight-Averaged EMA Teacher (Eq. 3):** $\theta'_{t} \leftarrow \alpha\,\theta'_{t-1} + (1-\alpha)\,\theta_{t}$ (tested at both $\alpha=0.99$ for 233-frame streams and exact paper default $\alpha=0.999$).
2. **Confidence-Gated Augmentation-Averaged Pseudo-Labels (Eq. 2):** When source anchor confidence $c(x_t) < a_p$ (calibrated strictly on clean Validation to $a_p = 0.990$ for CamVid and $0.988$ for Dry POV), teacher predictions are averaged over **6 multi-scale + horizontal-flip views** ($\{0.85, 1.0, 1.15\} \times \{\text{orig}, \text{hflip}\}$).
3. **Soft Consistency Student Update (Eq. 1):** Student parameters are updated online ($B=1$) via soft binary cross-entropy against $\tilde{y}_t$.
4. **Stochastic Weight Restoration (Eq. 4):** After each step, every student weight element is independently restored to frozen source $\theta_0$ with probability $p_{\text{rst}} = 0.01$ to anchor long-horizon knowledge and prevent drift.

---

## 2. Experiment 1: `CamVid-C` Controlled Continual Shift & Ablation Study

Streaming `E4 SegFormer-B0` (Clean `CamVid Test 233` = **`0.9198`** mIoU) sequentially through 4 deterministic severity-5 corruptions (**`4 × 233 = 932` frames**, zero labels), followed immediately by a **Clean `CamVid Test 233` Retention** audit (no further updates):

| Configuration | Gaussian Noise | Motion Blur | Rain & Dark | Heavy Fog | **Mean Corrupted mIoU** | **Clean After (Δ Forget)** | Aug-Gate % | GPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Source-Only (E4 Frozen)` | `0.6295` | `0.6945` | `0.7264` | `0.4642` | `0.6287` | `0.9198` (`+0.0000`) | `0.0%` | `30.8 ms/f` |
| `TENT (ICLR 2021, Norm-only, lr=1e-3)` | `0.6801` | `0.6929` | `0.5720` | `0.5681` | `0.6283` | `0.6399` (**`-0.2799`**) | `0.0%` | `47.8 ms/f` |
| **`CoTTA Full (a=0.99, p=0.01, AugAvg)`** | **`0.7190`** | **`0.8013`** | `0.6868` | **`0.5652`** | **`0.6931` (`+6.44%`)** | **`0.9151` (`-0.0047`)** | `95.2%` | `229.8 ms/f` |
| **`CoTTA Paper-Alpha (a=0.999, p=0.01)`** | **`0.7191`** | `0.7185` | **`0.7541`** | **`0.5647`** | **`0.6891` (`+6.04%`)** | **`0.9232` (`+0.0034`)** | `95.2%` | `229.1 ms/f` |
| `Ablation: w/o Stochastic Restore (p=0)` | `0.7182` | `0.7460` | `0.5872` | `0.5072` | `0.6397` (`-5.34%`) | `0.8667` (`-0.0531`) | `95.2%` | `185.1 ms/f` |
| `Ablation: w/o Aug-Averaging (1-view)` | `0.5847` | `0.6791` | `0.6932` | `0.4721` | `0.6073` (`-8.58%`) | `0.9031` (`-0.0167`) | `0.0%` | `149.8 ms/f` |
| `Sensitivity: High-LR (lr=5e-4, 5×)` | `0.0189` | `0.0000` | `0.0000` | `0.0000` | **`0.0047` (Collapse)** | `0.0509` (`-0.8689`) | `95.2%` | `236.9 ms/f` |

![CamVid-C Continual Adaptation & Stability-Plasticity Trade-off](output/figures/fig1_camvid_c_continual.png)

---

## 3. Experiment 2: `CamVid → Mountain-POV-Road-43` (Zero-Label Structural-Shift Boundary)

Streaming all `43` chronological POV frames (`frame_001`–`frame_054`, **0 target labels**) from `E4` (`CamVid`-only), evaluated natively at `640×320` on `POV Test 13` and `frame_038.png`, plus post-stream `CamVid Test 233` retention:

| Method | Target Labels | POV Test 13 mIoU | Hard Glare `frame_038` IoU | Post-Stream CamVid Retention |
| :--- | :---: | :---: | :---: | :---: |
| `Z2 Zero-Shot (E4 Frozen)` | `0` | `0.3937 ± 0.2162` | `0.6015` | `0.9198` |
| `TENT (ICLR 2021)` | `0` | **`0.4958 ± 0.1452` (`+10.21%`)** | `0.6896` | `0.8770` (`-4.28%`) |
| **`CoTTA Full (CVPR 2022)`** | `0` | **`0.4639 ± 0.2437` (`+7.02%`)** | **`0.7185` (`+11.70%`)** | **`0.9238` (`+0.40%`)** |
| `CoTTA w/o Restore` | `0` | `0.4780 ± 0.2386` | `0.7327` | `0.9234` |
| *Reference: Lab 1 Pure C++17 `SLIC+RAG`* | *Dev prior* | *`0.8621`* | *`0.6813`* | *N/A* |
| *Reference: Lab 3 `A3` Few-Shot Fine-Tune* | *`24` masks* | *`0.9019 ± 0.0257`* | *`0.9400`* | *`0.7425`* |

![Ablation Study and CamVid-to-POV Boundary](output/figures/fig2_ablation_and_pov_bridge.png)

**Honest Boundary Finding:** Unsupervised TTA improves Zero-Shot POV segmentation by **`+7.0%` to `+10.2%` mIoU** (and `+11.7%` on `frame_038`) without a single mask, while CoTTA preserves `100%` of CamVid accuracy (`0.9238`). However, TTA alone **cannot** close the `~40%` gap to 24-frame supervised `A3 (0.9019)` because `CamVid → POV` introduces a severe **structural layout shift** (interior cabin dashboard/A-pillars occluding ~60% of the viewport) rather than purely photometric/weather noise.

---

## 4. Experiment 3: Real-World Continual Weather Drift (`A3 Dry → raw_video/rain.mov`)

Using real 60.2-second driving footage (`raw_video/rain.mov`, `1408×1872` @ `30 FPS`, sampled at `5 FPS` = **`301` frames**, windshield ROI `crop=1160:580:140:500 → 512×256`) recorded ~10 minutes before the Lab 1 top-down clip:
- **Phase 1 (`0–10 s`):** Dry clear road (top-up cabin).
- **Phase 2 (`10–35 s`):** Sudden rain onset, droplets across glass, cyclist on shoulder (`t=12 s`), and wiper blade sweeping directly across the road (`t=25 s`).
- **Phase 3 (`35–60 s`):** Heavy storm & blinding white wet-asphalt specular glare (`t=48 s`).

| Method (Initialized from Dry `A3`) | Dry `0–10s` TempIoU | Rain `10–35s` TempIoU | **Storm `35–60s` TempIoU** | Storm Entropy | **Post-Storm Dry POV Test 13 (Δ)** | **Post-Storm CamVid Test 233 (Δ)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A3 Source-Only (Frozen)` | `0.751` | `0.655` | `0.609` | `0.0394` | `0.9019` (`+0.0000`) | `0.7424` (`+0.0000`) |
| `TENT (ICLR 2021)` | `0.773` | `0.666` | `0.677` | `0.0122` *(overconf.)* | `0.8986` (`-0.0033`) | `0.6673` (`-0.0751`) |
| **`CoTTA Full (p=0.01)`** | `0.760` | `0.653` | **`0.657` (`+4.8%`)** | `0.0499` | **`0.9013` (`-0.0007`)** | **`0.6640` (`-0.0784`)** |
| `CoTTA w/o Restore (p=0)` | `0.760` | `0.663` | `0.660` | `0.0541` | `0.8934` (`-0.0085`) | **`0.3483` (`-0.3941`!!)** |

![Real-World Rain Continual Drift & Post-Storm Retention](output/figures/fig3_rain_continual_drift.png)

![Qualitative Visual Comparison on CamVid-C & rain.mov](output/figures/fig4_visual_comparison.png)

---

## 5. Claims vs. Evidence Audit (CoTTA, CVPR 2022)

| # | Paper Claim (Wang et al., CVPR 2022) | Verdict | Measured Evidence on `SegFormer-B0` |
| :---: | :--- | :---: | :--- |
| **1** | CoTTA outperforms Source-Only and TENT under continual multi-domain shifts | **Confirmed** | On 4-shift `CamVid-C` (932 f): CoTTA Full **`0.6931`** vs Source `0.6287` (`+6.44%`) & TENT `0.6283` (`+6.48%`). |
| **2** | TENT suffers severe catastrophic forgetting on continual streams; CoTTA prevents it | **Confirmed** | After 932 shifted frames, TENT loses **`-27.99%`** Clean CamVid (`0.9198 → 0.6399`); CoTTA Full loses only `-0.47%` (`0.9151`) and `α=0.999` achieves **`+0.34%`** (`0.9232`). |
| **3** | Stochastic Restoration (`p=0.01`) is essential against long-term drift & forgetting | **Confirmed** | Removing restoration drops `CamVid-C` by `-5.34%` (Clean forgetting `11×` worse: `-5.31%`), and after 60s of real `rain.mov` causes **`-39.41%`** collapse of general CamVid road features (`0.7424 → 0.3483`)! |
| **4** | Augmentation-averaged pseudo-labels stabilize self-training under large shifts | **Confirmed** | Removing Eq. 2 drops `CamVid-C` by **`-8.58%`** (`0.6931 → 0.6073`, worse than frozen Source `0.6287`). |
| **5** | Unsupervised TTA bridges arbitrary domain shifts without labels | **Bounded / Refuted for Layout Shift** | Works well on photometric/weather shifts (`+6.4%` CamVid-C, `+4.8%` storm stability), but on structural `CamVid → POV` (60% cabin occlusion) reaches only `0.464–0.496` vs `0.902` with 24 supervised target frames. |
| **6** | Practical online test-time deployment feasibility | **Partially Confirmed (Caveat)** | 6-view TTA + full-model backprop incurs **`7.5×` GPU latency overhead** (`30.8 → 229.8 ms/f`, ~4.4 FPS on RTX 3060) and is highly LR-sensitive (`5×` LR causes instant collapse to `0.0047` mIoU). |

---

## 6. AI Audit Log (Mandatory Reproducibility & Hallucination Disclosure)

- **LLM / Agent Used:** Google Antigravity Agentic Coding Assistant (interactive implementation, debugging, validation calibration, and plotting).
- **Key Prompts Used:**
  1. Designing an Option В reproducibility protocol mapping `CoTTA (CVPR 2022)` & `TENT (ICLR 2021)` onto Lab 3's `SegFormer-B0` checkpoints and Anton's `raw_video/rain.mov`.
  2. Implementing `corruptions.py`, `tta_methods.py`, `run_experiments.py`, `make_figures.py`, and `make_demo_video_lab5.py`.
- **Real Errors, Assumptions & Debugging Fixes Encountered:**
  1. **Multi-Class vs. Binary Confidence Threshold Trap (`ap = 0.92 → 0.990`):** Initial translation directly ported CoTTA's 19-class Cityscapes threshold (`ap = 0.92`). Validation-only profiling (`calibrate_val.py`) caught that binary road segmentation has `~85–88%` easy background pixels, inflating clean `mean(max(p, 1-p))` to `0.9946` (`p10 = 0.9934`) — meaning `ap = 0.92` would have silently disabled Eq. 2 augmentation averaging on shifted images! Recalibrating strictly on clean validation (`ap = 0.990` CamVid, `0.988` POV) fixed gating cleanly without test leakage.
  2. **Initial Mild Corruption Calibration:** First draft of `heavy_fog` and `motion_blur` left `SegFormer-B0` at `0.947` / `0.903` Val mIoU (too easy to stress-test TTA). Strengthened to authentic severity-5 perturbations (`0.458–0.744` Val mIoU) before running any Test set evaluation.
  3. **ROI Geometry Shift on `rain.mov`:** Assumed `rain.mov` matched Lab 1's `1600×2128` crop (`x=300, y=560`); `ffprobe` + visual grid inspection caught that `rain.mov` is `1408×1872` with a left-shifted camera angle, so ROI was corrected to `crop=1160:580:140:500 → 512×256`.
  4. **Dataset Constructor Signature Mismatch:** `calibrate_val.py` initially passed 3 positional args `(frames_dir, masks_dir, split="val")` to Lab 3's `POVRoadDataset`, raising `TypeError`; inspected `lab3_neural_cv/src/datasets.py` and fixed to `POVRoadDataset(PROJECT_ROOT, split="val")`.
  5. **SegFormer `B=1` Normalization & Dropout Stability:** Calling `.train()` globally at `batch_size=1` injects random Dropout noise into pseudo-labels; resolved by keeping `Dropout` in `.eval()` for CoTTA while enabling `requires_grad=True` on all weights, and enabling spatial test-batch statistics exclusively on `BatchNorm2d` for TENT.

---

## 7. Reproduce

```bash
# 1. Extract 5 FPS windshield frames from raw_video/rain.mov (1408x1872 -> 512x256)
ffmpeg -y -i raw_video/rain.mov -vf "fps=5,crop=1160:580:140:500,scale=512:256" lab5_reproducibility/output/rain_frames_5fps/rain_%04d.png

# 2. Run all 3 experiments (CamVid-C + Ablations, CamVid->POV, rain.mov Dry->Rain + Retention)
python lab5_reproducibility/src/run_experiments.py

# 3. Generate publication figures (fig1..fig4)
python lab5_reproducibility/src/make_figures.py

# 4. Render Full HD 3-panel live comparison video (gitignored MP4)
python lab5_reproducibility/src/make_demo_video_lab5.py
```
