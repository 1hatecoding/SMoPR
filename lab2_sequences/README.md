# Lab 2: Driver Road-Attention Sequence Labeling (Pure C++17)

From-scratch C++17 implementation and comparative evaluation of sequence labeling models (Gaussian Naive Bayes, Causal Sliding-Window Softmax + Median Filter, and Diagonal/Full-Covariance Gaussian HMM with Forward Filtering and Log-Space Viterbi Decoding) on a multivariate time series extracted directly from Lab 1's road surface segmenter.

**Zero external ML/CV libraries** — `sequence_models.cpp` uses only the C++17 standard library (STL).

---

## Sequence Labeling Timeline

![Timeline Comparison](output/figures/fig1_timeline_comparison.png)

## Benchmark Summary

Evaluated with a strict **chronological split** (zero future leakage — Z-score standardization and Markov parameters fitted on Train only; hyperparameters selected on Val only):
- **Train:** `0.0 – 86.0 s` (`430` steps, `64.1%`)
- **Val:** `86.0 – 108.0 s` (`110` steps, `16.4%`)
- **Held-out Test:** `108.0 – 134.2 s` (`131` steps, `19.5%`)

| Model | Train F1 | Val F1 | **Test Macro-F1** | **Test Acc** | **Edit Score** | **Switches (Pred/GT)** | CPU Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1:** Framewise Gaussian NB *(Baseline)* | `0.8096` | `0.5717` | `0.7605` | `83.21%` | `0.3750` | `15 / 5` | `0.16 ms` |
| **M2:** Causal Window Softmax + Med (`W=5, R=2`) | `0.8058` | `0.4064` | `0.8500` | `85.50%` | `0.6667` | `8 / 5` | `13.20 ms` |
| **M3a:** Diag-HMM (Causal Forward, online) | `0.8167` | `0.4058` | `0.7674` | `80.92%` | `0.5455` | `10 / 5` | `0.26 ms` |
| **M3b:** Diag-HMM + Viterbi *(Proposed)* | **`0.8688`** | `0.4421` | **`0.8625`** | **`90.84%`** | **`1.0000`** | **`5 / 5`** | **`0.17 ms`** |
| **M3c:** Full-Cov HMM + Viterbi *(Ablation)* | `0.8641` | `0.4421` | `0.5174` | `79.39%` | `0.5000` | `2 / 5` | `0.45 ms` |

![Benchmark and Confusion Matrix](output/figures/fig2_benchmark_and_cm.png)

### Val-Set Hyperparameter Ablation

![Val Ablation Curves](output/figures/fig3_ablation_val.png)

---

## Key Findings
- **Markov Structure vs. Memoryless Baseline (`M1 -> M3b`):** Both use the exact same diagonal Gaussian log-emissions, yet adding the learned Markov transition matrix (`0.962 / 0.944 / 0.939` self-transition diagonal) and Viterbi DP boosts Test Macro-F1 by **`+0.102`** (`0.7605 -> 0.8625`), Test Accuracy to **`90.84%`**, Segmental Edit Score from `0.375` to **`1.000`**, and eliminates all spurious flicker (`15/5 -> 5/5`) with **zero** critical `forward <-> off_road` confusions.
- **Online vs. Offline Trade-off (`M3a vs. M3b`):** Strictly causal Forward filtering (`0` latency) achieves `0.7674` Test F1 (`Edit 0.5455`), quantifying the exact cost of real-time decoding without lookahead.
- **Bias–Variance Trade-off (`M3b vs. M3c`):** Fitting a full $12\times 12$ covariance matrix via custom Cholesky factorization (`90` parameters/class) overfits Train's left-window `off_road` episodes and misses Test's new visor-glance `off_road` pattern (`118 s`, `F1_off = 0.000`), whereas diagonal `M3b` generalizes cleanly (`F1_off = 0.778`).

---

## Project Structure

```text
lab2_sequences/
├── CMakeLists.txt                # Pure C++17 build (STL only for sequence_models)
├── src/
│   ├── extract_timeseries.cpp    # 5-FPS ffmpeg pipe + Lab 1 M3b segmenter -> 12D features
│   └── sequence_models.cpp       # M1, M2, M3a, M3b, M3c + Val ablation & benchmark
├── data/
│   ├── timeseries.csv            # 671 timesteps x 12 features (5 FPS, 134.2 s)
│   └── intervals.csv             # 27 continuous manually annotated state intervals
└── output/
    ├── metrics.csv               # Train/Val/Test metrics for all 5 models
    ├── ablation.csv              # Val-only hyperparameter ablation results
    ├── predictions.csv           # Step-by-step predictions for all models
    └── figures/                  # Report figures (timeline, benchmark+CM, ablation)
```

---

## Build & Reproduce

```bash
cd lab2_sequences
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# (Optional) Re-extract 5-FPS 12D timeseries from ../raw_video/ via ffmpeg
./build/extract_timeseries

# Run Val-only hyperparameter ablation (writes output/ablation.csv)
./build/sequence_models --ablation

# Run full chronological Train/Val/Test benchmark (writes output/metrics.csv & predictions.csv)
./build/sequence_models
```

---

## Model Card (`DiagHMM-Viterbi-RoadAttention v1.0`)
- **Intended Use:** Educational/research sequence labeling of driver road-attention states from POV video. **Not** intended for production safety-critical ADAS.
- **Architecture & I/O:** Input sequence of 12D Train-standardized features (`5 FPS`) → 3-state Diagonal-Covariance Gaussian HMM (Supervised MLE on Train, Laplace smoothing `0.5`, $\varepsilon = 0.10$, transition scale $\beta = 3.0$) + Log-Space Viterbi DP → Output state sequence `{forward, side_glance, off_road}`.
- **Performance:** Held-out Test (`131` steps): `90.84%` Accuracy, `0.8625` Macro-F1 (`forward 0.949`, `side_glance 0.860`, `off_road 0.778`), `1.0000` Edit Score, `5/5` switches, `0.17 ms` CPU runtime.
- **Limitations & Ethics:** Global Viterbi requires sequence buffering (causal Forward `M3a` drops to `0.767` F1); very short episodes (`< 2 s`, e.g., `forward` in Val) can be absorbed at high $\beta$; calibrated to one driver/vehicle; footage contains no personal data.

## Data Card (`Mountain-POV-Attention-Seq671`)
- **Source:** Custom `134.2 s` POV mountain-road driving video sampled at `5 FPS` (`671` timesteps); 12D features extracted via Lab 1's M3b road segmenter (`320×160`).
- **Labeling & Split:** `27` continuous intervals (`671/671` covered, `0` gaps/overlaps) in `data/intervals.csv`; chronological split `430` Train / `110` Val / `131` Test. Class distribution: `forward 52.9%` (`355`), `side_glance 28.8%` (`193`), `off_road 18.3%` (`123`).
- **License & Biases:** CC BY-NC 4.0. Single driver, single convertible vehicle, overcast daytime conditions, limited distinct `off_road` episodes.
