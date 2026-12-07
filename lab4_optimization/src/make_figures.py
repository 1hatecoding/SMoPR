"""Generate publication-ready Lab 4 (Option B) figures:
  1. fig1_pareto_frontier.png        — Pareto Frontier: POV Test mIoU vs P50 Latency & vs Model Size (MB)
  2. fig2_calibration_and_latency.png — Calibration Study (POV vs CamVid) + P50/P95/P99 Latency + CPU Thread Scaling
  3. fig3_visual_quant_comparison.png — Visual masks across FP32, FP16, INT8 Dynamic, and INT8 Static (3.4x compressed)
"""

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def compute_pareto_front(points):
    """Given list of (x_cost_minimize, y_metric_maximize, idx), return sorted Pareto-optimal points."""
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    front = []
    best_y = -1e9
    for p in pts:
        if p[1] > best_y + 1e-6:
            front.append(p)
            best_y = p[1]
    return front


def blend_mask(rgb_pil: Image.Image, mask_bin: np.ndarray, color=(16, 185, 129), alpha=0.45) -> np.ndarray:
    arr = np.array(rgb_pil.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    if mask_bin.shape != (h, w):
        m_pil = Image.fromarray((mask_bin.astype(np.uint8) * 255)).resize((w, h), Image.Resampling.NEAREST)
        m = np.array(m_pil) >= 128
    else:
        m = mask_bin.astype(bool)
    c = np.array(color, dtype=np.float32)
    arr[m] = (1.0 - alpha) * arr[m] + alpha * c
    return arr.astype(np.uint8)


def main():
    lab4 = pathlib.Path("lab4_optimization")
    out_dir = lab4 / "output"
    fig_dir = out_dir / "figures"
    vis_dir = out_dir / "vis_masks"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads((out_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    models = data["models"]
    best_static_id = data["best_static_id"]

    # =========================================================================
    # FIGURE 1: Pareto Frontier — mIoU vs P50 Latency (ms) & mIoU vs Size (MB)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200)
    fig.suptitle(
        "Фронт Парето оптимізації SegFormer-B0 (A3): Точність (POV Test13 mIoU) vs Затримка та Розмір",
        fontsize=12.5, fontweight="bold", y=0.98, color="#0f172a",
    )

    # Color & marker map: (color, marker, label, (dx, dy), ha, use_arrow)
    style = {
        "B0_PyTorch_FP32_CPU": ("#64748b", "s", "PyTorch FP32 (CPU)", (10, -20), "left", True),
        "B1_PyTorch_FP32_GPU": ("#0ea5e9", "*", "PyTorch FP32 (GPU)", (2, 16), "left", True),
        "B2_PyTorch_FP16_GPU": ("#0284c7", "P", "PyTorch FP16 (GPU)", (10, -24), "left", True),
        "O1_ONNX_FP32_CPU": ("#6366f1", "o", "ONNX FP32 (CPU)", (-6, 20), "center", True),
        "O2_ONNX_FP16_CPU": ("#a855f7", "D", "ONNX FP16 (CPU)", (10, 20), "left", True),
        "O3_ONNX_INT8_Dynamic": ("#10b981", "^", "ONNX INT8 Dynamic", (-16, 12), "right", True),
        "O4a_INT8_Static_MinMax_POV24": ("#f59e0b", "v", "INT8 Static MinMax", (-14, -24), "right", True),
        "O4b_INT8_Static_Entropy_POV24": ("#ef4444", "o", "INT8 Static Entropy", (-18, -3), "right", True),
        "O4c_INT8_Static_Percentile_POV24": ("#ec4899", "D", "INT8 Static Percentile", (16, 4), "left", True),
        "O4d_INT8_Static_MinMax_Mixed48": ("#14b8a6", "s", "INT8 Static Mixed48", (18, -18), "left", True),
    }

    # --- Panel A: mIoU vs P50 Latency (ms, log scale) ---
    lat_pts_cpu = []
    for mid, m in models.items():
        col, mk, lbl, (dx, dy), ha, use_arr = style[mid]
        ms = 140 if mk == "*" else 72
        ax1.scatter(m["P50_ms"], m["POV_mIoU"], s=ms, color=col, marker=mk, zorder=5, edgecolors="#0f172a", linewidths=0.7)
        arr = dict(arrowstyle="-", color="#94a3b8", lw=0.7, shrinkA=0, shrinkB=4) if use_arr else None
        ax1.annotate(
            f"{lbl}\n({m['P50_ms']:.1f} мс)",
            (m["P50_ms"], m["POV_mIoU"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.2,
            color="#1e293b",
            fontweight="bold" if mid in ("B1_PyTorch_FP32_GPU", "O3_ONNX_INT8_Dynamic", "O4b_INT8_Static_Entropy_POV24") else "normal",
            arrowprops=arr,
        )
        if m["device"] == "CPU":
            lat_pts_cpu.append((m["P50_ms"], m["POV_mIoU"], mid))

    # Lab 1 reference
    ax1.scatter(56.1, 0.8621, s=90, color="#334155", marker="X", zorder=5, edgecolors="white", linewidths=0.7)
    ax1.annotate(
        "Лаба 1: C++ SLIC+RAG\n(56.1 мс CPU, 0.862)",
        (56.1, 0.8621), xytext=(-14, 2), textcoords="offset points", ha="right", va="center",
        fontsize=7.3, color="#334155", style="italic",
        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7),
    )

    # CPU Pareto front (including Lab 1)
    cpu_front = compute_pareto_front(lat_pts_cpu + [(56.1, 0.8621, "Lab1")])
    ax1.plot([p[0] for p in cpu_front], [p[1] for p in cpu_front], "--", color="#10b981", lw=1.8, zorder=3, label="Фронт Парето (CPU)")

    # Overall GPU+CPU Pareto
    all_front = compute_pareto_front([(m["P50_ms"], m["POV_mIoU"], k) for k, m in models.items()])
    ax1.plot([p[0] for p in all_front], [p[1] for p in all_front], "-", color="#0ea5e9", lw=1.6, alpha=0.75, zorder=2, label="Глобальний Парето (GPU)")

    ax1.set_xscale("log")
    ax1.set_xlim(10.0, 195.0)
    ax1.set_ylim(0.855, 0.914)
    ax1.set_xticks([12, 15, 25, 40, 60, 90, 120, 165])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("P50 Затримка інференсу (мс, лог-шкала — менше = швидше)")
    ax1.set_ylabel("POV Held-out Test mIoU (більше = краще)")
    ax1.set_title("A. Точність vs Затримка (P50 Latency, з warm-up)", fontsize=10.2, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.0, loc="lower right")

    # --- Panel B: mIoU vs Model Size (MB) ---
    size_offsets = {
        "B0_PyTorch_FP32_CPU": (-12, -20, "right"),
        "B2_PyTorch_FP16_GPU": (-14, 16, "right"),
        "O1_ONNX_FP32_CPU": (-12, 18, "right"),
        "O2_ONNX_FP16_CPU": (14, 16, "left"),
        "O3_ONNX_INT8_Dynamic": (14, -14, "left"),
        "O4a_INT8_Static_MinMax_POV24": (0, 0, "left"),
        "O4b_INT8_Static_Entropy_POV24": (22, -18, "left"),
        "O4c_INT8_Static_Percentile_POV24": (22, 16, "left"),
        "O4d_INT8_Static_MinMax_Mixed48": (26, -1, "left"),
    }
    size_pts = []
    for mid, (dx, dy, ha) in size_offsets.items():
        m = models[mid]
        col, mk, lbl, _, _, _ = style[mid]
        ax2.scatter(m["size_MB"], m["POV_mIoU"], s=78, color=col, marker=mk, zorder=5, edgecolors="#0f172a", linewidths=0.7)
        if mid == "O4a_INT8_Static_MinMax_POV24":
            continue
        txt = "INT8 Static MinMax/Entropy (4.20 МБ)" if mid == "O4b_INT8_Static_Entropy_POV24" else f"{lbl}\n({m['size_MB']:.2f} МБ)"
        ax2.annotate(
            txt, (m["size_MB"], m["POV_mIoU"]), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=7.2, color="#1e293b",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7, shrinkA=0, shrinkB=4),
        )
        size_pts.append((m["size_MB"], m["POV_mIoU"], mid))

    s_front = compute_pareto_front(size_pts)
    ax2.plot([p[0] for p in s_front], [p[1] for p in s_front], "--", color="#10b981", lw=1.9, zorder=3, label="Фронт Парето (Розмір vs mIoU)")

    ax2.annotate(
        "3.4× стиснення\n(−1.0% mIoU)", xy=(4.20, 0.8919), xytext=(6.6, 0.873),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
        fontsize=8.2, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )

    ax2.set_xlim(2.5, 16.5)
    ax2.set_ylim(0.865, 0.914)
    ax2.set_xlabel("Розмір файлу моделі на диску (МБ — менше = легше)")
    ax2.set_ylabel("POV Held-out Test mIoU")
    ax2.set_title("B. Точність vs Розмір моделі (Compression Ratio)", fontsize=10.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(fig_dir / "fig1_pareto_frontier.png", dpi=200)
    plt.close()
    print("Saved fig1_pareto_frontier.png")

    # =========================================================================
    # FIGURE 2: 3-Panel Deep Dive — Calibration Impact | P50/P95/P99 Latency | CPU Threads
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.8), dpi=200, gridspec_kw={"width_ratios": [1.22, 1.15, 0.95]})
    fig.suptitle(
        "Дослідження параметрів квантування, калібрування та апаратного прискорення (SegFormer-B0)",
        fontsize=12.5, fontweight="bold", y=0.98, color="#0f172a",
    )

    # Panel A: Calibration & Quantization Impact on BOTH POV Test13 & CamVid Test233
    cal_ids = [
        ("O1_ONNX_FP32_CPU", "FP32\n(14.3M)"),
        ("B2_PyTorch_FP16_GPU", "FP16\n(7.2M)"),
        ("O3_ONNX_INT8_Dynamic", "INT8 Dyn\n(7.4M)"),
        ("O4a_INT8_Static_MinMax_POV24", "MinMax\nPOV24"),
        ("O4b_INT8_Static_Entropy_POV24", "Entropy\nPOV24"),
        ("O4c_INT8_Static_Percentile_POV24", "Percent.\nPOV24"),
        ("O4d_INT8_Static_MinMax_Mixed48", "MinMax\nMixed48"),
    ]
    x1 = np.arange(len(cal_ids))
    w1 = 0.36
    y_pov = [models[k]["POV_mIoU"] for k, _ in cal_ids]
    y_cam = [models[k]["CamVid_mIoU"] for k, _ in cal_ids]
    b_p = ax1.bar(x1 - w1 / 2, y_pov, w1, label="POV Test13 mIoU", color="#3b82f6")
    b_c = ax1.bar(x1 + w1 / 2, y_cam, w1, label="CamVid Test233 mIoU", color="#10b981")
    ax1.set_ylim(0.70, 0.95)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([l for _, l in cal_ids], fontsize=7.6)
    ax1.set_ylabel("mIoU")
    ax1.set_title("A. Вплив калібрування (POV vs CamVid)", fontsize=10.0, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.8, loc="lower left")
    for bars in (b_p, b_c):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + 0.004, f"{hv:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)

    # Panel B: P50 / P95 / P99 Latency (ms)
    lat_ids = [
        ("B0_PyTorch_FP32_CPU", "PyTorch\nFP32 CPU"),
        ("O1_ONNX_FP32_CPU", "ONNX\nFP32 CPU"),
        ("O2_ONNX_FP16_CPU", "ONNX\nFP16 CPU"),
        ("O3_ONNX_INT8_Dynamic", "ONNX\nINT8 Dyn"),
        ("O4b_INT8_Static_Entropy_POV24", "INT8 Stat\nEntropy"),
        ("O4d_INT8_Static_MinMax_Mixed48", "INT8 Stat\nMixed48"),
        ("B1_PyTorch_FP32_GPU", "PyTorch\nFP32 GPU"),
        ("B2_PyTorch_FP16_GPU", "PyTorch\nFP16 GPU"),
    ]
    x2 = np.arange(len(lat_ids))
    w2 = 0.26
    p50 = [models[k]["P50_ms"] for k, _ in lat_ids]
    p95 = [models[k]["P95_ms"] for k, _ in lat_ids]
    p99 = [models[k]["P99_ms"] for k, _ in lat_ids]
    ax2.bar(x2 - w2, p50, w2, label="P50 (медіана)", color="#0ea5e9")
    ax2.bar(x2, p95, w2, label="P95", color="#f59e0b")
    ax2.bar(x2 + w2, p99, w2, label="P99 (хвіст)", color="#ef4444")
    for i, v in enumerate(p50):
        ax2.text(i - w2, v + 3.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#0369a1")
    ax2.set_ylim(0, 215)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in lat_ids], fontsize=7.2)
    ax2.set_ylabel("Затримка (мс, менше = краще)")
    ax2.set_title("B. Затримка P50 / P95 / P99 (з warm-up)", fontsize=10.0, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.6, loc="upper right")

    # Panel C: CPU Thread Scaling (1, 2, 4, 8 threads)
    ts = data["thread_sweep"]
    thrs = [int(k) for k in sorted(ts.keys(), key=int)]
    y_fp32_t = [ts[str(t)]["ONNX_FP32"]["P50_ms"] for t in thrs]
    y_dyn_t = [ts[str(t)]["ONNX_INT8_Dynamic"]["P50_ms"] for t in thrs]
    y_stat_t = [ts[str(t)]["ONNX_INT8_Static_Best"]["P50_ms"] for t in thrs]
    ax3.plot(thrs, y_fp32_t, "o-", lw=2.0, color="#6366f1", label="ONNX FP32")
    ax3.plot(thrs, y_dyn_t, "^--", lw=2.0, color="#10b981", label="ONNX INT8 Dynamic")
    ax3.plot(thrs, y_stat_t, "s-", lw=2.2, color="#ef4444", label="ONNX INT8 Static (4.2M)")
    for t, v1, v3 in zip(thrs, y_fp32_t, y_stat_t):
        ax3.text(t, v1 + 6, f"{v1:.0f}", ha="center", fontsize=7.4, color="#4338ca")
        ax3.text(t, v3 - 13, f"{v3:.0f}", ha="center", fontsize=7.4, fontweight="bold", color="#b91c1c")
    ax3.set_xticks(thrs)
    ax3.set_ylim(40, 250)
    ax3.set_xlabel("Кількість CPU-потоків (intra_op_num_threads)")
    ax3.set_ylabel("P50 Latency (мс)")
    ax3.set_title("C. Масштабування по потоках CPU", fontsize=10.0, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.6, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(fig_dir / "fig2_calibration_and_latency.png", dpi=200)
    plt.close()
    print("Saved fig2_calibration_and_latency.png")

    # =========================================================================
    # FIGURE 3: Visual Mask Comparison Across Quantization Levels (3 rows x 5 cols)
    # =========================================================================
    best_tag = best_static_id.lower()
    rows_spec = [
        ("POV frame_038 (блік/вікно)", Image.open("frames/frame_038.png").convert("RGB"),
         np.array(Image.open("masks_gt/frame_038.png").convert("L")) >= 128, "frame_038", "frame_038_IoU"),
        ("POV frame_049 (Test, віраж)", Image.open("frames/frame_049.png").convert("RGB"),
         np.array(Image.open("masks_gt/frame_049.png").convert("L")) >= 128, "frame_049", None),
        ("CamVid Seq05VD_f01560 (UK)", Image.open("lab3_neural_cv/data/camvid_repo/CamVid/test/Seq05VD_f01560.png").convert("RGB").resize((512, 256), Image.Resampling.BILINEAR),
         (np.array(Image.open("lab3_neural_cv/data/camvid_repo/CamVid/testannot/Seq05VD_f01560.png").resize((512, 256), Image.Resampling.NEAREST)) == 3),
         "camvid_rep", "CamVid_rep_IoU"),
    ]
    cols_spec = [
        ("Ground Truth", None, None, (239, 68, 68)),
        ("FP32 Baseline (14.3 МБ)", "fp32_baseline", "B0_PyTorch_FP32_CPU", (16, 185, 129)),
        ("FP16 GPU (7.2 МБ, 2.0×)", "fp16_gpu", "B2_PyTorch_FP16_GPU", (14, 165, 233)),
        ("INT8 Dynamic (7.4 МБ)", "int8_dynamic", "O3_ONNX_INT8_Dynamic", (168, 85, 247)),
        (f"INT8 Static Best (4.2 МБ, 3.4×)", best_tag, best_static_id, (245, 158, 11)),
    ]

    fig, axes = plt.subplots(3, 5, figsize=(15.0, 6.2), dpi=200)
    fig.suptitle(
        "Візуальна перевірка якості масок після квантування (FP32 → FP16 → INT8 Dynamic → INT8 Static 3.4×)",
        fontsize=12.2, fontweight="bold", y=0.985, color="#0f172a",
    )

    for ri, (rlbl, orig_pil, gt_bin, suffix, metric_key) in enumerate(rows_spec):
        for ci, (ctitle, tag, mid, color) in enumerate(cols_spec):
            ax = axes[ri, ci]
            if tag is None:
                vis = blend_mask(orig_pil, gt_bin, color=color, alpha=0.45)
                badge = rlbl
            else:
                pred_bin = np.load(vis_dir / f"{tag}_{suffix}.npy") > 0
                vis = blend_mask(orig_pil, pred_bin, color=color, alpha=0.46)
                if suffix == "frame_049":
                    iou_val = models[mid]["pov_per_frame"]["frame_049.png"]["iou"]
                else:
                    iou_val = models[mid][metric_key]
                badge = f"IoU: {iou_val:.3f}"
            ax.imshow(vis)
            if ri == 0:
                ax.set_title(ctitle, fontsize=8.8, fontweight="bold", pad=4)
            ax.axis("off")
            ax.text(
                0.03, 0.93, badge, transform=ax.transAxes, fontsize=7.6, fontweight="bold",
                color="#fef08a", va="top",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="none", alpha=0.82),
            )

    plt.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.02, wspace=0.04, hspace=0.08)
    plt.savefig(fig_dir / "fig3_visual_quant_comparison.png", dpi=200)
    plt.close()
    print("Saved fig3_visual_quant_comparison.png")


if __name__ == "__main__":
    main()
