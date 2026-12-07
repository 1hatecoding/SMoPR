"""Generates 4 publication-grade figures for Lab 5 (CoTTA CVPR 2022 Reproducibility):
  1. fig1_camvid_c_continual.png     : Continual mIoU trajectory (932 frames) + Adaptation vs Forgetting Pareto
  2. fig2_ablation_and_pov_bridge.png: CoTTA Component Ablation Study + CamVid->POV Structural-Shift Boundary
  3. fig3_rain_continual_drift.png   : Real-world rain.mov (0-60s Dry->Rain->Storm) timeline + Post-Storm Retention
  4. fig4_visual_comparison.png      : Qualitative segmentation grid on CamVid-C & real rain.mov keyframes
"""

import json
import pathlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


LAB5_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = LAB5_ROOT / "output"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def rolling_mean(arr, win=21):
    arr = np.asarray(arr, dtype=np.float64)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    padded = np.pad(arr, (pad_l, pad_r), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def overlay_mask(rgb_pil: Image.Image, mask_bin: np.ndarray, color=(0, 220, 120), alpha=0.45) -> np.ndarray:
    img = np.asarray(rgb_pil, dtype=np.float32).copy()
    m = mask_bin.astype(bool)
    c = np.array(color, dtype=np.float32)
    img[m] = img[m] * (1.0 - alpha) + c * alpha
    # Crisp white outline on mask boundary
    pad = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    edge = m & (~eroded)
    img[edge] = np.array([255, 255, 255], dtype=np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_fig1(res):
    exp1 = res["exp1_camvid_c"]
    timelines = exp1["timelines"]
    summary = {r["id"]: r for r in exp1["summary"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Continual 932-frame trajectory
    x = np.arange(len(timelines["Source_Only"]))
    domain_bounds = [0, 233, 466, 699, 932]
    domain_names = ["1. Gaussian Noise\n(233 f)", "2. Motion Blur\n(233 f)", "3. Rain & Dark\n(233 f)", "4. Heavy Fog\n(233 f)"]
    bg_colors = ["#f4f6f9", "#ffffff", "#f4f6f9", "#ffffff"]
    for i in range(4):
        ax1.axvspan(domain_bounds[i], domain_bounds[i + 1], color=bg_colors[i], zorder=0)
        if i > 0:
            ax1.axvline(domain_bounds[i], color="#64748b", linestyle="--", linewidth=1.1, alpha=0.8, zorder=1)
        ax1.text(
            (domain_bounds[i] + domain_bounds[i + 1]) / 2.0,
            0.96,
            domain_names[i],
            ha="center",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color="#334155",
        )

    styles = [
        ("Source_Only", "Source-Only (E4, 0.629)", "#64748b", "--", 1.8),
        ("TENT", "TENT ICLR'21 (0.628)", "#ef4444", "-", 1.9),
        ("CoTTA_NoRestore", "CoTTA w/o Restore (0.640)", "#f59e0b", "-.", 1.9),
        ("CoTTA_Full", "CoTTA Full CVPR'22 (0.693)", "#059669", "-", 2.6),
    ]
    for k, lbl, col, ls, lw in styles:
        y = rolling_mean(timelines[k], win=25)
        ax1.plot(x, y, label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=3)

    ax1.set_xlim(0, 931)
    ax1.set_ylim(0.28, 1.00)
    ax1.set_xlabel("Continual Test Stream Frame Index (t = 1 .. 932, batch size = 1)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Online Road Segmentation mIoU (25-frame MA)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(A) CamVid-C Continual Adaptation Trajectory (SegFormer-B0)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    # Panel B: Adaptation vs. Catastrophic Forgetting Trade-off (Pareto)
    pts = [
        ("Source_Only", "Source-Only", "#64748b", "s", (-78, -18)),
        ("TENT", "TENT\n(-28.0% Clean!)", "#ef4444", "D", (10, -6)),
        ("CoTTA_NoAugAvg", "w/o AugAvg", "#8b5cf6", "^", (-72, -14)),
        ("CoTTA_NoRestore", "w/o Restore\n(-5.3% Clean)", "#f59e0b", "v", (-78, -6)),
        ("CoTTA_Alpha0999", "CoTTA (a=0.999)\n+0.3% Clean!", "#0284c7", "P", (-108, -24)),
        ("CoTTA_Full", "CoTTA Full\n(0.693 / 0.915)", "#059669", "*", (-112, 10)),
    ]
    ax2.axvline(0.9198, color="#94a3b8", linestyle=":", linewidth=1.2, label="Clean Source Baseline (0.9198)")
    ax2.axhline(0.6287, color="#94a3b8", linestyle="--", linewidth=1.2)
    for k, lbl, col, mk, offset in pts:
        r = summary[k]
        cx, cy = r["clean_after_mIoU"], r["mean_corrupted_mIoU"]
        sz = 230 if mk == "*" else 110
        ax2.scatter(cx, cy, color=col, marker=mk, s=sz, edgecolors="black", linewidth=0.9, zorder=4)
        ax2.annotate(
            lbl,
            (cx, cy),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold" if "CoTTA Full" in lbl or "TENT" in lbl else "normal",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.7),
        )

    ax2.text(
        0.65,
        0.592,
        "Note: CoTTA High-LR (5e-4)\ncollapsed to (0.051, 0.005)\n[off-chart bottom-left]",
        fontsize=8.2,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )
    ax2.set_xlim(0.60, 0.955)
    ax2.set_ylim(0.585, 0.720)
    ax2.set_xlabel("Clean CamVid Retention mIoU (After 932 Shifted Frames)", fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("Mean Corrupted mIoU (4 Continual Domains)", fontsize=10.2, fontweight="bold")
    ax2.set_title("(B) Stability-Plasticity Trade-off (Top-Right = Ideal)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_p = FIG_DIR / "fig1_camvid_c_continual.png"
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig2(res):
    exp1_rows = res["exp1_camvid_c"]["summary"]
    exp2_map = {r["id"]: r for r in res["exp2_camvid_to_pov"]["summary"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Ablation horizontal bars (ordered best -> worst)
    order = [
        ("CoTTA_Full", "CoTTA Full (a=0.99, p=0.01)", "#059669"),
        ("CoTTA_Alpha0999", "CoTTA Paper-Alpha (a=0.999)", "#0284c7"),
        ("CoTTA_NoRestore", "w/o Stochastic Restore (p=0)", "#f59e0b"),
        ("Source_Only", "Source-Only (E4 Frozen)", "#64748b"),
        ("TENT", "TENT (ICLR 2021, Norm-only)", "#ef4444"),
        ("CoTTA_NoAugAvg", "w/o Aug-Averaging (1-view)", "#8b5cf6"),
        ("CoTTA_HighLR", "High-LR Sensitivity (5x LR)", "#991b1b"),
    ]
    row_map = {r["id"]: r for r in exp1_rows}
    labels = [x[1] for x in order][::-1]
    vals = [row_map[x[0]]["mean_corrupted_mIoU"] for x in order][::-1]
    clean_deltas = [row_map[x[0]]["clean_forgetting_delta"] for x in order][::-1]
    cols = [x[2] for x in order][::-1]

    bars = ax1.barh(labels, vals, color=cols, height=0.62, edgecolor="black", linewidth=0.6)
    ax1.axvline(row_map["Source_Only"]["mean_corrupted_mIoU"], color="#475569", linestyle="--", linewidth=1.2)
    for bar, v, cd in zip(bars, vals, clean_deltas):
        txt = f"{v:.4f}  (Clean Δ {cd:+.3f})"
        ax1.text(min(v + 0.012, 0.72), bar.get_y() + bar.get_height() / 2.0, txt, va="center", fontsize=8.8, fontweight="bold")

    ax1.set_xlim(0.0, 0.98)
    ax1.set_xlabel("Mean Corrupted CamVid-C mIoU (4 Continual Shifts)", fontsize=10.2, fontweight="bold")
    ax1.set_title("(A) CoTTA Component Ablation & LR Sensitivity Study", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)

    # Panel B: Exp 2 Honest Structural Shift Boundary (CamVid -> Mountain-POV-Road-43)
    b_labels = [
        "Z2 Zero-Shot\n(0 labels)",
        "CoTTA Full\n(0 labels, TTA)",
        "TENT\n(0 labels, TTA)",
        "Lab 1 C++\nSLIC+RAG",
        "Lab 3 A3\n(24 POV masks)",
    ]
    b_vals = [
        exp2_map["Source_Only"]["pov_test_mIoU"],
        exp2_map["CoTTA_Full"]["pov_test_mIoU"],
        exp2_map["TENT"]["pov_test_mIoU"],
        0.8621,
        0.9019,
    ]
    b_f38 = [
        exp2_map["Source_Only"]["frame_038_IoU"],
        exp2_map["CoTTA_Full"]["frame_038_IoU"],
        exp2_map["TENT"]["frame_038_IoU"],
        0.6813,
        0.9400,
    ]
    b_cols = ["#94a3b8", "#059669", "#ef4444", "#0284c7", "#1e3a8a"]
    xpos = np.arange(len(b_labels))
    w = 0.54
    bars2 = ax2.bar(xpos, b_vals, width=w, color=b_cols, edgecolor="black", linewidth=0.7, label="POV Test 13 mIoU")
    ax2.scatter(xpos, b_f38, color="#facc15", edgecolors="black", s=70, zorder=5, label="Hard Glare frame_038 IoU")

    for i, (b, v, f38) in enumerate(zip(bars2, b_vals, b_f38)):
        if i == 4:
            # Put 0.902 cleanly inside dark-blue bar so it never collides with f38=0.940 dot above
            ax2.text(b.get_x() + b.get_width() / 2.0, v - 0.06, f"{v:.3f}", ha="center", va="top", fontsize=9.2, fontweight="bold", color="white")
            ax2.text(xpos[i], f38 + 0.025, f"f38:{f38:.2f}", ha="center", fontsize=8.0, color="#713f12", fontweight="bold")
        else:
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
            if abs(f38 - v) > 0.06:
                offset_y = 0.026 if f38 > v else -0.058
                ax2.text(xpos[i], f38 + offset_y, f"f38:{f38:.2f}", ha="center", fontsize=8.0, color="#713f12", fontweight="bold")

    ax2.annotate(
        "TTA helps +7–10% with 0 labels,\nbut cannot fix 60% cabin layout shift",
        xy=(1.55, 0.51),
        xytext=(-0.38, 0.84),
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#f59e0b"),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.2),
    )

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(b_labels, fontsize=8.8)
    ax2.set_ylim(0.0, 1.13)
    ax2.set_ylabel("Mountain-POV-Road-43 Native 640×320 IoU", fontsize=10.2, fontweight="bold")
    ax2.set_title("(B) Exp 2: CamVid -> POV-43 Zero-Label Boundary", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white")

    plt.tight_layout()
    out_p = FIG_DIR / "fig2_ablation_and_pov_bridge.png"
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig3(res):
    exp3 = res["exp3_rain_video"]
    tl = exp3["timelines"]
    smap = {r["id"]: r for r in exp3["summary"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    fig.patch.set_facecolor("white")

    times = np.array([r["time_sec"] for r in tl["A3_Source_Only"]])[1:]
    # Shaded weather regimes
    ax1.axvspan(0, 10, color="#ecfdf5", alpha=0.7, zorder=0)
    ax1.axvspan(10, 35, color="#eff6ff", alpha=0.75, zorder=0)
    ax1.axvspan(35, 60, color="#eef2ff", alpha=0.85, zorder=0)
    ax1.axvline(10.0, color="#0284c7", linestyle="--", linewidth=1.5, zorder=1)
    ax1.axvline(25.0, color="#7c3aed", linestyle=":", linewidth=1.3, zorder=1)
    ax1.axvline(35.0, color="#1e3a8a", linestyle="--", linewidth=1.2, zorder=1)

    ax1.text(5.0, 0.962, "Dry Clear\n(0–10 s)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#065f46")
    ax1.text(22.5, 0.962, "Rain Onset & Wipers\n(10–35 s)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#1d4ed8")
    ax1.text(47.5, 0.962, "Heavy Storm & Wet Glare\n(35–60 s)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#312e81")
    ax1.text(25.4, 0.44, "Wiper\nsweep", fontsize=7.8, color="#6d28d9", fontweight="bold")

    curves = [
        ("A3_Source_Only", "A3 Source-Only (Storm 0.609)", "#64748b", "--", 2.0),
        ("TENT", "TENT (Storm 0.677, Ent=0.012)", "#ef4444", "-", 1.8),
        ("CoTTA_Full", "CoTTA Full (Storm 0.657, Safe)", "#059669", "-", 2.5),
    ]
    for k, lbl, col, ls, lw in curves:
        vals = np.array([r["temporal_iou"] for r in tl[k]])[1:]
        ax1.plot(times, rolling_mean(vals, win=15), label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=3)

    ax1.set_xlim(0, 60)
    ax1.set_ylim(0.42, 0.98)
    ax1.set_xlabel("Real-World Driving Video Time t (seconds, raw_video/rain.mov @ 5 FPS)", fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("Temporal Mask Consistency IoU(t, t-1) [3s MA]", fontsize=10.2, fontweight="bold")
    ax1.set_title("(A) Live Dry -> Rain -> Heavy Storm Continual Drift", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Post-Storm Retention Audit (Dry POV Test 13 & General CamVid Test 233)
    methods = ["A3_Source_Only", "CoTTA_Full", "TENT", "CoTTA_NoRestore"]
    m_labels = ["A3 Frozen\n(Baseline)", "CoTTA Full\n(p=0.01)", "TENT\n(ICLR'21)", "CoTTA w/o\nRestore (p=0)"]
    dry_vals = [smap[m]["dry_pov_after_mIoU"] for m in methods]
    cam_vals = [smap[m]["camvid_after_mIoU"] for m in methods]

    xpos = np.arange(len(methods))
    bw = 0.36
    b1 = ax2.bar(xpos - bw / 2, dry_vals, width=bw, color="#059669", edgecolor="black", linewidth=0.7, label="Dry POV Test 13 mIoU (Retained)")
    b2 = ax2.bar(xpos + bw / 2, cam_vals, width=bw, color="#3b82f6", edgecolor="black", linewidth=0.7, label="General CamVid Test 233 mIoU")

    for b, v in zip(b1, dry_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")
    for b, v in zip(b2, cam_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    ax2.annotate(
        "-39.4% General\nRoad Collapse\nwithout Restore!",
        xy=(3 + bw / 2, cam_vals[3] + 0.06),
        xytext=(1.72, 0.42),
        fontsize=8.3,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#ef4444"),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
    )

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(m_labels, fontsize=8.8)
    ax2.set_ylim(0.0, 1.06)
    ax2.set_ylabel("Post-Storm Retained mIoU (GT Evaluation)", fontsize=10.2, fontweight="bold")
    ax2.set_title("(B) Anti-Forgetting Audit After 60s Rain Stream", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8.4, frameon=True, facecolor="white")

    plt.tight_layout()
    out_p = FIG_DIR / "fig3_rain_continual_drift.png"
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig4():
    vis1 = OUT_DIR / "vis_exp1"
    gt = np.load(vis1 / "gt_mask.npy")
    rain_masks = np.load(OUT_DIR / "rain_masks.npz")
    rain_dir = OUT_DIR / "rain_frames_5fps"

    # 4 columns x 4 rows:
    # Top 2 rows: CamVid-C (Gaussian Noise, Heavy Fog) x [Input+GT, Source-Only, TENT, CoTTA Full]
    # Bottom 2 rows: Real rain.mov (t=12s Rain+Cyclist, t=25s Wiper, t=48s Heavy Storm) -> let's do 4 rows x 4 cols:
    # Row 0: CamVid-C Gaussian Noise
    # Row 1: CamVid-C Heavy Fog
    # Row 2: rain.mov t=25.0s (frame 125, Wiper Blade Occlusion)
    # Row 3: rain.mov t=48.0s (frame 240, Heavy Rainstorm & Wet Glare)
    fig, axes = plt.subplots(4, 4, figsize=(15.0, 8.2))
    fig.patch.set_facecolor("white")

    col_titles_top = ["Corrupted Input (+ GT Outline)", "Source-Only (Frozen)", "TENT (ICLR 2021)", "CoTTA Full (CVPR 2022)"]

    cam_rows = [
        ("gaussian_noise", "CamVid-C\nGaussian Noise"),
        ("heavy_fog", "CamVid-C\nHeavy Fog"),
    ]
    for r_idx, (ckey, rlbl) in enumerate(cam_rows):
        rgb = Image.open(vis1 / f"{ckey}_rgb.png").convert("RGB")
        imgs = [
            overlay_mask(rgb, gt, color=(250, 204, 21), alpha=0.35),
            overlay_mask(rgb, np.load(vis1 / f"Source_Only_{ckey}_mask.npy"), color=(239, 68, 68), alpha=0.45),
            overlay_mask(rgb, np.load(vis1 / f"TENT_{ckey}_mask.npy"), color=(249, 115, 22), alpha=0.45),
            overlay_mask(rgb, np.load(vis1 / f"CoTTA_Full_{ckey}_mask.npy"), color=(16, 185, 129), alpha=0.48),
        ]
        for c_idx, im in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles_top[c_idx], fontsize=10.5, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(rlbl, fontsize=9.8, fontweight="bold", labelpad=8)

    rain_rows = [
        (125, "rain.mov t=25.0s\nWiper Occlusion"),
        (240, "rain.mov t=48.0s\nHeavy Storm Glare"),
    ]
    for offset, (fidx, rlbl) in enumerate(rain_rows):
        r_idx = 2 + offset
        rgb = Image.open(rain_dir / f"rain_{fidx + 1:04d}.png").convert("RGB")
        imgs = [
            np.asarray(rgb),
            overlay_mask(rgb, rain_masks["A3_Source_Only"][fidx], color=(239, 68, 68), alpha=0.45),
            overlay_mask(rgb, rain_masks["TENT"][fidx], color=(249, 115, 22), alpha=0.45),
            overlay_mask(rgb, rain_masks["CoTTA_Full"][fidx], color=(16, 185, 129), alpha=0.48),
        ]
        for c_idx, im in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(rlbl, fontsize=9.8, fontweight="bold", labelpad=8)
                if offset == 0:
                    ax.set_title("Raw Windshield Frame (No GT)", fontsize=9.5, fontweight="bold", color="#334155", pad=4)

    plt.suptitle("Qualitative Segmentation Under Controlled Shifts (CamVid-C) & Real-World Rain Drift (rain.mov)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_p = FIG_DIR / "fig4_visual_comparison.png"
    plt.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def main():
    with open(OUT_DIR / "lab5_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    make_fig1(res)
    make_fig2(res)
    make_fig3(res)
    make_fig4()


if __name__ == "__main__":
    main()
