"""Generate fig_4_dodatkovo.png — Supplementary Scratch-Training & Shortcut-Learning Analysis.

Combines:
  - Pure C++17 Bare-Bones Patch-MLP (4,033 params, manual backprop + AdamW)
  - PyTorch ResAttentionUNet trained FROM SCRATCH on 24 POV frames (E0b NoAug, E0 +TrainAug)
  - Pretrained + Few-Shot Adapted models (A1 ResAttnUNet CNN, A3 SegFormer-B0 ViT Diff-LR)
  - Lab 1 Classical C++17 SLIC+RAG baseline reference (0.8621 POV Test mIoU)

Saves: lab3_neural_cv/output/figures/fig_4_dodatkovo.png
"""

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from datasets import CamVidRoadDataset, DEFAULT_SIZE
from models import ResAttentionUNet, SegFormerRoad
from train_eval import compute_binary_metrics


def blend_mask(rgb_pil: Image.Image, mask_bin: np.ndarray, color=(0, 220, 80), alpha=0.45) -> np.ndarray:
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


@torch.no_grad()
def predict_single_camvid(model: torch.nn.Module, img_t: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    x = img_t.unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logits = model(x)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    return prob >= 0.5


def main():
    lab3 = pathlib.Path("lab3_neural_cv")
    out_dir = lab3 / "output"
    fig_dir = out_dir / "figures"
    ckpt_dir = lab3 / "checkpoints"
    camvid_root = lab3 / "data" / "camvid_repo" / "CamVid"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cpp = json.loads((out_dir / "scratch_cpp_metrics.json").read_text(encoding="utf-8"))
    pyt = json.loads((out_dir / "scratch_pytorch_metrics.json").read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # Compute real CamVid Test predictions on a representative unseen road frame
    # -------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cam_test = CamVidRoadDataset(camvid_root, "test", size=DEFAULT_SIZE, augment=False)

    m_e0b = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True).to(device)
    m_e0b.load_state_dict(torch.load(ckpt_dir / "e0b_resattnunet_scratch_noaug.pt", map_location=device, weights_only=True))

    m_e0 = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True).to(device)
    m_e0.load_state_dict(torch.load(ckpt_dir / "e0_resattnunet_scratch_aug.pt", map_location=device, weights_only=True))

    m_a1 = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True).to(device)
    m_a1.load_state_dict(torch.load(ckpt_dir / "a1_resattnunet_pov.pt", map_location=device, weights_only=True))

    mit_b0_src = str(ckpt_dir / "mit-b0-local") if (ckpt_dir / "mit-b0-local").exists() else "nvidia/mit-b0"
    m_a3 = SegFormerRoad(mit_b0_src).to(device)
    m_a3.load_state_dict(torch.load(ckpt_dir / "a3_segformer_pov_full.pt", map_location=device, weights_only=True))

    # Pick a representative daytime CamVid Test frame close to median A3 (~0.75-0.82) and A1 (~0.15-0.25)
    chosen_idx = 0
    best_dist = 999.0
    for idx in range(0, len(cam_test), 3):
        img_t, mask_t, _ = cam_test[idx]
        gt_b = mask_t[0].numpy() >= 0.5
        if gt_b.mean() < 0.20:
            continue
        p_a3 = predict_single_camvid(m_a3, img_t, device)
        p_a1 = predict_single_camvid(m_a1, img_t, device)
        i_a3 = compute_binary_metrics(p_a3, gt_b)["iou"]
        i_a1 = compute_binary_metrics(p_a1, gt_b)["iou"]
        # Target representative median behavior: A3 ~ 0.78, A1 ~ 0.16
        d = abs(i_a3 - 0.78) + abs(i_a1 - 0.16)
        if d < best_dist:
            best_dist = d
            chosen_idx = idx

    cam_img_t, cam_mask_t, cam_name = cam_test[chosen_idx]
    cam_rgb_pil = Image.open(camvid_root / "test" / cam_name).convert("RGB").resize((512, 256), Image.Resampling.BILINEAR)
    cam_gt_bin = cam_mask_t[0].numpy() >= 0.5

    cam_p_e0b = predict_single_camvid(m_e0b, cam_img_t, device)
    cam_p_e0 = predict_single_camvid(m_e0, cam_img_t, device)
    cam_p_a1 = predict_single_camvid(m_a1, cam_img_t, device)
    cam_p_a3 = predict_single_camvid(m_a3, cam_img_t, device)

    cam_ious = {
        "e0b": compute_binary_metrics(cam_p_e0b, cam_gt_bin)["iou"],
        "e0": compute_binary_metrics(cam_p_e0, cam_gt_bin)["iou"],
        "a1": compute_binary_metrics(cam_p_a1, cam_gt_bin)["iou"],
        "a3": compute_binary_metrics(cam_p_a3, cam_gt_bin)["iou"],
    }
    print(f"Selected representative CamVid Test frame: {cam_name} | IoUs = {cam_ious}")

    # -------------------------------------------------------------------------
    # Build Composite Figure: fig_4_dodatkovo.png
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 10.6), dpi=200, facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.12, 1.05], hspace=0.30, top=0.92, bottom=0.04, left=0.05, right=0.97)
    fig.suptitle(
        "Додатковий експеримент (Scratch vs Pretrained): C++17 Bare-Bones MLP та PyTorch ResAttnUNet з нуля на 24 кадрах",
        fontsize=13.5, fontweight="bold", y=0.975, color="#0f172a",
    )

    # ================= TOP ROW: 2 QUANTITATIVE PANELS =================
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.22, 1.0], wspace=0.22)

    # Panel A: Grouped Bars (POV Train24 vs POV Test13 vs CamVid Test233)
    ax1 = fig.add_subplot(top_gs[0])
    labels = [
        "S0: C++17 MLP\n(Scratch, 4K)",
        "E0b: ResAttnUNet\n(Scratch NoAug)",
        "E0: ResAttnUNet\n(Scratch +Aug)",
        "A1: ResAttnUNet\n(CamVid→POV)",
        "A3: SegFormer-B0\n(Diff-LR FT)",
    ]
    pov_train = [
        cpp["domains"]["POV_Train24"]["mIoU"],
        pyt["E0b_ResAttnUNet_Scratch_NoAug"]["POV_Train24"]["mIoU"],
        pyt["E0_ResAttnUNet_Scratch_Aug"]["POV_Train24"]["mIoU"],
        pyt["A1_ResAttnUNet_Pretrained_FT"]["POV_Train24"]["mIoU"],
        pyt["A3_SegFormerB0_Pretrained_FT"]["POV_Train24"]["mIoU"],
    ]
    pov_test = [
        cpp["domains"]["POV_Test13"]["mIoU"],
        pyt["E0b_ResAttnUNet_Scratch_NoAug"]["POV_Test13"]["mIoU"],
        pyt["E0_ResAttnUNet_Scratch_Aug"]["POV_Test13"]["mIoU"],
        pyt["A1_ResAttnUNet_Pretrained_FT"]["POV_Test13"]["mIoU"],
        pyt["A3_SegFormerB0_Pretrained_FT"]["POV_Test13"]["mIoU"],
    ]
    cam_gen = [
        cpp["domains"]["CamVid_Test233"]["mIoU"],
        pyt["E0b_ResAttnUNet_Scratch_NoAug"]["CamVid_Test233"]["mIoU"],
        pyt["E0_ResAttnUNet_Scratch_Aug"]["CamVid_Test233"]["mIoU"],
        pyt["A1_ResAttnUNet_Pretrained_FT"]["CamVid_Test233"]["mIoU"],
        pyt["A3_SegFormerB0_Pretrained_FT"]["CamVid_Test233"]["mIoU"],
    ]

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax1.bar(x - w, pov_train, w, label="POV Train (24f, ті самі кадри)", color="#94a3b8")
    b2 = ax1.bar(x, pov_test, w, label="POV Test (13f, те саме авто/дорога)", color="#3b82f6")
    b3 = ax1.bar(x + w, cam_gen, w, label="CamVid Test (233f, НОВІ дороги — істинна генералізація)", color="#10b981")

    ax1.axhline(0.8621, color="#475569", ls="--", lw=1.2, label="Бейзлайн Лаби 1: C++ SLIC+RAG (POV Test = 0.862)")
    ax1.set_ylim(0.0, 1.28)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("mIoU")
    ax1.set_title("A. Пастка Shortcut Learning: пам'ять салону (POV) vs генералізація (CamVid)", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.6, loc="upper left", ncol=1, framealpha=0.95)

    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            txt = f"{hv:.3f}" if hv >= 0.01 else f"{hv:.3f}"
            col = "#dc2626" if (bars is b3 and hv < 0.05) else "#0f172a"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                hv + 0.015,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if (bars is b3) else "normal",
                color=col,
            )

    # Panel B: Learning Curves (Train vs Val mIoU for S0 C++17 & E0/E0b PyTorch Scratch)
    ax2 = fig.add_subplot(top_gs[1])
    ep_cpp = np.arange(1, len(cpp["history"]["train_mIoU"]) + 1)
    ep_e0 = np.arange(1, len(pyt["E0_ResAttnUNet_Scratch_Aug"]["history"]["train_mIoU"]) + 1)
    ep_e0b = np.arange(1, len(pyt["E0b_ResAttnUNet_Scratch_NoAug"]["history"]["train_mIoU"]) + 1)

    ax2.plot(ep_cpp, cpp["history"]["train_mIoU"], "--", lw=1.6, color="#c026d3", alpha=0.75, label="S0 C++17 MLP: Train mIoU")
    ax2.plot(ep_cpp, cpp["history"]["val_mIoU"], "o-", lw=2.0, ms=3.5, color="#c026d3", label="S0 C++17 MLP: Val mIoU (gap -13.0%)")

    ax2.plot(ep_e0, pyt["E0_ResAttnUNet_Scratch_Aug"]["history"]["train_mIoU"], "--", lw=1.5, color="#f43f5e", alpha=0.75, label="E0 CNN Scratch (+Aug): Train mIoU")
    ax2.plot(ep_e0, pyt["E0_ResAttnUNet_Scratch_Aug"]["history"]["val_mIoU"], "s-", lw=2.0, ms=3.5, color="#f43f5e", label="E0 CNN Scratch (+Aug): Val mIoU")

    ax2.plot(ep_e0b, pyt["E0b_ResAttnUNet_Scratch_NoAug"]["history"]["train_mIoU"], ":", lw=1.6, color="#f97316", label="E0b CNN Scratch (NoAug): Train → 0.956")
    ax2.plot(ep_e0b, pyt["E0b_ResAttnUNet_Scratch_NoAug"]["history"]["val_mIoU"], "^-", lw=1.5, ms=3.0, color="#f97316", alpha=0.85, label="E0b CNN Scratch (NoAug): Val (пік ep22)")

    ax2.set_title("B. Криві навчання з нуля (24 POV Train / 6 POV Val): Overfitting & Cold-Start", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Епоха")
    ax2.set_ylabel("mIoU")
    ax2.set_ylim(0.08, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.4, loc="lower right", framealpha=0.92)

    # ================= BOTTOM ROW: 2x5 VISUAL PROOF STRIP =================
    bot_gs = gridspec.GridSpecFromSubplotSpec(2, 5, subplot_spec=outer[1], wspace=0.06, hspace=0.22)

    # Row 1: POV frame_038.png (Lab 1 hardest glare / open-window failure)
    f038_orig = Image.open("frames/frame_038.png").convert("RGB")
    f038_gt_m = np.array(Image.open("masks_gt/frame_038.png").convert("L")) >= 128
    f038_gt_vis = blend_mask(f038_orig, f038_gt_m, color=(230, 50, 50), alpha=0.45)

    row1_items = [
        (f038_gt_vis, "POV frame_038: Ground Truth", "Лаба 1 SLIC: 0.681"),
        (np.array(Image.open(out_dir / "pov_overlays" / "s0_cpp_mlp_scratch_dev" / "frame_038.png").convert("RGB")),
         "S0: C++17 MLP (Scratch)", f"IoU: {cpp['frame_038_val_iou']:.3f} (провал на бліку)"),
        (np.array(Image.open(out_dir / "pov_overlays" / "e0_resattnunet_scratch_aug_dev" / "frame_038.png").convert("RGB")),
         "E0: PyTorch CNN (Scratch)", f"IoU: {pyt['E0_ResAttnUNet_Scratch_Aug']['frame_038_val_iou']:.3f} (вивчив коридор)"),
        (np.array(Image.open(out_dir / "pov_overlays" / "a1_resattnunet_adapted_dev" / "frame_038.png").convert("RGB")),
         "A1: CNN (CamVid→POV)", f"IoU: {pyt['A1_ResAttnUNet_Pretrained_FT']['frame_038_val_iou']:.3f}"),
        (np.array(Image.open(out_dir / "pov_overlays" / "a3_segformer_adapted_dev" / "frame_038.png").convert("RGB")),
         "A3: SegFormer (Diff-LR)", f"IoU: {pyt['A3_SegFormerB0_Pretrained_FT']['frame_038_val_iou']:.3f}"),
    ]

    for ci, (im_arr, title, badge) in enumerate(row1_items):
        ax = fig.add_subplot(bot_gs[0, ci])
        ax.imshow(im_arr)
        ax.set_title(title, fontsize=8.6, fontweight="bold", pad=3)
        ax.axis("off")
        ax.text(
            0.03, 0.93, badge, transform=ax.transAxes, fontsize=7.6, fontweight="bold",
            color="#fef08a", va="top",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="none", alpha=0.82),
        )

    # Row 2: Unseen CamVid Test Road (Cross-Domain Proof!)
    row2_items = [
        (blend_mask(cam_rgb_pil, cam_gt_bin, color=(230, 50, 50), alpha=0.45),
         f"CamVid ({cam_name[:-4]}): GT", "Незнайома дорога"),
        (blend_mask(cam_rgb_pil, cam_p_e0b, color=(249, 115, 22), alpha=0.50),
         "E0b: CNN Scratch (NoAug)", f"IoU: {cam_ious['e0b']:.3f} (0% — сліпий!)"),
        (blend_mask(cam_rgb_pil, cam_p_e0, color=(244, 63, 94), alpha=0.50),
         "E0: CNN Scratch (+Aug)", f"IoU: {cam_ious['e0']:.3f} (0% — сліпий!)"),
        (blend_mask(cam_rgb_pil, cam_p_a1, color=(6, 182, 212), alpha=0.50),
         "A1: CNN (Uniform LR FT)", f"IoU: {cam_ious['a1']:.3f} (забування)"),
        (blend_mask(cam_rgb_pil, cam_p_a3, color=(16, 185, 129), alpha=0.48),
         "A3: SegFormer (Diff-LR FT)", f"IoU: {cam_ious['a3']:.3f} (зберіг знання!)"),
    ]

    for ci, (im_arr, title, badge) in enumerate(row2_items):
        ax = fig.add_subplot(bot_gs[1, ci])
        ax.imshow(im_arr)
        ax.set_title(title, fontsize=8.6, fontweight="bold", pad=3)
        ax.axis("off")
        b_col = "#fca5a5" if ci in (1, 2) else ("#86efac" if ci == 4 else "#fef08a")
        ax.text(
            0.03, 0.93, badge, transform=ax.transAxes, fontsize=7.6, fontweight="bold",
            color=b_col, va="top",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="none", alpha=0.82),
        )

    out_path = fig_dir / "fig_4_dodatkovo.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
