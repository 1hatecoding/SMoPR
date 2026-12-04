"""End-to-end training, ablation study, cross-domain Zero-Shot evaluation, and
Few-Shot Domain Adaptation (CamVid -> Mountain-POV-Road-43) for Lab 3.

Runs locally on CUDA GPU (RTX 3060) with AMP fp16, deterministic seeding,
strict Train-only augmentations, and apples-to-apples native 640x320 evaluation
against Lab 1's C++17 SLIC+RAG baseline (0.8621 Test mIoU).
"""

import argparse
import csv
import json
import pathlib
import random
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import CamVidRoadDataset, DEFAULT_SIZE, POVRoadDataset
from losses import build_loss
from models import ResAttentionUNet, SegFormerRoad, count_parameters


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_binary_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> Dict[str, float]:
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"iou": iou, "dice": dice, "precision": prec, "recall": rec}


def save_overlay_png(orig_path: pathlib.Path, pred_mask_bin: np.ndarray, out_path: pathlib.Path,
                     color: Tuple[int, int, int] = (0, 220, 80)) -> None:
    img = Image.open(orig_path).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    if pred_mask_bin.shape != (h, w):
        m_pil = Image.fromarray((pred_mask_bin.astype(np.uint8) * 255)).resize(
            (w, h), Image.Resampling.NEAREST
        )
        m = np.array(m_pil) >= 128
    else:
        m = pred_mask_bin.astype(bool)
    c = np.array(color, dtype=np.float32)
    arr[m] = 0.58 * arr[m] + 0.42 * c
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(out_path)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    native_gt_dir: pathlib.Path = None,
    orig_img_dir: pathlib.Path = None,
    save_dir: pathlib.Path = None,
    save_color: Tuple[int, int, int] = (0, 220, 80),
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    model.eval()
    per_frame: Dict[str, Dict[str, float]] = {}
    ious, dices, precs, recs = [], [], [], []
    total_ms = 0.0
    n_imgs = 0

    # Warmup once for accurate CUDA timing
    if device.type == "cuda":
        dummy = torch.zeros(1, 3, DEFAULT_SIZE[0], DEFAULT_SIZE[1], device=device)
        with torch.amp.autocast("cuda"):
            _ = model(dummy)
        torch.cuda.synchronize()

    for imgs, masks, names in loader:
        imgs = imgs.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_ms += (time.perf_counter() - t0) * 1000.0
        n_imgs += imgs.shape[0]

        probs = torch.sigmoid(logits).cpu().numpy()  # [B, 1, H, W]
        masks_np = masks.numpy()

        for b in range(imgs.shape[0]):
            name = names[b]
            if native_gt_dir is not None:
                # Apples-to-apples native 640x320 evaluation against Lab 1 masks_gt/*.png
                gt_native = np.array(Image.open(native_gt_dir / name).convert("L")) >= 128
                prob_pil = Image.fromarray((probs[b, 0] * 255.0).astype(np.uint8)).resize(
                    (gt_native.shape[1], gt_native.shape[0]), Image.Resampling.BILINEAR
                )
                pred_bin = np.array(prob_pil) >= 128
                m = compute_binary_metrics(pred_bin, gt_native)
            else:
                pred_bin = probs[b, 0] >= 0.5
                m = compute_binary_metrics(pred_bin, masks_np[b, 0] >= 0.5)

            per_frame[name] = m
            ious.append(m["iou"])
            dices.append(m["dice"])
            precs.append(m["precision"])
            recs.append(m["recall"])

            if save_dir is not None and orig_img_dir is not None:
                save_overlay_png(orig_img_dir / name, pred_bin, save_dir / name, color=save_color)

    summary = {
        "mIoU": float(np.mean(ious)),
        "std_IoU": float(np.std(ious)),
        "mDice": float(np.mean(dices)),
        "Precision": float(np.mean(precs)),
        "Recall": float(np.mean(recs)),
        "ms_per_frame": total_ms / max(1, n_imgs),
    }
    return summary, per_frame


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_name: str,
    epochs: int,
    lr: float,
    device: torch.device,
    ckpt_path: pathlib.Path,
    use_diff_lr: bool = False,
) -> Dict[str, List[float]]:
    model.to(device)
    criterion = build_loss(loss_name)

    if use_diff_lr and hasattr(model, "param_groups"):
        params = model.param_groups(base_lr=lr, encoder_lr_mult=0.2)
    else:
        params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_mIoU": [], "val_mDice": []}
    best_val_iou = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for imgs, masks, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_metrics, _ = evaluate_loader(model, val_loader, device)
        avg_loss = running_loss / max(1, n_batches)
        history["train_loss"].append(avg_loss)
        history["val_mIoU"].append(val_metrics["mIoU"])
        history["val_mDice"].append(val_metrics["mDice"])

        if val_metrics["mIoU"] > best_val_iou:
            best_val_iou = val_metrics["mIoU"]
            # Keep best weights in RAM during training to avoid OneDrive file-lock collisions.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs:02d} | train_loss={avg_loss:.4f} | "
                f"val_mIoU={val_metrics['mIoU']:.4f} | val_mDice={val_metrics['mDice']:.4f} "
                f"(best={best_val_iou:.4f})",
                flush=True,
            )

    if best_state is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                with open(ckpt_path, "wb") as f:
                    torch.save(best_state, f)
                break
            except PermissionError:
                time.sleep(1.0)
        model.load_state_dict(best_state)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camvid-epochs", type=int, default=22)
    parser.add_argument("--pov-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-e123", action="store_true", help="Reuse already trained e1/e2/e3 checkpoints")
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    lab3_root = pathlib.Path(__file__).resolve().parent.parent
    project_root = lab3_root.parent
    camvid_root = lab3_root / "data" / "camvid_repo" / "CamVid"
    out_dir = lab3_root / "output"
    ckpt_dir = lab3_root / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Datasets & Loaders (Augmentation STRICTLY on Train splits only!)
    cam_train_noaug = CamVidRoadDataset(camvid_root, "train", augment=False)
    cam_train_aug = CamVidRoadDataset(camvid_root, "train", augment=True)
    cam_val = CamVidRoadDataset(camvid_root, "val", augment=False)
    cam_test = CamVidRoadDataset(camvid_root, "test", augment=False)

    pov_train_aug = POVRoadDataset(project_root, "train", augment=True)
    pov_val = POVRoadDataset(project_root, "val", augment=False)
    pov_test = POVRoadDataset(project_root, "test", augment=False)
    pov_dev_all = POVRoadDataset(project_root, "dev_all", augment=False)

    print(
        f"CamVid splits: train={len(cam_train_aug)}, val={len(cam_val)}, test={len(cam_test)}\n"
        f"POV splits:    train={len(pov_train_aug)}, val={len(pov_val)}, test={len(pov_test)}",
        flush=True,
    )

    ld_cam_tr_noaug = DataLoader(cam_train_noaug, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    ld_cam_tr_aug = DataLoader(cam_train_aug, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    ld_cam_val = DataLoader(cam_val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    ld_cam_test = DataLoader(cam_test, batch_size=args.batch_size, shuffle=False, num_workers=0)

    ld_pov_tr_aug = DataLoader(pov_train_aug, batch_size=6, shuffle=True, num_workers=0, pin_memory=True)
    ld_pov_val = DataLoader(pov_val, batch_size=6, shuffle=False, num_workers=0)
    ld_pov_test = DataLoader(pov_test, batch_size=6, shuffle=False, num_workers=0)
    ld_pov_dev = DataLoader(pov_dev_all, batch_size=6, shuffle=False, num_workers=0)

    records = []
    histories = {}

    def log_rec(stage: str, exp_name: str, arch: str, params_m: float, domain: str, res: Dict[str, float]):
        print(
            f"  => [{stage}] {exp_name:34s} | {domain:12s} | mIoU={res['mIoU']:.4f} | "
            f"mDice={res['mDice']:.4f} | P={res['Precision']:.4f} | R={res['Recall']:.4f} | "
            f"{res['ms_per_frame']:.2f} ms/f",
            flush=True,
        )
        records.append({
            "stage": stage,
            "experiment": exp_name,
            "architecture": arch,
            "params_M": round(params_m, 2),
            "eval_domain": domain,
            **{k: round(v, 5) for k, v in res.items()},
        })

    # ========================================================================
    # STAGE 1: Source Domain (CamVid) Training & Controlled Ablation Study
    # ========================================================================
    print("\n=== STAGE 1: CamVid Training & Ablation Study ===", flush=True)

    # E1: Baseline ResUNet (no Attention, no ASPP, BCE, no Augmentations)
    print("\n[E1] ResUNet (no Attn/ASPP) + BCE + NoAug", flush=True)
    seed_everything(42)
    m_e1 = ResAttentionUNet(base_ch=32, use_attention=False, use_aspp=False).to(device)
    if args.skip_e123 and (ckpt_dir / "e1_resunet.pt").exists():
        m_e1.load_state_dict(torch.load(ckpt_dir / "e1_resunet.pt", map_location=device, weights_only=True))
    else:
        histories["E1_ResUNet_BCE_NoAug"] = train_model(
            m_e1, ld_cam_tr_noaug, ld_cam_val, "bce", args.camvid_epochs, 1.5e-3, device, ckpt_dir / "e1_resunet.pt"
        )
    res_e1, _ = evaluate_loader(m_e1, ld_cam_test, device)
    log_rec("Stage1_CamVid", "E1_ResUNet_BCE_NoAug", "ResUNet (CNN)", count_parameters(m_e1) / 1e6, "CamVid_Test", res_e1)

    # E2: + Attention Gates + ASPP (BCE, no Augmentations) -> isolates architecture gain!
    print("\n[E2] ResAttentionUNet (+Attn+ASPP) + BCE + NoAug", flush=True)
    seed_everything(42)
    m_e2 = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True).to(device)
    if args.skip_e123 and (ckpt_dir / "e2_resattnunet_bce.pt").exists():
        m_e2.load_state_dict(torch.load(ckpt_dir / "e2_resattnunet_bce.pt", map_location=device, weights_only=True))
    else:
        histories["E2_ResAttnUNet_BCE_NoAug"] = train_model(
            m_e2, ld_cam_tr_noaug, ld_cam_val, "bce", args.camvid_epochs, 1.5e-3, device, ckpt_dir / "e2_resattnunet_bce.pt"
        )
    res_e2, _ = evaluate_loader(m_e2, ld_cam_test, device)
    log_rec("Stage1_CamVid", "E2_ResAttnUNet_BCE_NoAug", "ResAttnUNet (CNN)", count_parameters(m_e2) / 1e6, "CamVid_Test", res_e2)

    # E3: + BCE+Dice Loss + Train-Only Augmentations -> full custom CNN!
    print("\n[E3] ResAttentionUNet + BCE+Dice + TrainAug", flush=True)
    seed_everything(42)
    m_e3 = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True).to(device)
    if args.skip_e123 and (ckpt_dir / "e3_resattnunet_full.pt").exists():
        m_e3.load_state_dict(torch.load(ckpt_dir / "e3_resattnunet_full.pt", map_location=device, weights_only=True))
    else:
        histories["E3_ResAttnUNet_BCEDice_Aug"] = train_model(
            m_e3, ld_cam_tr_aug, ld_cam_val, "bce_dice", args.camvid_epochs, 1.5e-3, device, ckpt_dir / "e3_resattnunet_full.pt"
        )
    res_e3, _ = evaluate_loader(
        m_e3, ld_cam_test, device,
        orig_img_dir=camvid_root / "test", save_dir=out_dir / "camvid_overlays" / "e3_resattnunet",
        save_color=(0, 180, 255),
    )
    log_rec("Stage1_CamVid", "E3_ResAttnUNet_BCEDice_Aug", "ResAttnUNet (CNN)", count_parameters(m_e3) / 1e6, "CamVid_Test", res_e3)

    # E4: Modern Vision Transformer — SegFormer-B0 fine-tuned on CamVid (BCE+Dice + TrainAug)
    print("\n[E4] SegFormer-B0 (MiT-B0 ViT) + BCE+Dice + TrainAug", flush=True)
    seed_everything(42)
    mit_b0_src = str(ckpt_dir / "mit-b0-local") if (ckpt_dir / "mit-b0-local").exists() else "nvidia/mit-b0"
    m_e4 = SegFormerRoad(mit_b0_src)
    histories["E4_SegFormerB0_BCEDice_Aug"] = train_model(
        m_e4, ld_cam_tr_aug, ld_cam_val, "bce_dice", args.camvid_epochs, 6e-4, device,
        ckpt_dir / "e4_segformer_camvid.pt", use_diff_lr=True,
    )
    res_e4, _ = evaluate_loader(
        m_e4, ld_cam_test, device,
        orig_img_dir=camvid_root / "test", save_dir=out_dir / "camvid_overlays" / "e4_segformer",
        save_color=(0, 220, 80),
    )
    log_rec("Stage1_CamVid", "E4_SegFormerB0_BCEDice_Aug", "SegFormer-B0 (ViT)", count_parameters(m_e4) / 1e6, "CamVid_Test", res_e4)

    # ========================================================================
    # STAGE 2: Zero-Shot Cross-Domain Transfer (CamVid -> Mountain-POV-Road-43)
    # ========================================================================
    print("\n=== STAGE 2: Zero-Shot Cross-Domain Transfer (Before Adaptation) ===", flush=True)
    gt_dir = project_root / "masks_gt"
    fr_dir = project_root / "frames"

    res_z1, pf_z1 = evaluate_loader(
        m_e3, ld_pov_test, device, native_gt_dir=gt_dir, orig_img_dir=fr_dir,
        save_dir=out_dir / "pov_overlays" / "z1_resattnunet_zeroshot", save_color=(255, 140, 0),
    )
    log_rec("Stage2_ZeroShot", "Z1_ResAttnUNet_ZeroShot", "ResAttnUNet (CNN)", count_parameters(m_e3) / 1e6, "POV_Test13", res_z1)

    res_z2, pf_z2 = evaluate_loader(
        m_e4, ld_pov_test, device, native_gt_dir=gt_dir, orig_img_dir=fr_dir,
        save_dir=out_dir / "pov_overlays" / "z2_segformer_zeroshot", save_color=(255, 140, 0),
    )
    log_rec("Stage2_ZeroShot", "Z2_SegFormerB0_ZeroShot", "SegFormer-B0 (ViT)", count_parameters(m_e4) / 1e6, "POV_Test13", res_z2)

    # Also save Zero-Shot prediction on iconic failure frame_038 (from Dev) for comparison!
    _, pf_z2_dev = evaluate_loader(
        m_e4, ld_pov_dev, device, native_gt_dir=gt_dir, orig_img_dir=fr_dir,
        save_dir=out_dir / "pov_overlays" / "z2_segformer_zeroshot_dev", save_color=(255, 140, 0),
    )

    # ========================================================================
    # STAGE 3: Few-Shot Domain Adaptation (24 Train / 6 Val POV -> 13 Held-out Test)
    # ========================================================================
    print("\n=== STAGE 3: Few-Shot Domain Adaptation on Mountain-POV-Road-43 ===", flush=True)

    # A1: Custom ResAttentionUNet (CamVid -> POV Few-Shot Adapted)
    print("\n[A1] ResAttentionUNet Few-Shot Adaptation (CamVid -> POV)", flush=True)
    seed_everything(42)
    m_a1 = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True)
    m_a1.load_state_dict(torch.load(ckpt_dir / "e3_resattnunet_full.pt", map_location=device, weights_only=True))
    histories["A1_ResAttnUNet_POV_Adapted"] = train_model(
        m_a1, ld_pov_tr_aug, ld_pov_val, "bce_dice", args.pov_epochs, 5e-4, device, ckpt_dir / "a1_resattnunet_pov.pt"
    )
    res_a1, pf_a1 = evaluate_loader(
        m_a1, ld_pov_test, device, native_gt_dir=gt_dir, orig_img_dir=fr_dir,
        save_dir=out_dir / "pov_overlays" / "a1_resattnunet_adapted", save_color=(0, 180, 255),
    )
    log_rec("Stage3_Adapted", "A1_ResAttnUNet_POV_Adapted", "ResAttnUNet (CNN)", count_parameters(m_a1) / 1e6, "POV_Test13", res_a1)
    _, pf_a1_dev = evaluate_loader(
        m_a1, ld_pov_dev, device, native_gt_dir=gt_dir, orig_img_dir=fr_dir,
        save_dir=out_dir / "pov_overlays" / "a1_resattnunet_adapted_dev", save_color=(0, 180, 255),
    )

    # A2: SegFormer-B0 Frozen Encoder (Decoder-only Few-Shot Ablation)
    print("\n[A2] SegFormer-B0 Frozen Encoder Few-Shot Adaptation (Ablation)", flush=True)
    seed_everything(42)
    m_a2 = SegFormerRoad(mit_b0_src)
    m_a2.load_state_dict(torch.load(ckpt_dir / "e4_segformer_camvid.pt", map_location=device, weights_only=True))
    m_a2.set_encoder_trainable(False)
    histories["A2_SegFormerB0_POV_FrozenEnc"] = train_model(
        m_a2, ld_pov_tr_aug, ld_pov_val, "bce_dice", args.pov_epochs, 5e-4, device, ckpt_dir / "a2_segformer_pov_frozen.pt"
    )
    res_a2, _ = evaluate_loader(m_a2, ld_pov_test, device, native_gt_dir=gt_dir)
    log_rec("Stage3_Adapted", "A2_SegFormerB0_POV_FrozenEnc", "SegFormer-B0 (ViT)", count_parameters(m_a2) / 1e6, "POV_Test13", res_a2)

    # A3: SegFormer-B0 Full Fine-Tuning (Differential LR + BCE+Dice + Domain Augs)
    print("\n[A3] SegFormer-B0 Full Fine-Tuning Few-Shot Adaptation (Proposed)", flush=True)
    seed_everything(42)
    m_a3 = SegFormerRoad(mit_b0_src)
    m_a3.load_state_dict(torch.load(ckpt_dir / "e4_segformer_camvid.pt", map_location=device, weights_only=True))
    m_a3.set_encoder_trainable(True)
    histories["A3_SegFormerB0_POV_FullFT"] = train_model(
        m_a3, ld_pov_tr_aug, ld_pov_val, "bce_dice", args.pov_epochs, 4e-4, device,
        ckpt_dir / "a3_segformer_pov_full.pt", use_diff_lr=True,
    )
    res_a3, pf_a3 = evaluate_loader(
        m_a3, ld_pov_test, device, native_gt_dir=gt_dir, orig_img_dir=fr_dir,
        save_dir=out_dir / "pov_overlays" / "a3_segformer_adapted", save_color=(0, 220, 80),
    )
    log_rec("Stage3_Adapted", "A3_SegFormerB0_POV_FullFT", "SegFormer-B0 (ViT)", count_parameters(m_a3) / 1e6, "POV_Test13", res_a3)
    _, pf_a3_dev = evaluate_loader(
        m_a3, ld_pov_dev, device, native_gt_dir=gt_dir, orig_img_dir=fr_dir,
        save_dir=out_dir / "pov_overlays" / "a3_segformer_adapted_dev", save_color=(0, 220, 80),
    )

    # Save summary metrics.csv
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Save per-frame POV Test + key Val frame_038 breakdown
    pov_pf = {
        "z1_test": pf_z1, "z2_test": pf_z2, "a1_test": pf_a1, "a3_test": pf_a3,
        "frame_038_val": {
            "Lab1_SLIC_RAG_C++": 0.6813,
            "Z2_SegFormer_ZeroShot": pf_z2_dev.get("frame_038.png", {}).get("iou", 0.0),
            "A1_ResAttnUNet_Adapted": pf_a1_dev.get("frame_038.png", {}).get("iou", 0.0),
            "A3_SegFormer_Adapted": pf_a3_dev.get("frame_038.png", {}).get("iou", 0.0),
        },
    }
    (out_dir / "pov_per_frame.json").write_text(json.dumps(pov_pf, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")

    print("\n=== SPECIAL CHECK ON LAB 1 HARDEST FAILURE FRAME (frame_038.png — in POV Val!) ===")
    for k, v in pov_pf["frame_038_val"].items():
        print(f"  {k:28s}: IoU = {v:.4f}")

    print("\nSaved output/metrics.csv, output/history.json, and output/pov_per_frame.json!", flush=True)


if __name__ == "__main__":
    main()
