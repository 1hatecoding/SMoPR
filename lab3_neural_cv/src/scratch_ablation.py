"""Supplementary Scratch-Training Ablation for Lab 3 (E0 / E0b vs Pretrained A1 & A3).

Trains the exact same custom ResAttentionUNet (2.43M params) FROM SCRATCH strictly on
the 24 chronological Mountain-POV-Road-43 Train frames (no CamVid pretraining), with
and without Train-only augmentations, and evaluates all models across 4 domains:
  1. POV_Train24    (unaugmented — measures memorization / overfitting gap)
  2. POV_Val6       (chronological validation + Lab 1 hardest failure frame_038.png)
  3. POV_Test13     (native 640x320 held-out test, identical to Lab 1 & Lab 3)
  4. CamVid_Test233 (unseen road domain — tests true road semantics vs cabin memorization)
"""

import json
import pathlib
import time
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from datasets import CamVidRoadDataset, POVRoadDataset
from losses import build_loss
from models import ResAttentionUNet, SegFormerRoad, count_parameters
from train_eval import evaluate_loader, seed_everything


def train_with_train_eval(
    model: torch.nn.Module,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    loss_name: str,
    epochs: int,
    lr: float,
    device: torch.device,
    ckpt_path: pathlib.Path,
) -> Dict[str, List[float]]:
    model.to(device)
    criterion = build_loss(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"train_loss": [], "train_mIoU": [], "val_mIoU": [], "val_mDice": []}
    best_val_iou = -1.0
    best_state = None
    best_epoch = 1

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
        tr_metrics, _ = evaluate_loader(model, train_eval_loader, device)
        val_metrics, _ = evaluate_loader(model, val_loader, device)
        avg_loss = running_loss / max(1, n_batches)

        history["train_loss"].append(round(avg_loss, 5))
        history["train_mIoU"].append(round(tr_metrics["mIoU"], 5))
        history["val_mIoU"].append(round(val_metrics["mIoU"], 5))
        history["val_mDice"].append(round(val_metrics["mDice"], 5))

        if val_metrics["mIoU"] > best_val_iou:
            best_val_iou = val_metrics["mIoU"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
                f"train_mIoU={tr_metrics['mIoU']:.4f} | val_mIoU={val_metrics['mIoU']:.4f} "
                f"(best={best_val_iou:.4f} @ep{best_epoch})",
                flush=True,
            )

    if best_state is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(5):
            try:
                with open(ckpt_path, "wb") as f:
                    torch.save(best_state, f)
                break
            except PermissionError:
                time.sleep(1.0)
        model.load_state_dict(best_state)

    history["best_epoch"] = best_epoch
    return history


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    lab3_root = pathlib.Path(__file__).resolve().parent.parent
    project_root = lab3_root.parent
    camvid_root = lab3_root / "data" / "camvid_repo" / "CamVid"
    out_dir = lab3_root / "output"
    ckpt_dir = lab3_root / "checkpoints"
    gt_dir = project_root / "masks_gt"
    fr_dir = project_root / "frames"

    pov_train_noaug = POVRoadDataset(project_root, "train", augment=False)
    pov_train_aug = POVRoadDataset(project_root, "train", augment=True)
    pov_val = POVRoadDataset(project_root, "val", augment=False)
    pov_test = POVRoadDataset(project_root, "test", augment=False)
    pov_dev = POVRoadDataset(project_root, "dev_all", augment=False)
    cam_test = CamVidRoadDataset(camvid_root, "test", augment=False)

    ld_tr_noaug = DataLoader(pov_train_noaug, batch_size=6, shuffle=True, num_workers=0, pin_memory=True)
    ld_tr_aug = DataLoader(pov_train_aug, batch_size=6, shuffle=True, num_workers=0, pin_memory=True)
    ld_tr_eval = DataLoader(pov_train_noaug, batch_size=6, shuffle=False, num_workers=0)
    ld_val = DataLoader(pov_val, batch_size=6, shuffle=False, num_workers=0)
    ld_test = DataLoader(pov_test, batch_size=6, shuffle=False, num_workers=0)
    ld_dev = DataLoader(pov_dev, batch_size=6, shuffle=False, num_workers=0)
    ld_cam_test = DataLoader(cam_test, batch_size=8, shuffle=False, num_workers=0)

    results = {}

    def eval_all_domains(model, tag: str, save_prefix: str = None, color=(239, 68, 68)):
        r_tr, _ = evaluate_loader(model, ld_tr_eval, device, native_gt_dir=gt_dir)
        r_va, pf_va = evaluate_loader(
            model, ld_val, device, native_gt_dir=gt_dir,
            orig_img_dir=fr_dir if save_prefix else None,
            save_dir=(out_dir / "pov_overlays" / f"{save_prefix}_dev") if save_prefix else None,
            save_color=color,
        )
        r_te, pf_te = evaluate_loader(
            model, ld_test, device, native_gt_dir=gt_dir,
            orig_img_dir=fr_dir if save_prefix else None,
            save_dir=(out_dir / "pov_overlays" / save_prefix) if save_prefix else None,
            save_color=color,
        )
        r_cm, _ = evaluate_loader(model, ld_cam_test, device)
        f038 = pf_va.get("frame_038.png", {}).get("iou", 0.0)
        print(
            f"  => [{tag}] POV_Train={r_tr['mIoU']:.4f} | POV_Val={r_va['mIoU']:.4f} "
            f"(f038={f038:.4f}) | POV_Test13={r_te['mIoU']:.4f} (±{r_te['std_IoU']:.4f}) | "
            f"CamVid_Test233={r_cm['mIoU']:.4f}",
            flush=True,
        )
        return {
            "params": count_parameters(model),
            "frame_038_val_iou": round(f038, 5),
            "POV_Train24": {k: round(v, 5) for k, v in r_tr.items()},
            "POV_Val6": {k: round(v, 5) for k, v in r_va.items()},
            "POV_Test13": {k: round(v, 5) for k, v in r_te.items()},
            "POV_Test13_per_frame": {n: {k: round(v, 5) for k, v in m.items()} for n, m in pf_te.items()},
            "CamVid_Test233": {k: round(v, 5) for k, v in r_cm.items()},
        }

    # 1. E0b: ResAttentionUNet FROM SCRATCH on 24 POV frames, NO Augmentations
    print("\n[E0b] ResAttentionUNet FROM SCRATCH on 24 POV frames (No Pretrain, No Aug, 35 ep)", flush=True)
    seed_everything(42)
    m_e0b = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True).to(device)
    t0 = time.perf_counter()
    h_e0b = train_with_train_eval(
        m_e0b, ld_tr_noaug, ld_tr_eval, ld_val, "bce_dice", epochs=35, lr=1.5e-3,
        device=device, ckpt_path=ckpt_dir / "e0b_resattnunet_scratch_noaug.pt",
    )
    results["E0b_ResAttnUNet_Scratch_NoAug"] = eval_all_domains(
        m_e0b, "E0b_Scratch_NoAug", save_prefix="e0b_resattnunet_scratch_noaug", color=(239, 68, 68)
    )
    results["E0b_ResAttnUNet_Scratch_NoAug"]["train_seconds_gpu"] = round(time.perf_counter() - t0, 2)
    results["E0b_ResAttnUNet_Scratch_NoAug"]["history"] = h_e0b

    # 2. E0: ResAttentionUNet FROM SCRATCH on 24 POV frames, WITH Train-Only Augmentations
    # Exact apples-to-apples twin of A1 (only CamVid pretraining removed!)
    print("\n[E0] ResAttentionUNet FROM SCRATCH on 24 POV frames (No Pretrain, +TrainAug, 35 ep)", flush=True)
    seed_everything(42)
    m_e0 = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True).to(device)
    t0 = time.perf_counter()
    h_e0 = train_with_train_eval(
        m_e0, ld_tr_aug, ld_tr_eval, ld_val, "bce_dice", epochs=35, lr=1.5e-3,
        device=device, ckpt_path=ckpt_dir / "e0_resattnunet_scratch_aug.pt",
    )
    results["E0_ResAttnUNet_Scratch_Aug"] = eval_all_domains(
        m_e0, "E0_Scratch_Aug", save_prefix="e0_resattnunet_scratch_aug", color=(244, 63, 94)
    )
    results["E0_ResAttnUNet_Scratch_Aug"]["train_seconds_gpu"] = round(time.perf_counter() - t0, 2)
    results["E0_ResAttnUNet_Scratch_Aug"]["history"] = h_e0

    # 3. Evaluate existing Pretrained+Adapted A1 & A3 across the exact same 4 domains (including Train24 & CamVid233!)
    print("\n[Ref] Evaluating Pretrained+Adapted A1 (ResAttnUNet) & A3 (SegFormer-B0) on all 4 domains", flush=True)
    m_a1 = ResAttentionUNet(base_ch=32, use_attention=True, use_aspp=True).to(device)
    m_a1.load_state_dict(torch.load(ckpt_dir / "a1_resattnunet_pov.pt", map_location=device, weights_only=True))
    results["A1_ResAttnUNet_Pretrained_FT"] = eval_all_domains(m_a1, "A1_Pretrained_FT")

    mit_b0_src = str(ckpt_dir / "mit-b0-local") if (ckpt_dir / "mit-b0-local").exists() else "nvidia/mit-b0"
    m_a3 = SegFormerRoad(mit_b0_src).to(device)
    m_a3.load_state_dict(torch.load(ckpt_dir / "a3_segformer_pov_full.pt", map_location=device, weights_only=True))
    results["A3_SegFormerB0_Pretrained_FT"] = eval_all_domains(m_a3, "A3_Pretrained_FT")

    out_path = out_dir / "scratch_pytorch_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
