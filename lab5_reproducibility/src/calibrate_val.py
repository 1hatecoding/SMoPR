"""Validation-only calibration (NO Test set used!) for CamVid-C corruptions,
confidence thresholds ap, and CoTTA EMA alpha on CamVid Val & POV Val."""

import pathlib
import sys
import numpy as np
import torch
import torchvision.transforms.functional as TF

LAB5_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT_ROOT = LAB5_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "lab3_neural_cv" / "src"))
sys.path.insert(0, str(LAB5_ROOT / "src"))

from datasets import CamVidRoadDataset, POVRoadDataset, IMAGENET_MEAN, IMAGENET_STD
from models import SegFormerRoad
from train_eval import compute_binary_metrics
from corruptions import apply_corruption, CORRUPTION_SEQUENCE
from tta_methods import binary_confidence, CoTTAAdapter, TENTAdapter


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mit = str(PROJECT_ROOT / "lab3_neural_cv" / "checkpoints" / "mit-b0-local")

    # 1. E4 on CamVid Val (updated corruptions)
    e4 = SegFormerRoad(mit).to(dev)
    e4.load_state_dict(torch.load(PROJECT_ROOT / "lab3_neural_cv" / "checkpoints" / "e4_segformer_camvid.pt", map_location=dev))
    e4.eval()
    ds = CamVidRoadDataset(PROJECT_ROOT / "lab3_neural_cv" / "data" / "camvid_repo" / "CamVid", split="val")
    print("=== E4 Source-Only on CamVid Val (first 50 frames) ===")
    with torch.no_grad():
        for c in ["clean"] + [x[0] for x in CORRUPTION_SEQUENCE]:
            ious, confs = [], []
            for i, (img, msk, _) in enumerate(ds.cache[:50]):
                cimg = apply_corruption(img, c, i)
                x = TF.normalize(TF.to_tensor(cimg), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(dev)
                p = torch.sigmoid(e4(x))
                ious.append(compute_binary_metrics(p[0, 0].cpu().numpy() >= 0.5, np.array(msk) >= 128)["iou"])
                confs.append(binary_confidence(p))
            print(f"{c:16s} | mIoU={np.mean(ious):.4f} | conf={np.mean(confs):.4f} (p10={np.percentile(confs,10):.4f})")

    # 2. Quick Val-only sanity check of TENT vs CoTTA (alpha=0.999 vs 0.99) on gaussian_noise (50 val frames)
    print("\n=== Val-only TTA sanity check on gaussian_noise (50 frames) ===")
    for tag, adapter in [
        ("TENT(lr=5e-4)", TENTAdapter(e4, dev, lr=5e-4)),
        ("TENT(lr=1e-3)", TENTAdapter(e4, dev, lr=1e-3)),
        ("CoTTA(a=0.999,lr=1e-4)", CoTTAAdapter(e4, dev, lr=1e-4, ema_alpha=0.999, rst_prob=0.01, ap_threshold=0.990)),
        ("CoTTA(a=0.99,lr=1e-4)", CoTTAAdapter(e4, dev, lr=1e-4, ema_alpha=0.99, rst_prob=0.01, ap_threshold=0.990)),
        ("CoTTA(a=0.99,lr=6e-5)", CoTTAAdapter(e4, dev, lr=6e-5, ema_alpha=0.99, rst_prob=0.01, ap_threshold=0.990)),
    ]:
        ious = []
        for i, (img, msk, _) in enumerate(ds.cache[:50]):
            cimg = apply_corruption(img, "gaussian_noise", i)
            x = TF.normalize(TF.to_tensor(cimg), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(dev)
            p, _ = adapter.predict_and_adapt(x)
            ious.append(compute_binary_metrics(p[0, 0].cpu().numpy() >= 0.5, np.array(msk) >= 128)["iou"])
        print(f"{tag:24s} | noisy_val mIoU={np.mean(ious):.4f} | aug_trig={adapter.aug_triggers}/50")

    # 3. A3 on POV Val (6 dry frames) confidence calibration
    a3 = SegFormerRoad(mit).to(dev)
    a3.load_state_dict(torch.load(PROJECT_ROOT / "lab3_neural_cv" / "checkpoints" / "a3_segformer_pov_full.pt", map_location=dev))
    a3.eval()
    pov_val = POVRoadDataset(PROJECT_ROOT / "frames", PROJECT_ROOT / "masks_gt", split="val")
    confs = []
    with torch.no_grad():
        for i in range(len(pov_val)):
            img_t, _, name = pov_val[i]
            p = torch.sigmoid(a3(img_t.unsqueeze(0).to(dev)))
            confs.append(binary_confidence(p))
    print(f"\n=== A3 on POV Val (6 dry frames) === conf mean={np.mean(confs):.4f} min={np.min(confs):.4f}")


if __name__ == "__main__":
    main()
