"""Lab 5 (Option B / Track C — Reproducibility & Domain Adaptation):
Reproducing CoTTA (Wang et al., CVPR 2022, arXiv:2203.13591) vs TENT (ICLR 2021)
on SegFormer-B0 (3.71M) across three progressively harder continual-shift regimes:

  Exp 1 (CamVid-C Controlled Reproduction & Ablation Study):
    Source: E4 SegFormer-B0 (CamVid Test 233 = 0.9198 mIoU)
    Continual Stream: Gaussian Noise (233) -> Motion Blur (233) -> Rain & Low-Light (233) -> Heavy Fog (233)
    Post-Stream Check: Clean CamVid Test 233 Retention (Catastrophic Forgetting audit)
    7 configurations: Source-Only, TENT, CoTTA (Full), CoTTA (Paper alpha=0.999),
                      CoTTA w/o Restore, CoTTA w/o Aug-Avg, CoTTA High-LR (5x).

  Exp 2 (CamVid -> Mountain-POV-Road-43 Zero-Label Cross-Domain TTA):
    Source: E4 SegFormer-B0 (Zero-Shot Z2 = 0.3935 on POV Test 13)
    Stream: All 43 chronological Mountain-POV-Road-43 frames (ZERO labels!)
    Evaluates online on POV Test 13 (native 640x320) + frame_038 + CamVid Retention.

  Exp 3 (Real-World Continual Weather Drift — A3 Dry Top-Down -> rain.mov Dry-to-Rain):
    Source: A3 SegFormer-B0 (Lab 3 champion, Dry POV Test 13 = 0.9019, frame_038 = 0.9400)
    Stream: 301 frames @ 5 FPS (60.2s) from raw_video/rain.mov:
            Dry Clear (0-10s) -> Rain Onset & Wipers (10-35s) -> Heavy Storm Glare (35-60s)
    Evaluates: Entropy, Temporal Mask Consistency IoU, Road Area Stability, Aug-Gate Rate,
               AND Post-Storm Dry Retention on POV Test 13, frame_038, and CamVid Test 233.
"""

import csv
import json
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

LAB5_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT_ROOT = LAB5_ROOT.parent
LAB3_ROOT = PROJECT_ROOT / "lab3_neural_cv"
sys.path.insert(0, str(LAB3_ROOT / "src"))
sys.path.insert(0, str(LAB5_ROOT / "src"))

from datasets import CamVidRoadDataset, IMAGENET_MEAN, IMAGENET_STD, POVRoadDataset  # noqa: E402
from models import SegFormerRoad  # noqa: E402
from train_eval import compute_binary_metrics  # noqa: E402
from corruptions import CORRUPTION_SEQUENCE, apply_corruption  # noqa: E402
from tta_methods import (  # noqa: E402
    BaseTTAAdapter,
    CoTTAAdapter,
    SourceOnlyAdapter,
    TENTAdapter,
    binary_confidence,
)


def pil_to_norm_tensor(img: Image.Image) -> torch.Tensor:
    return TF.normalize(TF.to_tensor(img), mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0)


def eval_camvid_clean(adapter: BaseTTAAdapter, cam_test: CamVidRoadDataset) -> Dict[str, float]:
    ious, dices = [], []
    for img, msk, _ in cam_test.cache:
        x = pil_to_norm_tensor(img)
        probs = adapter.predict_eval_only(x)[0, 0].cpu().numpy()
        m = compute_binary_metrics(probs >= 0.5, np.array(msk) >= 128)
        ious.append(m["iou"])
        dices.append(m["dice"])
    return {
        "mIoU": round(float(np.mean(ious)), 5),
        "mDice": round(float(np.mean(dices)), 5),
        "std_IoU": round(float(np.std(ious)), 5),
    }


def eval_pov_native(
    adapter: BaseTTAAdapter,
    pov_test: POVRoadDataset,
    pov_val: POVRoadDataset,
    gt_dir: pathlib.Path,
) -> Dict[str, float]:
    """Evaluates POV Test 13 & frame_038 natively at 640x320 (exact Lab 1/3/4 protocol)."""
    ious, dices = [], []
    for i in range(len(pov_test)):
        img_t, _, name = pov_test[i]
        probs = adapter.predict_eval_only(img_t.unsqueeze(0))[0, 0].cpu().numpy()
        gt_native = np.array(Image.open(gt_dir / name).convert("L")) >= 128
        prob_pil = Image.fromarray((probs * 255.0).astype(np.uint8)).resize(
            (gt_native.shape[1], gt_native.shape[0]), Image.Resampling.BILINEAR
        )
        m = compute_binary_metrics(np.array(prob_pil) >= 128, gt_native)
        ious.append(m["iou"])
        dices.append(m["dice"])

    f038_iou = 0.0
    for i in range(len(pov_val)):
        img_t, _, name = pov_val[i]
        if name == "frame_038.png":
            probs = adapter.predict_eval_only(img_t.unsqueeze(0))[0, 0].cpu().numpy()
            gt_native = np.array(Image.open(gt_dir / name).convert("L")) >= 128
            prob_pil = Image.fromarray((probs * 255.0).astype(np.uint8)).resize(
                (gt_native.shape[1], gt_native.shape[0]), Image.Resampling.BILINEAR
            )
            f038_iou = compute_binary_metrics(np.array(prob_pil) >= 128, gt_native)["iou"]
            break

    return {
        "pov_test_mIoU": round(float(np.mean(ious)), 5),
        "pov_test_std": round(float(np.std(ious)), 5),
        "pov_test_mDice": round(float(np.mean(dices)), 5),
        "frame_038_IoU": round(float(f038_iou), 5),
    }


def mask_iou_bool(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def run_exp1_camvid_c(
    e4_model: SegFormerRoad,
    cam_test: CamVidRoadDataset,
    device: torch.device,
    out_dir: pathlib.Path,
) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("EXP 1: CamVid-C Controlled Continual Shift (4 x 233 = 932 frames) + Ablations")
    print("=" * 78)

    # Pre-generate deterministic corrupted frames once in RAM so every method sees identical pixels
    corrupted_streams: Dict[str, List[Tuple[Image.Image, np.ndarray]]] = {}
    for c_key, c_label in CORRUPTION_SEQUENCE:
        stream = []
        for idx, (img, msk, _) in enumerate(cam_test.cache):
            cimg = apply_corruption(img, c_key, idx)
            stream.append((cimg, np.array(msk) >= 128))
        corrupted_streams[c_key] = stream
        print(f"  Prepared CamVid-C stream: {c_label:18s} ({len(stream)} frames)")

    # Save visual sample frame (idx=80) across all 4 corruptions
    vis_idx = 80
    vis_dir = out_dir / "vis_exp1"
    vis_dir.mkdir(parents=True, exist_ok=True)
    cam_test.cache[vis_idx][0].save(vis_dir / "clean_rgb.png")
    np.save(vis_dir / "gt_mask.npy", (np.array(cam_test.cache[vis_idx][1]) >= 128).astype(np.uint8))
    for c_key, _ in CORRUPTION_SEQUENCE:
        corrupted_streams[c_key][vis_idx][0].save(vis_dir / f"{c_key}_rgb.png")

    configs = [
        ("Source_Only", "Source-Only (E4 Frozen)", lambda: SourceOnlyAdapter(e4_model, device)),
        ("TENT", "TENT (ICLR 2021, Norm-only, lr=1e-3)", lambda: TENTAdapter(e4_model, device, lr=1e-3)),
        (
            "CoTTA_Full",
            "CoTTA Full (CVPR 2022, a=0.99, p=0.01, AugAvg)",
            lambda: CoTTAAdapter(e4_model, device, lr=1e-4, ema_alpha=0.99, rst_prob=0.01, ap_threshold=0.990, use_aug_avg=True),
        ),
        (
            "CoTTA_Alpha0999",
            "CoTTA Paper-Alpha (a=0.999, p=0.01, AugAvg)",
            lambda: CoTTAAdapter(e4_model, device, lr=1e-4, ema_alpha=0.999, rst_prob=0.01, ap_threshold=0.990, use_aug_avg=True),
        ),
        (
            "CoTTA_NoRestore",
            "Ablation: CoTTA w/o Stochastic Restore (p=0.0)",
            lambda: CoTTAAdapter(e4_model, device, lr=1e-4, ema_alpha=0.99, rst_prob=0.0, ap_threshold=0.990, use_aug_avg=True),
        ),
        (
            "CoTTA_NoAugAvg",
            "Ablation: CoTTA w/o Aug-Averaging (1-view)",
            lambda: CoTTAAdapter(e4_model, device, lr=1e-4, ema_alpha=0.99, rst_prob=0.01, ap_threshold=0.990, use_aug_avg=False),
        ),
        (
            "CoTTA_HighLR",
            "Sensitivity: CoTTA High-LR (lr=5e-4, 5x)",
            lambda: CoTTAAdapter(e4_model, device, lr=5e-4, ema_alpha=0.99, rst_prob=0.01, ap_threshold=0.990, use_aug_avg=True),
        ),
    ]

    clean_before = eval_camvid_clean(SourceOnlyAdapter(e4_model, device), cam_test)
    print(f"  Baseline Clean CamVid Test 233: mIoU={clean_before['mIoU']:.4f}, mDice={clean_before['mDice']:.4f}")

    summary_rows = []
    timelines: Dict[str, List[float]] = {}
    save_vis_methods = {"Source_Only", "TENT", "CoTTA_Full", "CoTTA_NoRestore"}

    for key, label, factory in configs:
        t0 = time.perf_counter()
        adapter = factory()
        per_domain = {}
        all_ious = []
        aug_used_total = 0

        for c_key, _ in CORRUPTION_SEQUENCE:
            dom_ious, dom_dices, dom_ents = [], [], []
            for idx, (cimg, gt_mask) in enumerate(corrupted_streams[c_key]):
                x = pil_to_norm_tensor(cimg)
                probs_t, diag = adapter.predict_and_adapt(x)
                probs = probs_t[0, 0].cpu().numpy()
                pred_bin = probs >= 0.5
                m = compute_binary_metrics(pred_bin, gt_mask)
                dom_ious.append(m["iou"])
                dom_dices.append(m["dice"])
                dom_ents.append(diag["entropy"])
                all_ious.append(m["iou"])
                aug_used_total += int(diag["aug_used"] > 0.5)

                if key in save_vis_methods and idx == vis_idx:
                    np.save(vis_dir / f"{key}_{c_key}_mask.npy", pred_bin.astype(np.uint8))

            per_domain[c_key] = {
                "mIoU": round(float(np.mean(dom_ious)), 5),
                "mDice": round(float(np.mean(dom_dices)), 5),
                "entropy": round(float(np.mean(dom_ents)), 5),
            }

        clean_after = eval_camvid_clean(adapter, cam_test)
        elapsed_s = time.perf_counter() - t0
        mean_corr_iou = float(np.mean([per_domain[c]["mIoU"] for c, _ in CORRUPTION_SEQUENCE]))
        forgetting_delta = clean_after["mIoU"] - clean_before["mIoU"]

        row = {
            "id": key,
            "label": label,
            "gaussian_noise_mIoU": per_domain["gaussian_noise"]["mIoU"],
            "motion_blur_mIoU": per_domain["motion_blur"]["mIoU"],
            "rain_dark_mIoU": per_domain["rain_dark"]["mIoU"],
            "heavy_fog_mIoU": per_domain["heavy_fog"]["mIoU"],
            "mean_corrupted_mIoU": round(mean_corr_iou, 5),
            "clean_after_mIoU": clean_after["mIoU"],
            "clean_forgetting_delta": round(forgetting_delta, 5),
            "aug_trigger_pct": round(100.0 * aug_used_total / float(len(all_ious)), 2),
            "ms_per_frame": round(1000.0 * elapsed_s / float(len(all_ious)), 2),
            "elapsed_s": round(elapsed_s, 1),
        }
        summary_rows.append(row)
        if key in {"Source_Only", "TENT", "CoTTA_Full", "CoTTA_NoRestore", "CoTTA_NoAugAvg"}:
            timelines[key] = [round(v, 5) for v in all_ious]

        print(
            f"  {key:16s} | Noise={row['gaussian_noise_mIoU']:.4f} Blur={row['motion_blur_mIoU']:.4f} "
            f"Rain={row['rain_dark_mIoU']:.4f} Fog={row['heavy_fog_mIoU']:.4f} | "
            f"Mean={row['mean_corrupted_mIoU']:.4f} | CleanAfter={row['clean_after_mIoU']:.4f} "
            f"({row['clean_forgetting_delta']:+.4f}) | {row['ms_per_frame']:.1f}ms/f"
        )

    return {
        "clean_before": clean_before,
        "summary": summary_rows,
        "timelines": timelines,
    }


def run_exp2_camvid_to_pov(
    e4_model: SegFormerRoad,
    cam_test: CamVidRoadDataset,
    pov_dev: POVRoadDataset,
    pov_val: POVRoadDataset,
    pov_test: POVRoadDataset,
    gt_dir: pathlib.Path,
    device: torch.device,
) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("EXP 2: CamVid -> Mountain-POV-Road-43 Zero-Label Continual TTA (43 frames)")
    print("=" * 78)

    # Chronological list of all 43 POV frames: 30 Dev (frame_001..039) + 13 Test (frame_040..054)
    all_pov = []
    for i in range(len(pov_dev)):
        img_t, _, name = pov_dev[i]
        all_pov.append((img_t, name, False))
    for i in range(len(pov_test)):
        img_t, _, name = pov_test[i]
        all_pov.append((img_t, name, True))

    configs = [
        ("Source_Only", "Z2 Zero-Shot (E4 Frozen)", lambda: SourceOnlyAdapter(e4_model, device)),
        ("TENT", "TENT (ICLR 2021, 0 labels)", lambda: TENTAdapter(e4_model, device, lr=1e-3)),
        (
            "CoTTA_Full",
            "CoTTA Full (CVPR 2022, 0 labels)",
            lambda: CoTTAAdapter(e4_model, device, lr=1e-4, ema_alpha=0.99, rst_prob=0.01, ap_threshold=0.990, use_aug_avg=True),
        ),
        (
            "CoTTA_NoRestore",
            "CoTTA w/o Restore (0 labels)",
            lambda: CoTTAAdapter(e4_model, device, lr=1e-4, ema_alpha=0.99, rst_prob=0.0, ap_threshold=0.990, use_aug_avg=True),
        ),
    ]

    rows = []
    for key, label, factory in configs:
        adapter = factory()
        test_ious, test_dices = [], []
        f038_iou = 0.0
        aug_cnt = 0

        for img_t, name, is_test in all_pov:
            probs_t, diag = adapter.predict_and_adapt(img_t.unsqueeze(0))
            aug_cnt += int(diag["aug_used"] > 0.5)
            probs = probs_t[0, 0].cpu().numpy()

            if is_test or name == "frame_038.png":
                gt_native = np.array(Image.open(gt_dir / name).convert("L")) >= 128
                prob_pil = Image.fromarray((probs * 255.0).astype(np.uint8)).resize(
                    (gt_native.shape[1], gt_native.shape[0]), Image.Resampling.BILINEAR
                )
                m = compute_binary_metrics(np.array(prob_pil) >= 128, gt_native)
                if is_test:
                    test_ious.append(m["iou"])
                    test_dices.append(m["dice"])
                if name == "frame_038.png":
                    f038_iou = m["iou"]

        cam_after = eval_camvid_clean(adapter, cam_test)
        row = {
            "id": key,
            "label": label,
            "pov_test_mIoU": round(float(np.mean(test_ious)), 5),
            "pov_test_std": round(float(np.std(test_ious)), 5),
            "pov_test_mDice": round(float(np.mean(test_dices)), 5),
            "frame_038_IoU": round(float(f038_iou), 5),
            "camvid_after_mIoU": cam_after["mIoU"],
            "aug_trigger_pct": round(100.0 * aug_cnt / float(len(all_pov)), 2),
        }
        rows.append(row)
        print(
            f"  {key:16s} | POV Test13={row['pov_test_mIoU']:.4f} +/- {row['pov_test_std']:.4f} | "
            f"f038={row['frame_038_IoU']:.4f} | CamVid After={row['camvid_after_mIoU']:.4f}"
        )

    return {"summary": rows}


def run_exp3_rain_video(
    a3_model: SegFormerRoad,
    pov_val: POVRoadDataset,
    pov_test: POVRoadDataset,
    cam_test: CamVidRoadDataset,
    gt_dir: pathlib.Path,
    rain_frames_dir: pathlib.Path,
    device: torch.device,
    out_dir: pathlib.Path,
) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print("EXP 3: Real-World Continual Weather Drift (A3 Dry Top-Down -> rain.mov 5 FPS)")
    print("=" * 78)

    frame_paths = sorted(rain_frames_dir.glob("*.png"))
    assert len(frame_paths) > 0, f"No extracted rain frames in {rain_frames_dir}"
    print(f"  Loaded {len(frame_paths)} chronological frames from {rain_frames_dir.name} (0.0s .. {(len(frame_paths)-1)/5.0:.1f}s)")

    # Calibrate ap_threshold strictly on dry POV Val (6 frames) — zero leakage from rain.mov or Test!
    dry_val_confs = []
    a3_src_eval = SourceOnlyAdapter(a3_model, device)
    for i in range(len(pov_val)):
        img_t, _, _ = pov_val[i]
        p = a3_src_eval.predict_eval_only(img_t.unsqueeze(0))
        dry_val_confs.append(binary_confidence(p))
    ap_rain = round(float(np.percentile(dry_val_confs, 10)) - 0.002, 4)
    print(f"  Dry POV Val confidence: mean={np.mean(dry_val_confs):.4f}, p10={np.percentile(dry_val_confs, 10):.4f} -> ap_rain={ap_rain:.4f}")

    dry_before = eval_pov_native(a3_src_eval, pov_test, pov_val, gt_dir)
    cam_before = eval_camvid_clean(a3_src_eval, cam_test)
    print(
        f"  Pre-Rain Dry Baseline (A3): POV Test13={dry_before['pov_test_mIoU']:.4f}, "
        f"f038={dry_before['frame_038_IoU']:.4f}, CamVid={cam_before['mIoU']:.4f}"
    )

    # Preload rain tensors once
    rain_tensors = [pil_to_norm_tensor(Image.open(fp).convert("RGB")) for fp in frame_paths]

    configs = [
        ("A3_Source_Only", "A3 Source-Only (Frozen Dry Model)", lambda: SourceOnlyAdapter(a3_model, device)),
        ("TENT", "TENT (ICLR 2021, Norm-only, lr=1e-3)", lambda: TENTAdapter(a3_model, device, lr=1e-3)),
        (
            "CoTTA_Full",
            "CoTTA Full (CVPR 2022, a=0.99, p=0.01, AugAvg)",
            lambda: CoTTAAdapter(a3_model, device, lr=1e-4, ema_alpha=0.99, rst_prob=0.01, ap_threshold=ap_rain, use_aug_avg=True),
        ),
        (
            "CoTTA_NoRestore",
            "Ablation: CoTTA w/o Restore (p=0.0)",
            lambda: CoTTAAdapter(a3_model, device, lr=1e-4, ema_alpha=0.99, rst_prob=0.0, ap_threshold=ap_rain, use_aug_avg=True),
        ),
    ]

    summary_rows = []
    timelines: Dict[str, List[Dict[str, float]]] = {}
    saved_masks: Dict[str, np.ndarray] = {}
    source_masks_ref: np.ndarray = None

    for key, label, factory in configs:
        t0 = time.perf_counter()
        adapter = factory()
        records = []
        masks_list = []
        prev_mask = None

        for idx, x in enumerate(rain_tensors):
            t_sec = idx / 5.0
            probs_t, diag = adapter.predict_and_adapt(x)
            probs = probs_t[0, 0].cpu().numpy()
            mask = probs >= 0.5
            road_pct = 100.0 * float(mask.mean())
            temp_iou = mask_iou_bool(mask, prev_mask) if prev_mask is not None else 1.0
            prev_mask = mask

            iou_vs_src = 1.0
            if source_masks_ref is not None:
                iou_vs_src = mask_iou_bool(mask, source_masks_ref[idx] > 0)

            records.append(
                {
                    "frame": idx,
                    "time_sec": round(t_sec, 2),
                    "entropy": round(diag["entropy"], 5),
                    "src_conf": round(diag["src_conf"], 5),
                    "aug_used": int(diag["aug_used"] > 0.5),
                    "road_area_pct": round(road_pct, 3),
                    "temporal_iou": round(temp_iou, 5),
                    "iou_vs_source": round(iou_vs_src, 5),
                }
            )
            masks_list.append(mask.astype(np.uint8))

        masks_arr = np.stack(masks_list, axis=0)
        if key == "A3_Source_Only":
            source_masks_ref = masks_arr
        if key in {"A3_Source_Only", "TENT", "CoTTA_Full"}:
            saved_masks[key] = masks_arr

        # Immediately evaluate post-storm retention on Dry POV Test 13, frame_038, CamVid Test 233
        dry_after = eval_pov_native(adapter, pov_test, pov_val, gt_dir)
        cam_after = eval_camvid_clean(adapter, cam_test)
        elapsed_s = time.perf_counter() - t0

        def phase_stat(start_f: int, end_f: int, field: str) -> float:
            vals = [r[field] for r in records[start_f:end_f]]
            return round(float(np.mean(vals)), 5)

        # Phases: Dry (0-10s -> 0:50), Rain Onset+Wiper (10-35s -> 50:175), Heavy Storm (35-60s -> 175:301)
        row = {
            "id": key,
            "label": label,
            "dry_0_10s_entropy": phase_stat(0, 50, "entropy"),
            "rain_10_35s_entropy": phase_stat(50, 175, "entropy"),
            "storm_35_60s_entropy": phase_stat(175, len(records), "entropy"),
            "dry_0_10s_temp_iou": phase_stat(1, 50, "temporal_iou"),
            "rain_10_35s_temp_iou": phase_stat(50, 175, "temporal_iou"),
            "storm_35_60s_temp_iou": phase_stat(175, len(records), "temporal_iou"),
            "overall_temp_iou": phase_stat(1, len(records), "temporal_iou"),
            "dry_0_10s_aug_pct": round(100.0 * phase_stat(0, 50, "aug_used"), 1),
            "rain_10_60s_aug_pct": round(100.0 * phase_stat(50, len(records), "aug_used"), 1),
            "mean_road_pct": round(float(np.mean([r["road_area_pct"] for r in records])), 2),
            "dry_pov_after_mIoU": dry_after["pov_test_mIoU"],
            "dry_pov_delta": round(dry_after["pov_test_mIoU"] - dry_before["pov_test_mIoU"], 5),
            "dry_f038_after_IoU": dry_after["frame_038_IoU"],
            "camvid_after_mIoU": cam_after["mIoU"],
            "camvid_delta": round(cam_after["mIoU"] - cam_before["mIoU"], 5),
            "ms_per_frame": round(1000.0 * elapsed_s / float(len(records)), 2),
        }
        summary_rows.append(row)
        timelines[key] = records

        print(
            f"  {key:16s} | TempIoU(Dry/Rain/Storm)={row['dry_0_10s_temp_iou']:.3f}/{row['rain_10_35s_temp_iou']:.3f}/{row['storm_35_60s_temp_iou']:.3f} | "
            f"Ent(Storm)={row['storm_35_60s_entropy']:.4f} | Aug(Dry/Rain)={row['dry_0_10s_aug_pct']:.0f}%/{row['rain_10_60s_aug_pct']:.0f}% | "
            f"DryPOV After={row['dry_pov_after_mIoU']:.4f} ({row['dry_pov_delta']:+.4f}) | CamVid={row['camvid_after_mIoU']:.4f}"
        )

    np.savez_compressed(out_dir / "rain_masks.npz", **saved_masks)
    return {
        "ap_rain_calibrated": ap_rain,
        "dry_before": dry_before,
        "camvid_before": cam_before,
        "summary": summary_rows,
        "timelines": timelines,
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Lab 5 Reproducibility Suite | Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    out_dir = LAB5_ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    mit_local = str(LAB3_ROOT / "checkpoints" / "mit-b0-local")
    camvid_root = LAB3_ROOT / "data" / "camvid_repo" / "CamVid"
    gt_dir = PROJECT_ROOT / "masks_gt"
    rain_frames_dir = out_dir / "rain_frames_5fps"

    # Load datasets once
    cam_test = CamVidRoadDataset(camvid_root, split="test")
    pov_dev = POVRoadDataset(PROJECT_ROOT, split="dev_all")
    pov_val = POVRoadDataset(PROJECT_ROOT, split="val")
    pov_test = POVRoadDataset(PROJECT_ROOT, split="test")

    # Load Lab 3 checkpoints (read-only)
    e4_model = SegFormerRoad(mit_local).to(device)
    e4_model.load_state_dict(torch.load(LAB3_ROOT / "checkpoints" / "e4_segformer_camvid.pt", map_location=device))
    e4_model.eval()

    a3_model = SegFormerRoad(mit_local).to(device)
    a3_model.load_state_dict(torch.load(LAB3_ROOT / "checkpoints" / "a3_segformer_pov_full.pt", map_location=device))
    a3_model.eval()

    t_all = time.perf_counter()
    exp1 = run_exp1_camvid_c(e4_model, cam_test, device, out_dir)
    exp2 = run_exp2_camvid_to_pov(e4_model, cam_test, pov_dev, pov_val, pov_test, gt_dir, device)
    exp3 = run_exp3_rain_video(a3_model, pov_val, pov_test, cam_test, gt_dir, rain_frames_dir, device, out_dir)

    results = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "paper": "Wang et al., Continual Test-Time Domain Adaptation (CoTTA), CVPR 2022, arXiv:2203.13591",
        "baseline_tta": "Wang et al., Tent: Fully Test-Time Adaptation by Entropy Minimization, ICLR 2021",
        "backbone": "SegFormer-B0 (3.71M params, MiT-B0 + MLP Decode Head)",
        "exp1_camvid_c": exp1,
        "exp2_camvid_to_pov": exp2,
        "exp3_rain_video": exp3,
        "total_runtime_s": round(time.perf_counter() - t_all, 1),
    }

    with open(out_dir / "lab5_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Export clean flat CSVs for tables
    with open(out_dir / "exp1_camvid_c_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exp1["summary"][0].keys()))
        w.writeheader()
        w.writerows(exp1["summary"])

    with open(out_dir / "exp2_camvid_to_pov_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exp2["summary"][0].keys()))
        w.writeheader()
        w.writerows(exp2["summary"])

    with open(out_dir / "exp3_rain_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exp3["summary"][0].keys()))
        w.writeheader()
        w.writerows(exp3["summary"])

    print(f"\nALL 3 EXPERIMENTS COMPLETE in {results['total_runtime_s']}s! Saved to {out_dir}")


if __name__ == "__main__":
    main()
