"""Lab 4 (Option B — Post-Training Optimization & Hardware Acceleration):
Baseline: SegFormer-B0 (A3 from Lab 3, 3.71M params, 0.9019 POV Test13 / 0.7425 CamVid Test233)

Pipeline (ZERO retraining — pure PTQ & Runtime Optimization):
  1. PyTorch FP32 Baseline (CPU & RTX 3060 GPU)
  2. PyTorch FP16 Tensor-Core Acceleration (RTX 3060 GPU)
  3. ONNX Runtime FP32 (Graph Optimization: ORT_ENABLE_ALL, Conv/BN/GELU fusion)
  4. ONNX Runtime FP16 (2x compressed weights)
  5. ONNX Runtime INT8 Dynamic Quantization (QUInt8 weights on MatMul/Gemm)
  6. ONNX Runtime INT8 Static PTQ Calibration Study (QDQ, per-channel Conv+MatMul+Gemm):
       - CalibrationMethod.MinMax      on POV Train (24 frames)
       - CalibrationMethod.Entropy     on POV Train (24 frames)
       - CalibrationMethod.Percentile  on POV Train (24 frames, 99.99% clipping)
       - CalibrationMethod.MinMax      on Mixed POV24 + CamVid24 (48 frames — domain calibration test!)
  7. CPU Intra-Op Threading Sweep (1, 2, 4, 8 threads) on ONNX FP32 vs INT8

Rigorous benchmarking with explicit warm-up runs and P50 / P95 / P99 Latency (ms) + FPS.
Evaluates BOTH POV Held-out Test (13 frames, native 640x320) + frame_038 AND CamVid Test (233 frames).
"""

import csv
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_dynamic,
    quantize_static,
)

# Import Lab 3 datasets & SegFormer model cleanly without duplicating code
LAB4_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT_ROOT = LAB4_ROOT.parent
LAB3_ROOT = PROJECT_ROOT / "lab3_neural_cv"
sys.path.insert(0, str(LAB3_ROOT / "src"))

from datasets import CamVidRoadDataset, DEFAULT_SIZE, POVRoadDataset  # noqa: E402
from models import SegFormerRoad, count_parameters  # noqa: E402
from train_eval import compute_binary_metrics  # noqa: E402


class SegFormerONNXWrapper(nn.Module):
    """Static-shape wrapper returning [B, 1, 256, 512] road logits for clean ONNX export."""

    def __init__(self, segformer_road: SegFormerRoad):
        super().__init__()
        self.model = segformer_road

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model.net(pixel_values=x).logits
        return torch.nn.functional.interpolate(out, size=(256, 512), mode="bilinear", align_corners=False)


class SegFormerFP16Wrapper(nn.Module):
    """FP16 compute wrapper with FP32 I/O boundary casts for portable ONNX FP16 storage."""

    def __init__(self, segformer_road_half: SegFormerRoad):
        super().__init__()
        self.model = segformer_road_half

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xh = x.half()
        out = self.model.net(pixel_values=xh).logits
        out = torch.nn.functional.interpolate(out.float(), size=(256, 512), mode="bilinear", align_corners=False)
        return out


class ImageCalibrationReader(CalibrationDataReader):
    """Feeds strictly non-Test calibration images (POV Train / CamVid Train) to ORT Static PTQ."""

    def __init__(self, input_name: str, tensors_np: List[np.ndarray]):
        self.input_name = input_name
        self.data = tensors_np
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.data):
            return None
        batch = {self.input_name: self.data[self.idx]}
        self.idx += 1
        return batch

    def rewind(self):
        self.idx = 0


def make_ort_session(onnx_path: pathlib.Path, intra_threads: int = 8) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def benchmark_latency(
    run_fn: Callable[[], None],
    warmup: int,
    runs: int,
    sync_cuda: bool = False,
) -> Dict[str, float]:
    # Mandatory warm-up runs to stabilize caches / CUDA kernels / JIT
    for _ in range(warmup):
        run_fn()
    if sync_cuda:
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(runs):
        if sync_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_fn()
        if sync_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))
    return {
        "P50_ms": round(p50, 3),
        "P95_ms": round(p95, 3),
        "P99_ms": round(p99, 3),
        "mean_ms": round(mean_ms, 3),
        "FPS": round(1000.0 / max(1e-6, p50), 2),
    }


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def evaluate_predictor(
    predict_logits_fn: Callable[[np.ndarray], np.ndarray],
    pov_test: POVRoadDataset,
    pov_val: POVRoadDataset,
    cam_test: CamVidRoadDataset,
    gt_dir: pathlib.Path,
    save_vis_tag: str = None,
    vis_out_dir: pathlib.Path = None,
) -> Dict[str, object]:
    """Evaluates any backend (PyTorch or ORT) identically on POV Test13, frame_038, and CamVid Test233."""
    # 1. POV Test 13 (native 640x320 apples-to-apples with Lab 1 & Lab 3)
    pov_ious, pov_dices, pov_precs, pov_recs = [], [], [], []
    pov_pf = {}
    for i in range(len(pov_test)):
        img_t, _, name = pov_test[i]
        inp = img_t.unsqueeze(0).numpy().astype(np.float32)
        logits = predict_logits_fn(inp)[0, 0]
        probs = sigmoid_np(logits)
        gt_native = np.array(Image.open(gt_dir / name).convert("L")) >= 128
        prob_pil = Image.fromarray((probs * 255.0).astype(np.uint8)).resize(
            (gt_native.shape[1], gt_native.shape[0]), Image.Resampling.BILINEAR
        )
        pred_bin = np.array(prob_pil) >= 128
        m = compute_binary_metrics(pred_bin, gt_native)
        pov_pf[name] = {k: round(v, 5) for k, v in m.items()}
        pov_ious.append(m["iou"])
        pov_dices.append(m["dice"])
        pov_precs.append(m["precision"])
        pov_recs.append(m["recall"])

        if save_vis_tag and vis_out_dir and name == "frame_049.png":
            vis_out_dir.mkdir(parents=True, exist_ok=True)
            np.save(vis_out_dir / f"{save_vis_tag}_frame_049.npy", pred_bin.astype(np.uint8))

    # 2. Iconic Lab 1 failure frame_038.png (in POV Val)
    f038_iou = 0.0
    for i in range(len(pov_val)):
        img_t, _, name = pov_val[i]
        if name == "frame_038.png":
            inp = img_t.unsqueeze(0).numpy().astype(np.float32)
            probs = sigmoid_np(predict_logits_fn(inp)[0, 0])
            gt_native = np.array(Image.open(gt_dir / name).convert("L")) >= 128
            prob_pil = Image.fromarray((probs * 255.0).astype(np.uint8)).resize(
                (gt_native.shape[1], gt_native.shape[0]), Image.Resampling.BILINEAR
            )
            pred_bin = np.array(prob_pil) >= 128
            f038_iou = compute_binary_metrics(pred_bin, gt_native)["iou"]
            if save_vis_tag and vis_out_dir:
                vis_out_dir.mkdir(parents=True, exist_ok=True)
                np.save(vis_out_dir / f"{save_vis_tag}_frame_038.npy", pred_bin.astype(np.uint8))
            break

    # 3. CamVid Test 233 (cross-domain road semantics retention check!)
    cam_ious, cam_dices = [], []
    cam_rep_iou = 0.0
    for i in range(len(cam_test)):
        img_t, mask_t, name = cam_test[i]
        inp = img_t.unsqueeze(0).numpy().astype(np.float32)
        probs = sigmoid_np(predict_logits_fn(inp)[0, 0])
        pred_bin = probs >= 0.5
        gt_bin = mask_t[0].numpy() >= 0.5
        m = compute_binary_metrics(pred_bin, gt_bin)
        cam_ious.append(m["iou"])
        cam_dices.append(m["dice"])
        if name == "Seq05VD_f01560.png":
            cam_rep_iou = m["iou"]
            if save_vis_tag and vis_out_dir:
                vis_out_dir.mkdir(parents=True, exist_ok=True)
                np.save(vis_out_dir / f"{save_vis_tag}_camvid_rep.npy", pred_bin.astype(np.uint8))

    return {
        "POV_mIoU": round(float(np.mean(pov_ious)), 5),
        "POV_std": round(float(np.std(pov_ious)), 5),
        "POV_mDice": round(float(np.mean(pov_dices)), 5),
        "POV_Prec": round(float(np.mean(pov_precs)), 5),
        "POV_Rec": round(float(np.mean(pov_recs)), 5),
        "frame_038_IoU": round(float(f038_iou), 5),
        "CamVid_mIoU": round(float(np.mean(cam_ious)), 5),
        "CamVid_mDice": round(float(np.mean(cam_dices)), 5),
        "CamVid_rep_IoU": round(float(cam_rep_iou), 5),
        "pov_per_frame": pov_pf,
    }


def file_size_mb(path: pathlib.Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 2)


def main():
    models_dir = LAB4_ROOT / "models"
    out_dir = LAB4_ROOT / "output"
    vis_dir = out_dir / "vis_masks"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_cores = os.cpu_count() or 8
    ort_threads = min(8, cpu_cores)
    print(f"GPU: {torch.cuda.get_device_name(0) if device_gpu.type == 'cuda' else 'None'} | CPU logical cores: {cpu_cores} (ORT intra_threads={ort_threads})", flush=True)

    # Load datasets (Augmentation strictly OFF for evaluation & calibration!)
    camvid_root = LAB3_ROOT / "data" / "camvid_repo" / "CamVid"
    gt_dir = PROJECT_ROOT / "masks_gt"
    pov_train = POVRoadDataset(PROJECT_ROOT, "train", augment=False)
    pov_val = POVRoadDataset(PROJECT_ROOT, "val", augment=False)
    pov_test = POVRoadDataset(PROJECT_ROOT, "test", augment=False)
    cam_train = CamVidRoadDataset(camvid_root, "train", augment=False)
    cam_test = CamVidRoadDataset(camvid_root, "test", augment=False)

    # Build strictly non-Test calibration arrays (24 POV Train, and Mixed 24 POV + 24 CamVid Train)
    calib_pov24 = [pov_train[i][0].unsqueeze(0).numpy().astype(np.float32) for i in range(len(pov_train))]
    cam_indices = np.linspace(0, len(cam_train) - 1, 24, dtype=int)
    calib_cam24 = [cam_train[int(idx)][0].unsqueeze(0).numpy().astype(np.float32) for idx in cam_indices]
    calib_mixed48 = calib_pov24 + calib_cam24
    dummy_np = calib_pov24[0].copy()
    print(f"Calibration sets ready: POV24={len(calib_pov24)}, Mixed48={len(calib_mixed48)} | Eval: POV_Test={len(pov_test)}, CamVid_Test={len(cam_test)}", flush=True)

    # Load Baseline Lab 3 Champion: A3 SegFormer-B0 (3.71M params)
    ckpt_dir = LAB3_ROOT / "checkpoints"
    mit_b0_src = str(ckpt_dir / "mit-b0-local") if (ckpt_dir / "mit-b0-local").exists() else "nvidia/mit-b0"
    base_ckpt = ckpt_dir / "a3_segformer_pov_full.pt"

    model_fp32 = SegFormerRoad(mit_b0_src)
    model_fp32.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True))
    model_fp32.eval()
    params_m = round(count_parameters(model_fp32) / 1e6, 2)

    # Save exact FP32 & FP16 PyTorch weight files for honest disk-size comparison
    pt_fp32_path = models_dir / "segformer_a3_fp32.pt"
    pt_fp16_path = models_dir / "segformer_a3_fp16.pt"
    torch.save(model_fp32.state_dict(), pt_fp32_path)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model_fp32.state_dict().items()}, pt_fp16_path)

    # -------------------------------------------------------------------------
    # STEP 1: Export ONNX FP32 & ONNX FP16 + Pre-process for Static Quantization
    # -------------------------------------------------------------------------
    onnx_fp32_path = models_dir / "segformer_a3_fp32.onnx"
    onnx_prep_path = models_dir / "segformer_a3_fp32_prep.onnx"
    onnx_fp16_path = models_dir / "segformer_a3_fp16.onnx"

    print("\n[Export] Exporting SegFormer-B0 (A3) to ONNX FP32 (opset 17)...", flush=True)
    wrapper_fp32 = SegFormerONNXWrapper(model_fp32).eval()
    dummy_t = torch.from_numpy(dummy_np)
    torch.onnx.export(
        wrapper_fp32,
        dummy_t,
        str(onnx_fp32_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_fp32_path))

    # Quantization pre-processing & quantization run in an ASCII temp directory to avoid
    # Windows C++ onnx shape_inference failures on non-ASCII workspace paths (e.g. Cyrillic).
    with tempfile.TemporaryDirectory(prefix="lab4_onnx_") as tmp_dir_str:
        tmp_dir = pathlib.Path(tmp_dir_str)
        tmp_fp32 = tmp_dir / "segformer_a3_fp32.onnx"
        tmp_prep = tmp_dir / "segformer_a3_fp32_prep.onnx"
        shutil.copy2(onnx_fp32_path, tmp_fp32)

        quant_pre_process(str(tmp_fp32), str(tmp_prep), skip_symbolic_shape=False)
        shutil.copy2(tmp_prep, onnx_prep_path)
        print(f"  ONNX FP32 exported: {file_size_mb(onnx_fp32_path)} MB (pre-processed: {file_size_mb(onnx_prep_path)} MB)", flush=True)

        print("[Export] Exporting SegFormer-B0 (A3) to ONNX FP16...", flush=True)
        model_fp16_gpu = SegFormerRoad(mit_b0_src)
        model_fp16_gpu.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True))
        model_fp16_gpu = model_fp16_gpu.half().to(device_gpu).eval()
        wrapper_fp16 = SegFormerFP16Wrapper(model_fp16_gpu).eval()
        torch.onnx.export(
            wrapper_fp16,
            dummy_t.to(device_gpu),
            str(onnx_fp16_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        print(f"  ONNX FP16 exported: {file_size_mb(onnx_fp16_path)} MB", flush=True)

        # ---------------------------------------------------------------------
        # STEP 2: INT8 Post-Training Quantization (Dynamic + 4 Static Calibration Variants)
        # ---------------------------------------------------------------------
        onnx_int8_dyn_path = models_dir / "segformer_a3_int8_dynamic.onnx"
        tmp_dyn = tmp_dir / "segformer_a3_int8_dynamic.onnx"
        print("\n[Quant] Running ONNX INT8 Dynamic Quantization (MatMul/Gemm QUInt8)...", flush=True)
        quantize_dynamic(
            model_input=str(tmp_prep),
            model_output=str(tmp_dyn),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        shutil.copy2(tmp_dyn, onnx_int8_dyn_path)
        print(f"  ONNX INT8 Dynamic: {file_size_mb(onnx_int8_dyn_path)} MB", flush=True)

        # Static PTQ Calibration Study (QDQ format, per-channel Conv/MatMul/Gemm for ViT stability!)
        static_configs = [
            ("O4a_INT8_Static_MinMax_POV24", CalibrationMethod.MinMax, calib_pov24, {}),
            ("O4b_INT8_Static_Entropy_POV24", CalibrationMethod.Entropy, calib_pov24, {}),
            ("O4c_INT8_Static_Percentile_POV24", CalibrationMethod.Percentile, calib_pov24, {"percentile": 99.99}),
            ("O4d_INT8_Static_MinMax_Mixed48", CalibrationMethod.MinMax, calib_mixed48, {}),
        ]
        static_paths = {}
        for name, cmethod, cdata, extra_opts in static_configs:
            out_p = models_dir / f"{name.lower()}.onnx"
            tmp_out = tmp_dir / f"{name.lower()}.onnx"
            print(f"[Quant] Static PTQ ({name}): method={cmethod.name}, calib_n={len(cdata)}...", flush=True)
            reader = ImageCalibrationReader("input", cdata)
            quantize_static(
                model_input=str(tmp_prep),
                model_output=str(tmp_out),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=cmethod,
                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                extra_options=extra_opts,
            )
            shutil.copy2(tmp_out, out_p)
            static_paths[name] = out_p
            print(f"  Saved {out_p.name} ({file_size_mb(out_p)} MB)", flush=True)

    # -------------------------------------------------------------------------
    # STEP 3: Full Accuracy + P50 / P95 / P99 Latency Benchmarking (with Warm-Up!)
    # -------------------------------------------------------------------------
    print("\n=== BENCHMARKING ALL CONFIGURATIONS (Warm-up + P50/P95/P99 + 2-Domain Accuracy) ===", flush=True)
    records = []
    detailed = {}

    def record_variant(
        vid: str,
        label: str,
        backend: str,
        precision: str,
        device_str: str,
        calibration: str,
        size_mb: float,
        lat: Dict[str, float],
        acc: Dict[str, object],
    ):
        row = {
            "id": vid,
            "label": label,
            "backend": backend,
            "precision": precision,
            "device": device_str,
            "calibration": calibration,
            "params_M": params_m,
            "size_MB": size_mb,
            "POV_mIoU": acc["POV_mIoU"],
            "POV_std": acc["POV_std"],
            "POV_mDice": acc["POV_mDice"],
            "frame_038_IoU": acc["frame_038_IoU"],
            "CamVid_mIoU": acc["CamVid_mIoU"],
            "CamVid_rep_IoU": acc["CamVid_rep_IoU"],
            "P50_ms": lat["P50_ms"],
            "P95_ms": lat["P95_ms"],
            "P99_ms": lat["P99_ms"],
            "FPS": lat["FPS"],
        }
        records.append(row)
        detailed[vid] = {**row, "pov_per_frame": acc["pov_per_frame"]}
        print(
            f"  [{vid:32s}] {size_mb:5.2f} MB | POV={acc['POV_mIoU']:.4f} (f38={acc['frame_038_IoU']:.4f}) | "
            f"CamVid={acc['CamVid_mIoU']:.4f} | P50={lat['P50_ms']:6.2f} ms | P95={lat['P95_ms']:6.2f} ms | "
            f"P99={lat['P99_ms']:6.2f} ms | {lat['FPS']:6.1f} FPS",
            flush=True,
        )

    # 3.1 Baseline PyTorch FP32 (CPU)
    torch.set_num_threads(ort_threads)
    model_fp32.cpu().eval()
    dummy_cpu = torch.from_numpy(dummy_np)
    lat_pt_cpu = benchmark_latency(lambda: _no_grad_call(model_fp32, dummy_cpu), warmup=10, runs=40, sync_cuda=False)
    acc_pt_fp32 = evaluate_predictor(
        lambda x: _no_grad_call(model_fp32, torch.from_numpy(x)).numpy(),
        pov_test, pov_val, cam_test, gt_dir,
        save_vis_tag="fp32_baseline", vis_out_dir=vis_dir,
    )
    record_variant(
        "B0_PyTorch_FP32_CPU", "PyTorch FP32 (CPU Baseline)", "PyTorch", "FP32", "CPU",
        "None", file_size_mb(pt_fp32_path), lat_pt_cpu, acc_pt_fp32,
    )

    # 3.2 Baseline PyTorch FP32 (RTX 3060 GPU)
    if device_gpu.type == "cuda":
        model_fp32_gpu = model_fp32.to(device_gpu).eval()
        dummy_gpu = dummy_cpu.to(device_gpu)
        lat_pt_gpu = benchmark_latency(lambda: _no_grad_call(model_fp32_gpu, dummy_gpu), warmup=30, runs=150, sync_cuda=True)
        record_variant(
            "B1_PyTorch_FP32_GPU", "PyTorch FP32 (RTX 3060 GPU)", "PyTorch", "FP32", "GPU",
            "None", file_size_mb(pt_fp32_path), lat_pt_gpu, acc_pt_fp32,
        )

        # 3.3 PyTorch FP16 (RTX 3060 Tensor Cores!)
        dummy_gpu_fp16 = dummy_gpu.half()
        lat_pt_fp16 = benchmark_latency(lambda: _no_grad_call(model_fp16_gpu, dummy_gpu_fp16), warmup=30, runs=150, sync_cuda=True)
        acc_pt_fp16 = evaluate_predictor(
            lambda x: _no_grad_call(model_fp16_gpu, torch.from_numpy(x).to(device_gpu).half()).float().cpu().numpy(),
            pov_test, pov_val, cam_test, gt_dir,
            save_vis_tag="fp16_gpu", vis_out_dir=vis_dir,
        )
        record_variant(
            "B2_PyTorch_FP16_GPU", "PyTorch FP16 (RTX 3060 Tensor Cores)", "PyTorch", "FP16", "GPU",
            "None", file_size_mb(pt_fp16_path), lat_pt_fp16, acc_pt_fp16,
        )
        model_fp32_gpu.cpu()
        model_fp16_gpu.cpu()
        torch.cuda.empty_cache()

    # Helper to benchmark any ONNX model on CPU ORT
    def eval_onnx_cpu(vid: str, label: str, precision: str, calibration: str, path: pathlib.Path, vis_tag: str = None):
        sess = make_ort_session(path, intra_threads=ort_threads)
        inp_name = sess.get_inputs()[0].name
        lat = benchmark_latency(lambda: sess.run(None, {inp_name: dummy_np}), warmup=12, runs=50, sync_cuda=False)
        acc = evaluate_predictor(
            lambda x: sess.run(None, {inp_name: x})[0],
            pov_test, pov_val, cam_test, gt_dir,
            save_vis_tag=vis_tag, vis_out_dir=vis_dir,
        )
        record_variant(vid, label, "ONNX Runtime", precision, "CPU", calibration, file_size_mb(path), lat, acc)
        return lat, acc

    # 3.4 ONNX Runtime FP32 (CPU)
    eval_onnx_cpu("O1_ONNX_FP32_CPU", "ONNX Runtime FP32 (CPU)", "FP32", "None", onnx_fp32_path)

    # 3.5 ONNX Runtime FP16 (CPU — 2x disk compression, honest CPU latency check)
    eval_onnx_cpu("O2_ONNX_FP16_CPU", "ONNX Runtime FP16 (CPU)", "FP16", "None", onnx_fp16_path)

    # 3.6 ONNX Runtime INT8 Dynamic (MatMul/Gemm QUInt8, zero calibration)
    eval_onnx_cpu(
        "O3_ONNX_INT8_Dynamic", "ONNX INT8 Dynamic (MatMul/Gemm)", "INT8-Dyn", "None (Dynamic)",
        onnx_int8_dyn_path, vis_tag="int8_dynamic",
    )

    # 3.7 ONNX Runtime INT8 Static Calibration Study (4 variants!)
    static_labels = {
        "O4a_INT8_Static_MinMax_POV24": ("ONNX INT8 Static (MinMax, POV24)", "MinMax (POV24)"),
        "O4b_INT8_Static_Entropy_POV24": ("ONNX INT8 Static (Entropy, POV24)", "Entropy (POV24)"),
        "O4c_INT8_Static_Percentile_POV24": ("ONNX INT8 Static (Percentile, POV24)", "Percentile 99.99% (POV24)"),
        "O4d_INT8_Static_MinMax_Mixed48": ("ONNX INT8 Static (MinMax, Mixed48)", "MinMax (POV24+CamVid24)"),
    }
    best_static_id = None
    best_static_score = -1.0
    for sid, spath in static_paths.items():
        lbl, cal = static_labels[sid]
        _, acc_s = eval_onnx_cpu(sid, lbl, "INT8-Static", cal, spath, vis_tag=sid.lower())
        # Rank by combined POV + CamVid retention
        sc = acc_s["POV_mIoU"] + 0.5 * acc_s["CamVid_mIoU"]
        if sc > best_static_score:
            best_static_score = sc
            best_static_id = sid

    # -------------------------------------------------------------------------
    # STEP 4: CPU Thread Scaling Study (1 / 2 / 4 / 8 threads: ONNX FP32 vs Best INT8 Static)
    # -------------------------------------------------------------------------
    print("\n=== CPU THREAD SCALING SWEEP (ONNX FP32 vs INT8 Dynamic vs Best INT8 Static) ===", flush=True)
    thread_sweep = {}
    for thr in [1, 2, 4, 8]:
        if thr > cpu_cores:
            continue
        row_t = {}
        for tag, pth in [
            ("ONNX_FP32", onnx_fp32_path),
            ("ONNX_INT8_Dynamic", onnx_int8_dyn_path),
            ("ONNX_INT8_Static_Best", static_paths[best_static_id]),
        ]:
            sess = make_ort_session(pth, intra_threads=thr)
            inp_name = sess.get_inputs()[0].name
            lat = benchmark_latency(lambda: sess.run(None, {inp_name: dummy_np}), warmup=8, runs=30, sync_cuda=False)
            row_t[tag] = lat
        thread_sweep[str(thr)] = row_t
        print(
            f"  threads={thr} | FP32 P50={row_t['ONNX_FP32']['P50_ms']:6.2f} ms | "
            f"INT8-Dyn P50={row_t['ONNX_INT8_Dynamic']['P50_ms']:6.2f} ms | "
            f"INT8-Stat P50={row_t['ONNX_INT8_Static_Best']['P50_ms']:6.2f} ms",
            flush=True,
        )

    # Save CSV & JSON outputs
    csv_path = out_dir / "benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    json_payload = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if device_gpu.type == "cuda" else "None",
            "cpu_logical_cores": cpu_cores,
            "ort_intra_threads": ort_threads,
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
            "torch_version": torch.__version__,
        },
        "best_static_id": best_static_id,
        "models": detailed,
        "thread_sweep": thread_sweep,
    }
    json_path = out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_path} and {json_path}!", flush=True)


@torch.no_grad()
def _no_grad_call(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x)


if __name__ == "__main__":
    main()
