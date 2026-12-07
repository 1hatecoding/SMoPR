"""Render a Full HD (1920x1080) @ 30 FPS side-by-side optimization showcase MP4 over the
Held-out Test segment (t = 97.0s -> 134.15s, 1,114 frames) with REAL per-frame & rolling-window
CPU inference latency telemetry!

Layout (1920x1080 = 3 vertical full-cabin 640x852 panels + 68px top header + 160px bottom HUD):
  Left:   ORIGINAL RAW POV (+ manual red GT flash on the 13 Test frames + FP32 vs INT8 agreement)
  Center: BASELINE  — PyTorch FP32 SegFormer-B0 (14.25 MB, CPU, 8 threads) + live rolling ms/f
  Right:  OPTIMIZED — ONNX INT8 Static Mixed48  ( 4.20 MB, 3.4x compressed, CPU, 8 threads) + live ms/f

Output: lab4_optimization/output/demo_lab4_fp32_vs_int8_fullhd_30fps.mp4
"""

import argparse
from collections import deque
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import onnxruntime as ort

LAB4_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT_ROOT = LAB4_ROOT.parent
LAB3_ROOT = PROJECT_ROOT / "lab3_neural_cv"
sys.path.insert(0, str(LAB3_ROOT / "src"))

from datasets import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from models import SegFormerRoad  # noqa: E402


def load_font(size: int, bold: bool = True):
    cands = (
        ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/consolab.ttf")
        if bold
        else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf")
    )
    for c in cands:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    return ImageFont.load_default()


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-sec", type=float, default=97.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--crf", type=int, default=25)
    parser.add_argument("--window", type=int, default=15, help="Rolling window size in frames for avg ms")
    args = parser.parse_args()

    t_all = time.perf_counter()
    video_path = PROJECT_ROOT / "raw_video" / "video-25070_singular_display.mov"
    out_mp4 = LAB4_ROOT / "output" / "demo_lab4_fp32_vs_int8_fullhd_30fps.mp4"
    int8_onnx = LAB4_ROOT / "models" / "o4d_int8_static_minmax_mixed48.onnx"
    ckpt_dir = LAB3_ROOT / "checkpoints"
    base_ckpt = ckpt_dir / "a3_segformer_pov_full.pt"

    assert video_path.exists(), f"Missing video: {video_path}"
    assert int8_onnx.exists(), f"Missing quantized ONNX model: {int8_onnx}"

    # Match exact CPU thread budget for apples-to-apples real-time CPU latency comparison
    threads = min(8, os.cpu_count() or 8)
    torch.set_num_threads(threads)

    # Load Baseline PyTorch FP32 on CPU
    mit_b0_src = str(ckpt_dir / "mit-b0-local") if (ckpt_dir / "mit-b0-local").exists() else "nvidia/mit-b0"
    model_fp32 = SegFormerRoad(mit_b0_src)
    model_fp32.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True))
    model_fp32.eval()

    # Load Optimized 4.20 MB ONNX INT8 Static (Mixed48) on CPU ORT
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    ort_int8 = ort.InferenceSession(str(int8_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_inp = ort_int8.get_inputs()[0].name

    # Warm-up both runtimes cleanly (10 iterations each)
    print(f"[Warm-up] Warming up PyTorch FP32 & ONNX INT8 Static (4.20 MB) on CPU ({threads} threads)...", flush=True)
    dummy = np.zeros((1, 3, 256, 512), dtype=np.float32)
    dummy_t = torch.from_numpy(dummy)
    with torch.no_grad():
        for _ in range(10):
            _ = model_fp32(dummy_t)
            _ = ort_int8.run(None, {ort_inp: dummy})

    # Geometry (exact 0.4x of 1600x2128 -> 640x852, windshield ROI = exact 512x256!)
    PW, PH = 640, 852
    RX0, RY0, RW, RH = 120, 224, 512, 256
    HDR_H, FTR_H = 68, 160
    OUT_W, OUT_H = 1920, 1080
    FRAME_BYTES = PW * PH * 3
    INSET_W, INSET_H = 256, 128

    # Load per-frame IoUs from Lab 4 benchmark JSON + 13 manual GT masks
    bench = json.loads((LAB4_ROOT / "output" / "benchmark_results.json").read_text(encoding="utf-8"))["models"]
    pf_fp32 = bench["B0_PyTorch_FP32_CPU"]["pov_per_frame"]
    pf_int8 = bench["O4d_INT8_Static_MinMax_Mixed48"]["pov_per_frame"]

    gt_refs = []
    for fp in sorted((PROJECT_ROOT / "frames").glob("*.png")):
        if int(fp.stem.split("_")[-1]) >= 40:
            thumb = np.array(Image.open(fp).convert("RGB").resize((32, 16), Image.Resampling.BILINEAR), dtype=np.float32)
            gt_m = np.array(
                Image.open(PROJECT_ROOT / "masks_gt" / fp.name).convert("L").resize((RW, RH), Image.Resampling.NEAREST)
            ) >= 128
            gt_refs.append({
                "name": fp.name,
                "thumb": thumb,
                "mask": gt_m,
                "fp32_iou": pf_fp32.get(fp.name, {}).get("iou", 0.0),
                "int8_iou": pf_int8.get(fp.name, {}).get("iou", 0.0),
                "best_diff": 1e9,
                "best_idx": -1,
            })

    # Pass 1 (fast ~2s): locate exact 1/30s frame indices of the 13 labeled Test checkpoints
    print("[1/2] Locating exact 13 Test GT checkpoints in video...", flush=True)
    p_scan = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-ss", str(args.start_sec), "-i", str(video_path),
            "-vf", f"fps={args.fps},crop=1280:640:300:560,scale=32:16",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
    )
    n_frames = 0
    while True:
        buf = p_scan.stdout.read(32 * 16 * 3)
        if len(buf) != 32 * 16 * 3:
            break
        th = np.frombuffer(buf, dtype=np.uint8).reshape(16, 32, 3).astype(np.float32)
        for ref in gt_refs:
            d = float(np.abs(th - ref["thumb"]).mean())
            if d < ref["best_diff"]:
                ref["best_diff"] = d
                ref["best_idx"] = n_frames
        n_frames += 1
    p_scan.stdout.close()
    p_scan.wait()

    active_gt = {}
    for ref in gt_refs:
        if ref["best_idx"] >= 0 and ref["best_diff"] < 18.0:
            for k in range(max(0, ref["best_idx"] - 7), min(n_frames, ref["best_idx"] + 8)):
                if k not in active_gt or abs(k - ref["best_idx"]) < abs(k - active_gt[k]["best_idx"]):
                    active_gt[k] = ref
    print(f"  Total Test frames: {n_frames} ({n_frames / args.fps:.2f}s). Matched {len(gt_refs)} GT checkpoints.", flush=True)

    # Pass 2: Stream all frames, measure LIVE CPU inference time per frame for FP32 & INT8, encode MP4!
    print(f"[2/2] Running LIVE CPU inference & rendering 1920x1080 @ {args.fps} FPS -> {out_mp4}...", flush=True)
    font_hdr = load_font(22, bold=True)
    font_sub = load_font(15, bold=False)
    font_hud = load_font(17, bold=True)
    font_sm = load_font(14, bold=False)

    mean_np = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std_np = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)

    c_gt = np.array([239.0, 68.0, 68.0], dtype=np.float32)     # Red for GT
    c_fp32 = np.array([16.0, 215.0, 115.0], dtype=np.float32)  # Emerald for FP32 Baseline
    c_int8 = np.array([245.0, 158.0, 11.0], dtype=np.float32)  # Amber/Gold for 3.4x INT8 Static

    dec_full = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-ss", str(args.start_sec), "-i", str(video_path),
            "-vf", f"fps={args.fps},scale={PW}:{PH}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(args.fps), "-i", "-",
            "-ss", str(args.start_sec), "-i", str(video_path),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    win_fp32 = deque(maxlen=args.window)
    win_int8 = deque(maxlen=args.window)
    all_fp32_ms, all_int8_ms, all_agree = [], [], []

    frame_idx = 0
    with torch.no_grad():
        while True:
            raw_full = dec_full.stdout.read(FRAME_BYTES)
            if len(raw_full) != FRAME_BYTES:
                break

            full = np.frombuffer(raw_full, dtype=np.uint8).reshape(PH, PW, 3)
            roi_u8 = full[RY0 : RY0 + RH, RX0 : RX0 + RW]
            roi_f = roi_u8.astype(np.float32)

            # Prepare exact [1, 3, 256, 512] ImageNet-normalized tensor
            x_np = np.transpose(roi_f / 255.0, (2, 0, 1))[None, ...]
            x_np = ((x_np - mean_np) / std_np).astype(np.float32)
            x_t = torch.from_numpy(x_np)

            # Measure REAL CPU latency for PyTorch FP32 (14.25 MB)
            t0 = time.perf_counter()
            logits_fp32 = model_fp32(x_t)[0, 0].numpy()
            ms_fp32 = (time.perf_counter() - t0) * 1000.0

            # Measure REAL CPU latency for ONNX INT8 Static Mixed48 (4.20 MB, 3.4x compressed)
            t1 = time.perf_counter()
            logits_int8 = ort_int8.run(None, {ort_inp: x_np})[0][0, 0]
            ms_int8 = (time.perf_counter() - t1) * 1000.0

            win_fp32.append(ms_fp32)
            win_int8.append(ms_int8)
            all_fp32_ms.append(ms_fp32)
            all_int8_ms.append(ms_int8)

            avg_fp32 = float(np.mean(win_fp32))
            avg_int8 = float(np.mean(win_int8))
            speedup = avg_fp32 / max(1e-6, avg_int8)

            m_fp32 = sigmoid_np(logits_fp32) >= 0.5
            m_int8 = sigmoid_np(logits_int8) >= 0.5

            # Live mask agreement IoU between FP32 and 3.4x INT8!
            inter = float(np.logical_and(m_fp32, m_int8).sum())
            union = float(np.logical_or(m_fp32, m_int8).sum())
            agree_iou = (inter / union) if union > 0 else 1.0
            all_agree.append(agree_iou)

            p_left = full.copy()
            p_mid = full.copy()
            p_right = full.copy()

            gt_ref = active_gt.get(frame_idx, None)
            roi_left = roi_f.copy()
            if gt_ref is not None:
                gm = gt_ref["mask"]
                roi_left[gm] = 0.52 * roi_left[gm] + 0.48 * c_gt
                p_left[RY0 : RY0 + RH, RX0 : RX0 + RW] = roi_left.astype(np.uint8)

            roi_mid = roi_f.copy()
            roi_mid[m_fp32] = 0.54 * roi_mid[m_fp32] + 0.46 * c_fp32
            p_mid[RY0 : RY0 + RH, RX0 : RX0 + RW] = roi_mid.astype(np.uint8)

            roi_right = roi_f.copy()
            roi_right[m_int8] = 0.54 * roi_right[m_int8] + 0.46 * c_int8
            p_right[RY0 : RY0 + RH, RX0 : RX0 + RW] = roi_right.astype(np.uint8)

            for pnl, col in (
                (p_left, (239, 68, 68) if gt_ref is not None else (203, 213, 225)),
                (p_mid, (52, 211, 153)),
                (p_right, (251, 191, 36)),
            ):
                pnl[RY0 : RY0 + 2, RX0 : RX0 + RW] = col
                pnl[RY0 + RH - 2 : RY0 + RH, RX0 : RX0 + RW] = col
                pnl[RY0 : RY0 + RH, RX0 : RX0 + 2] = col
                pnl[RY0 : RY0 + RH, RX0 + RW - 2 : RX0 + RW] = col

            canvas = np.empty((OUT_H, OUT_W, 3), dtype=np.uint8)
            canvas[:HDR_H, :] = (15, 23, 42)
            canvas[HDR_H : HDR_H + PH, 0:PW] = p_left
            canvas[HDR_H : HDR_H + PH, PW : 2 * PW] = p_mid
            canvas[HDR_H : HDR_H + PH, 2 * PW : 3 * PW] = p_right
            canvas[HDR_H + PH :, :] = (15, 23, 42)

            by0 = HDR_H + PH + 16
            canvas[by0 : by0 + INSET_H, PW - INSET_W - 14 : PW - 14] = roi_left[::2, ::2].astype(np.uint8)
            canvas[by0 : by0 + INSET_H, 2 * PW - INSET_W - 14 : 2 * PW - 14] = roi_mid[::2, ::2].astype(np.uint8)
            canvas[by0 : by0 + INSET_H, 3 * PW - INSET_W - 14 : 3 * PW - 14] = roi_right[::2, ::2].astype(np.uint8)

            canvas[:, PW - 1 : PW + 1] = (148, 163, 184)
            canvas[:, 2 * PW - 1 : 2 * PW + 1] = (148, 163, 184)
            canvas[HDR_H - 2 : HDR_H, :] = (51, 65, 85)
            canvas[HDR_H + PH : HDR_H + PH + 2, :] = (51, 65, 85)

            pil_out = Image.fromarray(canvas)
            draw = ImageDraw.Draw(pil_out)

            t_sec = args.start_sec + frame_idx / args.fps
            mm = int(t_sec // 60)
            ss = t_sec - mm * 60

            # Top Headers
            draw.text((16, 10), "ORIGINAL RAW POV  (+ Test GT Flash)", fill=(248, 250, 252), font=font_hdr)
            draw.text((16, 39), f"Lab 4 Optimization Demo | CPU {threads}T Live Timing | t = {mm:02d}:{ss:05.2f}", fill=(148, 163, 184), font=font_sub)

            draw.text((PW + 16, 10), "BASELINE: PyTorch FP32 (14.25 MB)", fill=(110, 231, 183), font=font_hdr)
            draw.text((PW + 16, 39), "SegFormer-B0 (3.71M) | Test13 = 0.9019 | CamVid = 0.7424", fill=(148, 163, 184), font=font_sub)

            draw.text((2 * PW + 16, 10), "OPTIMIZED: ONNX INT8 Static (4.20 MB)", fill=(252, 211, 77), font=font_hdr)
            draw.text((2 * PW + 16, 39), "3.40x Smaller (Mixed48 PTQ) | Test13 = 0.8911 | CamVid = 0.7591", fill=(148, 163, 184), font=font_sub)

            fy = HDR_H + PH + 16
            # Left Bottom HUD: GT checkpoint OR live FP32-vs-INT8 mask agreement + speedup!
            if gt_ref is not None:
                draw.rectangle([14, fy, 354, fy + 126], fill=(69, 10, 10), outline=(239, 68, 68), width=2)
                draw.text((26, fy + 8), f"GT CHECKPOINT: {gt_ref['name']}", fill=(254, 202, 202), font=font_hud)
                draw.text((26, fy + 38), f"FP32 Baseline (14.25 MB): {gt_ref['fp32_iou']:.4f}", fill=(110, 231, 183), font=font_hud)
                draw.text((26, fy + 66), f"INT8 Static  ( 4.20 MB): {gt_ref['int8_iou']:.4f}", fill=(252, 211, 77), font=font_hud)
                delta = gt_ref["int8_iou"] - gt_ref["fp32_iou"]
                draw.text((26, fy + 96), f"Quant Delta: {delta:+.4f} IoU | 3.40x smaller", fill=(254, 240, 138), font=font_sm)
            else:
                draw.text((18, fy + 6), f"FP32 vs INT8 Agreement: {agree_iou * 100:5.1f}%", fill=(248, 250, 252), font=font_hud)
                draw.text((18, fy + 36), f"Live CPU Speedup ({args.window}f avg): {speedup:.2f}x", fill=(252, 211, 77), font=font_hud)
                draw.text((18, fy + 68), "Model size cut: 14.25 MB -> 4.20 MB (-70.5%)", fill=(148, 163, 184), font=font_sm)
                draw.text((18, fy + 92), f"Frame #{frame_idx + 1:04d} / {n_frames:04d} | ROI Zoom ->", fill=(100, 116, 139), font=font_sm)

            # Center Bottom HUD: PyTorch FP32 LIVE latency bar
            cx = PW + 18
            fps_fp32 = 1000.0 / max(1e-6, avg_fp32)
            draw.text((cx, fy + 4), f"Roll-{args.window}f Avg: {avg_fp32:5.1f} ms  ({fps_fp32:4.1f} FPS)", fill=(110, 231, 183), font=font_hud)
            draw.text((cx, fy + 30), f"This frame: {ms_fp32:5.1f} ms  |  Size: 14.25 MB", fill=(148, 163, 184), font=font_sm)
            draw.rectangle([cx, fy + 56, cx + 326, fy + 76], fill=(30, 41, 59), outline=(71, 85, 105))
            bw1 = int(min(1.0, avg_fp32 / 160.0) * 322)
            if bw1 > 0:
                draw.rectangle([cx + 2, fy + 58, cx + 2 + bw1, fy + 74], fill=(16, 185, 129))
            draw.text((cx, fy + 86), "Bar scale: 0 .. 160 ms (lower = faster)", fill=(100, 116, 139), font=font_sm)
            draw.text((cx, fy + 106), "Unoptimized PyTorch eager CPU FP32", fill=(148, 163, 184), font=font_sm)

            # Right Bottom HUD: ONNX INT8 Static LIVE latency bar
            rx = 2 * PW + 18
            fps_int8 = 1000.0 / max(1e-6, avg_int8)
            draw.text((rx, fy + 4), f"Roll-{args.window}f Avg: {avg_int8:5.1f} ms  ({fps_int8:4.1f} FPS)", fill=(252, 211, 77), font=font_hud)
            draw.text((rx, fy + 30), f"This frame: {ms_int8:5.1f} ms  |  Size:  4.20 MB", fill=(148, 163, 184), font=font_sm)
            draw.rectangle([rx, fy + 56, rx + 326, fy + 76], fill=(30, 41, 59), outline=(71, 85, 105))
            bw2 = int(min(1.0, avg_int8 / 160.0) * 322)
            if bw2 > 0:
                draw.rectangle([rx + 2, fy + 58, rx + 2 + bw2, fy + 74], fill=(245, 158, 11))
            draw.text((rx, fy + 86), f"Speedup vs Baseline: {speedup:.2f}x faster on CPU!", fill=(254, 240, 138), font=font_sm)
            draw.text((rx, fy + 106), "ONNX Runtime QDQ INT8 (3.40x smaller)", fill=(148, 163, 184), font=font_sm)

            enc.stdin.write(np.asarray(pil_out).tobytes())
            frame_idx += 1
            if frame_idx % 200 == 0:
                print(
                    f"  Rendered {frame_idx}/{n_frames} | live avg FP32={avg_fp32:.1f}ms vs INT8={avg_int8:.1f}ms "
                    f"({speedup:.2f}x) | mask agree={agree_iou*100:.1f}%",
                    flush=True,
                )

    dec_full.stdout.close()
    dec_full.wait()
    enc.stdin.close()
    enc.wait()

    elapsed = time.perf_counter() - t_all
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(
        f"DONE! Rendered {frame_idx} frames ({frame_idx / args.fps:.2f}s @ {args.fps} FPS, 1920x1080) "
        f"in {elapsed:.1f}s -> {out_mp4} ({size_mb:.2f} MB)\n"
        f"  Full-clip CPU P50: FP32={np.percentile(all_fp32_ms, 50):.2f} ms vs INT8={np.percentile(all_int8_ms, 50):.2f} ms "
        f"({np.percentile(all_fp32_ms, 50) / np.percentile(all_int8_ms, 50):.2f}x) | Mean mask IoU agreement={np.mean(all_agree)*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
