"""Renders a 3-way Full HD (1920x1080) 30 FPS Real-Time & Real-FPS comparison video
across the ENTIRE 60.2s raw_video/rain.mov (1,807 frames):

  Left   : Lab 1 — Pure C++17 M3b (SLIC N_sp=600 + Mahalanobis RAG + Post, CPU, 640x320)
  Center : Lab 4 — O4d ONNX Runtime INT8 Static QDQ (4.20 MB, 3.40x compressed, CPU 8T, 512x256)
  Right  : Lab 5 — CoTTA Full (CVPR 2022, 5 Hz Online Continual Adaptation + EMA Teacher, RTX 3060 GPU)

Every model is genuinely timed frame-by-frame with warm-up runs.
Displays live weather phase badge, real-time 1s (30-frame) rolling latency (ms) & Real FPS,
plus live 1s Temporal Consistency IoU across the Dry -> Sudden Rain -> Wipers -> Heavy Storm drive!
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import onnxruntime as ort
import torch
import torchvision.transforms.functional as TF

LAB5_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT_ROOT = LAB5_ROOT.parent
LAB3_ROOT = PROJECT_ROOT / "lab3_neural_cv"
LAB4_ROOT = PROJECT_ROOT / "lab4_optimization"
sys.path.insert(0, str(LAB3_ROOT / "src"))
sys.path.insert(0, str(LAB5_ROOT / "src"))

from datasets import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from models import SegFormerRoad  # noqa: E402
from tta_methods import CoTTAAdapter  # noqa: E402

RAW_VIDEO = PROJECT_ROOT / "raw_video" / "rain.mov"
OUT_MP4 = LAB5_ROOT / "output" / "demo_3way_lab1_lab4_lab5_rain_30fps.mp4"
M3B_EXE = LAB5_ROOT / "src" / "m3b_rain_timed.exe"
ONNX_INT8 = LAB4_ROOT / "models" / "o4d_int8_static_minmax_mixed48.onnx"
A3_CKPT = LAB3_ROOT / "checkpoints" / "a3_segformer_pov_full.pt"
MIT_LOCAL = str(LAB3_ROOT / "checkpoints" / "mit-b0-local")

IM_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
IM_STD = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def get_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/seguisb.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for p in candidates:
        if pathlib.Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def mask_iou_bool(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return 1.0 if union == 0 else float(inter) / float(union)


def overlay_roi_on_panel(panel: np.ndarray, mask_bool: np.ndarray, roi_box, color, alpha=0.46) -> np.ndarray:
    x0, y0, rw, rh = roi_box
    m_pil = Image.fromarray((mask_bool.astype(np.uint8) * 255)).resize((rw, rh), Image.Resampling.NEAREST)
    m = np.asarray(m_pil) >= 128
    out = panel.copy()
    sub = out[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32)
    c = np.array(color, dtype=np.float32)
    sub[m] = sub[m] * (1.0 - alpha) + c * alpha
    # Crisp white contour on road boundary
    pad = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    edge = m & (~eroded)
    sub[edge] = np.array([255, 255, 255], dtype=np.float32)
    out[y0 : y0 + rh, x0 : x0 + rw] = np.clip(sub, 0, 255).astype(np.uint8)
    # Subtle ROI frame border
    out[y0 : y0 + 2, x0 : x0 + rw] = (230, 230, 230)
    out[y0 + rh - 2 : y0 + rh, x0 : x0 + rw] = (230, 230, 230)
    out[y0 : y0 + rh, x0 : x0 + 2] = (230, 230, 230)
    out[y0 : y0 + rh, x0 + rw - 2 : x0 + rw] = (230, 230, 230)
    return out


def main():
    assert RAW_VIDEO.exists(), f"Missing {RAW_VIDEO}"
    assert M3B_EXE.exists(), f"Missing compiled {M3B_EXE}"
    assert ONNX_INT8.exists(), f"Missing {ONNX_INT8}"
    assert A3_CKPT.exists(), f"Missing {A3_CKPT}"

    t_start = time.perf_counter()

    # Use pure-ASCII temp directory to avoid MinGW/C++ Cyrillic path issues
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="lab5_3way_"))
    try:
        raw_m3b_in = tmp_dir / "rain_640x320.rgb"
        m3b_masks_bin = tmp_dir / "m3b_masks.bin"
        m3b_times_bin = tmp_dir / "m3b_times_ms.bin"

        # ------------------------------------------------------------------
        # Stage 1: Dump exact 640x320 windshield ROI stream & run Lab 1 C++17 M3b
        # ------------------------------------------------------------------
        print("[1/3] Extracting 640x320 ROI frames for Lab 1 Pure C++17 M3b...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(RAW_VIDEO),
                "-vf", "crop=1160:580:140:500,scale=640:320",
                "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_m3b_in),
            ],
            check=True,
        )

        print("[2/3] Running Lab 1 Pure C++17 M3b (sequentially timed per frame on CPU)...")
        # Pass pure-ASCII paths from tmp_dir cleanly
        subprocess.run(
            [str(M3B_EXE), str(raw_m3b_in), str(m3b_masks_bin), str(m3b_times_bin)],
            check=True,
        )
        raw_m3b_in.unlink(missing_ok=True)

        m3b_times = np.fromfile(m3b_times_bin, dtype=np.float64)
        n_total = len(m3b_times)
        m3b_packed_bytes = (640 * 320) // 8
        m3b_packed_all = np.fromfile(m3b_masks_bin, dtype=np.uint8).reshape((n_total, m3b_packed_bytes))
        print(f"      Loaded {n_total} Lab 1 masks | P50={np.median(m3b_times):.2f} ms ({1000.0/np.median(m3b_times):.1f} FPS CPU)")

        # ------------------------------------------------------------------
        # Stage 2: Initialize Lab 4 ONNX INT8 Static (CPU 8T) & Lab 5 CoTTA (GPU)
        # ------------------------------------------------------------------
        print("[3/3] Streaming 1920x1080 @ 30 FPS: Lab 1 C++ vs Lab 4 ONNX INT8 vs Lab 5 CoTTA GPU...")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 8
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Copy ONNX to pure-ASCII tmp to guarantee smooth loading
        onnx_tmp = tmp_dir / "o4d_int8.onnx"
        shutil.copy2(ONNX_INT8, onnx_tmp)
        ort_sess = ort.InferenceSession(str(onnx_tmp), sess_options=opts, providers=["CPUExecutionProvider"])
        ort_in_name = ort_sess.get_inputs()[0].name

        # Warm-up ONNX INT8
        dummy_np = np.zeros((1, 3, 256, 512), dtype=np.float32)
        for _ in range(10):
            ort_sess.run(None, {ort_in_name: dummy_np})

        # Initialize Lab 5 CoTTA Full on RTX 3060 GPU (exact Exp 3 hyperparameters: ap=0.988, a=0.99, p=0.01)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        a3_model = SegFormerRoad(MIT_LOCAL).to(device)
        a3_model.load_state_dict(torch.load(A3_CKPT, map_location=device))
        a3_model.eval()
        cotta = CoTTAAdapter(
            a3_model,
            device,
            lr=1e-4,
            ema_alpha=0.99,
            rst_prob=0.01,
            ap_threshold=0.9880,
            use_aug_avg=True,
            seed=42,
        )
        # Warm-up GPU EMA teacher forward
        dummy_t = torch.zeros((1, 3, 256, 512), device=device)
        with torch.no_grad():
            for _ in range(10):
                _ = cotta.predict_eval_only(dummy_t)
        if device.type == "cuda":
            torch.cuda.synchronize()

        # Portrait panel dimensions: 1408x1872 -> 640x850 (3 panels = 1920px wide)
        pw, ph = 640, 850
        sx, sy = pw / 1408.0, ph / 1872.0
        roi_box = (int(round(140 * sx)), int(round(500 * sy)), int(round(1160 * sx)), int(round(580 * sy)))

        # Two synchronized 30 FPS decoders: full 640x850 portrait + exact 512x256 ROI crop
        dec_full = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-i", str(RAW_VIDEO),
                "-vf", f"scale={pw}:{ph}",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            stdout=subprocess.PIPE,
        )
        dec_roi = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-i", str(RAW_VIDEO),
                "-vf", "crop=1160:580:140:500,scale=512:256",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            stdout=subprocess.PIPE,
        )
        enc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "1920x1080", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
                "-movflags", "+faststart", str(OUT_MP4),
            ],
            stdin=subprocess.PIPE,
        )

        f_title = get_font(25, bold=True)
        f_badge = get_font(20, bold=True)
        f_col = get_font(19, bold=True)
        f_hud_b = get_font(18, bold=True)
        f_hud = get_font(17, bold=False)

        full_bytes = pw * ph * 3
        roi_bytes = 512 * 256 * 3

        l1_ms_hist, l4_ms_hist, l5_ms_hist, l5_infer_hist = [], [], [], []
        l1_tiou_hist, l4_tiou_hist, l5_tiou_hist = [], [], []
        prev_l1, prev_l4, prev_l5 = None, None, None
        last_aug_on = False

        idx = 0
        while idx < n_total:
            raw_f = dec_full.stdout.read(full_bytes)
            raw_r = dec_roi.stdout.read(roi_bytes)
            if len(raw_f) < full_bytes or len(raw_r) < roi_bytes:
                break

            panel_orig = np.frombuffer(raw_f, dtype=np.uint8).reshape((ph, pw, 3))
            roi_rgb = np.frombuffer(raw_r, dtype=np.uint8).reshape((256, 512, 3))

            # --- Lab 1: Unpack pre-timed Pure C++17 M3b mask (640x320) ---
            m1_bool = np.unpackbits(m3b_packed_all[idx], bitorder="little").reshape((320, 640)).astype(bool)
            ms_l1 = float(m3b_times[idx])
            l1_ms_hist.append(ms_l1)

            # Prepare ImageNet-normalized tensor once for Lab 4 & Lab 5
            x_np = (roi_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
            x_np = ((x_np - IM_MEAN) / IM_STD)[None, ...].astype(np.float32)

            # --- Lab 4: ONNX Runtime INT8 Static QDQ (4.20 MB, CPU 8T) ---
            t0 = time.perf_counter()
            logits4 = ort_sess.run(None, {ort_in_name: x_np})[0][0, 0]
            ms_l4 = (time.perf_counter() - t0) * 1000.0
            m4_bool = logits4 >= 0.0  # sigmoid(z) >= 0.5 <=> z >= 0
            l4_ms_hist.append(ms_l4)

            # --- Lab 5: CoTTA Full (5 Hz online adaptation = every 6th frame, EMA Teacher GPU every frame) ---
            x_t = torch.from_numpy(x_np).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if idx % 6 == 0:
                probs5, diag5 = cotta.predict_and_adapt(x_t)
                last_aug_on = bool(diag5["aug_used"] > 0.5)
            else:
                probs5 = cotta.predict_eval_only(x_t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_l5 = (time.perf_counter() - t0) * 1000.0
            m5_bool = (probs5[0, 0].cpu().numpy()) >= 0.5
            l5_ms_hist.append(ms_l5)
            if idx % 6 != 0:
                l5_infer_hist.append(ms_l5)

            # Temporal consistency IoU (downsample 640x320 -> 256x512 or compute at native resolution)
            if prev_l1 is not None:
                l1_tiou_hist.append(mask_iou_bool(m1_bool, prev_l1))
                l4_tiou_hist.append(mask_iou_bool(m4_bool, prev_l4))
                l5_tiou_hist.append(mask_iou_bool(m5_bool, prev_l5))
            prev_l1, prev_l4, prev_l5 = m1_bool, m4_bool, m5_bool

            # Render 3 panels side by side
            p1 = overlay_roi_on_panel(panel_orig, m1_bool, roi_box, color=(56, 189, 248), alpha=0.46)   # Cyan-Blue: Lab 1 C++
            p4 = overlay_roi_on_panel(panel_orig, m4_bool, roi_box, color=(251, 146, 60), alpha=0.46)   # Amber-Orange: Lab 4 INT8
            p5 = overlay_roi_on_panel(panel_orig, m5_bool, roi_box, color=(16, 185, 129), alpha=0.48)   # Emerald-Green: Lab 5 CoTTA

            canvas = np.full((1080, 1920, 3), (15, 23, 42), dtype=np.uint8)
            y_vid = 115
            canvas[y_vid : y_vid + ph, 0:640] = p1
            canvas[y_vid : y_vid + ph, 640:1280] = p4
            canvas[y_vid : y_vid + ph, 1280:1920] = p5
            canvas[y_vid : y_vid + ph, 639:641] = (71, 85, 105)
            canvas[y_vid : y_vid + ph, 1279:1281] = (71, 85, 105)

            img = Image.fromarray(canvas)
            draw = ImageDraw.Draw(img)

            t_sec = idx / 30.0
            if t_sec < 10.0:
                phase_txt, phase_col = f"t={t_sec:04.1f}s | PHASE 1: DRY CLEAR", (16, 185, 129)
            elif t_sec < 35.0:
                phase_txt, phase_col = f"t={t_sec:04.1f}s | PHASE 2: RAIN & WIPERS", (59, 130, 246)
            else:
                phase_txt, phase_col = f"t={t_sec:04.1f}s | PHASE 3: HEAVY STORM GLARE", (139, 92, 246)

            # Top Header Bar
            draw.text(
                (24, 16),
                "SMoPR 3-Way Showdown (30 FPS Real-Time): Lab 1 C++ SLIC vs Lab 4 ONNX INT8 vs Lab 5 CoTTA",
                fill=(248, 250, 252),
                font=f_title,
            )
            draw.rounded_rectangle([1400, 13, 1896, 51], radius=8, fill=phase_col)
            draw.text((1416, 20), phase_txt, fill=(255, 255, 255), font=f_badge)

            # Column Titles
            draw.text((24, 72), "Lab 1: Pure C++17 SLIC + RAG (0 MB ML, CPU)", fill=(125, 211, 252), font=f_col)
            draw.text((664, 72), "Lab 4: SegFormer ONNX INT8 QDQ (4.20 MB, CPU 8T)", fill=(253, 186, 116), font=f_col)
            draw.text((1304, 72), "Lab 5: CoTTA Full CVPR'22 (5Hz Adapt, RTX 3060)", fill=(110, 231, 183), font=f_col)

            # 1-second (30-frame) rolling real latency & FPS + 3s (90-frame) Temporal IoU
            r1_ms = float(np.mean(l1_ms_hist[-30:]))
            r4_ms = float(np.mean(l4_ms_hist[-30:]))
            r5_ms = float(np.mean(l5_ms_hist[-30:]))
            r5_inf = float(np.mean(l5_infer_hist[-30:])) if l5_infer_hist else r5_ms
            r1_fps, r4_fps, r5_fps = 1000.0 / max(0.1, r1_ms), 1000.0 / max(0.1, r4_ms), 1000.0 / max(0.1, r5_ms)
            r5_inf_fps = 1000.0 / max(0.1, r5_inf)

            t1 = float(np.mean(l1_tiou_hist[-90:])) if l1_tiou_hist else 1.0
            t4 = float(np.mean(l4_tiou_hist[-90:])) if l4_tiou_hist else 1.0
            t5 = float(np.mean(l5_tiou_hist[-90:])) if l5_tiou_hist else 1.0

            # Strictly aligned 3-column Bottom Telemetry HUD (0..640 | 640..1280 | 1280..1920)
            draw.text((24, 988), f"Real Speed: {r1_ms:5.1f} ms/f  |  {r1_fps:4.1f} FPS (CPU 1T)", fill=(125, 211, 252), font=f_hud_b)
            draw.text((24, 1024), f"3s Temp. Consistency IoU: {t1:.3f}  |  Road: {100.0*m1_bool.mean():4.1f}%", fill=(203, 213, 225), font=f_hud)

            draw.text((664, 988), f"Real Speed: {r4_ms:5.1f} ms/f  |  {r4_fps:4.1f} FPS (CPU 8T)", fill=(253, 186, 116), font=f_hud_b)
            draw.text((664, 1024), f"3s Temp. Consistency IoU: {t4:.3f}  |  Road: {100.0*m4_bool.mean():4.1f}%", fill=(203, 213, 225), font=f_hud)

            aug_tag = "Aug:ON" if last_aug_on else "Aug:OFF"
            draw.text((1304, 988), f"Amort: {r5_ms:4.1f} ms ({r5_fps:4.1f} FPS) | EMA: {r5_inf:4.1f} ms ({r5_inf_fps:4.0f} FPS)", fill=(110, 231, 183), font=f_hud_b)
            draw.text((1304, 1024), f"3s Temp. IoU: {t5:.3f} | Road: {100.0*m5_bool.mean():4.1f}% | {aug_tag}", fill=(203, 213, 225), font=f_hud)

            enc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
            idx += 1
            if idx % 300 == 0:
                print(
                    f"      Frame {idx:4d}/{n_total} ({t_sec:4.1f}s) | "
                    f"L1={r1_ms:.1f}ms ({r1_fps:.1f} FPS) | L4={r4_ms:.1f}ms ({r4_fps:.1f} FPS) | "
                    f"L5={r5_ms:.1f}ms ({r5_fps:.1f} FPS amort, {r5_inf:.1f}ms EMA)"
                )

        dec_full.stdout.close()
        dec_roi.stdout.close()
        enc.stdin.close()
        dec_full.wait()
        dec_roi.wait()
        enc.wait()

        size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(
            f"\nDONE in {time.perf_counter() - t_start:.1f}s! Rendered {OUT_MP4} ({idx} frames @ 30 FPS, {size_mb:.2f} MB)\n"
            f"  Lab 1 Pure C++17 SLIC (CPU)  : mean={np.mean(l1_ms_hist):.2f} ms/f ({1000.0/np.mean(l1_ms_hist):.1f} FPS) | Avg TempIoU={np.mean(l1_tiou_hist):.4f}\n"
            f"  Lab 4 ONNX INT8 4.2MB (CPU)  : mean={np.mean(l4_ms_hist):.2f} ms/f ({1000.0/np.mean(l4_ms_hist):.1f} FPS) | Avg TempIoU={np.mean(l4_tiou_hist):.4f}\n"
            f"  Lab 5 CoTTA Full (RTX 3060)  : amort={np.mean(l5_ms_hist):.2f} ms/f ({1000.0/np.mean(l5_ms_hist):.1f} FPS), "
            f"EMA={np.mean(l5_infer_hist):.2f} ms/f ({1000.0/np.mean(l5_infer_hist):.1f} FPS) | Avg TempIoU={np.mean(l5_tiou_hist):.4f}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
