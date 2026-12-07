"""Render a Full HD (1920x1080) @ 30 FPS side-by-side comparison MP4 over the
Held-out Test segment (t = 97.0s -> 134.15s, ~1,115 frames) WITHOUT any retraining!

Layout (1920x1080 = 3 vertical full-cabin 640x852 panels + 68px top header + 160px bottom HUD):
  Left:   Original Raw POV (+ real manual red GT contour flash on the 13 labeled Test frames!)
  Center: Lab 1 Best Classical CV — C++17 SLIC + Mahalanobis RAG + Post (CPU)
  Right:  Lab 3 Best Neural CV    — SegFormer-B0 ViT Few-Shot Adapted A3 (GPU)

Geometry is EXACT (scale = 0.4 of 1600x2128):
  Full frame: 1600x2128 -> 640x852 (exact 1/3 of 1920px width!)
  Windshield ROI: (300, 560, 1280x640) -> (120, 224, 512x256) — EXACT native SegFormer input!

Output: lab3_neural_cv/output/demo_test_fullhd_30fps.mp4
"""

import argparse
import csv
import json
import pathlib
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from datasets import IMAGENET_MEAN, IMAGENET_STD
from models import SegFormerRoad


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-sec", type=float, default=97.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crf", type=int, default=25)
    args = parser.parse_args()

    t_all = time.perf_counter()
    lab3_root = pathlib.Path(__file__).resolve().parent.parent
    project_root = lab3_root.parent
    video_path = project_root / "raw_video" / "video-25070_singular_display.mov"
    ckpt_dir = lab3_root / "checkpoints"
    out_mp4 = lab3_root / "output" / "demo_test_fullhd_30fps.mp4"
    m3b_exe = lab3_root / "cpp_scratch" / "build" / "m3b_video_masks.exe"
    tmp_roi_raw = lab3_root / "cpp_scratch" / "build" / "tmp_roi_320x160.bin"
    tmp_m3b_masks = lab3_root / "cpp_scratch" / "build" / "tmp_m3b_masks.bin"

    assert video_path.exists(), f"Missing video: {video_path}"
    assert m3b_exe.exists(), f"Compile {m3b_exe} first!"

    # Exact Full HD geometry (scale = 0.4 of 1600x2128)
    PW, PH = 640, 852
    RX0, RY0, RW, RH = 120, 224, 512, 256  # EXACT 512x256 windshield ROI inside 640x852!
    HDR_H = 68
    FTR_H = 160
    OUT_W, OUT_H = 1920, 1080  # 68 + 852 + 160 = 1080!
    M3B_W, M3B_H = 320, 160
    PACKED_BYTES = (M3B_W * M3B_H) // 8
    FRAME_BYTES = PW * PH * 3

    # Load Lab 1 & Lab 3 per-frame IoUs + the 13 manual GT masks for exact GT flash checkpoints!
    lab1_iou = {}
    with open(project_root / "output" / "metrics.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] == "M3b_SLIC_RAG_Post" or r["method"] == "M3b_SLIC_RG_Post":
                lab1_iou[r["frame"]] = float(r["iou"])
    lab3_pf = json.loads((lab3_root / "output" / "pov_per_frame.json").read_text(encoding="utf-8"))["a3_test"]

    gt_refs = []
    for fp in sorted((project_root / "frames").glob("*.png")):
        num = int(fp.stem.split("_")[-1])
        if num >= 40:
            thumb = np.array(Image.open(fp).convert("RGB").resize((32, 16), Image.Resampling.BILINEAR), dtype=np.float32)
            gt_m = np.array(
                Image.open(project_root / "masks_gt" / fp.name).convert("L").resize((RW, RH), Image.Resampling.NEAREST)
            ) >= 128
            gt_refs.append({
                "name": fp.name,
                "thumb": thumb,
                "mask": gt_m,
                "lab1_iou": lab1_iou.get(fp.name, 0.0),
                "lab3_iou": lab3_pf.get(fp.name, {}).get("iou", 0.0),
                "best_diff": 1e9,
                "best_idx": -1,
            })

    # -------------------------------------------------------------------------
    # Pass 1: Decode Test segment ONCE -> extract exact 320x160 ROI stream for C++ M3b
    #         AND locate the exact 1/30s frame indices of all 13 labeled Test GT frames!
    # -------------------------------------------------------------------------
    print(f"[1/3] Decoding Test clip (t={args.start_sec}s -> end @ {args.fps} FPS) & extracting ROI...", flush=True)
    dec_cmd_roi = [
        "ffmpeg", "-v", "error", "-ss", str(args.start_sec), "-i", str(video_path),
        "-vf", f"fps={args.fps},crop=1280:640:300:560,scale={M3B_W}:{M3B_H}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    roi_bytes = M3B_W * M3B_H * 3
    p_roi = subprocess.Popen(dec_cmd_roi, stdout=subprocess.PIPE)
    n_frames = 0
    with open(tmp_roi_raw, "wb") as rf:
        while True:
            buf = p_roi.stdout.read(roi_bytes)
            if len(buf) != roi_bytes:
                break
            rf.write(buf)
            # Match thumbnail to find exact frame index of each labeled GT checkpoint
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(M3B_H, M3B_W, 3)
            th = arr[::10, ::10, :].astype(np.float32)  # exact 16x32 fast subsample
            for ref in gt_refs:
                d = float(np.abs(th - ref["thumb"]).mean())
                if d < ref["best_diff"]:
                    ref["best_diff"] = d
                    ref["best_idx"] = n_frames
            n_frames += 1
    p_roi.stdout.close()
    p_roi.wait()
    print(f"  Decoded {n_frames} frames ({n_frames / args.fps:.2f}s). Matched {len(gt_refs)} GT checkpoints.", flush=True)

    # Map frame_idx -> active GT checkpoint (highlight for +/- 7 frames ~ 0.5s window so it's readable!)
    active_gt = {}
    for ref in gt_refs:
        if ref["best_idx"] >= 0 and ref["best_diff"] < 18.0:
            for k in range(max(0, ref["best_idx"] - 7), min(n_frames, ref["best_idx"] + 8)):
                if k not in active_gt or abs(k - ref["best_idx"]) < abs(k - active_gt[k]["best_idx"]):
                    active_gt[k] = ref

    # -------------------------------------------------------------------------
    # Pass 2: Parallel C++17 Lab 1 M3b SLIC+RAG on all frames (~4-6 seconds CPU!)
    # -------------------------------------------------------------------------
    print("[2/3] Running Lab 1 C++17 M3b (OpenMP parallel CPU)...", flush=True)
    subprocess.run(
        [
            str(m3b_exe.relative_to(project_root)),
            str(tmp_roi_raw.relative_to(project_root)),
            str(tmp_m3b_masks.relative_to(project_root)),
        ],
        cwd=str(project_root),
        check=True,
    )

    # -------------------------------------------------------------------------
    # Pass 3: SegFormer-B0 (A3) on RTX 3060 GPU + Full HD 1920x1080 H.264 render!
    # -------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mit_b0_src = str(ckpt_dir / "mit-b0-local") if (ckpt_dir / "mit-b0-local").exists() else "nvidia/mit-b0"
    model = SegFormerRoad(mit_b0_src).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "a3_segformer_pov_full.pt", map_location=device, weights_only=True))
    model.eval()
    print(f"[3/3] Running SegFormer-B0 (A3) on {device} & encoding 1920x1080 @ {args.fps} FPS...", flush=True)

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    font_hdr = load_font(22, bold=True)
    font_sub = load_font(15, bold=False)
    font_hud = load_font(17, bold=True)
    font_sm = load_font(14, bold=False)

    # Decode full 640x852 frames (EXACT 0.4x of 1600x2128)
    dec_full = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-ss", str(args.start_sec), "-i", str(video_path),
            "-vf", f"fps={args.fps},scale={PW}:{PH}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
    )

    # Encode Full HD 1920x1080 H.264 + copy original audio from t=97.0s!
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(args.fps), "-i", "-",
        "-ss", str(args.start_sec), "-i", str(video_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    c_gt = np.array([239.0, 68.0, 68.0], dtype=np.float32)     # Red for Ground Truth
    c_lab1 = np.array([6.0, 182.0, 212.0], dtype=np.float32)   # Cyan for Lab 1 C++ SLIC+RAG
    c_lab3 = np.array([16.0, 215.0, 115.0], dtype=np.float32)  # Emerald for Lab 3 SegFormer-B0

    # Precompute fast nearest-neighbor upsample indices from 320x160 -> 512x256
    iy_up = (np.arange(RH) * M3B_H // RH)
    ix_up = (np.arange(RW) * M3B_W // RW)
    # Precompute fast 2x downsample indices for 256x128 bottom zoomed-in ROI inset!
    INSET_W, INSET_H = 256, 128

    frame_idx = 0
    with open(tmp_m3b_masks, "rb") as mf:
        while True:
            full_batch = []
            m3b_batch = []
            for _ in range(args.batch_size):
                raw_full = dec_full.stdout.read(FRAME_BYTES)
                raw_m3b = mf.read(PACKED_BYTES)
                if len(raw_full) != FRAME_BYTES or len(raw_m3b) != PACKED_BYTES:
                    break
                full_batch.append(np.frombuffer(raw_full, dtype=np.uint8).reshape(PH, PW, 3))
                bits = np.unpackbits(np.frombuffer(raw_m3b, dtype=np.uint8), bitorder="little").reshape(M3B_H, M3B_W)
                m3b_batch.append(bits)

            if not full_batch:
                break

            # Slice EXACT 512x256 windshield ROI straight from 640x852 -> GPU SegFormer-B0!
            roi_np = np.stack([f[RY0 : RY0 + RH, RX0 : RX0 + RW] for f in full_batch], axis=0)  # [B, 256, 512, 3]
            x_t = torch.from_numpy(roi_np).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            x_in = (x_t - mean_t) / std_t
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x_in)
            a3_masks = (torch.sigmoid(logits)[:, 0] >= 0.5).cpu().numpy()  # [B, 256, 512] bool

            for b in range(len(full_batch)):
                full = full_batch[b]
                roi = roi_np[b].astype(np.float32)

                # Upsample M3b 320x160 -> 512x256 in pure NumPy (zero PIL overhead!)
                m1 = m3b_batch[b][iy_up[:, None], ix_up[None, :]].astype(bool)
                m3 = a3_masks[b]

                # Build 3 full-cabin panels (copy full 640x852, paint ROI masks in place)
                p_left = full.copy()
                p_mid = full.copy()
                p_right = full.copy()

                gt_ref = active_gt.get(frame_idx, None)
                roi_left = roi.copy()
                if gt_ref is not None:
                    gm = gt_ref["mask"]
                    roi_left[gm] = 0.52 * roi_left[gm] + 0.48 * c_gt
                    p_left[RY0 : RY0 + RH, RX0 : RX0 + RW] = roi_left.astype(np.uint8)

                roi_mid = roi.copy()
                roi_mid[m1] = 0.54 * roi_mid[m1] + 0.46 * c_lab1
                p_mid[RY0 : RY0 + RH, RX0 : RX0 + RW] = roi_mid.astype(np.uint8)

                roi_right = roi.copy()
                roi_right[m3] = 0.54 * roi_right[m3] + 0.46 * c_lab3
                p_right[RY0 : RY0 + RH, RX0 : RX0 + RW] = roi_right.astype(np.uint8)

                # Draw thin crisp ROI border box (2px) on all 3 panels so viewer sees exact model FOV!
                for pnl, col in (
                    (p_left, (239, 68, 68) if gt_ref is not None else (203, 213, 225)),
                    (p_mid, (34, 211, 238)),
                    (p_right, (52, 211, 153)),
                ):
                    pnl[RY0 : RY0 + 2, RX0 : RX0 + RW] = col
                    pnl[RY0 + RH - 2 : RY0 + RH, RX0 : RX0 + RW] = col
                    pnl[RY0 : RY0 + RH, RX0 : RX0 + 2] = col
                    pnl[RY0 : RY0 + RH, RX0 + RW - 2 : RX0 + RW] = col

                # Compose 1920x1080 frame
                canvas = np.empty((OUT_H, OUT_W, 3), dtype=np.uint8)
                canvas[:HDR_H, :] = (15, 23, 42)
                canvas[HDR_H : HDR_H + PH, 0:PW] = p_left
                canvas[HDR_H : HDR_H + PH, PW : 2 * PW] = p_mid
                canvas[HDR_H : HDR_H + PH, 2 * PW : 3 * PW] = p_right
                canvas[HDR_H + PH :, :] = (15, 23, 42)

                # Place sharp 256x128 ROI zoom-in insets on the right side of each column's bottom HUD!
                by0 = HDR_H + PH + 16
                canvas[by0 : by0 + INSET_H, PW - INSET_W - 14 : PW - 14] = roi_left[::2, ::2].astype(np.uint8)
                canvas[by0 : by0 + INSET_H, 2 * PW - INSET_W - 14 : 2 * PW - 14] = roi_mid[::2, ::2].astype(np.uint8)
                canvas[by0 : by0 + INSET_H, 3 * PW - INSET_W - 14 : 3 * PW - 14] = roi_right[::2, ::2].astype(np.uint8)

                # Vertical separators
                canvas[:, PW - 1 : PW + 1] = (148, 163, 184)
                canvas[:, 2 * PW - 1 : 2 * PW + 1] = (148, 163, 184)
                canvas[HDR_H - 2 : HDR_H, :] = (51, 65, 85)
                canvas[HDR_H + PH : HDR_H + PH + 2, :] = (51, 65, 85)

                pil_out = Image.fromarray(canvas)
                draw = ImageDraw.Draw(pil_out)

                t_sec = args.start_sec + frame_idx / args.fps
                mm = int(t_sec // 60)
                ss = t_sec - mm * 60
                p1 = 100.0 * float(m1.mean())
                p3 = 100.0 * float(m3.mean())

                # Header text
                draw.text((16, 10), "ORIGINAL RAW POV  (+ Test GT Flash)", fill=(248, 250, 252), font=font_hdr)
                draw.text((16, 39), f"Held-out Test Split (unseen) | 1600x2128 @ 30 FPS | t = {mm:02d}:{ss:05.2f}", fill=(148, 163, 184), font=font_sub)

                draw.text((PW + 16, 10), "LAB 1: C++17 SLIC + RAG (Classic CV)", fill=(103, 232, 249), font=font_hdr)
                draw.text((PW + 16, 39), "Pure C++17 (6 Lab scalars, CPU) | Test13 mIoU = 0.8621", fill=(148, 163, 184), font=font_sub)

                draw.text((2 * PW + 16, 10), "LAB 3: SegFormer-B0 ViT (Neural CV)", fill=(110, 231, 183), font=font_hdr)
                draw.text((2 * PW + 16, 39), "MiT-B0 Diff-LR FT (3.71M, GPU) | Test13 = 0.9019 | CamVid = 0.7425", fill=(148, 163, 184), font=font_sub)

                # Bottom HUD Left (Original / GT checkpoint)
                fy = HDR_H + PH + 18
                if gt_ref is not None:
                    draw.rectangle([14, fy, 354, fy + 124], fill=(69, 10, 10), outline=(239, 68, 68), width=2)
                    draw.text((26, fy + 10), f"MANUAL GT CHECKPOINT: {gt_ref['name']}", fill=(254, 202, 202), font=font_hud)
                    draw.text((26, fy + 42), f"Lab 1 C++ SLIC+RAG IoU : {gt_ref['lab1_iou']:.4f}", fill=(103, 232, 249), font=font_hud)
                    draw.text((26, fy + 70), f"Lab 3 SegFormer-B0 IoU : {gt_ref['lab3_iou']:.4f}", fill=(110, 231, 183), font=font_hud)
                    delta = gt_ref["lab3_iou"] - gt_ref["lab1_iou"]
                    draw.text((26, fy + 98), f"Neural Gain: {delta:+.4f} IoU", fill=(254, 240, 138), font=font_sm)
                else:
                    draw.text((18, fy + 6), "Windshield ROI Zoom ->", fill=(226, 232, 240), font=font_hud)
                    draw.text((18, fy + 36), "Red contour flashes on the 13", fill=(148, 163, 184), font=font_sm)
                    draw.text((18, fy + 58), "manually labeled Held-out Test", fill=(148, 163, 184), font=font_sm)
                    draw.text((18, fy + 80), "frames (frame_040 .. frame_054).", fill=(148, 163, 184), font=font_sm)
                    draw.text((18, fy + 104), f"Frame #{frame_idx + 1:04d} / {n_frames:04d}", fill=(100, 116, 139), font=font_sm)

                # Bottom HUD Center (Lab 1 live road % bar)
                cx = PW + 18
                draw.text((cx, fy + 6), f"Detected Road Area: {p1:4.1f}%", fill=(103, 232, 249), font=font_hud)
                draw.rectangle([cx, fy + 38, cx + 320, fy + 58], fill=(30, 41, 59), outline=(71, 85, 105))
                bw1 = int(min(1.0, p1 / 30.0) * 316)
                if bw1 > 0:
                    draw.rectangle([cx + 2, fy + 40, cx + 2 + bw1, fy + 56], fill=(6, 182, 212))
                draw.text((cx, fy + 72), "Zero neural weights (6 scalars)", fill=(148, 163, 184), font=font_sm)
                draw.text((cx, fy + 94), "56.1 ms/f CPU | frame_038: 0.681", fill=(148, 163, 184), font=font_sm)

                # Bottom HUD Right (Lab 3 live road % bar)
                rx = 2 * PW + 18
                draw.text((rx, fy + 6), f"Detected Road Area: {p3:4.1f}%", fill=(110, 231, 183), font=font_hud)
                draw.rectangle([rx, fy + 38, rx + 320, fy + 58], fill=(30, 41, 59), outline=(71, 85, 105))
                bw3 = int(min(1.0, p3 / 30.0) * 316)
                if bw3 > 0:
                    draw.rectangle([rx + 2, fy + 40, rx + 2 + bw3, fy + 56], fill=(16, 185, 129))
                draw.text((rx, fy + 72), "Pretrained CamVid -> 24f POV FT", fill=(148, 163, 184), font=font_sm)
                draw.text((rx, fy + 94), "14.9 ms/f GPU | frame_038: 0.940", fill=(148, 163, 184), font=font_sm)

                enc.stdin.write(np.asarray(pil_out).tobytes())
                frame_idx += 1

    dec_full.stdout.close()
    dec_full.wait()
    enc.stdin.close()
    enc.wait()

    for tmp in (tmp_roi_raw, tmp_m3b_masks):
        if tmp.exists():
            tmp.unlink()

    elapsed = time.perf_counter() - t_all
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(
        f"DONE! Rendered {frame_idx} frames ({frame_idx / args.fps:.2f}s @ {args.fps} FPS, 1920x1080) "
        f"in {elapsed:.1f}s -> {out_mp4} ({size_mb:.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
