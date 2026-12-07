"""Render v2 Full HD (1920x1080) @ 30 FPS side-by-side comparison MP4 over the
Held-out Test segment (t = 97.0s -> 134.15s, ~1,114 frames):
  Left:   Original Raw POV (+ real manual red GT contour flash on the 13 labeled Test frames)
  Center: Lab 1 Best Classical CV      — Pure C++17 SLIC + Mahalanobis RAG (CPU, 0.8621 mIoU)
  Right:  S0 Bare-Bones Scratch Neural — Pure C++17 Patch-MLP (4,033 params, 0.8433 mIoU)

Output: lab3_neural_cv/output/demo_test_fullhd_30fps_v2_cpp_mlp.mp4
"""

import argparse
import csv
import json
import pathlib
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont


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
    parser.add_argument("--crf", type=int, default=25)
    args = parser.parse_args()

    t_all = time.perf_counter()
    lab3_root = pathlib.Path(__file__).resolve().parent.parent
    project_root = lab3_root.parent
    video_path = project_root / "raw_video" / "video-25070_singular_display.mov"
    out_mp4 = lab3_root / "output" / "demo_test_fullhd_30fps_v2_cpp_mlp.mp4"

    build_dir = lab3_root / "cpp_scratch" / "build"
    m3b_exe = build_dir / "m3b_video_masks.exe"
    mlp_exe = build_dir / "barebones_mlp.exe"

    tmp_roi_320 = build_dir / "tmp_v2_roi_320x160.bin"
    tmp_roi_512 = build_dir / "tmp_v2_roi_512x256.bin"
    tmp_m3b_masks = build_dir / "tmp_v2_m3b_masks.bin"
    tmp_mlp_masks = build_dir / "tmp_v2_mlp_masks.bin"

    assert video_path.exists(), f"Missing video: {video_path}"
    assert m3b_exe.exists() and mlp_exe.exists(), "Compile m3b_video_masks.exe and barebones_mlp.exe first!"

    PW, PH = 640, 852
    RX0, RY0, RW, RH = 120, 224, 512, 256
    HDR_H, FTR_H = 68, 160
    OUT_W, OUT_H = 1920, 1080
    M3B_W, M3B_H = 320, 160
    M3B_PACKED = (M3B_W * M3B_H) // 8
    MLP_PACKED = (RW * RH) // 8
    FRAME_BYTES = PW * PH * 3
    INSET_W, INSET_H = 256, 128

    # Load Lab 1 & S0 C++17 MLP per-frame IoUs + 13 manual GT masks
    lab1_iou = {}
    with open(project_root / "output" / "metrics.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("M3b_SLIC_RAG_Post", "M3b_SLIC_RG_Post"):
                lab1_iou[r["frame"]] = float(r["iou"])
    cpp_pf = json.loads((lab3_root / "output" / "scratch_cpp_metrics.json").read_text(encoding="utf-8"))[
        "domains"
    ]["POV_Test13"]["per_frame"]

    gt_refs = []
    for fp in sorted((project_root / "frames").glob("*.png")):
        if int(fp.stem.split("_")[-1]) >= 40:
            thumb = np.array(Image.open(fp).convert("RGB").resize((32, 16), Image.Resampling.BILINEAR), dtype=np.float32)
            gt_m = np.array(
                Image.open(project_root / "masks_gt" / fp.name).convert("L").resize((RW, RH), Image.Resampling.NEAREST)
            ) >= 128
            gt_refs.append({
                "name": fp.name,
                "thumb": thumb,
                "mask": gt_m,
                "lab1_iou": lab1_iou.get(fp.name, 0.0),
                "mlp_iou": cpp_pf.get(fp.name, {}).get("iou", 0.0),
                "best_diff": 1e9,
                "best_idx": -1,
            })

    # -------------------------------------------------------------------------
    # Pass 1: Decode 512x256 ROI stream ONCE -> write both 512x256 (for S0 MLP)
    #         and 320x160 (for Lab 1 M3b) + match exact 13 GT checkpoint frames!
    # -------------------------------------------------------------------------
    print(f"[1/4] Decoding Test ROI clip (t={args.start_sec}s -> end @ {args.fps} FPS)...", flush=True)
    dec_roi = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-ss", str(args.start_sec), "-i", str(video_path),
            "-vf", f"fps={args.fps},crop=1280:640:300:560,scale={RW}:{RH}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
    )
    roi512_bytes = RW * RH * 3
    iy_dn = (np.arange(M3B_H) * RH // M3B_H)
    ix_dn = (np.arange(M3B_W) * RW // M3B_W)
    n_frames = 0

    with open(tmp_roi_512, "wb") as f512, open(tmp_roi_320, "wb") as f320:
        while True:
            buf = dec_roi.stdout.read(roi512_bytes)
            if len(buf) != roi512_bytes:
                break
            f512.write(buf)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(RH, RW, 3)
            f320.write(np.ascontiguousarray(arr[iy_dn[:, None], ix_dn[None, :]]).tobytes())
            th = arr[::16, ::16, :].astype(np.float32)  # exact 16x32
            for ref in gt_refs:
                d = float(np.abs(th - ref["thumb"]).mean())
                if d < ref["best_diff"]:
                    ref["best_diff"] = d
                    ref["best_idx"] = n_frames
            n_frames += 1
    dec_roi.stdout.close()
    dec_roi.wait()
    print(f"  Decoded {n_frames} frames ({n_frames / args.fps:.2f}s). Matched {len(gt_refs)} GT checkpoints.", flush=True)

    active_gt = {}
    for ref in gt_refs:
        if ref["best_idx"] >= 0 and ref["best_diff"] < 18.0:
            for k in range(max(0, ref["best_idx"] - 7), min(n_frames, ref["best_idx"] + 8)):
                if k not in active_gt or abs(k - ref["best_idx"]) < abs(k - active_gt[k]["best_idx"]):
                    active_gt[k] = ref

    # -------------------------------------------------------------------------
    # Pass 2: Parallel C++17 Lab 1 M3b SLIC+RAG (~1.5s CPU)
    # -------------------------------------------------------------------------
    print("[2/4] Running Lab 1 C++17 M3b (OpenMP parallel CPU)...", flush=True)
    subprocess.run(
        [
            str(m3b_exe.relative_to(project_root)),
            str(tmp_roi_320.relative_to(project_root)),
            str(tmp_m3b_masks.relative_to(project_root)),
        ],
        cwd=str(project_root),
        check=True,
    )

    # -------------------------------------------------------------------------
    # Pass 3: Pure C++17 Bare-Bones Scratch MLP S0 (deterministic seed=42 -> 1,114 frames @ 512x256)
    # -------------------------------------------------------------------------
    print("[3/4] Running S0 Pure C++17 Bare-Bones Scratch MLP (OpenMP CPU)...", flush=True)
    subprocess.run(
        [
            str(mlp_exe.relative_to(project_root)),
            "--video-masks",
            ".",
            str(tmp_roi_512.relative_to(project_root)),
            str(tmp_mlp_masks.relative_to(project_root)),
        ],
        cwd=str(project_root),
        check=True,
    )

    # -------------------------------------------------------------------------
    # Pass 4: Composite Full HD 1920x1080 @ 30 FPS H.264 MP4 with original audio!
    # -------------------------------------------------------------------------
    print(f"[4/4] Compositing 1920x1080 @ {args.fps} FPS -> {out_mp4}...", flush=True)
    font_hdr = load_font(22, bold=True)
    font_sub = load_font(15, bold=False)
    font_hud = load_font(17, bold=True)
    font_sm = load_font(14, bold=False)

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

    c_gt = np.array([239.0, 68.0, 68.0], dtype=np.float32)     # Red for Ground Truth
    c_lab1 = np.array([6.0, 182.0, 212.0], dtype=np.float32)   # Cyan for Lab 1 C++ SLIC+RAG
    c_mlp = np.array([225.0, 45.0, 190.0], dtype=np.float32)   # Magenta for S0 C++17 Scratch MLP

    iy_up = (np.arange(RH) * M3B_H // RH)
    ix_up = (np.arange(RW) * M3B_W // RW)

    frame_idx = 0
    with open(tmp_m3b_masks, "rb") as f_m1, open(tmp_mlp_masks, "rb") as f_m2:
        while True:
            raw_full = dec_full.stdout.read(FRAME_BYTES)
            raw_m1 = f_m1.read(M3B_PACKED)
            raw_m2 = f_m2.read(MLP_PACKED)
            if len(raw_full) != FRAME_BYTES or len(raw_m1) != M3B_PACKED or len(raw_m2) != MLP_PACKED:
                break

            full = np.frombuffer(raw_full, dtype=np.uint8).reshape(PH, PW, 3)
            roi = full[RY0 : RY0 + RH, RX0 : RX0 + RW].astype(np.float32)

            b1 = np.unpackbits(np.frombuffer(raw_m1, dtype=np.uint8), bitorder="little").reshape(M3B_H, M3B_W)
            m1 = b1[iy_up[:, None], ix_up[None, :]].astype(bool)
            m2 = np.unpackbits(np.frombuffer(raw_m2, dtype=np.uint8), bitorder="little").reshape(RH, RW).astype(bool)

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
            roi_right[m2] = 0.52 * roi_right[m2] + 0.48 * c_mlp
            p_right[RY0 : RY0 + RH, RX0 : RX0 + RW] = roi_right.astype(np.uint8)

            for pnl, col in (
                (p_left, (239, 68, 68) if gt_ref is not None else (203, 213, 225)),
                (p_mid, (34, 211, 238)),
                (p_right, (232, 121, 249)),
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
            p1 = 100.0 * float(m1.mean())
            p2 = 100.0 * float(m2.mean())

            draw.text((16, 10), "ORIGINAL RAW POV  (+ Test GT Flash)", fill=(248, 250, 252), font=font_hdr)
            draw.text((16, 39), f"Held-out Test Split (unseen) | 1600x2128 @ 30 FPS | t = {mm:02d}:{ss:05.2f}", fill=(148, 163, 184), font=font_sub)

            draw.text((PW + 16, 10), "LAB 1: C++17 SLIC + RAG (Classic CV)", fill=(103, 232, 249), font=font_hdr)
            draw.text((PW + 16, 39), "Pure C++17 (6 Lab scalars, CPU) | Test13 mIoU = 0.8621", fill=(148, 163, 184), font=font_sub)

            draw.text((2 * PW + 16, 10), "S0: C++17 Bare-Bones MLP (Scratch)", fill=(240, 171, 252), font=font_hdr)
            draw.text((2 * PW + 16, 39), "Zero-lib C++17 (4,033 params, 24f) | Test13 = 0.8433 | CamVid = 0.001", fill=(148, 163, 184), font=font_sub)

            fy = HDR_H + PH + 18
            if gt_ref is not None:
                draw.rectangle([14, fy, 354, fy + 124], fill=(69, 10, 10), outline=(239, 68, 68), width=2)
                draw.text((26, fy + 10), f"MANUAL GT CHECKPOINT: {gt_ref['name']}", fill=(254, 202, 202), font=font_hud)
                draw.text((26, fy + 42), f"Lab 1 C++ SLIC+RAG IoU : {gt_ref['lab1_iou']:.4f}", fill=(103, 232, 249), font=font_hud)
                draw.text((26, fy + 70), f"S0 C++17 MLP (Scratch) : {gt_ref['mlp_iou']:.4f}", fill=(240, 171, 252), font=font_hud)
                delta = gt_ref["mlp_iou"] - gt_ref["lab1_iou"]
                draw.text((26, fy + 98), f"Scratch MLP vs Classic : {delta:+.4f} IoU", fill=(254, 240, 138), font=font_sm)
            else:
                draw.text((18, fy + 6), "Windshield ROI Zoom ->", fill=(226, 232, 240), font=font_hud)
                draw.text((18, fy + 36), "Red contour flashes on the 13", fill=(148, 163, 184), font=font_sm)
                draw.text((18, fy + 58), "manually labeled Held-out Test", fill=(148, 163, 184), font=font_sm)
                draw.text((18, fy + 80), "frames (frame_040 .. frame_054).", fill=(148, 163, 184), font=font_sm)
                draw.text((18, fy + 104), f"Frame #{frame_idx + 1:04d} / {n_frames:04d}", fill=(100, 116, 139), font=font_sm)

            cx = PW + 18
            draw.text((cx, fy + 6), f"Detected Road Area: {p1:4.1f}%", fill=(103, 232, 249), font=font_hud)
            draw.rectangle([cx, fy + 38, cx + 320, fy + 58], fill=(30, 41, 59), outline=(71, 85, 105))
            bw1 = int(min(1.0, p1 / 30.0) * 316)
            if bw1 > 0:
                draw.rectangle([cx + 2, fy + 40, cx + 2 + bw1, fy + 56], fill=(6, 182, 212))
            draw.text((cx, fy + 72), "Structural SLIC+RAG (0 ML weights)", fill=(148, 163, 184), font=font_sm)
            draw.text((cx, fy + 94), "Beats naive Scratch MLP (+0.019 mIoU)", fill=(148, 163, 184), font=font_sm)

            rx = 2 * PW + 18
            draw.text((rx, fy + 6), f"Detected Road Area: {p2:4.1f}%", fill=(240, 171, 252), font=font_hud)
            draw.rectangle([rx, fy + 38, rx + 320, fy + 58], fill=(30, 41, 59), outline=(71, 85, 105))
            bw2 = int(min(1.0, p2 / 30.0) * 316)
            if bw2 > 0:
                draw.rectangle([rx + 2, fy + 40, rx + 2 + bw2, fy + 56], fill=(217, 70, 239))
            draw.text((rx, fy + 72), "Manual Backprop + AdamW on 24f POV", fill=(148, 163, 184), font=font_sm)
            draw.text((rx, fy + 94), "No spatial context -> noisy / overfit", fill=(244, 114, 182), font=font_sm)

            enc.stdin.write(np.asarray(pil_out).tobytes())
            frame_idx += 1

    dec_full.stdout.close()
    dec_full.wait()
    enc.stdin.close()
    enc.wait()

    for tmp in (tmp_roi_320, tmp_roi_512, tmp_m3b_masks, tmp_mlp_masks):
        if tmp.exists():
            tmp.unlink()

    elapsed = time.perf_counter() - t_all
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(
        f"DONE! Rendered v2 {frame_idx} frames ({frame_idx / args.fps:.2f}s @ {args.fps} FPS, 1920x1080) "
        f"in {elapsed:.1f}s -> {out_mp4} ({size_mb:.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
