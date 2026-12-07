"""Renders two 20-second Full HD (1920x1080 @ 30 FPS, 600 frames each) 3-way visual
comparison videos with zero GT metrics — pure qualitative road mask shading:
  - lab5_reproducibility/output/city_exp.mp4 (from raw_video/extra_city.mov, first 20s)
  - lab5_reproducibility/output/alp_exp.mp4  (from raw_video/extra_mount.mov, first 20s)

Panels (side-by-side):
  Left   (Cyan)  : Lab 1 — Pure C++17 M3b (SLIC + Mahalanobis RAG, 640x320)
  Center (Amber) : Lab 3 E4 — SegFormer-B0 trained ONLY on CamVid (Zero-Shot, never saw POV)
  Right  (Green) : Lab 3 A3 — SegFormer-B0 CamVid + Few-Shot fine-tuned on 1st POV video
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

LAB5_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT_ROOT = LAB5_ROOT.parent
LAB3_ROOT = PROJECT_ROOT / "lab3_neural_cv"
sys.path.insert(0, str(LAB3_ROOT / "src"))

from datasets import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from models import SegFormerRoad  # noqa: E402

M3B_EXE = LAB5_ROOT / "src" / "m3b_rain_timed.exe"
E4_CKPT = LAB3_ROOT / "checkpoints" / "e4_segformer_camvid.pt"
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


def overlay_roi_on_panel(panel: np.ndarray, mask_bool: np.ndarray, roi_box, color, alpha=0.46) -> np.ndarray:
    x0, y0, rw, rh = roi_box
    m_pil = Image.fromarray((mask_bool.astype(np.uint8) * 255)).resize((rw, rh), Image.Resampling.NEAREST)
    m = np.asarray(m_pil) >= 128
    out = panel.copy()
    sub = out[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32)
    c = np.array(color, dtype=np.float32)
    sub[m] = sub[m] * (1.0 - alpha) + c * alpha
    # Crisp white boundary outline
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


def render_video(
    in_video: pathlib.Path,
    out_mp4: pathlib.Path,
    title_label: str,
    src_w: int,
    src_h: int,
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
    e4_model: torch.nn.Module,
    a3_model: torch.nn.Module,
    device: torch.device,
    duration_sec: int = 20,
    fps: int = 30,
):
    t0 = time.perf_counter()
    print(f"\n=== Rendering {out_mp4.name} ({title_label}, first {duration_sec}s @ {fps} FPS) ===")
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="extra_3way_"))
    try:
        raw_m3b_in = tmp_dir / "roi_640x320.rgb"
        m3b_masks_bin = tmp_dir / "m3b_masks.bin"
        m3b_times_bin = tmp_dir / "m3b_times.bin"

        crop_filter = f"fps={fps},crop={crop_w}:{crop_h}:{crop_x}:{crop_y}"

        # 1. Run Lab 1 Pure C++17 SLIC + RAG on exact first 20s @ 30 FPS
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-t", str(duration_sec), "-i", str(in_video),
                "-vf", f"{crop_filter},scale=640:320",
                "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw_m3b_in),
            ],
            check=True,
        )
        subprocess.run([str(M3B_EXE), str(raw_m3b_in), str(m3b_masks_bin), str(m3b_times_bin)], check=True)
        raw_m3b_in.unlink(missing_ok=True)

        m3b_times = np.fromfile(m3b_times_bin, dtype=np.float64)
        n_total = len(m3b_times)
        m3b_packed_all = np.fromfile(m3b_masks_bin, dtype=np.uint8).reshape((n_total, (640 * 320) // 8))

        # 2. Stream full 640x850 portrait + 512x256 ROI -> E4 & A3 on GPU -> 1920x1080 H.264 MP4
        pw, ph = 640, 854  # exact 3:4 aspect ratio (1424x1904 & 1632x2176)
        sx, sy = pw / float(src_w), ph / float(src_h)
        roi_box = (
            int(round(crop_x * sx)),
            int(round(crop_y * sy)),
            int(round(crop_w * sx)),
            int(round(crop_h * sy)),
        )

        dec_full = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-t", str(duration_sec), "-i", str(in_video),
                "-vf", f"fps={fps},scale={pw}:{ph}",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            stdout=subprocess.PIPE,
        )
        dec_roi = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-t", str(duration_sec), "-i", str(in_video),
                "-vf", f"{crop_filter},scale=512:256",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            stdout=subprocess.PIPE,
        )
        enc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "1920x1080", "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
                "-movflags", "+faststart", str(out_mp4),
            ],
            stdin=subprocess.PIPE,
        )

        f_title = get_font(25, bold=True)
        f_col = get_font(19, bold=True)
        f_sub = get_font(18, bold=False)

        full_bytes = pw * ph * 3
        roi_bytes = 512 * 256 * 3
        idx = 0

        with torch.no_grad():
            while idx < n_total:
                raw_f = dec_full.stdout.read(full_bytes)
                raw_r = dec_roi.stdout.read(roi_bytes)
                if len(raw_f) < full_bytes or len(raw_r) < roi_bytes:
                    break

                panel_orig = np.frombuffer(raw_f, dtype=np.uint8).reshape((ph, pw, 3))
                roi_rgb = np.frombuffer(raw_r, dtype=np.uint8).reshape((256, 512, 3))

                # Lab 1 M3b mask
                m1 = np.unpackbits(m3b_packed_all[idx], bitorder="little").reshape((320, 640)).astype(bool)

                # E4 (CamVid-Only) & A3 (CamVid + 1st POV Video FT) on GPU
                x_np = (roi_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
                x_np = ((x_np - IM_MEAN) / IM_STD)[None, ...].astype(np.float32)
                x_t = torch.from_numpy(x_np).to(device)

                m_e4 = (e4_model(x_t)[0, 0].cpu().numpy()) >= 0.0
                m_a3 = (a3_model(x_t)[0, 0].cpu().numpy()) >= 0.0

                p1 = overlay_roi_on_panel(panel_orig, m1, roi_box, color=(56, 189, 248), alpha=0.46)
                p2 = overlay_roi_on_panel(panel_orig, m_e4, roi_box, color=(251, 146, 60), alpha=0.46)
                p3 = overlay_roi_on_panel(panel_orig, m_a3, roi_box, color=(16, 185, 129), alpha=0.48)

                canvas = np.full((1080, 1920, 3), (15, 23, 42), dtype=np.uint8)
                y_vid = 113
                canvas[y_vid : y_vid + ph, 0:640] = p1
                canvas[y_vid : y_vid + ph, 640:1280] = p2
                canvas[y_vid : y_vid + ph, 1280:1920] = p3
                canvas[y_vid : y_vid + ph, 639:641] = (71, 85, 105)
                canvas[y_vid : y_vid + ph, 1279:1281] = (71, 85, 105)

                img = Image.fromarray(canvas)
                draw = ImageDraw.Draw(img)

                t_sec = idx / float(fps)
                draw.text(
                    (24, 16),
                    f"Unseen Out-of-Domain Generalization ({title_label}) — First {duration_sec}s @ {fps} FPS",
                    fill=(248, 250, 252),
                    font=f_title,
                )
                draw.rounded_rectangle([1680, 14, 1896, 50], radius=8, fill=(51, 65, 85))
                draw.text((1706, 20), f"t = {t_sec:04.1f} / {duration_sec:.1f} s", fill=(248, 250, 252), font=f_col)

                # Column headers
                draw.text((24, 72), "Lab 1: Pure C++17 SLIC + RAG (Classical)", fill=(125, 211, 252), font=f_col)
                draw.text((664, 72), "E4 SegFormer-B0: CamVid-Only (Never Saw POV)", fill=(253, 186, 116), font=f_col)
                draw.text((1304, 72), "A3 SegFormer-B0: CamVid + 1st POV Video FT", fill=(110, 231, 183), font=f_col)

                # Clean bottom legend (no GT metrics)
                draw.text((24, 1004), "Classical CIE Lab Prior + Superpixel RAG BFS (0 MB ML)", fill=(148, 163, 184), font=f_sub)
                draw.text((664, 1004), "Trained strictly on CamVid 367 urban frames (Zero-Shot POV)", fill=(148, 163, 184), font=f_sub)
                draw.text((1304, 1004), "CamVid Pretrained + 24 Mountain-POV-Road-43 Frames FT", fill=(148, 163, 184), font=f_sub)

                enc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
                idx += 1

        dec_full.stdout.close()
        dec_roi.stdout.close()
        enc.stdin.close()
        dec_full.wait()
        dec_roi.wait()
        enc.wait()

        size_mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"DONE {out_mp4.name}: {idx} frames @ {fps} FPS, {size_mb:.2f} MB in {time.perf_counter() - t0:.1f}s")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    e4_model = SegFormerRoad(MIT_LOCAL).to(device)
    e4_model.load_state_dict(torch.load(E4_CKPT, map_location=device))
    e4_model.eval()

    a3_model = SegFormerRoad(MIT_LOCAL).to(device)
    a3_model.load_state_dict(torch.load(A3_CKPT, map_location=device))
    a3_model.eval()

    out_dir = LAB5_ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = set(sys.argv[1:]) if len(sys.argv) > 1 else {"city", "alp", "diffcar"}

    # 1. City driving (extra_city.mov: 1424x1904 @ 120fps -> 30fps, ROI 1280x640 at x=120, y=400)
    if "city" in targets:
        render_video(
            in_video=PROJECT_ROOT / "raw_video" / "extra_city.mov",
            out_mp4=out_dir / "city_exp.mp4",
            title_label="Unseen Urban City Drive",
            src_w=1424,
            src_h=1904,
            crop_x=120,
            crop_y=400,
            crop_w=1280,
            crop_h=640,
            e4_model=e4_model,
            a3_model=a3_model,
            device=device,
            duration_sec=20,
            fps=30,
        )

    # 2. Alpine driving (extra_mount.mov: 1632x2176 @ 30fps, ROI 1480x740 at x=140, y=560)
    if "alp" in targets:
        render_video(
            in_video=PROJECT_ROOT / "raw_video" / "extra_mount.mov",
            out_mp4=out_dir / "alp_exp.mp4",
            title_label="Unseen Alpine Mountain Pass",
            src_w=1632,
            src_h=2176,
            crop_x=140,
            crop_y=560,
            crop_w=1480,
            crop_h=740,
            e4_model=e4_model,
            a3_model=a3_model,
            device=device,
            duration_sec=20,
            fps=30,
        )

    # 3. Different car in winter sun glare (other_car.mov: 1584x2112 @ 30fps, ROI 1520x760 at x=40, y=360)
    if "diffcar" in targets:
        render_video(
            in_video=PROJECT_ROOT / "raw_video" / "other_car.mov",
            out_mp4=out_dir / "diffcar_exp.mp4",
            title_label="Unseen Vehicle & Winter Sun Glare",
            src_w=1584,
            src_h=2112,
            crop_x=40,
            crop_y=360,
            crop_w=1520,
            crop_h=760,
            e4_model=e4_model,
            a3_model=a3_model,
            device=device,
            duration_sec=20,
            fps=30,
        )


if __name__ == "__main__":
    main()
