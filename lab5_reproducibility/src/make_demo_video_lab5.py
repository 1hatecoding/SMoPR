"""Renders a crisp Full HD (1920x1080) 3-panel comparison video of raw_video/rain.mov
at 5 FPS (301 frames, 60.2s — exact TTA evaluation stream, zero interpolation artifacts!):
  Left   : Original POV Video (Top-Up Dry -> Rain Onset -> Wiper -> Heavy Storm)
  Center : A3 Source-Only (Frozen Dry SegFormer-B0 from Lab 3)
  Right  : CoTTA Full (CVPR 2022, Online Continual Test-Time Adaptation)

Includes live weather-phase indicator, rolling 3-second Temporal Consistency IoU HUD,
and post-storm Dry POV Retention summary banner.
"""

import json
import pathlib
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LAB5_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT_ROOT = LAB5_ROOT.parent
OUT_DIR = LAB5_ROOT / "output"
RAW_VIDEO = PROJECT_ROOT / "raw_video" / "rain.mov"
OUT_MP4 = OUT_DIR / "demo_lab5_rain_cotta_fullhd.mp4"


def get_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/seguisb.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for p in candidates:
        if pathlib.Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def overlay_roi_on_panel(panel: np.ndarray, mask_256x512: np.ndarray, roi_box, color, alpha=0.45):
    x0, y0, rw, rh = roi_box
    m_pil = Image.fromarray((mask_256x512.astype(np.uint8) * 255)).resize((rw, rh), Image.Resampling.NEAREST)
    m = np.asarray(m_pil) >= 128
    out = panel.copy()
    sub = out[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32)
    c = np.array(color, dtype=np.float32)
    sub[m] = sub[m] * (1.0 - alpha) + c * alpha
    # White mask outline
    pad = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    edge = m & (~eroded)
    sub[edge] = np.array([255, 255, 255], dtype=np.float32)
    out[y0 : y0 + rh, x0 : x0 + rw] = np.clip(sub, 0, 255).astype(np.uint8)
    # Subtle dashed-style ROI border
    out[y0 : y0 + 2, x0 : x0 + rw] = (230, 230, 230)
    out[y0 + rh - 2 : y0 + rh, x0 : x0 + rw] = (230, 230, 230)
    out[y0 : y0 + rh, x0 : x0 + 2] = (230, 230, 230)
    out[y0 : y0 + rh, x0 + rw - 2 : x0 + rw] = (230, 230, 230)
    return out


def main():
    with open(OUT_DIR / "lab5_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    exp3 = res["exp3_rain_video"]
    tl_src = exp3["timelines"]["A3_Source_Only"]
    tl_cot = exp3["timelines"]["CoTTA_Full"]
    masks_npz = np.load(OUT_DIR / "rain_masks.npz")
    m_src = masks_npz["A3_Source_Only"]
    m_cot = masks_npz["CoTTA_Full"]
    n_frames = len(tl_src)

    # Raw rain.mov is 1408x1872 -> scale to 640x850 per panel (3 panels = 1920 width!)
    pw, ph = 640, 850
    sx, sy = pw / 1408.0, ph / 1872.0
    # ROI in raw 1408x1872 was (140, 500, 1160, 580)
    roi_box = (int(round(140 * sx)), int(round(500 * sy)), int(round(1160 * sx)), int(round(580 * sy)))

    # Decode 5 FPS full frames from rain.mov via ffmpeg pipe
    dec_cmd = [
        "ffmpeg", "-v", "error", "-i", str(RAW_VIDEO),
        "-vf", f"fps=5,scale={pw}:{ph}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ]
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "1920x1080", "-r", "5", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        "-movflags", "+faststart", str(OUT_MP4)
    ]

    f_title = get_font(26, bold=True)
    f_sub = get_font(20, bold=True)
    f_hud = get_font(18, bold=False)
    f_hud_b = get_font(19, bold=True)
    f_badge = get_font(21, bold=True)

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    frame_bytes = pw * ph * 3
    idx = 0
    src_tiou_hist, cot_tiou_hist = [], []

    while idx < n_frames:
        raw = dec.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        panel_orig = np.frombuffer(raw, dtype=np.uint8).reshape((ph, pw, 3))
        panel_src = overlay_roi_on_panel(panel_orig, m_src[idx], roi_box, color=(239, 68, 68), alpha=0.45)
        panel_cot = overlay_roi_on_panel(panel_orig, m_cot[idx], roi_box, color=(16, 185, 129), alpha=0.48)

        # Compose 1920x1080 dark canvas (top header 115px + 850px video + 115px bottom HUD)
        canvas = np.full((1080, 1920, 3), (15, 23, 42), dtype=np.uint8)
        y_vid = 115
        canvas[y_vid : y_vid + ph, 0:640] = panel_orig
        canvas[y_vid : y_vid + ph, 640:1280] = panel_src
        canvas[y_vid : y_vid + ph, 1280:1920] = panel_cot
        # Crisp dividers
        canvas[y_vid : y_vid + ph, 639:641] = (71, 85, 105)
        canvas[y_vid : y_vid + ph, 1279:1281] = (71, 85, 105)

        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)

        t_sec = tl_src[idx]["time_sec"]
        if t_sec < 10.0:
            phase_txt, phase_col = "PHASE 1: DRY CLEAR (0-10s)", (16, 185, 129)
        elif t_sec < 35.0:
            phase_txt, phase_col = "PHASE 2: RAIN ONSET & WIPERS (10-35s)", (59, 130, 246)
        else:
            phase_txt, phase_col = "PHASE 3: HEAVY STORM & WET GLARE (35-60s)", (139, 92, 246)

        # Top Title Bar
        draw.text((28, 16), "Lab 5 Reproducibility: CoTTA (CVPR 2022) Live Continual Weather Adaptation on SegFormer-B0", fill=(248, 250, 252), font=f_title)
        draw.rounded_rectangle([1360, 14, 1892, 54], radius=8, fill=phase_col)
        draw.text((1378, 21), phase_txt, fill=(255, 255, 255), font=f_badge)

        # Column Headers
        draw.text((160, 72), f"Original POV (t = {t_sec:04.1f} s)", fill=(226, 232, 240), font=f_sub)
        draw.text((735, 72), "A3 Source-Only (Frozen Dry Model)", fill=(252, 165, 165), font=f_sub)
        draw.text((1350, 72), "CoTTA Full (CVPR 2022, Zero Labels)", fill=(110, 231, 183), font=f_sub)

        # Bottom Live Telemetry HUD (strictly aligned within each 640px panel column)
        if idx > 0:
            src_tiou_hist.append(tl_src[idx]["temporal_iou"])
            cot_tiou_hist.append(tl_cot[idx]["temporal_iou"])
        s_roll = float(np.mean(src_tiou_hist[-15:])) if src_tiou_hist else 1.0
        c_roll = float(np.mean(cot_tiou_hist[-15:])) if cot_tiou_hist else 1.0
        aug_on = "ON (6-view)" if tl_cot[idx]["aug_used"] else "OFF (1-view)"

        draw.text((24, 988), f"Stream: rain.mov @ 5 FPS  |  Frame {idx + 1:03d}/{n_frames}  |  0 Labels", fill=(226, 232, 240), font=f_hud_b)
        draw.text((24, 1024), "Post-Storm Dry POV Retention: CoTTA 0.901 (-0.001) vs NoRst 0.893", fill=(148, 163, 184), font=f_hud)

        draw.text((664, 988), f"3s Rolling Temp. Consistency IoU:  {s_roll:.3f}", fill=(252, 165, 165), font=f_hud_b)
        draw.text((664, 1024), f"Heavy Storm Avg: 0.609  |  Road Share: {tl_src[idx]['road_area_pct']:4.1f}%", fill=(203, 213, 225), font=f_hud)

        draw.text((1304, 988), f"3s Rolling Temp. Consistency IoU:  {c_roll:.3f}  ({c_roll - s_roll:+.3f})", fill=(110, 231, 183), font=f_hud_b)
        draw.text((1304, 1024), f"Heavy Storm Avg: 0.657 (+4.8%)  |  Aug-Gate: {aug_on}", fill=(203, 213, 225), font=f_hud)

        enc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
        idx += 1

    dec.stdout.close()
    enc.stdin.close()
    dec.wait()
    enc.wait()
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Rendered {OUT_MP4} ({idx} frames, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
