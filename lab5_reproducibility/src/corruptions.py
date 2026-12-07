"""Deterministic corruption suite (CamVid-C) for Lab 5 Continual TTA reproduction.

Implements four realistic autonomous-driving visual domain shifts applied
on [0, 1] RGB numpy arrays with fixed deterministic seeds per frame index:
  1. gaussian_noise : Heavy low-light sensor noise (sigma = 0.22)
  2. motion_blur    : High-speed horizontal camera shake (kernel = 17 px)
  3. rain_dark      : Night/storm darkening (gamma = 2.1) + slanted rain streaks + wet haze
  4. heavy_fog      : Dense atmospheric veiling + low-contrast washout
"""

import numpy as np
from PIL import Image, ImageFilter


def _motion_blur_horiz(arr: np.ndarray, ksize: int = 17) -> np.ndarray:
    """Fast deterministic horizontal motion blur via uniform box kernel."""
    pad = ksize // 2
    padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    # Cumulative sum trick for exact O(H*W*C) 1D box convolution
    cs = np.cumsum(padded, axis=1, dtype=np.float64)
    cs = np.concatenate([np.zeros((arr.shape[0], 1, arr.shape[2]), dtype=np.float64), cs], axis=1)
    out = (cs[:, ksize:, :] - cs[:, :-ksize, :]) / float(ksize)
    return out.astype(np.float32)


def apply_corruption(img_pil: Image.Image, corruption: str, frame_idx: int) -> Image.Image:
    """Applies a deterministic corruption to a PIL RGB image."""
    if corruption == "clean":
        return img_pil.copy()

    rng = np.random.default_rng(10000 + frame_idx * 97 + sum(ord(c) for c in corruption))
    arr = np.asarray(img_pil, dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    if corruption == "gaussian_noise":
        noise = rng.normal(0.0, 0.22, size=arr.shape).astype(np.float32)
        out = np.clip(arr + noise, 0.0, 1.0)

    elif corruption == "motion_blur":
        # Severity-5 horizontal motion blur + camera shake defocus (bumpy high-speed driving)
        out = _motion_blur_horiz(arr, ksize=31)
        pil_tmp = Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8))
        pil_tmp = pil_tmp.filter(ImageFilter.GaussianBlur(radius=2.2))
        return pil_tmp

    elif corruption == "rain_dark":
        # 1. Stormy darkening & cool desaturated shift (mimicking heavy overcast rain)
        dark = np.power(np.clip(arr, 1e-5, 1.0), 2.15)
        dark[..., 0] *= 0.88  # cooler tint
        dark[..., 1] *= 0.94
        dark[..., 2] *= 1.04
        # 2. Slanted rain streaks + blurred windshield droplets
        streaks = np.zeros((h, w), dtype=np.float32)
        n_streaks = 280
        ys = rng.integers(0, h - 18, size=n_streaks)
        xs = rng.integers(0, w - 8, size=n_streaks)
        lengths = rng.integers(10, 22, size=n_streaks)
        alphas = rng.uniform(0.22, 0.55, size=n_streaks)
        for y0, x0, ln, a in zip(ys, xs, lengths, alphas):
            for k in range(ln):
                yy = min(h - 1, y0 + k)
                xx = min(w - 1, x0 + k // 3)
                streaks[yy, xx] = max(streaks[yy, xx], a)
        # Soften streaks slightly + add specular wet glare band
        streak_img = Image.fromarray((streaks * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.7))
        streaks_f = np.asarray(streak_img, dtype=np.float32)[..., None] / 255.0
        # Add subtle wet specular blur + sensor grain
        noise = rng.normal(0.0, 0.045, size=arr.shape).astype(np.float32)
        out = np.clip(dark * (1.0 - 0.55 * streaks_f) + 0.92 * streaks_f + noise, 0.0, 1.0)

    elif corruption == "heavy_fog":
        # Severity-5 dense mountain fog: strong atmospheric veil + severe contrast loss + scattering blur
        pil_blur = img_pil.filter(ImageFilter.GaussianBlur(radius=2.0))
        arr_b = np.asarray(pil_blur, dtype=np.float32) / 255.0
        grid_h, grid_w = 12, 24
        coarse = rng.uniform(0.68, 0.94, size=(grid_h, grid_w)).astype(np.float32)
        fog_map = np.asarray(
            Image.fromarray((coarse * 255.0).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        # Denser fog toward horizon (upper-middle of frame)
        y_grad = np.linspace(1.08, 0.85, h, dtype=np.float32)[:, None]
        alpha = np.clip(fog_map * y_grad * 0.92, 0.62, 0.90)[..., None]
        veil_color = np.array([0.86, 0.88, 0.90], dtype=np.float32)[None, None, :]
        # Compress dynamic range + blend into dense veil + subtle scattering noise
        arr_lowc = 0.5 + (arr_b - 0.5) * 0.55
        noise = rng.normal(0.0, 0.02, size=arr.shape).astype(np.float32)
        out = np.clip(arr_lowc * (1.0 - alpha) + veil_color * alpha + noise, 0.0, 1.0)

    else:
        raise ValueError(f"Unknown corruption: {corruption}")

    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


CORRUPTION_SEQUENCE = [
    ("gaussian_noise", "Gaussian Noise"),
    ("motion_blur", "Motion Blur"),
    ("rain_dark", "Rain & Low-Light"),
    ("heavy_fog", "Heavy Fog"),
]
