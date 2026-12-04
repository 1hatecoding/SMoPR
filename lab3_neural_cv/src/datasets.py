"""Datasets and Train-Only adaptive augmentation pipelines for Lab 3:
- Source Domain: CamVid (official 367 train / 101 val / 233 test splits, binary Road class).
- Target Domain: Mountain-POV-Road-43 (chronological 24 train / 6 val / 13 held-out test,
  matching Lab 1's exact 13-frame test split for 1-to-1 comparison with C++ SLIC+RAG).
"""

import pathlib
import random
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Resolution (H=256, W=512): exact 2:1 aspect ratio matching Mountain-POV-Road-43 (320x640)
# and divisible by 32 for both ResAttentionUNet and SegFormer-B0.
DEFAULT_SIZE = (256, 512)


class SynchronizedAugment:
    """Domain-aware augmentations applied STRICTLY to training pairs (never Val/Test!)."""

    def __init__(self, strong: bool = True):
        self.strong = strong
        self.color_jitter = T.ColorJitter(
            brightness=0.35 if strong else 0.2,
            contrast=0.30 if strong else 0.2,
            saturation=0.25 if strong else 0.15,
            hue=0.05,
        )

    def __call__(self, img: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        # 1. Random horizontal flip
        if random.random() < 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)

        # 2. Random affine (head tilt / camera jitter / slight zoom)
        if random.random() < 0.75:
            angle = random.uniform(-8.0, 8.0) if self.strong else random.uniform(-5.0, 5.0)
            max_dx = int(0.06 * img.width)
            max_dy = int(0.06 * img.height)
            tx = random.randint(-max_dx, max_dx)
            ty = random.randint(-max_dy, max_dy)
            scale = random.uniform(0.88, 1.12)
            img = TF.affine(img, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0, 0.0],
                            interpolation=TF.InterpolationMode.BILINEAR, fill=0)
            mask = TF.affine(mask, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0, 0.0],
                             interpolation=TF.InterpolationMode.NEAREST, fill=0)

        # 3. Photometric jitter (lighting, weather, windshield tint robustness — image only!)
        if random.random() < 0.8:
            img = self.color_jitter(img)

        return img, mask


def pair_to_tensors(
    img: Image.Image,
    mask_np: np.ndarray,
    size: Tuple[int, int],
    augmenter=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h, w = size
    img_r = img.resize((w, h), Image.Resampling.BILINEAR)
    mask_pil = Image.fromarray((mask_np.astype(np.uint8) * 255), mode="L").resize(
        (w, h), Image.Resampling.NEAREST
    )

    if augmenter is not None:
        img_r, mask_pil = augmenter(img_r, mask_pil)

    img_t = TF.to_tensor(img_r)
    img_t = TF.normalize(img_t, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    mask_t = (TF.to_tensor(mask_pil) > 0.5).float()  # [1, H, W] in {0.0, 1.0}
    return img_t, mask_t


class CamVidRoadDataset(Dataset):
    """Official CamVid dataset (SegNet-Tutorial 11-class encoding; class ID 3 = Road)."""

    ROAD_CLASS_ID = 3

    def __init__(
        self,
        camvid_root: pathlib.Path,
        split: str = "train",
        size: Tuple[int, int] = DEFAULT_SIZE,
        augment: bool = False,
    ):
        assert split in ("train", "val", "test")
        if split != "train":
            assert not augment, "Data leakage guard: never augment val/test!"

        self.img_dir = camvid_root / split
        self.ann_dir = camvid_root / f"{split}annot"
        self.files = sorted(self.img_dir.glob("*.png"))
        assert len(self.files) > 0, f"No PNG images found in {self.img_dir}"
        self.size = size
        self.augmenter = SynchronizedAugment(strong=True) if augment else None
        # Preload resized RGB & binary masks in RAM once to avoid repeated disk/OneDrive I/O.
        h, w = size
        self.cache = []
        for fp in self.files:
            img = Image.open(fp).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            ann = np.array(Image.open(self.ann_dir / fp.name))
            if ann.ndim == 3:
                ann = ann[:, :, 0]
            road = ((ann == self.ROAD_CLASS_ID).astype(np.uint8) * 255)
            mask_pil = Image.fromarray(road).resize((w, h), Image.Resampling.NEAREST)
            self.cache.append((img, mask_pil, fp.name))

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int):
        img_r, mask_pil, name = self.cache[idx]
        if self.augmenter is not None:
            img_r, mask_pil = self.augmenter(img_r, mask_pil)
        img_t = TF.normalize(TF.to_tensor(img_r), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mask_t = (TF.to_tensor(mask_pil) > 0.5).float()
        return img_t, mask_t, name


class POVRoadDataset(Dataset):
    """Custom Mountain-POV-Road-43 dataset with chronological Train(24) / Val(6) / Test(13) split.
    Test split (frame_040..054) is IDENTICAL to Lab 1 for direct C++ SLIC+RAG vs Neural comparison.
    """

    def __init__(
        self,
        project_root: pathlib.Path,
        split: str = "test",
        size: Tuple[int, int] = DEFAULT_SIZE,
        augment: bool = False,
    ):
        assert split in ("train", "val", "test", "dev_all")
        if split != "train":
            assert not augment, "Data leakage guard: never augment val/test!"

        frames_dir = project_root / "frames"
        masks_dir = project_root / "masks_gt"
        all_files = sorted(frames_dir.glob("*.png"))

        dev_files = [f for f in all_files if int(f.stem.split("_")[-1]) < 40]
        test_files = [f for f in all_files if int(f.stem.split("_")[-1]) >= 40]

        if split == "train":
            self.files: List[pathlib.Path] = dev_files[:24]
        elif split == "val":
            self.files = dev_files[24:]
        elif split == "dev_all":
            self.files = dev_files
        else:
            self.files = test_files

        self.masks_dir = masks_dir
        self.size = size
        self.augmenter = SynchronizedAugment(strong=True) if augment else None
        h, w = size
        self.cache = []
        for fp in self.files:
            img = Image.open(fp).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            gt = np.array(Image.open(self.masks_dir / fp.name).convert("L"))
            mask_pil = Image.fromarray(((gt >= 128).astype(np.uint8) * 255)).resize(
                (w, h), Image.Resampling.NEAREST
            )
            self.cache.append((img, mask_pil, fp.name))

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int):
        img_r, mask_pil, name = self.cache[idx]
        if self.augmenter is not None:
            img_r, mask_pil = self.augmenter(img_r, mask_pil)
        img_t = TF.normalize(TF.to_tensor(img_r), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mask_t = (TF.to_tensor(mask_pil) > 0.5).float()
        return img_t, mask_t, name
