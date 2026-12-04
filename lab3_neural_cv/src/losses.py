"""Loss functions for binary road surface segmentation (imbalanced pixel classes)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class BCELossWrapper(nn.Module):
    """Baseline pixel-wise Binary Cross-Entropy loss."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets)


class BCEDiceLoss(nn.Module):
    """Hybrid BCE + Soft Dice loss (handles foreground/background class imbalance)."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * self.dice(logits, targets)


class FocalDiceLoss(nn.Module):
    """Binary Focal Loss (gamma=2.0) + Soft Dice Loss for hard boundary & glare pixels."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, dice_weight: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.dice_weight = dice_weight
        self.dice = SoftDiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal = (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()
        return (1.0 - self.dice_weight) * focal + self.dice_weight * self.dice(logits, targets)


def build_loss(name: str) -> nn.Module:
    name = name.lower()
    if name == "bce":
        return BCELossWrapper()
    if name == "bce_dice":
        return BCEDiceLoss(0.5, 0.5)
    if name == "focal_dice":
        return FocalDiceLoss(alpha=0.25, gamma=2.0, dice_weight=0.5)
    raise ValueError(f"Unknown loss: {name}")
