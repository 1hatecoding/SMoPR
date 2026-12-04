"""Modern neural segmentation architectures for Lab 3:
1. Variant A (Custom CNN from scratch): ResAttentionUNet (Residual blocks + ASPP bottleneck + Attention Gates).
2. Variant B (Vision Transformer): SegFormer-B0 (Hierarchical MiT-B0 Transformer encoder + All-MLP decoder).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


# ============================================================================
# Architecture A (Custom CNN): Residual Attention U-Net with ASPP Bottleneck
# ============================================================================

class ResidualBlock(nn.Module):
    """Two 3x3 Conv-BN-SiLU layers with a 1x1 projection residual shortcut."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class ASPPBottleneck(nn.Module):
    """Atrous Spatial Pyramid Pooling for multi-scale road geometry context."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch // 4
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.b4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(mid * 4, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.15),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        p4 = F.interpolate(self.b4(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), p4], dim=1))


class AttentionGate(nn.Module):
    """Additive Attention Gate (Oktay et al., 2018) suppressing irrelevant skip features."""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.W_x = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1, bias=True), nn.Sigmoid())
        self.act = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
        alpha = self.psi(self.act(self.W_g(g) + self.W_x(x)))
        return x * alpha


class ResAttentionUNet(nn.Module):
    """Custom Residual U-Net with optional Attention Gates + ASPP Bottleneck (~3.1M params)."""

    def __init__(self, base_ch: int = 32, use_attention: bool = True, use_aspp: bool = True):
        super().__init__()
        self.use_attention = use_attention
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.enc1 = ResidualBlock(3, c1)
        self.enc2 = ResidualBlock(c1, c2)
        self.enc3 = ResidualBlock(c2, c3, dropout=0.05)
        self.enc4 = ResidualBlock(c3, c4, dropout=0.10)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ASPPBottleneck(c4, c4) if use_aspp else ResidualBlock(c4, c4, dropout=0.10)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.att3 = AttentionGate(c3, c3, c3 // 2) if use_attention else None
        self.dec3 = ResidualBlock(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(c2, c2, c2 // 2) if use_attention else None
        self.dec2 = ResidualBlock(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.att1 = AttentionGate(c1, c1, c1 // 2) if use_attention else None
        self.dec1 = ResidualBlock(c1 * 2, c1)

        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(e4)

        d3 = self.up3(b)
        s3 = self.att3(d3, e3) if self.use_attention else e3
        d3 = self.dec3(torch.cat([d3, s3], dim=1))

        d2 = self.up2(d3)
        s2 = self.att2(d2, e2) if self.use_attention else e2
        d2 = self.dec2(torch.cat([d2, s2], dim=1))

        d1 = self.up1(d2)
        s1 = self.att1(d1, e1) if self.use_attention else e1
        d1 = self.dec1(torch.cat([d1, s1], dim=1))

        return self.head(d1)


# ============================================================================
# Architecture B (Vision Transformer): HuggingFace SegFormer-B0 (~3.7M params)
# ============================================================================

class SegFormerRoad(nn.Module):
    """Hierarchical Vision Transformer (SegFormer-B0) adapted for binary road segmentation."""

    def __init__(self, pretrained_name: str = "nvidia/mit-b0"):
        super().__init__()
        self.pretrained_name = pretrained_name
        self.net = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_name,
            num_labels=1,
            ignore_mismatched_sizes=True,
        )

    def set_encoder_trainable(self, trainable: bool) -> None:
        for p in self.net.segformer.parameters():
            p.requires_grad = trainable

    def param_groups(self, base_lr: float, encoder_lr_mult: float = 0.2):
        enc_params = [p for p in self.net.segformer.parameters() if p.requires_grad]
        dec_params = [p for p in self.net.decode_head.parameters() if p.requires_grad]
        groups = []
        if enc_params:
            groups.append({"params": enc_params, "lr": base_lr * encoder_lr_mult})
        if dec_params:
            groups.append({"params": dec_params, "lr": base_lr})
        return groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(pixel_values=x).logits  # [B, 1, H/4, W/4]
        return F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
