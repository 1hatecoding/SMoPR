"""Clean, self-contained PyTorch implementation of Test-Time Adaptation (TTA) methods
for Lab 5 Reproducibility Study:

  1. SourceOnlyAdapter : Frozen baseline (no test-time weight updates).
  2. TENTAdapter       : Wang et al., "Tent: Fully Test-Time Adaptation by Entropy
                         Minimization" (ICLR 2021). Updates normalization affine params
                         (BatchNorm2d / LayerNorm) by minimizing binary Shannon entropy.
  3. CoTTAAdapter      : Wang et al., "Continual Test-Time Domain Adaptation"
                         (CVPR 2022, arXiv:2203.13591). Combines:
                           (a) Weight-averaged EMA Teacher (Eq. 3, alpha = 0.999)
                           (b) Confidence-gated multi-scale + flip augmentation-averaged
                               pseudo-labels (Eq. 2)
                           (c) Soft cross-entropy student-teacher consistency (Eq. 1)
                           (d) Stochastic restoration to source weights theta_0 (Eq. 4, p = 0.01)

Designed specifically for binary road segmentation with SegFormer-B0 (3.71M params).
"""

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def binary_entropy_from_probs(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Pixelwise binary Shannon entropy H(p) = -(p log p + (1-p) log(1-p)) in nats."""
    p = probs.clamp(eps, 1.0 - eps)
    return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))


def binary_confidence(probs: torch.Tensor) -> float:
    """Mean pixelwise max-class confidence max(p, 1-p) in [0.5, 1.0]."""
    conf = torch.maximum(probs, 1.0 - probs)
    return float(conf.mean().item())


def road_zone_confidence(probs: torch.Tensor) -> float:
    """Mean confidence over uncertain/road-relevant pixels (0.05 < p < 0.95 or p >= 0.5).
    Avoids background-dominance bias in binary segmentation where ~85% of pixels are sky/cabin."""
    active = (probs >= 0.10) & (probs <= 0.90)
    if active.sum() < 64:
        return binary_confidence(probs)
    conf = torch.maximum(probs[active], 1.0 - probs[active])
    return float(conf.mean().item())


class BaseTTAAdapter:
    """Unified interface for online streaming TTA evaluation."""

    def __init__(self, model: nn.Module, device: torch.device):
        self.device = device
        self.model = copy.deepcopy(model).to(device)
        self.steps = 0
        self.aug_triggers = 0

    def predict_and_adapt(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Processes a single [1, 3, H, W] frame online.
        Returns: (probs [1, 1, H, W] in [0, 1], diagnostics dict)."""
        raise NotImplementedError

    @torch.no_grad()
    def predict_eval_only(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluates the current adapted model WITHOUT modifying weights (e.g. forgetting check)."""
        eval_net = self.get_eval_model()
        was_training = eval_net.training
        eval_net.eval()
        logits = eval_net(x.to(self.device))
        probs = torch.sigmoid(logits)
        if was_training:
            eval_net.train()
        return probs

    def get_eval_model(self) -> nn.Module:
        return self.model


class SourceOnlyAdapter(BaseTTAAdapter):
    """Frozen source model — zero test-time adaptation."""

    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__(model, device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def predict_and_adapt(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        x = x.to(self.device)
        logits = self.model(x)
        probs = torch.sigmoid(logits)
        ent = float(binary_entropy_from_probs(probs).mean().item())
        self.steps += 1
        return probs.detach(), {"entropy": ent, "aug_used": 0.0, "src_conf": binary_confidence(probs)}


class TENTAdapter(BaseTTAAdapter):
    """TENT (Wang et al., ICLR 2021): Entropy Minimization on Normalization Layers.

    Note on Vision Transformer (SegFormer-B0):
      SegFormer contains LayerNorm across all 4 MiT-B0 stages + BatchNorm2d in the MLP decode head.
      Following TENT, only normalization affine parameters (weight & bias) are optimized,
      while BatchNorm2d uses current-frame spatial statistics (64x128 = 8192 spatial samples).
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        lr: float = 1e-3,
        steps_per_frame: int = 1,
    ):
        super().__init__(model, device)
        self.steps_per_frame = steps_per_frame
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        norm_params: List[nn.Parameter] = []
        self.bn_modules: List[nn.BatchNorm2d] = []
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                if hasattr(m, "weight") and m.weight is not None:
                    m.weight.requires_grad = True
                    norm_params.append(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    m.bias.requires_grad = True
                    norm_params.append(m.bias)
            if isinstance(m, nn.BatchNorm2d):
                # TENT uses test-batch spatial statistics without corrupting running stats permanently
                m.train()
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
                self.bn_modules.append(m)

        self.trainable_param_count = sum(p.numel() for p in norm_params)
        self.optimizer = torch.optim.Adam(norm_params, lr=lr, betas=(0.9, 0.999))

    def predict_and_adapt(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        x = x.to(self.device)
        probs = None
        ent_val = 0.0
        for _ in range(self.steps_per_frame):
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            probs = torch.sigmoid(logits)
            loss = binary_entropy_from_probs(probs).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], max_norm=1.0
            )
            self.optimizer.step()
            ent_val = float(loss.item())

        self.steps += 1
        return probs.detach(), {"entropy": ent_val, "aug_used": 0.0, "src_conf": binary_confidence(probs.detach())}

    @torch.no_grad()
    def predict_eval_only(self, x: torch.Tensor) -> torch.Tensor:
        # Keep BN modules in batch-stat mode since running stats were disabled per TENT
        logits = self.model(x.to(self.device))
        return torch.sigmoid(logits)


class CoTTAAdapter(BaseTTAAdapter):
    """CoTTA (Wang et al., CVPR 2022): Continual Test-Time Domain Adaptation.

    Exact architectural components reproduced on SegFormer-B0:
      1. Frozen Source Anchor f_{theta_0} for confidence gating & stochastic restoration.
      2. EMA Weight-Averaged Teacher f_{theta'} updated as theta' <- alpha*theta' + (1-alpha)*theta.
      3. Multi-scale + horizontal flip augmentation-averaged pseudo-labels y_tilde
         (scales: [0.85, 1.0, 1.15] x [orig, hflip] = 6 views, matching CoTTA SegFormer).
      4. Soft binary cross-entropy consistency loss between student and teacher pseudo-label.
      5. Stochastic weight restoration: after each step, restore each parameter element to
         theta_0 with Bernoulli probability p_rst (default 0.01) to prevent error accumulation
         and catastrophic forgetting over long continual streams.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        lr: float = 1e-4,
        ema_alpha: float = 0.999,
        rst_prob: float = 0.01,
        ap_threshold: float = 0.96,
        use_aug_avg: bool = True,
        aug_scales: Tuple[float, ...] = (0.85, 1.0, 1.15),
        seed: int = 42,
    ):
        super().__init__(model, device)
        self.ema_alpha = ema_alpha
        self.rst_prob = rst_prob
        self.ap_threshold = ap_threshold
        self.use_aug_avg = use_aug_avg
        self.aug_scales = aug_scales

        # Student network (self.model): eval() keeps Dropout off and BN stable at B=1,
        # while all weights remain trainable (exact CoTTA SegFormer protocol).
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = True

        # EMA Teacher (no gradients)
        self.teacher = copy.deepcopy(self.model).to(device)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        # Frozen Source Anchor (theta_0) for confidence gating + stochastic restoration
        self.anchor = copy.deepcopy(self.model).to(device)
        self.anchor.eval()
        for p in self.anchor.parameters():
            p.requires_grad = False

        self.source_state: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in self.anchor.state_dict().items()
        }
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, betas=(0.9, 0.999))
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(seed)

    @torch.no_grad()
    def _teacher_aug_predict(self, x: torch.Tensor) -> torch.Tensor:
        """Multi-scale + horizontal-flip augmentation-averaged teacher prediction (Eq. 2)."""
        _, _, h, w = x.shape
        acc = torch.zeros((x.shape[0], 1, h, w), device=self.device, dtype=torch.float32)
        count = 0
        for s in self.aug_scales:
            if abs(s - 1.0) < 1e-4:
                xs = x
            else:
                sh = max(32, int(round(h * s / 32.0)) * 32)
                sw = max(32, int(round(w * s / 32.0)) * 32)
                xs = F.interpolate(x, size=(sh, sw), mode="bilinear", align_corners=False)

            for do_flip in (False, True):
                xv = torch.flip(xs, dims=[3]) if do_flip else xs
                p = torch.sigmoid(self.teacher(xv))
                if do_flip:
                    p = torch.flip(p, dims=[3])
                if p.shape[2:] != (h, w):
                    p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
                acc += p
                count += 1
        return acc / float(count)

    @torch.no_grad()
    def _update_ema_teacher(self) -> None:
        """Eq. 3: theta_teacher <- alpha * theta_teacher + (1 - alpha) * theta_student."""
        a = self.ema_alpha
        for pt, ps in zip(self.teacher.parameters(), self.model.parameters()):
            pt.data.mul_(a).add_(ps.data, alpha=1.0 - a)

    @torch.no_grad()
    def _stochastic_restore(self) -> None:
        """Eq. 4: Independently restore each student parameter element to theta_0 with prob p_rst."""
        if self.rst_prob <= 0.0:
            return
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            mask = (torch.rand(param.shape, device=param.device, generator=self.rng) < self.rst_prob).to(param.dtype)
            src = self.source_state[name]
            param.data.mul_(1.0 - mask).add_(src * mask)

    def predict_and_adapt(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        x = x.to(self.device)

        # 1. Source anchor confidence check (gating augmentation averaging)
        with torch.no_grad():
            src_probs = torch.sigmoid(self.anchor(x))
            src_conf = binary_confidence(src_probs)

            use_aug_now = self.use_aug_avg and (src_conf < self.ap_threshold)
            if use_aug_now:
                y_tilde = self._teacher_aug_predict(x)
                self.aug_triggers += 1
            else:
                y_tilde = torch.sigmoid(self.teacher(x))

        # 2. Student forward + soft BCE consistency loss against EMA teacher pseudo-label (Eq. 1)
        self.optimizer.zero_grad(set_to_none=True)
        student_logits = self.model(x)
        loss = F.binary_cross_entropy_with_logits(student_logits, y_tilde.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        # 3. EMA Teacher update (Eq. 3) + Stochastic Restoration (Eq. 4)
        self._update_ema_teacher()
        self._stochastic_restore()

        self.steps += 1
        ent = float(binary_entropy_from_probs(y_tilde).mean().item())
        return y_tilde.detach(), {
            "entropy": ent,
            "aug_used": 1.0 if use_aug_now else 0.0,
            "src_conf": src_conf,
        }

    def get_eval_model(self) -> nn.Module:
        # CoTTA outputs predictions via the weight-averaged EMA teacher
        return self.teacher
