"""Gradient fidelity penalties on the original E2 Sobel target."""

import torch
from torch.nn import functional as F

from train_direct_fusion import DirectFusionLosses


class GradientTolerance(DirectFusionLosses):
    def __init__(self, kind, lower=0., upper=0.):
        super().__init__()
        self.kind, self.lower, self.upper = kind, float(lower), float(upper)
        if (kind not in ("G0", "G1", "G2", "G3") or min(self.lower, self.upper) < 0
                or not torch.isfinite(torch.tensor([self.lower, self.upper])).all()):
            raise ValueError("Invalid Sobel penalty specification")

    def target(self, optical, sar, valid):
        optical, sar = self.sobel(optical.float()), self.sobel(sar.float())
        return torch.where(valid > .5, torch.maximum(optical, sar), optical)

    def penalty(self, amplitude, target):
        if self.kind == "G0":
            return F.l1_loss(amplitude, target)
        if self.kind == "G1":
            return F.smooth_l1_loss(amplitude, target, beta=self.upper)
        if self.kind == "G2":
            return F.relu((amplitude - target).abs() - self.upper).mean()
        return (F.relu((target - self.lower).clamp_min(0) - amplitude)
                + F.relu(amplitude - (target + self.upper))).mean()

    def fusion(self, optical, sar, fused, valid, gradient_weight):
        with torch.autocast(fused.device.type, enabled=False):
            optical, sar, fused = optical.float(), sar.float(), fused.float()
            target = torch.where(valid > .5, torch.maximum(optical, sar), optical)
            intensity = F.l1_loss(fused, target)
            gradient = self.penalty(self.sobel(fused), self.target(optical, sar, valid))
        return intensity + float(gradient_weight) * gradient, intensity, gradient
