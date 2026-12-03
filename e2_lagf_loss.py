"""Local Sobel fidelity in the original E2 gradient budget."""

import torch
from torch.nn import functional as F

from train_direct_fusion import DirectFusionLosses


WINDOW = 5
ALPHA = .5


def local_average(image, valid, support):
    weighted = F.avg_pool2d(image * valid, WINDOW, stride=1, padding=WINDOW // 2)
    return weighted / torch.where(support > 0, support, 1.)


def local_targets(optical_amplitude, sar_amplitude, valid):
    support = F.avg_pool2d(valid, WINDOW, stride=1, padding=WINDOW // 2)
    before = local_average(torch.maximum(optical_amplitude, sar_amplitude), valid, support)
    after = torch.maximum(local_average(optical_amplitude, valid, support),
                          local_average(sar_amplitude, valid, support))
    return before, after, support


class LocalGradientFidelity(DirectFusionLosses):
    def __init__(self, kind):
        super().__init__()
        if kind not in ("G0", "LAGF-A", "LAGF-B"):
            raise ValueError(f"Unknown gradient fidelity objective: {kind}")
        self.kind = kind

    def fusion(self, optical, sar, fused, valid, gradient_weight):
        if self.kind == "G0":
            return super().fusion(optical, sar, fused, valid, gradient_weight)
        with torch.autocast(fused.device.type, enabled=False):
            optical, sar, fused = optical.float(), sar.float(), fused.float()
            mask = (valid > .5).float()
            intensity = F.l1_loss(fused, torch.where(mask.bool(), torch.maximum(optical, sar), optical))
            optical_amplitude, sar_amplitude, fused_amplitude = (self.sobel(image) for image in (optical, sar, fused))
            pixel_target = torch.where(mask.bool(), torch.maximum(optical_amplitude, sar_amplitude), optical_amplitude)
            pixel = F.l1_loss(fused_amplitude, pixel_target)
            before, after, support = local_targets(optical_amplitude, sar_amplitude, mask)
            aggregate = local_average(fused_amplitude, mask, support)
            target = before if self.kind == "LAGF-A" else after
            local = ((aggregate - target).abs() * mask).sum() / mask.sum().clamp_min(1)
            gradient = (1 - ALPHA) * pixel + ALPHA * local
        return intensity + float(gradient_weight) * gradient, intensity, gradient
