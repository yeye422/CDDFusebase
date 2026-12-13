"""CST-Fuse V3 fusion, source-reconstruction, and range losses."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .cst_spirl import sobel
from .cst_wavelet import HaarDWT2D


class SourceReconstructionHead(nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def gradient_magnitude(image: torch.Tensor) -> torch.Tensor:
    gx, gy = sobel(image)
    return (gx.square() + gy.square() + 1e-8).sqrt()


class RealFusionLoss(nn.Module):
    """Historical intensity + 10*gradient protocol for the clean F00 path."""

    def forward(
        self, optical: torch.Tensor, sar: torch.Tensor, fused: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        intensity_target = torch.maximum(optical, sar)
        gradient_target = torch.maximum(
            gradient_magnitude(optical), gradient_magnitude(sar)
        )
        intensity = F.l1_loss(fused, intensity_target)
        gradient = F.l1_loss(gradient_magnitude(fused), gradient_target)
        return {"intensity": intensity, "gradient": gradient, "total": intensity + 10 * gradient}


class SourceReconstructionLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dwt = HaarDWT2D()

    def forward(self, source: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
        source_l1 = self.dwt(source)
        source_l2 = self.dwt(source_l1.ll)
        recon_l1 = self.dwt(reconstructed)
        recon_l2 = self.dwt(recon_l1.ll)
        wavelet = (
            F.l1_loss(source_l2.ll, recon_l2.ll)
            + F.l1_loss(source_l2.high, recon_l2.high)
            + F.l1_loss(source_l1.high, recon_l1.high)
        )
        return F.l1_loss(source, reconstructed) + 0.5 * wavelet


def range_loss(preclamp: torch.Tensor) -> torch.Tensor:
    return F.relu(-preclamp).abs().mean() + F.relu(preclamp - 1).abs().mean()
