"""Optical-anchored attributable multi-band SAR residual reconstruction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .cst_wavelet import HaarDWT2D, HaarIDWT2D, WaveletLevel


def _inverse_sigmoid(value: float) -> float:
    return math.log(value / (1.0 - value))


class FixedBandNormalizer(nn.Module):
    """Training-set-only fixed normalization for image-domain coefficients."""

    def __init__(self, channels: int, zero_anchor: bool = False) -> None:
        super().__init__()
        self.zero_anchor = zero_anchor
        self.register_buffer("mean", torch.zeros(1, channels, 1, 1))
        self.register_buffer("std", torch.ones(1, channels, 1, 1))

    @torch.no_grad()
    def set_statistics(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        mean = torch.as_tensor(mean, dtype=self.mean.dtype).reshape_as(self.mean)
        std = torch.as_tensor(std, dtype=self.std.dtype).reshape_as(self.std)
        if (std <= 0).any():
            raise ValueError("Coefficient standard deviations must be positive")
        self.mean.copy_(mean)
        self.std.copy_(std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = (x - self.mean) / self.std.clamp_min(1e-6)
        if self.zero_anchor:
            normalized = normalized - (-self.mean) / self.std.clamp_min(1e-6)
        return normalized


class MultiBandResidualHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 48, 1),
            nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1, groups=48),
            nn.GELU(),
            nn.Conv2d(48, out_channels, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class BoundedResidualScale(nn.Module):
    """rho = q95 * gamma, with gamma constrained to [0.25, 2]."""

    def __init__(self, channels: int, q95: float = 0.25) -> None:
        super().__init__()
        self.register_buffer("q95", torch.full((1, channels, 1, 1), q95))
        initial = (1.0 - 0.25) / (2.0 - 0.25)
        self.gamma_logit = nn.Parameter(
            torch.full((1, channels, 1, 1), _inverse_sigmoid(initial))
        )

    @torch.no_grad()
    def set_q95(self, q95: torch.Tensor) -> None:
        q95 = torch.as_tensor(q95, dtype=self.q95.dtype).reshape_as(self.q95)
        if (q95 <= 0).any():
            raise ValueError("q95 values must be positive")
        self.q95.copy_(q95)

    def forward(self, raw_difference: torch.Tensor) -> torch.Tensor:
        gamma = 0.25 + 1.75 * torch.sigmoid(self.gamma_logit)
        return self.q95 * gamma * torch.tanh(raw_difference)


@dataclass
class OARResult:
    preclamp: torch.Tensor
    fused: torch.Tensor
    sar_contribution: torch.Tensor
    residuals: dict[str, torch.Tensor]
    actual_raw: dict[str, torch.Tensor]
    null_raw: dict[str, torch.Tensor]


class OpticalAnchoredReconstruction(nn.Module):
    """Predict actual-minus-null SAR residuals and synthesize by exact IDWT."""

    def __init__(self, feature_channels: int = 64) -> None:
        super().__init__()
        level2_channels = feature_channels * 3 + 8
        level1_channels = feature_channels * 3 + 6 + level2_channels
        self.ll2_head = MultiBandResidualHead(level2_channels, 1)
        self.h2_head = MultiBandResidualHead(level2_channels, 3)
        self.h1_head = MultiBandResidualHead(level1_channels, 3)
        self.ll2_scale = BoundedResidualScale(1)
        self.h2_scale = BoundedResidualScale(3)
        self.h1_scale = BoundedResidualScale(3)
        self.optical_ll2_norm = FixedBandNormalizer(1)
        self.optical_h2_norm = FixedBandNormalizer(3)
        self.optical_h1_norm = FixedBandNormalizer(3)
        self.sar_ll2_norm = FixedBandNormalizer(1, zero_anchor=True)
        self.sar_h2_norm = FixedBandNormalizer(3, zero_anchor=True)
        self.sar_h1_norm = FixedBandNormalizer(3, zero_anchor=True)
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()

    @staticmethod
    def _high(level: WaveletLevel) -> torch.Tensor:
        if level.high.shape[1] != 1:
            raise ValueError("Image-domain wavelets must be single-channel")
        return level.high[:, 0]

    def image_coefficients(self, image: torch.Tensor):
        level1 = self.dwt(image)
        level2 = self.dwt(level1.ll)
        return level1, level2

    def set_band_statistics(self, statistics: dict[str, dict[str, list[float]]]) -> None:
        for source in ("optical", "sar"):
            for band in ("ll2", "h2", "h1"):
                values = statistics[source][band]
                getattr(self, f"{source}_{band}_norm").set_statistics(
                    values["mean"], values["std"]
                )
        for band in ("ll2", "h2", "h1"):
            getattr(self, f"{band}_scale").set_q95(statistics["optical"][band]["q95"])

    def forward(
        self,
        optical: torch.Tensor,
        sar: torch.Tensor,
        optical_features: tuple[torch.Tensor, torch.Tensor],
        sar_features: tuple[torch.Tensor, torch.Tensor],
        relations: tuple[torch.Tensor, torch.Tensor],
        clamp: bool = False,
    ) -> OARResult:
        optical_l1, optical_l2 = self.image_coefficients(optical)
        sar_l1, sar_l2 = self.image_coefficients(sar)
        uo1, uo2 = optical_features
        us1, us2 = sar_features
        relation1, relation2 = relations

        optical_h1 = self._high(optical_l1)
        optical_h2 = self._high(optical_l2)
        sar_h1 = self._high(sar_l1)
        sar_h2 = self._high(sar_l2)
        optical_l2_coeffs = torch.cat(
            (
                self.optical_ll2_norm(optical_l2.ll),
                self.optical_h2_norm(optical_h2),
            ),
            dim=1,
        )
        sar_l2_coeffs = torch.cat(
            (self.sar_ll2_norm(sar_l2.ll), self.sar_h2_norm(sar_h2)), dim=1
        )
        actual_l2 = torch.cat(
            (uo2, us2, relation2, optical_l2_coeffs, sar_l2_coeffs), dim=1
        )
        null_l2 = torch.cat(
            (uo2, torch.zeros_like(us2), torch.zeros_like(relation2),
             optical_l2_coeffs, torch.zeros_like(sar_l2_coeffs)),
            dim=1,
        )

        optical_l1_coeffs = self.optical_h1_norm(optical_h1)
        sar_l1_coeffs = self.sar_h1_norm(sar_h1)
        actual_l1 = torch.cat(
            (
                uo1,
                us1,
                relation1,
                optical_l1_coeffs,
                sar_l1_coeffs,
                F.interpolate(actual_l2, size=uo1.shape[-2:], mode="bilinear", align_corners=False),
            ),
            dim=1,
        )
        null_l1 = torch.cat(
            (
                uo1,
                torch.zeros_like(us1),
                torch.zeros_like(relation1),
                optical_l1_coeffs,
                torch.zeros_like(sar_l1_coeffs),
                F.interpolate(null_l2, size=uo1.shape[-2:], mode="bilinear", align_corners=False),
            ),
            dim=1,
        )

        actual_raw = {
            "ll2": self.ll2_head(actual_l2),
            "h2": self.h2_head(actual_l2),
            "h1": self.h1_head(actual_l1),
        }
        null_raw = {
            "ll2": self.ll2_head(null_l2),
            "h2": self.h2_head(null_l2),
            "h1": self.h1_head(null_l1),
        }
        residuals = {
            name: getattr(self, f"{name}_scale")(actual_raw[name] - null_raw[name])
            for name in ("ll2", "h2", "h1")
        }

        fused_ll1 = self.idwt(
            optical_l2.ll + residuals["ll2"],
            (optical_h2 + residuals["h2"]).unsqueeze(1),
            optical_l1.ll.shape[-2:],
        )
        preclamp = self.idwt(
            fused_ll1,
            (optical_h1 + residuals["h1"]).unsqueeze(1),
            optical.shape[-2:],
        )
        fused = preclamp.clamp(0.0, 1.0) if clamp else preclamp
        return OARResult(
            preclamp=preclamp,
            fused=fused,
            sar_contribution=preclamp - optical,
            residuals=residuals,
            actual_raw=actual_raw,
            null_raw=null_raw,
        )
