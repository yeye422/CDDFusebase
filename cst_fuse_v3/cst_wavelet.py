"""Fixed orthonormal Haar transforms and the two-level feature pyramid."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class WaveletLevel:
    ll: torch.Tensor
    high: torch.Tensor
    output_size: tuple[int, int]


class HaarDWT2D(nn.Module):
    """Critically sampled orthonormal Haar DWT (LL, LH, HL, HH)."""

    def __init__(self) -> None:
        super().__init__()
        filters = torch.tensor(
            [
                [[1.0, 1.0], [1.0, 1.0]],
                [[-1.0, -1.0], [1.0, 1.0]],
                [[-1.0, 1.0], [-1.0, 1.0]],
                [[1.0, -1.0], [-1.0, 1.0]],
            ]
        ).unsqueeze(1) / 2.0
        self.register_buffer("filters", filters, persistent=False)

    def forward(self, x: torch.Tensor) -> WaveletLevel:
        if x.ndim != 4:
            raise ValueError("HaarDWT2D expects an NCHW tensor")
        height, width = x.shape[-2:]
        if height % 2 or width % 2:
            x = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate")
        batch, channels = x.shape[:2]
        work = x.reshape(batch * channels, 1, *x.shape[-2:])
        bands = F.conv2d(work, self.filters.to(dtype=x.dtype), stride=2)
        bands = bands.reshape(batch, channels, 4, *bands.shape[-2:])
        return WaveletLevel(bands[:, :, 0], bands[:, :, 1:], (height, width))


class HaarIDWT2D(nn.Module):
    """Exact inverse of :class:`HaarDWT2D`."""

    def __init__(self) -> None:
        super().__init__()
        self.dwt = HaarDWT2D()

    def forward(
        self,
        ll: torch.Tensor,
        high: torch.Tensor,
        output_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if high.ndim != 5 or high.shape[2] != 3:
            raise ValueError("high must have shape [B, C, 3, H, W]")
        if ll.shape != high[:, :, 0].shape:
            raise ValueError("LL and high sub-bands must have identical spatial shapes")
        batch, channels, height, width = ll.shape
        work = torch.cat((ll.unsqueeze(2), high), dim=2).reshape(
            batch * channels, 4, height, width
        )
        result = F.conv_transpose2d(
            work, self.dwt.filters.to(dtype=ll.dtype), stride=2
        ).reshape(batch, channels, height * 2, width * 2)
        if output_size is not None:
            result = result[..., : output_size[0], : output_size[1]]
        return result


def flatten_high(high: torch.Tensor) -> torch.Tensor:
    """Convert [B,C,3,H,W] high bands to [B,3C,H,W]."""
    return high.flatten(1, 2)


def unflatten_high(high: torch.Tensor, channels: int) -> torch.Tensor:
    if high.shape[1] != 3 * channels:
        raise ValueError(f"Expected {3 * channels} high-band channels")
    return high.reshape(high.shape[0], channels, 3, *high.shape[-2:])


class ScaleProjection(nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 4, channels, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GELU(),
        )

    def forward(self, level: WaveletLevel) -> torch.Tensor:
        return self.net(torch.cat((level.ll, flatten_high(level.high)), dim=1))


class MultiLevelFeaturePyramid(nn.Module):
    """Two shared-scale projections over fixed feature-domain Haar bands."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.dwt = HaarDWT2D()
        self.level1 = ScaleProjection(channels)
        self.level2 = ScaleProjection(channels)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        first = self.dwt(features)
        second = self.dwt(first.ll)
        return self.level1(first), self.level2(second)
