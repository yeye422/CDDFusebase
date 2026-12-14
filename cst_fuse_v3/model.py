"""End-to-end CST-Fuse V3 inference model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .cst_encoder import HeterogeneousEncoder
from .cst_lcr import LocalCrossModalRelation
from .cst_oar_mr import OpticalAnchoredReconstruction, OARResult
from .cst_wavelet import MultiLevelFeaturePyramid


@dataclass
class CSTFuseOutput:
    fused: torch.Tensor
    preclamp: torch.Tensor
    sar_contribution: torch.Tensor
    residuals: dict[str, torch.Tensor]
    optical_encoder: torch.Tensor
    sar_encoder: torch.Tensor
    oar: OARResult


class CSTFuseV3(nn.Module):
    def __init__(self, channels: int = 64, encoder_blocks: int = 4) -> None:
        super().__init__()
        self.encoder = HeterogeneousEncoder(channels, encoder_blocks)
        self.feature_pyramid = MultiLevelFeaturePyramid(channels)
        self.lcr_level1 = LocalCrossModalRelation(channels)
        self.lcr_level2 = LocalCrossModalRelation(channels)
        self.reconstruction = OpticalAnchoredReconstruction(channels)

    def forward(
        self,
        optical: torch.Tensor,
        sar: torch.Tensor,
        *,
        clamp: bool | None = None,
        return_details: bool = False,
    ):
        if optical.shape != sar.shape or optical.ndim != 4 or optical.shape[1] != 1:
            raise ValueError("CST-Fuse expects equal-shape single-channel NCHW inputs")
        return self.fuse_encoded(
            optical, sar, *self.encoder(optical, sar),
            clamp=clamp, return_details=return_details,
        )

    def fuse_encoded(
        self,
        optical: torch.Tensor,
        sar: torch.Tensor,
        optical_encoded: torch.Tensor,
        sar_encoded: torch.Tensor,
        *,
        clamp: bool | None = None,
        return_details: bool = False,
    ):
        optical_pyramid = self.feature_pyramid(optical_encoded)
        sar_pyramid = self.feature_pyramid(sar_encoded)
        relations = (
            self.lcr_level1(optical_pyramid[0], sar_pyramid[0]),
            self.lcr_level2(optical_pyramid[1], sar_pyramid[1]),
        )
        use_clamp = (not self.training) if clamp is None else clamp
        oar = self.reconstruction(
            optical,
            sar,
            optical_pyramid,
            sar_pyramid,
            relations,
            clamp=use_clamp,
        )
        if not return_details:
            return oar.fused
        return CSTFuseOutput(
            fused=oar.fused,
            preclamp=oar.preclamp,
            sar_contribution=oar.sar_contribution,
            residuals=oar.residuals,
            optical_encoder=optical_encoded,
            sar_encoder=sar_encoded,
            oar=oar,
        )

    @torch.no_grad()
    def verify_null_sar(self, optical: torch.Tensor, atol: float = 1e-6) -> float:
        output = self(optical, torch.zeros_like(optical), clamp=False)
        error = float((output - optical).abs().max())
        if error > atol:
            raise RuntimeError(f"Null-SAR identity failed: max error {error:.3e}")
        return error
