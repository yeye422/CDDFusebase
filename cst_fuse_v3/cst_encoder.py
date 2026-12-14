"""Shared heterogeneous encoder used by CST-Fuse V3."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from net import OverlapPatchEmbed, TransformerBlock


class ModalityAdapter(nn.Module):
    """Zero-initialized residual 1x1 input adapter."""

    def __init__(self, channels: int = 1) -> None:
        super().__init__()
        self.correction = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.correction.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.correction(x)


class SharedRestormerEncoder(nn.Module):
    """The shared full-resolution Restormer body from the E2 backbone."""

    def __init__(
        self,
        channels: int = 64,
        blocks: int = 4,
        heads: int = 8,
        expansion: float = 2.0,
    ) -> None:
        super().__init__()
        self.checkpoint_blocks = False
        self.patch_embed = OverlapPatchEmbed(1, channels)
        self.encoder_level1 = nn.Sequential(
            *[
                TransformerBlock(
                    dim=channels,
                    num_heads=heads,
                    ffn_expansion_factor=expansion,
                    bias=False,
                    LayerNorm_type="WithBias",
                )
                for _ in range(blocks)
            ]
        )
        for block in self.encoder_level1:
            # The empty SAR reference can produce zero Q/K in FP16.
            block.attn.normalize_eps = 1e-4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.patch_embed(x)
        if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
            for block in self.encoder_level1:
                features = checkpoint(block, features, use_reentrant=False)
            return features
        return self.encoder_level1(features)


class HeterogeneousEncoder(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 4) -> None:
        super().__init__()
        self.optical_adapter = ModalityAdapter()
        self.sar_adapter = ModalityAdapter()
        self.shared = SharedRestormerEncoder(channels=channels, blocks=blocks)

    def forward(self, optical: torch.Tensor, sar: torch.Tensor):
        optical_features = self.shared(self.optical_adapter(optical))
        # Source-zero anchoring makes the actual SAR representation exactly zero
        # for an empty SAR input even after LayerNorm biases have been trained.
        sar_features = self.shared(self.sar_adapter(sar))
        null_sar_features = self.shared(self.sar_adapter(torch.zeros_like(sar)))
        return optical_features, sar_features - null_sar_features
