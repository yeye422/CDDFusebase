"""Cross-modal Structure-Aware Frequency Decomposition (CSAFD) V1.

The module replaces the legacy CDDFuse Base/Detail encoders while preserving
their four-tensor interface.  A fixed two-level orthonormal Haar pyramid gives
an exact initial partition; learned, modality-specific residual heads then
condition coefficient reconstruction on local cross-modal relations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lwpd import HaarDWT2D
from net import BaseFeatureExtraction, DetailFeatureExtraction, Restormer_Decoder, Restormer_Encoder


Tensor = torch.Tensor
Bands = Tuple[Tensor, Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class HaarPyramid:
    level1: Bands
    level2: Bands
    input_size: Tuple[int, int]
    level1_size: Tuple[int, int]


def _resize(tensor: Tensor, size: Sequence[int], mode: str = "bilinear") -> Tensor:
    if tuple(tensor.shape[-2:]) == tuple(size):
        return tensor
    if mode in ("bilinear", "bicubic"):
        return F.interpolate(tensor, size=size, mode=mode, align_corners=False)
    return F.interpolate(tensor, size=size, mode=mode)


def _normalise_descriptor(tensor: Tensor, epsilon: float) -> Tensor:
    return F.normalize(tensor, dim=1, eps=epsilon)


class SharedFeatureEncoder(nn.Module):
    """Only the shared stem/Restormer blocks from the original encoder."""

    def __init__(self, channels: int = 64):
        super().__init__()
        original = Restormer_Encoder(dim=channels)
        self.patch_embed = original.patch_embed
        self.encoder_level1 = original.encoder_level1

    def forward(self, image: Tensor) -> Tensor:
        return self.encoder_level1(self.patch_embed(image))

    def load_legacy_state_dict(self, state: Dict[str, Tensor]) -> Dict[str, Tuple[str, ...]]:
        canonical = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in state.items()
        }
        selected = {
            key: value
            for key, value in canonical.items()
            if key.startswith(("patch_embed.", "encoder_level1."))
        }
        result = self.load_state_dict(selected, strict=True)
        ignored = tuple(sorted(set(canonical) - set(selected)))
        return {
            "missing": tuple(result.missing_keys),
            "unexpected": tuple(result.unexpected_keys),
            "ignored_legacy_heads": ignored,
        }


class DescriptorProjection(nn.Module):
    """Shared geometric/polarity projections for one frequency scale."""

    def __init__(self, input_channels: int, descriptor_channels: int):
        super().__init__()
        self.geo = nn.Sequential(
            nn.Conv2d(input_channels, descriptor_channels, 1),
            nn.Conv2d(descriptor_channels, descriptor_channels, 3, padding=1, groups=descriptor_channels),
            nn.GELU(),
        )
        self.pol = nn.Sequential(
            nn.Conv2d(input_channels, descriptor_channels, 1),
            nn.Conv2d(descriptor_channels, descriptor_channels, 3, padding=1, groups=descriptor_channels),
            nn.GELU(),
        )

    def forward(self, features: Tensor, epsilon: float) -> Tuple[Tensor, Tensor]:
        return (
            _normalise_descriptor(self.geo(features.abs()), epsilon),
            _normalise_descriptor(self.pol(features), epsilon),
        )


class LocalRelation(nn.Module):
    """Differentiable 3x3 soft correspondence with SAR-validity weighting."""

    OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))

    def __init__(
        self,
        input_channels: int,
        descriptor_channels: int = 32,
        temperature: float = 0.1,
        epsilon: float = 1e-6,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.projection = DescriptorProjection(input_channels, descriptor_channels)
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        offsets = torch.tensor(self.OFFSETS, dtype=torch.float32)
        self.register_buffer("offset_y", offsets[:, 0].view(1, 9, 1, 1), persistent=False)
        self.register_buffer("offset_x", offsets[:, 1].view(1, 9, 1, 1), persistent=False)

    def _offset_scores(self, query: Tensor, target: Tensor) -> Tensor:
        height, width = target.shape[-2:]
        padded = F.pad(target, (1, 1, 1, 1))
        scores = []
        for dy, dx in self.OFFSETS:
            top, left = dy + 1, dx + 1
            neighbour = padded[..., top : top + height, left : left + width]
            scores.append((query * neighbour).sum(dim=1))
        # Keep only nine score maps instead of unfolding nine descriptor maps.
        return torch.stack(scores, dim=1)

    def _reweight_matches(self, weights: Tensor, valid: Tensor) -> Tensor:
        """Identity in training and inference; diagnostics can intervene here."""
        return weights

    def _match(
        self,
        query_geo: Tensor,
        query_pol: Tensor,
        target_geo: Tensor,
        target_pol: Tensor,
        target_valid: Tensor,
    ) -> Dict[str, Tensor]:
        valid = F.unfold(target_valid, 3, padding=1).reshape(
            target_valid.shape[0], 9, *target_valid.shape[-2:]
        ).clamp(0.0, 1.0)
        geo_scores = self._offset_scores(query_geo, target_geo)
        pol_scores = self._offset_scores(query_pol, target_pol)

        logits = geo_scores / self.temperature
        logits = logits - logits.amax(dim=1, keepdim=True)
        weights = logits.exp() * valid
        normalizer = weights.sum(dim=1, keepdim=True)
        has_match = (normalizer > self.epsilon).to(weights.dtype)
        weights = weights / normalizer.clamp_min(self.epsilon)
        weights = self._reweight_matches(weights, valid)
        entropy = -(weights * weights.clamp_min(self.epsilon).log()).sum(dim=1, keepdim=True)
        entropy = entropy / torch.log(torch.tensor(9.0, device=entropy.device, dtype=entropy.dtype))
        entropy = entropy * has_match + (1.0 - has_match)
        return {
            "geo": (weights * geo_scores).sum(dim=1, keepdim=True),
            "pol": (weights * pol_scores).sum(dim=1, keepdim=True),
            "dx": (weights * self.offset_x.to(weights.dtype)).sum(dim=1, keepdim=True),
            "dy": (weights * self.offset_y.to(weights.dtype)).sum(dim=1, keepdim=True),
            "uncertainty": entropy,
            "valid": has_match,
            "weights": weights,
        }

    def forward(
        self,
        optical: Tensor,
        sar: Tensor,
        sar_valid: Tensor,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        if optical.shape != sar.shape or optical.ndim != 4:
            raise ValueError("LocalRelation expects equal NCHW modality tensors")
        if sar_valid.shape != (sar.shape[0], 1, sar.shape[2], sar.shape[3]):
            raise ValueError("sar_valid must be Bx1 at the relation resolution")
        optical_geo, optical_pol = self.projection(optical, self.epsilon)
        sar_geo, sar_pol = self.projection(sar, self.epsilon)
        ones = torch.ones_like(sar_valid)
        optical_relation = self._match(
            optical_geo, optical_pol, sar_geo, sar_pol, sar_valid
        )
        sar_relation = self._match(
            sar_geo, sar_pol, optical_geo, optical_pol, ones
        )
        # A SAR query outside the source-valid region must not create evidence.
        for name in ("geo", "pol", "dx", "dy", "valid"):
            sar_relation[name] = sar_relation[name] * sar_valid
        sar_relation["uncertainty"] = (
            sar_relation["uncertainty"] * sar_valid + (1.0 - sar_valid)
        )
        sar_relation["weights"] = sar_relation["weights"] * sar_valid
        return optical_relation, sar_relation


class StructuralRelationModule(nn.Module):
    """Low/high-frequency local relations and native cross-scale evidence."""

    relation_channels = 7

    def __init__(self, channels: int = 64, descriptor_channels: int = 32, temperature: float = 0.1):
        super().__init__()
        self.channels = int(channels)
        self.detail_level1 = LocalRelation(channels * 3, descriptor_channels, temperature)
        self.detail_level2 = LocalRelation(channels * 3, descriptor_channels, temperature)
        self.base = LocalRelation(channels, descriptor_channels, temperature)

    @staticmethod
    def _energy_vector(bands: Bands, epsilon: float = 1e-6) -> Tensor:
        values = []
        for band in bands[1:]:
            values.append(F.avg_pool2d(band.square(), 3, stride=1, padding=1).add(epsilon).sqrt().mean(dim=1, keepdim=True))
        return torch.cat(values, dim=1)

    @staticmethod
    def _cross_scale_consistency(level1: Bands, level2: Bands) -> Tensor:
        coarse = StructuralRelationModule._energy_vector(level2)
        fine = _resize(StructuralRelationModule._energy_vector(level1), coarse.shape[-2:], "area")
        return ((F.cosine_similarity(fine, coarse, dim=1, eps=1e-6) + 1.0) * 0.5).unsqueeze(1)

    @staticmethod
    def _pack(relation: Dict[str, Tensor], consistency: Tensor, own: Tensor, other: Tensor) -> Tensor:
        energy_ratio = torch.log1p(own) - torch.log1p(other)
        energy_ratio = energy_ratio.mean(dim=1, keepdim=True).tanh()
        consistency = _resize(consistency, own.shape[-2:])
        return torch.cat(
            (
                relation["geo"], relation["pol"], relation["dx"], relation["dy"],
                relation["uncertainty"], consistency, energy_ratio,
            ),
            dim=1,
        )

    def forward(
        self,
        optical: HaarPyramid,
        sar: HaarPyramid,
        sar_valid_mask: Tensor,
    ) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        valid1 = _resize(sar_valid_mask.float(), optical.level1[0].shape[-2:], "area")
        valid2 = _resize(sar_valid_mask.float(), optical.level2[0].shape[-2:], "area")
        optical_h1, sar_h1 = torch.cat(optical.level1[1:], dim=1), torch.cat(sar.level1[1:], dim=1)
        optical_h2, sar_h2 = torch.cat(optical.level2[1:], dim=1), torch.cat(sar.level2[1:], dim=1)
        o1, s1 = self.detail_level1(optical_h1, sar_h1, valid1)
        o2, s2 = self.detail_level2(optical_h2, sar_h2, valid2)
        ob, sb = self.base(optical.level2[0], sar.level2[0], valid2)
        ro = self._cross_scale_consistency(optical.level1, optical.level2)
        rs = self._cross_scale_consistency(sar.level1, sar.level2)
        e_o1, e_s1 = self._energy_vector(optical.level1), self._energy_vector(sar.level1)
        e_o2, e_s2 = self._energy_vector(optical.level2), self._energy_vector(sar.level2)
        base_o, base_s = optical.level2[0].abs(), sar.level2[0].abs()
        relations = {
            "optical_detail1": self._pack(o1, ro, e_o1, e_s1),
            "sar_detail1": self._pack(s1, rs, e_s1, e_o1),
            "optical_detail2": self._pack(o2, ro, e_o2, e_s2),
            "sar_detail2": self._pack(s2, rs, e_s2, e_o2),
            "optical_base": self._pack(ob, ro, base_o, base_s),
            "sar_base": self._pack(sb, rs, base_s, base_o),
        }
        diagnostics = {
            "detail1_optical_to_sar_weights": o1["weights"],
            "detail1_sar_to_optical_weights": s1["weights"],
            "detail2_optical_to_sar_weights": o2["weights"],
            "detail2_sar_to_optical_weights": s2["weights"],
            "base_optical_to_sar_weights": ob["weights"],
            "base_sar_to_optical_weights": sb["weights"],
            "optical_cross_scale": ro,
            "sar_cross_scale": rs,
            "sar_valid_level1": valid1,
            "sar_valid_level2": valid2,
        }
        return relations, diagnostics


class ConvResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = min(8, channels)
        self.network = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
        )

    def forward(self, features: Tensor) -> Tensor:
        return features + self.network(features)


class BaseReconstructionHead(nn.Module):
    def __init__(self, channels: int, relation_channels: int):
        super().__init__()
        self.input = nn.Conv2d(channels + relation_channels, channels, 1)
        self.context = nn.Sequential(
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels),
            nn.Conv2d(channels, channels, 1),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(ConvResidualBlock(channels), ConvResidualBlock(channels))
        self.output = nn.Conv2d(channels, channels, 1)
        self.rho = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _rms(features: Tensor) -> Tensor:
        return F.avg_pool2d(features.square(), 3, stride=1, padding=1).add(1e-6).sqrt()

    def forward(self, ll: Tensor, relation: Tensor) -> Tensor:
        hidden = self.input(torch.cat((ll, relation), dim=1))
        hidden = hidden + self.context(hidden)
        delta = self.rho * self._rms(ll) * torch.tanh(self.output(self.blocks(hidden)))
        return ll + delta


class DetailReconstructionHead(nn.Module):
    def __init__(self, channels: int, relation_channels: int):
        super().__init__()
        self.channels = int(channels)
        input_channels = channels * 3
        self.scale1 = self._encode(input_channels, channels)
        self.scale2 = self._encode(input_channels, channels)
        condition_channels = channels + relation_channels * 2
        self.condition1 = nn.Conv2d(condition_channels, channels, 1)
        self.condition2 = nn.Conv2d(condition_channels, channels, 1)
        self.cross1 = nn.Conv2d(channels * 2, channels, 1)
        self.cross2 = nn.Conv2d(channels * 2, channels, 1)
        self.blocks1 = nn.Sequential(ConvResidualBlock(channels), ConvResidualBlock(channels))
        self.blocks2 = nn.Sequential(ConvResidualBlock(channels), ConvResidualBlock(channels))
        self.output1 = nn.Conv2d(channels, input_channels, 1)
        self.output2 = nn.Conv2d(channels, input_channels, 1)
        self.rho1 = nn.Parameter(torch.full((1, input_channels, 1, 1), 0.1))
        self.rho2 = nn.Parameter(torch.full((1, input_channels, 1, 1), 0.1))
        for output in (self.output1, self.output2):
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    @staticmethod
    def _encode(input_channels: int, channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(input_channels, channels, 1),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )

    @staticmethod
    def _rms(features: Tensor) -> Tensor:
        return F.avg_pool2d(features.square(), 3, stride=1, padding=1).add(1e-6).sqrt()

    def forward(
        self,
        high1: Tensor,
        high2: Tensor,
        relation1: Tensor,
        relation2: Tensor,
        base_relation: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        base1 = _resize(base_relation, high1.shape[-2:])
        base2 = _resize(base_relation, high2.shape[-2:])
        encoded1 = self.scale1(high1)
        encoded2 = self.scale2(high2)
        z1 = encoded1 + self.condition1(torch.cat((encoded1, relation1, base1), dim=1))
        z2 = encoded2 + self.condition2(torch.cat((encoded2, relation2, base2), dim=1))
        updated1 = self.cross1(torch.cat((z1, _resize(z2, z1.shape[-2:])), dim=1))
        updated2 = self.cross2(torch.cat((z2, _resize(z1, z2.shape[-2:], "area")), dim=1))
        delta1 = self.rho1 * self._rms(high1) * torch.tanh(self.output1(self.blocks1(updated1)))
        delta2 = self.rho2 * self._rms(high2) * torch.tanh(self.output2(self.blocks2(updated2)))
        return high1 + delta1, high2 + delta2


class CSAFD(nn.Module):
    """Two-level relation-conditioned asymmetric Base/Detail decomposition."""

    def __init__(self, channels: int = 64, descriptor_channels: int = 32, temperature: float = 0.1):
        super().__init__()
        self.channels = int(channels)
        self.haar = HaarDWT2D()
        self.relations = StructuralRelationModule(channels, descriptor_channels, temperature)
        relation_channels = self.relations.relation_channels
        self.optical_base = BaseReconstructionHead(channels, relation_channels)
        self.sar_base = BaseReconstructionHead(channels, relation_channels)
        self.optical_detail = DetailReconstructionHead(channels, relation_channels)
        self.sar_detail = DetailReconstructionHead(channels, relation_channels)

    def pyramid(self, features: Tensor) -> HaarPyramid:
        if features.ndim != 4 or features.shape[1] != self.channels:
            raise ValueError(f"CSAFD expects Bx{self.channels}xHxW shared features")
        level1, input_size = self.haar(features)
        level2, level1_size = self.haar(level1[0])
        return HaarPyramid(level1, level2, input_size, level1_size)

    def _synthesis(self, pyramid: HaarPyramid, ll2: Tensor, high1: Tensor, high2: Tensor) -> Tuple[Tensor, Tensor]:
        zeros2 = torch.zeros_like(ll2)
        base_ll1 = self.haar.inverse((ll2, zeros2, zeros2, zeros2), pyramid.level1_size)
        zeros1 = torch.zeros_like(base_ll1)
        base = self.haar.inverse((base_ll1, zeros1, zeros1, zeros1), pyramid.input_size)
        h2 = high2.chunk(3, dim=1)
        detail_ll1 = self.haar.inverse((zeros2, *h2), pyramid.level1_size)
        h1 = high1.chunk(3, dim=1)
        detail = self.haar.inverse((detail_ll1, *h1), pyramid.input_size)
        return base, detail

    def forward(
        self,
        optical: Tensor,
        sar: Tensor,
        sar_valid_mask: Optional[Tensor] = None,
        return_diagnostics: bool = False,
        *,
        checkpoint_heads: bool = False,
    ):
        if optical.shape != sar.shape:
            raise ValueError("Optical and SAR shared features must have equal shapes")
        if sar_valid_mask is None:
            sar_valid_mask = torch.ones(
                optical.shape[0], 1, *optical.shape[-2:], device=optical.device, dtype=optical.dtype
            )
        if sar_valid_mask.shape != (optical.shape[0], 1, optical.shape[2], optical.shape[3]):
            raise ValueError("sar_valid_mask must be Bx1xHxW")
        optical_pyramid, sar_pyramid = self.pyramid(optical), self.pyramid(sar)
        relations, relation_diagnostics = self.relations(optical_pyramid, sar_pyramid, sar_valid_mask)

        optical_ll2 = self.optical_base(optical_pyramid.level2[0], relations["optical_base"])
        sar_ll2 = self.sar_base(sar_pyramid.level2[0], relations["sar_base"])
        def detail_coefficients(head, *inputs):
            if checkpoint_heads:
                return checkpoint(head, *inputs, use_reentrant=False)
            return head(*inputs)

        optical_h1, optical_h2 = detail_coefficients(
            self.optical_detail,
            torch.cat(optical_pyramid.level1[1:], dim=1),
            torch.cat(optical_pyramid.level2[1:], dim=1),
            relations["optical_detail1"], relations["optical_detail2"], relations["optical_base"],
        )
        sar_h1, sar_h2 = detail_coefficients(
            self.sar_detail,
            torch.cat(sar_pyramid.level1[1:], dim=1),
            torch.cat(sar_pyramid.level2[1:], dim=1),
            relations["sar_detail1"], relations["sar_detail2"], relations["sar_base"],
        )
        optical_base, optical_detail = self._synthesis(optical_pyramid, optical_ll2, optical_h1, optical_h2)
        sar_base, sar_detail = self._synthesis(sar_pyramid, sar_ll2, sar_h1, sar_h2)
        outputs = (optical_base, optical_detail, sar_base, sar_detail)
        if not return_diagnostics:
            return outputs
        diagnostics = {
            "relations": relations,
            **relation_diagnostics,
            "optical_level1_energy": optical_h1.square().mean(dim=1, keepdim=True),
            "optical_level2_energy": optical_h2.square().mean(dim=1, keepdim=True),
            "sar_level1_energy": sar_h1.square().mean(dim=1, keepdim=True),
            "sar_level2_energy": sar_h2.square().mean(dim=1, keepdim=True),
        }
        return outputs, diagnostics


class CSAFDCDDFuse(nn.Module):
    """B0-compatible CDDFuse wrapper with legacy sum fusion and CSAFD heads."""

    variant = "csafd_v1"

    def __init__(
        self, channels: int = 64, descriptor_channels: int = 32, *,
        activation_checkpointing: bool = False,
    ):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        self.shared_encoder = SharedFeatureEncoder(channels)
        self.csafd = CSAFD(channels, descriptor_channels)
        self.base_fusion = BaseFeatureExtraction(channels, num_heads=8)
        self.detail_fusion = DetailFeatureExtraction(num_layers=1)
        self.decoder = Restormer_Decoder(dim=channels)
        if activation_checkpointing:
            self.shared_encoder.encoder_level1 = _CheckpointedBlocks(*self.shared_encoder.encoder_level1)
            self.decoder.encoder_level2 = _CheckpointedBlocks(*self.decoder.encoder_level2)

    def encode_pair(self, optical: Tensor, sar: Tensor, sar_valid_mask: Optional[Tensor] = None, return_diagnostics: bool = False):
        optical_shared = self.shared_encoder(optical)
        sar_shared = self.shared_encoder(sar)
        if self.activation_checkpointing and torch.is_grad_enabled() and not return_diagnostics:
            return checkpoint(
                self.csafd, optical_shared, sar_shared, sar_valid_mask,
                use_reentrant=False, checkpoint_heads=True,
            )
        return self.csafd(optical_shared, sar_shared, sar_valid_mask, return_diagnostics)

    def reconstruct(self, source: Tensor, base: Tensor, detail: Tensor) -> Tensor:
        return self.decoder(source, base, detail)[0]

    def forward(self, optical: Tensor, sar: Tensor, sar_valid_mask: Optional[Tensor] = None, return_features: bool = False):
        if return_features:
            encoded, diagnostics = self.encode_pair(optical, sar, sar_valid_mask, True)
        else:
            encoded = self.encode_pair(optical, sar, sar_valid_mask, False)
        optical_base, optical_detail, sar_base, sar_detail = encoded
        base_input = optical_base + sar_base
        detail_input = optical_detail + sar_detail
        if self.activation_checkpointing and torch.is_grad_enabled():
            fused_base = checkpoint(self.base_fusion, base_input, use_reentrant=False)
            fused_detail = checkpoint(self.detail_fusion, detail_input, use_reentrant=False)
        else:
            fused_base = self.base_fusion(base_input)
            fused_detail = self.detail_fusion(detail_input)
        fused = self.decoder(optical, fused_base, fused_detail)[0]
        if not return_features:
            return fused
        return fused, {
            "optical_base": optical_base,
            "optical_detail": optical_detail,
            "sar_base": sar_base,
            "sar_detail": sar_detail,
            "fused_base": fused_base,
            "fused_detail": fused_detail,
            "csafd": diagnostics,
        }

    @staticmethod
    def _canonical(state: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return {(key[7:] if key.startswith("module.") else key): value for key, value in state.items()}

    def load_b0_checkpoint(self, checkpoint: Dict[str, object]) -> Dict[str, object]:
        required = ("CDDF_Encoder", "CDDF_Decoder", "BaseFuseLayer", "DetailFuseLayer")
        missing = [name for name in required if name not in checkpoint]
        if missing:
            raise KeyError(f"B0 checkpoint missing modules: {missing}")
        encoder_report = self.shared_encoder.load_legacy_state_dict(checkpoint["CDDF_Encoder"])
        self.decoder.load_state_dict(self._canonical(checkpoint["CDDF_Decoder"]), strict=True)
        self.base_fusion.load_state_dict(self._canonical(checkpoint["BaseFuseLayer"]), strict=True)
        self.detail_fusion.load_state_dict(self._canonical(checkpoint["DetailFuseLayer"]), strict=True)
        return {
            "loaded": required,
            "encoder": encoder_report,
            "csafd_loaded": False,
        }


class _CheckpointedBlocks(nn.Sequential):
    """Keep the original parameter keys and recompute each block on backward."""

    def forward(self, features):
        if not torch.is_grad_enabled() or not features.requires_grad:
            return super().forward(features)
        for block in self:
            features = checkpoint(block, features, use_reentrant=False)
        return features

