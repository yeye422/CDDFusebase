"""CSAFD V2 semantic Haar routing and matched original-CDDFuse control."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from csafd import CSAFDCDDFuse, _CheckpointedBlocks, _resize
from lwpd import HaarDWT2D
from net import Restormer_Encoder


ARMS = ("A1", "A2", "A3")
EPS = 1e-6


def structure(band, channels):
    groups = band.reshape(band.shape[0], -1, channels, *band.shape[-2:])
    signed = groups.float().mean(dim=2)
    padded = F.pad(signed, (1, 1, 1, 1), mode="replicate")
    dx = padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]
    dy = padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]
    jxx = F.avg_pool2d(dx.square().mean(1, keepdim=True), 3, 1, 1)
    jyy = F.avg_pool2d(dy.square().mean(1, keepdim=True), 3, 1, 1)
    jxy = F.avg_pool2d((dx * dy).mean(1, keepdim=True), 3, 1, 1)
    # Double-angle orientation multiplied by coherence. This stays finite on flat regions.
    orient = torch.cat((jxx - jyy, 2 * jxy), 1) / (jxx + jyy + EPS)
    amplitude = (jxx + jyy + EPS).sqrt().log1p()
    return orient, amplitude, torch.cat((dx, dy), 1)


def agreement(first, second):
    return (first * _resize(second, first.shape[-2:])).sum(1, keepdim=True).clamp(-1, 1)


class BandRouter(nn.Module):
    def __init__(self, channels, directions, low):
        super().__init__()
        in_channels = channels * directions
        self.project = nn.Conv2d(in_channels, channels, 1)
        self.gates = nn.Sequential(
            nn.Conv2d(channels * 2 + 7, channels, 1), nn.GELU(),
            nn.Conv2d(channels, 2, 1),
        )
        nn.init.zeros_(self.gates[-1].weight)
        with torch.no_grad():
            self.gates[-1].bias.copy_(torch.tensor([3., -3.] if low else [-3., 3.]))
        self.reliability = nn.Conv2d(3, 1, 1)
        nn.init.zeros_(self.reliability.weight)
        nn.init.constant_(self.reliability.bias, 2.)
        self.base_delta = nn.Conv2d(channels, in_channels, 1)
        self.detail_delta = nn.Conv2d(channels, in_channels, 1)
        for layer in (self.base_delta, self.detail_delta):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, own, other, evidence, sar, continuity):
        features = F.gelu(self.project(own))
        partner = F.gelu(self.project(other))
        common, unique = self.gates(torch.cat((features, partner, evidence), dim=1)).sigmoid().split(1, 1)
        if sar:
            # Structural continuity and perturbation stability remain separate
            # evidence channels. Neither needs optical agreement.
            reliability = self.reliability(evidence[:, -3:]).sigmoid() * (0.5 + 0.5 * continuity)
        else:
            reliability = torch.ones_like(unique)
        base = common * (own + self.base_delta(features))
        detail = unique * reliability * (own + self.detail_delta(features))
        return base, detail, (common, unique, reliability)


class CSAFDV2(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.channels = channels
        self.haar = HaarDWT2D()
        self.optical = nn.ModuleList(BandRouter(channels, n, i == 0) for i, n in enumerate((1, 3, 3)))
        self.sar = nn.ModuleList(BandRouter(channels, n, i == 0) for i, n in enumerate((1, 3, 3)))

    def pyramid(self, features):
        first, size = self.haar(features)
        second, mid = self.haar(first[0])
        return (second[0], torch.cat(second[1:], 1), torch.cat(first[1:], 1)), size, mid

    def synthesize(self, bands, size, mid):
        low, coarse, fine = bands
        mid_low = self.haar.inverse((low, *coarse.chunk(3, 1)), mid)
        return self.haar.inverse((mid_low, *fine.chunk(3, 1)), size)

    def forward(self, optical, sar, perturbed_sar, valid):
        ob, size, mid = self.pyramid(optical)
        sb, _, _ = self.pyramid(sar)
        pb, _, _ = self.pyramid(perturbed_sar)
        oe, se, pe = (
            [structure(band, self.channels) for band in pyramid]
            for pyramid in (ob, sb, pb)
        )
        bases, details = ([], []), ([], [])
        summaries = ([], [])
        for i, (o, s) in enumerate(zip(ob, sb)):
            area_valid = _resize(valid, o.shape[-2:], "area")
            geo = agreement(oe[i][0], se[i][0]) * area_valid
            pol = F.cosine_similarity(oe[i][2], se[i][2], dim=1, eps=EPS).unsqueeze(1) * area_valid
            geometry = (geo, pol, oe[i][1], se[i][1] * area_valid)
            cross_index = 1 if i == 2 else 2
            for source, (own, other, evidence, heads) in enumerate((
                (o, s * area_valid, oe, self.optical), (s, o, se, self.sar),
            )):
                orient = evidence[i][0]
                continuity = orient.norm(dim=1, keepdim=True).clamp(0, 1)
                scale_agreement = agreement(orient, evidence[cross_index][0])
                stability = agreement(orient, pe[i][0]) if source == 1 else torch.zeros_like(continuity)
                conditions = torch.cat((*geometry, continuity, scale_agreement, stability), 1)
                b, d, gates = heads[i](own, other, conditions, source == 1, continuity)
                if source == 1:
                    b, d = b * area_valid, d * area_valid
                bases[source].append(b)
                details[source].append(d)
                summaries[source].append(_resize(torch.cat(gates, 1), size))
        outputs = tuple(
            self.synthesize(bands, size, mid)
            for i in range(2) for bands in (bases[i], details[i])
        )
        return outputs, tuple(torch.stack(values).mean(0) for values in summaries)


class V2ScreenModel(CSAFDCDDFuse):
    variant = "csafd_v2_screen"

    def __init__(self, arm, activation_checkpointing=True):
        if arm not in ARMS:
            raise ValueError(f"Unknown CSAFD V2 screen arm: {arm}")
        # Reuse the original decoder, fusion and selective B0 loader.
        super().__init__(activation_checkpointing=False)
        self.arm = arm
        self.activation_checkpointing = activation_checkpointing
        if activation_checkpointing:
            self.shared_encoder.encoder_level1 = _CheckpointedBlocks(*self.shared_encoder.encoder_level1)
            self.decoder.encoder_level2 = _CheckpointedBlocks(*self.decoder.encoder_level2)
        if arm == "A1":
            legacy = Restormer_Encoder()
            self.decomposition = nn.ModuleList((legacy.baseFeature, legacy.detailFeature))
        else:
            self.decomposition = CSAFDV2()
        del self.csafd
        if arm == "A3":
            self.fusion_routes = nn.ModuleList(nn.Conv2d(6, 2, 1) for _ in range(2))
            for head in self.fusion_routes:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def load_b0_checkpoint(self, state):
        report = super().load_b0_checkpoint(state)
        if self.arm == "A1":
            encoder = self._canonical(state["CDDF_Encoder"])
            for module, prefix in zip(self.decomposition, ("baseFeature.", "detailFeature.")):
                module.load_state_dict({k[len(prefix):]: v for k, v in encoder.items() if k.startswith(prefix)})
            report["legacy_decomposition_loaded"] = True
        return report

    @staticmethod
    def perturbed_image(sar):
        # Deterministic multiplicative probe; no extra loss and no stochastic val seed.
        generator = torch.Generator().manual_seed(7)
        noise = torch.rand((1, 1, *sar.shape[-2:]), generator=generator).to(sar.device)
        return (sar * (0.9 + 0.2 * noise)).clamp(0, 1)

    def compute(self, module, *inputs):
        if self.activation_checkpointing and torch.is_grad_enabled():
            return checkpoint(module, *inputs, use_reentrant=False)
        return module(*inputs)

    def decompose_pair(self, optical, sar, mask):
        xo, xs = self.shared_encoder(optical), self.shared_encoder(sar)
        if self.arm == "A1":
            b, d = self.decomposition
            outputs = (self.compute(b, xo), self.compute(d, xo), self.compute(b, xs), self.compute(d, xs))
            return outputs, (xo, xs), None
        with torch.no_grad():
            probe = self.shared_encoder(self.perturbed_image(sar))
        outputs, gates = self.compute(self.decomposition, xo, xs, probe, mask)
        return outputs, (xo, xs), gates

    def encode_pair(self, optical, sar, sar_valid_mask=None, return_diagnostics=False):
        if sar_valid_mask is None:
            sar_valid_mask = (sar > 0).float()
        outputs, _, gates = self.decompose_pair(optical, sar, sar_valid_mask)
        return (outputs, {"semantic_gates": gates}) if return_diagnostics else outputs

    def fuse_pair(self, optical, outputs, gates):
        bo, do, bs, ds = outputs
        if self.arm == "A3":
            conditions = torch.cat(gates, 1)
            bw, dw = [head(conditions).softmax(1) * 2 for head in self.fusion_routes]
            bo, bs = bw[:, :1] * bo, bw[:, 1:] * bs
            do, ds = dw[:, :1] * do, dw[:, 1:] * ds
        base = self.compute(self.base_fusion, bo + bs)
        detail = self.compute(self.detail_fusion, do + ds)
        return self.reconstruct(optical, base, detail)

    def forward(self, optical, sar, mask):
        outputs, _, gates = self.decompose_pair(optical, sar, mask)
        return self.fuse_pair(optical, outputs, gates)
