"""Confidence-conditioned local Detail exchange for the frozen CDDFuse LWPD-E2 path."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from e2_local_correspondence import OFFSETS, neighbors


SPECS = {
    "e3-1": (True, "none"),
    "e3-2": (True, "both"),
    "e3-3": (False, "both"),
    "match-only": (False, "match"),
    "cycle-only": (False, "cycle"),
}
CONFIDENCE_MODES = ("learned", "one", "zero", "shuffle")


def sample_at_offset(field, displacement):
    height, width = field.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=field.device),
                          torch.arange(width, device=field.device), indexing="ij")
    coordinate = torch.stack((x, y), dim=0).float()[None] + displacement
    x = (coordinate[:, 0] + .5) * (2. / width) - 1.
    y = (coordinate[:, 1] + .5) * (2. / height) - 1.
    return F.grid_sample(field, torch.stack((x, y), dim=-1), align_corners=False,
                         padding_mode="zeros", mode="bilinear")


class Direction(nn.Module):
    def __init__(self, channels, width, evidence, lambda_max):
        super().__init__()
        self.q = nn.Conv2d(channels, width, 1, bias=False)
        self.k = nn.Conv2d(channels, width, 1, bias=False)
        self.v = nn.Conv2d(channels, width, 1, bias=False)
        self.position = nn.Parameter(torch.zeros(len(OFFSETS)))
        # Bounded inverse temperature with initial tau 0.15.
        self.temperature_logit = nn.Parameter(torch.tensor(-math.log(8.0)))
        self.evidence = evidence
        if evidence != "none":
            count = 2 if evidence == "both" else 1
            self.confidence_weight = nn.Parameter(torch.ones(count))
            self.confidence_bias = nn.Parameter(torch.tensor(-1.))
        self.residual = nn.Sequential(nn.Conv2d(channels + width, width, 1), nn.GELU(),
                                      nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
                                      nn.Conv2d(width, channels, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.strength_logit = nn.Parameter(torch.tensor(-2.1972246))
        self.lambda_max = lambda_max

    def match(self, own, donor, query_valid, key_valid):
        # Correlation, masking, normalization and coordinates use FP32 under AMP.
        with torch.autocast(device_type=own.device.type, enabled=False):
            query = F.normalize(self.q(own.float()), dim=1, eps=1e-6)
            key = F.normalize(self.k(donor.float()), dim=1, eps=1e-6)
            value = self.v(donor.float())
            valid = torch.cat(neighbors(key_valid), dim=1) & query_valid
            scores = torch.cat([(query * candidate).sum(1, keepdim=True) for candidate in neighbors(key)], dim=1)
            tau = .05 + .90 * self.temperature_logit.sigmoid()
            logits = scores / tau + self.position[None, :, None, None]
            # All-invalid windows have zero context instead of arbitrary attention.
            weights = logits.masked_fill(~valid, -1e4).softmax(dim=1) * valid
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
            offsets = weights.new_tensor([(x, y) for y, x in OFFSETS])
            displacement = torch.einsum("bkhw,kd->bdhw", weights, offsets)
            context = sum(weights[:, k:k+1] * v for k, v in enumerate(neighbors(value)))
        return query, key, displacement, context, valid.any(1, keepdim=True)

    def update(self, own, matched, reverse, key_valid, mode, generator):
        query, key, displacement, context, supported = matched
        with torch.autocast(device_type=own.device.type, enabled=False):
            if self.evidence != "none":
                evidence = []
                if self.evidence in ("match", "both"):
                    sampled_key = sample_at_offset(key * key_valid, displacement)
                    match = ((1. + F.cosine_similarity(query, sampled_key, dim=1, eps=1e-6)) * .5)[:, None]
                    evidence.append(match)
                if self.evidence in ("cycle", "both"):
                    reverse_support = sample_at_offset(reverse[4].float(), displacement)
                    returned = sample_at_offset(reverse[2], displacement) / reverse_support.clamp_min(1e-6)
                    cycle = (-.5 * (displacement + returned).square().sum(1, keepdim=True)).exp() * reverse_support
                    evidence.append(cycle)
                stacked = torch.cat(evidence, dim=1)
                learned = (self.confidence_bias + (
                    self.confidence_weight[None, :, None, None] * stacked).sum(1, keepdim=True)).sigmoid()
            else:
                learned = torch.ones_like(supported, dtype=torch.float32)
            if mode == "shuffle":
                # Keep the per-image distribution on valid query positions.
                shuffled = []
                for field, mask in zip(learned.flatten(1), supported.flatten(1)):
                    ids = torch.nonzero(mask).flatten()
                    order = torch.randperm(ids.numel(), device=ids.device, generator=generator)
                    shuffled.append(field.scatter(0, ids, field.index_select(0, ids[order])))
                used = torch.stack(shuffled).reshape_as(learned)
            else:
                used = torch.ones_like(learned) if mode == "one" else torch.zeros_like(learned) if mode == "zero" else learned
            used = used * supported
        raw = self.residual(torch.cat((own, context.to(own.dtype)), dim=1))
        strength = self.lambda_max * self.strength_logit.sigmoid()
        injected = (raw.float() * used * strength).to(own.dtype)
        return own + injected, dict(confidence=used, residual=injected, strength=strength, support=supported)


class E3ADetailExchange(nn.Module):
    def __init__(self, arm="e3-3", channels=64, width=16, lambda_max=.2):
        super().__init__()
        shared, evidence = SPECS[arm]
        self.arm = arm
        self.directions = nn.ModuleList(Direction(channels, width, evidence, lambda_max)
                                        for _ in range(1 if shared else 2))

    def forward(self, optical, sar, sar_valid, *, mode="learned", generator=None):
        if mode not in CONFIDENCE_MODES:
            raise ValueError(f"Invalid confidence intervention: {mode}")
        if optical.shape != sar.shape or sar_valid.shape != optical[:, :1].shape:
            raise ValueError("Expected aligned NCHW Detail and one-channel SAR support")
        sar_valid = sar_valid.bool()
        optical_valid = torch.ones_like(sar_valid)
        to_optical, to_sar = self.directions[0], self.directions[-1]
        os = to_optical.match(optical, sar, optical_valid, sar_valid)
        so = to_sar.match(sar, optical, sar_valid, optical_valid)
        o, od = to_optical.update(optical, os, so, sar_valid, mode, generator)
        s, sd = to_sar.update(sar, so, os, optical_valid, mode, generator)
        return o, s, (od, sd)
