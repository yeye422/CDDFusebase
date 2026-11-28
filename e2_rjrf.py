"""Region-conditioned joint response surfaces for the CF1 Base correction."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from e2_cfdr import CFDRE2
from e2_dcfd import reconstruct


CHANNELS, GRID, BASES, GROUPS = 64, 5, 4, 8
EPSILON = 1e-6


def rms(x):
    return x.detach().float().square().mean().sqrt()


def soft_compress(x, scale):
    x = x.float()
    return x / (scale + x.abs())


class JointResponseSurface(nn.Module):
    def __init__(self):
        super().__init__()
        self.tables = nn.Parameter(torch.zeros(1 + BASES, CHANNELS, GRID, GRID))
        nn.init.normal_(self.tables[1:], std=.01)
        self.register_buffer("channel_offset", torch.arange(CHANNELS)[None, :, None, None] * GRID**2,
                             persistent=False)

    def stencil(self, u, v):
        qu, qv = ((z.float().clamp(-1, 1) + 1) * ((GRID - 1) / 2) for z in (u, v))
        # Keep the gather indices safe even if AMP produced NaN. The weights
        # retain that NaN so the caller can reject the precision or update.
        i, j = (q.floor().long().clamp(0, GRID - 2) for q in (qu, qv))
        a, b = qu - i, qv - j
        index = self.channel_offset + i * GRID + j
        return (index, index + GRID, index + 1, index + GRID + 1), (
            (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b)

    @staticmethod
    def sample(table, indices, weights):
        flat = table.float().reshape(-1)
        result = flat.gather(0, indices[0].reshape(-1)).reshape_as(weights[0]) * weights[0]
        for index, weight in zip(indices[1:], weights[1:]):
            result = result + flat.gather(0, index.reshape(-1)).reshape_as(weight) * weight
        return result

    def forward(self, u, v, coefficients):
        with torch.autocast(u.device.type, enabled=False):
            indices, weights = self.stencil(u, v)
            static = self.sample(self.tables[0], indices, weights)
            regional = torch.zeros_like(static)
            for table, coefficient in zip(self.tables[1:], coefficients.unbind(dim=2)):
                response = self.sample(table, indices, weights).unflatten(1, (GROUPS, CHANNELS // GROUPS))
                regional = regional + (response * coefficient.unsqueeze(2)).flatten(1, 2)
            return static + regional, regional


class RegionConditionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Conv2d(4 * CHANNELS, 32, 1), nn.GELU(),
                                     nn.Conv2d(32, 32, 3, padding=1, groups=32), nn.GELU(),
                                     nn.Conv2d(32, GROUPS * BASES, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    @staticmethod
    def activity(detail):
        with torch.autocast(detail.device.type, enabled=False):
            return (F.avg_pool2d(detail.float().square(), 3, stride=1, padding=1) + EPSILON).sqrt()

    def forward(self, features, scales):
        logits = self.network(torch.cat([soft_compress(x, scale) for x, scale in zip(features, scales)], dim=1))
        return logits.unflatten(1, (GROUPS, BASES)).softmax(dim=2, dtype=torch.float32) - 1 / BASES


class RJRFBaseFusion(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.optical_value = deepcopy(original.optical_value)
        self.sar_value = deepcopy(original.sar_value)
        self.linear = nn.Conv2d(2 * CHANNELS, CHANNELS, 1)
        self.output = nn.Conv2d(CHANNELS, CHANNELS, 1)
        self.condition = RegionConditionNetwork()
        self.surface = JointResponseSurface()
        self.register_buffer("scales", torch.ones(6, 1, CHANNELS, 1, 1))
        with torch.no_grad():
            point = original.transform[1].weight[:, :, 0, 0]
            compress = original.compress.weight[:, :2 * CHANNELS, 0, 0]
            self.linear.weight.copy_((point @ compress)[:, :, None, None])
            self.linear.bias.zero_()
            nn.init.dirac_(self.output.weight)
            self.output.bias.zero_()

    def inputs(self, bo, bs, do, ds):
        return (self.optical_value(bo), self.sar_value(bs), bo, bs,
                self.condition.activity(do), self.condition.activity(ds))

    def forward(self, bo, bs, do, ds, *, diagnostics=False):
        xo, xs, *context = self.inputs(bo, bs, do, ds)
        coefficients = self.condition(context, self.scales[2:])
        curve, regional = self.surface(soft_compress(xo, self.scales[0]),
                                       soft_compress(xs, self.scales[1]), coefficients)
        linear = self.linear(torch.cat((xo, xs), dim=1))
        correction = self.output(linear + curve)
        if not diagnostics:
            return correction
        curve_rms, regional_rms, linear_rms = map(rms, (curve, regional, linear))
        return correction, dict(curve_rms=curve_rms, regional_curve_rms=regional_rms, linear_rms=linear_rms,
                                curve_ratio=curve_rms / (linear_rms + EPSILON),
                                regional_curve_ratio=regional_rms / (curve_rms + EPSILON),
                                pi_spatial_std=coefficients.detach().flatten(-2).std(dim=-1, unbiased=False).mean())


class RJRFBE2(CFDRE2):
    VARIANT = "lwpd_e2_rjrf_b_v1"

    def __init__(self, parent_state):
        super().__init__("CF1")
        self.load_state_dict(parent_state, strict=True)
        self.base_fusion = RJRFBaseFusion(self.base_fusion)
        self.variant = self.VARIANT

    def fuse_features(self, bo, do, bs, ds):
        base = bo + self.base_fusion(bo, bs, do, ds)
        return base, self.detail_fusion(do, ds, base)


def reconstruction_terms(model, optical, sar, encoded, *, diagnostics=False):
    if diagnostics and isinstance(model, RJRFBE2):
        bo, do, bs, ds = encoded
        correction, stats = model.base_fusion(bo, bs, do, ds, diagnostics=True)
        base = bo + correction
        detail = model.detail_fusion(do, ds, base)
    else:
        base, detail = model.fuse_features(*encoded)
        stats = {}
    decoder = model.decoder
    hidden = decoder.encoder_level2(decoder.reduce_channel(torch.cat((base, detail), dim=1)))
    terms = reconstruct(decoder.output, decoder.sigmoid, model.cfdr, hidden, hidden, detail,
                        optical, sar, model.uses_image_skip)
    if diagnostics:
        go, gs, gn = terms.gain.detach().mean(dim=(0, 2, 3)).unbind()
        stats.update(delta_base_rms=rms(base - encoded[0]), fused_detail_rms=rms(detail),
                     gain_o=go, gain_s=gs, gain_null=gn)
    return terms, stats
