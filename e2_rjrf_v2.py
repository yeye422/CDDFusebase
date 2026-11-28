"""CF1 Base fusion with an initially zero joint response on value-source contributions."""

import torch
from einops import rearrange
from torch.nn import functional as F

from direct_fusion import CrossModalBaseFusion
from e2_cfdr import CFDRE2
from e2_rjrf import BASES, CHANNELS, EPSILON, GRID, JointResponseSurface, RJRFBE2, RegionConditionNetwork, rms, soft_compress


class RJRFV2BaseFusion(CrossModalBaseFusion):
    def __init__(self, original):
        super().__init__()
        if original.channels != CHANNELS or any(layer.bias is not None for layer in (
                original.compress, original.transform[0], original.transform[1])):
            raise ValueError("RJRF-B-V2 requires the bias-free CF1 Base fusion")
        self.load_state_dict(original.state_dict(), strict=True)
        self.condition = RegionConditionNetwork()
        self.surface = JointResponseSurface()
        self.register_buffer("scales", torch.ones(6, 1, CHANNELS, 1, 1))

    def attention_features(self, bo, bs):
        oq, ok = self.optical_qk(self.optical_norm(bo)).chunk(2, dim=1)
        sq, sk = self.sar_qk(self.sar_norm(bs)).chunk(2, dim=1)
        ov, sv = self.optical_value(bo), self.sar_value(bs)
        os, _ = self._interaction(oq, sk, sv, self.raw_temperature_os)
        so, _ = self._interaction(sq, ok, ov, self.raw_temperature_so)
        h, w = bo.shape[-2:]
        os, so = (rearrange(response, "b head c (h w) -> b (head c) h w", h=h, w=w) for response in (os, so))
        return ov, sv, os, so

    def preactivations(self, bo, bs):
        ov, sv, os, so = self.attention_features(bo, bs)
        hidden = self.compress(torch.cat((ov, sv, os, so), dim=1))
        raw = self.transform[1](self.transform[0](hidden))
        w = self.compress.weight
        h_o = F.conv2d(ov, w[:, :CHANNELS]) + F.conv2d(so, w[:, 3 * CHANNELS:])
        z_o = self.transform[1](self.transform[0](h_o))
        return raw, z_o, raw - z_o

    def context(self, bo, bs, do, ds):
        return bo, bs, self.condition.activity(do), self.condition.activity(ds)

    def inputs(self, bo, bs, do, ds):
        _, z_o, z_s = self.preactivations(bo, bs)
        return z_o, z_s, *self.context(bo, bs, do, ds)

    def forward(self, bo, bs, do, ds, *, diagnostics=False):
        z, z_o, z_s = self.preactivations(bo, bs)
        u, v = (soft_compress(value, scale) for value, scale in zip((z_o, z_s), self.scales[:2]))
        coefficients = self.condition(self.context(bo, bs, do, ds), self.scales[2:])
        curve, regional = self.surface(u, v, coefficients)
        inherited = self.transform[2](z)
        correction = inherited + curve.to(z.dtype)
        if not diagnostics:
            return correction
        static_rms, curve_rms, regional_rms = map(rms, (inherited, curve, regional))
        # Occupancy of either outer LUT interval, and near the clipped endpoints.
        edge = 1 - 2 / (GRID - 1)
        stats = dict(curve_rms=curve_rms, regional_curve_rms=regional_rms, linear_rms=static_rms,
                     curve_ratio=curve_rms / (static_rms + EPSILON), regional_curve_ratio=regional_rms / (curve_rms + EPSILON),
                     pi_spatial_std=coefficients.detach().flatten(-2).std(dim=-1, unbiased=False).mean())
        for label, values in (("o", u.detach().abs()), ("s", v.detach().abs())):
            stats[f"lut_outer_{label}"] = (values >= edge).float().mean()
            stats[f"lut_near_endpoint_{label}"] = (values >= .95).float().mean()
        return correction, stats


class RJRFV2E2(RJRFBE2):
    VARIANT = "lwpd_e2_rjrf_b_v2"

    def __init__(self, parent_state):
        # Reuse the V1 integration and diagnostic signatures, with all CF1 weights loaded.
        CFDRE2.__init__(self, "CF1")
        self.load_state_dict(parent_state, strict=True)
        self.base_fusion = RJRFV2BaseFusion(self.base_fusion)
        self.variant = self.VARIANT
