"""Full DCR-V3.2 feature hierarchy and shared image-domain supervision."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from direct_fusion import DirectFusionCDDFuse
from e2_dcr_v32 import (Bands, DCRLoss, EPS, ETA, LaplacianPyramid, activity, interval_loss,
                        masked_mean, nonzero_sqrt, pool, relation, relation_stats)
from net import TransformerBlock

WINDOWS = (7, 9, 13)  # base, middle, fine
ACTIVITY_QUANTILE = .25
BASE_RELATION = .1
DETAIL_DIRECTION = .05


class CrossScaleDetail(nn.Module):
    def __init__(self, width, upstream):
        super().__init__()
        self.join = nn.Conv2d(4 * width + upstream, width, 1)
        self.context = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d, groups=width)
                                     for d in (1, 2, 3))
        self.refine = nn.Sequential(nn.Conv2d(3 * width, width, 1), nn.GELU(),
                                    nn.Conv2d(width, width, 3, padding=1, groups=width))
        self.head = nn.Conv2d(width, 1, 3, padding=1)

    def forward(self, sources, upstream, valid):
        features = self.join(torch.cat((*sources, upstream), dim=1))
        safe = torch.where(valid, features, 0.)
        features = safe + self.refine(torch.cat([branch(safe) for branch in self.context], dim=1))
        return features, self.head(features).float()


class FullDCRV32(nn.Module):
    def __init__(self):
        super().__init__()
        shared = DirectFusionCDDFuse("lwpd_e2")
        self.encoder, self.lwpd = shared.encoder, shared.lwpd
        self.pyramid = LaplacianPyramid()
        self.base_projection = nn.ModuleList(nn.Conv2d(64, c, 1) for c in (16, 32, 64))
        self.detail_projection = nn.ModuleList(nn.Conv2d(64, c, 1) for c in (16, 32, 64))
        self.detail_feedback = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.GELU(),
                                             nn.Conv2d(16, 16, 1))
        self.feedback_gate = nn.Conv2d(32, 16, 1)
        self.base_relation = nn.Conv2d(64, 16, 1)
        self.base_refine = TransformerBlock(16, 4, 2., False, "WithBias")
        self.base_head = nn.Conv2d(16, 1, 3, padding=1)
        self.middle = CrossScaleDetail(32, 16)
        self.fine = CrossScaleDetail(64, 32)

    def project(self, sources, level):
        bo, do, bs, ds = sources.split(64, dim=1)
        bp, dp = self.base_projection[level], self.detail_projection[level]
        return bp(bo), dp(do), bp(bs), dp(ds)

    def refine_base(self, sources, valid):
        bo, do, bs, ds = sources
        adjusted = []
        for base, detail in ((bo, do), (bs, ds)):
            detail = torch.where(valid, detail, 0.)
            gate = self.feedback_gate(torch.cat((base, detail), dim=1)).sigmoid()
            adjusted.append(base + gate * self.detail_feedback(detail))
        o, s = (torch.where(valid, x, 0.) for x in adjusted)
        related = self.base_relation(torch.cat((o, s, o - s, o * s), dim=1))
        hidden = self.base_refine(torch.where(valid, related, 0.))
        return hidden, 1.2 * self.base_head(hidden).float().sigmoid() - .1

    def forward(self, optical, sar, valid):
        fine = torch.cat(DirectFusionCDDFuse.encode_pair(self, optical, sar), dim=1)
        p = self.pyramid
        with torch.autocast(optical.device.type, enabled=False):
            middle, m1 = p.down(fine.float(), valid)
            coarse, m2 = p.down(middle, m1)
        base_hidden, base = self.refine_base(self.project(coarse, 0), m2)
        mid_hidden, r1 = self.middle(self.project(middle, 1), p.up(base_hidden.float(), m2, m1), m1)
        _, r0 = self.fine(self.project(fine, 2), p.up(mid_hidden.float(), m1, valid), valid)
        bands = Bands(base, r1, r0)
        _, raw = p.reconstruct(bands, (valid, m1, m2))
        return torch.where(valid, raw, r0), bands


def window_moments(values, valid, width, *, centered):
    f, o, s = torch.where(valid, values, 0.).split(1, dim=1)
    terms = torch.cat((f, o, s, f.square(), o.square(), s.square(), f * o, f * s, o * s, valid.float()), dim=1)
    local = pool(terms, width)
    coverage = local[:, -1:]
    mf, mo, ms, ff, oo, ss, fo, fs, os = (local[:, :-1] / coverage.clamp_min(EPS)).split(1, dim=1)
    if centered:
        ff, oo, ss = ff - mf.square(), oo - mo.square(), ss - ms.square()
        fo, fs, os = fo - mf * mo, fs - mf * ms, os - mo * ms
    return (mf, mo, ms), (ff.clamp_min(0.), oo.clamp_min(0.), ss.clamp_min(0.)), (fo, fs, os), valid & (coverage > .5)


def energy_interval(a, b, tau):
    reference = torch.maximum(a * activity(a.square(), tau), b * activity(b.square(), tau))
    return .75 * reference, 1.05 * torch.maximum(a, b), reference


def source_activities(pyramid, optical, sar, valid):
    bands, (m0, m1, m2) = pyramid.decompose(torch.cat((optical, sar), dim=1), valid)
    for index, (values, mask) in enumerate(((bands.base, m2), (bands.r1, m1), (bands.r0, m0))):
        with_dummy = torch.cat((values[:, :1], values), dim=1)
        _, (_, vo, vs), _, eligible = window_moments(with_dummy, mask, WINDOWS[index], centered=index == 0)
        amplitudes = torch.cat((nonzero_sqrt(vo)[eligible], nonzero_sqrt(vs)[eligible]))
        yield amplitudes[amplitudes > EPS]


class FullDCRLoss(DCRLoss):
    def __init__(self, taus):
        super().__init__()
        self.taus = tuple(taus)
        if len(self.taus) != len(WINDOWS) or not all(math.isfinite(t) and t >= EPS for t in self.taus):
            raise ValueError("Expected three finite activity thresholds")

    def components(self, raw, optical, sar, valid, bands, diagnostics):
        stacked, masks = self.pyramid.decompose(torch.cat((raw, optical, sar), dim=1), valid)
        m0, m1, m2 = masks
        base, stats = self.base_loss(stacked.base, m2, diagnostics)
        mid, mid_stats = self.detail_loss(stacked.r1, m1, 1, diagnostics)
        fine, fine_stats = self.detail_loss(stacked.r0, m0, 2, diagnostics)
        h, w = raw.shape[-2:]
        pad = (0, max(0, 4 - w), 0, max(0, 4 - h))
        sat_inputs = (F.pad(x, pad) for x in (raw, optical, sar, valid)) if any(pad) else (raw, optical, sar, valid)
        sat, sat_stats = self.sat(*sat_inputs, direct_grad=False, diagnostics=diagnostics)
        consistency = stacked.base[:, :1].sum() * 0.
        if bands is not None:
            consistency, scale_stats = self.consistency(raw, stacked, bands, masks, diagnostics)
            stats.update(scale_stats)
        image_has_support = valid.any(dim=(-2, -1), keepdim=True)
        invalid = ~valid & image_has_support
        fallback_error = (raw - optical).abs()
        range_error = (-raw).relu() + (raw - 1.).relu()
        if diagnostics:
            for level, values in ((1, mid_stats), (0, fine_stats)):
                stats.update({f"r{level}_{name}": value for name, value in values.items()})
            stats.update(sat_stats, range_active=masked_mean((range_error > EPS).float(), valid),
                         invalid_active=masked_mean((fallback_error > EPS).float(), invalid))
        return dict(L_B=base, L_D=.5 * (mid + fine), L_sat=sat["L_sat"], L_con=consistency,
                    L_range=masked_mean(range_error, valid), L_invalid=masked_mean(fallback_error, invalid)), stats

    def base_loss(self, values, mask, diagnostics):
        means, variance, cross, eligible = window_moments(values, mask, WINDOWS[0], centered=True)
        mf, mo, ms = means
        a, o, s = (nonzero_sqrt(x) for x in variance)
        tau = self.taus[0]
        lo, hi, _ = energy_interval(o, s, tau)
        mu = (mf - .5 * (mo + ms)).abs()
        sigma = interval_loss(a, lo, hi)
        rho, beta, optical = relation(variance, cross, eligible, tau, .75)
        stats = relation_stats(beta, optical, eligible, base_mu=mu, base_sigma=sigma, base_rho=rho) if diagnostics else {}
        return masked_mean(mu + sigma + BASE_RELATION * rho, eligible), stats

    def detail_loss(self, values, mask, level, diagnostics):
        tau = self.taus[level]
        f, o, s = values.split(1, dim=1)
        _, squares, cross, eligible = window_moments(values, mask, WINDOWS[level], centered=False)
        a, b, c = (nonzero_sqrt(x) for x in squares)
        lo, hi, reference = energy_interval(b, c, tau)
        env = interval_loss(f, torch.minimum(o, s), torch.maximum(o, s))
        amp = interval_loss(a, lo, hi)
        direction, beta, optical = relation(squares, cross, eligible, tau, ETA)
        stats = {}
        if diagnostics:
            stats = relation_stats(beta, optical, eligible, amp=amp, direction=direction)
            stats["env_active"] = masked_mean((env > EPS).float(), mask)
            energetic = eligible & (reference > EPS)
            relative = (a / reference.clamp_min(EPS)).detach()
            ratios = relative[energetic]
            for label, q in (("p10", .1), ("p50", .5), ("p90", .9)):
                stats[label] = torch.quantile(ratios, q) if ratios.numel() else relative.new_tensor(float("nan"))
            stats["lower_cluster"] = masked_mean(((relative - .75).abs() <= .025).float(), energetic)
        return masked_mean(env, mask) + masked_mean(amp + DETAIL_DIRECTION * direction, eligible), stats
