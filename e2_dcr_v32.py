"""DCR-V3.2 reconstruction, mask-consistent pyramid and image supervision."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from direct_fusion import DirectFusionCDDFuse
from e2_mcrl_loss import MaskConsistentPyramid
from e2_mcrl_v2_loss import MCRLV2Loss

ARMS = ("E2-J", "DCR-J")
EPS = 1e-6
ETA = .85
BASE_TAU = .05
DETAIL_TAUS = (.05, .05)
WINDOW = 9
LAMBDA_K = .1
COMPONENTS = ("L_B", "L_D", "L_sat", "L_con", "L_range", "L_invalid")


class LaplacianPyramid(MaskConsistentPyramid):
    """Use the existing 5-tap Gaussian, with dyadic decimation at both levels."""

    def down(self, x, valid):
        x = torch.where(valid, x, 0.)
        channels = x.shape[1]
        signal = torch.cat((x, valid.float()), dim=1)
        kernel = self.kernel_2.expand(channels + 1, -1, -1, -1)
        result = F.conv2d(F.pad(signal, (2,) * 4, mode="replicate"), kernel, stride=2, groups=channels + 1)
        weights = result[:, -1:]
        support = weights > .5
        return torch.where(support, result[:, :-1] / weights.clamp_min(EPS), 0.), support

    @staticmethod
    def up(x, valid, target):
        size = target.shape[-2:]
        values = torch.cat((torch.where(valid, x, 0.), valid.float()), dim=1)
        values = F.interpolate(values, size=size, mode="bilinear", align_corners=False)
        return torch.where(target, values[:, :-1] / values[:, -1:].clamp_min(EPS), 0.)

    def decompose(self, x, mask):
        intermediate, m1 = self.down(x, mask)
        base, m2 = self.down(intermediate, m1)
        r0 = torch.where(mask, x, 0.) - self.up(intermediate, m1, mask)
        r1 = intermediate - self.up(base, m2, m1)
        return Bands(base, r1, r0), (mask, m1, m2)

    def reconstruct(self, bands, masks):
        m0, m1, m2 = masks
        f1 = self.up(bands.base, m2, m1) + torch.where(m1, bands.r1, 0.)
        raw = self.up(f1, m1, m0) + torch.where(m0, bands.r0, 0.)
        return f1, raw


@dataclass
class Bands:
    base: torch.Tensor
    r1: torch.Tensor
    r0: torch.Tensor


class DCRV32(nn.Module):
    def __init__(self):
        super().__init__()
        e2 = DirectFusionCDDFuse("lwpd_e2")
        self.encoder, self.lwpd = e2.encoder, e2.lwpd
        self.pyramid = LaplacianPyramid()
        # MFO organizes the two-source detail/base feature pairs at dyadic resolutions.
        self.mfo = nn.ModuleList(nn.Conv2d(128, width, 1) for width in (16, 32, 64))
        self.bsc = self.readout(64, 64)
        self.cdf1 = self.readout(33, 32)
        self.cdf0 = self.readout(17, 16)

    @staticmethod
    def readout(inputs, width):
        return nn.Sequential(nn.Conv2d(inputs, width, 3, padding=1), nn.GELU(),
                             nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, optical, sar, valid):
        bo, do, bs, ds = DirectFusionCDDFuse.encode_pair(self, optical, sar)
        with torch.autocast(optical.device.type, enabled=False):
            co, m1 = self.pyramid.down(torch.cat((bo, bs), dim=1).float(), valid)
            co, m2 = self.pyramid.down(co, m1)
            mid, _ = self.pyramid.down(torch.cat((do, ds), dim=1).float(), valid)
        b = self.bsc(self.mfo[2](co)).float().sigmoid()
        up_b = self.pyramid.up(b, m2, m1)
        r1 = self.cdf1(torch.cat((self.mfo[1](mid), up_b), dim=1)).float()
        f1 = up_b + torch.where(m1, r1, 0.)
        up_f1 = self.pyramid.up(f1, m1, valid)
        fine = self.mfo[0](torch.cat((do, ds), dim=1))
        r0 = self.cdf0(torch.cat((fine, up_f1), dim=1)).float()
        bands = Bands(b, r1, r0)
        # Preserve a raw prediction at invalid pixels for the separate invalid penalty.
        return up_f1 + r0, bands


def activity(squared, tau):
    return squared / (squared + tau**2)


def direction_weights(a, b, tau):
    qa, qb = activity(a.square(), tau), activity(b.square(), tau)
    ca, cb = a * qa, b * qb
    total = ca + cb
    positive = total > 0
    p = torch.where(positive, ca / torch.where(positive, total, 1.), .5)
    t = ((torch.minimum(a, b) - tau) / tau).clamp(0., 1.)
    h = t.square() * (3. - 2. * t)
    wa = torch.lerp(p, p.clamp(.35, .65), h)
    return wa, 1. - wa, torch.maximum(qa, qb)


def energy_interval(a, b):
    reference = torch.maximum(a, b)
    return .75 * reference, torch.hypot(a, b), reference


def masked_mean(x, mask):
    return (torch.where(mask, x, 0.).sum(dim=(-2, -1)) /
            mask.sum(dim=(-2, -1)).clamp_min(1)).mean()


def pool(x, width):
    return F.avg_pool2d(x, width, stride=1, padding=width // 2, count_include_pad=False)


def moments(f, o, s, valid, *, centered):
    f, o, s = (torch.where(valid, x, 0.) for x in (f, o, s))
    stack = torch.cat((f, o, s, f.square(), o.square(), s.square(),
                       f * o, f * s, o * s, valid.float()), dim=1)
    local = pool(stack, WINDOW)
    coverage = local[:, -1:]
    mf, mo, ms, ff, oo, ss, fo, fs, os = (local[:, :-1] / coverage.clamp_min(EPS)).split(1, dim=1)
    if centered:
        ff, oo, ss = ff - mf.square(), oo - mo.square(), ss - ms.square()
        fo, fs, os = fo - mf * mo, fs - mf * ms, os - mo * ms
    # A window center contributes only where its pixel is valid and it has local support.
    eligible = valid & (coverage > .5)
    return (mf, mo, ms), (ff.clamp_min(0.), oo.clamp_min(0.), ss.clamp_min(0.)), (fo, fs, os), eligible


def nonzero_sqrt(x):
    # Use an exact zero at the origin and a bounded backward derivative.
    return torch.where(x > 0, x.clamp_min(1e-16).sqrt(), 0.)


def relation(variances, crosses, eligible, tau, eta):
    ff, oo, ss = variances
    fo, fs, os = crosses
    a, b = nonzero_sqrt(oo), nonzero_sqrt(ss)
    wo, ws, gate = direction_weights(a, b, tau)
    nf, no, ns = (x.clamp_min(1e-12).sqrt() for x in (ff, oo, ss))
    rfo, rfs, ros = ((dot / norm).clamp(-1., 1.) for dot, norm in
                    ((fo, nf * no), (fs, nf * ns), (os, no * ns)))
    beta = (-ros / .3).clamp(0., 1.)
    co, cs = a * activity(oo, tau), b * activity(ss, tau)
    ratio = co / (co + cs + EPS)
    anchor_o = pool(torch.where(eligible, ratio, 0.), 3) >= .25 * pool(eligible.float(), 3)
    joint_norm = nonzero_sqrt(wo.square() * (oo / no.square()) + ws.square() * (ss / ns.square())
                              + 2. * wo * ws * ros)
    joint = (eta * joint_norm - wo * rfo - ws * rfs).relu()
    anchor = (eta - torch.where(anchor_o, rfo, rfs)).relu()
    return gate * torch.lerp(joint, anchor, beta), beta, anchor_o


def interval_loss(x, low, high):
    return (low - x).relu() + (x - high).relu()


class DCRLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.pyramid = LaplacianPyramid()
        self.sat = MCRLV2Loss()

    def forward(self, raw, optical, sar, valid, bands=None, *, diagnostics=False):
        with torch.autocast(raw.device.type, enabled=False):
            return self.components(raw.float(), optical.detach().float(), sar.detach().float(),
                                   valid.detach().bool(), bands, diagnostics)

    def components(self, raw, optical, sar, valid, bands, diagnostics):
        pyramid = self.pyramid
        stacked, masks = pyramid.decompose(torch.cat((raw, optical, sar), dim=1), valid)
        m0, m1, m2 = masks
        base, stats = self.base_loss(stacked.base, m2, diagnostics)
        middle, middle_stats = self.detail_loss(stacked.r1, m1, DETAIL_TAUS[0], diagnostics)
        fine, fine_stats = self.detail_loss(stacked.r0, m0, DETAIL_TAUS[1], diagnostics)
        height, width = raw.shape[-2:]
        pad = (0, max(0, 4 - width), 0, max(0, 4 - height))
        sat_inputs = (F.pad(x, pad) for x in (raw, optical, sar, valid)) if any(pad) else (raw, optical, sar, valid)
        l_sat, sat_stats = self.sat(*sat_inputs, direct_grad=False, diagnostics=diagnostics)
        consistency = stacked.base[:, :1].sum() * 0.
        if bands is not None:
            consistency, scale_stats = self.consistency(raw, stacked, bands, masks, diagnostics)
            stats.update(scale_stats)
        losses = dict(L_B=base, L_D=(middle + fine) * .5, L_sat=l_sat["L_sat"], L_con=consistency,
                      L_range=masked_mean((-raw).relu() + (raw - 1.).relu(), valid),
                      L_invalid=masked_mean(raw.abs(), ~valid & valid.any(dim=(-2, -1), keepdim=True)))
        if diagnostics:
            stats.update({f"r{level}_{name}": value for level, values in ((1, middle_stats), (0, fine_stats))
                          for name, value in values.items()})
            stats.update(sat_stats)
            stats.update(range_active=masked_mean(((raw < 0.) | (raw > 1.)).float(), valid),
                         invalid_active=masked_mean((raw != 0.).float(), ~valid & valid.any(dim=(-2, -1), keepdim=True)))
        return losses, stats

    @staticmethod
    def base_loss(values, mask, diagnostics):
        means, variance, cross, eligible = moments(*values.split(1, dim=1), mask, centered=True)
        mf, mo, ms = means
        a, o, s = (nonzero_sqrt(x) for x in variance)
        mu = interval_loss(mf, torch.minimum(mo, ms), torch.maximum(mo, ms))
        sigma = interval_loss(a, torch.minimum(o, s), torch.maximum(o, s))
        rho, beta, optical = relation(variance, cross, eligible, BASE_TAU, .75)
        stats = relation_stats(beta, optical, eligible, base_mu=mu, base_sigma=sigma, base_rho=rho) if diagnostics else {}
        return masked_mean(mu + sigma + rho, eligible), stats

    @staticmethod
    def detail_loss(values, mask, tau, diagnostics):
        f, o, s = values.split(1, dim=1)
        _, squares, cross, eligible = moments(f, o, s, mask, centered=False)
        a, b, c = (nonzero_sqrt(x) for x in squares)
        low, high, reference = energy_interval(b, c)
        env = interval_loss(f, torch.minimum(o, s), torch.maximum(o, s))
        amp = interval_loss(a, low, high)
        direction, beta, optical = relation(squares, cross, eligible, tau, ETA)
        stats = {}
        if diagnostics:
            stats = relation_stats(beta, optical, eligible, amp=amp, direction=direction)
            stats["env_active"] = masked_mean((env > EPS).float(), mask)
            energetic = eligible & (reference > EPS)
            relative = (a / reference.clamp_min(EPS)).detach()
            ratios = relative[energetic]
            for label, quantile in (("p10", .1), ("p50", .5), ("p90", .9)):
                stats[label] = torch.quantile(ratios, quantile) if ratios.numel() else relative.new_tensor(float("nan"))
            stats["lower_cluster"] = masked_mean(((relative - .75).abs() <= .025).float(), energetic)
        return masked_mean(env, mask) + masked_mean(amp + direction, eligible), stats

    def consistency(self, raw, stacked, bands, masks, diagnostics):
        m0, m1, m2 = masks
        p = self.pyramid
        f1, _ = p.reconstruct(bands, masks)
        d1, _ = p.down(f1, m1)
        r0_low, _ = p.down(bands.r0, m0)
        du1, _ = p.down(p.up(f1, m1, m0), m0)
        error_b = stacked.base[:, :1] - bands.base
        error_1 = d1 - bands.base
        error_0 = r0_low - (f1 - du1)
        e_b, e_1, e_0 = (masked_mean(x.abs(), mask) for x, mask in
                         ((error_b, m2), (error_1, m2), (error_0, m1)))
        stats = {}
        if diagnostics:
            base_norm = masked_mean(bands.base.detach().abs(), m2) + EPS
            f1_norm = masked_mean(f1.detach().abs(), m1) + EPS
            stats = dict(E_B=e_b.detach() / base_norm, E_1=e_1.detach() / base_norm,
                         E_0=e_0.detach() / f1_norm)
        return (e_b + e_1 + e_0) / 3., stats


def relation_stats(beta, optical, eligible, **terms):
    anti = eligible & (beta > 0.)
    return dict(anchor_O=masked_mean(optical.float(), anti), anchor_S=masked_mean((~optical).float(), anti),
                anti_rate=masked_mean(anti.float(), eligible),
                **{f"{name}_active": masked_mean((term > EPS).float(), eligible)
                   for name, term in terms.items()})


def objective(losses, weights):
    return (losses["L_B"] + weights["lambda_D"] * losses["L_D"] + weights["lambda_R"] * losses["L_sat"]
            + LAMBDA_K * losses["L_con"] + losses["L_range"] + losses["L_invalid"])
