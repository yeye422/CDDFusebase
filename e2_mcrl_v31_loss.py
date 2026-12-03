"""Conditional structure amplitude and explicit radiometric coordination."""

import torch
from torch import nn
from torch.nn import functional as F

from e2_mcrl_loss import masked_relation_statistics
from e2_mcrl_v2_loss import EPS, MCRLV2Loss, SCALES, SIDES, reduce_regions

VAR_THRESHOLD = 1e-4
CONF = 1e-4
B_MIN = .35
COORD_FIELDS = ("L_intra", "L_B", "L_T", "L_invalid", "L_I_coord")
AMPLITUDE_FIELDS = ("L_A", "L_A_O", "L_A_S", "L_A_regional", "L_A_global")
LOSS_FIELDS = ("L_rel_v1", "L_sat", *AMPLITUDE_FIELDS, *COORD_FIELDS)


def masked_center(x, mask):
    safe = torch.where(mask, x, 0.)
    n = mask.sum(dim=-1, keepdim=True).clamp_min(1)
    return torch.where(mask, safe - safe.sum(dim=-1, keepdim=True) / n, 0.)


def conditional_residual(source, other, mask):
    with torch.no_grad(), torch.autocast(source.device.type, enabled=False):
        source, other = (masked_center(x.float(), mask) for x in (source, other))
        _, var_other, covariance = masked_relation_statistics(source, other, mask)
        use_ols = var_other > VAR_THRESHOLD
        alpha = torch.where(use_ols, covariance / var_other.clamp_min(VAR_THRESHOLD), 0.)
        return source - alpha.unsqueeze(-1) * other, use_ols


def amplitude_statistics(fused, source, other, mask):
    residual, ols = conditional_residual(source, other, mask)
    _, variance, covariance = masked_relation_statistics(fused, residual, mask)
    target = B_MIN * variance
    deficit = target - covariance
    # At the hinge, FP32 covariance reduction can differ from the target by one ulp.
    active = deficit > torch.finfo(deficit.dtype).eps * target.abs()
    loss = (variance / (variance + CONF)) * torch.where(active, deficit / (variance + EPS).sqrt(), 0.)
    return dict(loss=loss, active=active, variance=variance, covariance=covariance, ols=ols)


class CoordinatedIntensity(nn.Module):
    def __init__(self):
        super().__init__()
        grid = torch.arange(-8, 9, dtype=torch.float32)
        kernel = torch.exp(-grid.square() / (2 * 4**2))
        self.register_buffer("kernel", kernel / kernel.sum())

    def blur(self, values):
        channels = values.shape[1]
        kernel = self.kernel.float()
        horizontal = kernel.view(1, 1, 1, 17).expand(channels, -1, -1, -1)
        vertical = kernel.view(1, 1, 17, 1).expand(channels, -1, -1, -1)
        values = F.conv2d(F.pad(values, (8, 8, 0, 0), mode="replicate"), horizontal, groups=channels)
        return F.conv2d(F.pad(values, (0, 0, 8, 8), mode="replicate"), vertical, groups=channels)

    def forward(self, fused, optical, sar, valid):
        with torch.autocast(fused.device.type, enabled=False):
            fused, optical, sar = fused.float(), optical.detach().float(), sar.detach().float()
            mask = valid.detach() > .5
            safe_f, safe_o, safe_s = (torch.where(mask, x, 0.) for x in (fused, optical, sar))
            target = torch.maximum(safe_o, safe_s)
            blurred = self.blur(torch.cat((safe_f, safe_o, safe_s, target, mask.float()), dim=1))
            bf, bo, bs, bt = (blurred[:, :4] / blurred[:, 4:].clamp_min(EPS)).split(1, dim=1)
            low, high = torch.minimum(bo, bs), torch.maximum(bo, bs)
            upper = high - .25 * (high - (bo + bs) * .5)
            intra = torch.where(mask, ((safe_f - bf) - (target - bt)).abs(), 0.).mean()
            anchor = torch.where(mask, (bf - bt).abs(), 0.).mean()
            interval = torch.where(mask, (low - bf).relu() + (bf - upper).relu(), 0.).mean()
            invalid = (torch.where(mask, 0., fused) - torch.where(mask, 0., optical)).abs().mean()
            values = (intra, anchor, interval, invalid, intra + .25 * anchor + .75 * interval + invalid)
            return dict(zip(COORD_FIELDS, values))


def domain_amplitude(images):
    fused, optical, sar, mask = images
    mask = mask.detach()
    eligible = mask.sum(-1) >= 16
    return [amplitude_statistics(fused, source, other, mask)
            for source, other in ((optical, sar), (sar, optical))], eligible


def amplitude_rates(stats, eligible):
    structural = eligible & (stats["variance"] > VAR_THRESHOLD)
    gain = stats["covariance"].detach() / stats["variance"].clamp_min(VAR_THRESHOLD)
    return (reduce_regions(stats["active"].float(), eligible),
            reduce_regions(gain, structural))


class MCRLV31Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.relation = MCRLV2Loss()
        self.coordination = CoordinatedIntensity()

    def domains(self, fused, optical, sar, valid):
        return self.relation.domains(fused, optical, sar, valid)

    def amplitude(self, fused, optical, sar, valid, *, diagnostics=False):
        with torch.autocast(fused.device.type, enabled=False):
            return self.amplitude_from_domains(self.domains(fused, optical, sar, valid), diagnostics=diagnostics)

    def amplitude_from_domains(self, domains, *, diagnostics=False):
        by_scale, rates = {}, {}
        for scale, images in zip(SCALES, domains):
            sides, eligible = domain_amplitude(images)
            by_scale[scale] = tuple(reduce_regions(side["loss"], eligible) for side in sides)
            if diagnostics:
                for name, stats in zip(SIDES, sides):
                    rate, gain = amplitude_rates(stats, eligible)
                    rates[f"{scale}_{name}_active"] = rate
                    rates[f"{scale}_{name}_gain"] = gain
        local, full = (by_scale[key] for key in SCALES)
        o, s = tuple((a + b) * .5 for a, b in zip(local, full))
        return dict(zip(AMPLITUDE_FIELDS, ((o + s) * .5, o, s, sum(local) * .5, sum(full) * .5))), rates

    def forward(self, fused, optical, sar, valid, *, amplitude_grad=True, coord_grad=True, diagnostics=False):
        with torch.autocast(fused.device.type, enabled=False):
            domains = self.domains(fused, optical, sar, valid)
            relation, _ = self.relation(fused, optical, sar, valid, direct_grad=False)
            track = torch.is_grad_enabled()
            with torch.set_grad_enabled(track and amplitude_grad):
                amplitude, rates = self.amplitude_from_domains(domains, diagnostics=diagnostics)
            with torch.set_grad_enabled(track and coord_grad):
                coordination = self.coordination(fused, optical, sar, valid)
            return dict(L_rel_v1=relation["L_rel_v1"], L_sat=relation["L_sat"], **amplitude, **coordination), rates


def training_objective(intensity, gradient, losses, lambda_r, lambda_a, coordinate):
    total = (losses["L_I_coord"] if coordinate else intensity) + 10 * gradient + lambda_r * losses["L_sat"]
    return total + lambda_a * losses["L_A"] if lambda_a else total
