"""Source-only support and paired image-domain substitution probes."""

import torch
from torch.nn import functional as F

from e2_mcrl_v31_diagnostics import rms
from e2_mcrl_v31_loss import CONF, EPS, VAR_THRESHOLD

BUDGET = .01
AREA_LIMIT = .20
MAX_WEIGHT = .95
ALPHA = 1.
NEAR_ZERO = 1e-10
RMS_TOLERANCE = 1e-6
METHODS = ("SparseAmp", "DetailAdd", "FullSub", "DetailSub")
RAW_METHODS = METHODS[1:]
BASE_SUB = "BaseSub"
SPEC = dict(gaussian_size=17, gaussian_sigma=4., other_variance_floor=VAR_THRESHOLD,
            max_support=AREA_LIMIT, max_weight=MAX_WEIGHT, smoothing_size=3,
            structure_reference_quantile=.90, point_window=7, point_dilation=3,
            mad_scale=1.4826, point_mad_multiplier=3., point_residual_floor=2/255,
            alpha=ALPHA, rms_budget=BUDGET, rms_tolerance=RMS_TOLERANCE,
            sparse_scale="normalize masked gradient to .01 RMS before clipping",
            rms_reference="clamped FP32 baseline over the full valid mask",
            raw_rms_cap=BUDGET)


def masked_lowpass(blur, values, valid):
    safe = torch.where(valid, values, 0.)
    smooth = blur(torch.cat((safe, valid.float()), dim=1))
    return smooth[:, :-1] / smooth[:, -1:].clamp_min(EPS)


def structure_strength(sar, valid, blur):
    # At a missing neighbour, the centre is the available value for the derivative.
    filled = torch.where(valid, sar, 0.)
    image = F.pad(filled, (1, 1, 1, 1), mode="replicate")
    mask = F.pad(valid.float(), (1, 1, 1, 1), mode="replicate") > .5
    horizontal = .5 * (torch.where(mask[..., 1:-1, 2:], image[..., 1:-1, 2:], filled)
                       - torch.where(mask[..., 1:-1, :-2], image[..., 1:-1, :-2], filled))
    vertical = .5 * (torch.where(mask[..., 2:, 1:-1], image[..., 2:, 1:-1], filled)
                     - torch.where(mask[..., :-2, 1:-1], image[..., :-2, 1:-1], filled))
    xx, yy, xy = masked_lowpass(blur, torch.cat((horizontal.square(), vertical.square(), horizontal * vertical), 1),
                                valid).split(1, dim=1)
    eigen = (.5 * (xx + yy + ((xx - yy).square() + 4 * xy.square()).sqrt())).clamp_min(0.)
    if not bool(valid.any()):
        return torch.zeros_like(eigen)
    reference = torch.quantile(eigen[valid], SPEC["structure_reference_quantile"]).clamp_min(EPS)
    return torch.where(valid, eigen / (eigen + reference), 0.)


def strong_points(sar, valid):
    padded = F.pad(torch.where(valid, sar, torch.nan), (3,) * 4, mode="replicate")
    neighbors = F.unfold(padded, 7).reshape(1, 49, *sar.shape[-2:])
    center = torch.nanmedian(neighbors, dim=1, keepdim=True).values
    mad = torch.nanmedian((neighbors - center).abs(), dim=1, keepdim=True).values
    threshold = (SPEC["point_mad_multiplier"] * SPEC["mad_scale"] * mad).clamp_min(SPEC["point_residual_floor"])
    points = valid & (sar - center > threshold)
    return valid & (F.max_pool2d(points.float(), 3, stride=1, padding=1) > 0.)


def source_support(optical, sar, valid, blur):
    o, s = (torch.where(valid, x, 0.) for x in (optical, sar))
    mo, ms, oo, ss, os = masked_lowpass(blur, torch.cat((o, s, o.square(), s.square(), o * s), 1), valid).split(1, dim=1)
    vo, vs, cov = (oo - mo.square()).clamp_min(0.), (ss - ms.square()).clamp_min(0.), os - mo * ms
    unique = (vo - torch.where(vs > VAR_THRESHOLD, cov.square() / vs.clamp_min(VAR_THRESHOLD), 0.)).clamp_min(0.)
    optical_strength = unique / (unique + CONF) * unique.sqrt()
    structural = structure_strength(sar, valid, blur)
    points = strong_points(sar, valid)
    protection = torch.maximum(structural, points.float())
    eligible = valid & (unique > VAR_THRESHOLD) & (protection < .5) & ~points
    ranked = (optical_strength * (1 - protection)).masked_fill(~eligible, -torch.inf).flatten()
    count = min(int(valid.sum()) // 5, int(eligible.sum()))
    support = torch.zeros_like(valid)
    if count:
        indices = torch.argsort(ranked, descending=True, stable=True)[:count]
        support.flatten()[indices] = True
    weight = MAX_WEIGHT * support * F.avg_pool2d(support.float(), 3, stride=1, padding=1)
    return support, weight, protection, points, eligible


def amplitude_direction(criterion, fused, optical, sar, valid):
    with torch.inference_mode(False), torch.enable_grad():
        f = fused.detach().float().clone().requires_grad_(True)
        o, s, m = (x.detach().clone() for x in (optical, sar, valid))
        losses, _ = criterion.amplitude(f, o, s, m)
        grad, = torch.autograd.grad(losses["L_A"], f)
        if not bool(grad.isfinite().all()):
            raise FloatingPointError("Non-finite SparseAmp output gradient")
        return -grad.detach()


def matched_scales(fused, directions, valid):
    """Return as-delivered FP32 perturbations using a shared RMS after gamut clipping."""
    baseline = fused.clamp(0, 1)
    valid_count = valid.sum().clamp_min(1)
    raw = (torch.where(valid, directions, 0.).square().sum((1, 2, 3), keepdim=True) / valid_count).sqrt()
    maximum = (BUDGET / raw.clamp_min(NEAR_ZERO)).clamp(max=1.)

    def width(scale):
        deltas = (fused + scale * directions).clamp(0, 1) - baseline
        return (torch.where(valid, deltas, 0.).square().sum((1, 2, 3), keepdim=True) / valid_count).sqrt()

    possible = width(maximum)
    target = float(possible.min().clamp(max=BUDGET))
    if target <= NEAR_ZERO:
        return torch.zeros_like(maximum), possible.flatten(), 0.
    lo, hi = torch.zeros_like(maximum), maximum
    for _ in range(24):
        mid = (lo + hi) * .5
        within = width(mid) <= target
        lo, hi = torch.where(within, mid, lo), torch.where(within, hi, mid)
    return lo, possible.flatten(), target


@torch.no_grad()
def build_candidates(criterion, fused, optical, sar, valid, *, include_base_sub=False):
    if fused.shape != optical.shape or fused.shape != sar.shape or fused.shape != valid.shape or fused.shape[:2] != (1, 1):
        raise ValueError("Expected aligned, one-scene grayscale inputs")
    with torch.autocast(fused.device.type, enabled=False):
        fused, optical, sar = (x.float() for x in (fused, optical, sar))
        valid = valid > .5
        blur = criterion.coordination.blur
        support, weight, protection, points, eligible = source_support(optical, sar, valid, blur)
        low = masked_lowpass(blur, torch.cat((optical, fused), 1), valid)
        detail_o, detail_f = (torch.cat((optical, fused), 1) - low).split(1, dim=1)
        amp = amplitude_direction(criterion, fused, optical, sar, valid) * weight
        magnitude = rms(amp, valid)
        amp_scale = BUDGET / float(magnitude) if float(magnitude) > NEAR_ZERO else 0.
        amp = amp * amp_scale
        directions = torch.cat((amp, weight * detail_o, weight * (optical - fused), weight * (detail_o - detail_f)))
        methods = METHODS
        if include_base_sub:
            base_o, base_f = low.split(1, dim=1)
            directions = torch.cat((directions, weight * (base_o - base_f)))
            methods = (*METHODS, BASE_SUB)
        scales, achievable, target = matched_scales(fused, directions, valid)
        reference = fused.clamp(0, 1)
        claimed = {}
        for idx, name in enumerate(methods):
            variants = (("RMS", scales[idx:idx + 1]),)
            if name in RAW_METHODS:
                variants += (("Alpha1", ALPHA),)
            for protocol, scale in variants:
                image = torch.where(support, fused + scale * directions[idx:idx + 1], fused)
                delta = image.clamp(0, 1) - reference
                claimed[f"{protocol}-{name}"] = dict(image=image, actual_rms=float(rms(delta, valid)),
                    support_rms=float(rms(delta, support)), raw_rms=float(rms(image - fused, valid)),
                    scale=float(scale) * (amp_scale if name == "SparseAmp" else 1.),
                    max_rms=float(achievable[idx]), clipping_fraction=float(
                        (((image < 0.) | (image > 1.)) & support).sum() / support.sum().clamp_min(1)))
        errors = [abs(item["actual_rms"] - target) for name, item in claimed.items() if name.startswith("RMS-")]
        matched = target > NEAR_ZERO and max(errors) <= RMS_TOLERANCE
        return claimed, dict(support=support, weight=weight, protection=protection, points=points,
                             eligible=eligible, target_rms=target, matched=matched)
