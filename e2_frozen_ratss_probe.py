"""Frozen hypotheses for protected Detail substitution and calibrated E2 readout."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from diagnose_fcsr_decoder import gradients, signed_transfer, source_specific_mask
from e2_frozen_mechanism_inputs import EPS, inputs
from e2_frozen_substitution_controls import bisect_output
from e2_lmdm_frozen_probe import blocks_between, render, response_cosine, rms_valid
from e2_substitution_probe import strong_points, structure_strength
from e2_mcrl_v31_loss import CoordinatedIntensity
from run_dcfd_frozen import quantize
from run_e2_iccr_screen import score

AREAS = (0.05, 0.10, 0.15, 0.20)
BUDGET_FRACTION = 0.005
ARMS = {
    "calibration": ("StaticGain", "LocalGain", "ShuffledGain"),
    "substitution": ("CausalSub", "ShuffledSub"),
}


@dataclass
class Supports:
    valid: torch.Tensor
    protected: torch.Tensor
    common: torch.Tensor
    conflict: torch.Tensor
    allowed: torch.Tensor
    reliability: torch.Tensor
    feather: torch.Tensor

    def select(self, area, seed):
        candidates = torch.nonzero((self.allowed & self.reliability.gt(0.0)).flatten()).flatten()
        allowed = torch.nonzero(self.allowed.flatten()).flatten()
        count = min(len(candidates), math.floor(area * int(self.valid.sum())))
        if not count:
            return None
        scores = self.reliability.flatten()[candidates]
        causal = candidates[torch.argsort(scores, descending=True, stable=True)[:count]]
        perm = torch.randperm(len(allowed), generator=torch.Generator().manual_seed(seed)).to(allowed.device)
        shuffled = allowed[perm[:count]]
        selected = []
        for indices in (causal, shuffled):
            mask = torch.zeros_like(self.valid)
            mask.flatten()[indices] = True
            weight = mask * self.feather * F.avg_pool2d(mask.float(), 3, stride=1, padding=1)
            selected.append((mask, weight))
        return tuple(selected)


def percentile(x, valid, q):
    eligible = x[valid]
    return torch.quantile(eligible, q) if eligible.numel() else x.new_tensor(0.0)


def support_maps(o, s, valid, go, gs, local_blur, unique_rms):
    # Gradients may touch a clipped border; require a fully valid 5x5 neighbourhood.
    stable = valid & (F.avg_pool2d(valid.float(), 5, stride=1, padding=2) == 1.0)
    eo, es = (g.square().sum(1, keepdim=True).sqrt() for g in (go, gs))
    high_o = eo.gt(percentile(eo, stable, 0.75))
    high_s = es.gt(percentile(es, stable, 0.75))
    angle = (go * gs).sum(1, keepdim=True).abs() / (eo * es).clamp_min(EPS)
    structure = structure_strength(s, valid, local_blur)
    bright_in_dark = (o < percentile(o, stable, 0.25)) & high_s
    protected = valid & (
        strong_points(s, valid) | (structure >= 0.5) | source_specific_mask(gs, go, stable) | bright_in_dark
    )
    common = stable & ~protected & high_o & high_s & (angle >= 0.7)
    conflict = stable & ~protected & high_o & high_s & (angle < 0.7)
    allowed = stable & ~(protected | common | conflict)
    optical_rank = eo / percentile(eo, stable, 0.9).clamp_min(EPS)
    novelty_rank = unique_rms / percentile(unique_rms, stable, 0.9).clamp_min(EPS)
    reliability = torch.where(allowed & high_o, optical_rank * novelty_rank, 0.0)
    return Supports(valid, protected, common, conflict, allowed, reliability, 1.0 - structure)


def dot(a, b):
    return (a * b).sum(1, keepdim=True)


def orthogonal_part(value, direction):
    norm = dot(direction, direction)
    return value - torch.where(norm > EPS, dot(value, direction) / norm.clamp_min(EPS), 0.0) * direction


def optical_component_replace(optical_detail, sar_detail, fused_detail):
    """Replace only the optical-private component; do not alter the Base projection."""
    optical_private = orthogonal_part(optical_detail, sar_detail)
    norm = dot(optical_private, optical_private)
    coefficient = torch.where(
        norm > EPS, dot(optical_detail - fused_detail, optical_private) / norm.clamp_min(EPS), 0.0
    )
    return coefficient * optical_private, (norm / optical_detail.shape[1]).sqrt()


def fixed_channel_profile(decoder):
    # Independent of validation data: compare each reduce_channel filter's Base and Detail slices.
    weights = decoder.reduce_channel.weight.detach().float()
    base, detail = weights.chunk(2, dim=1)
    norms = [x.flatten(1).norm(dim=1) for x in (base, detail)]
    return (norms[1] / (norms[0] + norms[1]).clamp_min(EPS))[None, :, None, None]


def bounded_dose(functions, directions, baseline, valid, cap):
    limits = [min(1.0, cap / max(EPS, rms_valid(direction, valid))) for direction in directions]
    possible = [rms_valid(fn(limit) - baseline, valid) for fn, limit in zip(functions, limits)]
    target = min(possible)
    if target <= EPS:
        return None
    delivered = [bisect_output(fn, baseline, target, valid, upper) for fn, upper in zip(functions, limits)]
    actual = [rms_valid(image - baseline, valid) for image, _ in delivered]
    if any(abs(value - target) > max(1e-6, target * 0.01) for value in actual):
        return None
    return delivered, target


@torch.inference_mode()
def probe_scene(pair, model, device, areas, index, *, baseline_score=None, smoke=False, modes=tuple(ARMS)):
    o, s, valid, opt8, sar8 = inputs(pair, device)
    bo, do, bs, ds = model.encode_pair(o, s)
    bf, df = model.fuse_features(bo, do, bs, ds)
    decoder = model.decoder
    project = decoder.reduce_channel
    center = project(torch.cat((bf, df), 1))
    # The native E2 projection is bias-free; these are Detail contributions only.
    projected = [project(torch.cat((torch.zeros_like(d), d), 1)) for d in (do, ds, df)]
    delta_sub, unique_rms = optical_component_replace(*projected)
    post = blocks_between(decoder, center, 0, 4)
    base_image = render(decoder, post, 4)
    if smoke:
        torch.testing.assert_close(base_image, model(o, s), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(
            dot(delta_sub, projected[1]), torch.zeros_like(unique_rms), atol=2e-7, rtol=0.0
        )
    grads = (gradients(o), gradients(s))
    baseline_grads = gradients(base_image)
    edges = (source_specific_mask(*grads, valid), source_specific_mask(grads[1], grads[0], valid))
    transfers = [signed_transfer(source, baseline_grads, mask) for source, mask in zip(grads, edges)]
    support = support_maps(o, s, valid, *grads, CoordinatedIntensity().to(device).blur, unique_rms)
    count_valid = int(valid.sum())
    mu = torch.where(valid, post, 0.0).sum((-2, -1), keepdim=True) / max(1, count_valid)
    gain = fixed_channel_profile(decoder) * (post - mu)
    baseline = baseline_score if baseline_score is not None else score(quantize(base_image), opt8, sar8)
    results, detail, coverage = {}, [], []
    for area in areas:
        selected = support.select(area, 42 + index)
        if selected is None:
            for mode in modes:
                coverage.append(
                    (
                        mode,
                        area,
                        "no_support",
                        count_valid,
                        0,
                        int(support.protected.sum()),
                        int(support.common.sum()),
                        int(support.conflict.sum()),
                        None,
                        None,
                    )
                )
            continue
        (real, w), (random, rw) = selected
        selected_count = int(real.sum())
        iou = int((real & random).sum()) / max(1, int((real | random).sum()))
        groups = (
            ("calibration", post, 4, (gain * support.allowed, gain * w, gain * rw)),
            ("substitution", center, 0, (delta_sub * w, delta_sub * rw)),
        )
        for mode, origin, site, directions in groups:
            if mode not in modes:
                continue
            cap = BUDGET_FRACTION * rms_valid(origin, valid)
            # All paths share the frozen Base; do not overwrite protected Decoder output pixels.
            if any(bool(torch.where(support.protected | ~valid, d, 0.0).count_nonzero()) for d in directions):
                raise ValueError("A protected or invalid activation was modified")
            functions = [lambda scale, d=d: render(decoder, origin + scale * d, site) for d in directions]
            matched = bounded_dose(functions, directions, base_image, valid, cap)
            counts = (
                count_valid,
                selected_count,
                int(support.protected.sum()),
                int(support.common.sum()),
                int(support.conflict.sum()),
                iou,
            )
            if matched is None:
                coverage.append((mode, area, "unmatched", *counts, None))
                continue
            delivered, target = matched
            coverage.append((mode, area, "matched", *counts, target))
            for arm, d, (image, scale) in zip(ARMS[mode], directions, delivered):
                results[mode, area, arm] = score(quantize(image), opt8, sar8)
                gradient = gradients(image)
                edge = [signed_transfer(g, gradient, m) for g, m in zip(grads, edges)]
                inside = support.protected
                detail.append(
                    (
                        mode,
                        area,
                        arm,
                        rms_valid(d * scale, valid),
                        rms_valid(image - base_image, valid),
                        rms_valid(image - base_image, inside),
                        cap,
                        scale,
                        *(
                            now - old if now is not None and old is not None else None
                            for now, old in zip(edge, transfers)
                        ),
                        *(response_cosine(gradient - baseline_grads, g, m) for g, m in zip(grads, edges)),
                    )
                )
    return baseline, results, detail, coverage
