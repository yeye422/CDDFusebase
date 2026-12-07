"""Frozen R0–R4 structure evidence and paired synthetic misregistration."""

import math

import torch
from torch.nn import functional as F

from e2_local_correspondence import EPSILON, NO_MATCH_SCORE, OFFSETS, TEMPERATURE, reciprocal_weights
from e2_frozen_mechanism_inputs import inputs
from lwpd import HaarDWT2D

SIGMAS = (1.0, 2.0)
DESCRIPTORS = ("R0", "R1", "R2", "R3a", "R3b", "Rold", "R4a", "R4b")
ROI_LABELS = ("line", "point", "speckle", "water_shadow", "misaligned")


def shift(x, dy, dx, fill=0):
    h, w = x.shape[-2:]
    pad = F.pad(x, (abs(dx), abs(dx), abs(dy), abs(dy)), value=fill)
    y, z = abs(dy) - dy, abs(dx) - dx
    return pad[..., y : y + h, z : z + w]


def gaussian(x, sigma):
    n = math.ceil(3 * sigma)
    u = torch.arange(-n, n + 1, device=x.device, dtype=x.dtype)
    k = (-0.5 * (u / sigma).square()).exp()
    k = k / k.sum()
    kernel = (k[:, None] * k[None, :])[None, None].expand(x.shape[1], 1, -1, -1)
    return F.conv2d(F.pad(x, (n,) * 4, mode="replicate"), kernel, groups=x.shape[1])


def tensor_fields(features, valid, sigma):
    x = torch.where(valid, features, 0.0)
    interior = valid & shift(valid, 0, 1) & shift(valid, 0, -1) & shift(valid, 1, 0) & shift(valid, -1, 0)
    gx = torch.where(interior, 0.5 * (shift(x, 0, -1) - shift(x, 0, 1)), 0.0)
    gy = torch.where(interior, 0.5 * (shift(x, -1, 0) - shift(x, 1, 0)), 0.0)
    moments = torch.cat(
        (gx.square().mean(1, keepdim=True), gy.square().mean(1, keepdim=True), (gx * gy).mean(1, keepdim=True)),
        1,
    )
    xx, yy, xy = (gaussian(moments, sigma) / gaussian(interior.float(), sigma).clamp_min(EPSILON)).chunk(3, 1)
    energy = xx + yy
    delta = ((xx - yy).square() + 4 * xy.square()).sqrt()
    trace = energy[interior]
    ref = torch.quantile(trace, 0.9).clamp_min(EPSILON) if trace.numel() else energy.new_tensor(1.0)
    normalized = energy / (energy + ref)
    linear = (delta / energy.clamp_min(EPSILON)).clamp(0, 1)
    point = ((energy.square() - delta.square()).clamp_min(0.0) / energy.square().clamp_min(EPSILON**2)).clamp(
        0, 1
    )
    direction = torch.cat((xx - yy, 2 * xy), 1) / delta.clamp_min(EPSILON)
    return normalized, linear, point, direction


def descriptors(features, valid):
    # Work on the historical Haar grid so the same displacement radius has the same units.
    bands, _ = HaarDWT2D().to(features.device)(features)
    f = bands[0] * 0.5
    low = F.avg_pool2d(f, 3, stride=1, padding=1, count_include_pad=False)
    local = F.normalize(f - low, dim=1, eps=EPSILON)
    fine, coarse = (tensor_fields(f, valid, sigma) for sigma in SIGMAS)
    ef, lf, pf, df = fine
    ec, lc, pc, dc = coarse
    persistence = (ef * ec).sqrt()
    line = (lf * lc).sqrt()
    point = (pf * pc).sqrt()
    strength = persistence * torch.maximum(line, point)
    unit = F.normalize(
        torch.cat(
            (
                persistence,
                persistence * line,
                persistence * point,
                df * line * persistence,
                dc * line * persistence,
            ),
            1,
        ),
        dim=1,
        eps=EPSILON,
    )
    haar = F.normalize(
        F.avg_pool2d(torch.cat(bands[1:], 1).abs() * valid, 3, stride=1, padding=1, count_include_pad=False),
        dim=1,
        eps=EPSILON,
    )
    return dict(
        amplitude=f.square().mean(1, keepdim=True).sqrt(),
        local=local,
        single=ef * torch.maximum(lf, pf),
        weight=strength,
        multi=unit,
        haar=haar,
    )


def reciprocal(optical, sar, valid, radius):
    if radius == 1:
        return reciprocal_weights(optical, sar, valid)[0], OFFSETS
    offsets = tuple((y, x) for y in range(-radius, radius + 1) for x in range(-radius, radius + 1))
    scores = torch.cat([(optical * shift(sar, -y, -x)).sum(1, keepdim=True) for y, x in offsets], 1)
    support = torch.cat([shift(valid, -y, -x) for y, x in offsets], 1)
    scores = scores.masked_fill(~support | (scores <= NO_MATCH_SCORE), -torch.inf)

    def reverse(values, fill):
        return torch.cat(
            [
                shift(values[:, len(offsets) - i - 1 : len(offsets) - i], -y, -x, fill)
                for i, (y, x) in enumerate(offsets)
            ],
            1,
        )

    def prob(values):
        null = torch.full_like(values[:, :1], NO_MATCH_SCORE)
        return (torch.cat((values, null), 1) / TEMPERATURE).softmax(1)[:, :-1]

    return prob(scores) * reverse(prob(reverse(scores, -torch.inf)), 0.0), offsets


def winner(weights, offsets, guarded=False):
    best = weights.topk(2, dim=1)
    top, second = best.values.split(1, dim=1)
    offset = weights.new_tensor(offsets)[best.indices[:, :1, ...].squeeze(1)].permute(0, 3, 1, 2)
    accepted = top > 0.0
    if guarded:
        median = weights.median(dim=1, keepdim=True).values
        accepted &= (top - second > 0.01) & (top - median > 0.02)
        counts = F.avg_pool2d(accepted.float(), 3, stride=1, padding=1)
        local = F.avg_pool2d(offset * accepted, 3, stride=1, padding=1) / counts.clamp_min(EPSILON)
        consistent = ((offset - local).abs().sum(1, keepdim=True) <= 1.0) | (counts < 0.3)
        accepted &= consistent
    return torch.where(accepted, offset, 0.0), accepted, top - second


def relationship_maps(desc_o, desc_s, valid):
    strength = (desc_o["weight"] * desc_s["weight"]).sqrt()
    r1 = (desc_o["local"] * desc_s["local"]).sum(1, keepdim=True).clamp_min(0.0)
    raw, offsets = reciprocal(desc_o["multi"], desc_s["multi"], valid, 1)
    weighted = raw * torch.cat(
        [(desc_o["weight"] * shift(desc_s["weight"], -y, -x)).sqrt() for y, x in offsets], 1
    )
    return {
        "R0": (desc_o["amplitude"] * desc_s["amplitude"]).sqrt(),
        "R1": r1,
        "R2": (desc_o["single"] * desc_s["single"]).sqrt(),
        "R3a": strength,
        "R3b": weighted.max(1, keepdim=True).values,
        "Rold": reciprocal(desc_o["haar"], desc_s["haar"], valid, 1)[0].max(1, keepdim=True).values,
    }


def displacement_rows(scene, left, right, valid):
    rows = []
    for axis in (0, 1):
        for distance in range(4):
            truth = (distance, 0) if axis == 0 else (0, distance)
            target_mask = shift(valid, *truth)
            expected = valid & shift(target_mask, -truth[0], -truth[1])
            moved = {key: shift(value, *truth) for key, value in right.items()}
            offset = (valid.shape[-2] // 3, valid.shape[-1] // 3)
            rolled = moved["multi"].roll(offset, (-2, -1))
            rolled_strength = moved["weight"].roll(offset, (-2, -1))
            for radius in (1, 2):
                old, offsets = reciprocal(left["haar"], moved["haar"], target_mask, radius)
                raw, _ = reciprocal(left["multi"], moved["multi"], target_mask, radius)
                weighted = raw * torch.cat(
                    [(left["weight"] * shift(moved["weight"], -y, -x)).sqrt() for y, x in offsets], 1
                )
                prior = weighted.new_tensor(
                    [math.exp(-(y * y + x * x) / (2 * radius**2)) for y, x in offsets]
                )[None, :, None, None]
                weighted = weighted * prior
                corrupt, _ = reciprocal(left["multi"], rolled, target_mask, radius)
                corrupt = (
                    corrupt
                    * prior
                    * torch.cat(
                        [(left["weight"] * shift(rolled_strength, -y, -x)).sqrt() for y, x in offsets], 1
                    )
                )
                best, keep, gap = winner(weighted, offsets, True)
                stay = weighted[:, offsets.index((0, 0)) : offsets.index((0, 0)) + 1] > 0
                cases = {
                    "R3a": (torch.zeros_like(best), stay, gap * 0),
                    "R3b": (best, keep, gap),
                    "R3b_raw": winner(raw, offsets),
                    "Rold": winner(old, offsets),
                    "R4a": winner(corrupt, offsets, True),
                    "R4b": (-best, keep, gap),
                }

                def reverse_edges(weights):
                    return torch.cat(
                        [
                            shift(weights[:, len(offsets) - i - 1 : len(offsets) - i], -y, -x)
                            for i, (y, x) in enumerate(offsets)
                        ],
                        1,
                    )

                reverse_old = winner(reverse_edges(old), offsets)[1]
                reverse_raw = winner(reverse_edges(raw), offsets)[1]
                reverse_weighted = winner(reverse_edges(weighted), offsets, True)[1]
                reverse_corrupt = winner(reverse_edges(corrupt), offsets, True)[1]
                reverse_center = (
                    reverse_edges(weighted)[:, offsets.index((0, 0)) : offsets.index((0, 0)) + 1] > 0
                )
                reverse_map = dict(
                    R3a=reverse_center,
                    R3b=reverse_weighted,
                    R3b_raw=reverse_raw,
                    Rold=reverse_old,
                    R4a=reverse_corrupt,
                    R4b=reverse_weighted,
                )
                for arm, (offset, accepted, margin) in cases.items():
                    eligible = expected
                    count = int(eligible.sum())
                    support = accepted & eligible
                    n = int(support.sum())
                    error = (
                        (offset - offset.new_tensor(truth)[None, :, None, None])
                        .square()
                        .sum(1, keepdim=True)
                        .sqrt()
                    )
                    jumps = []
                    for sy, sx in ((1, 0), (0, 1)):
                        chosen = support & shift(support, sy, sx)
                        discontinuous = (offset - shift(offset, sy, sx)).abs().sum(1, keepdim=True) > 1.0
                        jumps.append((int((discontinuous & chosen).sum()), int(chosen.sum())))
                    reverse_at_truth = shift(reverse_map[arm], -truth[0], -truth[1])
                    double_reject = int((eligible & ~accepted & ~reverse_at_truth).sum())
                    rows.append(
                        (
                            scene,
                            axis,
                            distance,
                            radius,
                            arm,
                            count,
                            n,
                            float(error[eligible].mean()) if count else None,
                            float(error[support].mean()) if n else None,
                            float(margin[support].mean()) if n else None,
                            double_reject / count if count else None,
                            sum(a for a, _ in jumps) / max(1, sum(b for _, b in jumps)) if n else None,
                        )
                    )
    return rows


@torch.inference_mode()
def scene_relationship(scene, pair, model, device):
    o, s, valid, _, _ = inputs(pair, device)
    _, od, _, sd = model.encode_pair(o, s)
    mask = (
        F.avg_pool2d(
            F.pad(valid.float(), (0, valid.shape[-1] % 2, 0, valid.shape[-2] % 2), mode="replicate"), 2
        )
        == 1
    )
    left, right = (descriptors(x, mask) for x in (od, sd))
    # Offset is scored relative to the supplied paired grid, which may have residual real misregistration.
    return displacement_rows(scene, left, right, mask), relationship_maps(left, right, mask), mask
