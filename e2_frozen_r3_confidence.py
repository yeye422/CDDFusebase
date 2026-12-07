"""Decompose the R3b rejection cascade on the fixed half-resolution grid."""

import math

import torch
from torch.nn import functional as F

from e2_frozen_mechanism_inputs import inputs
from e2_frozen_relation_evidence import EPSILON, descriptors, reciprocal, shift, winner
from e2_frozen_relation_v2 import pre_lwpd_features
from lwpd import HaarDWT2D

ABSOLUTE = (0.01, 0.02)
RELATIVE = (0.10, 0.20)
ARMS = ("R3a_zero", "Rold", "R3b_abs", "R3b_relative", "R3b_weighted_no_guard")


def gate_components(weights, offsets, thresholds, *, relative):
    top2 = weights.topk(2, dim=1)
    top, second = top2.values.split(1, dim=1)
    med = weights.median(dim=1, keepdim=True).values
    raw = top > 0.0
    denominator = top.clamp_min(1e-12) if relative else 1.0
    second_ok = (top - second) / denominator > thresholds[0]
    median_ok = (top - med) / denominator > thresholds[1]
    before = raw & second_ok & median_ok
    offset = weights.new_tensor(offsets)[top2.indices[:, 0]].permute(0, 3, 1, 2)
    density = F.avg_pool2d(before.float(), 3, stride=1, padding=1)
    local = F.avg_pool2d(offset * before, 3, stride=1, padding=1) / density.clamp_min(EPSILON)
    accepted = before & (((offset - local).abs().sum(1, keepdim=True) <= 1.0) | (density < 0.3))
    return (
        offset,
        accepted,
        (raw, raw & ~second_ok, raw & ~median_ok, raw & ~second_ok & ~median_ok, before, before & ~accepted),
    )


def shifted_rows(scene, left, right, valid):
    cascade, metrics = [], []
    for axis in (0, 1):
        for distance in range(4):
            truth = (distance, 0) if axis == 0 else (0, distance)
            mask = shift(valid, *truth)
            support = valid & shift(mask, -truth[0], -truth[1])
            n = int(support.sum())
            moved = {key: shift(x, *truth) for key, x in right.items() if key in ("haar", "multi", "weight")}
            raw, offsets = reciprocal(left["multi"], moved["multi"], mask, 1)
            weighted = raw * torch.cat(
                [(left["weight"] * shift(moved["weight"], -y, -x)).sqrt() for y, x in offsets], 1
            )
            prior = weighted.new_tensor([math.exp(-(y * y + x * x) / 2.0) for y, x in offsets])[
                None, :, None, None
            ]
            weighted = weighted * prior
            old, _ = reciprocal(left["haar"], moved["haar"], mask, 1)
            old_offset, old_ok, _ = winner(old, offsets)
            abs_offset, abs_ok, abs_funnel = gate_components(weighted, offsets, ABSOLUTE, relative=False)
            rel_offset, rel_ok, rel_funnel = gate_components(weighted, offsets, RELATIVE, relative=True)
            for name, counts, ok in (("absolute", abs_funnel, abs_ok), ("relative", rel_funnel, rel_ok)):
                cascade.append(
                    (
                        scene,
                        axis,
                        distance,
                        n,
                        name,
                        *(int((support & m).sum()) for m in counts),
                        int((support & ok).sum()),
                    )
                )
            center = offsets.index((0, 0))
            all_arms = {
                "R3a_zero": (torch.zeros_like(abs_offset), weighted[:, center : center + 1] > 0.0),
                "Rold": (old_offset, old_ok),
                "R3b_abs": (abs_offset, abs_ok),
                "R3b_relative": (rel_offset, rel_ok),
                "R3b_weighted_no_guard": (abs_offset, weighted.max(1, keepdim=True).values > 0.0),
            }
            shared_accept = support & rel_ok & abs_ok
            count_shared = int(shared_accept.sum())
            for name, (offset, ok) in all_arms.items():
                true = offset.new_tensor(truth)[None, :, None, None]
                raw_error = (offset - true).square().sum(1, keepdim=True).sqrt()
                error = (torch.where(ok, offset, 0.0) - true).square().sum(1, keepdim=True).sqrt()
                accepted = ok & support
                k = int(accepted.sum())
                metrics.append(
                    (
                        scene,
                        axis,
                        distance,
                        name,
                        n,
                        k,
                        k / n if n else None,
                        float(error[support].mean()) if n else None,
                        float(raw_error[accepted].mean()) if k else None,
                        count_shared,
                        (
                            float(raw_error[shared_accept].mean())
                            if count_shared and name in ("R3b_abs", "R3b_relative")
                            else None
                        ),
                    )
                )
    return cascade, metrics


@torch.inference_mode()
def relation_scene(scene, pair, model, device):
    optical, sar, valid, _, _ = inputs(pair, device)
    shared = pre_lwpd_features(model, optical, sar)
    _, od, _, sd = model.lwpd(*shared, sar_image=sar)
    mask = (
        F.avg_pool2d(
            F.pad(valid.float(), (0, valid.shape[-1] % 2, 0, valid.shape[-2] % 2), mode="replicate"), 2
        )
        == 1
    )
    haar = HaarDWT2D().to(device)
    descriptors_by_source = []
    for geometry, detail in zip(shared, (od, sd)):
        values = descriptors(geometry, mask)
        bands, _ = haar(detail.float())
        values["haar"] = F.normalize(
            F.avg_pool2d(torch.cat(bands[1:], 1).abs() * mask, 3, stride=1, padding=1, count_include_pad=False),
            dim=1,
            eps=EPSILON,
        )
        descriptors_by_source.append(values)
    return shifted_rows(scene, *descriptors_by_source, mask)
