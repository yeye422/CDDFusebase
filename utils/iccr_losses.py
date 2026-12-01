"""Signed multisize region relations for optical–SAR fusion."""

import torch
from torch.nn import functional as F


SCALES = (2, 4, 8)
EPS = 0.01


def adjacent(pooled):
    return pooled[..., 1:] - pooled[..., :-1], pooled[..., 1:, :] - pooled[..., :-1, :]


def relation_error(fused, source, masks=None):
    fused, source = adjacent(fused), adjacent(source)
    if masks is None:
        masks = tuple(torch.ones_like(x, dtype=torch.bool) for x in fused)

    def summed(terms):
        return sum(term.flatten(1).sum(dim=1) for term in terms)

    counts = summed(masks)
    denominator = counts.clamp_min(1)

    def normalize(relations):
        power = summed([r.square() * mask for r, mask in zip(relations, masks)]) / denominator
        scale = (power + EPS**2).sqrt()[:, None, None, None]
        return tuple(r / scale for r in relations)

    delta = [(f - s).abs() * mask
             for f, s, mask in zip(normalize(fused), normalize(source), masks)]
    return summed(delta) / denominator, counts > 0


def relation_loss(fused, optical, sar, valid):
    """Return the equally weighted optical/SAR losses using FP32 arithmetic."""
    if fused.ndim != 4 or not (fused.shape == optical.shape == sar.shape == valid.shape):
        raise ValueError("Expected matching NCHW fusion, sources and SAR masks")
    if min(fused.shape[-2:]) < 2 * max(SCALES):
        raise ValueError("Every relation scale needs at least two regions per axis")
    optical_terms, sar_terms = [], []
    with torch.autocast(fused.device.type, enabled=False):
        for scale in SCALES:
            f, o, s, v = (F.avg_pool2d(x.float(), scale, scale) for x in (fused, optical, sar, valid))
            complete = v == 1
            masks = (complete[..., 1:] & complete[..., :-1], complete[..., 1:, :] & complete[..., :-1, :])
            optical_error, _ = relation_error(f, o)
            sar_error, has_relation = relation_error(f, s, masks)
            optical_terms.append(optical_error.mean())
            sar_terms.append((sar_error * has_relation).sum() / has_relation.sum().clamp_min(1))
    lo, ls = torch.stack(optical_terms).mean(), torch.stack(sar_terms).mean()
    return .5 * (lo + ls), lo, ls
