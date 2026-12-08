"""Per-source per-term gradients on the same five native E2 parameter groups."""

import math

import torch

from e2_frozen_mechanism_inputs import inputs
from e2_frozen_source_gradients import group_statistics, groups, source_terms
from train_direct_fusion import DirectFusionLosses

TERMS = ("intensity", "weighted_gradient", "weighted_reconstruction")


def sum_terms(by_term):
    results = []
    for values in zip(*by_term):
        present = [x for x in values if x is not None]
        results.append(sum(present[1:], present[0]) if present else None)
    return results


def term_gradients(pair, model, device, config):
    optical, sar, _, _, _ = inputs(pair, device)
    modules = groups(model)
    parameters = [p for module in modules.values() for p in module]
    if len(set(map(id, parameters))) != len(parameters):
        raise ValueError("Overlapping gradient groups")
    for p in parameters:
        p.requires_grad_(True)
    try:
        left, right = source_terms(model, DirectFusionLosses().to(device), optical, sar, config)
        split = (*left, *right)
        gradients = [
            torch.autograd.grad(loss, parameters, retain_graph=i < len(split) - 1, allow_unused=True)
            for i, loss in enumerate(split)
        ]
        optical_by_term, sar_by_term = gradients[:3], gradients[3:]
        sectors = list(zip(TERMS, optical_by_term, sar_by_term))
        sectors.append(("total", sum_terms(optical_by_term), sum_terms(sar_by_term)))
        rows = []
        for term, o, s in sectors:
            start = 0
            for group, module in modules.items():
                stop = start + len(module)
                stat = group_statistics(o[start:stop], s[start:stop])
                if any(x is not None and not math.isfinite(x) for x in stat):
                    raise FloatingPointError(f"Non-finite {group}/{term}")
                rows.append((term, group, *stat))
                start = stop
        return rows, tuple(float(t.detach()) for t in split)
    finally:
        for p in parameters:
            p.requires_grad_(False)
