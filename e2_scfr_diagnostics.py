"""Direct SCFR head attribution and matched gradient diagnostics."""

import torch
from torch.nn import functional as F

from run_e2_mcrl_pilot import vectors


SIDES = ("O", "C", "S")


def logit_parts(model, features):
    return tuple(F.conv2d(stream, kernel, model.context_head.bias if side == "C" else None, padding=1)
                 for side, stream, kernel in zip(SIDES, features.chunk(3, dim=1), model.kernel_parts()))


@torch.no_grad()
def counterfactuals(model, features):
    parts = logit_parts(model, features)
    fused = model.head(features).sigmoid()
    if not torch.allclose(sum(parts).sigmoid(), fused, rtol=1e-5, atol=2e-6):
        raise FloatingPointError("SCFR split logits do not reproduce the joint output")
    outputs = {"normal": fused}
    for branch in (0, 2):
        side = SIDES[branch]
        stream = features.chunk(3, dim=1)[branch]
        kernel = model.kernel_parts()[branch]
        retained = sum(part for index, part in enumerate(parts) if index != branch)
        outputs[f"remove_{side}"] = retained.sigmoid()
        shifts = tuple(max(1, size // 2) for size in stream.shape[-2:])
        alternatives = {"mean": stream.mean((-2, -1), keepdim=True).expand_as(stream),
                        "shuffle": stream.roll(shifts, dims=(-2, -1))}
        outputs.update({f"{name}_{side}": (retained + F.conv2d(value, kernel, padding=1)).sigmoid()
                        for name, value in alternatives.items()})
    return outputs, parts


def shared_parameters(model):
    modules = (model.projection, model.optical, model.sar, model.recomposition, model.e2.decoder.reduce_channel)
    return tuple(parameter for module in modules for parameter in module.parameters())


def accumulate_gradients(values, params, gradients, accumulation, *, retain_graph=False):
    for index, value in enumerate(values):
        result = torch.autograd.grad(value, params, retain_graph=retain_graph or index < len(values) - 1)
        gradients[index] = gradients[index] + vectors(result) / accumulation


def gradient_summary(gradients):
    out, optical, sar = gradients
    norms = [value.norm().item() for value in gradients]
    cosines = [F.cosine_similarity(out, side, dim=0).item() for side in (optical, sar)]
    return (*norms, *cosines)
