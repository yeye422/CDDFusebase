"""Train-split-only ridge readouts and regional missing-detail probes."""

import torch
from torch.nn import functional as F

from diagnose_fcsr_decoder import gradients, signed_transfer, source_specific_mask
from e2_frozen_mechanism_inputs import EPS, inputs
from e2_lmdm_frozen_probe import SITES, entry_features, intervention_rows, render, rms_valid, source_masks
from e2_substitution_probe import strong_points

TRAIN_COUNT = 32
PIXELS_PER_SCENE = 512
RIDGE = 0.001
REGIONS = ("optical_structure", "sar_scatter", "shared_structure", "sar_texture_proxy")


def ridge_readouts(x, targets, budget=RIDGE):
    x, targets = x.double(), targets.double()
    if x.ndim != 2 or targets.ndim != 2 or x.shape[0] != targets.shape[0] or len(x) <= x.shape[1]:
        raise ValueError("Ridge fit needs more valid samples than input channels")
    xm, ym = x.mean(0), targets.mean(0)
    xc, yc = x - xm, targets - ym
    gram = xc.T @ xc / len(x)
    cross = xc.T @ yc / len(x)
    penalty = budget * gram.diag().mean().clamp_min(1e-12)
    slopes = torch.linalg.solve(gram + penalty * torch.eye(gram.shape[0], dtype=x.dtype), cross)
    bias = ym - xm @ slopes
    return slopes.float(), bias.float()


@torch.inference_mode()
def training_pixels(pairs, model, device):
    x, y, actual = [], [], []
    for index, pair in enumerate(pairs):
        optical, sar, valid, _, _ = inputs(pair, device)
        z, source, _ = entry_features(model, optical, sar)
        eligible = torch.nonzero(valid[0, 0].flatten(), as_tuple=False).flatten()
        if not len(eligible):
            actual.append((pair[0].stem, 0))
            continue
        order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(42 + index))
        take = eligible[order[:PIXELS_PER_SCENE].to(eligible.device)]
        tiles = [f[0].flatten(1)[:, take].T.cpu() for f in (z, *source)]
        x.append(tiles[0])
        y.append(torch.cat(tiles[1:], dim=1))
        actual.append((pair[0].stem, len(take)))
        print(f"Ridge training features {index+1}/{len(pairs)}", flush=True)
    if not x:
        raise ValueError("Training selection has no geometrically valid pixels")
    slopes, bias = ridge_readouts(torch.cat(x), torch.cat(y))
    return slopes, bias, actual


def prediction(z, slopes, bias):
    fused = F.conv2d(z, slopes.T.contiguous()[:, :, None, None], bias)
    return fused.chunk(2, dim=1)


def masked_quantile(values, valid, q):
    vector = values[valid]
    return torch.quantile(vector, q) if vector.numel() else values.new_tensor(0.0)


def region_masks(optical, sar, valid, go, gs):
    eo, es = (g.square().sum(1, keepdim=True).sqrt() for g in (go, gs))
    magnitudes = [masked_quantile(g, valid, 0.75) for g in (eo, es)]
    angles = (go * gs).sum(1, keepdim=True).abs() / (eo * es).clamp_min(EPS)
    points = strong_points(sar, valid)
    optical_structure = source_specific_mask(go, gs, valid) & ~points
    common = valid & (eo > magnitudes[0]) & (es > magnitudes[1]) & (angles >= 0.7) & ~points
    high = (sar - F.avg_pool2d(sar, 5, stride=1, padding=2, count_include_pad=False)).abs()
    texture = (
        valid
        & (es < masked_quantile(es, valid, 0.5))
        & (high > masked_quantile(high, valid, 0.5))
        & ~points
        & ~optical_structure
    )
    return dict(zip(REGIONS, (optical_structure, points, common, texture)))


@torch.inference_mode()
def missing_scene(pair, model, device, slopes, bias, seed=42, *, reference=None):
    optical, sar, valid, opt8, sar8 = inputs(pair, device)
    z, sources, _ = entry_features(model, optical, sar)
    original = render(model.decoder, z, 0)
    guesses = prediction(z, slopes, bias)
    residuals = [left - right for left, right in zip(sources, guesses)]
    image_grads, source_regions = source_masks(optical, sar, valid)
    regions = region_masks(optical, sar, valid, *image_grads)
    observed = gradients(original)
    regional = []
    for name, source, error, grad in zip(("O", "S"), sources, residuals, image_grads):
        ratio = error.square().sum(1, keepdim=True).sqrt() / (
            source.square().sum(1, keepdim=True).sqrt() + 1e-6
        )
        for region, mask in regions.items():
            r = ratio[mask]
            regional.append(
                (
                    name,
                    region,
                    int(mask.sum()),
                    rms_valid(source, mask) if r.numel() else None,
                    rms_valid(error, mask) if r.numel() else None,
                    *(
                        [float(r.mean()), float(r.median()), float(torch.quantile(r, 0.9))]
                        if r.numel()
                        else (None,) * 3
                    ),
                    signed_transfer(grad, observed, mask),
                )
            )
    directions = {
        "O_structure": residuals[0] * regions["optical_structure"],
        "S_scatter": residuals[1] * regions["sar_scatter"],
        "S_texture_control": residuals[1] * regions["sar_texture_proxy"],
    }
    values, diagnostics = intervention_rows(
        model.decoder,
        z,
        original,
        directions,
        valid,
        opt8,
        sar8,
        image_grads,
        source_regions,
        SITES,
        seed,
        False,
        reference,
        texture_mask=regions["sar_texture_proxy"],
    )
    return values, diagnostics, regional
