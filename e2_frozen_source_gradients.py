"""Source attribution of the historical E2 objective, without optimizer updates."""

from pathlib import WindowsPath
import math

import torch

from e2_frozen_mechanism_inputs import EPS, inputs
from train_direct_fusion import DirectFusionLosses


def objective_from_checkpoint(record):
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
    args = state["args"]
    if (
        args.get("gradient_loss", "baseline") != "baseline"
        or args.get("overshoot_weight", 0.0)
        or args.get("structure_weight", 0.0)
    ):
        raise ValueError("Unexpected historical E2 objective")
    return dict(
        gradient_weight=float(args["gradient_weight"]),
        reconstruction_weight=float(args["reconstruction_weight"]),
        sar_invalid_threshold=float(args["invalid_threshold"]),
    )


def groups(model):
    detail = model.detail_fusion
    optical, sar = (tuple(getattr(detail, name + "_projection").parameters()) for name in ("optical", "sar"))
    excluded = {id(p) for p in (*optical, *sar)}
    shared = tuple(model.base_fusion.parameters()) + tuple(
        p for p in detail.parameters() if id(p) not in excluded
    )
    decoder = (*model.decoder.reduce_channel.parameters(), *model.decoder.encoder_level2.parameters())
    return dict(
        shared_fusion=shared,
        optical_readout=optical,
        sar_readout=sar,
        decoder=decoder,
        reconstruction_head=tuple(model.decoder.output.parameters()),
    )


def ownership(optical, sar, valid):
    return torch.where(valid, (optical > sar).float() + 0.5 * (optical == sar).float(), 1.0)


def source_terms(model, criterion, optical, sar, config):
    valid = sar > config["sar_invalid_threshold"]
    with torch.no_grad():
        bo, do, bs, ds = model.encode_pair(optical, sar)
    raw = model.reconstruct(optical, *model.fuse_features(bo, do, bs, ds))
    opt_recon = model.reconstruct(optical, bo, do)
    sar_recon = model.reconstruct(sar, bs, ds)
    go, gs = criterion.sobel(optical), criterion.sobel(sar)
    intensity_error = (raw - torch.where(valid, torch.maximum(optical, sar), optical)).abs()
    gradient_error = (criterion.sobel(raw) - torch.where(valid, torch.maximum(go, gs), go)).abs()
    wo, wgo = ownership(optical, sar, valid), ownership(go, gs, valid)
    recon_o, recon_s = criterion.reconstruction(optical, opt_recon), criterion.reconstruction(
        sar, sar_recon, valid
    )
    iw, rw = config["gradient_weight"], 0.5 * config["reconstruction_weight"]
    o = ((intensity_error * wo).mean(), iw * (gradient_error * wgo).mean(), rw * recon_o)
    s = ((intensity_error * (1.0 - wo)).mean(), iw * (gradient_error * (1.0 - wgo)).mean(), rw * recon_s)
    fused, _, _ = criterion.fusion(optical, sar, raw, valid, iw)
    torch.testing.assert_close(sum(o) + sum(s), fused + rw * (recon_o + recon_s), atol=2e-6, rtol=1e-6)
    return o, s


def group_statistics(left, right):
    a = sum(float(x.detach().square().sum()) for x in left if x is not None)
    b = sum(float(x.detach().square().sum()) for x in right if x is not None)
    product = sum(
        float((x.detach() * y.detach()).sum()) for x, y in zip(left, right) if x is not None and y is not None
    )
    oa, sb = math.sqrt(a), math.sqrt(b)
    return (
        oa,
        sb,
        max(-1.0, min(1.0, product / (oa * sb))) if oa * sb > EPS else None,
        sb / (oa + EPS) if oa > EPS else None,
    )


def gradient_scene(pair, model, device, config):
    optical, sar, _, _, _ = inputs(pair, device)
    criterion = DirectFusionLosses().to(device)
    slots = groups(model)
    params = [p for group in slots.values() for p in group]
    if len(params) != len({id(p) for p in params}):
        raise ValueError("Gradient parameter groups overlap")
    for p in params:
        p.requires_grad_(True)
    try:
        left, right = source_terms(model, criterion, optical, sar, config)
        go = torch.autograd.grad(sum(left), params, retain_graph=True, allow_unused=True)
        gs = torch.autograd.grad(sum(right), params, allow_unused=True)
        stats = []
        start = 0
        for name, group in slots.items():
            end = start + len(group)
            stat = group_statistics(go[start:end], gs[start:end])
            if any(x is not None and not math.isfinite(x) for x in stat):
                raise FloatingPointError(f"Non-finite source gradient in {name}")
            stats.append((name, len(group), *stat))
            start = end
        terms = [float(x.detach()) for x in (*left, *right)]
        return stats, terms
    finally:
        for p in params:
            p.requires_grad_(False)
