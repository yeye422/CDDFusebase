"""Source-direction interventions at three native E2 Decoder sites."""

import torch
from torch.nn import functional as F

from diagnose_fcsr_decoder import gradients, signed_transfer, source_specific_mask
from e2_frozen_mechanism_inputs import EPS, inputs
from run_dcfd_frozen import quantize
from run_e2_aspr_pilot import METRICS
from run_e2_iccr_screen import score

SITES = {"Pre": 0, "Mid": 2, "Post": 4}
DOSE_FRACTION = 0.03
NABF_INDEX = METRICS.index("Nabf")


def rms_valid(value, mask):
    count = mask.sum() * value.shape[1]
    return float((torch.where(mask, value, 0.0).square().sum() / count.clamp_min(1)).sqrt())


def perturbation(value, mask, dose):
    strength = rms_valid(value, mask)
    if strength <= EPS or dose <= EPS:
        return None
    return torch.where(mask, value, 0.0) * (dose / strength)


def entry_features(model, optical, sar):
    bo, do, bs, ds = model.encode_pair(optical, sar)
    bf, df = model.fuse_features(bo, do, bs, ds)
    project = model.decoder.reduce_channel
    source = tuple(project(torch.cat(pair, dim=1)) for pair in ((bo, do), (bs, ds)))
    detail = tuple(project(torch.cat((torch.zeros_like(x), x), dim=1)) for x in (do, ds))
    return project(torch.cat((bf, df), dim=1)), source, detail


def blocks_between(decoder, value, start, stop):
    for index in range(start, stop):
        value = decoder.encoder_level2[index](value)
    return value


def render(decoder, value, index):
    return decoder.sigmoid(decoder.output(blocks_between(decoder, value, index, 4)))


def shuffle(direction, mask, seed):
    count = int(mask.sum())
    perm = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).to(direction.device)
    moved = torch.zeros_like(direction)
    keep = mask[0, 0]
    moved[0, :, keep] = direction[0, :, keep][:, perm]
    return moved


def source_masks(optical, sar, valid):
    go, gs = gradients(optical), gradients(sar)
    return (go, gs), (source_specific_mask(go, gs, valid), source_specific_mask(gs, go, valid))


def response_cosine(change, source, mask):
    a, b = (x.masked_select(mask.expand_as(x)) for x in (change, source))
    denominator = float(a.norm() * b.norm())
    return float((a * b).sum()) / denominator if denominator > EPS else None


def highpass(image):
    return image - F.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)


def intervention_rows(
    decoder,
    entry,
    original,
    directions,
    valid,
    opt8,
    sar8,
    image_grads,
    masks,
    sites,
    seed,
    include_random,
    reference=None,
    texture_mask=None,
):
    if reference is None:
        reference = score(quantize(original), opt8, sar8)
    dose = DOSE_FRACTION * rms_valid(entry, valid)
    original_gradient = gradients(original)
    initial_edges = [signed_transfer(g, original_gradient, mask) for g, mask in zip(image_grads, masks)]
    has_texture = texture_mask is not None and bool(texture_mask.any())
    texture_rms = rms_valid(highpass(original), texture_mask) if has_texture else None
    centers = {site: blocks_between(decoder, entry, 0, layer) for site, layer in sites.items()}
    quality = {"Baseline": reference}
    diagnostic = []
    for name, supplied in directions.items():
        upstream = perturbation(supplied, valid, dose)
        for site, layer in sites.items():
            center = centers[site]
            if upstream is None:
                continue
            transported = (
                (
                    blocks_between(decoder, entry + upstream, 0, layer)
                    - blocks_between(decoder, entry - upstream, 0, layer)
                )
                * 0.5
                if layer
                else upstream
            )
            delta = perturbation(transported, valid, dose)
            if delta is None:
                continue
            controls = {"source": delta}
            if include_random:
                controls["shuffled"] = shuffle(delta, valid, seed)
            for condition, movement in controls.items():
                arm = f"{site}-{name}-{condition}"
                image = render(decoder, center + movement, layer)
                comparison = score(quantize(image), opt8, sar8)
                go = gradients(image)
                measures = [signed_transfer(g, go, mask) for g, mask in zip(image_grads, masks)]
                out_dose = rms_valid(image - original, valid)
                correlations = [
                    response_cosine(go - original_gradient, g, mask) for g, mask in zip(image_grads, masks)
                ]
                texture_change = rms_valid(highpass(image), texture_mask) - texture_rms if has_texture else None
                quality[arm] = comparison
                diagnostic.append(
                    (
                        arm,
                        site,
                        name,
                        condition,
                        rms_valid(supplied, valid),
                        rms_valid(transported, valid),
                        dose,
                        rms_valid(movement, valid),
                        float(movement.abs().max()),
                        out_dose,
                        out_dose / dose,
                        comparison[0][NABF_INDEX] - reference[0][NABF_INDEX],
                        *(
                            x - y if x is not None and y is not None else None
                            for x, y in zip(measures, initial_edges)
                        ),
                        *correlations,
                        texture_change,
                    )
                )
    return quality, diagnostic


@torch.inference_mode()
def position_scene(pair, model, device, seed=42, *, reference=None):
    optical, sar, valid, opt8, sar8 = inputs(pair, device)
    zc, (zo, zs), (do, ds) = entry_features(model, optical, sar)
    original = render(model.decoder, zc, 0)
    if reference is None:
        torch.testing.assert_close(original, model(optical, sar), atol=1e-6, rtol=0.0)
    reference_grads, masks = source_masks(optical, sar, valid)
    values, diag = intervention_rows(
        model.decoder,
        zc,
        original,
        {"O": do, "S": ds},
        valid,
        opt8,
        sar8,
        reference_grads,
        masks,
        SITES,
        seed,
        True,
        reference,
    )
    energy = [rms_valid(x, valid) for x in (zc, zo, zs, do, ds)]
    return values, diag, energy
