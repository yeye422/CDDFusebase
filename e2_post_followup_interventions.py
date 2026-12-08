"""Controlled Post interventions for dose and SAR residual direction follow-up."""

from dataclasses import dataclass

import torch

from diagnose_fcsr_decoder import gradients, signed_transfer
from e2_d3r_frozen_probe import prediction, region_masks
from e2_frozen_mechanism_inputs import inputs
from e2_lmdm_frozen_probe import (
    blocks_between,
    entry_features,
    highpass,
    perturbation,
    render,
    response_cosine,
    rms_valid,
    shuffle,
    source_masks,
)
from run_dcfd_frozen import quantize
from run_e2_iccr_screen import score

DOSES = (0.005, 0.010, 0.020, 0.030)
SAR_FRACTION = 0.030
SHARED_ARMS = (
    "Baseline",
    "B1_SAR_positive",
    "B2_SAR_negative",
    "B3_SAR_scatter",
    "B4_SAR_texture",
)
TAP = 4


def optical_arm(fraction, kind):
    return f"Post-O-{round(fraction * 1000):03d}-{kind}"


@dataclass
class Scene:
    model: torch.nn.Module
    optical: torch.Tensor
    sar: torch.Tensor
    valid: torch.Tensor
    optical_u8: object
    sar_u8: object
    entry: torch.Tensor
    sources: tuple
    optical_direction: torch.Tensor
    post: torch.Tensor
    original: torch.Tensor
    source_gradients: tuple
    edge_masks: tuple
    original_gradient: torch.Tensor

    def observe(self, movement, texture_mask=None):
        image = render(self.model.decoder, self.post + movement, TAP)
        gray = quantize(image)
        metrics = score(gray, self.optical_u8, self.sar_u8)
        gradient = gradients(image)
        edge_deltas, cosine = [], []
        for source, mask in zip(self.source_gradients, self.edge_masks):
            before = signed_transfer(source, self.original_gradient, mask)
            after = signed_transfer(source, gradient, mask)
            edge_deltas.append(after - before if before is not None and after is not None else None)
            cosine.append(response_cosine(gradient - self.original_gradient, source, mask))
        texture_change = None
        if texture_mask is not None and bool(texture_mask.any()):
            texture_change = rms_valid(highpass(image), texture_mask) - rms_valid(
                highpass(self.original), texture_mask
            )
        measurements = (
            rms_valid(movement, self.valid),
            rms_valid(image - self.original, self.valid),
            *edge_deltas,
            *cosine,
            texture_change,
            float(movement.abs().max()),
        )
        return metrics, measurements

    def direction(self, incoming, dose):
        first = perturbation(incoming, self.valid, dose)
        if first is None:
            return None
        decoder = self.model.decoder
        transported = 0.5 * (
            blocks_between(decoder, self.entry + first, 0, TAP)
            - blocks_between(decoder, self.entry - first, 0, TAP)
        )
        return perturbation(transported, self.valid, dose)


def scene_context(pair, model, device):
    optical, sar, valid, opt8, sar8 = inputs(pair, device)
    entry, sources, (optical_direction, _) = entry_features(model, optical, sar)
    decoder = model.decoder
    post = blocks_between(decoder, entry, 0, TAP)
    original = render(decoder, post, TAP)
    source_gradients, masks = source_masks(optical, sar, valid)
    return Scene(
        model,
        optical,
        sar,
        valid,
        opt8,
        sar8,
        entry,
        sources,
        optical_direction,
        post,
        original,
        source_gradients,
        masks,
        gradients(original),
    )


@torch.inference_mode()
def optical_probe(pair, model, device, seed, *, replay_anchors=False):
    scene = scene_context(pair, model, device)
    outcomes = {}
    for fraction in DOSES if replay_anchors else DOSES[:-1]:
        dose = fraction * rms_valid(scene.entry, scene.valid)
        delta = scene.direction(scene.optical_direction, dose)
        if delta is None:
            continue
        for name, movement in (("source", delta), ("shuffled", shuffle(delta, scene.valid, seed))):
            outcomes[optical_arm(fraction, name)] = (dose, *scene.observe(movement))
    if replay_anchors:
        torch.testing.assert_close(scene.original, model(scene.optical, scene.sar), rtol=0.0, atol=1e-6)
    return outcomes


@torch.inference_mode()
def sar_probe(pair, model, device, slopes, bias, *, replay_anchors=False):
    scene = scene_context(pair, model, device)
    residual = scene.sources[1] - prediction(scene.entry, slopes, bias)[1]
    masks = region_masks(scene.optical, scene.sar, scene.valid, *scene.source_gradients)
    texture = masks["sar_texture_proxy"]
    dose = SAR_FRACTION * rms_valid(scene.entry, scene.valid)
    whole = scene.direction(residual, dose)
    outcomes = {}
    if whole is not None:
        # Odd central differences transport -E_S into exactly the opposite feature vector.
        for name, movement in zip(SHARED_ARMS[1:3], (whole, -whole)):
            outcomes[name] = (dose, *scene.observe(movement, texture))
    if replay_anchors:
        for name, mask in zip(SHARED_ARMS[3:], (masks["sar_scatter"], texture)):
            movement = scene.direction(residual * mask, dose)
            if movement is not None:
                outcomes[name] = (dose, *scene.observe(movement, texture))
    return outcomes
