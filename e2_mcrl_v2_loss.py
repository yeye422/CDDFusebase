"""MCRL-V2 relation losses and shared diagnostic statistics."""

import torch
from torch import nn
from torch.nn import functional as F

from e2_mcrl_loss import MaskConsistentPyramid, masked_relation_statistics

EPS = 1e-6
CONF = 1e-4
MARGIN_RHO = .75
ETA_DIRECT = .85
MIN_VALID = 16
SIDES = ("O", "S")
SCALES = ("regional", "global")
ACTIVATIONS = tuple(f"{kind}_{side}" for kind in ("sat", "direct") for side in SIDES)
LOSS_FIELDS = ("L_rel_v1", "L_sat", "L_direct", "L_sat_regional", "L_sat_global",
               "L_direct_regional", "L_direct_global")


def regularized_corr(stats):
    u, v, covariance = stats
    return covariance / ((u + EPS) * (v + EPS)).sqrt()


def source_compatible_margin(optical, sar, mask):
    with torch.no_grad():
        var_o, var_s, covariance = masked_relation_statistics(optical, sar, mask)
        correlation = (covariance / (var_o * var_s).clamp_min(1e-12).sqrt()).clamp(-1., 1.)
        correlation = torch.where((var_o > EPS) & (var_s > EPS), correlation, 0.)
        return correlation, ETA_DIRECT * ((1 + correlation).clamp_min(0.) / 2).sqrt()


def region_statistics(fused, optical, sar, mask, direct_grad=True):
    optical, sar, mask = optical.detach(), sar.detach(), mask.detach()
    residuals = [masked_relation_statistics(residual, source, mask) for residual, source
                 in ((fused - sar, optical), (fused - optical, sar))]
    complement = torch.stack([regularized_corr(stats) for stats in residuals], dim=-1)
    q = torch.stack([(stats[1] / (stats[1] + CONF)).detach() for stats in residuals], dim=-1)
    source_corr, margin = source_compatible_margin(optical, sar, mask)
    with torch.set_grad_enabled(direct_grad and torch.is_grad_enabled()):
        direct = torch.stack([regularized_corr(masked_relation_statistics(fused, source, mask))
                              for source in (optical, sar)], dim=-1)
    eligible = mask.sum(dim=-1) >= MIN_VALID
    return dict(residuals=residuals, complement=complement, direct=direct, q=q, source_corr=source_corr,
                margin=margin, count=mask.sum(dim=-1), eligible=eligible)


def block_regions(images):
    height, width = images[0].shape[-2:]
    pad = (0, (-width) % 32, 0, (-height) % 32)
    return tuple(F.pad(image, pad).unfold(2, 32, 32).unfold(3, 32, 32).flatten(1, 3).flatten(-2)
                 for image in images)


def reduce_regions(loss, eligible):
    # Preserve an attached zero for empty images and equal image weights in a batch.
    loss = torch.where(eligible, loss, 0.)
    return (loss.sum(dim=-1) / eligible.sum(dim=-1).clamp_min(1)).mean()


def activation_rates(stats):
    q = torch.cat((stats["q"], stats["q"]), dim=-1)
    active = torch.cat((stats["complement"] < MARGIN_RHO,
                        stats["direct"] < stats["margin"].unsqueeze(-1)), dim=-1)
    mask = stats["eligible"].unsqueeze(-1)
    hits = active & mask
    confidence = torch.where(mask, q, 0.)
    ordinary = hits.sum(dim=-2) / mask.sum(dim=-2).clamp_min(1)
    weighted = (hits * confidence).sum(dim=-2) / (confidence.sum(dim=-2) + 1e-12)
    return ordinary, weighted


class MCRLV2Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.pyramid = MaskConsistentPyramid()

    def domains(self, fused, optical, sar, valid):
        local, full = self.pyramid(fused, optical.detach(), sar.detach(), valid.detach())
        return block_regions(local), tuple(image.flatten(1).unsqueeze(1) for image in full)

    def forward(self, fused, optical, sar, valid, *, direct_grad=True, v1_grad=False, diagnostics=False):
        with torch.autocast(fused.device.type, enabled=False):
            components, rates = {}, {}
            for scale, images in zip(SCALES, self.domains(fused, optical, sar, valid)):
                stats = region_statistics(*images, direct_grad=direct_grad)
                q, complement, direct = (stats[key] for key in ("q", "complement", "direct"))
                values = (1 - (complement if v1_grad else complement.detach()),
                          F.relu(MARGIN_RHO - complement),
                          F.relu(stats["margin"].unsqueeze(-1) - direct))
                for name, loss in zip(("L_rel_v1", "L_sat", "L_direct"), values):
                    components[f"{name}_{scale}"] = reduce_regions((q * loss).mean(dim=-1), stats["eligible"])
                if diagnostics:
                    ordinary, weighted = activation_rates(stats)
                    for values, suffix in ((ordinary, "rate"), (weighted, "weighted")):
                        rates.update({f"{scale}_{key}_{suffix}": value.mean()
                                      for key, value in zip(ACTIVATIONS, values.unbind(-1))})
            for name in ("L_rel_v1", "L_sat", "L_direct"):
                components[name] = sum(components[f"{name}_{scale}"] for scale in SCALES) * .5
            return {key: components[key] for key in LOSS_FIELDS}, rates


def combined_loss(original, losses, lambda_r, lambda_d):
    if lambda_r:
        original = original + lambda_r * losses["L_sat"]
    if lambda_d:
        original = original + lambda_d * losses["L_direct"]
    return original
