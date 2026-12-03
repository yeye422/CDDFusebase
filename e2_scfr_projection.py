"""Shared channel normalization and local conditional projection for SCFR."""

import torch
from torch.nn import functional as F


WINDOW = 5
EPS = 1e-4


def conditional_features(optical, sar):
    """Return normalized native features and both five-pixel conditional residuals."""
    with torch.autocast(optical.device.type, enabled=False):
        optical, sar = optical.float(), sar.float()
        rms = ((optical.detach().square() + sar.detach().square()).mean((-2, -1), keepdim=True)
               * .5).clamp_min(1e-8).sqrt()
        optical, sar = optical / rms, sar / rms
        fields = torch.cat((optical, sar, optical.square(), sar.square(), optical * sar), dim=1)
        pad = WINDOW // 2
        mu_o, mu_s, square_o, square_s, product = F.avg_pool2d(
            F.pad(fields, (pad,) * 4, mode="replicate"), WINDOW, stride=1).chunk(5, dim=1)
        var_o = (square_o - mu_o.square()).clamp_min(0.)
        var_s = (square_s - mu_s.square()).clamp_min(0.)
        cov = product - mu_o * mu_s
        centered_o, centered_s = optical - mu_o, sar - mu_s
        return optical, sar, centered_o - cov / (var_s + EPS) * centered_s, centered_s - cov / (var_o + EPS) * centered_o
