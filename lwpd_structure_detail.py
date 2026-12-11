"""Matched additive Detail probes for LWPD Base/Direction conditioning."""

import torch
from torch import nn
from torch.nn import functional as F


# A0 is the archived E2. A3 doubles as the Base arm in experiment B.
SPECS = {
    "bg-a1": (True, False, True, False),
    "bg-a2": (False, True, True, False),
    "bg-a3": (True, True, True, False),
    "bg-dir": (True, True, False, True),
    "bg-joint": (True, True, True, True),
}
CONTRASTS = (
    ("bg-a1", "bg-a2"), ("bg-a1", "bg-a3"), ("bg-a2", "bg-a3"),
    ("bg-dir", "bg-joint"), ("bg-a3", "bg-joint"),
)
STRENGTH = .1


def base_consensus(optical_base, sar_base, valid):
    """Low-band structure magnitude and unsigned direction agreement, in [0,1]."""
    def gradient(feature):
        rms = feature.float().square().mean(dim=1, keepdim=True).sqrt()
        ll = F.avg_pool2d(rms, 2, ceil_mode=True)
        plane = F.interpolate(ll, size=rms.shape[-2:], mode="bilinear", align_corners=False)
        grid = F.pad(plane, (1, 1, 1, 1), mode="replicate")
        dx = .5 * (grid[..., 1:-1, 2:] - grid[..., 1:-1, :-2])
        dy = .5 * (grid[..., 2:, 1:-1] - grid[..., :-2, 1:-1])
        magnitude = (dx.square() + dy.square()).sqrt()
        typical = (magnitude * valid).sum((2, 3), keepdim=True) / valid.sum((2, 3), keepdim=True).clamp_min(1)
        return dx, dy, magnitude, magnitude / (magnitude + typical).clamp_min(1e-8)

    with torch.no_grad(), torch.autocast(device_type=optical_base.device.type, enabled=False):
        x, y, a, x_weight = gradient(optical_base)
        u, v, b, y_weight = gradient(sar_base)
        agreement = (x*u + y*v).abs() / (a*b).clamp_min(1e-8)
        return ((x_weight*y_weight).sqrt() * agreement.clamp(0, 1)) * valid


class StructureDetailProbe(nn.Module):
    def __init__(self, arm, channels=64, width=16):
        super().__init__()
        self.arm = arm
        self.active = SPECS[arm][:2]
        self.use_base, self.use_gate = SPECS[arm][2:]
        self.heads = nn.ModuleDict()
        for modality, enabled in zip(("optical", "sar"), self.active):
            path = nn.Sequential(
                nn.Conv2d(channels + 4, width, 1), nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU(),
                nn.Conv2d(width, channels, 1),
            )
            nn.init.zeros_(path[-1].weight)
            nn.init.zeros_(path[-1].bias)
            # Draw both initializations in the same order in single- and dual-arm experiments.
            if enabled:
                self.heads[modality] = path

    def forward(self, parts, gate_diagnostics, sar_valid):
        bo, do, bs, ds = parts
        valid = sar_valid.bool()
        consensus = base_consensus(bo, bs, valid)
        outputs, routes = [], []
        for name, coeff, detail in (("optical", "optical_gates", do), ("sar", "sar_coefficients", ds)):
            active = name in self.heads
            support = (torch.ones_like(valid) if name == "optical" else valid) if active else torch.zeros_like(valid)
            if active:
                gate = F.interpolate(gate_diagnostics[coeff].float().mean(1), size=detail.shape[-2:],
                                     mode="bilinear", align_corners=False)
                signal = torch.cat((consensus if self.use_base else torch.zeros_like(consensus),
                                    gate-.5 if self.use_gate else torch.zeros_like(gate)), dim=1)
                raw = self.heads[name](torch.cat((detail, signal.to(detail.dtype)), dim=1))
                residual = (STRENGTH * raw * support).to(detail.dtype)
            else:
                residual = torch.zeros_like(detail)
            outputs.append(detail + residual if active else detail)
            routes.append(dict(confidence=None, residual=residual, strength=detail.new_tensor(STRENGTH if active else 0.),
                               support=support, base_reference=consensus, base_valid=valid))
        return *outputs, tuple(routes)
