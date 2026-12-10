"""Complete fusion backends for the four optical/SAR LWPD feature tensors."""

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("plain", "joint", "source")
WIDTH = 24
SOLVER_STEPS = 4
PRIOR_WEIGHT = 0.25


def block_mean(x, block):
    """Orthogonal block-mean projection on a grid divisible by the block size."""
    return F.avg_pool2d(x, block).repeat_interleave(block, -2).repeat_interleave(block, -1)


def analyze(x):
    medium = block_mean(x, 2)
    return block_mean(x, 4), medium, x - medium


def solve(prior, targets, weights, steps):
    """Weighted least squares with fixed evidence and a positive prior weight."""
    # The three analysis components are self-adjoint projections of norm <= 1.
    step_size = 1 / (3 + PRIOR_WEIGHT)
    state = prior
    for _ in range(steps):
        r4, r2, rh = ((band - target) * weight for band, target, weight in zip(analyze(state), targets, weights))
        gradient = block_mean(r4, 4) + block_mean(r2, 2) + rh - block_mean(rh, 2)
        state = state - step_size * (gradient + PRIOR_WEIGHT * (state - prior))
    return state


class FusionBackend(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown backend {arm}")
        self.arm = arm
        self.stem = nn.Sequential(nn.Conv2d(128, WIDTH, 1), nn.GELU(),
                                  nn.Conv2d(WIDTH, WIDTH, 3, padding=1), nn.GELU())
        self.context = nn.Sequential(nn.Conv2d(2 * WIDTH, WIDTH, 3, padding=1), nn.GELU())
        if arm == "plain":
            self.output = nn.Conv2d(WIDTH, 1, 3, padding=1)
        else:
            self.readout = nn.Conv2d(WIDTH, 1, 1)
            self.output = nn.Conv2d(WIDTH, 7 if arm == "joint" else 4, 1)

    def forward(self, encoded, valid, *, solver_steps=SOLVER_STEPS, use_common=True):
        optical_base, optical_detail, sar_base, sar_detail = encoded
        optical = self.stem(torch.cat((optical_base, optical_detail), 1))
        sar = self.stem(torch.cat((sar_base, sar_detail), 1))
        context = self.context(torch.cat((optical, sar * valid), 1))
        combined = self.output(context).float()
        if self.arm == "plain":
            return combined.sigmoid()

        optical_logit = self.readout(optical).float()
        sar_logit = self.readout(sar).float()
        with torch.autocast(optical.device.type, enabled=False):
            mask = valid.float()
            if self.arm == "source":
                shared, shared_gate, optical_gate, sar_gate = combined.chunk(4, 1)
                # The shared route requires agreeing source features. The two native
                # routes remain independent so agreement is not required for a source to contribute.
                agreement = F.cosine_similarity(optical.float(), sar.float(), dim=1, eps=1e-6)
                agreement = agreement.clamp(0, 1).unsqueeze(1) * mask
                common_weight = agreement * shared_gate.sigmoid() if use_common else 0.
                native_gate = mask * sar_gate.sigmoid()
                return ((optical_logit * optical_gate.sigmoid() + sar_logit * native_gate
                         + shared * common_weight) / (1 + common_weight)).sigmoid()

            height, width = combined.shape[-2:]
            padding = (0, -width % 4, 0, -height % 4)
            sar_logit = torch.where(mask.bool(), sar_logit, optical_logit)
            optical_logit, sar_logit, combined, mask = (
                F.pad(tensor, padding, mode="replicate") for tensor in (optical_logit, sar_logit, combined, mask)
            )
            prior, *evidence = combined.split(1, 1)
            optical_bands, sar_bands = analyze(optical_logit), analyze(sar_logit)
            sar_available = (block_mean(mask, 4), block_mean(mask, 2), mask)
            targets = tuple(torch.lerp(o, s, gate.sigmoid() * coverage)
                            for o, s, gate, coverage in zip(optical_bands, sar_bands, evidence[:3], sar_available))
            weights = tuple(0.25 + 0.75 * weight.sigmoid() for weight in evidence[3:])
            return solve(prior, targets, weights, solver_steps)[..., :height, :width].sigmoid()
