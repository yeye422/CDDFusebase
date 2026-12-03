"""Multi-scale recovery of source-conditioned structure after SCFR recomposition."""

import torch
from torch import nn

from e2_mcrl_loss import MaskConsistentPyramid, masked_relation_statistics
from e2_mcrl_v2_loss import MIN_VALID, block_regions, reduce_regions
from e2_mcrl_v31_loss import CONF, conditional_residual, masked_center


class SourceRecovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.pyramid = MaskConsistentPyramid()
        self.heads = nn.ModuleList(nn.Conv2d(32, 1, 1) for _ in range(4))

    def forward(self, features, optical, sar, valid):
        yo, _, ys = features.chunk(3, dim=1)
        with torch.autocast(features.device.type, enabled=False):
            optical, sar, valid = optical.detach(), sar.detach(), valid.detach()
            losses = []
            for side, signal in enumerate((yo, ys)):
                scales = []
                for scale in range(2):
                    prediction = self.heads[side * 2 + scale](signal.float())
                    region = self.pyramid(prediction, optical, sar, valid)[scale]
                    predicted, o, s, mask = (block_regions(region) if scale == 0 else
                                              tuple(image.flatten(1).unsqueeze(1) for image in region))
                    source, other = (o, s) if side == 0 else (s, o)
                    target, _ = conditional_residual(source, other, mask)
                    variance, _, _ = masked_relation_statistics(target, target, mask)
                    weight = variance / (variance + CONF)
                    error = (masked_center(predicted, mask) - target).abs().sum(dim=-1)
                    count = mask.sum(dim=-1)
                    scales.append(reduce_regions(weight * error / count.clamp_min(1), count >= MIN_VALID))
                losses.append((scales[0] + scales[1]) * .5)
        return tuple(losses)
