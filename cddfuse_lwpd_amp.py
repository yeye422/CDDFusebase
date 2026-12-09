"""FP32 loss operations shared by the CDDFuse LWPD AMP training and smoke paths."""

import torch

import train_OS
from utils.loss import cc


def fp32_cc(optical, sar):
    with torch.autocast("cuda", enabled=False):
        return cc(optical.float(), sar.float())


class FP32Losses(train_OS.OpticalSARLosses):
    def reconstruction(self, source, reconstructed, mask=None):
        with torch.autocast("cuda", enabled=False):
            return super().reconstruction(source.float(), reconstructed.float(), mask)

    def optical_gradient(self, optical, reconstructed):
        with torch.autocast("cuda", enabled=False):
            return super().optical_gradient(optical.float(), reconstructed.float())

    def fusion_old(self, optical, sar, generated, sar_valid, stage2_gradient_weight):
        with torch.autocast("cuda", enabled=False):
            return super().fusion_old(optical.float(), sar.float(), generated.float(), sar_valid, stage2_gradient_weight)
