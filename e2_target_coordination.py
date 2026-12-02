"""Shared FP32 fusion objectives for E2-L, E2-G and the Oracle controls."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from utils.loss import Sobelxy


EPS = 1e-6
SIGMA_BASE = 7.0
VAR_WINDOW = 11
SIGMA_TENSOR = 2.0
MIN_WEIGHT = 0.4
GRADIENT_WEIGHT = 10.0


def gaussian_kernel(sigma):
    radius = math.ceil(3 * sigma)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma).square())
    return kernel / kernel.sum()


def gaussian(image, kernel):
    radius = kernel.numel() // 2
    channels = image.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, -1, -1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, -1, -1, -1)
    image = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="replicate"), horizontal, groups=channels)
    return F.conv2d(F.pad(image, (0, 0, radius, radius), mode="replicate"), vertical, groups=channels)


def local_variance(image):
    radius = VAR_WINDOW // 2
    padded = F.pad(image, (radius,) * 4, mode="replicate")
    average = F.avg_pool2d(padded, VAR_WINDOW, stride=1)
    return (F.avg_pool2d(padded.square(), VAR_WINDOW, stride=1) - average.square()).clamp_min(0)


class Targets(NamedTuple):
    intensity: torch.Tensor
    gradient: torch.Tensor
    optical_gradient: torch.Tensor
    sar_gradient: torch.Tensor
    valid: torch.Tensor


class TargetCoordination(nn.Module):
    def __init__(self):
        super().__init__()
        self.sobel = Sobelxy()
        self.register_buffer("base_kernel", gaussian_kernel(SIGMA_BASE))
        self.register_buffer("tensor_kernel", gaussian_kernel(SIGMA_TENSOR))

    @torch.no_grad()
    def baseline(self, optical, sar, valid):
        with torch.autocast(optical.device.type, enabled=False):
            optical, sar = optical.float(), sar.float()
            valid = valid > 0.5
            optical_gradient, sar_gradient = self.sobel(optical), self.sobel(sar)
            intensity = torch.where(valid, torch.maximum(optical, sar), optical)
            gradient = torch.where(valid, torch.maximum(optical_gradient, sar_gradient), optical_gradient)
            return Targets(intensity, gradient, optical_gradient, sar_gradient, valid)

    @torch.no_grad()
    def radiometry(self, optical, sar, valid):
        with torch.autocast(optical.device.type, enabled=False):
            optical, sar = optical.float(), sar.float()
            valid = valid > 0.5
            sar = torch.where(valid, sar, optical)
            base_o, base_s = gaussian(torch.cat((optical, sar), dim=1), self.base_kernel).split(1, dim=1)
            var_o, var_s = local_variance(base_o), local_variance(base_s)
            weight = ((var_o + EPS) / (var_o + var_s + 2 * EPS)).clamp(0.25, 0.75)
            detail_o, detail_s = optical - base_o, sar - base_s
            detail = torch.where(detail_o.abs() >= detail_s.abs(), detail_o, detail_s)
            raw = weight * base_o + (1 - weight) * base_s + detail
            return torch.where(valid, raw.clamp(0, 1), optical), valid & ((raw < 0) | (raw > 1))

    @torch.no_grad()
    def structure(self, sar, valid):
        with torch.autocast(sar.device.type, enabled=False):
            sar = sar.float()
            valid = valid > 0.5
            sx = F.conv2d(sar, self.sobel.weightx, padding=1)
            sy = F.conv2d(sar, self.sobel.weighty, padding=1)
            moment = torch.cat((sx.square(), sy.square(), sx * sy), dim=1)
            xx, yy, xy = gaussian(moment, self.tensor_kernel).split(1, dim=1)
            trace = xx + yy
            coherence = (((xx - yy).square() + 4 * xy.square()) / (trace + EPS).square()).clamp(0, 1)
            energy = 2 * (xx * yy - xy.square()).clamp_min(0) / (trace + EPS)
            return coherence.masked_fill(~valid, 0), energy.masked_fill(~valid, 0)

    @staticmethod
    def balanced_gradient(baseline, scale):
        gradient = torch.maximum(baseline.optical_gradient, scale * baseline.sar_gradient)
        return torch.where(baseline.valid, gradient, baseline.optical_gradient)

    def modulation(self, sar, valid, tau):
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("Expected a positive finite corner-energy calibration")
        coherence, energy = self.structure(sar, valid)
        corner = energy / (energy + tau + EPS)
        weight = MIN_WEIGHT + (1 - MIN_WEIGHT) * torch.maximum(coherence, corner)
        return coherence, corner, weight

    def loss(self, fused, intensity_target, gradient_target):
        with torch.autocast(fused.device.type, enabled=False):
            fused = fused.float()
            intensity = F.l1_loss(fused, intensity_target)
            gradient = F.l1_loss(self.sobel(fused), gradient_target)
        return intensity + GRADIENT_WEIGHT * gradient, intensity, gradient
