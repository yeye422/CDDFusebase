"""SPIRL controlled structure/perturbation interventions and response loss."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def gaussian_kernel(sigma: float, device, dtype) -> torch.Tensor:
    radius = max(1, int(round(3 * sigma)))
    axis = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(axis**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return torch.outer(kernel, kernel).view(1, 1, 2 * radius + 1, 2 * radius + 1)


def gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel = gaussian_kernel(sigma, image.device, image.dtype)
    radius = kernel.shape[-1] // 2
    padded = F.pad(image, (radius, radius, radius, radius), mode="reflect")
    return F.conv2d(padded, kernel.expand(image.shape[1], 1, -1, -1), groups=image.shape[1])


class StructureDoseIntervention(nn.Module):
    """Dose the existing local SAR band-pass response inside a supplied mask."""

    def __init__(self, sigma: float = 1.2) -> None:
        super().__init__()
        self.sigma = sigma

    def forward(
        self, sar: torch.Tensor, mask: torch.Tensor, alpha: torch.Tensor | float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mask.shape != sar.shape:
            mask = F.interpolate(mask, size=sar.shape[-2:], mode="nearest")
        bandpass = sar - gaussian_blur(sar, self.sigma)
        alpha = torch.as_tensor(alpha, device=sar.device, dtype=sar.dtype)
        while alpha.ndim < sar.ndim:
            alpha = alpha.unsqueeze(-1)
        change = alpha * mask * bandpass
        return sar + change, change


class SARPerturbation(nn.Module):
    """Representation-aware SAR perturbation; returns the reusable random field."""

    MODES = ("intensity", "log_intensity", "amplitude", "display")

    def __init__(self, mode: str = "display", looks: float = 4.0) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown SAR representation: {mode}")
        if looks <= 0:
            raise ValueError("looks must be positive")
        self.mode = mode
        self.looks = float(looks)

    def sample_field(
        self, reference: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        concentration = torch.full_like(reference, self.looks)
        field = torch._standard_gamma(concentration, generator=generator) / self.looks
        return field.clamp_min(1e-6)

    def forward(self, sar: torch.Tensor, field: torch.Tensor | None = None):
        field = self.sample_field(sar) if field is None else field
        if field.shape != sar.shape:
            raise ValueError("Perturbation field must match the SAR tensor")
        if self.mode == "intensity":
            perturbed = sar * field
        elif self.mode == "log_intensity":
            perturbed = sar + field.log()
        elif self.mode == "amplitude":
            perturbed = sar * field.sqrt()
        else:
            # Display-domain augmentation: zero-mean log-Gamma contrast noise.
            log_field = field.log()
            log_field = log_field - log_field.mean(dim=(-2, -1), keepdim=True)
            perturbed = sar + 0.08 * log_field
        return perturbed.clamp(0.0, 1.0), field


@dataclass
class FourStates:
    s00: torch.Tensor
    s10: torch.Tensor
    s01: torch.Tensor
    s11: torch.Tensor
    structure_change: torch.Tensor
    perturbation_field: torch.Tensor


class FourStateGenerator(nn.Module):
    def __init__(
        self, sigma: float = 1.2, representation: str = "display", looks: float = 4.0
    ) -> None:
        super().__init__()
        self.structure = StructureDoseIntervention(sigma)
        self.perturbation = SARPerturbation(representation, looks)

    def forward(
        self,
        sar: torch.Tensor,
        structure_mask: torch.Tensor,
        alpha: torch.Tensor | float,
        generator: torch.Generator | None = None,
    ) -> FourStates:
        s10, change = self.structure(sar, structure_mask, alpha)
        field = self.perturbation.sample_field(sar, generator)
        s01, _ = self.perturbation(sar, field)
        s11, _ = self.perturbation(s10, field)
        return FourStates(sar, s10.clamp(0, 1), s01, s11, change, field)


def sobel(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kx = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    ky = kx.t()
    return (
        F.conv2d(image, kx.view(1, 1, 3, 3), padding=1),
        F.conv2d(image, ky.view(1, 1, 3, 3), padding=1),
    )


def normalized_masked(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6):
    value = value * mask
    norm = value.square().sum(dim=(-3, -2, -1), keepdim=True).sqrt()
    return value / (norm + eps)


class InteractionResponseLoss(nn.Module):
    """Structure transfer, perturbation suppression, and interaction stability."""

    def __init__(self, r_min: float = 0.05, r_max: float = 2.0) -> None:
        super().__init__()
        self.r_min = r_min
        self.r_max = r_max

    @staticmethod
    def _structure_maps(response: torch.Tensor):
        maps = []
        for scale in (1, 2, 4):
            work = response if scale == 1 else F.avg_pool2d(response, scale, scale)
            gx, gy = sobel(work)
            maps.append(torch.cat((gx, gy), dim=1))
        return maps

    def forward(
        self,
        f00: torch.Tensor,
        f10: torch.Tensor,
        f01: torch.Tensor,
        f11: torch.Tensor,
        structure_change: torch.Tensor,
        structure_mask: torch.Tensor,
        noise_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        rt0, rtn = f10 - f00, f11 - f01
        rn0, rnt = f01 - f00, f11 - f10
        noise_mask = torch.ones_like(structure_mask) if noise_mask is None else noise_mask
        target_maps = self._structure_maps(structure_change)
        rt0_maps = self._structure_maps(rt0)
        rtn_maps = self._structure_maps(rtn)
        rn0_maps = self._structure_maps(rn0)
        rnt_maps = self._structure_maps(rnt)
        transfer = f00.new_zeros(())
        noise = f00.new_zeros(())
        stability = f00.new_zeros(())
        for index, (response0, response_n, target) in enumerate(
            zip(rt0_maps, rtn_maps, target_maps)
        ):
            mask = F.interpolate(structure_mask, response0.shape[-2:], mode="nearest")
            nmask = F.interpolate(noise_mask, response0.shape[-2:], mode="nearest")
            target = normalized_masked(target, mask)
            transfer = transfer + (
                (normalized_masked(response0, mask) - target).abs().mean()
                + (normalized_masked(response_n, mask) - target).abs().mean()
            )
            stability = stability + (
                normalized_masked(response_n, mask)
                - normalized_masked(response0, mask)
            ).abs().mean()
            rn0_map = rn0_maps[index]
            rnt_map = rnt_maps[index]
            noise = noise + (nmask * rn0_map).abs().mean() + (nmask * rnt_map).abs().mean()

        target_rms = (structure_change.square().mean(dim=(-3, -2, -1)) + 1e-8).sqrt()
        response_rms = ((rt0 * structure_mask).square().mean(dim=(-3, -2, -1)) + 1e-8).sqrt()
        ratio = response_rms / target_rms.clamp_min(1e-6)
        amplitude = (F.relu(self.r_min - ratio).square() + F.relu(ratio - self.r_max).square()).mean()
        interaction = f11 - f01 - f10 + f00
        return {
            "transfer": transfer / 3 + amplitude,
            "noise": noise / 3,
            "interaction": stability / 3,
            "interaction_magnitude": interaction.abs().mean(),
        }
