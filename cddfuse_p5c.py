"""P5-C replacement decomposition heads. No post-fusion or input edits."""

import math
import torch
from torch import nn
from net import BaseFeatureExtraction, InvertedResidualBlock

ARMS = ("C0", "C1", "C2", "C3")


def rotate(v, w, theta):
    with torch.autocast(device_type=v.device.type, enabled=False):
        co, si = theta.float().cos(), theta.float().sin()
        return co * v.float() - si * w.float(), si * v.float() + co * w.float()


class Coupling24(nn.Module):
    """Same shuffle and affine updates as DetailNode with 12+12 channels."""

    def __init__(self):
        super().__init__()
        self.shuffle = nn.Conv2d(24, 24, 1)
        self.phi = InvertedResidualBlock(12, 12, 2)
        self.rho = InvertedResidualBlock(12, 12, 2)
        self.eta = InvertedResidualBlock(12, 12, 2)

    def forward(self, x):
        a, b = self.shuffle(x).chunk(2, 1)
        b = b + self.phi(a)
        a = a * torch.exp(self.rho(b)) + self.eta(b)
        return torch.cat((a, b), 1)


class Encoder(nn.Module):
    def __init__(self, original, arm):
        super().__init__()
        if arm not in ARMS[1:]:
            raise ValueError(arm)
        self.arm = arm
        self.patch_embed = original.patch_embed
        self.encoder_level1 = original.encoder_level1
        # Construct shared-width heads first to keep all three draws matched.
        self.structure = nn.Sequential(
            BaseFeatureExtraction(40, 8), nn.Conv2d(40, 64, 1, bias=False)
        )
        self.detail = nn.Sequential(
            *(Coupling24() for _ in range(3)), nn.Conv2d(24, 64, 1, bias=False)
        )
        if arm == "C1":
            self.to_base = nn.Conv2d(64, 40, 1, bias=False)
            self.to_detail = nn.Conv2d(64, 24, 1, bias=False)
        elif arm == "C3":
            self.angles = nn.Sequential(
                nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
                nn.GELU(),
                nn.Conv2d(16, 24, 1, bias=False),
            )
            nn.init.zeros_(self.angles[-1].weight)

    def split(self, x):
        if self.arm == "C1":
            return self.to_base(x), self.to_detail(x), None
        u, v, w = x.split((16, 24, 24), dim=1)
        theta = None
        if self.arm == "C3":
            with torch.autocast(device_type=x.device.type, enabled=False):
                theta = self.angles(u.float()).tanh() * (math.pi / 2)
                v, w = rotate(v, w, theta)
        return torch.cat((u, v), 1), w, theta

    def forward(self, source):
        x = self.encoder_level1(self.patch_embed(source))
        base, detail, _ = self.split(x)
        return self.structure(base), self.detail(detail), x
