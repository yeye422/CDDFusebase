"""P7 paired block encoders and direct luminance synthesis."""

import torch
from torch import nn
from torch.nn import functional as F

from net import TransformerBlock

ARMS = ("A2", "A3", "A5")
EPS = 1 / 255


def blocks(x, valid):
    bits = F.pixel_unshuffle(valid, 2)
    values = F.pixel_unshuffle(torch.where(valid.bool(), x, 0.0), 2)
    count = bits.sum(1, keepdim=True)
    mean = values.sum(1, keepdim=True) / count.clamp_min(1)
    return mean, count / 4, (values - mean) * bits, bits


def geometry(mean, rate, kind):
    def pool(x, k):
        return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=True)

    def neighbors(x):
        z = F.pad(x, (1, 1, 1, 1))
        h, w = x.shape[-2:]
        return torch.cat(
            [
                z[:, :, i : i + h, j : j + w]
                for i, j in (
                    (0, 1),
                    (1, 0),
                    (0, 0),
                    (0, 2),
                    (2, 1),
                    (1, 2),
                    (2, 2),
                    (2, 0),
                )
            ],
            1,
        ).chunk(2, 1)

    support = pool(rate, 3)
    sides = pool(mean * rate, 3) / support.clamp_min(1 / 36)
    left, right = neighbors(sides)
    a, b = neighbors(support)
    valid = ((a >= 1 / 9) & (b >= 1 / 9)).float()
    diff = left - right
    if kind == "std":
        mass = pool(rate, 5).clamp_min(1 / 100)
        var = (
            pool(mean.square() * rate, 5) / mass
            - (pool(mean * rate, 5) / mass).square()
        )
        diff = diff / (var.clamp_min(1e-12).sqrt() + EPS)
    elif kind == "log":
        diff = (left + EPS).log() - (right + EPS).log()
    elif kind != "raw":
        raise ValueError(kind)
    return diff * valid, valid


def synthesize(mu, h, r):
    """Scale centered shape to the available headroom, with a flat-region floor."""
    with torch.autocast(h.device.type, enabled=False):
        mu, h, r = mu.float(), h.float(), r.float()
        z = h - h.mean(1, keepdim=True)
        norm = z.abs().amax(1, keepdim=True).clamp_min(EPS)
        u = z / norm
        up = (1 - mu) / u.amax(1, keepdim=True).clamp_min(1e-6)
        down = mu / (-u.amin(1, keepdim=True)).clamp_min(1e-6)
        # Cap the scale near zero shape to keep derivatives bounded.
        return mu + r * torch.minimum(up, down).clamp_max(1.0) * u


def trunk(inputs, kernel):
    return nn.Sequential(
        nn.Conv2d(inputs, 64, kernel, padding=kernel // 2),
        *(TransformerBlock(64, 8, 2.0, False, "WithBias") for _ in range(4))
    )


class P7(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.brightness = trunk(4, 1)
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Conv2d(12, 16, 3, padding=1), nn.GELU()) for _ in range(2)
        )
        self.context = nn.Sequential(nn.Conv2d(40, 32, 3, padding=1), nn.GELU())
        self.detail = trunk(48, 3)
        if arm == "A2":
            self.free = nn.Conv2d(128, 4, 1)
        else:
            self.level = nn.Conv2d(64, 1, 1)
            self.contrast = nn.Conv2d(64, 5, 1)

    def forward(self, optical, sar, valid, *, source="both", geometry_shift=(0, 0)):
        if source not in ("both", "optical", "sar"):
            raise ValueError(source)
        if (
            optical.shape != sar.shape
            or valid.shape != sar.shape
            or optical.ndim != 4
            or optical.size(1) != 1
            or any(n % 2 for n in optical.shape[-2:])
        ):
            raise ValueError("Expected matching Bx1xHxW tensors with even H,W")
        if source == "sar":
            optical = torch.zeros_like(optical)
        if source == "optical":
            sar, valid = torch.zeros_like(sar), torch.zeros_like(valid)
        om, ow, ov, ob = blocks(
            optical,
            torch.zeros_like(optical) if source == "sar" else torch.ones_like(optical),
        )
        sm, sw, sv, sb = blocks(sar, (valid > 0.5).float())
        base = self.brightness(torch.cat((om, ow, sm, sw), 1))
        o, vo = geometry(om, ow, "std" if self.arm == "A5" else "raw")
        s, vs = geometry(sm, sw, "log" if self.arm == "A5" else "raw")
        if geometry_shift != (0, 0):
            s, vs = (x.roll(geometry_shift, (-2, -1)) for x in (s, vs))
        encoded = [
            layer(torch.cat((x, x.abs(), v), 1))
            for layer, x, v in zip(self.encoders, (o, s), (vo, vs))
        ]
        ctx = self.context(
            torch.cat((*encoded, o.abs() * s.abs(), o.sign() * s.sign()), 1)
        )
        detail = self.detail(torch.cat((ctx, ov, sv, ob, sb), 1))
        if self.arm == "A2":
            y = self.free(torch.cat((base, detail), 1)).sigmoid()
        else:
            h, r = self.contrast(detail).split((4, 1), 1)
            y = synthesize(self.level(base).sigmoid(), h, r.sigmoid())
        return F.pixel_shuffle(y, 2)
