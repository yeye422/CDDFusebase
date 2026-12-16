"""P6-A joint optical/SAR detail encoder. No input smoothing or output feedback."""

import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 32
STEP = 0.5


class Dictionary(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(WIDTH, 1, 3, 3))
        self.mix = nn.Parameter(torch.randn(WIDTH, WIDTH) / math.sqrt(WIDTH))

    def filters(self):
        # ||depthwise|| <= max channel L1. Pointwise operator norm is spectral.
        k = self.kernel / self.kernel.abs().sum((2, 3), keepdim=True).clamp_min(1e-6)
        w = self.mix / torch.linalg.matrix_norm(self.mix, ord=2).clamp_min(1e-6)
        return k, w[:, :, None, None]


def synth(x, filters):
    k, w = filters
    return F.conv2d(F.conv2d(x, k, padding=1, groups=x.size(1)), w)


def adjoint(x, filters):
    k, w = filters
    return F.conv_transpose2d(F.conv_transpose2d(x, w), k, padding=1, groups=x.size(1))


def soft(x, t):
    return x.sign() * F.relu(x.abs() - t)


def grouped(x, partner, t):
    radius = (x.square() + partner.square()).clamp_min(1e-16).sqrt()
    return x * F.relu(1 - t / radius)


def match_density(x, reference):
    """Per-image independent shrinkage at the paired active count (diagnostic)."""
    flat = x.abs().flatten(1)
    n = reference.ne(0).flatten(1).sum(1, keepdim=True)
    ordered = flat.sort(descending=True).values
    t = ordered.gather(1, n.clamp_max(flat.shape[1] - 1))
    t = torch.where(n == flat.shape[1], 0.0, t)
    return soft(x, t[:, :, None, None])


def shift(x, dx):
    return F.pad(x, (dx, 0, 0, 0))[..., : x.size(-1)]


class JointEncoder(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.patch_embed = original.patch_embed
        self.encoder_level1 = original.encoder_level1
        self.base = original.baseFeature
        self.project = nn.ModuleList(
            nn.Conv2d(64, WIDTH, 1, bias=False) for _ in range(2)
        )
        self.atoms = nn.ModuleList(Dictionary() for _ in range(4))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.05)))

    def trunk(self, x):
        return self.encoder_level1(self.patch_embed(x))

    def prepare(self, features, masks):
        prepared = []
        for i, x in enumerate(features):
            if x is None:
                prepared.append(None)
                continue
            mask = masks[i].float()
            z = self.project[i](x.float()) * mask
            rms = (
                (
                    z.square().sum((1, 2, 3), keepdim=True)
                    / (mask.sum((2, 3), keepdim=True) * WIDTH).clamp_min(1)
                )
                .clamp_min(1e-12)
                .sqrt()
            )
            prepared.append(
                (
                    z / rms,
                    rms,
                    mask,
                    self.atoms[2 * i].filters(),
                    self.atoms[2 * i + 1].filters(),
                )
            )
        return prepared

    def solve(self, prepared, mode="joint", steps=2, reference=None, keep_trace=False):
        # All steps operate on latent codes. No decoded image participates.
        if steps not in (1, 2):
            raise ValueError(steps)
        tau = STEP * self.log_tau.exp()
        codes = [None, None]
        trace = []
        for step in range(steps):
            u = [None, None]
            priv = [None, None]
            for i, item in enumerate(prepared):
                if item is None:
                    continue
                z, _, mask, A, B = item
                c = v = 0.0
                residual = z
                if step:
                    c, v = codes[i]
                    residual = (z - synth(c, A) - synth(v, B)) * mask
                u[i] = (c + STEP * adjoint(residual, A)) * mask
                priv[i] = soft(v + STEP * adjoint(residual, B), tau) * mask
            for i, x in enumerate(u):
                if x is None:
                    continue
                if mode == "independent":
                    c = soft(x, 1.2 * tau)
                elif mode == "density":
                    mask = prepared[1][2]
                    c = match_density(x * mask, reference[step][1][i] * mask) + soft(
                        x, 1.2 * tau
                    ) * (1 - mask)
                else:
                    if mode == "joint":
                        other = u[1 - i]
                    else:
                        # Freeze the partner stream; change only the paired norm.
                        other = reference[step][0][1 - i]
                        if mode == "permute":
                            other = other.roll(WIDTH // 2, 1)
                        elif mode in ("shift1", "shift2", "shift4"):
                            other = shift(other, int(mode[-1]))
                        elif mode != "foreign":
                            raise ValueError(mode)
                    if i == 0:
                        other = other * prepared[1][2]
                    c = grouped(x, other, 1.2 * tau)
                codes[i] = (c, priv[i])
            if keep_trace:
                trace.append(
                    (u, [pair[0] if pair is not None else None for pair in codes])
                )
        return [
            torch.cat(pair, 1) * item[1] if item is not None else None
            for item, pair in zip(prepared, codes)
        ], trace

    def detail_single(self, x, source, valid=None):
        if source not in (0, 1):
            raise ValueError(source)
        if source == 1 and valid is None:
            raise ValueError("SAR requires a validity mask")
        xs = [None, None]
        xs[source] = x
        masks = [torch.ones_like(x[:, :1]), valid]
        with torch.autocast(x.device.type, enabled=False):
            return self.solve(self.prepare(xs, masks), "independent")[0][source]

    def detail_pair(self, xo, xs, valid, mode="joint", **kw):
        with torch.autocast(xo.device.type, enabled=False):
            inputs = self.prepare((xo, xs), (torch.ones_like(valid), valid))
            return self.solve(inputs, mode, **kw)


def readout():
    return nn.Sequential(
        nn.Conv2d(128, 64, 1, bias=False),
        nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
        nn.GELU(),
        nn.Conv2d(64, 64, 1, bias=False),
    )


def fuse_detail(layer, codes):
    (co, po), (cs, ps) = [x.chunk(2, 1) for x in codes]
    return layer(torch.cat((co, cs, po, ps), 1))
