"""FP32 mask-consistent multiscale complementary relation supervision."""

import torch
from torch import nn
from torch.nn import functional as F


class MaskConsistentPyramid(nn.Module):
    scales = ((2, 5, 1.), (4, 9, 2.))

    def __init__(self):
        super().__init__()
        for stride, size, sigma in self.scales:
            coordinates = torch.arange(size, dtype=torch.float32) - size // 2
            gaussian = torch.exp(-coordinates.square() / (2 * sigma**2))
            kernel = gaussian[:, None] * gaussian[None, :]
            self.register_buffer(f"kernel_{stride}", (kernel / kernel.sum())[None, None])

    def forward(self, fused, optical, sar, valid):
        with torch.autocast(fused.device.type, enabled=False):
            mask = valid > .5
            images = torch.cat((fused.float(), optical.float(), sar.float()), dim=1)
            images = torch.where(mask, images, 0.)
            numerator_and_mask = torch.cat((images, mask.float()), dim=1)
            outputs = []
            for stride, size, _ in self.scales:
                kernel = getattr(self, f"kernel_{stride}").float().expand(4, 1, size, size)
                blurred = F.conv2d(F.pad(numerator_and_mask, (size // 2,) * 4, mode="replicate"),
                                   kernel, groups=4)
                pooled = F.avg_pool2d(blurred, stride, stride)
                weights = pooled[:, 3:]
                active = weights > .5
                scaled = torch.where(active, pooled[:, :3] / weights.clamp_min(1e-6), 0.)
                outputs.append((*scaled.split(1, dim=1), active))
            return tuple(outputs)


def masked_relation_statistics(u, v, mask):
    """Variance and covariance over the last dimension of flattened regions."""
    n = mask.sum(dim=-1, keepdim=True).clamp_min(1)
    centered = []
    for signal in (u, v):
        safe = torch.where(mask, signal, 0.)
        centered.append(torch.where(mask, safe - safe.sum(dim=-1, keepdim=True) / n, 0.))
    u, v = centered
    count = n.squeeze(-1)
    return u.square().sum(dim=-1) / count, v.square().sum(dim=-1) / count, (u * v).sum(dim=-1) / count


def complementary_relation_loss(fused, optical, sar, mask):
    """Compute one loss per flattened region and a flag for the valid regions."""
    optical, sar = optical.detach(), sar.detach()
    terms = []
    for residual, source in ((fused - sar, optical), (fused - optical, sar)):
        var_u, var_v, cov = masked_relation_statistics(residual, source, mask)
        rho = cov / ((var_u + 1e-6) * (var_v + 1e-6)).sqrt()
        terms.append((var_v / (var_v + 1e-4)) * (1 - rho))
    eligible = mask.sum(dim=-1) >= 16
    return torch.where(eligible, (terms[0] + terms[1]) * .5, 0.), eligible


class MCRLLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.pyramid = MaskConsistentPyramid()

    def components(self, fused, optical, sar, valid):
        """Return relation, regional, and global losses, averaged per image."""
        with torch.autocast(fused.device.type, enabled=False):
            regional, global_scale = self.pyramid(fused, optical, sar, valid)
            # Pad incomplete edge blocks as invalid when scoring native-size images.
            height, width = regional[0].shape[-2:]
            pad = (0, (-width) % 32, 0, (-height) % 32)
            blocks = [F.pad(x, pad).unfold(2, 32, 32).unfold(3, 32, 32).flatten(1, 3).flatten(-2)
                      for x in regional]
            losses, eligible = complementary_relation_loss(*blocks)
            local = (losses.sum(dim=1) / eligible.sum(dim=1).clamp_min(1)).mean()
            full, _ = complementary_relation_loss(*(x.flatten(1) for x in global_scale))
            full = full.mean()
            return (local + full) * .5, local, full

    def forward(self, fused, optical, sar, valid):
        return self.components(fused, optical, sar, valid)[0]


def joint_loss(original, intensity, gradient, relation, regional, global_loss, weight):
    total = original if weight == 0 else original + weight * relation
    return total, intensity, gradient, regional, global_loss, relation
