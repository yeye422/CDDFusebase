"""P6-D1-C: selective slopes on SAR-dominant gradient intervals only."""

import torch
from torch.nn import functional as F

CANDIDATES = ("C2", "C3", "C4")
MIN = 0.2


def coherence(s, valid, sobel):
    """Absolute direction agreement at native and Gaussian sigma 1.2 scales."""
    grid = torch.arange(-4, 5, device=s.device, dtype=s.dtype)
    v = (-grid.square() / (2 * 1.2**2)).softmax(0)
    kernel = torch.outer(v, v)[None, None]
    coarse = F.conv2d(s, kernel, padding=4)
    filters = torch.cat((sobel.weightx, sobel.weighty))
    u = F.conv2d(s, filters, padding=1)
    w = F.conv2d(coarse, filters, padding=1)
    # Undefined direction or missing support falls back to S3.
    reliable = (
        (F.avg_pool2d(valid.float(), 11, 1, 5) == 1)
        & (u.norm(dim=1, keepdim=True) > 1e-6)
        & (w.norm(dim=1, keepdim=True) > 1e-6)
    )
    cos = F.cosine_similarity(u, w, dim=1, eps=1e-8).abs().clamp_max(1)[:, None]
    return torch.where(reliable, MIN + (1 - MIN) * cos, 0.5)


def scene_alpha(a, b, valid):
    core = F.avg_pool2d(valid.float(), 3, 1, 1) == 1
    if not core.any():
        return a.new_tensor(0.5)
    qo, qs = [torch.quantile(x[core], 0.90).clamp_min(8 / 255) for x in (a, b)]
    return MIN + (1 - MIN) * (qo / qs).clamp_max(1)


def interval(g, o, s, valid, arm, alpha=None):
    use = valid & (s > o)
    upper = torch.where(use, s, o)
    if arm == "C2":
        # Integrated slope: under the lower bound the derivative is -1.
        width = (s - o).clamp_min(0)
        x = (s - torch.where(g < o, o, g)).relu()
        mid = MIN * x + (1 - MIN) * x.square() / (2 * width.clamp_min(1e-7))
        penalty = (o - g).relu() + mid + (g - s).relu()
        slope = MIN + (1 - MIN) * x.detach() / width.clamp_min(1e-7)
    elif arm in ("C1", "C3", "C4"):
        slope = torch.full_like(g, 0.5) if arm == "C1" else alpha.expand_as(g)
        # Equivalent to the constant-slope interval loss up to a source-only constant.
        w = (1 + slope) * 0.5
        penalty = (1 - w) * (g - o).abs() + w * (g - s).abs()
    elif arm == "C0":
        return (g - upper).abs(), torch.ones_like(g)
    else:
        raise ValueError(arm)
    return torch.where(use, penalty, (g - o).abs()), torch.where(use, slope, 1.0)


def components(arm, o, s, y, mask, loss):
    if o.shape[0] != 1 or not torch.equal(mask > 0.5, s > 0):
        raise ValueError("Expected one valid QXS pair")
    matched = arm.startswith("C5_")
    candidate = arm[3:] if matched else arm
    valid = mask > 0.5
    with torch.no_grad():
        a, b = loss.sobel(o), loss.sobel(s)
        alpha = None
        if candidate == "C3":
            alpha = scene_alpha(a, b, valid)
        if candidate == "C4":
            alpha = coherence(s, valid, loss.sobel)
    g = loss.sobel(y)
    intensity = (y - torch.where(valid, torch.maximum(o, s), o)).abs().mean()
    old = interval(g, a, b, valid, "C0")[0].mean()
    term, slope = interval(g, a, b, valid, candidate, alpha)
    new = term.mean()
    grad = lambda z: torch.autograd.grad(z, y, retain_graph=True)[0].detach()
    left, right, gi = grad(10 * old), grad(10 * new), grad(intensity)
    source = right.norm()
    goal = left.norm() if matched else source
    if not torch.isfinite(source + goal) or bool((source == 0) ^ (goal == 0)):
        raise ArithmeticError("Unmatchable gradient")
    factor = (goal / source if source > 0 else g.new_tensor(1.0)).detach()
    structure = 10 * factor * new
    actual = grad(structure)
    torch.testing.assert_close(actual.norm(), goal, rtol=2e-5, atol=1e-8)
    cosine = lambda x, z: F.cosine_similarity(
        x.flatten(), z.flatten(), dim=0, eps=1e-12
    )
    inside = valid & (g.detach() > a) & (g.detach() < b)
    stats = dict(
        intensity=intensity,
        grad_s0=old,
        grad_candidate=new,
        scale=factor,
        s0_norm=left.norm(),
        candidate_norm=source,
        structure_norm=actual.norm(),
        match_error=(actual.norm() - goal).abs(),
        norm_zero=(goal == 0).float(),
        direction_cos=cosine(left, right),
        intensity_cos=cosine(gi, actual),
        fusion_norm=(gi + actual).norm(),
        interval_pixels=inside.sum(),
        interval_fraction=inside.float().mean(),
        interval_alpha=(slope * inside).sum() / inside.sum().clamp_min(1),
    )
    return intensity + structure, stats, dict(original=left, candidate=right)
