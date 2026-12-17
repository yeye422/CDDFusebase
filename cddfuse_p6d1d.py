"""P6-D1-D: isolate the spatial correspondence of C4 within its active interval."""

import torch
from torch.nn import functional as F
from cddfuse_p6d1c import coherence, interval

FIXED = 0.8662
SEED = 20261221
NEW = ("D3", "D4", "D5")


@torch.no_grad()
def control(alpha, inside, arm, generator):
    if arm not in NEW:
        raise ValueError(arm)
    active = alpha[inside]
    out = alpha.clone()
    if active.numel():
        if arm == "D3":
            out[inside] = FIXED
        elif arm == "D4":
            out[inside] = active.mean()
        else:
            if generator is None:
                raise ValueError("D5 requires a dedicated generator")
            out[inside] = active[
                torch.randperm(
                    active.numel(), device=active.device, generator=generator
                )
            ]
    return out


def components(arm, o, s, y, mask, loss, generator):
    if o.size(0) != 1 or not torch.equal(mask > 0.5, s > 0):
        raise ValueError("Expected a single QXS pair")
    valid = mask > 0.5
    g = loss.sobel(y)
    with torch.no_grad():
        a, b = loss.sobel(o), loss.sobel(s)
        orig = coherence(s, valid, loss.sobel)
        inside = valid & (g.detach() > a) & (g.detach() < b)
        alpha = control(orig, inside, arm, generator)
        x, z = orig[inside], alpha[inside]
        zero = y.new_zeros(())
        mu = x.mean() if x.numel() else zero
        nu = z.mean() if x.numel() else zero
        sx = x.std(unbiased=False) if x.numel() else zero
        sz = z.std(unbiased=False) if x.numel() else zero
        if arm != "D3":
            torch.testing.assert_close(mu, nu, atol=1e-6, rtol=0)
        if arm == "D5":
            torch.testing.assert_close(sx, sz, atol=1e-6, rtol=0)
    li = (y - torch.where(valid, torch.maximum(o, s), o)).abs().mean()
    reference = interval(g, a, b, valid, "C4", orig)[0].mean()
    candidate = interval(g, a, b, valid, "C4", alpha)[0].mean()
    grad = lambda loss: torch.autograd.grad(loss, y, retain_graph=True)[0].detach()
    left, right, gi = grad(10 * reference), grad(10 * candidate), grad(li)
    cosine = lambda u, v: F.cosine_similarity(
        u.flatten(), v.flatten(), dim=0, eps=1e-12
    )
    stats = dict(
        intensity=li,
        grad_c4=reference,
        grad_candidate=candidate,
        c4_norm=left.norm(),
        structure_norm=right.norm(),
        direction_cos=cosine(left, right),
        intensity_cos=cosine(gi, right),
        fusion_norm=(gi + right).norm(),
        interval_pixels=inside.sum(),
        interval_fraction=inside.float().mean(),
        c4_alpha=mu,
        interval_alpha=nu,
        c4_std=sx,
        interval_std=sz,
        alpha_mae=(x - z).abs().mean() if x.numel() else zero,
        alpha_corr=cosine(x - mu, z - nu) if sx > 1e-7 and sz > 1e-7 else zero,
        match_error=(mu - nu).abs() if arm != "D3" else zero,
    )
    return li + 10 * candidate, stats, dict(c4=left, candidate=right)
