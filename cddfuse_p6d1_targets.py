"""P6-D1 target prototype. Training-only targets, no edits to model outputs."""

import torch
import torch.nn.functional as F


def signed(x, k):
    return F.conv2d(x, k, padding=1)


def magnitude(g):
    return g.abs().sum(1, keepdim=True)


def sobel_kernel(sobel):
    return torch.cat([sobel.weightx, sobel.weighty], dim=0).float()


@torch.no_grad()
def targets(o, s, sobel, *, relative=True):
    """Compute per-scene targets on normalized, co-registered source tensors."""
    if o.shape != s.shape or o.ndim != 4 or o.size(1) != 1:
        raise ValueError("Expected matched Bx1xHxW inputs")
    with torch.autocast(o.device.type, enabled=False):
        o, s = o.float(), s.float()
        k = sobel_kernel(sobel)
        valid = s > 0
        core = F.avg_pool2d(valid.float(), 3, 1, 1, count_include_pad=True) == 1
        go, gs = signed(o, k), signed(s, k)
        ao, ass = magnitude(go), magnitude(gs)
        ti = torch.where(valid, torch.maximum(o, s), o)
        tg = torch.where(valid, torch.maximum(ao, ass), ao)

        def scale(x):
            return torch.stack(
                [
                    (
                        torch.quantile(v[m], 0.90).clamp_min(8 / 255)
                        if m.any()
                        else v.new_tensor(1.0)
                    )
                    for v, m in zip(x, core)
                ]
            ).view(-1, 1, 1, 1)

        qo, qs = scale(ao), scale(ass)
        left, right = (ao / qo, ass / qs) if relative else (ao, ass)
        take_s = core & (right > left)
        direction = torch.where(take_s, gs, go)
        # Projection onto a single bounded luminance field. D = signed Sobel / 8.
        anchor = torch.where(valid, (o + s) * 0.5, o)
        lam = 0.25
        x = anchor
        for _ in range(48):
            err = (signed(x, k) - direction) * core
            grad = F.conv_transpose2d(err, k, padding=1) / 64 + lam * (x - anchor)
            x = torch.where(valid, (x - grad / (2 + lam)).clamp(0, 1), o)
        return dict(
            ti=ti,
            tg=tg,
            ao=ao,
            as_=ass,
            valid=valid,
            core=core,
            selected=magnitude(direction),
            tie=core & (left == right),
            take_s=take_s,
            anchor=anchor,
            teacher=x,
            gt=magnitude(signed(x, k)),
        )


def fusion_loss(arm, y, t, sobel):
    """Return unweighted intensity and gradient means plus I+10G. R5 uses its existing loss."""
    with torch.autocast(y.device.type, enabled=False):
        y = y.float()
        g = sobel(y)
        ti = t["teacher"] if arm in ("S2", "S5") else t["ti"]
        li = (y - ti).abs().mean()
        if arm == "S3":
            w = torch.where(
                t["valid"],
                ((t["as_"] > t["ao"]).float() + 0.5 * (t["as_"] == t["ao"])).clamp_max(
                    0.75
                ),
                0.0,
            )
            lg = ((1 - w) * (g - t["ao"]).abs() + w * (g - t["as_"]).abs()).mean()
        else:
            key = {"S0": "tg", "S2": "tg", "S4": "gt", "S5": "gt", "S4pre": "selected"}[
                arm
            ]
            lg = (g - t[key]).abs().mean()
        return li + 10 * lg, li, lg
