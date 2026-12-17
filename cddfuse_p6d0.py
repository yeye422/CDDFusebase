"""P6-D0. Source-only distribution and supervision attribution; never runs a model."""

import cv2
import numpy as np
import torch
from run_cddfuse_factor_p4d import p, probe

NAN = float("nan")
TOL = 1e-6


def avg(x, mask):
    return float(x[mask].mean()) if mask.any() else NAN


def corr(x, y, mask):
    if mask.sum() < 2:
        return NAN
    u = x[mask].astype(float)
    v = y[mask].astype(float)
    u -= u.mean()
    v -= v.mean()
    den = np.sqrt((u * u).sum() * (v * v).sum())
    return float((u * v).sum() / den) if den > 1e-12 else NAN


def feature(x, mask):
    y = x.astype(float)
    q = y[mask]
    hist = np.bincount(x[mask], minlength=256).astype(float)
    prob = hist[hist > 0] / max(q.size, 1)
    lo, med, hi = np.percentile(q, [5, 50, 95]) if q.size else (NAN,) * 3
    gy, gx = np.gradient(y)
    mx = mask[:, 1:] & mask[:, :-1]
    my = mask[1:] & mask[:-1]
    sf = np.sqrt(avg(np.diff(y, axis=1) ** 2, mx) + avg(np.diff(y, axis=0) ** 2, my))
    core = cv2.erode(
        mask.astype(np.uint8),
        np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    hf = y - cv2.GaussianBlur(y, (7, 7), 1.2)
    interior = cv2.erode(
        mask.astype(np.uint8),
        np.ones((7, 7), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return dict(
        mean=avg(y, mask),
        std=float(q.std()) if q.size else NAN,
        p05=lo,
        p50=med,
        p95=hi,
        span=hi - lo,
        zero=avg(x == 0, mask),
        sat=avg(x == 255, mask),
        EN=float(-(prob * np.log2(prob)).sum()) if q.size else NAN,
        AG=avg(np.sqrt((gx * gx + gy * gy) * 0.5), core),
        SF=sf,
        hf=np.sqrt(avg(hf * hf, interior)),
    )


def ownership(o, s, valid):
    delta = s - o
    win = delta > TOL
    tie = np.abs(delta) <= TOL
    maximum = np.maximum(o, s)
    # Constant uint8 regions can leave tiny FP32 Sobel residues after /255.
    maximum = np.where(maximum > TOL, maximum, 0.0)
    total = maximum[valid].sum(dtype=np.float64)
    weighted = (maximum[valid] * (win[valid] + tie[valid] * 0.5)).sum(dtype=np.float64)
    return dict(
        s=avg(win, valid),
        o=avg(delta < -TOL, valid),
        tie=avg(tie, valid),
        s_mass=float(weighted / total) if total > 0 else NAN,
    )


def offset_proxy(go, gs, valid):
    """Local translation of a coarse optical edge tile that best matches SAR."""
    a, b = (np.ascontiguousarray(x, dtype=np.float32) for x in (go, gs))
    offsets = []
    for cy in (32, 96, 160, 224):
        for cx in (32, 96, 160, 224):
            roi = np.s_[cy - 28 : cy + 28, cx - 28 : cx + 28]
            if not valid[roi].all():
                continue
            patch = a[cy - 24 : cy + 24, cx - 24 : cx + 24]
            if patch.std() < 0.003 or b[roi].std() < 0.003:
                continue
            cc = cv2.matchTemplate(b[roi], patch, cv2.TM_CCOEFF_NORMED)
            y, x = np.unravel_index(cc.argmax(), cc.shape)
            if cc[y, x] < 0.2:
                continue
            offsets.append(
                (
                    x - 4,
                    y - 4,
                    np.hypot(x - 4, y - 4),
                    cc[y, x] - cc[4, 4],
                    int(x in (0, 8) or y in (0, 8)),
                )
            )
    values = np.median(offsets, axis=0) if offsets else [NAN] * 5
    return dict(
        offset_tiles=len(offsets),
        offset_dx=values[0],
        offset_dy=values[1],
        offset_px=values[2],
        offset_gain=values[3],
        offset_limit=np.mean([v[-1] for v in offsets]) if offsets else NAN,
    )


def prefix(dst, name, values):
    dst.update({name + "_" + k: v for k, v in values.items()})


@torch.inference_mode()
def analyze(o, s, losses, device):
    if (
        o.shape != (256, 256)
        or o.shape != s.shape
        or o.dtype != np.uint8
        or s.dtype != np.uint8
    ):
        raise ValueError("Expected two 256x256 uint8 planes")
    valid = s > 0
    core, zones, refs, _ = p.evidence(o, s)
    tensor = lambda x: torch.as_tensor(x, device=device)[None, None]
    ot, st = [tensor(x.astype(np.float32) / 255.0) for x in (o, s)]
    masks = {k: tensor(v) for k, v in dict(valid=core, **zones).items()}
    t = probe.targets(ot, st, losses, masks)
    go, gs, io, si, gap, mis, upper_o, upper_s = [
        x[0, 0].cpu().numpy()
        for x in (
            losses.sobel(ot),
            losses.sobel(st),
            ot,
            st,
            t["gap"],
            t["mismatch"],
            probe.magnitude(t["o"]),
            probe.magnitude(t["s"]),
        )
    ]
    out = dict(
        valid_fraction=valid.mean(),
        core_fraction=core.mean(),
        cc=corr(o, s, valid),
        grad_cc=corr(go, gs, core),
        o_zero_full=(o == 0).mean(),
        s_zero_full=(s == 0).mean(),
        o_sat_full=(o == 255).mean(),
        s_sat_full=(s == 255).mean(),
    )
    for name, x in (("o", o), ("s", s)):
        prefix(out, name, feature(x, valid))
    for name in ("std", "span", "EN", "AG", "SF", "hf"):
        out["s_minus_o_" + name] = out["s_" + name] - out["o_" + name]
    for name, left, right in (("I", io, si), ("G", go, gs)):
        prefix(out, name, ownership(left, right, valid))
        prefix(out, name + "_core", ownership(left, right, core))
        out[name + "_s_full"] = float((valid & (right > left + TOL)).mean())
    out["G_s_strong"] = avg(gs > go + TOL, core & (np.maximum(go, gs) > 0.04))
    out["target_disagree"] = avg(
        ((si - io) > TOL) & ((go - gs) > TOL) | ((io - si) > TOL) & ((gs - go) > TOL),
        valid,
    )
    out["target_incompatible"] = avg(mis, core)
    out["gap"] = avg(gap, core)
    out["g_s_mean"] = avg(gs, core)
    out["g_o_mean"] = avg(go, core)
    out["O_s_upper"] = avg(upper_s > upper_o + TOL, core)
    for name, z in zones.items():
        out["zone_" + name] = avg(z, core)
        out["G_s_" + name] = avg(gs > go + TOL, z)
    for name, private, strength in (
        ("o", "opt_private", upper_o),
        ("s", "sar_private", upper_s),
    ):
        reliable = (strength > 0.04) & core
        out["D_" + name + "_full"] = float(
            (reliable & (zones["shared"] | zones[private])).mean()
        )
        out["P_" + name + "_full"] = float((reliable & zones[private]).mean())
    (ox, oy, om), (sx, sy, sm) = refs["coarse"]
    strong = core & (om > 0.012) & (sm > 0.012)
    cos = np.clip((ox * sx + oy * sy) / (om * sm + 1e-8), -1, 1)
    out["strong_both"] = avg(strong, core)
    out["orientation"] = avg(abs(cos), strong)
    out["opposite"] = avg(cos < -0.85, strong)
    out.update(offset_proxy(om, sm, core))
    return {k: (float(v) if np.isfinite(v) else None) for k, v in out.items()}
