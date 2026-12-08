"""Local conditional prediction and matched-energy frozen E2 interventions."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


WINDOW = 5
RADIUS = WINDOW // 2
N = WINDOW ** 2
RELATIVE_RIDGE = 0.05
LEVERAGE_LIMIT = 0.99
CONDITION_LIMIT = 1e6
METHODS = ("R0_identity", "R1_correlation", "R2_ols", "R3_ridge", "R4_ridge")
GROUP_WIDTH = dict(zip(METHODS, (1, 1, 1, 1, 4)))


def windows(x):
    return x.unfold(-2, WINDOW, 1).unfold(-2, WINDOW, 1)


def interior(x, margin=RADIUS):
    return x[..., margin:-margin, margin:-margin]


def common_support(valid):
    # A pixel needs both a complete local fit and a complete set of overlapping fits.
    return F.avg_pool2d(valid.float(), 4 * RADIUS + 1, stride=1).eq(1)[0, 0]


def scalar_correlation(xc, yc, x_mean, y_mean):
    """Signed Pearson as a native-coordinate slope, with exact deletion formulas."""
    xx = xc.square().sum(-2, keepdim=True)
    yy = yc.square().sum(-2, keepdim=True)
    xy = (xc * yc).sum(-2, keepdim=True)

    def correlation(cross, vx, vy):
        product = vx.clamp_min(0) * vy.clamp_min(0)
        return torch.where(product > 0, cross / product.clamp_min(1e-30).sqrt(), 0).clamp(-1, 1)

    slope = correlation(xy, xx, yy)
    correction = N / (N - 1)
    deleted_slope = correlation(
        xy - correction * xc * yc, xx - correction * xc.square(), yy - correction * yc.square()
    )
    loo = y_mean - yc / (N - 1) + correction * xc * deleted_slope
    return slope, loo


def local_fit(x, y, method, absolute):
    x_mean, y_mean = x.mean(-2, keepdim=True), y.mean(-2, keepdim=True)
    xc, yc = x - x_mean, y - y_mean
    cov = xc.mT @ xc / N
    width = x.shape[-1]
    shape = x.shape[:2]
    unavailable = x.new_full(shape, float("nan"))
    leverage, condition, unstable = unavailable, unavailable, torch.zeros_like(unavailable, dtype=torch.bool)
    if method == "R0_identity":
        coef = torch.ones_like(cov)
        y_mean = x_mean
        loo = x
    elif method == "R1_correlation":
        coef, loo = scalar_correlation(xc, yc, x_mean, y_mean)
    else:
        eye = torch.eye(width, device=x.device, dtype=x.dtype)
        cross = xc.mT @ yc / N
        eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0)
        smallest, largest = eigenvalues[..., 0], eigenvalues[..., -1]
        if method == "R2_ols":
            # Scalar OLS with the minimum-norm solution for rank-deficient windows.
            rank_ok = smallest > absolute * 1e-4
            inverse = torch.where(rank_ok, smallest.clamp_min(1e-30).reciprocal(), 0)
            coef = inverse[..., None, None] * cross
            weights = inverse[..., None, None] * xc.mT
            condition = torch.where(rank_ok, 1.0, float("inf"))
            unstable = ~rank_ok
        else:
            ridge = RELATIVE_RIDGE * cov.diagonal(dim1=-2, dim2=-1).mean(-1) + absolute
            solution, info = torch.linalg.solve_ex(cov + ridge[..., None, None] * eye, torch.cat((cross, xc.mT), -1))
            coef, weights = solution.split((width, N), -1)
            condition = (largest + ridge) / (smallest + ridge)
            unstable = (info != 0) | (condition > CONDITION_LIMIT)
        h = 1 / N + (xc * weights.mT).sum(-1) / N
        leverage = h.amax(-1)
        unstable |= (leverage >= LEVERAGE_LIMIT) | ~torch.isfinite(leverage)
        fitted = y_mean + xc @ coef
        if method == "R2_ols":
            correction = N / (N - 1)
            var = cov * N - correction * xc.square()
            cross_deleted = cross * N - correction * xc * yc
            loo_slope = torch.where(var > (N - 1) * absolute * 1e-4,
                                    cross_deleted / var.clamp_min(1e-30), 0)
            loo = y_mean - yc / (N - 1) + correction * xc * loo_slope
        else:
            denom = 1 - h[..., None]
            loo = y - (y - fitted) / torch.where(denom > 1e-6, denom, float("nan"))

    fitted = y_mean + xc @ coef
    sst = yc.square().sum(dim=(-2, -1))
    sst = torch.where(sst > 1e-12, sst, float("nan"))
    q_train = 1 - (y - fitted).square().sum(dim=(-2, -1)) / sst
    q_loo = 1 - (y - loo).square().sum(dim=(-2, -1)) / sst
    center = N // 2
    intercept = (y_mean - x_mean @ coef).squeeze(-2)
    return coef, intercept, fitted[..., center, :], loo[..., center, :], q_train, q_loo, leverage, condition, unstable


@dataclass
class Prediction:
    direct: torch.Tensor
    overlap: torch.Tensor | None
    loo: torch.Tensor
    diagnostics: dict


def predict(optical, sar, method, absolute, *, diagnostics=True, chunk=512):
    """Use only complete windows. Chunk materialization of the spatial samples."""
    if optical.shape != sar.shape or optical.ndim != 4 or optical.shape[0] != 1:
        raise ValueError("Expected equally sized single-sample NCHW features")
    if optical.dtype != torch.float32 or sar.dtype != torch.float32 or absolute <= 0:
        raise ValueError("Local fitting requires FP32 features and a positive scale")
    width = GROUP_WIDTH[method]
    _, channels, height, length = optical.shape
    gh, gw = height - 2 * RADIUS, length - 2 * RADIUS
    if min(gh, gw) < WINDOW or channels % width:
        raise ValueError("Invalid feature size for complete overlapping windows or channel groups")
    groups = channels // width
    xw, yw = windows(optical[0]), windows(sar[0])
    direct = optical.new_empty((gh * gw, groups, width))
    loo = torch.empty_like(direct)
    if diagnostics:
        coefficients = optical.new_empty((gh * gw, groups, width, width))
        intercepts = torch.empty_like(direct)
        names = ("q_train", "q_loo", "max_leverage", "condition", "unstable")
        stats = optical.new_empty((len(names), gh * gw, groups))
    for start in range(0, gh * gw, chunk):
        idx = torch.arange(start, min(start + chunk, gh * gw), device=optical.device)
        row, col = idx // gw, idx % gw
        x, y = (view[:, row, col].permute(1, 2, 3, 0).reshape(-1, N, groups, width).transpose(1, 2)
                for view in (xw, yw))
        coef, intercept, fitted, deleted, *measures = local_fit(x, y, method, absolute)
        direct[idx], loo[idx] = fitted, deleted
        if diagnostics:
            coefficients[idx], intercepts[idx] = coef, intercept
            stats[:, idx] = torch.stack([m.float() for m in measures])
    direct = direct.reshape(gh, gw, channels).permute(2, 0, 1)
    loo = loo.reshape(gh, gw, channels).permute(2, 0, 1)
    if not diagnostics:
        return Prediction(interior(direct), None, interior(loo), {})

    def average(field):
        planes = field.reshape(gh, gw, -1).permute(2, 0, 1)
        return F.avg_pool2d(planes, WINDOW, stride=1).permute(1, 2, 0)

    x = interior(optical[0], 2 * RADIUS).permute(1, 2, 0).reshape(gh - 4, gw - 4, groups, 1, width)
    mean_coef = average(coefficients).reshape(gh - 4, gw - 4, groups, width, width)
    overlap = (x @ mean_coef).reshape(gh - 4, gw - 4, channels) + average(intercepts)
    summaries = {name: interior(value.reshape(gh, gw, groups).permute(2, 0, 1))
                 for name, value in zip(names, stats)}
    summaries["coefficient"] = interior(coefficients.reshape(gh, gw, -1).permute(2, 0, 1))
    return Prediction(interior(direct), overlap.permute(2, 0, 1), interior(loo), summaries)


def rms(x):
    return x.float().square().mean().sqrt()


def inject(residual, reference_rms, beta):
    """Return the increment and record whether it actually met the target RMS."""
    source_rms = float(rms(residual))
    target = beta * reference_rms
    if source_rms <= max(1e-12, 1e-4 * reference_rms):
        ratio, status = 0.0, "low_energy"
    else:
        ratio = min(reference_rms / source_rms, 10.0)
        status = "gain_capped" if ratio == 10.0 and reference_rms / source_rms > 10.0 else "equal_rms"
    delta = residual * (beta * ratio)
    actual = float(rms(delta))
    if status == "equal_rms" and abs(actual - target) > max(1e-12, 1e-5 * target):
        raise FloatingPointError("Injection failed to reach its target RMS")
    return delta, (source_rms, target, actual, ratio, status)
