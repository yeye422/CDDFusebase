"""Frozen input-conditioned and output-conditioned feature substitution controls."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from e2_frozen_mechanism_inputs import EPS, inputs
from e2_mcrl_v31_loss import MCRLV31Loss, VAR_THRESHOLD
from e2_substitution_probe import masked_lowpass, strong_points, structure_strength
from run_dcfd_frozen import quantize
from run_e2_aspr_pilot import METRICS
from run_e2_iccr_screen import PAIR_FIELDS, score
from rjrf_evaluation import paired_stats

AREAS = (0.05, 0.10, 0.15, 0.25, 0.40)
DOSES = (0.05, 0.10, 0.20)
FEATURE_ARMS = ("B2_Feat_Causal", "B2_Feat_Oracle", "B3_Feat_Shuffled")
IMAGE_ARMS = ("B2_Img_Causal", "B2_Img_Oracle", "B3_Img_Shuffled")
CONTROLS = (
    (FEATURE_ARMS[2], FEATURE_ARMS[0]),
    (FEATURE_ARMS[1], FEATURE_ARMS[0]),
    (IMAGE_ARMS[2], IMAGE_ARMS[0]),
    (IMAGE_ARMS[1], IMAGE_ARMS[0]),
)
FIELDS = (*METRICS, *PAIR_FIELDS)


def rms(x, valid):
    count = valid.sum().item() * x.shape[1]
    return float((torch.where(valid, x, 0.0).square().sum() / max(count, 1)).sqrt())


def partial_scores(o, s, f, valid, blur):
    stack = torch.cat((o, s, f, o.square(), s.square(), o * s, f * o, f * s), 1)
    mo, ms, mf, oo, ss, os, fo, fs = masked_lowpass(blur, stack, valid).split(1, dim=1)
    vo, vs = (oo - mo.square()).clamp_min(0.0), (ss - ms.square()).clamp_min(0.0)
    cov, cf, sf = os - mo * ms, fo - mf * mo, fs - mf * ms
    beta = torch.where(vs > VAR_THRESHOLD, cov / vs.clamp_min(VAR_THRESHOLD), 0.0)
    unique = (vo - beta * cov).clamp_min(0.0)
    # Image-domain conditional covariance shortfall. Uses the current fused output.
    gap = (0.35 * unique - (cf - beta * sf)).clamp_min(0.0) / unique.clamp_min(VAR_THRESHOLD).sqrt()
    return unique, gap


def feature_unique(od, sd, valid, blur):
    mean_o, mean_s = masked_lowpass(blur, torch.cat((od, sd), dim=1), valid).chunk(2, dim=1)
    powers = torch.cat(
        (od.square().mean(1, keepdim=True), sd.square().mean(1, keepdim=True), (od * sd).mean(1, keepdim=True)),
        dim=1,
    )
    oo, ss, os = masked_lowpass(blur, powers, valid).split(1, dim=1)
    vo = (oo - mean_o.square().mean(1, keepdim=True)).clamp_min(0.0)
    vs = (ss - mean_s.square().mean(1, keepdim=True)).clamp_min(0.0)
    cov = os - (mean_o * mean_s).mean(1, keepdim=True)
    return (vo - torch.where(vs > EPS, cov.square() / vs.clamp_min(EPS), 0.0)).clamp_min(0.0)


def region_masks(unique, gap, causal, protection, valid, area, seed):
    protected = valid & (protection >= 0.5)
    eligible = torch.nonzero((valid & ~protected & (unique > VAR_THRESHOLD)).flatten()).flatten()
    count = min(len(eligible), math.floor(area * int(valid.sum())))
    if count == 0:
        return (), protected, 0
    causal_rank = causal.flatten()[eligible]
    oracle_rank = gap.flatten()[eligible]
    perm = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(seed)).to(valid.device)
    ranked = (causal_rank, oracle_rank, causal_rank[perm])
    masks = []
    for ranking in ranked:
        chosen = eligible[torch.argsort(ranking, descending=True, stable=True)[:count]]
        mask = torch.zeros_like(valid)
        mask.flatten()[chosen] = True
        masks.append(mask)
    return tuple(masks), protected, count


def overlap(causal, oracle):
    same = int((causal & oracle).sum())
    return (
        same / max(1, int((causal | oracle).sum())),
        same / max(1, int(causal.sum())),
        same / max(1, int(oracle.sum())),
    )


def bisect_output(fn, baseline, target, valid, upper):
    low, high = 0.0, upper
    best = baseline
    for _ in range(16):
        mid = (low + high) * 0.5
        image = fn(mid)
        if rms(image - baseline, valid) <= target:
            low, best = mid, image
        else:
            high = mid
    return best, low


@torch.inference_mode()
def scene_substitution(scene, pair, model, device, areas=AREAS, doses=DOSES):
    o, s, valid, opt8, sar8 = inputs(pair, device)
    decoder = model.decoder
    encoded = model.encode_pair(o, s)
    bo, do, _, ds = encoded
    bf, df = model.fuse_features(*encoded)
    z, zo = (decoder.reduce_channel(torch.cat(bands, 1)) for bands in ((bf, df), (bo, do)))

    def render(x):
        return decoder.sigmoid(decoder.output(decoder.encoder_level2(x)))

    f = render(z)
    torch.testing.assert_close(f, model(o, s), atol=1e-6, rtol=0.0)
    optical = render(zo)
    blur = MCRLV31Loss().to(device).coordination.blur
    lo, lf = masked_lowpass(blur, torch.cat((optical, f), 1), valid).chunk(2, 1)
    calibrated = optical - lo + lf
    opt_delta = zo - z
    unique, gap = partial_scores(o, s, f, valid, blur)
    causal = feature_unique(do, ds, valid, blur)
    protection = torch.maximum(structure_strength(s, valid, blur), strong_points(s, valid).float())
    rows, cohorts = {}, []
    valid_count = int(valid.sum())
    for area in areas:
        masks, protected, count = region_masks(
            unique, gap, causal, protection, valid, area, 42 + int(scene) if scene.isdecimal() else 42
        )
        if not masks:
            for dose in doses:
                cohorts.append(
                    (scene, area, dose, "no_eligible_support", valid_count, 0, None, None, None, None, None)
                )
            continue
        iou, precision, recall = overlap(*masks[:2])
        weights = [m * F.avg_pool2d(m.float(), 3, 1, 1) for m in masks]
        feat = [w * opt_delta for w in weights]
        image = [w * (calibrated - f) for w in weights]
        rms_feature = [rms(delta, valid) for delta in feat]
        for dose in doses:
            target = min(dose * rms(z, valid), *rms_feature)
            if target <= EPS:
                cohorts.append(
                    (
                        scene,
                        area,
                        dose,
                        "degenerate_feature_delta",
                        valid_count,
                        count,
                        iou,
                        precision,
                        recall,
                        target,
                        None,
                    )
                )
                continue
            scales = [target / n for n in rms_feature]
            rendered = [render(z + scale * d) for scale, d in zip(scales, feat)]
            for arm, y, d, scale in zip(FEATURE_ARMS, rendered, feat, scales):
                rows["equal_feature", area, dose, arm] = (
                    score(quantize(y), opt8, sar8),
                    rms(y - f, valid),
                    rms(y - f, protected),
                    rms(d * scale, valid),
                )
            target_output = min(*(rms(y - f, valid) for y in rendered), *(rms(d, valid) for d in image))
            if target_output <= EPS:
                cohorts.append(
                    (
                        scene,
                        area,
                        dose,
                        "degenerate_output_delta",
                        valid_count,
                        count,
                        iou,
                        precision,
                        recall,
                        target,
                        target_output,
                    )
                )
                continue
            all_matched = {}
            for arm, d, limit in zip((*FEATURE_ARMS, *IMAGE_ARMS), (*feat, *image), (*scales, 1.0, 1.0, 1.0)):
                is_feat = arm in FEATURE_ARMS
                fn = (lambda t: render(z + t * d)) if is_feat else (lambda t: (f + t * d).clamp(0, 1))
                final, factor = bisect_output(fn, f, target_output, valid, limit)
                all_matched[arm] = (final, rms(final - f, valid), rms(d * factor, valid) if is_feat else None)
            tolerance = max(1e-6, target_output * 0.01)
            matched = all(abs(entry[1] - target_output) <= tolerance for entry in all_matched.values())
            if matched:
                for arm, (y, actual, actual_feat) in all_matched.items():
                    rows["equal_output", area, dose, arm] = (
                        score(quantize(y), opt8, sar8),
                        actual,
                        rms(y - f, protected),
                        actual_feat,
                    )
            cohorts.append(
                (
                    scene,
                    area,
                    dose,
                    "matched" if matched else "unmatched_output",
                    valid_count,
                    count,
                    iou,
                    precision,
                    recall,
                    target,
                    target_output,
                )
            )
    return (score(quantize(f), opt8, sar8), 0.0, 0.0, 0.0), rows, cohorts


def paired_cases(base, results):
    for (mode, area, dose), arms in results.items():
        members = FEATURE_ARMS if mode == "equal_feature" else (*FEATURE_ARMS, *IMAGE_ARMS)
        ids = sorted(set.intersection(*(set(arms.get(name, {})) for name in members)))
        if not ids:
            continue
        panel = {"B0": base, **arms}
        for n, key in enumerate(FIELDS):

            def vector(arm):
                return [(*panel[arm][s][0][0], *panel[arm][s][0][1])[n] for s in ids]

            values = {arm: np.asarray(vector(arm), dtype=float) for arm in ("B0", *members)}
            valid = np.isfinite(np.stack(list(values.values()))).all(0)
            comparisons = [("B0", name) for name in members] + [(a, b) for a, b in CONTROLS if a in members]
            for left, right in comparisons:
                stat = paired_stats(values, valid, left, right)
                yield (
                    mode,
                    area,
                    dose,
                    left,
                    right,
                    key,
                    stat["count"],
                    stat["baseline"],
                    stat["candidate"],
                    stat["delta"],
                    stat["relative_pct"],
                    *(stat["ci95"] or (None, None)),
                )
