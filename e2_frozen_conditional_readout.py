"""Input-only source-state classification and frozen Block1 GDFN control."""

import math

import numpy as np
import torch
from scipy.stats import rankdata

from e2_frozen_decoder_interventions import SITES, decode, residual_scale
from e2_frozen_mechanism_inputs import inputs
from run_dcfd_frozen import quantize
from run_e2_iccr_screen import PAIR_FIELDS, score

FIXED_ALPHA = 0.75
ADAPTIVE_FEATURE = "optical_detail_rms"
ARM_NAMES = ("Baseline", "Fixed075", "Adaptive")


def feature_vector(values):
    features = {
        key: float(values[key])
        for key in ("optical_detail_rms", "sar_detail_rms", "optical_gate_mean", "sar_gate_mean")
    }
    features.update(
        detail_ratio_os=float(values["optical_detail_rms"]) / max(1e-10, float(values["sar_detail_rms"])),
        base_ratio_os=float(values["optical_base_rms"]) / max(1e-10, float(values["sar_base_rms"])),
    )
    for source in ("optical", "sar"):
        for direction in range(1, 4):
            key = f"{source}_gate_{direction}_mean"
            features[key] = float(values[key])
    if not all(math.isfinite(x) for x in features.values()):
        raise FloatingPointError("Non-finite input-state features")
    return features


def fit_rule(x, y):
    distinct = np.unique(x)
    if len(distinct) == 1:
        candidates = [float(distinct[0])]
    else:
        candidates = (distinct[1:] + distinct[:-1]) * 0.5
    candidates = list(candidates)
    best = None
    for orientation in (1, -1):
        for threshold in candidates:
            selected = orientation * (x - threshold) > 0
            score = 0.5 * (selected[y].mean() + (~selected[~y]).mean())
            if best is None or score > best["val32_balanced_accuracy"]:
                best = dict(
                    threshold=float(threshold), orientation=orientation, val32_balanced_accuracy=float(score)
                )
    return best


def fits_from_val32(stats, groups, optical_group):
    ids = [row["scene"] for row in groups]
    if [row["scene"] for row in stats] != ids:
        raise ValueError("Frozen feature and label orders differ")
    classes = np.asarray([row["group"] == optical_group for row in groups], dtype=bool)
    if (len(ids), int(classes.sum())) != (32, 10):
        raise ValueError("Unexpected val32 22/10 source-state development cohort")
    features = [feature_vector(row) for row in stats]
    return {name: fit_rule(np.asarray([row[name] for row in features]), classes) for name in features[0]}


def classify(feature, rule):
    return rule["orientation"] * (feature - rule["threshold"]) > 0.0


def auc(x, y):
    n = int(y.sum())
    m = len(y) - n
    if not (n and m):
        return None
    ranks = rankdata(x)
    return float((ranks[y].sum() - n * (n + 1) / 2) / (n * m))


def classification_rows(features, labels, rules):
    keep = [i for i, y in enumerate(labels) if y is not None]
    truth = np.array([labels[i] for i in keep], dtype=bool)
    for name, rule in rules.items():
        raw = np.array([features[i][name] for i in keep], dtype=float)
        pred = rule["orientation"] * (raw - rule["threshold"]) > 0.0
        sens = float(pred[truth].mean()) if truth.any() else None
        spec = float((~pred[~truth]).mean()) if (~truth).any() else None
        point = auc(rule["orientation"] * raw, truth)
        ci = (None, None)
        if point is not None:
            rng = np.random.default_rng(42)
            a, b = raw[truth], raw[~truth]
            labels_boot = np.array([True] * len(a) + [False] * len(b))
            values = [
                auc(rule["orientation"] * np.r_[rng.choice(a, len(a)), rng.choice(b, len(b))], labels_boot)
                for _ in range(1000)
            ]
            ci = tuple(float(x) for x in np.quantile(values, (0.025, 0.975)))
        yield (
            name,
            len(keep),
            int(truth.sum()),
            rule["orientation"],
            rule["threshold"],
            point,
            *ci,
            float((pred == truth).mean()) if len(keep) else None,
            sens,
            spec,
            None if sens is None or spec is None else 0.5 * (sens + spec),
        )


@torch.inference_mode()
def readout_scene(pair, model, device, rule):
    optical, sar, _, opt8, sar8 = inputs(pair, device)
    encoded, gates = model.encode_pair(optical, sar, return_diagnostics=True)
    keys = ("optical_base", "optical_detail", "sar_base", "sar_detail")
    stats = {name + "_rms": float(value.float().square().mean().sqrt()) for name, value in zip(keys, encoded)}
    for source in ("optical", "sar"):
        gate = gates[f"{source}_gates"].float()
        stats[f"{source}_gate_mean"] = float(gate.mean())
        for i, value in enumerate(gate.unbind(2), 1):
            stats[f"{source}_gate_{i}_mean"] = float(value.mean())
    features = feature_vector(stats)
    alpha = 1.0 if classify(features[ADAPTIVE_FEATURE], rule) else FIXED_ALPHA
    base, detail = model.fuse_features(*encoded)
    original = decode(model.decoder, base, detail)
    with residual_scale(model.decoder, SITES["B1_GDFN"], FIXED_ALPHA):
        fixed = decode(model.decoder, base, detail)
    b0 = score(quantize(original), opt8, sar8)
    smaller = score(quantize(fixed), opt8, sar8)
    source_metrics = dict(zip(PAIR_FIELDS, b0[1]))
    o, s = source_metrics["SSIM_O"], source_metrics["SSIM_S"]
    label = bool(o > s) if math.isfinite(o) and math.isfinite(s) and o != s else None
    return (
        features,
        label,
        alpha,
        {"Baseline": b0, "Fixed075": smaller, "Adaptive": b0 if alpha == 1.0 else smaller},
    )
