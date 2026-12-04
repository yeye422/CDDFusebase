"""Fit full DCR-V3.2 source activity thresholds and shared loss weights."""

import hashlib
import math
from pathlib import Path
from statistics import mean, median

import torch

from direct_fusion import DirectFusionCDDFuse
from e2_dcr_v32 import ARMS, EPS, LaplacianPyramid
from e2_dcr_v32_calibration import (CALIBRATION_TERMS, CATEGORIES, DATASET, SEED, SOURCES,
                                   MIN_NORM, analytic_references)
from e2_dcr_v32_full import ACTIVITY_QUANTILE, FullDCRLoss, FullDCRV32, WINDOWS, source_activities
from run_dcfd_frozen import quantize
from run_e2_aspr_pilot import summarize
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_mcrl_pilot import loader, pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from train_lwpd import set_seed
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE

MODEL_ROOT = Path("models/e2_dcr_v32_full_state_v1")
OUTPUT = Path("test_result/e2_dcr_v32_full_state_v1")
P0 = OUTPUT / "p0_calibration"
CALIBRATION = MODEL_ROOT / "calibration.json"
BUDGETS = {"L_B": 1., "L_D": 1., "L_sat": .25}
WEIGHT_TERMS = {"lambda_D": "L_D", "lambda_R": "L_sat"}
FULL_SOURCES = (*SOURCES, "e2_dcr_v32_full.py", "e2_dcr_v32_full_calibration.py", "run_e2_dcr_v32.py")


def model_for(arm, parent, device):
    set_seed(SEED)
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    model = FullDCRV32() if arm == "DCR-J" else DirectFusionCDDFuse("lwpd_e2")
    for name in ("encoder", "lwpd"):
        prefix = name + "."
        getattr(model, name).load_state_dict({key.removeprefix(prefix): value
                                             for key, value in parent["model"].items() if key.startswith(prefix)})
    return model.to(device)


def predict(model, optical, sar, valid):
    o, s = (torch.where(valid, x, 0.) for x in (optical, sar))
    return model(o, s, valid) if isinstance(model, FullDCRV32) else (model(o, s), None)


def protocol_for(parent):
    return dict(parent_checkpoint=parent["checkpoint"], parent_checkpoint_sha256=parent["checkpoint_sha256"],
                split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST), seed=SEED,
                dataset_config=DATASET, source_sha256={name: sha256_file(Path(name)) for name in FULL_SOURCES})


def patches(pairs):
    set_seed(SEED)
    return list(loader(pairs, dict(dataset_config=DATASET, batch_size=1)))


@torch.no_grad()
def fit_thresholds(batches, device):
    pyramid = LaplacianPyramid().to(device)
    levels = [[] for _ in WINDOWS]
    for o, s, valid, _ in batches:
        for level, values in enumerate(source_activities(pyramid, o.to(device), s.to(device), valid.to(device).bool())):
            if values.numel():
                levels[level].append(values.cpu())
    if not all(levels):
        raise ValueError("A pyramid scale has no usable source activity in the calibration patches")
    return [max(EPS, torch.quantile(torch.cat(rows), ACTIVITY_QUANTILE).item()) for rows in levels]


def measure(parent, batches, device, taus, *, score_references):
    criterion = FullDCRLoss(taus).to(device)
    models = [model_for(arm, parent, device).eval() for arm in ARMS]
    rows = {name: [] for name in CATEGORIES}
    scores = {name: [] for name in CATEGORIES[:2]}
    for optical, sar, valid, scene in batches:
        digest = hashlib.sha256(torch.stack((optical, sar, valid)).numpy().tobytes()).hexdigest()
        optical, sar, valid = optical.to(device), sar.to(device), valid.to(device).bool()
        with torch.no_grad():
            references = tuple(torch.where(valid, f, optical)
                               for f in analytic_references(optical, sar, valid, criterion.pyramid))
            predictions = tuple(predict(model, optical, sar, valid) for model in models)
        for name, (output, bands) in zip(CATEGORIES, (*((f, None) for f in references), *predictions)):
            output = output.detach().requires_grad_()
            losses, diagnostics = criterion(output, optical, sar, valid, bands, diagnostics=True)
            norms = {}
            for field in CALIBRATION_TERMS:
                grad, = torch.autograd.grad(losses[field], output, retain_graph=field != CALIBRATION_TERMS[-1])
                norms[field] = grad.norm().item()
            values = {key: value.detach().item() for key, value in losses.items()}
            rates = {key: value.item() for key, value in diagnostics.items() if "active" in key or key.endswith("_rate")}
            rows[name].append(dict(scene_id=scene[0], patch_sha256=digest, norms=norms, losses=values, activation=rates))
            if score_references and name in scores:
                scores[name].append(score(quantize(output.detach()), quantize(optical), quantize(sar)))
    return rows, scores


def summarize_calibration(rows):
    ids = [(row["scene_id"], row["patch_sha256"]) for row in rows[CATEGORIES[0]]]
    if not ids or len({scene for scene, _ in ids}) != len(ids) or any(
            [(row["scene_id"], row["patch_sha256"]) for row in rows[category]] != ids for category in CATEGORIES):
        raise ValueError("Calibration categories must share the same unique scene and patch sequence")
    stats = {name: {} for name in CATEGORIES}
    weights, sensitivity = {}, {}
    for weight, term in WEIGHT_TERMS.items():
        medians = []
        for name in CATEGORIES:
            norms = [(row["norms"]["L_B"], row["norms"][term]) for row in rows[name]]
            if any(not math.isfinite(a) or not math.isfinite(b) or min(a, b) < 0. for a, b in norms):
                raise FloatingPointError(f"Invalid gradient norm in {name}/{term}")
            ratios = [a / b for a, b in norms if min(a, b) > MIN_NORM]
            if not ratios:
                raise ValueError(f"No informative gradients for {name}/{term}")
            center = median(ratios)
            stats[name][term] = dict(median_ratio=center, accepted=len(ratios), skipped=len(ids) - len(ratios),
                                    min_ratio=min(ratios), max_ratio=max(ratios))
            medians.append(center)
        robust = math.exp(median([math.log(value) for value in medians]))
        arithmetic = mean(medians)
        budget = BUDGETS[term] / BUDGETS["L_B"]
        weights[weight] = budget * robust
        sensitivity[weight] = dict(log_median_ratio=robust, arithmetic_mean_ratio=arithmetic,
                                   same_budget_arithmetic_weight=budget * arithmetic,
                                   arithmetic_over_robust=arithmetic / robust)
        if not math.isfinite(weights[weight]) or weights[weight] <= 0.:
            raise ValueError(f"Invalid shared weight {weight}")
    return weights, stats, sensitivity


def publish_calibration(parent, protocol, device, samples):
    if CALIBRATION.exists():
        raise FileExistsError(CALIBRATION)
    splits, _ = manifest_pairs(DATA, MANIFEST)
    train = splits["train"]
    if not 2 <= samples <= len(train):
        raise ValueError("Invalid number of calibration scenes")
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED)).tolist()
    batches = patches([train[index] for index in order[:samples]])
    taus = fit_thresholds(batches, device)
    rows, scores = measure(parent, batches, device, taus, score_references=True)
    weights, stats, sensitivity = summarize_calibration(rows)
    ids = [row["scene_id"] for row in rows[CATEGORIES[0]]]
    activation = {name: {key: mean(row["activation"][key] for row in values)
                         for key in values[0]["activation"]} for name, values in rows.items()}
    payload = dict(protocol=protocol, weights=weights, category_stats=stats, activation=activation, scene_ids=ids, rows=rows,
                   budgets=BUDGETS, aggregation="median_of_log_category_medians", sensitivity=sensitivity,
                   taus=taus, activity_quantile=ACTIVITY_QUANTILE, windows=WINDOWS, gradient_domain="raw_output_fp32")
    if P0.exists():
        # Recover if the analysis directory was published before the calibration file.
        if read_json(P0 / "calibration.json") != dict(payload, windows=list(WINDOWS)):
            raise ValueError("Existing P0 archive differs from the new calibration")
    else:
        work = pending(P0)
        for name in scores:
            (work / name).mkdir()
        summarize(work, ids, scores, [(CATEGORIES[0], CATEGORIES[1])], diagnostic_fields=(), source_metrics=PAIR_FIELDS)
        write_json(work / "calibration.json", payload)
        write_json(work / "run_metadata.json", dict(protocol=protocol, scene_ids=ids, metric_profile=DEFAULT_PROFILE,
                   split="train", output_policy="clamp_then_uint8", scope="calibration_patches_only"))
        work.rename(P0)
    CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    temp = pending(CALIBRATION)
    write_json(temp / CALIBRATION.name, payload)
    (temp / CALIBRATION.name).rename(CALIBRATION)
    temp.rmdir()
    print(f"Shared weights: {weights}; activity thresholds: {taus}", flush=True)


def read_calibration(protocol):
    record = read_json(CALIBRATION)
    if record["protocol"] != protocol or sha256_file(CALIBRATION) != sha256_file(P0 / "calibration.json"):
        raise ValueError("Full DCR calibration provenance mismatch")
    weights, stats, sensitivity = summarize_calibration(record["rows"])
    if (record["weights"], record["budgets"], record["category_stats"], record["sensitivity"]) != (
            weights, BUDGETS, stats, sensitivity):
        raise ValueError("Frozen calibration weights do not match the archived gradients")
    return record
