"""Isolate DCR Base mean, standard deviation and normalized spatial pattern on val200."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from diagnose_e2_dcr_v32_base_alpha import LABELS, SCAN, verify_archive, verify_protocol
from diagnose_e2_dcr_v32_base_detail import A, C, RESULT as SUBSTITUTIONS, locked_inputs
from e2_dcr_v32 import Bands, EPS, LaplacianPyramid, nonzero_sqrt
from e2_dcr_v32_full_evaluation import OUTPUT_POLICY, compose_output, read_scores, variance_preserving_base
from rjrf_evaluation import confidence_interval
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_dcr_v32_full import DATASET, GROUP, OUTPUT, VAL200, predict, register_results
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_image, read_json, write_json
from train_direct_fusion import sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE

B0, B1, B2, B3, B4 = "B0_DCR", "B1_Mean", "B2_Std", "B3_Spatial", "B4_Full_Std_Match"
HALF = "Reference_alpha050"
ARMS = (B0, B1, B2, B3, B4, HALF)
ANCHORS = {B0: LABELS[0.], B4: LABELS[1.], HALF: LABELS[.5]}
CONTRASTS = [(B0, arm) for arm in ARMS[1:]] + [(HALF, arm) for arm in (B1, B2, B3, B4)]
RESULT = OUTPUT / "epoch_009" / "val200_base_factors_v1"
COMPARISON = f"{GROUP}-val200-base-factors-v1-epoch009"
SCRIPT = Path(__file__).resolve()


def masked_stats(values, valid):
    count = valid.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
    mean = torch.where(valid, values, 0.).sum(dim=(-2, -1), keepdim=True) / count
    centered = torch.where(valid, values - mean, 0.)
    std = nonzero_sqrt(centered.square().sum(dim=(-2, -1), keepdim=True) / count)
    return mean, centered, std


def factor_bases(original, optical, sar, valid):
    mean, centered, std = masked_stats(original, valid)
    source_mean, _, source_std = masked_stats(torch.cat((optical, sar), dim=1), valid)
    target_mean = source_mean.mean(dim=1, keepdim=True)
    target_std = source_std.mean(dim=1, keepdim=True)
    reference = variance_preserving_base(optical, sar, valid)
    _, reference_centered, reference_std = masked_stats(reference, valid)
    has_original_pattern = std > EPS
    has_target_pattern = reference_std > EPS
    b1 = target_mean + centered
    b2 = torch.where(has_original_pattern, mean + (centered / std.clamp_min(EPS)) * target_std, original)
    b3 = torch.where(has_target_pattern, mean + (reference_centered / reference_std.clamp_min(EPS)) * std, original)
    bases = {B0: original, B1: b1, B2: b2, B3: b3, B4: reference, HALF: torch.lerp(original, reference, .5)}
    return {arm: torch.where(valid, values, 0.) for arm, values in bases.items()}, (
        target_mean, target_std, has_original_pattern, has_target_pattern)


def base_diagnostics(scene, bases, mask, targets):
    target_mean, target_std, active_original, active_target = targets
    mean, centered, std = masked_stats(torch.cat(tuple(bases.values()), dim=1), mask)
    count = mask.sum().item()
    correlation = (centered * centered[:, :1]).sum(dim=(-2, -1), keepdim=True) / max(count, 1)
    correlation = (correlation / (std * std[:, :1]).clamp_min(1e-12)).clamp(-1., 1.)
    stats = torch.cat((mean, std, correlation), dim=0).reshape(3, len(bases)).t().tolist()
    return [(scene, arm, count, target_mean.item() if count else None, target_std.item() if count else None,
             *([mu, sigma, rho if active_original.item() and sigma > EPS else None] if count else [None] * 3),
             bool(count and arm == B2 and not active_original.item()),
             bool(count and arm == B3 and not active_target.item()))
            for arm, (mu, sigma, rho) in zip(bases, stats)]


@torch.inference_mode()
def evaluate(pairs, model, device, *, smoke=False):
    pyramid = LaplacianPyramid().to(device)
    results = {name: [] for name in ARMS if smoke or name not in ANCHORS}
    diagnostics = []
    for i, pair in enumerate(pairs, 1):
        scene = pair[0].stem
        _, sar_u8, ycc, (optical, sar) = source_pair(pair, device)
        valid = sar > DATASET["invalid_threshold"]
        _, prediction = predict(model, optical, sar, valid)
        sources, masks = pyramid.decompose(torch.cat((optical, sar), dim=1), valid)
        bases, targets = factor_bases(prediction.base, *sources.base.split(1, dim=1), masks[2])
        diagnostics.extend(base_diagnostics(scene, bases, masks[2], targets))
        for name in results:
            _, raw = pyramid.reconstruct(Bands(bases[name], prediction.r1, prediction.r0), masks)
            image = quantize(compose_output(raw, optical, valid))
            if smoke and name in (B0, B4):
                original = A if name == B0 else C
                archived = read_image(SUBSTITUTIONS / original / "gray" / f"{scene}.png", cv2.IMREAD_GRAYSCALE)
                if not np.array_equal(image, archived):
                    raise ValueError(f"{name} differs from the archived endpoint")
            results[name].append(score(image, ycc[..., 0], sar_u8))
        if i == 1 or i % 50 == 0 or i == len(pairs):
            print(f"Base factor evaluation {i}/{len(pairs)}", flush=True)
    return results, diagnostics


def joint_residuals(results):
    arrays = {arm: np.asarray([(*row[0], *row[1]) for row in scores], dtype=np.float64)
              for arm, scores in results.items()}
    common = np.isfinite(np.stack(list(arrays.values()))).all(axis=0)
    for i, key in enumerate((*METRICS, *PAIR_FIELDS)):
        valid = common[:, i]
        full = arrays[B4][valid, i] - arrays[B0][valid, i]
        singles = sum(arrays[arm][valid, i] - arrays[B0][valid, i] for arm in (B1, B2, B3))
        residual = full - singles
        interval = confidence_interval(residual) if len(residual) else None
        yield (key, len(residual), full.mean() if len(full) else None, singles.mean() if len(singles) else None,
               residual.mean() if len(residual) else None, *(interval or (None, None)))


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true", help="Check one scene without writing results")
    args = parser.parse_args()
    if RESULT.exists() and not args.smoke:
        record = verify_archive(RESULT)
        if record["group"] != COMPARISON or record["split_manifest_sha256"] != sha256_file(VAL200):
            raise ValueError("Unexpected archived comparison protocol")
        if any(sha256_file(Path(name)) != digest for name, digest in record["source_sha256"].items()):
            raise ValueError("A frozen source archive changed")
        register_results(RESULT, record)
        return
    device = cuda_device(args.device)
    ids, pairs, model, protocol, _, frozen, _ = locked_inputs(device)
    checkpoint = frozen["DCR-J"]
    files = tuple(f"{arm}/{name}" for arm in ANCHORS.values() for name in ("metrics.csv", "diagnostics.csv"))
    scan = verify_archive(SCAN, ("paired_comparison.csv", *files))
    verify_protocol(scan, ids, sha256_file(VAL200), protocol, checkpoint)
    archive = read_scores(SCAN, ANCHORS.values(), ids)
    fresh, diagnostics = evaluate(pairs[:1] if args.smoke else pairs, model, device, smoke=args.smoke)
    if args.smoke:
        print(f"Smoke {ids[0]}: {len(fresh)} variants, {len(diagnostics)} Base rows and exact B0/B4 archived outputs.")
        return

    results = {arm: archive[ANCHORS[arm]] if arm in ANCHORS else fresh[arm] for arm in ARMS}
    work = pending(RESULT)
    for arm in ARMS:
        (work / arm).mkdir()
    metrics = summarize(work, ids, results, CONTRASTS, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    write_csv(work / "base_statistics.csv", ("image", "arm", "valid_count", "target_mean", "target_std", "mean",
              "std", "spatial_corr_with_DCR", "flat_DCR_std_fallback", "flat_reference_spatial_fallback"), diagnostics)
    write_csv(work / "joint_nonadditivity.csv", ("metric", "common_count", "full_minus_B0", "sum_single_factor_deltas",
              "joint_residual", "ci_low", "ci_high"), joint_residuals(results))
    sources = [SCAN / name for name in ("run_metadata.json", "paired_comparison.csv", *files)]
    record = dict(group=COMPARISON, epoch=scan["epoch"], protocol=protocol, scene_ids=ids, metrics=metrics,
                  checkpoint_records=dict.fromkeys(ARMS, checkpoint), split_manifest=VAL200.as_posix(),
                  split_manifest_sha256=sha256_file(VAL200), metric_profile=DEFAULT_PROFILE,
                  output_policy=OUTPUT_POLICY, inference_precision="fp32", reused_arms=ANCHORS,
                  numerical_epsilon=EPS, script_sha256=sha256_file(SCRIPT),
                  source_sha256={p.as_posix(): sha256_file(p) for p in sources},
                  artifact_sha256={p.relative_to(work).as_posix(): sha256_file(p)
                                   for p in sorted(work.rglob("*")) if p.is_file()})
    write_json(work / "run_metadata.json", record)
    work.rename(RESULT)
    register_results(RESULT, record)


if __name__ == "__main__":
    main()
