"""No-training DCR epoch-9 Base/Detail substitutions on the locked development val200."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from confirm_e2_dcr_v32_val800 import DEV, EPOCH, RESULT as HOLDOUT, cohort
from e2_dcr_v32 import Bands, EPS, LaplacianPyramid, nonzero_sqrt, pool
from e2_dcr_v32_full import WINDOWS, window_moments
from e2_dcr_v32_full_evaluation import (ANALYTIC, OUTPUT_POLICY, analytic_predictions, analytic_scores, compose_output,
                                       variance_preserving_base)
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32_full import (ANALYTIC_ROOT, DATA, DATASET, GROUP, MANIFEST, OUTPUT, VAL200, load_parent, model_for,
                                predict, protocol_for, read_calibration, register_results, restore, training_protocol,
                                weights_for)
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE

A, B, C, D, E = "A_DCR", "B_DCR_Base_Signed_Max", "C_Variance_Base_DCR_Detail", "D_Variance_Base_Signed_Max", "E_Polarity_Weighted"
INTERVENTIONS = (A, B, C, D)
CONTRASTS = ((A, B), (A, C), (A, D), (C, D), (B, D), (D, E), (A, E))
RESULT = OUTPUT / "epoch_009" / "val200_base_detail_p0_v1"
COMPARISON = f"{GROUP}-val200-base-detail-p0-v1-epoch009"
REGIONS = ("scene", "optical_dominant", "sar_dominant", "both_active", "negative_correlation", "both_low")
DOMINANCE = 2.
ENERGY_FIELDS = ("domain", "scale", "region", "support", "rms_fused", "rms_optical", "rms_sar", "eta_optical", "eta_sar")


def interventions(pyramid, predicted, source, masks):
    base = variance_preserving_base(*source.base.split(1, dim=1), masks[2])
    detail = []
    for residual in (source.r1, source.r0):
        optical, sar = residual.split(1, dim=1)
        detail.append(torch.where(optical.abs() >= sar.abs(), optical, sar))
    return {A: predicted, B: Bands(predicted.base, *detail), C: Bands(base, predicted.r1, predicted.r0),
            D: Bands(base, *detail)}


def source_regions(source, mask, scale, tau):
    optical, sar = source.split(1, dim=1)
    width = WINDOWS[scale]
    _, (_, oo, ss), (_, _, os), eligible = window_moments(torch.cat((optical, source), dim=1), mask, width, centered=False)
    ao, ass = nonzero_sqrt(oo), nonzero_sqrt(ss)
    active_o, active_s = ao >= tau, ass >= tau
    both = active_o & active_s
    rho = os / (ao * ass).clamp_min(1e-12)
    flags = (active_o & (ao >= DOMINANCE * ass), active_s & (ass >= DOMINANCE * ao),
             both, both & (rho < 0.), ~active_o & ~active_s)
    regions = torch.stack([(flag & eligible).flatten() for flag in flags]).float()
    local_source = torch.stack((oo.flatten(), ss.flatten()), dim=1)
    return regions, local_source, pool(mask.float(), width)


def rms_rows(fused, source, mask, scale, context):
    safe = torch.where(mask, torch.cat((fused, source), dim=1), 0.).square()
    support = mask.sum()
    scene = nonzero_sqrt(safe.sum(dim=(0, 2, 3)) / support.clamp_min(1))
    regions, local_source, coverage = context
    width = WINDOWS[scale]
    local_fused = pool(safe[:, :1], width) / coverage.clamp_min(EPS)
    powers = torch.cat((local_fused.flatten()[:, None], local_source), dim=1)
    counts = regions.sum(dim=1)
    windows = nonzero_sqrt((regions @ powers) / counts[:, None].clamp_min(1.))
    rms = torch.cat((scene[None], windows))
    ratio = rms[:, :1] / (rms[:, 1:] + EPS)
    sizes = torch.cat((support[None], counts)).int().tolist()
    values = torch.cat((rms, ratio), dim=1).tolist()
    return [(region, count, *(value if count else [None] * 5))
            for region, count, value in zip(REGIONS, sizes, values)]


def energy_rows(pyramid, injected, scored_image, source, masks, contexts):
    # Reanalyse the same quantized, optical-fallback image used for scoring.
    effective, _ = pyramid.decompose(scored_image, masks[0])
    for domain, bands in (("injected", injected), ("output_u8_reanalysed", effective)):
        for index, (fused, inputs, mask, context) in enumerate(
                zip((bands.r1, bands.r0), (source.r1, source.r0), (masks[1], masks[0]), contexts), 1):
            for row in rms_rows(fused, inputs, mask, index, context):
                yield domain, f"R{2 - index}", *row


def write_energy_summary(work, per_arm):
    fields = ("rms_fused", "eta_optical", "eta_sar")
    by_region = defaultdict(dict)
    for arm, rows in per_arm.items():
        for scene, domain, scale, region, _, rms, _, _, eo, es in rows:
            by_region[domain, scale, region].setdefault(arm, {})[scene] = (rms, eo, es)
    out = []
    for (domain, scale, region), arms in by_region.items():
        ids = tuple(arms[A])
        for col, metric in enumerate(fields):
            values = {arm: np.asarray([arms[arm][scene][col] for scene in ids], dtype=np.float64)
                      for arm in INTERVENTIONS}
            common = np.isfinite(np.stack(list(values.values()))).all(axis=0)
            for control, candidate in CONTRASTS[:5]:
                stats = paired_stats(values, common, control, candidate)
                out.append((domain, scale, region, metric, control, candidate, stats["count"], stats["baseline"],
                            stats["candidate"], stats["delta"], *(stats["ci95"] or (None, None))))
    write_csv(work / "detail_energy_paired.csv", ("domain", "scale", "region", "metric", "control", "candidate",
              "common_count", "control_mean", "candidate_mean", "candidate_minus_control", "ci_low", "ci_high"), out)


def locked_inputs(device):
    _, ids = cohort()
    dev, holdout = read_json(DEV), read_json(HOLDOUT / "run_metadata.json")
    parent, parent_record = load_parent()
    data = protocol_for(parent_record)
    protocol, calibration = training_protocol(data), read_calibration(data)
    if (dev["epoch"], dev["scene_ids"], dev["protocol"], dev["split_manifest_sha256"], dev["metric_profile"],
            dev["output_policy"]) != (EPOCH, ids, protocol, sha256_file(VAL200), DEFAULT_PROFILE, OUTPUT_POLICY):
        raise ValueError("Development archive does not match the frozen epoch-9 evaluation")
    frozen = {name: {key: row[key] for key in ("checkpoint", "checkpoint_sha256")}
              for name, row in dev["checkpoint_records"].items()}
    if frozen.keys() != holdout["checkpoint_records"].keys() or any(
            any(holdout["checkpoint_records"][name][key] != value for key, value in record.items())
            for name, record in frozen.items()):
        raise ValueError("Development and independent confirmation checkpoint identities differ")
    model = model_for("DCR-J", parent, device).eval()
    _, checkpoint = restore(model, "DCR-J", EPOCH, protocol, weights_for("DCR-J", calibration), device)
    if any(checkpoint[key] != value for key, value in frozen["DCR-J"].items()):
        raise ValueError("DCR-J checkpoint differs from the archived evaluation")
    for name, expected in dev["analytic_sha256"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"Archived analytical evidence changed: {name}")
    references = analytic_scores(ANALYTIC_ROOT, protocol, ids)
    paths = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    return ids, [paths[scene] for scene in ids], model, protocol, calibration["taus"], frozen, references


@torch.inference_mode()
def evaluate(pairs, model, taus, device, work):
    pyramid = LaplacianPyramid().to(device)
    results, energies = ({arm: [] for arm in INTERVENTIONS} for _ in range(2))
    for index, pair in enumerate(pairs, 1):
        scene = pair[0].stem
        _, sar_u8, ycc, (optical, sar) = source_pair(pair, device)
        valid = sar > DATASET["invalid_threshold"]
        raw, prediction = predict(model, optical, sar, valid)
        sources, masks = pyramid.decompose(torch.cat((optical, sar), dim=1), valid)
        substitutions = interventions(pyramid, prediction, sources, masks)
        contexts = [source_regions(x, mask, scale, taus[scale])
                    for scale, (x, mask) in enumerate(zip((sources.r1, sources.r0), (masks[1], masks[0])), 1)]
        for arm, injected in substitutions.items():
            _, output_raw = pyramid.reconstruct(injected, masks)
            gray = quantize(compose_output(output_raw, optical, valid))
            if work is None:
                if arm == A and not np.array_equal(gray, quantize(compose_output(raw, optical, valid))):
                    raise ValueError("A differs from the frozen DCR forward path")
                if arm == D and not np.array_equal(gray, quantize(analytic_predictions(pyramid, optical, sar, valid, taus)[0])):
                    raise ValueError("D differs from the archived Signed Max construction")
            elif not cv2.imwrite(str(work / arm / "gray" / f"{scene}.png"), gray):
                raise OSError(f"Failed to write {arm}/{scene}.png")
            results[arm].append(score(gray, ycc[..., 0], sar_u8))
            scored = torch.as_tensor(gray, device=device)[None, None].float() / 255.
            energies[arm].extend((scene, *row) for row in energy_rows(pyramid, injected, scored, sources, masks, contexts))
        if index == 1 or index % 50 == 0 or index == len(pairs):
            print(f"Base/Detail diagnostic {index}/{len(pairs)}", flush=True)
    return results, energies


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Evaluate one scene without publishing outputs")
    args = parser.parse_args()
    if RESULT.exists() and not args.smoke:
        record = read_json(RESULT / "run_metadata.json")
        if record["group"] != COMPARISON or record["split_manifest_sha256"] != sha256_file(VAL200):
            raise ValueError("Existing result uses a different comparison group or split")
        for name, expected in record["artifact_sha256"].items():
            if sha256_file(RESULT / name) != expected:
                raise ValueError(f"Changed diagnostic artifact: {name}")
        register_results(RESULT, record)
        return
    device = cuda_device(args.device)
    ids, pairs, model, protocol, taus, frozen, references = locked_inputs(device)
    if args.smoke:
        results, energies = evaluate(pairs[:1], model, taus, device, None)
        print(f"Smoke {ids[0]}: four reconstructions, {len(results[A][0][0])} fusion metrics, "
              f"{len(results[A][0][1])} source metrics and {len(energies[A])} energy rows per arm.")
        return
    work = pending(RESULT)
    for name in INTERVENTIONS:
        (work / name / "gray").mkdir(parents=True)
    (work / E).mkdir()
    results, energies = evaluate(pairs, model, taus, device, work)
    results[E] = references[ANALYTIC[1]]
    metrics = summarize(work, ids, results, CONTRASTS, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    for name, rows in energies.items():
        write_csv(work / name / "detail_energy_per_scene.csv", ("image", *ENERGY_FIELDS), rows)
    write_energy_summary(work, energies)
    record = dict(group=COMPARISON, epoch=EPOCH, protocol=protocol, scene_ids=ids, metrics=metrics,
                  checkpoint_records={name: frozen["DCR-J"] for name in (A, B, C)}, frozen_checkpoints=frozen,
                  split_manifest=VAL200.as_posix(), split_manifest_sha256=sha256_file(VAL200),
                  metric_profile=DEFAULT_PROFILE, output_policy=OUTPUT_POLICY, inference_precision="fp32",
                  regional=dict(dominance_ratio=DOMINANCE, activity_thresholds=taus, windows=WINDOWS,
                                negative_correlation_threshold=0., overlapping_groups=True, denominator_epsilon=EPS),
                  reference_sources={path.as_posix(): sha256_file(path) for path in (
                      DEV, HOLDOUT / "run_metadata.json", ANALYTIC_ROOT / "run_metadata.json",
                      ANALYTIC_ROOT / ANALYTIC[1] / "metrics.csv", ANALYTIC_ROOT / ANALYTIC[1] / "diagnostics.csv")},
                  script_sha256=sha256_file(Path(__file__)),
                  artifact_sha256={p.relative_to(work).as_posix(): sha256_file(p)
                                   for p in sorted(work.rglob("*")) if p.is_file()})
    write_json(work / "run_metadata.json", record)
    work.rename(RESULT)
    register_results(RESULT, record)


if __name__ == "__main__":
    main()
