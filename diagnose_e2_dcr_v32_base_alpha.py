"""Scan fixed DCR Base corrections, then confirm one frozen strength on val800."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from confirm_e2_dcr_v32_val800 import EPOCH, RESULT as HOLDOUT, cohort
from diagnose_e2_dcr_v32_base_detail import A, C, RESULT as SUBSTITUTIONS, locked_inputs
from e2_dcr_v32 import Bands, LaplacianPyramid
from e2_dcr_v32_full_evaluation import (MATURE, OUTPUT_POLICY, V2_H, baseline_coverage, compose_output,
                                       ms_finite, read_scores, variance_preserving_base)
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import summarize
from run_e2_dcr_v32_full import DATA, DATASET, GROUP, MANIFEST, OUTPUT, VAL200, predict, register_results
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_image, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE

LEVELS = (0., .25, .5, .75, 1.)
LABELS = {alpha: f"A{index}_alpha{round(alpha * 100):03d}" for index, alpha in enumerate(LEVELS)}
BASELINE = LABELS[0.]
ROOT = OUTPUT / "epoch_009"
SCAN = ROOT / "val200_base_alpha_v1"
CHOICE = ROOT / "base_alpha_choice_v1"
CONFIRM = ROOT / "val800_base_alpha_v1"
SCRIPT = Path(__file__).resolve()


def verify_archive(directory, names=None):
    meta = read_json(directory / "run_metadata.json")
    hashes = meta["artifact_sha256"]
    for name in hashes if names is None else names:
        if sha256_file(directory / name) != hashes[name]:
            raise ValueError(f"Archived artifact hash mismatch: {directory / name}")
    return meta


def verify_protocol(record, ids, manifest_hash, protocol, checkpoint):
    if (record["epoch"], record["scene_ids"], record["split_manifest_sha256"], record["protocol"],
            record["metric_profile"], record["output_policy"], record["inference_precision"]) != (
            EPOCH, ids, manifest_hash, protocol, DEFAULT_PROFILE, OUTPUT_POLICY, "fp32"):
        raise ValueError("Unexpected archived cohort or evaluation protocol")
    checkpoint_records = record["checkpoint_records"]
    if not any(all(value[key] == checkpoint[key] for key in ("checkpoint", "checkpoint_sha256"))
               for value in checkpoint_records.values()):
        raise ValueError("The frozen DCR checkpoint does not match the archive")


def corrected_images(pyramid, predicted, optical, sar, valid, levels):
    source, masks = pyramid.decompose(torch.cat((optical, sar), dim=1), valid)
    vp = variance_preserving_base(*source.base.split(1, dim=1), masks[2])
    images = {}
    for alpha in levels:
        base = torch.lerp(predicted.base, vp, alpha)
        _, raw = pyramid.reconstruct(Bands(base, predicted.r1, predicted.r0), masks)
        images[alpha] = quantize(compose_output(raw, optical, valid))
    return images


@torch.inference_mode()
def evaluate(model, pairs, levels, device, *, smoke=False):
    pyramid = LaplacianPyramid().to(device)
    results = {LABELS[alpha]: [] for alpha in levels}
    for index, pair in enumerate(pairs, 1):
        _, sar_u8, ycc, (optical, sar) = source_pair(pair, device)
        valid = sar > DATASET["invalid_threshold"]
        _, prediction = predict(model, optical, sar, valid)
        images = corrected_images(pyramid, prediction, optical, sar, valid, levels)
        if smoke:
            for alpha, original in ((0., A), (1., C)):
                archived = SUBSTITUTIONS / original / "gray" / f"{pair[0].stem}.png"
                if alpha in images and not np.array_equal(images[alpha], read_image(archived, cv2.IMREAD_GRAYSCALE)):
                    raise ValueError(f"Alpha {alpha:g} differs from the archived reconstruction")
        for alpha, image in images.items():
            results[LABELS[alpha]].append(score(image, ycc[..., 0], sar_u8))
        if index == 1 or index % 50 == 0 or index == len(pairs):
            print(f"Base alpha evaluation {index}/{len(pairs)}", flush=True)
    return results


def write_results(directory, ids, results, contrasts, records, protocol, manifest, sources, *, alpha=None, fixed=None):
    work = pending(directory)
    for arm in results:
        (work / arm).mkdir()
    metrics = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    if alpha is not None:
        write_json(work / "fixed_baseline_ms_ssim.json", fixed)
        write_json(work / "newly_invalid_ms_ssim.json", baseline_coverage(ids, fixed, results))
    record = dict(group=f"{GROUP}-{directory.name}-epoch009", epoch=EPOCH, protocol=protocol,
                  scene_ids=ids, metrics=metrics, checkpoint_records=records,
                  split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest),
                  metric_profile=DEFAULT_PROFILE, output_policy=OUTPUT_POLICY, inference_precision="fp32",
                  alpha_by_arm={arm: level for level, arm in LABELS.items() if arm in results},
                  frozen_confirmation_alpha=alpha, script_sha256=sha256_file(SCRIPT),
                  source_sha256={p.as_posix(): sha256_file(p) for p in sources},
                  artifact_sha256={p.relative_to(work).as_posix(): sha256_file(p)
                                   for p in sorted(work.rglob("*")) if p.is_file()})
    write_json(work / "run_metadata.json", record)
    work.rename(directory)
    register_results(directory, record)


def freeze_alpha(alpha, scan):
    if alpha not in LEVELS[1:]:
        raise ValueError("Choose a nonzero strength evaluated on val200")
    candidate = LABELS[alpha]
    if candidate not in scan["metrics"]:
        raise ValueError("The selected strength is missing from the development report")
    payload = dict(alpha=alpha, arm=candidate, development_report=(SCAN / "run_metadata.json").as_posix(),
                   development_report_sha256=sha256_file(SCAN / "run_metadata.json"),
                   development_paired_sha256=sha256_file(SCAN / "paired_comparison.csv"),
                   script_sha256=sha256_file(SCRIPT))
    file = CHOICE / "choice.json"
    if not CHOICE.exists():
        work = pending(CHOICE)
        write_json(work / file.name, payload)
        work.rename(CHOICE)
    if read_json(file) != payload:
        raise ValueError("This val800 experiment already has a frozen choice or its provenance changed")
    return file


def register_existing(directory):
    record = verify_archive(directory)
    if record["group"] != f"{GROUP}-{directory.name}-epoch009":
        raise ValueError("Unexpected comparison group")
    if sha256_file(Path(record["split_manifest"])) != record["split_manifest_sha256"]:
        raise ValueError("Archived split manifest changed")
    if any(sha256_file(Path(path)) != digest for path, digest in record["source_sha256"].items()):
        raise ValueError("An input archive for the completed run changed")
    register_results(directory, record)


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scan", "confirm"))
    parser.add_argument("--alpha", type=float, choices=LEVELS[1:])
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true", help="Check all five strengths on one development scene")
    args = parser.parse_args()
    if args.stage == "scan" and args.alpha is not None:
        parser.error("The scan evaluates all five strengths")
    if args.stage == "confirm" and (args.alpha is None or args.smoke):
        parser.error("Confirm requires the preselected --alpha from val200")
    directory = SCAN if args.stage == "scan" else CONFIRM
    if directory.exists() and not args.smoke:
        if args.stage == "confirm" and read_json(CHOICE / "choice.json")["alpha"] != args.alpha:
            parser.error("This confirmation already has a frozen alpha")
        register_existing(directory)
        return
    scan = verify_archive(SCAN) if args.stage == "confirm" else None
    device = cuda_device(args.device)
    ids, pairs, model, protocol, _, frozen, _ = locked_inputs(device)
    checkpoint = frozen["DCR-J"]
    if args.smoke:
        results = evaluate(model, pairs[:1], LEVELS, device, smoke=True)
        print(f"Smoke {ids[0]}: {len(results)} strengths and exact archived endpoint images.")
        return
    if args.stage == "scan":
        names = (A, C)
        files = tuple(f"{arm}/{name}" for arm in names for name in ("metrics.csv", "diagnostics.csv"))
        archived = verify_archive(SUBSTITUTIONS, ("paired_comparison.csv", *files))
        verify_protocol(archived, ids, sha256_file(VAL200), protocol, checkpoint)
        endpoints = read_scores(SUBSTITUTIONS, names, ids)
        middle = evaluate(model, pairs, LEVELS[1:-1], device)
        results = {BASELINE: endpoints[A], **middle, LABELS[1.]: endpoints[C]}
        contrasts = [(BASELINE, name) for name in results if name != BASELINE]
        write_results(SCAN, ids, results, contrasts, dict.fromkeys(results, checkpoint), protocol, VAL200,
                      (SUBSTITUTIONS / "run_metadata.json", *(SUBSTITUTIONS / f for f in files)))
        return

    verify_protocol(scan, ids, sha256_file(VAL200), protocol, checkpoint)
    manifest, _ = cohort()
    holdout_ids = manifest["splits"]["val"]
    manifest_file = HOLDOUT / "split_manifest.json"
    if read_json(manifest_file) != manifest:
        raise ValueError("Archived val800 split differs from the original confirmation cohort")
    controls = ("DCR-J", "E2-J", MATURE, V2_H)
    files = tuple(f"{arm}/{name}" for arm in controls for name in ("metrics.csv", "diagnostics.csv"))
    holdout = verify_archive(HOLDOUT, ("split_manifest.json", "fixed_baseline_ms_ssim.json", *files))
    verify_protocol(holdout, holdout_ids, sha256_file(manifest_file), protocol, checkpoint)
    archived = read_scores(HOLDOUT, controls, holdout_ids)
    fixed = read_json(HOLDOUT / "fixed_baseline_ms_ssim.json")
    expected_fixed = {field: [scene for scene, keep in zip(holdout_ids, flags) if keep]
                      for field, flags in ms_finite(archived[MATURE]).items()}
    if fixed != expected_fixed:
        raise ValueError("Archived mature-reference MS-SSIM support differs")
    lock = freeze_alpha(args.alpha, scan)
    all_pairs = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    results = {BASELINE: archived["DCR-J"], **{arm: archived[arm] for arm in controls[1:]}}
    results.update(evaluate(model, [all_pairs[scene] for scene in holdout_ids], (args.alpha,), device))
    candidate = LABELS[args.alpha]
    records = {BASELINE: checkpoint, candidate: checkpoint,
               **{arm: holdout["checkpoint_records"][arm] for arm in controls[1:]}}
    write_results(CONFIRM, holdout_ids, results, [(arm, candidate) for arm in results if arm != candidate],
                  records, protocol, manifest_file, (lock, SCAN / "run_metadata.json", SCAN / "paired_comparison.csv",
                      HOLDOUT / "run_metadata.json", HOLDOUT / "fixed_baseline_ms_ssim.json", *(HOLDOUT / f for f in files)),
                  alpha=args.alpha, fixed=fixed)


if __name__ == "__main__":
    main()
