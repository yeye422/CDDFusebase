"""Confirm the preselected DCR/E2 epoch-9 pair on the untouched QXS val800."""

import argparse
import os
from pathlib import Path

import torch

from e2_dcr_v32_full import FullDCRLoss
from e2_dcr_v32_full_evaluation import (MATURE, OUTPUT_POLICY, V2_H, baseline_coverage, compose_output,
                                       load_reference_models, ms_finite)
from run_e2_dcr_v32_full import (ARMS, DATA, DATASET, GROUP, MANIFEST, OUTPUT, VAL200, load_parent,
                                model_for, predict, protocol_for, read_calibration, register_results, restore,
                                training_protocol, weights_for)
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import digest_splits, manifest_pairs, validate_manifest_splits
from utils.fusion_metrics import DEFAULT_PROFILE

EPOCH = 9
RESULT = OUTPUT / "epoch_009" / "val800_holdout"
COMPARISON = f"{GROUP}-val800-heldout-epoch009"
DEV = OUTPUT / "epoch_009" / "val200_analytic" / "run_metadata.json"
CONTRASTS = [(ARMS[0], ARMS[1]), *((base, arm) for base in (MATURE, V2_H) for arm in ARMS)]


def cohort():
    parent, development = read_json(MANIFEST), read_json(VAL200)
    validate_manifest_splits(parent)
    validate_manifest_splits(development)
    parent_hash, development_hash = sha256_file(MANIFEST), sha256_file(VAL200)
    seen = development["splits"]["val"]
    source = parent["splits"]["val"]
    if (development["parent_manifest_sha256"] != parent_hash or len(source) != 1000 or len(seen) != 200
            or not set(seen).issubset(source)):
        raise ValueError("The development split must contain 200 distinct scenes from the original val1000")
    excluded = set(seen)
    retained = {"train": [], "val": [scene for scene in source if scene not in excluded], "test": []}
    if len(retained["val"]) != 800:
        raise ValueError("Expected exactly 800 untouched validation scenes")
    record = {key: parent[key] for key in ("dataset", "optical_dir", "sar_dir")}
    record.update(splits=retained, splits_sha256=digest_splits(retained), parent_manifest=MANIFEST.as_posix(),
                  parent_manifest_sha256=parent_hash, excluded_manifest=VAL200.as_posix(),
                  excluded_manifest_sha256=development_hash, selection="parent_val_minus_development_in_parent_order")
    return record, seen


def load_models(parent, parent_record, protocol, calibration, device):
    models, checkpoints = load_reference_models(parent, parent_record, device)
    for arm in ARMS:
        model = model_for(arm, parent, device).eval()
        _, record = restore(model, arm, EPOCH, protocol, weights_for(arm, calibration), device)
        models[arm] = model
        checkpoints[arm] = {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
    return models, checkpoints


@torch.inference_mode()
def evaluate(pairs, models, criterion, device):
    results = {name: [] for name in (*ARMS, MATURE, V2_H)}
    diagnostics = {arm: [] for arm in ARMS}
    for index, pair in enumerate(pairs, 1):
        _, sar_u8, ycc, (optical, sar) = source_pair(pair, device)
        valid = sar > DATASET["invalid_threshold"]
        for arm, model in models.items():
            if arm in ARMS:
                raw, bands = predict(model, optical, sar, valid)
                losses, stats = criterion(raw, optical, sar, valid, bands, diagnostics=True)
                diagnostics[arm].append({key: value.item() for key, value in {**losses, **stats}.items()})
            else:
                raw = model(optical, sar)
            fused = quantize(compose_output(raw, optical, valid))
            results[arm].append(score(fused, ycc[..., 0], sar_u8))
        if index == 1 or index % 50 == 0 or index == len(pairs):
            print(f"Independent validation {index}/{len(pairs)}", flush=True)
    return results, diagnostics


def register_existing():
    meta = read_json(RESULT / "run_metadata.json")
    manifest, _ = cohort()
    if (meta["group"] != COMPARISON or meta["scene_ids"] != manifest["splits"]["val"]
            or read_json(RESULT / "split_manifest.json") != manifest):
        raise ValueError("Existing confirmation uses another protocol")
    for name, expected in meta["artifact_sha256"].items():
        if sha256_file(RESULT / name) != expected:
            raise ValueError(f"Confirmation artifact hash mismatch: {name}")
    register_results(RESULT, meta)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Evaluate one held-out scene without writing results")
    args = parser.parse_args()
    if RESULT.exists() and not args.smoke:
        register_existing()
        return
    manifest, seen = cohort()
    device = cuda_device(args.device)
    parent, parent_record = load_parent()
    data = protocol_for(parent_record)
    calibration = read_calibration(data)
    protocol = training_protocol(data)
    models, checkpoints = load_models(parent, parent_record, protocol, calibration, device)
    dev = read_json(DEV)
    if (dev["epoch"], dev["scene_ids"], dev["protocol"], dev["metric_profile"], dev["output_policy"],
            dev["split_manifest_sha256"]) != (
            EPOCH, seen, protocol, DEFAULT_PROFILE, OUTPUT_POLICY, manifest["excluded_manifest_sha256"]):
        raise ValueError("Archived epoch-9 model selection does not match the locked run")
    for arm, record in checkpoints.items():
        if any(dev["checkpoint_records"][arm][key] != value for key, value in record.items()):
            raise ValueError(f"Checkpoint differs from the archived development selection: {arm}")
    all_pairs = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    ids = manifest["splits"]["val"]
    pairs = [all_pairs[scene] for scene in ids]
    results, stats = evaluate(pairs[:1] if args.smoke else pairs, models,
                              FullDCRLoss(calibration["taus"]).to(device), device)
    if args.smoke:
        print(f"Smoke scene {ids[0]}: {[(name, len(rows[0][0]), len(rows[0][1])) for name, rows in results.items()]}")
        return
    work = pending(RESULT)
    for arm in results:
        (work / arm).mkdir()
    metrics = summarize(work, ids, results, CONTRASTS, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    for name, rows in stats.items():
        fields = tuple(rows[0])
        write_csv(work / name / "loss_diagnostics.csv", ("image", *fields),
                  ((scene, *(row[key] for key in fields)) for scene, row in zip(ids, rows)))
    fixed = {name: [scene for scene, keep in zip(ids, flags) if keep]
             for name, flags in ms_finite(results[MATURE]).items()}
    write_json(work / "fixed_baseline_ms_ssim.json", fixed)
    write_json(work / "newly_invalid_ms_ssim.json", baseline_coverage(ids, fixed, results))
    write_json(work / "split_manifest.json", manifest)
    metadata = dict(group=COMPARISON, epoch=EPOCH, protocol=protocol, scene_ids=ids, metrics=metrics,
                    checkpoint_records=checkpoints, split_manifest=(RESULT / "split_manifest.json").as_posix(),
                    split_manifest_sha256=sha256_file(work / "split_manifest.json"), metric_profile=DEFAULT_PROFILE,
                    output_policy=OUTPUT_POLICY, inference_precision="fp32", development_record=DEV.as_posix(),
                    development_record_sha256=sha256_file(DEV),
                    source_sha256={name: sha256_file(Path(name)) for name in (
                        Path(__file__).name, "e2_dcr_v32_full_evaluation.py", "utils/fusion_metrics.py",
                        "utils/reference_metrics.py", "utils/Evaluator.py")},
                    artifact_sha256={p.relative_to(work).as_posix(): sha256_file(p)
                                     for p in sorted(work.rglob("*")) if p.is_file()})
    write_json(work / "run_metadata.json", metadata)
    work.rename(RESULT)
    register_results(RESULT, metadata)


if __name__ == "__main__":
    main()
