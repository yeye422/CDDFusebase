"""Evaluate final DCR checkpoints and E2/DCR pyramid substitutions without training."""

import argparse
import csv
import os
from pathlib import Path

import torch

from confirm_e2_dcr_v32_val800 import RESULT as HOLDOUT, cohort
from diagnose_e2_dcr_v32_base_alpha import verify_archive
from direct_fusion import DirectFusionCDDFuse
from e2_dcr_v32 import Bands, LaplacianPyramid
from e2_dcr_v32_full_evaluation import MATURE, OUTPUT_POLICY, baseline_coverage, compose_output, read_scores
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import summarize
from run_e2_dcr_v32_full import (ARMS, DATA, DATASET, GROUP, MANIFEST, OUTPUT, VAL200, load_parent, model_for, predict,
                                protocol_for, read_calibration, register_results, restore, training_protocol, weights_for)
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE

EPOCH = 15
SCRIPT = Path(__file__).resolve()
ROOT = OUTPUT / "epoch_015"
DEV = ROOT / "val200_analytic" / "run_metadata.json"
P0 = ROOT / "val800_final_v1"
P1 = ROOT / "val800_e2_dcr_cross_v1"
SCAN = ROOT / "val800_e2_detail_base_scan_v1"
A0, A1, A2, A3 = ("A0_E2_Base_E2_Detail", "A1_DCR_Base_E2_Detail", "A2_E2_Base_DCR_Detail", "A3_DCR_Base_DCR_Detail")
ALPHAS = {.25: "E2_Detail_alpha025", .5: "E2_Detail_alpha050", .75: "E2_Detail_alpha075"}
STRUCTURE = {"CC": .020, "SCD": .050, "MS_SSIM": .010}
FLOORS = {"PSNR": -.2, "MI": -.05, "FMI": -.005, "VIF": -.010, "Qabf": -.005}
NABF_CEILING = .003


def score_files(names):
    return [f"{name}/{file}" for name in names for file in ("metrics.csv", "diagnostics.csv")]


def screening(path, candidates):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = {(row["candidate"], row["metric"]): row for row in csv.DictReader(handle) if row["control"] == A0}
    results = {}
    for arm in candidates:
        checks = {}
        for metric, threshold in {**STRUCTURE, **FLOORS, "SSIM": 0., "Nabf": NABF_CEILING}.items():
            row = rows[arm, metric]
            delta, lo, hi = (float(row[key]) if row[key] else None
                             for key in ("candidate_minus_control", "ci_low", "ci_high"))
            if metric in STRUCTURE:
                passed = delta is not None and delta >= threshold and lo is not None and lo > 0.
            elif metric == "SSIM":
                passed = hi is not None and hi >= 0.
            elif metric == "Nabf":
                passed = delta is not None and delta <= threshold
            else:
                passed = delta is not None and delta >= threshold
            checks[metric] = dict(mean_delta=delta, ci95=[lo, hi], threshold=threshold, common_count=int(row["common_count"]),
                                  passed=passed)
        results[arm] = dict(passed=all(check["passed"] for check in checks.values()), checks=checks)
    return results


def verify_protocol(record, ids, manifest_hash, protocol, checkpoint):
    if (record["epoch"], record["scene_ids"], record["split_manifest_sha256"], record["protocol"],
            record["metric_profile"], record["output_policy"], record["inference_precision"]) != (
            EPOCH, ids, manifest_hash, protocol, DEFAULT_PROFILE, OUTPUT_POLICY, "fp32"):
        raise ValueError("Unexpected archived cohort or evaluation protocol")
    if not any(all(value[key] == checkpoint[key] for key in ("checkpoint", "checkpoint_sha256"))
               for value in record["checkpoint_records"].values()):
        raise ValueError("The frozen epoch-15 DCR checkpoint does not match the archive")


def read_inputs(device, *, direct_e2):
    manifest, development = cohort()
    ids = manifest["splits"]["val"]
    manifest_file = HOLDOUT / "split_manifest.json"
    if read_json(manifest_file) != manifest:
        raise ValueError("Expected the original val800 holdout in parent order")
    parent, mature = load_parent()
    data = protocol_for(mature)
    protocol, calibration = training_protocol(data), read_calibration(data)
    dev = read_json(DEV)
    verify_protocol(dev, development, sha256_file(VAL200), protocol, dev["checkpoint_records"]["DCR-J"])
    models, checkpoints = {}, {MATURE: mature}
    if direct_e2:
        e2 = model_for("E2-J", parent, device).eval()
        _, record = restore(e2, "E2-J", EPOCH, protocol, weights_for("E2-J", calibration), device)
        models["E2-J"], checkpoints["E2-J"] = e2, {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
    model = model_for("DCR-J", parent, device).eval()
    _, record = restore(model, "DCR-J", EPOCH, protocol, weights_for("DCR-J", calibration), device)
    models["DCR-J"], checkpoints["DCR-J"] = model, {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
    for name, info in checkpoints.items():
        if any(dev["checkpoint_records"][name][key] != value for key, value in info.items()):
            raise ValueError(f"Checkpoint differs from the archived final val200 evaluation: {name}")
    archive = verify_archive(HOLDOUT, ("split_manifest.json", "fixed_baseline_ms_ssim.json", *score_files((MATURE,))))
    if (archive["scene_ids"], archive["split_manifest_sha256"], archive["protocol"], archive["metric_profile"],
            archive["output_policy"], archive["inference_precision"], archive["checkpoint_records"][MATURE]) != (
            ids, sha256_file(manifest_file), protocol, DEFAULT_PROFILE, OUTPUT_POLICY, "fp32", mature):
        raise ValueError("Mature E2 archive differs from the locked val800 protocol")
    e2_mature = DirectFusionCDDFuse("lwpd_e2")
    e2_mature.load_state_dict(parent["model"], strict=True)
    models[MATURE] = e2_mature.to(device).eval()
    all_pairs = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    return ids, [all_pairs[scene] for scene in ids], models, checkpoints, protocol


def composite_bands(e2, dcr, scan):
    if scan:
        return {name: Bands(torch.lerp(e2.base, dcr.base, alpha), e2.r1, e2.r0) for alpha, name in ALPHAS.items()}
    return {A1: Bands(dcr.base, e2.r1, e2.r0), A2: Bands(e2.base, dcr.r1, dcr.r0)}


@torch.inference_mode()
def score_models(pairs, models, device, *, scan=False, smoke=False):
    pyramid = LaplacianPyramid().to(device)
    direct = {} if scan or "E2-J" not in models else {key: [] for key in ARMS}
    mixtures = {name: [] for name in (tuple(ALPHAS.values()) if scan else (A1, A2))}
    for index, pair in enumerate(pairs, 1):
        _, sar_u8, ycc, (o, s) = source_pair(pair, device)
        valid = s > DATASET["invalid_threshold"]
        dcr, _ = predict(models["DCR-J"], o, s, valid)
        e2 = models[MATURE](o, s)
        original = {MATURE: e2, "DCR-J": dcr}
        e2_bands, masks = pyramid.decompose(e2, valid)
        dcr_bands, _ = pyramid.decompose(dcr, valid)
        if smoke:
            for raw, bands in ((e2, e2_bands), (dcr, dcr_bands)):
                _, rebuilt = pyramid.reconstruct(bands, masks)
                torch.testing.assert_close(rebuilt, torch.where(valid, raw, 0.), atol=1e-6, rtol=0.)
        if direct:
            original["E2-J"] = predict(models["E2-J"], o, s, valid)[0]
            for name in direct:
                direct[name].append(score(quantize(compose_output(original[name], o, valid)), ycc[..., 0], sar_u8))
        for name, bands in composite_bands(e2_bands, dcr_bands, scan).items():
            _, reconstructed = pyramid.reconstruct(bands, masks)
            mixtures[name].append(score(quantize(compose_output(reconstructed, o, valid)), ycc[..., 0], sar_u8))
        if index == 1 or index % 50 == 0 or index == len(pairs):
            print(f"{'Base interpolation' if scan else 'Final checkpoint and cross-substitution'} {index}/{len(pairs)}", flush=True)
    return direct, mixtures


def publish(directory, ids, results, contrasts, records, protocol, sources, *, gated=()):
    work = pending(directory)
    for name in results:
        (work / name).mkdir()
    metrics = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    fixed = read_json(HOLDOUT / "fixed_baseline_ms_ssim.json")
    write_json(work / "newly_invalid_ms_ssim.json", baseline_coverage(ids, fixed, results))
    if gated:
        screen = screening(work / "paired_comparison.csv", gated)
        next_step = {"A1_passed": "evaluate_e2_anchored_base_residual", "A2_only_passed": "investigate_dcr_detail",
                     "neither_passed": "stop_current_component_combinations"}
        key = "A1_passed" if screen[A1]["passed"] else ("A2_only_passed" if screen[A2]["passed"] else "neither_passed")
        write_json(work / "screening.json", dict(candidates=screen, decision=next_step[key], control=A0,
                   structural_rule="mean reaches floor and CI lower > 0", ssim_rule="CI upper >= 0"))
    manifest = HOLDOUT / "split_manifest.json"
    record = dict(group=f"{GROUP}-{directory.name}-epoch015", epoch=EPOCH, protocol=protocol, scene_ids=ids,
                  metrics=metrics, checkpoint_records=records, split_manifest=manifest.as_posix(),
                  split_manifest_sha256=sha256_file(manifest), metric_profile=DEFAULT_PROFILE, output_policy=OUTPUT_POLICY,
                  inference_precision="fp32", script_sha256=sha256_file(SCRIPT),
                  hybrid_checkpoints={name: {"E2": records[A0], "DCR": records[name]}
                                      for name in results if name in (A1, A2, *ALPHAS.values())},
                  source_sha256={p.as_posix(): sha256_file(p) for p in sources},
                  artifact_sha256={p.relative_to(work).as_posix(): sha256_file(p)
                                   for p in sorted(work.rglob("*")) if p.is_file()})
    write_json(work / "run_metadata.json", record)
    work.rename(directory)
    register_results(directory, record)


def register_existing(directory):
    record = verify_archive(directory)
    if (record["group"] != f"{GROUP}-{directory.name}-epoch015"
            or record["split_manifest_sha256"] != sha256_file(HOLDOUT / "split_manifest.json")
            or any(sha256_file(Path(name)) != expected for name, expected in record["source_sha256"].items())):
        raise ValueError(f"Existing report has different provenance: {directory}")
    register_results(directory, record)


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="diagnose", choices=("diagnose", "scan"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    scan = args.stage == "scan"
    if not args.smoke:
        if scan and not P1.exists():
            parser.error("Run diagnose before the Base interpolation scan")
        if scan and SCAN.exists():
            register_existing(SCAN)
            return
        if not scan and P0.exists() and P1.exists():
            register_existing(P0)
            register_existing(P1)
            return
    need_p0 = not scan and (args.smoke or not P0.exists())
    device = cuda_device(args.device)
    ids, pairs, models, checkpoints, protocol = read_inputs(device, direct_e2=need_p0)
    if args.smoke:
        direct, hybrids = score_models(pairs[:1], models, device, scan=scan, smoke=True)
        print(f"Smoke {ids[0]}: {len(direct)} final checkpoint outputs, {len(hybrids)} reconstructed outputs; endpoint identities verified.")
        return
    manifest = HOLDOUT / "split_manifest.json"
    if scan:
        members = (A0, A1)
        archive = verify_archive(P1, ("paired_comparison.csv", "screening.json", *score_files(members)))
        verify_protocol(archive, ids, sha256_file(manifest), protocol, checkpoints["DCR-J"])
        if archive["checkpoint_records"][A1] != checkpoints["DCR-J"] or archive["checkpoint_records"][A0] != checkpoints[MATURE]:
            raise ValueError("Cross-substitution endpoints differ from the frozen checkpoints")
        _, intermediate = score_models(pairs, models, device, scan=True)
        existing = read_scores(P1, members, ids)
        results = {A0: existing[A0], **intermediate, A1: existing[A1]}
        records = {A0: checkpoints[MATURE], **dict.fromkeys((*ALPHAS.values(), A1), checkpoints["DCR-J"])}
        publish(SCAN, ids, results, [(A0, key) for key in results if key != A0], records, protocol,
                (P1 / "run_metadata.json", *(P1 / f for f in score_files(members))))
        return

    direct, hybrids = score_models(pairs, models, device)
    if need_p0:
        mature = read_scores(HOLDOUT, (MATURE,), ids)[MATURE]
        publish(P0, ids, {MATURE: mature, **direct}, [(MATURE, arm) for arm in ARMS] + [ARMS], checkpoints, protocol,
                (DEV, HOLDOUT / "run_metadata.json", HOLDOUT / "fixed_baseline_ms_ssim.json",
                 *(HOLDOUT / f for f in score_files((MATURE,)))))
    else:
        register_existing(P0)
    archive = verify_archive(P0, score_files((MATURE, "DCR-J")))
    verify_protocol(archive, ids, sha256_file(manifest), protocol, checkpoints["DCR-J"])
    if archive["checkpoint_records"]["DCR-J"] != checkpoints["DCR-J"] or archive["checkpoint_records"][MATURE] != checkpoints[MATURE]:
        raise ValueError("Final-checkpoint endpoints differ from the frozen checkpoints")
    if P1.exists():
        register_existing(P1)
        return
    endpoints = read_scores(P0, (MATURE, "DCR-J"), ids)
    results = {A0: endpoints[MATURE], **hybrids, A3: endpoints["DCR-J"]}
    records = {A0: checkpoints[MATURE], **dict.fromkeys((A1, A2, A3), checkpoints["DCR-J"])}
    publish(P1, ids, results, [(A0, A1), (A0, A2), (A0, A3), (A1, A3), (A2, A3)], records, protocol,
            (P0 / "run_metadata.json", *(P0 / f for f in score_files((MATURE, "DCR-J")))), gated=(A1, A2))


if __name__ == "__main__":
    main()
