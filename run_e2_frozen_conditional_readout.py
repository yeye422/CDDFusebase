"""Frozen GDFN policy validation and R3 confidence sensitivity."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from e2_frozen_conditional_readout import (
    ADAPTIVE_FEATURE,
    ARM_NAMES,
    FIXED_ALPHA,
    classification_rows,
    fits_from_val32,
    readout_scene,
)
from e2_dcr_v32_full_evaluation import baseline_coverage, ms_finite
from e2_frozen_mechanism_inputs import DATA, VAL800, cached_report, lock, model_from, publish
from e2_frozen_r3_confidence import ABSOLUTE, RELATIVE, relation_scene
from rjrf_evaluation import paired_stats
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32_full import register_results
from run_e2_frozen_followup import OPTICAL, ROOT as FOLLOWUP, read_rows
from run_e2_iccr_screen import PAIR_FIELDS
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs

SCRIPT = Path(__file__).resolve()
ROOT = Path("test_result/e2_frozen_mechanisms_v3")
READOUT = ROOT / "readout_val800"
RELATION = ROOT / "relation_confidence_val32"
FREEZE = ROOT / "readout_rule_val32"
DEV = FOLLOWUP / "decoder_val32"
GROUP = "QXS-OPTICAL-BASE-E2-B1-GDFN-READOUT-V1-VAL800"
COMMON_CODE = (
    SCRIPT.name,
    "e2_frozen_mechanism_inputs.py",
    "direct_fusion.py",
    "e2_base_anchor.py",
    "lwpd.py",
    "net.py",
)


def development_rules(record, ids):
    archive = read_json(DEV / "run_metadata.json")
    for field in ("checkpoint_sha256", "split_manifest_sha256", "metric_profile", "output_policy"):
        if archive[field] != record[field]:
            raise ValueError(f"val32 development source changed in {field}")
    if archive["scene_ids"] != ids:
        raise ValueError("Unexpected val32 development scene order")
    files = ("input_statistics.csv", "frozen_groups.csv")
    hashes = {name: sha256_file(DEV / name) for name in files}
    if any(archive["artifact_sha256"][name] != digest for name, digest in hashes.items()):
        raise ValueError("Changed val32 development evidence")
    values, groups = [read_rows(DEV / name) for name in files]
    if [x["scene"] for x in groups] != ids:
        raise ValueError("Unexpected val32 group order")
    rules = fits_from_val32(values, groups, OPTICAL)
    return dict(
        adaptive_feature=ADAPTIVE_FEATURE,
        alpha_predicted_sar=FIXED_ALPHA,
        alpha_predicted_optical=1.0,
        rule_fit="val32 maximum balanced accuracy, ascending midpoint tie-break",
        classifier=rules,
        development_scene_ids=ids,
        checkpoint_sha256=record["checkpoint_sha256"],
        development_sha256={(DEV / name).as_posix(): digest for name, digest in hashes.items()},
        script_sha256=sha256_file(SCRIPT),
        policy_sha256=sha256_file(Path("e2_frozen_conditional_readout.py")),
    )


def freeze_choice(payload):
    file = FREEZE / "rule.json"
    if not FREEZE.exists():
        work = pending(FREEZE)
        write_json(work / file.name, payload)
        work.rename(FREEZE)
    if read_json(file) != payload:
        raise ValueError("The val800 readout policy has already been frozen with different provenance")
    return file


def readout_stage(record, development_ids, device, smoke):
    payload = development_rules(record, development_ids)
    # Persist the full selection and its inputs before any val800 model evaluation.
    frozen_file = None if smoke else freeze_choice(payload)
    ids = read_json(VAL800)["splits"]["val"]
    source = dict(
        record,
        stage="conditional_readout",
        cohort="val800",
        split_manifest=VAL800.as_posix(),
        split_manifest_sha256=sha256_file(VAL800),
        training_updates=0,
        readout_rule_sha256=sha256_file(frozen_file) if frozen_file else None,
    )
    if not smoke and cached_report(READOUT, source):
        register_results(READOUT, read_json(READOUT / "run_metadata.json"))
        return
    pairs = manifest_pairs(DATA, VAL800)[0]["val"]
    if [pair[0].stem for pair in pairs] != ids or len(ids) != 800 or set(ids) & set(development_ids):
        raise ValueError("Unexpected confirmation split or overlap")
    if smoke:
        ids, pairs = ids[:1], pairs[:1]
    model = model_from(record, device)
    results = {name: [] for name in ARM_NAMES}
    features, labels, alphas = [], [], []
    for index, pair in enumerate(pairs, 1):
        feature, label, alpha, arms = readout_scene(
            pair, model, device, payload["classifier"][ADAPTIVE_FEATURE]
        )
        features.append(feature)
        labels.append(label)
        alphas.append(alpha)
        for name, values in arms.items():
            results[name].append(values)
        if index == 1 or index % 50 == 0 or index == len(pairs):
            print(f"Conditional readout {index}/{len(pairs)}", flush=True)
    if smoke:
        assert all(len(values) == 1 for values in results.values()) and alphas[0] in (0.75, 1.0)
        print(
            f"Readout smoke {ids[0]}: {len(features[0])} features, frozen threshold "
            f"{payload['classifier'][ADAPTIVE_FEATURE]['threshold']:.7f}, alpha {alphas[0]:g}, all three arms."
        )
        return
    work = pending(READOUT)
    for name in results:
        (work / name).mkdir()
    metrics = summarize(
        work,
        ids,
        results,
        [("Baseline", "Fixed075"), ("Baseline", "Adaptive"), ("Fixed075", "Adaptive")],
        diagnostic_fields=(),
        source_metrics=PAIR_FIELDS,
    )
    fixed = {
        metric: [scene for scene, keep in zip(ids, flags) if keep]
        for metric, flags in ms_finite(results["Baseline"]).items()
    }
    write_json(work / "newly_invalid_ms_ssim.json", baseline_coverage(ids, fixed, results))
    names = tuple(features[0])
    write_csv(
        work / "input_predictions.csv",
        ("scene", "observed_optical_dominant", "adaptive_alpha", *names),
        (
            (scene, label, alpha, *(f[name] for name in names))
            for scene, label, alpha, f in zip(ids, labels, alphas, features)
        ),
    )
    write_csv(
        work / "classification_val800.csv",
        (
            "feature",
            "scenes",
            "optical_count",
            "orientation",
            "val32_threshold",
            "auc",
            "ci_low",
            "ci_high",
            "accuracy",
            "optical_recall",
            "sar_recall",
            "balanced_accuracy",
        ),
        classification_rows(features, labels, payload["classifier"]),
    )
    write_json(work / "readout_rule.json", payload)
    write_json(
        work / "coverage.json",
        dict(
            scenes=len(ids),
            ties_or_invalid=labels.count(None),
            adaptive_075=alphas.count(0.75),
            adaptive_1=alphas.count(1.0),
        ),
    )
    checkpoint = {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
    source.update(group=GROUP, metrics=metrics, checkpoint_records=dict.fromkeys(results, checkpoint))
    publish(
        READOUT,
        work,
        source,
        (
            *COMMON_CODE,
            "e2_frozen_conditional_readout.py",
            "e2_frozen_decoder_interventions.py",
            "run_e2_iccr_screen.py",
            "utils/fusion_metrics.py",
            "utils/reference_metrics.py",
            "utils/Evaluator.py",
        ),
        ids,
    )
    register_results(READOUT, read_json(READOUT / "run_metadata.json"))


def relation_summary(rows):
    by_case = defaultdict(lambda: defaultdict(dict))
    for scene, axis, shift, arm, _, _, accept, overall, epe, _, shared in rows:
        by_case[axis, shift][arm][scene] = (accept, overall, epe, shared)
    for (axis, shift), arms in by_case.items():
        ids = tuple(arms["R3b_relative"])
        for index, metric in enumerate(("acceptance", "epe_all", "epe_accepted", "epe_on_joint_accepts")):
            values = {
                name: np.asarray([by_scene[scene][index] for scene in ids], dtype=float)
                for name, by_scene in arms.items()
            }
            for name in ("R3b_abs", "Rold", "R3a_zero", "R3b_weighted_no_guard"):
                both = np.isfinite(values[name]) & np.isfinite(values["R3b_relative"])
                stat = paired_stats(values, both, name, "R3b_relative")
                yield (
                    axis,
                    shift,
                    name,
                    "R3b_relative",
                    metric,
                    stat["count"],
                    stat["baseline"],
                    stat["candidate"],
                    stat["delta"],
                    *(stat["ci95"] or (None, None)),
                )


def confidence_screen(comparisons):
    selected = {
        (axis, distance, metric): (count, delta, lower, upper)
        for axis, distance, control, _, metric, count, _, _, delta, lower, upper in comparisons
        if control == "R3b_abs" and distance > 0
    }
    checks = []
    for axis in (0, 1):
        for distance in (1, 2, 3):
            coverage = selected[axis, distance, "acceptance"]
            error = selected[axis, distance, "epe_accepted"]
            both = coverage[2] is not None and coverage[2] > 0.0 and error[3] is not None and error[3] < 0.0
            checks.append(
                dict(
                    axis=axis,
                    shift=distance,
                    acceptance_scene_count=coverage[0],
                    accepted_epe_scene_count=error[0],
                    acceptance_delta=coverage[1],
                    accepted_epe_delta=error[1],
                    both_improve=both,
                )
            )
    return checks


def relation_stage(record, ids, pairs, device, smoke):
    record = dict(
        record,
        stage="confidence_cascade",
        training_updates=0,
        radius=1,
        abs_margins=list(ABSOLUTE),
        relative_margins=list(RELATIVE),
    )
    if not smoke and cached_report(RELATION, record):
        return
    if smoke:
        ids, pairs = ids[:1], pairs[:1]
    model = model_from(record, device)
    cascade, measurements = [], []
    for index, (scene, pair) in enumerate(zip(ids, pairs), 1):
        counts, metrics = relation_scene(scene, pair, model, device)
        cascade.extend(counts)
        measurements.extend(metrics)
        print(f"R3 confidence {index}/{len(ids)} scene {scene}", flush=True)
    if smoke:
        assert len(cascade) == 16 and len(measurements) == 40
        print("R3 smoke: two axes, four shifts, two threshold cascades and five controls.")
        return
    work = pending(RELATION)
    write_csv(
        work / "rejection_cascade.csv",
        (
            "scene",
            "axis",
            "shift_grid_pixels",
            "support",
            "gate",
            "raw_available",
            "failed_top_second",
            "failed_top_median",
            "failed_both",
            "before_continuity",
            "failed_continuity",
            "accepted",
        ),
        cascade,
    )
    write_csv(
        work / "displacement.csv",
        (
            "scene",
            "axis",
            "shift_grid_pixels",
            "arm",
            "support",
            "accepted",
            "accepted_fraction",
            "epe_all",
            "epe_accepted",
            "joint_accepts",
            "epe_on_joint_accepts",
        ),
        measurements,
    )
    comparisons = list(relation_summary(measurements))
    write_csv(
        work / "paired_relation.csv",
        (
            "axis",
            "shift_grid_pixels",
            "control",
            "candidate",
            "metric",
            "scene_count",
            "control_mean",
            "candidate_mean",
            "delta",
            "ci_low",
            "ci_high",
        ),
        comparisons,
    )
    write_json(
        work / "screening.json",
        dict(
            relative_against_absolute=confidence_screen(comparisons),
            decision_rule="paired 95% CI lower > 0 for coverage and upper < 0 for accepted EPE; no common scenes means inconclusive",
        ),
    )
    publish(
        RELATION,
        work,
        record,
        (
            *COMMON_CODE,
            "e2_frozen_r3_confidence.py",
            "e2_frozen_relation_v2.py",
            "e2_frozen_relation_evidence.py",
            "e2_local_correspondence.py",
        ),
        ids,
    )


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", "readout", "relation"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    ids, pairs, record = lock("val32")
    device = cuda_device(args.device)
    if args.stage in ("all", "readout"):
        readout_stage(record, ids, device, args.smoke)
    if args.stage in ("all", "relation"):
        relation_stage(record, ids, pairs, device, args.smoke)


if __name__ == "__main__":
    main()
