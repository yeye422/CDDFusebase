"""Frozen RATSS prerequisites: protected CSSF substitution and readout calibration."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from e2_frozen_mechanism_inputs import cached_report, lock, model_from, publish
from e2_frozen_ratss_probe import AREAS, ARMS, BUDGET_FRACTION, probe_scene
from rjrf_evaluation import paired_stats
from run_e2_aspr_pilot import METRICS, write_csv
from run_e2_iccr_screen import PAIR_FIELDS
from run_e2_iccr_validation import cuda_device
from run_e2_lmdm_d3r_diagnostics import baseline_reference
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import write_json

SCRIPT = Path(__file__).resolve()
ROOT = Path("test_result/e2_frozen_ratss_probe_v1")
FIELDS = (*METRICS, *PAIR_FIELDS)
INTERVENTION_FIELDS = (
    "mode",
    "area",
    "arm",
    "input_rms",
    "output_rms",
    "sar_protected_output_rms",
    "input_cap",
    "coefficient",
    "edge_delta_O",
    "edge_delta_S",
    "response_cosine_O",
    "response_cosine_S",
)
COVERAGE_FIELDS = (
    "mode",
    "area",
    "status",
    "valid_pixels",
    "selected_pixels",
    "sar_protected_pixels",
    "common_pixels",
    "conflict_proxy_pixels",
    "causal_shuffle_iou",
    "target_output_rms",
)
SOURCES = (
    SCRIPT.name,
    "e2_frozen_ratss_probe.py",
    "e2_frozen_mechanism_inputs.py",
    "e2_frozen_substitution_controls.py",
    "e2_substitution_probe.py",
    "e2_lmdm_frozen_probe.py",
    "e2_mcrl_v31_loss.py",
    "diagnose_fcsr_decoder.py",
    "run_e2_iccr_screen.py",
    "run_e2_lmdm_d3r_diagnostics.py",
    "run_dcfd_frozen.py",
    "rjrf_evaluation.py",
    "e2_base_anchor.py",
    "direct_fusion.py",
    "net.py",
    "lwpd.py",
    "utils/reference_metrics.py",
    "utils/fusion_metrics.py",
    "utils/Evaluator.py",
)


def panel_contrasts(mode):
    arms = ARMS[mode]
    result = [("Baseline", arm) for arm in arms]
    if mode == "calibration":
        result.extend((("StaticGain", "LocalGain"), ("ShuffledGain", "LocalGain")))
    else:
        result.append(("ShuffledSub", "CausalSub"))
    return result


def analyze(baseline, panels, internal):
    comparisons, screening = [], []
    for (mode, area), arms in panels.items():
        family = ("Baseline", *ARMS[mode])
        every_scene = sorted(set.intersection(*(set(arms.get(name, {})) for name in ARMS[mode])))
        data = {"Baseline": baseline, **arms}
        if not every_scene:
            continue
        statistics = defaultdict(dict)
        added_invalid = {}
        for index, metric in enumerate(FIELDS):
            points = {
                arm: np.asarray(
                    [(*data[arm][scene][0], *data[arm][scene][1])[index] for scene in every_scene], dtype=float
                )
                for arm in family
            }
            common = np.isfinite(np.stack(list(points.values()))).all(axis=0)
            if metric in ("MS_SSIM", "MS_SSIM_O", "MS_SSIM_S"):
                added_invalid[metric] = {
                    arm: int((np.isfinite(points["Baseline"]) & ~np.isfinite(points[arm])).sum())
                    for arm in ARMS[mode]
                }
            for left, right in panel_contrasts(mode):
                value = paired_stats(points, common, left, right)
                statistics[left, right][metric] = value
                comparisons.append(
                    (
                        mode,
                        area,
                        left,
                        right,
                        metric,
                        value["count"],
                        value["baseline"],
                        value["candidate"],
                        value["delta"],
                        *(value["ci95"] or (None, None)),
                    )
                )
        for field, metric in (("edge_delta_O", "EdgeTransfer_O"), ("edge_delta_S", "EdgeTransfer_S")):
            index = INTERVENTION_FIELDS[3:].index(field)
            points = {
                "Baseline": np.zeros(len(every_scene)),
                **{
                    name: np.asarray(
                        [internal[mode, area, name, scene][index] for scene in every_scene], dtype=float
                    )
                    for name in ARMS[mode]
                },
            }
            common = np.isfinite(np.stack(list(points.values()))).all(axis=0)
            for left, right in panel_contrasts(mode):
                value = paired_stats(points, common, left, right)
                statistics[left, right][metric] = value
                comparisons.append(
                    (
                        mode,
                        area,
                        left,
                        right,
                        metric,
                        value["count"],
                        value["baseline"],
                        value["candidate"],
                        value["delta"],
                        *(value["ci95"] or (None, None)),
                    )
                )
        screening.append(screen(mode, area, every_scene, statistics, added_invalid))
    return comparisons, screening


def screen(mode, area, ids, statistics, invalid):
    candidate = "LocalGain" if mode == "calibration" else "CausalSub"
    shuffled = "ShuffledGain" if mode == "calibration" else "ShuffledSub"
    baseline = statistics["Baseline", candidate]

    def bound(metric, lower=None, upper=None, relative=None):
        values = baseline[metric]
        if lower is not None:
            interval = values["ci95"]
            return interval is not None and interval[0] >= lower
        if upper is not None:
            interval = values["ci95"]
            return interval is not None and interval[1] <= upper
        return values["relative_pct"] is not None and values["relative_pct"] >= relative

    def positive(stats):
        ci = stats["ci95"]
        return ci is not None and ci[0] > 0.0

    checks = {key: positive(baseline[key]) for key in ("CC", "SCD", "SSIM", "MS_SSIM")}
    checks.update(
        MI=bound("MI", relative=-2.0),
        FMI=bound("FMI", relative=-1.5),
        VIF=bound("VIF", lower=0.0),
        Nabf=bound("Nabf", upper=0.0),
        Qabf=bound("Qabf", lower=-0.005),
        PSNR=bound("PSNR", lower=0.0),
        MI_S=bound("MI_S", lower=-0.05),
        VIF_S=bound("VIF_S", lower=-0.01),
        added_invalid_ms=all(not by_arm[candidate] for by_arm in invalid.values()),
        optical_edge_over_shuffle=positive(statistics[shuffled, candidate]["EdgeTransfer_O"]),
    )
    if mode == "calibration":
        checks["optical_edge_over_static"] = positive(statistics["StaticGain", candidate]["EdgeTransfer_O"])
    return dict(
        mode=mode,
        area=area,
        candidate=candidate,
        matched_scene_ids=ids,
        new_invalid_by_metric=invalid,
        checks=checks,
        passed=all(checks.values()),
    )


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", *ARMS))
    parser.add_argument("--cohort", default="val32", choices=("val32", "val200"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true", help="Check one scene at area 10 percent")
    args = parser.parse_args()
    ids, pairs, locked = lock(args.cohort)
    modes = tuple(ARMS) if args.stage == "all" else (args.stage,)
    known, sources = None, {}
    if args.cohort == "val32":
        known, sources, _ = baseline_reference(ids, locked)
    record = dict(
        locked,
        stage=args.stage,
        training_updates=0,
        maximum_area_fractions=list(AREAS),
        decoder_input_rms_cap=BUDGET_FRACTION,
        reused_baseline_sha256=sources,
        dose_policy="same attained output RMS within mode and area, feature cap and coefficient <= 1",
    )
    directory = ROOT / f"{args.stage}_{args.cohort}"
    if not args.smoke and cached_report(directory, record):
        return
    device = cuda_device(args.device)
    model = model_from(locked, device)
    reference, values, diagnostics, coverage = {}, defaultdict(lambda: defaultdict(dict)), {}, []
    selected = list(zip(ids, pairs))[:1] if args.smoke else zip(ids, pairs)
    for index, (scene, pair) in enumerate(selected):
        base, scored, detail, support = probe_scene(
            pair,
            model,
            device,
            (0.10,) if args.smoke else AREAS,
            index,
            baseline_score=known[index] if known is not None and not args.smoke else None,
            smoke=args.smoke,
            modes=modes,
        )
        reference[scene] = base
        if args.smoke and known is not None:
            for actual, expected in zip(base[:2], known[index][:2]):
                np.testing.assert_allclose(
                    np.asarray(actual, dtype=float),
                    np.asarray(expected, dtype=float),
                    atol=1e-7,
                    rtol=1e-6,
                    equal_nan=True,
                )
        for (mode, area, arm), value in scored.items():
            values[mode, area][arm][scene] = value
        for row in detail:
            diagnostics[(*row[:3], scene)] = row[3:]
        coverage.extend((scene, *row) for row in support)
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(ids):
            print(
                f"Frozen RATSS prerequisites {index+1}/{1 if args.smoke else len(ids)} scene {scene}",
                flush=True,
            )
    compared, tested = analyze(reference, values, diagnostics)
    if args.smoke:
        if not compared or {row["mode"] for row in tested} != set(modes):
            raise ValueError("Single-scene check did not produce matched dose panels for every selected mode")
        print(
            f"Smoke: {len(tested)} matched panels; same RMS, valid support, SAR protection and scored pairs verified."
        )
        return

    work = pending(directory)
    write_csv(
        work / "baseline_scene_scores.csv",
        ("scene", *FIELDS),
        ((scene, *result[0], *result[1]) for scene, result in reference.items()),
    )
    write_csv(
        work / "scene_scores.csv",
        ("mode", "area", "arm", "scene", *FIELDS),
        (
            (mode, area, arm, scene, *row[0], *row[1])
            for (mode, area), panel in values.items()
            for arm, by_scene in panel.items()
            for scene, row in by_scene.items()
        ),
    )
    write_csv(
        work / "intervention_dose.csv",
        ("scene", *INTERVENTION_FIELDS),
        ((scene, mode, area, arm, *measured) for (mode, area, arm, scene), measured in diagnostics.items()),
    )
    write_csv(work / "state_and_area_coverage.csv", ("scene", *COVERAGE_FIELDS), coverage)
    write_csv(
        work / "paired_comparison.csv",
        (
            "mode",
            "area",
            "control",
            "candidate",
            "metric",
            "common_count",
            "control_mean",
            "candidate_mean",
            "delta",
            "ci_low",
            "ci_high",
        ),
        compared,
    )
    write_json(
        work / "screening.json",
        dict(
            panels=tested,
            evaluated_modes=list(modes),
            guidance="frozen configuration screen; input-only state proxies; no training authorization",
        ),
    )
    publish(directory, work, record, SOURCES, ids)


if __name__ == "__main__":
    main()
