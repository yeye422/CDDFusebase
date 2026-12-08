"""CP-PRS V1.2 stages zero and one on frozen Optical Base LWPD-E2."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from e2_cp_prs_probe import METHODS, RADIUS, common_support, inject, interior, predict, rms
from e2_frozen_mechanism_inputs import DATA, MANIFEST, cached_report, inputs, lock, model_from, publish
from run_dcfd_frozen import quantize
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.Evaluator import PaperEvaluator


SHIFT = 8
BETAS = (0.1, 0.25, 0.5)
MIN_STAGE_ONE_COVERAGE = 0.8
CONDITIONS = ("paired", "cross_scene", "shifted")
METRICS = PaperEvaluator.METRIC_NAMES
SOURCE = (
    "run_e2_cp_prs_probe.py", "e2_cp_prs_probe.py", "e2_frozen_mechanism_inputs.py", "run_dcfd_frozen.py",
    "e2_base_anchor.py", "direct_fusion.py", "lwpd.py", "net.py", "utils/dataset_os.py", "utils/Evaluator.py",
)


def csv_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(left, right, valid=None):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    mask = np.isfinite(left) & np.isfinite(right)
    if valid is not None:
        mask &= valid
    left, right = left[mask], right[mask]
    delta = right - left
    n = len(delta)
    bounds = None
    if n > 1:
        draws = np.random.default_rng(42).integers(n, size=(10000, n))
        bounds = np.quantile(delta[draws].mean(1), (0.025, 0.975)).tolist()
    return dict(count=n, control_mean=float(left.mean()) if n else None,
                candidate_mean=float(right.mean()) if n else None, delta=float(delta.mean()) if n else None,
                positive_fraction=float((delta > 0).mean()) if n else None, ci95=bounds)


def supports_gain(stat, expected, *, allow_equal=False):
    if stat["count"] != expected or stat["ci95"] is None:
        return False
    low = stat["ci95"][0]
    return low >= 0 if allow_equal else low > 0 and stat["positive_fraction"] > 0.5


def train_scale(model, pairs, device):
    sums, squares, count = 0, 0, 0
    for pair in pairs:
        o, s, valid, *_ = inputs(pair, device)
        detail = model.encode_pair(o, s)[1][0, :, valid[0, 0]].double()
        sums += detail.sum(-1)
        squares += detail.square().sum(-1)
        count += detail.shape[-1]
    if not count:
        raise ValueError("No valid training feature pixels")
    anchor = float((squares / count - (sums / count).square()).median())
    if not np.isfinite(anchor) or anchor <= 0:
        raise ValueError("Invalid training feature variance")
    return dict(scene_ids=[pair[0].stem for pair in pairs], valid_pixels=count,
                median_optical_channel_variance=anchor, absolute_ridge=max(1e-8, 1e-3 * anchor))


def feature_inputs(optical, sar, valid, donor, donor_valid, optical_image):
    x = optical[..., :-SHIFT, :-SHIFT]
    targets = {
        "paired": sar[..., :-SHIFT, :-SHIFT],
        "cross_scene": donor[..., :-SHIFT, :-SHIFT],
        "shifted": sar[..., SHIFT:, SHIFT:],
    }
    support = common_support(
        valid[..., :-SHIFT, :-SHIFT] & valid[..., SHIFT:, SHIFT:] & donor_valid[..., :-SHIFT, :-SHIFT]
    )
    if not support.any():
        raise ValueError("No common complete windows in the matched comparison")
    image = optical_image[..., :-SHIFT, :-SHIFT]
    dx = F.pad(image[..., 1:] - image[..., :-1], (0, 1, 0, 0))
    dy = F.pad(image[..., 1:, :] - image[..., :-1, :], (0, 0, 0, 1))
    gradient = interior((dx.square() + dy.square())[0, 0], 2 * RADIUS)
    edge = gradient > torch.quantile(gradient[support], 0.75)
    return x, targets, {"all": support, "edge": support & edge, "ordinary": support & ~edge}


def distribution(value, region, measures):
    values = value[:, region].reshape(-1)
    finite = values[torch.isfinite(values)]
    record = {"finite_fraction": finite.numel() / values.numel() if values.numel() else None}
    if finite.numel():
        # The stride bounds quantile memory. Means use all valid observations.
        subset = finite[::max(1, (finite.numel() + 199999) // 200000)]
        quantiles = torch.quantile(subset, subset.new_tensor(measures)).tolist() if measures else ()
        record.update(mean=float(finite.mean()), **{f"p{round(q*100):02d}": v for q, v in zip(measures, quantiles)})
    else:
        record.update(mean=None, **{f"p{round(q*100):02d}": None for q in measures})
    return record


def summarize_fit(scene, condition, method, prediction, y, regions):
    diagnostics = prediction.diagnostics
    for region_name, region in regions.items():
        row = dict(scene=scene, condition=condition, method=method, region=region_name, pixels=int(region.sum()))
        for key, measures in (
            ("q_train", (0.05, 0.5, 0.95)), ("q_loo", (0.05, 0.5, 0.95)),
            ("max_leverage", (0.5, 0.95, 0.99)), ("condition", (0.5, 0.95, 0.99)),
            ("unstable", ()), ("coefficient", (0.01, 0.05, 0.5, 0.95, 0.99)),
        ):
            row.update({f"{key}_{stat}": value for stat, value in distribution(diagnostics[key], region, measures).items()})
        target = y[:, region]
        energy = target.square().sum()
        for name in ("direct", "overlap", "loo"):
            estimate = getattr(prediction, name)[:, region]
            squared_error = (target - estimate).square().sum()
            centered_energy = (target - target.mean(-1, keepdim=True)).square().sum()
            row[f"{name}_residual_energy_ratio"] = float(squared_error / energy) if energy > 0 and squared_error.isfinite() else None
            row[f"{name}_center_q"] = float(1 - squared_error / centered_energy) if centered_energy > 0 and squared_error.isfinite() else None
        yield row


def stage_zero_decision(rows, ids):
    index = {(r["scene"], r["region"], r["condition"], r["method"]): r for r in rows}
    comparisons = []

    def compare(region, field, control, candidate):
        values = [[index[(scene, region, *arm)][field] for scene in ids] for arm in (control, candidate)]
        result = interval(*values)
        comparisons.append(dict(region=region, field=field, control="/".join(control),
                                candidate="/".join(candidate), **result))
        return result

    qualifying = {}
    for region in ("all", "edge", "ordinary"):
        for method in METHODS:
            stats = [compare(region, "q_loo_mean", (control, method), ("paired", method)) for control in CONDITIONS[1:]]
            if region == "all" and method in METHODS[-2:]:
                numeric = all(index[scene, region, condition, method]["unstable_mean"] <= 0.01
                              for scene in ids for condition in CONDITIONS)
                qualifying[method] = numeric and all(supports_gain(s, len(ids)) for s in stats)
        for method in METHODS:
            for field in ("direct_center_q", "overlap_center_q", "loo_center_q"):
                compare(region, field, ("cross_scene", method), ("paired", method))
                compare(region, field, ("shifted", method), ("paired", method))
            for mode in ("overlap", "loo"):
                before, after = (
                    [index[scene, region, "paired", method][f"{name}_center_q"] for scene in ids]
                    for name in ("direct", mode)
                )
                comparisons.append(dict(region=region, field="center_q", control=f"paired/{method}/direct",
                                        candidate=f"paired/{method}/{mode}", **interval(before, after)))
            for control in METHODS[:3]:
                if method in METHODS[-2:]:
                    compare(region, "q_loo_mean", ("paired", control), ("paired", method))
        gain = compare(region, "q_loo_mean", ("paired", METHODS[-2]), ("paired", METHODS[-1]))
        if region == "all":
            group_gain = supports_gain(gain, len(ids))
    selected = METHODS[-1] if qualifying[METHODS[-1]] and group_gain else None
    if selected is None and qualifying[METHODS[-2]]:
        selected = METHODS[-2]
    return comparisons, dict(passed=selected is not None, selected_method=selected,
                             eligible_by_method=qualifying, g4_loo_advantage=group_gain)


def add_injection(scene, model, base, detail, residuals, reference_rms, opt8, sar8, arm_rows, doses):
    for base_name, anchor in detail.items():
        baseline = f"{base_name}_beta0"
        arm_rows[baseline].append(dict(scene=scene, **score(model.reconstruct(None, base, anchor), opt8, sar8)))
        for name, residual in residuals.items():
            for beta in BETAS:
                arm = dose_name(base_name, name, beta)
                delta, actual = inject(residual, reference_rms, beta)
                doses.append(dict(zip(
                    ("scene", "arm", "source_rms", "target_rms", "actual_rms", "scale", "status"),
                    (scene, arm, *actual),
                )))
                output = model.reconstruct(None, base, anchor + delta)
                arm_rows[arm].append(dict(scene=scene, **score(output, opt8, sar8)))


def score(output, optical, sar):
    return dict(zip(METRICS, PaperEvaluator.metric_vector(quantize(output), optical, sar)))


def dose_name(base, method, beta):
    return f"{base}_{method}_b{round(beta*100):02d}"


def stage_one_report(work, ids, arm_rows, doses, selected):
    csv_rows(work / "injection_rms.csv", doses)
    coverage, summary, paired = [], {}, []
    dose_status = {(r["scene"], r["arm"]): r["status"] for r in doses}
    for base in ("A", "B"):
        baseline = f"{base}_beta0"
        dose_arms = {beta: [name for name in arm_rows if name.startswith(base) and name.endswith(f"_b{round(beta*100):02d}")]
                     for beta in BETAS}
        for arm in (baseline, *[name for names in dose_arms.values() for name in names]):
            (work / arm).mkdir()
            csv_rows(work / arm / "metrics.csv", arm_rows[arm])
        for beta, names in dose_arms.items():
            arms = [baseline, *names]
            eq = np.array([all(dose_status[scene, arm] == "equal_rms" for arm in names) for scene in ids])
            primary = dose_name(base, selected, beta)
            for metric in METRICS:
                values = {arm: np.asarray([r[metric] for r in arm_rows[arm]], dtype=float) for arm in arms}
                finite = np.isfinite(list(values.values())).all(0)
                mask = eq & finite
                coverage.append(dict(base=base, beta=beta, metric=metric, equal_rms_count=int(eq.sum()),
                                     common_count=int(mask.sum()), excluded_scenes=[s for s, ok in zip(ids, mask) if not ok]))
                for arm, value in values.items():
                    label = f"{baseline}_at_b{round(beta*100):02d}" if arm == baseline else arm
                    if mask.any():
                        summary.setdefault(label, {})[metric] = float(value[mask].mean())
                for name in names:
                    paired.append(dict(base=base, beta=beta, metric=metric, control=baseline, candidate=name,
                                       **interval(values[baseline], values[name], mask)))
                for name in names:
                    if name != primary:
                        paired.append(dict(base=base, beta=beta, metric=metric, control=name, candidate=primary,
                                           **interval(values[name], values[primary], mask)))
    write_json(work / "coverage.json", coverage)
    write_json(work / "metrics_summary.json", summary)
    csv_rows(work / "paired_comparison.csv", paired)
    # Confirm on the predeclared main base and dose. Other doses are sensitivity arms.
    candidate = dose_name("B", selected, 0.25)
    checks = {(r["control"], r["metric"]): r for r in paired if r["candidate"] == candidate}
    comparisons = ("SAR_detail", "R1_correlation", f"{selected}_cross_scene", f"{selected}_shifted", "sign_control")
    minimum = ceil(MIN_STAGE_ONE_COVERAGE * len(ids))

    def gain(stat, allow_equal=False):
        return stat["count"] >= minimum and supports_gain(stat, stat["count"], allow_equal=allow_equal)

    structural = {
        control: [m for m in ("SCD", "Qabf") if gain(checks[dose_name("B", control, 0.25), m])]
        for control in comparisons
    }
    baseline_stats = {m: checks["B_beta0", m] for m in ("SCD", "Qabf", "Nabf", "FMI", "VIF")}
    retained = {}
    for metric, stat in baseline_stats.items():
        if metric == "Nabf":
            retained[metric] = stat["count"] >= minimum and stat["ci95"] is not None and stat["ci95"][1] <= 0
        elif metric in ("Qabf", "FMI", "VIF"):
            retained[metric] = gain(stat, allow_equal=True)
    baseline_gain = [m for m in ("SCD", "Qabf") if gain(baseline_stats[m])]
    return dict(passed=bool(baseline_gain) and all(structural.values()) and all(retained.values()),
                candidate=candidate, minimum_common_scenes=minimum, structural_advantages=structural,
                baseline_gain=baseline_gain, retained=retained)


def register(directory, meta):
    tag = sha256(directory.as_posix().encode()).hexdigest()[:12]
    group = f"QXS-OPTICAL-BASE-E2-CP-PRS-V12-{directory.name}-{tag}"
    common = dict(dataset="QXS-SAROPT", split="val", offset=0, sample_count=len(meta["scene_ids"]),
                  selected_scene_ids=meta["scene_ids"], split_manifest=meta["split_manifest"],
                  split_manifest_sha256=meta["split_manifest_sha256"], checkpoint=meta["checkpoint"],
                  checkpoint_sha256=meta["checkpoint_sha256"], metadata_path=(directory / "run_metadata.json").as_posix())
    if meta["stage"] == "stage0":
        decision = directory / "decision.json"
        entries = [dict(common, id=group, comparable_group=group, method="CP-PRS V1.2 PRESS",
                        task="diagnostic", status="diagnostic_fixed_subset", metric_profile="cp_prs_v12_local_press",
                        output_policy="complete_5x5_fp32", result_dir=directory.as_posix(),
                        raw_metrics=(directory / "prediction.csv").as_posix(), metrics={},
                        notes=f"Stage-zero decision and paired statistics: {decision.as_posix()}")]
    else:
        summary = directory / "metrics_summary.json"
        entries = []
        for label, metrics in read_json(summary).items():
            arm = label.split("_at_")[0]
            # Every dose/base has its own common finite and equal-RMS cohort.
            base, dose = label[0], label.rsplit("_b", 1)[-1].removeprefix("b")
            key = f"{group}-{base}-b{dose}"
            folder = directory / arm
            entries.append(dict(
                common, id=f"{key}-{arm}", comparable_group=key, method=arm,
                task="validation", status="validation_complete", metric_profile=meta["metric_profile"],
                output_policy=meta["output_policy"], result_dir=folder.as_posix(),
                raw_metrics=(folder / "metrics.csv").as_posix(), metrics=metrics,
                metric_source=dict(type="json_paths", path=summary.as_posix(),
                                   paths={metric: [label, metric] for metric in metrics}),
            ))
    register_many_safely(entries)


def negatives(ids):
    order = np.random.default_rng(42).permutation(len(ids))
    return {ids[i]: ids[j] for i, j in zip(order, np.roll(order, 1))}


def stage_one_source(stage0, record):
    meta = read_json(stage0 / "run_metadata.json")
    expected = {**record, "stage": "stage0"}
    if not cached_report(stage0, expected):
        raise FileNotFoundError(stage0)
    decision = read_json(stage0 / "decision.json")
    if not decision["passed"] or decision["selected_method"] not in METHODS[-2:]:
        raise ValueError("Stage one requires a passing full val32 stage-zero result")
    return meta["calibration"], decision["selected_method"]


@torch.inference_mode()
def run(args):
    ids, pairs, protocol = lock("val32")
    record = dict(protocol, inference_precision="fp32_no_tf32", training_updates=0, metric_profile="paper",
                  data_root=DATA.as_posix(),
                  calibration_manifest=MANIFEST.as_posix(), calibration_manifest_sha256=sha256_file(MANIFEST),
                  shift=[SHIFT, SHIFT], cross_scene_donors=negatives(ids), device=args.device)
    stage0 = args.output_root / "stage0_val32"
    destination = args.output_root / f"{args.stage}_val32"
    source = dict(record, stage=args.stage)
    if args.stage == "stage1" and not args.smoke:
        calibration, selected = stage_one_source(stage0, record)
        source["stage0_metadata_sha256"] = sha256_file(stage0 / "run_metadata.json")
    if not args.smoke and cached_report(destination, source):
        register(destination, read_json(destination / "run_metadata.json"))
        return
    device = cuda_device(args.device)
    model = model_from(record, device)
    if args.stage == "stage0":
        train = manifest_pairs(DATA, MANIFEST)[0]["train"]
        # Lock a calibration sample before inspecting validation data.
        indices = np.linspace(0, len(train) - 1, 16, dtype=int)
        if args.smoke:
            calibration = dict(absolute_ridge=1e-6)
        else:
            calibration = train_scale(model, [train[i] for i in indices], device)
        selected = None
    elif args.smoke:
        calibration, selected = dict(absolute_ridge=1e-6), METHODS[-1]
    absolute = calibration["absolute_ridge"]
    pairs_by_scene = dict(zip(ids, pairs))
    ids = ids[:1] if args.smoke else ids
    diagnostics, doses, arm_rows = [], [], defaultdict(list)
    for scene in ids:
        optical, sar, valid, opt8, sar8 = inputs(pairs_by_scene[scene], device)
        encoded = model.encode_pair(optical, sar)
        _, od, _, sd = encoded
        if args.smoke:
            donor, donor_valid = sd.flip(-1), valid.flip(-1)
        else:
            o2, s2, donor_valid, *_ = inputs(pairs_by_scene[record["cross_scene_donors"][scene]], device)
            donor = model.encode_pair(o2, s2)[3]
        x, targets, regions = feature_inputs(od, sd, valid, donor, donor_valid, optical)
        if args.stage == "stage0":
            for condition, target in targets.items():
                target_core = interior(target[0], 2 * RADIUS)
                for method in METHODS:
                    prediction = predict(x, target, method, absolute)
                    diagnostics.extend(summarize_fit(scene, condition, method, prediction, target_core, regions))
                    del prediction
        else:
            base, e2_detail = model.fuse_features(*encoded)
            supported = regions["all"]

            def on_canvas(residual):
                residual = torch.where(supported, residual, 0)
                margin = 2 * RADIUS
                return F.pad(residual[None], (margin, margin + SHIFT, margin, margin + SHIFT))

            residuals = {"SAR_detail": on_canvas(interior(targets["paired"][0], 2 * RADIUS))}
            for condition, target in targets.items():
                methods = METHODS[1:] if condition == "paired" else METHODS[-2:]
                target_core = interior(target[0], 2 * RADIUS)
                for method in methods:
                    name = method if condition == "paired" else f"{method}_{condition}"
                    result = predict(x, target, method, absolute, diagnostics=False)
                    # Preserve the common mask even for undefined PRESS windows.
                    if not result.loo[:, supported].isfinite().all():
                        raise FloatingPointError(f"Undefined LOO residual: {scene}/{name}")
                    residuals[name] = on_canvas(target_core - result.loo)
            # Fixed channel signs preserve per-channel RMS and spatial autocorrelation.
            signs = np.random.default_rng(42).permutation(np.tile([-1, 1], sd.shape[1] // 2))
            residuals["sign_control"] = residuals[selected] * sd.new_tensor(signs)[None, :, None, None]
            add_injection(scene, model, base, {"A": od, "B": e2_detail}, residuals,
                          float(rms(e2_detail)), opt8, sar8, arm_rows, doses)
        print(f"{args.stage}: {scene} ({len(arm_rows.get('B_beta0', ())) or len(diagnostics)//45}/{len(ids)})",
              flush=True)
    if args.smoke:
        if args.stage == "stage0":
            assert len(diagnostics) == len(METHODS) * len(CONDITIONS) * 3
            assert all(r["q_loo_mean"] is not None for r in diagnostics if r["region"] == "all")
        else:
            assert len(doses) == 60 and len(arm_rows) == 62
            assert set(arm_rows["B_beta0"][0]) == {"scene", *METRICS}
        print("Single-scene smoke passed; donor is a horizontal flip for smoke only.")
        return
    work = pending(destination)
    if args.stage == "stage0":
        comparisons, decision = stage_zero_decision(diagnostics, ids)
        csv_rows(work / "prediction.csv", diagnostics)
        csv_rows(work / "paired_comparison.csv", comparisons)
    else:
        decision = stage_one_report(work, ids, arm_rows, doses, selected)
    write_json(work / "decision.json", decision)
    publish(destination, work, dict(source, calibration=calibration), SOURCE, ids)
    register(destination, read_json(destination / "run_metadata.json"))
    print(decision, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage0", "stage1"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Single-scene check without publishing results")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
