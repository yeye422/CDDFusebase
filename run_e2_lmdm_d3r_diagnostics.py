"""Run frozen E2 P0–P3 diagnostics before selecting an architecture."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from e2_d3r_frozen_probe import PIXELS_PER_SCENE, REGIONS, RIDGE, TRAIN_COUNT, missing_scene, training_pixels
from e2_dcr_v32_full_evaluation import read_scores
from e2_frozen_mechanism_inputs import DATA, MANIFEST, cached_report, lock, model_from, publish
from e2_frozen_source_gradients import gradient_scene, objective_from_checkpoint
from e2_lmdm_frozen_probe import DOSE_FRACTION, SITES, position_scene
from rjrf_evaluation import confidence_interval, paired_stats
from run_e2_aspr_pilot import METRICS, write_csv
from run_e2_frozen_followup import AUDIT, MATURE, original_archive
from run_e2_iccr_screen import PAIR_FIELDS
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs

SCRIPT = Path(__file__).resolve()
ROOT = Path("test_result/e2_frozen_lmdm_d3r_v1")
RIDGE_FIT = ROOT / "ridge_train32"
TARGETS = ("P0", "P1", "P2", "P3")
EVALUATION_FIELDS = (*METRICS, *PAIR_FIELDS)
INTERNAL_FIELDS = (
    "arm",
    "site",
    "source",
    "condition",
    "raw_direction_rms",
    "transported_rms",
    "target_rms",
    "actual_input_rms",
    "peak_input",
    "output_rms",
    "output_gain",
    "Nabf_delta",
    "edge_delta_O",
    "edge_delta_S",
    "response_cosine_O",
    "response_cosine_S",
    "sar_texture_highpass_rms_change",
)
REGION_FIELDS = (
    "scene",
    "source",
    "region",
    "valid_pixels",
    "source_rms",
    "residual_rms",
    "ratio_mean",
    "ratio_median",
    "ratio_p90",
    "baseline_edge_transfer",
)
SOURCES = (
    SCRIPT.name,
    "e2_frozen_mechanism_inputs.py",
    "e2_base_anchor.py",
    "direct_fusion.py",
    "lwpd.py",
    "net.py",
    "run_e2_iccr_screen.py",
    "run_dcfd_frozen.py",
    "utils/fusion_metrics.py",
    "rjrf_evaluation.py",
    "utils/reference_metrics.py",
    "utils/Evaluator.py",
)
ADDITIONAL = {
    "P0": (),
    "P1": ("e2_lmdm_frozen_probe.py", "diagnose_fcsr_decoder.py"),
    "P2": (
        "e2_d3r_frozen_probe.py",
        "e2_lmdm_frozen_probe.py",
        "e2_substitution_probe.py",
        "diagnose_fcsr_decoder.py",
    ),
    "P3": ("e2_frozen_source_gradients.py", "train_direct_fusion.py", "train_lwpd.py", "utils/legacy_dssim.py"),
}


def baseline_reference(ids, protocol):
    files = original_archive(AUDIT, protocol, ids, (f"{MATURE}/metrics.csv", f"{MATURE}/diagnostics.csv"))
    known = read_scores(AUDIT, (MATURE,), ids)[MATURE]
    old = read_json(AUDIT / "run_metadata.json")
    return known, {path.as_posix(): sha256_file(path) for path in files}, old["metrics"][MATURE]


def fit_train(model, device, inputs, validation_ids, smoke):
    if smoke:
        # Exercise P2 inference with synthetic coefficients. Real training points are untouched.
        channels = model.decoder.reduce_channel.out_channels
        w = torch.eye(channels, device=device)
        return torch.cat((w, w), dim=1) * 0.5, torch.zeros(2 * channels, device=device), None
    splits, _ = manifest_pairs(DATA, MANIFEST)
    training = splits["train"]
    index = torch.randperm(len(training), generator=torch.Generator().manual_seed(42)).tolist()[:TRAIN_COUNT]
    chosen = [training[i] for i in index]
    selected = [pair[0].stem for pair in chosen]
    if (
        len(set(selected)) != TRAIN_COUNT
        or set(selected) & set(validation_ids)
        or set(selected) & {p[0].stem for p in (*splits["val"], *splits["test"])}
    ):
        raise ValueError("Ridge fit must only use the frozen training split")
    record = dict(
        checkpoint_sha256=inputs["checkpoint_sha256"],
        train_manifest=MANIFEST.as_posix(),
        train_manifest_sha256=sha256_file(MANIFEST),
        train_scene_ids=selected,
        pixels_per_scene=PIXELS_PER_SCENE,
        ridge_scale=RIDGE,
        sampling_seed=42,
        fitter_sha256=sha256_file(Path("e2_d3r_frozen_probe.py")),
        projection_sha256=sha256_file(Path("e2_lmdm_frozen_probe.py")),
        validity_sha256=sha256_file(Path("e2_frozen_mechanism_inputs.py")),
    )
    fit_file = RIDGE_FIT / "fit.json"
    if not RIDGE_FIT.exists():
        slopes, bias, pixels = training_pixels(chosen, model, device)
        work = pending(RIDGE_FIT)
        write_json(
            work / fit_file.name,
            dict(protocol=record, coefficients=slopes.tolist(), bias=bias.tolist(), scene_samples=pixels),
        )
        work.rename(RIDGE_FIT)
    archive = read_json(fit_file)
    if archive["protocol"] != record:
        raise ValueError("The fitted readouts do not match this frozen train-only protocol")
    slopes = torch.tensor(archive["coefficients"], dtype=torch.float32, device=device)
    bias = torch.tensor(archive["bias"], dtype=torch.float32, device=device)
    width = model.decoder.reduce_channel.out_channels
    if (
        slopes.shape != (width, width * 2)
        or bias.shape != (width * 2,)
        or not (torch.isfinite(slopes).all() and torch.isfinite(bias).all())
    ):
        raise ValueError("Invalid archived ridge predictor")
    return slopes, bias, sha256_file(fit_file)


def comparison_panels(stage):
    if stage == "P1":
        directions = ("O", "S")
        conditions = ("source", "shuffled")
    else:
        directions = ("O_structure", "S_scatter", "S_texture_control")
        conditions = ("source",)
    for name in directions:
        members = [f"{site}-{name}-{condition}" for site in SITES for condition in conditions]
        contrasts = [("Baseline", arm) for arm in members]
        contrasts.extend((f"Pre-{name}-source", f"{site}-{name}-source") for site in ("Mid", "Post"))
        if stage == "P1":
            contrasts.extend((f"{site}-{name}-shuffled", f"{site}-{name}-source") for site in SITES)
        yield name, ("Baseline", *members), contrasts
    if stage == "P2":
        members = tuple(
            f"{site}-{name}-source" for name in ("S_scatter", "S_texture_control") for site in SITES
        )
        yield "SAR_structured_vs_texture", members, [
            (f"{site}-S_texture_control-source", f"{site}-S_scatter-source") for site in SITES
        ]


def statistic(metric, arrays, shared, control, candidate):
    stat = paired_stats(arrays, shared, control, candidate)
    return (
        metric,
        stat["count"],
        stat["baseline"],
        stat["candidate"],
        stat["delta"],
        *(stat["ci95"] or (None, None)),
    )


def comparisons(stage, scenes, scores, internal):
    info = {(scene, row[0]): row for scene, row in internal}
    for panel, arms, pairs in comparison_panels(stage):
        matches = [scene for scene in scenes if all((scene, arm) in scores for arm in arms)]
        for index, metric in enumerate(EVALUATION_FIELDS):
            values = {
                arm: np.asarray(
                    [(*scores[scene, arm][0], *scores[scene, arm][1])[index] for scene in matches], dtype=float
                )
                for arm in arms
            }
            mask = np.isfinite(np.stack(list(values.values()))).all(0)
            for a, b in pairs:
                yield (panel, a, b, *statistic(metric, values, mask, a, b))
        for index, metric in (
            (9, "output_rms"),
            (10, "output_gain"),
            (12, "edge_delta_O"),
            (13, "edge_delta_S"),
            (14, "response_cosine_O"),
            (15, "response_cosine_S"),
            (16, "sar_texture_highpass_rms_change"),
        ):
            cosine = index in (14, 15)
            if index == 16 and stage == "P1":
                continue
            internal_arms = tuple(arm for arm in arms if not cosine or arm != "Baseline")
            values = {
                arm: np.asarray(
                    [0.0 if arm == "Baseline" else info[scene, arm][index] for scene in matches], dtype=float
                )
                for arm in internal_arms
            }
            mask = np.isfinite(np.stack(list(values.values()))).all(0)
            for a, b in pairs:
                if a in values and b in values:
                    yield (panel, a, b, *statistic(metric, values, mask, a, b))


def missing_summary(regional):
    groups = defaultdict(list)
    for row in regional:
        groups[row[1], row[2]].append(row)
    for (source, region), rows in groups.items():
        eligible = [r for r in rows if r[3] > 0]
        values = np.asarray([[r[6], r[7], r[8], r[9]] for r in eligible], dtype=float).reshape(-1, 4)
        selected = np.isfinite(values[:, 0]) & np.isfinite(values[:, 3])
        a, b = values[selected, 0], values[selected, 3]
        rho = float(spearmanr(a, b).statistic) if len(a) >= 3 and len(set(a)) > 1 and len(set(b)) > 1 else None
        yield (
            source,
            region,
            len(rows),
            len(eligible),
            sum(r[3] for r in eligible),
            *(np.mean(values[:, :3], 0).tolist() if len(values) else (None,) * 3),
            int(selected.sum()),
            rho,
        )


def intervene(stage, directory, inputs, scenes, pairs, model, device, references, smoke):
    slopes, bias, fit_hash = (
        fit_train(model, device, inputs, scenes, smoke) if stage == "P2" else (None, None, None)
    )
    protocol = dict(
        inputs, stage=stage, training_updates=0, input_dose_fraction=DOSE_FRACTION, decoder_sites=SITES
    )
    if stage == "P2":
        protocol.update(ridge_fit_sha256=fit_hash, ridge_training_scenes=TRAIN_COUNT, areas=list(REGIONS))
    if not smoke and cached_report(directory, protocol):
        return
    active_scenes, active_pairs = (scenes[:1], pairs[:1]) if smoke else (scenes, pairs)
    scores, measurements, energy, regions = {}, [], [], []
    for i, (scene, pair) in enumerate(zip(active_scenes, active_pairs), 1):
        reference = None if smoke else references[i - 1]
        if stage == "P1":
            values, observed, powers = position_scene(pair, model, device, seed=42 + i, reference=reference)
            energy.append((scene, *powers))
        else:
            values, observed, bins = missing_scene(
                pair, model, device, slopes, bias, seed=42 + i, reference=reference
            )
            regions.extend((scene, *row) for row in bins)
        scores.update({(scene, arm): row for arm, row in values.items()})
        measurements.extend((scene, row) for row in observed)
        print(f"{stage} {i}/{len(active_scenes)} scene {scene}", flush=True)
    if smoke:
        if not measurements or not all(
            abs(row[6] - row[7]) <= max(1e-7, row[6] * 1e-4) for _, row in measurements
        ):
            raise ValueError("Single-scene intervention dose mismatch")
        if stage == "P1":
            assert len(measurements) == 12
        print(f"{stage} smoke: {len(measurements)} equal-RMS interventions, {len(regions)} regional rows.")
        return
    work = pending(directory)
    write_csv(
        work / "scene_scores.csv",
        ("scene", "arm", *EVALUATION_FIELDS),
        ((scene, arm, *value[0], *value[1]) for (scene, arm), value in scores.items()),
    )
    write_csv(
        work / "internal_dose.csv", ("scene", *INTERNAL_FIELDS), ((scene, *row) for scene, row in measurements)
    )
    write_csv(
        work / "paired_comparison.csv",
        (
            "panel",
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
        comparisons(stage, scenes, scores, measurements),
    )
    write_csv(
        work / "arm_support.csv",
        ("arm", "scenes"),
        (
            (arm, sum((scene, arm) in scores for scene in scenes))
            for arm in sorted({name for _, members, _ in comparison_panels(stage) for name in members})
        ),
    )
    if stage == "P1":
        write_csv(
            work / "input_energy.csv",
            (
                "scene",
                "fused_entry_rms",
                "optical_entry_rms",
                "sar_entry_rms",
                "optical_direction_rms",
                "sar_direction_rms",
            ),
            energy,
        )
    else:
        write_csv(work / "regional_residual.csv", REGION_FIELDS, regions)
        write_csv(
            work / "regional_summary.csv",
            (
                "source",
                "region",
                "scenes",
                "valid_scenes",
                "valid_pixels",
                "ratio_mean",
                "ratio_median",
                "ratio_p90",
                "association_count",
                "spearman_ratio_vs_edge_transfer",
            ),
            missing_summary(regions),
        )
    publish(directory, work, protocol, (*SOURCES, *ADDITIONAL[stage]), scenes)


def gradients_stage(directory, inputs, ids, pairs, model, device, smoke):
    settings = objective_from_checkpoint(inputs)
    record = dict(inputs, stage="P3", training_updates=0, original_objective=settings)
    if not smoke and cached_report(directory, record):
        return
    rows, terms = [], []
    chosen = (ids[:1], pairs[:1]) if smoke else (ids, pairs)
    for i, (scene, pair) in enumerate(zip(*chosen), 1):
        measured, losses = gradient_scene(pair, model, device, settings)
        rows.extend((scene, *row) for row in measured)
        terms.append((scene, *losses))
        print(f"P3 {i}/{len(chosen[0])} scene {scene}", flush=True)
    if smoke:
        assert any(row[3] > 0.0 and row[4] > 0.0 for row in rows if row[1] == "decoder")
        assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
        print("P3 smoke: original objective decomposition and five frozen parameter groups verified.")
        return
    work = pending(directory)
    write_csv(
        work / "source_gradients.csv",
        ("scene", "group", "param_tensors", "norm_O", "norm_S", "cosine_OS", "S_over_O"),
        rows,
    )
    write_csv(
        work / "source_loss_terms.csv",
        (
            "scene",
            "intensity_O",
            "weighted_gradient_O",
            "weighted_reconstruction_O",
            "intensity_S",
            "weighted_gradient_S",
            "weighted_reconstruction_S",
        ),
        terms,
    )
    grouped = defaultdict(list)
    for row in rows:
        if row[5] is not None:
            grouped[row[1]].append(row)
    summaries = []
    for name, values in grouped.items():
        cos = np.asarray([row[5] for row in values], dtype=float)
        ratio = np.asarray([row[6] for row in values if row[6] is not None], dtype=float)
        ci = confidence_interval(cos)
        summaries.append(
            (
                name,
                len(values),
                float(cos.mean()),
                *(ci or (None, None)),
                float((cos < 0).mean()),
                float(np.median(ratio)) if len(ratio) else None,
            )
        )
    write_csv(
        work / "gradient_conflict_summary.csv",
        ("group", "scenes", "cosine_mean", "ci_low", "ci_high", "negative_fraction", "median_S_over_O"),
        summaries,
    )
    publish(directory, work, record, (*SOURCES, *ADDITIONAL["P3"]), ids)


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", *TARGETS))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stages = TARGETS if args.stage == "all" else (args.stage,)
    ids, pairs, record = lock("val32")
    references, hashes, summary = baseline_reference(ids, record)
    record["baseline_sources_sha256"] = hashes
    model = None
    for stage in stages:
        directory = ROOT / f"{stage.lower()}_val32"
        if stage == "P0":
            scope = dict(record, stage=stage, training_updates=0, baseline_metrics=summary)
            if args.smoke:
                print(f"P0 smoke: {len(references)} archived rows, locked val32/val200/val800 lineage.")
            elif not cached_report(directory, scope):
                publish(directory, pending(directory), scope, SOURCES, ids)
            continue
        if model is None:
            device = cuda_device(args.device)
            model = model_from(record, device)
        if stage == "P3":
            gradients_stage(directory, record, ids, pairs, model, device, args.smoke)
        else:
            intervene(stage, directory, record, ids, pairs, model, device, references, args.smoke)


if __name__ == "__main__":
    main()
