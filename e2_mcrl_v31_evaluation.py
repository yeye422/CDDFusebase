"""V3.1 fixed scoring, mechanism attribution and holdout verification."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import e2_mcrl_v31_diagnostics as d
import run_e2_mcrl_v2_pilot as v2
import run_e2_mcrl_v31_pilot as v3
from e2_mcrl_v31_loss import LOSS_FIELDS, MCRLV31Loss
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import digest_splits

c = d.common
reference, v1 = c.reference, c.v1
TARGETS = {"CC": .015, "MS_SSIM": .0075, "SSIM": .0025, "PSNR": .150}
FLOORS = dict(MI=4.52, FMI=.7090, VIF=.3958, Qabf=.8083, SCD=1.45)
NABF_CAP = .02826
VALIDATION_FIELDS = ("L_I", "L_G", *LOSS_FIELDS)
AMPLITUDE_RATE_FIELDS = tuple(f"{scale}_{side}_{key}" for scale in ("regional", "global")
                             for side in ("O", "S") for key in ("active", "gain"))
RADIOMETRY = (*c.RADIOMETRY, "interval_mean_deviation")


def historical_paths(config, archived):
    paths = c.historical_paths(config, archived)
    inherited = v2.protocol_for(config)
    direct_weight = v2.calibration(inherited)
    for arm in (d.H, d.HD):
        record = v2.epoch_record(arm, 1)
        run = record["protocol"]
        if (run["base"], run["lambda_r"], run["lambda_d"], run["calibration_sha256"]) != (
                inherited, v2.REL_WEIGHT, direct_weight if arm == d.HD else 0., sha256_file(v2.CALIBRATION)):
            raise ValueError(f"V2 checkpoint uses a different frozen training protocol: {arm}")
        paths[arm] = c.checkpoint_record(record)
    return paths


def output_path(stage, arm, epoch):
    root = v3.OUTPUT if epoch == 1 else v3.OUTPUT / "epoch_002"
    return root / (stage if arm == "all" else f"{stage}_{arm}")


def screening_evidence(arm, epoch, record, field):
    for selector in ("all", arm):
        root = output_path("val200", selector, epoch)
        if not (root / "result_checksums.json").exists():
            continue
        meta = read_json(root / "run_metadata.json")
        if (meta["split_manifest_sha256"] != sha256_file(reference.MANIFEST) or
                meta["checkpoints"].get(arm, {}).get("checkpoint_sha256") != record["checkpoint_sha256"] or
                arm not in meta["selected"]):
            continue
        proof = root / "v31_screening.json"
        sha = read_json(root / "result_checksums.json")["v31_screening.json"]
        if sha256_file(proof) != sha:
            raise ValueError(f"Corrupted screening evidence: {proof}")
        if read_json(proof)["candidates"][arm][field]:
            return dict(path=proof.as_posix(), sha256=sha)
    raise ValueError(f"Exact checkpoint needs qualifying val200 evidence for {field}: {arm}")


def heldout_data():
    ids200, _, _ = c.data("val200")
    ids1000, pairs, manifest = c.data("val1000")
    excluded = set(ids200)
    selected = [(name, pair) for name, pair in zip(ids1000, pairs) if name not in excluded]
    if len(selected) != 800 or not excluded.issubset(ids1000):
        raise ValueError("Frozen val200 must be a subset of val1000")
    ids, pairs = map(list, zip(*selected))
    parent = read_json(manifest)
    splits = {"train": [], "val": ids, "test": []}
    heldout = {key: parent[key] for key in ("dataset", "optical_dir", "sar_dir")}
    heldout.update(splits=splits, splits_sha256=digest_splits(splits), parent_manifest=manifest.as_posix(),
                   parent_manifest_sha256=sha256_file(manifest), excluded_manifest=reference.MANIFEST.as_posix(),
                   excluded_manifest_sha256=sha256_file(reference.MANIFEST), split_strategy="parent val minus fixed val200")
    return ids, pairs, (json.dumps(heldout, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def evaluate_scenes(paths, pairs, device, threshold, cached):
    metrics, losses, activation, rad = ({key: [] for key in paths} for _ in range(4))
    projection = []
    criterion, original = MCRLV31Loss().to(device), DirectFusionLosses().to(device)
    with torch.inference_mode():
        for arm, scene, optical, sar, f, o, s, valid in c.predictions(paths, pairs, device, threshold):
            _, i, g = original.fusion(o, s, f, valid, 10.)
            terms, rates = criterion(f, o, s, valid, diagnostics=True)
            losses[arm].append(v1.checked((i, g, *terms.values()), (scene,)))
            activation[arm].append(v1.checked(tuple(rates.values()), (scene,)))
            rad[arm].append((*c.radiometry(f, o, s, valid), float(terms["L_T"])))
            projection.extend(dict(model=arm, scene_id=scene, **row) for row in d.diagnostic_rows(criterion, f, o, s, valid))
            score = cached.get(arm, {}).get(scene)
            metrics[arm].append(score if score is not None else reference.score(c.quantize(f), optical, sar))
    return metrics, losses, activation, rad, projection


def comparisons(key, left, right, values, ids, *, fixed=False, common=None):
    return c.pair_metric(key, values, ids, left, right, fixed_ms=fixed, common=common)


def assess_special(arm, values, ids, formal, projection, rad_by_scene, epoch):
    pairs = {key: comparisons(key, d.H, arm, values, ids, fixed=True)
             for key in (*TARGETS, *FLOORS, "Nabf", "CC_O", "SSIM_O", "VIF_O")}
    coverage = reference.ms_screen_comparison(values["MS_SSIM"], ids, d.H, arm)
    gains = [key for key, threshold in TARGETS.items()
             if c.at_least(pairs[key]["delta"], threshold) and pairs[key]["ci95"] and pairs[key]["ci95"][0] > 0]
    near = [key for key, threshold in TARGETS.items() if c.at_least(pairs[key]["delta"], threshold / 2)]
    structure_safe = all(c.at_least(pairs[key]["delta"], -reference.SCREEN["structure_loss_tolerance"][key]) for key in TARGETS)
    fidelity = {key: c.at_least(pairs[key]["candidate"], bound) for key, bound in FLOORS.items()}
    fidelity["Nabf"] = c.at_most(pairs["Nabf"]["candidate"], NABF_CAP)
    optical_safe = (c.at_least(pairs["CC_O"]["delta"], -.015) and c.at_least(pairs["SSIM_O"]["delta"], -.0025)
                    and c.at_least(pairs["VIF_O"]["relative_pct"], -5.))
    passing = len(gains) >= 2 and structure_safe and all(fidelity.values()) and coverage["eligible"]
    combined = passing and (formal["mode_a_passed"] or formal["mode_b_passed"])
    resume = (epoch == 1 and not combined and all(fidelity.values()) and bool(gains) and len(near) >= 2
              and structure_safe and optical_safe and coverage["eligible"])
    comparison = "V3.1-A" if arm == "V3.1-AR" and "V3.1-A" in rad_by_scene else d.H
    by_model = {row["model"]: row for row in projection if (row["scale"], row["side"], row["stratum"]) ==
                ("regional", "O", "standard_ols")}
    low = {name: by_model.get(name, {}).get("low_fraction") for name in (d.H, arm)}
    if low[d.H] is not None and low[arm] is not None:
        low_change = low[arm] - low[d.H]
    else:
        low_change = None
    interval = {name: np.asarray([row[-1] for row in rad_by_scene[name]]) for name in (comparison, arm)}
    interval_delta = float((interval[arm] - interval[comparison]).mean())
    radiometric = {key: comparisons(key, comparison, arm, values, ids, fixed=True)
                   for key in ("PSNR", "SSIM")} if arm != "V3.1-A" else {}
    return dict(passed=passing, eligible_for_extension=combined, eligible_for_resume=resume,
                gains=gains, half_threshold_gains=near, structure_noninferior=structure_safe, fidelity=fidelity,
                optical_noninferior=optical_safe, ms_ssim_coverage=coverage, comparison=d.H, paired_metrics=pairs,
                mechanism=dict(conditional_optical_low_gain_fraction=low,
                               conditional_optical_low_gain_change=low_change, direct_optical_cc=pairs["CC_O"],
                               optical_ssim=pairs["SSIM_O"], optical_vif=pairs["VIF_O"],
                               radiometry_control=comparison, low_frequency_interval_deviation_change=interval_delta,
                               radiometry_psnr_ssim=radiometric,
                               separate_radiometry_attribution=arm == "V3.1-R" or comparison == "V3.1-A"))


def analyze(work, ids, results, selected, matched, projection, rad, epoch):
    values = {key: {name: np.array([(*a, *b)[i] for a, b, _ in rows], dtype=float) for name, rows in results.items()}
              for i, key in enumerate(c.previous.FIELDS)}
    common = {key: np.isfinite(list(v.values())).all(axis=0) for key, v in values.items()}
    official, special, coverage, all_rows, mechanism_rows = {}, {}, {}, [], []
    for arm in selected:
        formal = reference.assess_candidate(arm, values, common, ids, matched_control=matched, axes=c.previous.AXES)
        specialized = assess_special(arm, values, ids, formal, projection, rad, epoch)
        formal["continuation_signal"] = ("holdout_validation" if specialized["eligible_for_extension"]
                                         else "one_matched_round" if specialized["eligible_for_resume"] else "stop")
        official[arm], special[arm] = formal, specialized
        coverage[arm] = {key: reference.ms_screen_comparison(values[key], ids, matched, arm) for key in reference.MS_FIELDS}
        mechanisms = {"V3.1-A": (d.H,), "V3.1-AR": ("V3.1-A", d.HD), "V3.1-R": (d.H,)}[arm]
        for left in dict.fromkeys((matched, reference.E2, d.H, *reference.HISTORY, *mechanisms)):
            if left not in results:
                continue
            for key in values:
                stats = comparisons(key, left, arm, values, ids, fixed=True, common=common)
                all_rows.append((left, arm, key, stats["count"], stats["baseline"], stats["candidate"], stats["delta"],
                                 stats["relative_pct"], *(stats["ci95"] or (None, None))))
                if left in mechanisms:
                    stats = comparisons(key, left, arm, values, ids, fixed=True)
                    mechanism_rows.append((left, arm, key, stats["count"], stats["baseline"], stats["candidate"], stats["delta"],
                                           stats["relative_pct"], *(stats["ci95"] or (None, None))))
    fields = ("control", "candidate", "metric", "common_count", "control_mean", "candidate_mean", "candidate_minus_control",
              "relative_pct", "ci95_low", "ci95_high")
    write_csv(work / "paired_comparison.csv", fields, all_rows)
    write_csv(work / "mechanism_comparison.csv", fields, mechanism_rows)
    write_json(work / "screening.json", dict(protocol=reference.SCREEN, candidates=official))
    write_json(work / "v31_screening.json", dict(weak_targets=TARGETS, fidelity_floors=FLOORS, nabf_cap=NABF_CAP,
              optical_noninferiority=dict(CC_O_abs=.015, SSIM_O_abs=.0025, VIF_O_relative_pct=5.),
              candidates=special))
    write_json(work / "fixed_e2_ms_ssim_coverage.json", coverage)


def verified_suite(stage, selector, epoch, paths, ids, protocol):
    for name in dict.fromkeys((selector, "all")):
        root = output_path(stage, name, epoch)
        if not (root / "result_checksums.json").exists():
            continue
        meta = read_json(root / "run_metadata.json")
        if (set(paths) - set(meta["checkpoints"]) or meta["scene_ids"] != ids or
            any(meta["checkpoints"][key]["checkpoint_sha256"] != record["checkpoint_sha256"]
                for key, record in paths.items()) or any(meta[key] != protocol[key] for key in
                ("device", "metric_profile", "inference_precision", "output_policy", "v31_loss_sha256", "v31_evaluation_sha256"))):
            continue
        if c.revision_checked(root, {k: v for k, v in meta.items() if k not in ("protocol_sha256", "git_head")}):
            return root
    raise ValueError(f"Complete compatible {stage} results are required before reporting val1000")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def merge_suites(roots, paths, ids):
    def panel(file, fields):
        values = {}
        for root in roots:
            for row in csv_rows(root / file):
                values[row["method"], row["image"]] = tuple(float(row[key]) if row[key] else None for key in fields)
        return {arm: [values[arm, scene] for scene in ids] for arm in paths}

    official = panel("metrics.csv", reference.METRICS)
    sources = panel("sourcewise.csv", v1.matched.PAIR_FIELDS)
    results = {arm: [(a, b, ()) for a, b in zip(official[arm], sources[arm])] for arm in paths}
    projection = []
    for root in roots:
        for row in csv_rows(root / "joint_projection_statistics.csv"):
            if row["model"] not in paths:
                continue
            for key in ("beta", "conditional_gain", "residual_variance", "energy_ratio", "complement", "direct", "rho_os"):
                row[key] = float(row[key]) if row[key] else None
            for key in ("block", "pixels"):
                row[key] = int(row[key])
            row["ols"] = row["ols"] == "True"
            row["amplitude_active"] = row["amplitude_active"] == "True"
            projection.append(row)
    return (results, panel("validation_losses.csv", VALIDATION_FIELDS), panel("training_scale_activation.csv", AMPLITUDE_RATE_FIELDS),
            panel("radiometric_statistics.csv", RADIOMETRY), projection)


def validate(stage, arm, selected, epoch, config, paths, device, training):
    needed = list(selected)
    if "V3.1-AR" in selected and "V3.1-A" not in needed and (v3.epoch_folder("V3.1-A", epoch) / "run_metadata.json").exists():
        needed.append("V3.1-A")
    try:
        candidates = {name: v3.epoch_record(name, epoch) for name in needed}
    except FileNotFoundError as error:
        raise ValueError(f"Missing completed checkpoint among {needed} for epoch {epoch}") from error
    selection, p0_sha = v3.p0_selection()
    calibration = v3.load_calibration(training)
    calibration_sha = sha256_file(v3.CALIBRATION)
    for name, record in candidates.items():
        run = record["protocol"]
        if (name not in selection or run["base"] != training or run["calibration_sha256"] != calibration_sha
            or run["lambda_a"] != (0. if name == "V3.1-R" else calibration["lambda_a"])
            or run["lambda_r"] != v2.REL_WEIGHT or run["p0_screening_sha256"] != p0_sha):
            raise ValueError(f"V3.1 checkpoint provenance differs from the frozen protocol: {name}")
    paths = dict(paths)
    matched = c.FT_R1 if epoch == 1 else c.FT_R2
    if epoch == 1:
        del paths[c.FT_R2]
    else:
        control = v1.read_epoch("E2-FT", 2)["protocol"]
        if any(any(record["protocol"][key] != control[key] for key in ("epoch", "seed", "train_order_sha256", "gradient_weight"))
               for record in candidates.values()):
            raise ValueError("V3.1 and E2-FT second-round protocols differ")
    paths.update({name: c.checkpoint_record(record) for name, record in candidates.items()})
    evidence = ({name: screening_evidence(name, epoch, candidates[name], "eligible_for_extension") for name in selected}
                if stage != "val200" else {})
    root = output_path(stage, arm, epoch)
    ids, pairs, manifest = c.data("val1000" if stage != "val200" else "val200")
    heldout_manifest = None
    if stage == "val800":
        ids, pairs, heldout_manifest = heldout_data()
    source = dict(v31_loss_sha256=sha256_file(Path("e2_mcrl_v31_loss.py")),
                  v31_evaluation_sha256=sha256_file(Path(__file__)),
                  v31_diagnostics_sha256=sha256_file(Path("e2_mcrl_v31_diagnostics.py")))
    protocol = c.protocol_for(stage, config, paths, ids, manifest, device, epoch=epoch, selected=selected,
                   matched_control=matched, screening_evidence=evidence, p0_screening_sha256=p0_sha,
                   calibration_sha256=calibration_sha, **source)
    if heldout_manifest is not None:
        protocol.update(split_manifest=(root / "heldout_manifest.json").as_posix(),
                        split_manifest_sha256=hashlib.sha256(heldout_manifest).hexdigest())
    if stage == "val1000":
        ids200, _, _ = c.data("val200")
        ids800, _, _ = heldout_data()
        roots = (verified_suite("val200", arm, epoch, paths, ids200, protocol),
                 verified_suite("val800", arm, epoch, paths, ids800, protocol))
        protocol["merged_archives"] = {item.as_posix(): sha256_file(item / "result_checksums.json") for item in roots}
        cache = {}
    else:
        cache, used = c.archived_metrics(paths, protocol)
        fixed_ids, _, _ = c.data("val200")
        v2_root = v2.OUTPUT / "val200"
        cache.update(c.reuse_archive(v2_root, fixed_ids, {d.H: d.H, d.HD: d.HD}, paths, protocol))
        used[v2_root.as_posix()] = {f: sha256_file(v2_root / f) for f in ("run_metadata.json", "result_checksums.json")}
        protocol["reference_metric_archives"] = used
    if not c.revision_checked(root, protocol):
        work = v1.pending(root)
        if heldout_manifest is not None:
            (work / "heldout_manifest.json").write_bytes(heldout_manifest)
        results, losses, activation, rad, projection = (merge_suites(roots, paths, ids) if stage == "val1000" else
            evaluate_scenes(paths, pairs, device, protocol["sar_invalid_threshold"], cache))
        for name in results:
            (work / name).mkdir()
        summary = summarize(work, ids, results, (), diagnostic_fields=(), source_metrics=v1.matched.PAIR_FIELDS)
        for file, fields, cols in (("metrics.csv", reference.METRICS, 0), ("sourcewise.csv", v1.matched.PAIR_FIELDS, 1)):
            c.previous.write_panel(work / file, ids, fields, {name: [row[cols] for row in rows] for name, rows in results.items()})
        c.previous.write_panel(work / "validation_losses.csv", ids, VALIDATION_FIELDS, losses)
        c.previous.write_panel(work / "training_scale_activation.csv", ids, AMPLITUDE_RATE_FIELDS, activation)
        c.previous.write_panel(work / "radiometric_statistics.csv", ids, RADIOMETRY, rad)
        d.write_diagnostics(work, projection)
        analyze(work, ids, results, selected, matched, d.diagnostic_summary(projection), rad, epoch)
        write_json(work / "registry_metrics.json", summary)
        c.publish(work, root, protocol)
    group = f"{v3.GROUP}-{root.relative_to(v3.OUTPUT).as_posix().upper().replace('/', '-')}"
    summary = root / "registry_metrics.json"
    register_many_safely([dict(id=f"{group}-{name}", comparable_group=group, dataset="QXS-SAROPT", split="val",
        offset=0, sample_count=len(ids), task="fusion", status="development_validation", method=name,
        result_dir=(root / name).as_posix(), metadata_path=(root / "run_metadata.json").as_posix(),
        raw_metrics=(root / name / "metrics.csv").as_posix(), split_manifest=protocol["split_manifest"],
        split_manifest_sha256=protocol["split_manifest_sha256"], **paths[name], metric_profile=reference.DEFAULT_PROFILE,
        output_policy=v1.matched.POLICY, metrics=metrics,
        metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [name, key] for key in metrics}))
        for name, metrics in read_json(summary).items()])
    print(root, flush=True)
