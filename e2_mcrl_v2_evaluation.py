"""Fixed QXS diagnostics, matched validation and screening for MCRL-V2."""

import csv
from pathlib import Path

import numpy as np
import torch

import e2_drpr_evaluation as reference
import e2_mcrl_evaluation as previous
import run_e2_mcrl_pilot as v1
import run_e2_mcrl_v2_pilot as v2
from e2_mcrl_v2_loss import (ACTIVATIONS, EPS, LOSS_FIELDS, MARGIN_RHO, MCRLV2Loss,
                             SCALES, SIDES, activation_rates, region_statistics)
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file

V1_R1, V1_R2 = "V1-Rel-R1", "V1-Rel-R2"
FT_R1, FT_R2 = "E2-FT", "E2-FT-R2"
VALIDATION_FIELDS = ("L_I", "L_G", *LOSS_FIELDS)
RATE_FIELDS = tuple(f"{scale}_{key}_{suffix}" for scale in SCALES for suffix in ("rate", "weighted")
                    for key in ACTIVATIONS)
RADIOMETRY = ("upper_fraction", "lower_fraction", "upper_mean_excess", "lower_mean_excess", "near_upper_fraction",
              "output_mean", "output_sd", "output_saturation", "valid_fraction")
HD_TARGETS = {"CC": .015, "MS_SSIM": .0075, "SSIM": .0025}
H_TARGETS = {"SCD": 1.45, "MI": 4.52, "Nabf": .02421}


def checkpoint_record(record):
    checkpoint = Path(record["checkpoint"])
    metadata = checkpoint.parent / "run_metadata.json"
    return dict(checkpoint=checkpoint.as_posix(), checkpoint_sha256=record["checkpoint_sha256"],
                training_metadata=metadata.as_posix(), training_metadata_sha256=sha256_file(metadata))


def historical_paths(config, archived):
    paths = reference.evaluation_paths((), config, archived)
    paths.update({V1_R1: checkpoint_record(v1.read_epoch("E2-Rel", 1)),
                  V1_R2: checkpoint_record(v1.read_epoch("E2-Rel", 2)),
                  FT_R2: checkpoint_record(v1.read_epoch("E2-FT", 2))})
    return paths


def data(stage):
    locked = reference.lock_validation()
    splits, _ = v1.manifest_pairs(v1.matched.DATA, v1.matched.MANIFEST)
    pool = {pair[0].stem: pair for pair in splits["val"]}
    if stage == "val1000":
        return list(pool), list(pool.values()), v1.matched.MANIFEST
    ids = locked["splits"]["val"]
    return ids, [pool[scene] for scene in ids], reference.MANIFEST


def protocol_for(stage, config, paths, ids, manifest, device, **extras):
    files = ("e2_mcrl_v2_evaluation.py", "e2_mcrl_v2_loss.py", "e2_mcrl_loss.py", "e2_drpr_evaluation.py",
             "run_e2_iccr_screen.py", "run_dpca_sourcewise.py", "run_dcfd_frozen.py", "rjrf_evaluation.py",
             "e2_mcrl_evaluation.py", "run_e2_aspr_pilot.py", "train_direct_fusion.py",
             "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")
    return dict(stage=stage, checkpoints=paths, scene_ids=ids, split_manifest=manifest.as_posix(),
                split_manifest_sha256=sha256_file(manifest), device=device_identity(device),
                metric_profile=reference.DEFAULT_PROFILE, inference_precision="fp32", output_policy=v1.matched.POLICY,
                evaluation_source_sha256={name: sha256_file(Path(name)) for name in files},
                sar_invalid_threshold=config["dataset_config"]["invalid_threshold"],
                r6_optical_mix=reference.COMPLEMENT[reference.R6], **extras)


def reuse_archive(root, ids, aliases, paths, protocol):
    meta = read_json(root / "run_metadata.json")
    fields = ("metric_profile", "inference_precision", "output_policy", "device", "r6_optical_mix")
    if any(meta[key] != protocol[key] for key in fields) or meta["split_manifest_sha256"] != sha256_file(reference.MANIFEST):
        raise ValueError(f"Archive metric protocol mismatch: {root}")
    scoring_files = ("e2_drpr_evaluation.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py", "run_dcfd_frozen.py",
                     "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")
    current_sources = {key: protocol["evaluation_source_sha256"][key] for key in scoring_files}
    saved_sources = {key: meta["evaluation_source_sha256"].get(key) for key in scoring_files}
    if not reference.same_scoring_sources(saved_sources, current_sources):
        raise ValueError(f"Archive scoring sources changed: {root}")
    if meta["scene_ids"] != ids:
        raise ValueError(f"Archive scene order mismatch: {root}")
    checksums = read_json(root / "result_checksums.json")
    result = {}
    for new, old in aliases.items():
        if any(meta["checkpoints"][old].get(key) != paths[new][key] for key in ("checkpoint", "checkpoint_sha256")):
            raise ValueError(f"Archive checkpoint mismatch: {root}/{old}")
        parts = []
        for file, fields in (("metrics.csv", reference.METRICS), ("diagnostics.csv", v1.matched.PAIR_FIELDS)):
            name = f"{old}/{file}"
            if sha256_file(root / name) != checksums[name]:
                raise ValueError(f"Archive CSV hash mismatch: {root / name}")
            with (root / name).open(encoding="utf-8-sig", newline="") as handle:
                rows = [row for row in csv.DictReader(handle) if row["image"] not in ("mean", "std")]
            if [row["image"] for row in rows] != ids:
                raise ValueError(f"Archive scene order mismatch: {root / name}")
            parts.append([tuple(float(row[key]) for key in fields) for row in rows])
        result[new] = {scene: (metric, sources, ()) for scene, metric, sources in zip(ids, *parts)}
    return result


def archived_metrics(paths, protocol):
    ids = reference.lock_validation()["splits"]["val"]
    round1 = {key: key for key in reference.CONTROLS}
    round1[V1_R1] = "E2-Rel"
    round2 = {V1_R2: "E2-Rel", FT_R2: "E2-FT@E002"}
    sources = ((v1.OUTPUT / "val200", round1), (v1.OUTPUT / "epoch_002/val200", round2))
    cache, evidence = {}, {}
    for root, aliases in sources:
        aliases = {key: value for key, value in aliases.items() if key in paths}
        if aliases:
            cache.update(reuse_archive(root, ids, aliases, paths, protocol))
            evidence[root.as_posix()] = {file: sha256_file(root / file)
                                        for file in ("run_metadata.json", "result_checksums.json")}
    return cache, evidence


@torch.inference_mode()
def predictions(paths, pairs, device, threshold):
    for arm, record in paths.items():
        model = reference.get_model(arm, record["checkpoint"], device)
        for index, pair in enumerate(pairs, 1):
            _, sar, ycc, (o, s) = source_pair(pair, device)
            valid = torch.as_tensor(sar > threshold, device=device)[None, None]
            with torch.autocast(device.type, enabled=False):
                fused = model(o, s)
                if arm == reference.R6:
                    fused = torch.lerp(fused, o, reference.COMPLEMENT[arm])
            yield arm, pair[0].stem, ycc[:, :, 0], sar, fused, o, s, valid
            if index == 1 or index % 25 == 0:
                print(f"{arm}: {index}/{len(pairs)}", flush=True)
        del model


def radiometry(fused, o, s, valid):
    """Envelope uses valid optical/SAR pairs. Output moments use the whole image."""
    high, low = fused - torch.maximum(o, s), torch.minimum(o, s) - fused
    count = valid.sum()
    if not bool(count):
        envelope = [None] * 5
    else:
        values = ((high > 0) & valid, (low > 0) & valid, torch.where(valid, high.clamp_min(0), 0.),
                  torch.where(valid, low.clamp_min(0), 0.), (high.abs() < 2/255) & valid)
        envelope = (torch.stack([value.sum() for value in values]) / count).tolist()
    output = v1.radiometry(float(fused.sum()), float(fused.square().sum()),
                           int(((fused <= 0) | (fused >= 1)).sum()), fused.numel())
    return (*envelope, *output.values(), float(valid.float().mean()))


def revision_checked(root, protocol):
    if not root.exists():
        return False
    if read_json(root / "run_metadata.json")["protocol_sha256"] != v1.digest(protocol):
        raise FileExistsError(f"Output uses a different protocol: {root}")
    for file, checksum in read_json(root / "result_checksums.json").items():
        if sha256_file(root / file) != checksum:
            raise ValueError(f"Output checksum mismatch: {root / file}")
    return True


def publish(work, root, protocol):
    write_json(work / "run_metadata.json", dict(protocol, git_head=v1.code_version(), protocol_sha256=v1.digest(protocol)))
    write_json(work / "result_checksums.json", {file.relative_to(work).as_posix(): sha256_file(file)
               for file in sorted(work.rglob("*")) if file.is_file()})
    work.rename(root)


def mean(values):
    finite = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def diagnostic_scene(relations, fused, o, s, valid):
    native = tuple(image.flatten(1).unsqueeze(1) for image in (fused, o, s, valid))
    for scale, domain in zip(("native", *SCALES), (native, *relations.domains(fused, o, s, valid))):
        stats = region_statistics(*domain, direct_grad=False)
        arrays = {k: stats[k][0].cpu().numpy() for k in ("count", "eligible", "margin", "source_corr", "q", "complement", "direct")}
        residuals = [[tensor[0].cpu().numpy() for tensor in source] for source in stats["residuals"]]
        for index in np.flatnonzero(arrays["eligible"]):
            for i, side in enumerate(SIDES):
                vr, vs, covariance = (values[index] for values in residuals[i])
                yield dict(scale=scale, block=int(index), side=side, pixels=int(arrays["count"][index]),
                           beta=float(covariance / (vs + EPS)),
                           amplitude=float(np.sqrt(vr / vs)) if vs > EPS else None,
                           complement=float(arrays["complement"][index, i]), direct=float(arrays["direct"][index, i]),
                           q=float(arrays["q"][index, i]), source_corr=float(arrays["source_corr"][index]),
                           margin=float(arrays["margin"][index]))


def diagnostics_summary(region_rows, envelope_rows):
    scene_groups, scene_rates = {}, {}
    for row in region_rows:
        key = (row["model"], row["scale"], row["side"], row["scene_id"])
        scene_groups.setdefault(key, []).append(row)
    per_scene, projection_groups = [], {}
    for (model, scale, side, scene), rows in scene_groups.items():
        projected = [r for r in rows if r["complement"] >= MARGIN_RHO]
        low_projection = [r for r in projected if r["beta"] < .35]
        other_projection = [r for r in projected if r["beta"] >= .35]
        summary = (len(low_projection) / len(projected) if projected else None,
                   mean(r["direct"] for r in low_projection), mean(r["direct"] for r in other_projection),
                   mean(r["beta"] for r in rows), mean(r["amplitude"] for r in rows),
                   mean(r["direct"] < r["margin"] for r in low_projection),
                   mean(r["direct"] < r["margin"] for r in other_projection))
        projection_groups.setdefault((model, scale, side), []).append(summary)
        for objective, column in (("sat", "complement"), ("direct", "direct")):
            flags = [r[column] < (MARGIN_RHO if objective == "sat" else r["margin"]) for r in rows]
            weighted = sum(r["q"] * flag for r, flag in zip(rows, flags)) / (sum(r["q"] for r in rows) + 1e-12)
            rate = float(np.mean(flags))
            per_scene.append((model, scene, scale, side, objective, len(rows), rate, weighted))
            scene_rates.setdefault((model, scale, side, objective), []).append((rate, weighted))
    projection = [dict(model=m, scale=s, side=side, scenes=len(rows),
                       eligible_projection_scenes=sum(row[0] is not None for row in rows),
                       low_gain_given_high_correlation=mean(row[0] for row in rows),
                       direct_corr_low_gain=mean(row[1] for row in rows), direct_corr_other_high_corr=mean(row[2] for row in rows),
                       projection_gain=mean(row[3] for row in rows), amplitude_ratio=mean(row[4] for row in rows),
                       direct_activation_low_gain=mean(row[5] for row in rows),
                       direct_activation_other_high_corr=mean(row[6] for row in rows))
                  for (m, s, side), rows in projection_groups.items()]
    activation = [dict(model=m, scale=s, side=side, objective=o, scenes=len(rows), ordinary=mean(r[0] for r in rows),
                       weighted=mean(r[1] for r in rows)) for (m, s, side, o), rows in scene_rates.items()]
    radiometric = {model: dict(zip(RADIOMETRY, (mean(row[i] for row in rows) for i in range(len(RADIOMETRY)))))
                   for model, rows in envelope_rows.items()}
    return per_scene, dict(projection=projection, hinge_activation=activation, radiometric_envelope=radiometric)


def register_diagnostics(root, protocol):
    source = root / "summary.json"
    envelopes = read_json(source)["radiometric_envelope"]
    group = f"{v2.GROUP}-P0-DIAGNOSTICS"
    entries = []
    for arm, record in protocol["checkpoints"].items():
        metrics = {key: value for key, value in envelopes[arm].items() if value is not None}
        entries.append(dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", method=arm,
            split="val", offset=0, sample_count=len(protocol["scene_ids"]), task="diagnostic",
            status="diagnostic_fixed_subset", result_dir=root.as_posix(), metadata_path=(root / "run_metadata.json").as_posix(),
            raw_metrics=(root / "radiometric_envelope.csv").as_posix(), split_manifest=protocol["split_manifest"],
            split_manifest_sha256=protocol["split_manifest_sha256"], **record,
            metric_profile="mcrl_v2_projection_diagnostics", output_policy="fp32_raw", metrics=metrics,
            metric_source=dict(type="json_paths", path=source.as_posix(),
                               paths={key: ["radiometric_envelope", arm, key] for key in metrics})))
    register_many_safely(entries)


@torch.inference_mode()
def diagnose(config, archived, device):
    paths = historical_paths(config, archived)
    paths = {arm: paths[arm] for arm in (reference.E2, FT_R1, FT_R2, V1_R1, V1_R2)}
    ids, pairs, manifest = data("diagnose")
    protocol = protocol_for("diagnose", config, paths, ids, manifest, device, projection_diagnostic_threshold=.35)
    root = v2.OUTPUT / "p0_diagnostics"
    if revision_checked(root, protocol):
        register_diagnostics(root, protocol)
        print(root, flush=True)
        return
    work = v1.pending(root)
    relation = MCRLV2Loss().to(device)
    region_rows, envelope = [], {arm: [] for arm in paths}
    for arm, scene, _, _, fused, o, s, valid in predictions(paths, pairs, device, protocol["sar_invalid_threshold"]):
        region_rows.extend(dict(model=arm, scene_id=scene, **row) for row in diagnostic_scene(relation, fused, o, s, valid))
        envelope[arm].append(radiometry(fused, o, s, valid))
    identity = ("model", "scene_id", "scale", "block", "side", "pixels")
    for file, fields in (("projection_gain.csv", ("beta",)), ("residual_amplitude.csv", ("amplitude",)),
                         ("joint_relation_statistics.csv", ("complement", "direct", "source_corr", "margin", "q", "beta", "amplitude"))):
        write_csv(work / file, (*identity, *fields), ([row[key] for key in (*identity, *fields)] for row in region_rows))
    per_scene, summary = diagnostics_summary(region_rows, envelope)
    write_csv(work / "hinge_activation.csv",
              ("model", "scene_id", "scale", "side", "objective", "regions", "ordinary", "weighted"), per_scene)
    previous.write_panel(work / "radiometric_envelope.csv", ids, RADIOMETRY, envelope)
    write_json(work / "summary.json", summary)
    publish(work, root, protocol)
    register_diagnostics(root, protocol)
    print(root, flush=True)


def score_panel(paths, pairs, device, threshold, cached):
    results = {arm: [] for arm in paths}
    losses, activation, radiometric = ({arm: [] for arm in paths} for _ in range(3))
    relation, original = MCRLV2Loss().to(device), DirectFusionLosses().to(device)
    with torch.inference_mode():
        for arm, scene, optical, sar, fused, o, s, valid in predictions(paths, pairs, device, threshold):
            _, intensity, gradient = original.fusion(o, s, fused, valid, 10.)
            components, rates = relation(fused, o, s, valid, diagnostics=True)
            losses[arm].append(v1.checked((intensity, gradient, *components.values()), (scene,)))
            activation[arm].append(v1.checked(tuple(rates.values()), (scene,)))
            radiometric[arm].append(radiometry(fused, o, s, valid))
            row = cached.get(arm, {}).get(scene)
            results[arm].append(row if row is not None else reference.score(quantize(fused), optical, sar))
    return results, losses, activation, radiometric


def pair_metric(key, values, ids, left, right, *, fixed_ms=False, common=None):
    series = values[key]
    if key in reference.MS_FIELDS and fixed_ms:
        return reference.ms_screen_comparison(series, ids, left, right)["stats"]
    mask = (np.isfinite(series[left]) & np.isfinite(series[right])) if common is None else common[key]
    return paired_stats(series, mask, left, right)


def at_least(value, bound):
    return value is not None and value >= bound


def at_most(value, bound):
    return value is not None and value <= bound


def specialty(arm, values, ids, v1_control, screen):
    baseline = v1_control if arm == "V2-H" else "V2-H"
    pairs = {key: pair_metric(key, values, ids, baseline, arm, fixed_ms=True)
             for key in ("CC", "MS_SSIM", "SSIM", "SCD", "MI", "FMI", "VIF", "Qabf", "Nabf")}
    coverage = reference.ms_screen_comparison(values["MS_SSIM"], ids, baseline, arm)
    if arm == "V2-H":
        fidelity = {key: at_least(screen["retention"][key]["relative_pct"], 100 * (reference.RETENTION[key] - 1))
                    for key in ("FMI", "VIF", "Qabf")}
        gates = dict(SCD=at_least(pairs["SCD"]["candidate"], H_TARGETS["SCD"]), MI=at_least(pairs["MI"]["candidate"], H_TARGETS["MI"]),
                     Nabf=at_most(pairs["Nabf"]["candidate"], H_TARGETS["Nabf"]),
                     **{key: at_least(pairs[key]["delta"], -reference.SCREEN["structure_loss_tolerance"][key])
                        for key in ("CC", "MS_SSIM")}, **fidelity)
        threshold = dict(absolute_targets=H_TARGETS, cc_ms_tolerance={key: reference.SCREEN["structure_loss_tolerance"][key]
                         for key in ("CC", "MS_SSIM")}, parent_minimum_retention=reference.RETENTION)
    else:
        fidelity = {key: at_least(pairs[key]["relative_pct"], -3.) for key in reference.RETENTION}
        gains = {key: at_least(pairs[key]["delta"], target) for key, target in HD_TARGETS.items()}
        gates = dict(two_structure_gains=sum(gains.values()) >= 2, **fidelity,
                     Nabf=at_most(pairs["Nabf"]["delta"], reference.SCREEN["nabf_max_increase"]))
        threshold = dict(structure_targets=HD_TARGETS, achieved_structure_gains=gains,
                         maximum_relative_fidelity_loss_pct=3., maximum_nabf_increase=.010)
    gates["ms_ssim_coverage"] = coverage["eligible"]
    return dict(control=baseline, passed=all(gates.values()), thresholds=threshold, checks=gates,
                paired_metrics=pairs, ms_ssim_coverage=coverage)


def non_scd_history(screen):
    return [name for name, row in screen["historical_frontier"].items() if row["passed"] and any(
        key != "SCD" and at_least(stat["delta"], reference.TARGETS[key]) and stat["ci95"] and stat["ci95"][0] > 0
        for key, stat in row["structure"].items())]


def analyze(work, ids, results, candidates, matched_control, v1_control):
    values = {key: {arm: np.asarray([(*aggregate, *source)[i] for aggregate, source, _ in rows], dtype=float)
                    for arm, rows in results.items()} for i, key in enumerate(previous.FIELDS)}
    common = {key: np.isfinite(list(vector.values())).all(axis=0) for key, vector in values.items()}
    coverage, screens, special, contrasts = {}, {}, {}, []
    for arm in candidates:
        screen = reference.assess_candidate(arm, values, common, ids, matched_control=matched_control, axes=previous.AXES)
        screening = specialty(arm, values, ids, v1_control, screen)
        qualifying = non_scd_history(screen)
        signal = ("mode_a" if screen["mode_a_passed"] else "mode_b_with_non_scd_structure_gain" if qualifying
                  else "manual_review_scd_or_information_only" if screen["mode_b_passed"] else "no_formal_signal")
        screen.update(continuation_signal=signal, mode_b_non_scd_structure_controls=qualifying)
        screening["eligible_for_val1000"] = bool(screen["mode_a_passed"] or (qualifying and screening["passed"]))
        screens[arm], special[arm] = screen, screening
        coverage[arm] = {}
        for key in reference.MS_FIELDS:
            vector = values[key]
            info = reference.ms_screen_comparison(vector, ids, matched_control, arm)
            coverage[arm][key] = dict(info, parent_valid_count=int(np.isfinite(vector[reference.E2]).sum()),
                                      control_valid_count=int(np.isfinite(vector[matched_control]).sum()),
                                      candidate_valid_count=int(np.isfinite(vector[arm]).sum()))
        baselines = (matched_control, reference.E2, *reference.HISTORY, v1_control)
        if arm == "V2-HD":
            baselines += ("V2-H",)
        contrasts.extend((baseline, arm) for baseline in dict.fromkeys(baselines))
    fields = ("control", "candidate", "metric", "common_count", "control_mean", "candidate_mean", "candidate_minus_control",
              "relative_pct", "ci95_low", "ci95_high")
    mechanisms = {(v1_control, "V2-H"), ("V2-H", "V2-HD"), (matched_control, "V2-HD"), (v1_control, "V2-HD")}
    paired_rows, mechanism_rows = [], []
    for left, right in contrasts:
        for key in values:
            stats = pair_metric(key, values, ids, left, right, fixed_ms=True, common=common)
            paired_rows.append((left, right, key, stats["count"], stats["baseline"], stats["candidate"], stats["delta"],
                                stats["relative_pct"], *(stats["ci95"] or (None, None))))
            if (left, right) in mechanisms:
                stats = pair_metric(key, values, ids, left, right)
                mechanism_rows.append((left, right, key, stats["count"], stats["baseline"], stats["candidate"], stats["delta"],
                                       stats["relative_pct"], *(stats["ci95"] or (None, None))))
    write_csv(work / "paired_comparison.csv", fields, paired_rows)
    write_csv(work / "mechanism_comparison.csv", fields, mechanism_rows)
    write_json(work / "screening.json", dict(protocol=dict(reference.SCREEN, axes=[list(axis) for axis in previous.AXES]), candidates=screens))
    write_json(work / "v2_screening.json", dict(candidates=special))
    write_json(work / "fixed_e2_ms_ssim_coverage.json", coverage)


def output_path(stage, arm, epoch):
    root = v2.OUTPUT if epoch == 1 else v2.OUTPUT / "epoch_002"
    return root / (stage if arm == "all" else f"{stage}_{arm}")


def extension_evidence(candidates, epoch):
    evidence = {}
    for name, record in candidates.items():
        for selector in ("all", name):
            root = output_path("val200", selector, epoch)
            if not (root / "result_checksums.json").exists():
                continue
            metadata = read_json(root / "run_metadata.json")
            if (metadata["checkpoints"].get(name, {}).get("checkpoint_sha256") != record["checkpoint_sha256"] or
                    metadata["split_manifest_sha256"] != sha256_file(reference.MANIFEST)):
                continue
            checksums = read_json(root / "result_checksums.json")
            file = root / "v2_screening.json"
            if sha256_file(file) != checksums["v2_screening.json"]:
                raise ValueError(f"Corrupted screening evidence: {file}")
            if read_json(file)["candidates"][name]["eligible_for_val1000"]:
                evidence[name] = dict(path=file.as_posix(), sha256=checksums["v2_screening.json"])
                break
        if name not in evidence:
            raise ValueError(f"Qualifying fixed-val200 screening is required for this checkpoint: {name}")
    return evidence


def validate(stage, arm, epoch, config, archived, device, training):
    selected = v2.ARMS if arm == "all" else (arm,)
    needed = tuple(dict.fromkeys((*selected, "V2-H"))) if "V2-HD" in selected else selected
    try:
        records = {name: v2.epoch_record(name, epoch) for name in needed}
    except FileNotFoundError as error:
        raise ValueError(f"Evaluation needs completed checkpoints for {', '.join(needed)} at epoch {epoch}") from error
    weight = v2.calibration(training)
    calibration_sha = sha256_file(v2.CALIBRATION)
    for name, record in records.items():
        run = record["protocol"]
        if (run["base"], run["calibration_sha256"], run["lambda_r"], run["lambda_d"]) != (
                training, calibration_sha, v2.REL_WEIGHT, weight if name == "V2-HD" else 0.):
            raise ValueError(f"Checkpoint provenance does not match frozen V2 calibration: {name}")
    paths = historical_paths(config, archived)
    if epoch == 1:
        del paths[FT_R2]
    else:
        for arm_name, control in ((FT_R2, "E2-FT"), (V1_R2, "E2-Rel")):
            old = v1.read_epoch(control, 2)["protocol"]
            for record in records.values():
                new = record["protocol"]
                if (old["base"]["matched_training"] != config or any(old[key] != new[key]
                        for key in ("seed", "epoch", "train_order_sha256")) or old["gradient_weight"] != 10.):
                    raise ValueError(f"V1 and V2 continuation protocols differ: {arm_name}")
    paths.update({name: checkpoint_record(record) for name, record in records.items()})
    ids, pairs, manifest = data(stage)
    matched_control, v1_control = (FT_R1, V1_R1) if epoch == 1 else (FT_R2, V1_R2)
    evidence = extension_evidence({name: records[name] for name in selected}, epoch) if stage == "val1000" else {}
    protocol = protocol_for(stage, config, paths, ids, manifest, device, epoch=epoch, selected=list(selected),
                            matched_control=matched_control, mechanism_control=v1_control,
                            val200_evidence=evidence, calibration_sha256=calibration_sha)
    cache, archive_evidence = archived_metrics(paths, protocol)
    protocol["reference_metric_archives"] = archive_evidence
    root = output_path(stage, arm, epoch)
    if not revision_checked(root, protocol):
        work = v1.pending(root)
        results, losses, activation, radiometric = score_panel(paths, pairs, device, protocol["sar_invalid_threshold"], cache)
        for name in results:
            (work / name).mkdir()
        summaries = summarize(work, ids, results, (), diagnostic_fields=(), source_metrics=v1.matched.PAIR_FIELDS)
        previous.write_panel(work / "metrics.csv", ids, reference.METRICS,
                             {name: [row[0] for row in rows] for name, rows in results.items()})
        previous.write_panel(work / "sourcewise.csv", ids, v1.matched.PAIR_FIELDS,
                             {name: [row[1] for row in rows] for name, rows in results.items()})
        previous.write_panel(work / "validation_losses.csv", ids, VALIDATION_FIELDS, losses)
        previous.write_panel(work / "hinge_activation.csv", ids, RATE_FIELDS, activation)
        previous.write_panel(work / "radiometric_statistics.csv", ids, RADIOMETRY, radiometric)
        analyze(work, ids, results, selected, matched_control, v1_control)
        write_json(work / "registry_metrics.json", summaries)
        publish(work, root, protocol)
    group = f"{v2.GROUP}-{root.relative_to(v2.OUTPUT).as_posix().upper().replace('/', '-')}"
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
