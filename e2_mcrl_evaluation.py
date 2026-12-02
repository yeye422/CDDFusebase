"""Fixed QXS validation, paired screening and factorial analysis for MCRL-V1."""

from pathlib import Path

import numpy as np
import torch

import e2_drpr_evaluation as reference
import run_e2_gradient_weight_pilot as matched
from e2_mcrl_loss import MCRLLoss
from e2_mrcf_evaluation import SCORING_SOURCES, verified_val200_controls
from rjrf_evaluation import confidence_interval, paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mcrl_pilot import (ARMS, GROUP, OUTPUT, checked, code_version, digest,
                              pending, radiometry, read_epoch)
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import manifest_pairs


FIELDS = (*reference.METRICS, *matched.PAIR_FIELDS)
AXES = tuple((x, y) for x, y in reference.AXES if x in FIELDS and y in FIELDS)
VALIDATION_FIELDS = ("L_I", "L_G", "L_regional", "L_global", "L_rel", "L_ref10", "L_ref5")
RADIOMETRIC_FIELDS = ("output_mean", "output_sd", "output_saturation", "valid_fraction")


@torch.inference_mode()
def infer(paths, pairs, device, threshold, cache):
    results, losses, radiometric = {}, {}, {}
    for arm, record in paths.items():
        model = reference.get_model(arm, record["checkpoint"], device)
        original = DirectFusionLosses().to(device)
        relation = MCRLLoss().to(device)
        results[arm], losses[arm], radiometric[arm] = [], [], []
        for index, pair in enumerate(pairs, 1):
            scene = pair[0].stem
            _, sar, ycc, (optical_tensor, sar_tensor) = source_pair(pair, device)
            valid = torch.as_tensor(sar > threshold, device=device)[None, None]
            with torch.autocast(device.type, enabled=False):
                fused = model(optical_tensor, sar_tensor)
                if arm == reference.R6:
                    fused = torch.lerp(fused, optical_tensor, reference.COMPLEMENT[arm])
                ref10, intensity, gradient = original.fusion(optical_tensor, sar_tensor, fused, valid, 10.)
                rel, regional, full = relation.components(fused, optical_tensor, sar_tensor, valid)
            losses[arm].append(checked((intensity, gradient, regional, full, rel, ref10, intensity + 5 * gradient),
                                       (scene,)))
            stats = radiometry(float(fused.sum()), float(fused.square().sum()),
                               int(((fused <= 0) | (fused >= 1)).sum()), fused.numel())
            radiometric[arm].append((*stats.values(), float(valid.float().mean())))
            if scene in cache.get(arm, {}):
                official, sourcewise, _ = cache[arm][scene]
                row = official, sourcewise[:len(matched.PAIR_FIELDS)], ()
            else:
                row = reference.score(quantize(fused), ycc[:, :, 0], sar)
            results[arm].append(row)
            if index == 1 or index % 25 == 0:
                print(f"{arm}: {index}/{len(pairs)}", flush=True)
        del model
    return results, losses, radiometric


def write_panel(path, ids, fields, series):
    write_csv(path, ("method", "image", *fields),
              ((arm, scene, *row) for arm, rows in series.items() for scene, row in zip(ids, rows)))


def continue_reason(screen, epoch):
    if epoch == 4:
        return "rapid_budget_complete"
    deltas = {key: stats["delta"] for key, stats in screen["structure"].items()}
    near = sum(delta is not None and delta >= reference.TARGETS[key] / 2 for key, delta in deltas.items())
    retained = all(stats["relative_pct"] is not None and stats["relative_pct"] >= 100 * (reference.RETENTION[key] - 1)
                   for key, stats in screen["retention"].items())
    nab = screen["nabf"]["delta"]
    improving = {key for key, delta in deltas.items() if delta is not None and delta > 0}
    info = [screen["retention"][key]["relative_pct"] for key in ("MI", "FMI", "VIF")]
    if (any(gain is not None and gain < -10 for gain in info[:2]) or
            (nab is not None and nab > 2 * reference.SCREEN["nabf_max_increase"])):
        return "stop_fidelity_or_artifacts"
    if screen["mode_a_passed"] or any(row["passed"] and row["structure_gain"]
                                      for row in screen["historical_frontier"].values()):
        return "passes_with_structure_gain"
    if not improving and all(gain is not None and gain <= 0 for gain in info):
        return "stop_no_structure_or_information_gain"
    if (near >= 2 and retained and not screen["structure_losses"] and nab is not None and
            nab <= reference.SCREEN["nabf_max_increase"] and screen["matched_ms_ssim_coverage"]["eligible"]):
        return "two_half_threshold_gains"
    return "pause_scd_only" if improving == {"SCD"} else "pause_insufficient_signal"


def analyze(work, ids, results, controls, epoch):
    values = {key: {arm: np.asarray([(*aggregate, *source)[i] for aggregate, source, _ in rows], dtype=float)
                    for arm, rows in results.items()} for i, key in enumerate(FIELDS)}
    common = {key: np.isfinite(list(series.values())).all(axis=0) for key, series in values.items()}
    coverage, screens, paired = {}, {}, []
    for arm, control in controls.items():
        screen = reference.assess_candidate(arm, values, common, ids, matched_control=control, axes=AXES)
        screen["continuation_signal"] = continue_reason(screen, epoch)
        screens[arm] = screen
        coverage[arm] = {}
        for key in reference.MS_FIELDS:
            vector = values[key]
            info = reference.ms_screen_comparison(vector, ids, control, arm)
            coverage[arm][key] = dict(info, parent_valid_count=int(np.isfinite(vector[reference.E2]).sum()),
                                      control_valid_count=int(np.isfinite(vector[control]).sum()),
                                      candidate_valid_count=int(np.isfinite(vector[arm]).sum()))
        for baseline in dict.fromkeys((control, reference.E2, *reference.HISTORY)):
            for key, series in values.items():
                if key in reference.MS_FIELDS:
                    stats = reference.ms_screen_comparison(series, ids, baseline, arm)["stats"]
                else:
                    stats = paired_stats(series, common[key], baseline, arm)
                paired.append((baseline, arm, key, stats["count"], stats["baseline"], stats["candidate"],
                               stats["delta"], stats["relative_pct"], *(stats["ci95"] or (None, None))))
    write_csv(work / "paired_comparison.csv", ("control", "candidate", "metric", "common_count", "control_mean",
              "candidate_mean", "candidate_minus_control", "relative_pct", "ci95_low", "ci95_high"), paired)
    write_json(work / "fixed_e2_ms_ssim_coverage.json", coverage)
    screen_protocol = dict(reference.SCREEN, axes=[list(axis) for axis in AXES])
    write_json(work / "screening.json", dict(protocol=screen_protocol, candidates=screens))
    write_factorial(work, ids, values, controls)


def write_factorial(work, ids, values, controls):
    rows, scene_rows = [], []
    if set(controls) == set(ARMS):
        for key, series in values.items():
            rel, balanced = (series[arm] for arm in ARMS)
            ft, g50 = (series[controls[arm]] for arm in ARMS)
            finite = np.isfinite((rel, balanced, ft, g50)).all(axis=0)
            delta10, delta5 = (rel - ft)[finite], (balanced - g50)[finite]
            effects = (delta10, delta5, (delta10 + delta5) / 2, delta5 - delta10)
            ci = tuple(bound for effect in effects for bound in (confidence_interval(effect) or (None, None)))
            common_ids = np.asarray(ids)[finite]
            rows.append((key, "lower" if key == "Nabf" else "higher", len(common_ids), len(common_ids) / len(ids),
                         *(effect.mean() if len(effect) else None for effect in effects), *ci, " ".join(common_ids)))
            scene_rows.extend((key, scene, *effect) for scene, effect in zip(common_ids, zip(*effects)))
    fields = ("delta_rel_g10", "delta_rel_g5", "main_effect", "interaction")
    write_csv(work / "factorial.csv", ("metric", "better_direction", "common_count", "coverage", *fields,
              *(f"{key}_ci95_{end}" for key in fields for end in ("low", "high")), "scene_ids"), rows)
    write_csv(work / "factorial_by_scene.csv", ("metric", "image", *fields), scene_rows)


def output_path(stage, arm, epoch):
    if epoch == 1 and arm == "all":
        return OUTPUT / stage
    scope = f"{stage}_{arm}" if arm != "all" else stage
    return OUTPUT / scope if epoch == 1 else OUTPUT / f"epoch_{epoch:03d}" / scope


def evidence_paths(stage, arm, epoch, candidates):
    """Find qualifying fixed-val200 evidence for the exact candidate checkpoint."""
    proof = {}
    if stage != "val1000":
        return proof
    for name, record in candidates.items():
        for selector in dict.fromkeys((arm, "all", name)):
            root = output_path("val200", selector, epoch)
            if not (root / "screening.json").exists():
                continue
            metadata = read_json(root / "run_metadata.json")
            checksums = read_json(root / "result_checksums.json")
            if (metadata["checkpoints"].get(name, {}).get("checkpoint_sha256") != record["checkpoint_sha256"] or
                    metadata["split_manifest_sha256"] != sha256_file(reference.MANIFEST) or
                    checksums["screening.json"] != sha256_file(root / "screening.json")):
                continue
            screen = read_json(root / "screening.json")["candidates"][name]
            if screen["mode_a_passed"] or screen["mode_b_passed"]:
                proof[name] = dict(path=(root / "screening.json").as_posix(), sha256=checksums["screening.json"])
                break
        if name not in proof:
            raise ValueError(f"An exact checkpoint that passes fixed val200 mode A or B is required: {name}")
    return proof


def validate(stage, arm, epoch, training, archived, device):
    candidates = {name: read_epoch(name, epoch) for name in (ARMS if arm == "all" else (arm,))}
    if len({record["protocol"]["calibration_sha256"] for record in candidates.values()}) != 1:
        raise ValueError("Both MCRL arms must use the same frozen calibration")
    evidence = evidence_paths(stage, arm, epoch, candidates)
    fixed_ids = reference.lock_validation()["splits"]["val"]
    splits, _ = manifest_pairs(matched.DATA, matched.MANIFEST)
    pool = {pair[0].stem: pair for pair in splits["val"]}
    ids = fixed_ids if stage == "val200" else list(pool)
    manifest = reference.MANIFEST if stage == "val200" else matched.MANIFEST
    paths = reference.evaluation_paths((), training, archived)
    controls = {}
    for name, record in candidates.items():
        control = ARMS[name]
        if epoch > 1:
            same_budget = read_epoch(control, epoch)
            candidate_protocol, control_protocol = record["protocol"], same_budget["protocol"]
            if any(candidate_protocol[key] != control_protocol[key]
                   for key in ("base", "seed", "epoch", "train_order_sha256", "gradient_weight")):
                raise ValueError(f"Candidate and continuation control use different training protocols: {name}")
            control = f"{control}@E{epoch:03d}"
            paths[control] = {key: same_budget[key] for key in ("checkpoint", "checkpoint_sha256")}
        controls[name] = control
        paths[name] = {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
    historic, archive = verified_val200_controls(training, archived, fixed_ids, device)
    cache = {name: dict(zip(fixed_ids, rows)) for name, rows in historic.items()}
    protocol = dict(stage=stage, epoch=epoch, matched_controls=controls, scene_ids=ids, checkpoints=paths,
                    archived_val200=archive, val200_evidence=evidence, device=device_identity(device),
                    split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest),
                    metric_profile=reference.DEFAULT_PROFILE, output_policy=matched.POLICY, inference_precision="fp32",
                    r6_optical_mix=reference.COMPLEMENT[reference.R6],
                    sar_invalid_threshold=training["dataset_config"]["invalid_threshold"],
                    evaluation_source_sha256={name: sha256_file(Path(name)) for name in (*SCORING_SOURCES,
                        "e2_mcrl_evaluation.py", "e2_mcrl_loss.py", "train_direct_fusion.py", "e2_mrcf_evaluation.py")})
    root = output_path(stage, arm, epoch)
    if root.exists():
        if read_json(root / "run_metadata.json")["protocol_sha256"] != digest(protocol):
            raise FileExistsError(f"Existing evaluation uses a different protocol: {root}")
        for path, checksum in read_json(root / "result_checksums.json").items():
            if sha256_file(root / path) != checksum:
                raise ValueError(f"Evaluation artifact hash mismatch: {root / path}")
    else:
        work = pending(root)
        results, losses, radiometric = infer(paths, [pool[scene] for scene in ids], device,
                                             protocol["sar_invalid_threshold"], cache)
        for name in results:
            (work / name).mkdir()
        summaries = summarize(work, ids, results, (), diagnostic_fields=(), source_metrics=matched.PAIR_FIELDS)
        write_panel(work / "metrics.csv", ids, reference.METRICS,
                    {name: [row[0] for row in rows] for name, rows in results.items()})
        write_panel(work / "sourcewise.csv", ids, matched.PAIR_FIELDS,
                    {name: [row[1] for row in rows] for name, rows in results.items()})
        write_panel(work / "validation_losses.csv", ids, VALIDATION_FIELDS, losses)
        write_panel(work / "radiometric_statistics.csv", ids, RADIOMETRIC_FIELDS, radiometric)
        analyze(work, ids, results, controls, epoch)
        write_json(work / "registry_metrics.json", summaries)
        write_json(work / "run_metadata.json", dict(protocol, protocol_sha256=digest(protocol), git_head=code_version()))
        write_json(work / "result_checksums.json", {file.relative_to(work).as_posix(): sha256_file(file)
                   for file in sorted(work.rglob("*")) if file.is_file()})
        work.rename(root)
    group = f"{GROUP}-{root.relative_to(OUTPUT).as_posix().upper().replace('/', '-')}"
    source = root / "registry_metrics.json"
    register_many_safely([dict(id=f"{group}-{name}", comparable_group=group, dataset="QXS-SAROPT", split="val",
        offset=0, sample_count=len(ids), task="fusion", status="development_validation", method=name,
        result_dir=(root / name).as_posix(), metadata_path=(root / "run_metadata.json").as_posix(),
        raw_metrics=(root / name / "metrics.csv").as_posix(), split_manifest=protocol["split_manifest"],
        split_manifest_sha256=protocol["split_manifest_sha256"], **paths[name],
        metric_profile=reference.DEFAULT_PROFILE, output_policy=matched.POLICY, metrics=metrics,
        metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [name, key] for key in metrics}))
        for name, metrics in read_json(source).items()])
    print(root, flush=True)
