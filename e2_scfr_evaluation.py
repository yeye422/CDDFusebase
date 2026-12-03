"""Matched val200 scoring and direct source-path interventions for SCFR."""

import hashlib
from pathlib import Path

import numpy as np
import torch

import e2_drpr_evaluation as reference
from diagnose_e2_v2h_supervision import ARCHIVE, POLICY, begin_run
from e2_mcrl_v2_evaluation import data
from e2_scfr import SCFR
from e2_scfr_diagnostics import SIDES, counterfactuals
from e2_scfr_loss import SourceRecovery
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_tolerance import archived_scores, read_rows
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


BASE = "V2-H"
GAINS = dict(CC=.015, MS_SSIM=.0075, SSIM=.0025, PSNR=.15)
FIDELITY = dict(MI=4.52, FMI=.709, VIF=.400, Qabf=.810, Nabf=.02421, SCD=1.45)
PATH_METRICS = tuple(f"{metric}_{side}" for metric in ("MI", "VIF", "CC", "MS_SSIM") for side in ("O", "S"))
PROTOCOL_FILES = ("e2_scfr_evaluation.py", "e2_scfr_diagnostics.py", "run_dcfd_frozen.py", "run_dpca_sourcewise.py",
                  "run_e2_iccr_screen.py", "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")


def read_reference(arm, ids):
    archive = read_json(ARCHIVE)
    for name in ("run_dcfd_frozen.py", "run_dpca_sourcewise.py", "run_e2_iccr_screen.py"):
        if sha256_file(Path(name)) != archive["evaluation_source_sha256"][name]:
            raise ValueError(f"Historical sourcewise metric implementation changed: {name}")
    filename = f"{arm}/diagnostics.csv"
    path = ARCHIVE.parent / filename
    checksum = sha256_file(path)
    if checksum != read_json(ARCHIVE.parent / "result_checksums.json")[filename]:
        raise ValueError(f"Historical sourcewise metrics hash mismatch: {arm}")
    rows = read_rows(path)
    rows = [row for row in rows if row["image"] not in ("mean", "std")]
    if [row["image"] for row in rows] != ids:
        raise ValueError(f"Historical sourcewise scene order changed: {arm}")
    return [(scores, tuple(float(row[key]) if row[key] else None for key in PAIR_FIELDS), ())
            for (scores, _, _), row in zip(archived_scores(ARCHIVE.parent, ids, arm), rows)]


def load_arm(record, arm, device):
    path = Path(record["checkpoint"])
    if sha256_file(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {arm}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["architecture"], state["arm"], state["epoch"]) != (SCFR.ARCHITECTURE, arm, 1):
        raise ValueError(f"Unexpected SCFR checkpoint: {arm}")
    model = SCFR().to(device).eval().requires_grad_(False)
    model.load_state_dict(state["model"], strict=True)
    recovery = None
    if arm == "SCFR-J":
        aux_path = path.parent / "recovery.pth"
        if sha256_file(aux_path) != record["recovery_sha256"]:
            raise ValueError("Recovery heads checksum mismatch")
        recovery = SourceRecovery().to(device).eval().requires_grad_(False)
        recovery.load_state_dict(torch.load(aux_path, map_location="cpu", weights_only=True), strict=True)
    return model, recovery


@torch.inference_mode()
def profile_model(model, optical, sar):
    device = optical.device
    for _ in range(3):
        model(optical, sar)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(10):
        model(optical, sar)
    end.record()
    end.synchronize()
    return dict(mean_ms=start.elapsed_time(end) / 10, height=optical.shape[-2], width=optical.shape[-1],
                peak_forward_extra_mib=(torch.cuda.max_memory_allocated(device) - base) / 2**20,
                parameters=sum(p.numel() for p in model.parameters()))


def path_metrics(fused, optical, sar):
    f, o, s = (np.asarray(image, dtype=float) for image in (fused, optical, sar))
    evaluator = FusionEvaluator
    funcs = (evaluator._mutual_information_bits, evaluator.compare_viff,
             evaluator._correlation, evaluator._ms_ssim_pair)
    return tuple(function(source, f) for function in funcs for source in (o, s))


def pair_table(series, pairs):
    aligned = {}
    for control, arm in pairs:
        aligned[(control, arm)] = {name: paired_stats(values, np.isfinite(values[control]) & np.isfinite(values[arm]),
                                                     control, arm) for name, values in series.items()}
    return aligned


def metric_series(results):
    names = (*METRICS, *PAIR_FIELDS)
    arrays = {arm: np.asarray([(*official, *sources) for official, sources, _ in rows], dtype=float)
              for arm, rows in results.items()}
    return {name: {arm: values[:, i] for arm, values in arrays.items()} for i, name in enumerate(names)}


def supported(stats):
    ci = stats["ci95"]
    return ci is not None and ci[0] > 0


def assess(series, ids, arm, path_probe, recovery_probe=None):
    pairs = pair_table(series, [(BASE, arm)])[(BASE, arm)]
    fixed_ms = reference.ms_screen_comparison(series["MS_SSIM"], ids, BASE, arm)
    pairs["MS_SSIM"] = fixed_ms["stats"]
    passes = {}
    for key, minimum in GAINS.items():
        stats = pairs[key]
        ci = stats["ci95"]
        passes[key] = dict(threshold=minimum, gain=supported(stats) and stats["delta"] >= minimum,
                           noninferior=ci is not None and ci[0] >= -.5 * minimum)
    guards = {}
    for key, limit in FIDELITY.items():
        value = pairs[key]["candidate"]
        guards[key] = value is not None and (value <= limit if key == "Nabf" else value >= limit)
    optics = {key: supported(pairs[key]) for key in ("MI_O", "VIF_O")}
    quality = (fixed_ms["eligible"] and all(guards.values()) and sum(row["gain"] for row in passes.values()) >= 2
               and all(row["noninferior"] for row in passes.values()) and any(optics.values()))
    recovery_supported = recovery_probe is None or all(supported(row) for row in recovery_probe.values())
    return dict(continue_quality=quality, continue_with_path_evidence=quality and all(path_probe.values()),
                continue_with_source_evidence=quality and all(path_probe.values()) and recovery_supported,
                structural=passes, fidelity=guards, optical_improvement=optics, path_usage=path_probe,
                recovery_evidence=recovery_probe, fixed_e2_ms_ssim=fixed_ms, paired_v2h=pairs)


def export_path_probe(folder, ids, variants, shifts, logits):
    write_csv(folder / "path_metrics.csv", ("image", "intervention", *PATH_METRICS),
              ((scene, label, *values) for label, rows in variants.items() for scene, values in zip(ids, rows)))
    write_csv(folder / "path_rms.csv", ("image", "intervention", "rms_from_normal"), shifts)
    write_csv(folder / "logit_rms.csv", ("image", *(f"logit_rms_{side}" for side in SIDES)), logits)
    arrays = {label: np.asarray(rows, dtype=float) for label, rows in variants.items()}
    series = {name: {label: values[:, index] for label, values in arrays.items()}
              for index, name in enumerate(PATH_METRICS)}
    comparisons = pair_table(series, [(label, "normal") for label in variants if label != "normal"])
    write_json(folder / "path_comparisons.json", {control: values for (control, _), values in comparisons.items()})
    return {side: any(supported(comparisons[(f"remove_{side}", "normal")][f"{key}_{side}"])
                      for key in ("MI", "VIF", "CC", "MS_SSIM")) for side in ("O", "S")}


@torch.inference_mode()
def evaluate(output, root, arms, device):
    work = begin_run(output)
    historic = read_json(ARCHIVE)
    ids, pairs, manifest = data("val200")
    if ids != historic["scene_ids"]:
        raise ValueError("V2-H val200 archive and SCFR validation differ")
    paths = {name: historic["checkpoints"][name] for name in (reference.E2, BASE)}
    results = {name: read_reference(name, ids) for name in paths}
    paths.update({arm: read_json(root / arm / "run_metadata.json") for arm in arms})
    for arm, record in paths.items():
        if record["checkpoint_sha256"] != sha256_file(Path(record["checkpoint"])):
            raise ValueError(f"Formal evaluation checkpoint checksum mismatch: {arm}")
    if (len({paths[arm]["init_sha256"] for arm in arms}) != 1 or
            len({paths[arm]["calibration_sha256"] for arm in arms}) != 1 or any(
                (paths[arm]["arm"], paths[arm]["updates"], paths[arm]["samples"],
                 paths[arm]["matched_training"]["parent_checkpoint_sha256"]) !=
                (arm, 1000, 8000, paths[reference.E2]["checkpoint_sha256"]) for arm in arms)):
        raise ValueError("SCFR candidates must share the matched calibration and E2-E16 training start")
    _, _, _, sample = source_pair(pairs[0], device)
    baseline = reference.get_model(BASE, paths[BASE]["checkpoint"], device)
    profile = {BASE: profile_model(baseline, *sample)}
    del baseline
    usage, recoverability = {}, {}
    for arm in arms:
        model, recovery = load_arm(paths[arm], arm, device)
        profile[arm] = profile_model(model, *sample)
        results[arm] = []
        variants, shifts, logits, recovery_rows = {}, [], [], []
        folder = work / arm
        folder.mkdir()
        for index, (scene, pair) in enumerate(zip(ids, pairs), 1):
            _, sar, ycc, (optical_t, sar_t) = source_pair(pair, device)
            optical = ycc[:, :, 0]
            fused, features = model(optical_t, sar_t, return_features=True)
            outputs, parts = counterfactuals(model, features)
            logits.append((scene, *(value.square().mean().sqrt().item() for value in parts)))
            evaluated = score(quantize(fused), optical, sar)
            results[arm].append(evaluated)
            for label, image in outputs.items():
                metrics = (tuple(evaluated[1][PAIR_FIELDS.index(key)] for key in PATH_METRICS) if label == "normal"
                           else path_metrics(quantize(image), optical, sar))
                variants.setdefault(label, []).append(metrics)
                shifts.append((scene, label, (image - fused).square().mean().sqrt().item()))
            if recovery is not None:
                valid = torch.as_tensor(sar > historic["sar_invalid_threshold"], device=device)[None, None]
                losses = recovery(features, optical_t, sar_t, valid)
                zero = recovery(torch.zeros_like(features), optical_t, sar_t, valid)
                recovery_rows.append((scene, *torch.stack((*losses, *zero)).tolist()))
            if index == 1 or index % 25 == 0:
                print(f"{arm} {index}/{len(ids)}", flush=True)
        usage[arm] = export_path_probe(folder, ids, variants, shifts, logits)
        if recovery_rows:
            write_csv(folder / "val_recovery.csv", ("image", "optical", "sar", "zero_feature_O", "zero_feature_S"),
                      recovery_rows)
            errors = np.asarray([row[1:] for row in recovery_rows], dtype=float)
            recoverability[arm] = {}
            for index, side in enumerate(("O", "S")):
                values = {"features": errors[:, index], "zero": errors[:, index + 2]}
                common = np.isfinite(values["features"]) & np.isfinite(values["zero"])
                recoverability[arm][side] = paired_stats(values, common, "features", "zero")
        del model, recovery
    for name in (reference.E2, BASE):
        (work / name).mkdir()
    contrasts = [(BASE, arm) for arm in arms]
    if len(arms) == 2:
        contrasts.append(("SCFR-A", "SCFR-J"))
    summaries = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    series = metric_series(results)
    comparative = pair_table(series, contrasts)
    write_json(work / "matched_pairs.json", {f"{a}_vs_{b}": paired for (a, b), paired in comparative.items()})
    write_json(work / "acceptance.json", {arm: assess(series, ids, arm, usage[arm], recoverability.get(arm))
                                          for arm in arms})
    write_json(work / "inference_profile.json", profile)
    write_json(work / "registry_metrics.json", summaries)
    write_json(work / "run_metadata.json", dict(scene_ids=ids, split_manifest=manifest.as_posix(),
        split_manifest_sha256=sha256_file(manifest), checkpoints=paths, metric_profile=DEFAULT_PROFILE,
        output_policy=POLICY, device=device_identity(device), inference_precision="fp32", archive=ARCHIVE.as_posix(),
        archive_sha256=sha256_file(ARCHIVE), source_sha256={file: sha256_file(Path(file)) for file in PROTOCOL_FILES}))
    work.rename(output)
    register(output)


def register(output):
    metadata = output / "run_metadata.json"
    records = read_json(metadata)
    source = output / "registry_metrics.json"
    tag = hashlib.sha256(output.as_posix().encode()).hexdigest()[:12].upper()
    group = f"QXS-E2-SCFR-V1-VAL200-{tag}"
    entries = []
    for arm, metrics in read_json(source).items():
        folder = output / arm
        record = records["checkpoints"][arm]
        entries.append(dict(id=f"{group}-{arm}", comparable_group=group, method=arm, dataset="QXS-SAROPT",
            split="val", offset=0, sample_count=len(records["scene_ids"]), selected_scene_ids=records["scene_ids"],
            task="validation", status="validation_complete", result_dir=folder.as_posix(), metadata_path=metadata.as_posix(),
            raw_metrics=(folder / "metrics.csv").as_posix(), checkpoint=record["checkpoint"],
            checkpoint_sha256=record["checkpoint_sha256"], split_manifest=records["split_manifest"],
            split_manifest_sha256=records["split_manifest_sha256"], metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
            metrics=metrics, metric_source=dict(type="json_paths", path=source.as_posix(),
                                                paths={key: [arm, key] for key in metrics})))
    register_many_safely(entries)
