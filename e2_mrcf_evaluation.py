"""Evaluate MRCF-V1.1 on the fixed QXS validation set and screen modes A/B."""

from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import e2_drpr_evaluation as reference
import run_e2_gradient_weight_pilot as matched
from e2_mrcf import MRCFV11, VARIANT
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mrcf_pilot import ARM, GROUP, LOSS_FIELDS, OUTPUT, checked_losses, verified_candidate
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import manifest_pairs


CONTROL_ROOT = reference.OUTPUT / "val200_controls"
SCORING_SOURCES = ("e2_drpr_evaluation.py", "e2_drpr.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py",
                   "run_dcfd_frozen.py", "run_e2_aspr_pilot.py", "rjrf_evaluation.py", "utils/fusion_metrics.py",
                   "utils/reference_metrics.py", "utils/Evaluator.py")


def validation_protocol(ids, device):
    digest = sha256_file(reference.MANIFEST)
    return dict(scene_ids=ids, split_manifest=reference.MANIFEST.as_posix(), split_manifest_sha256=digest,
                validation_lock_sha256=digest, inference_precision="fp32", device=device_identity(device),
                metric_profile=reference.DEFAULT_PROFILE, output_policy=matched.POLICY,
                r6_optical_mix=reference.COMPLEMENT[reference.R6],
                evaluation_source_sha256={name: sha256_file(Path(name)) for name in SCORING_SOURCES})


def verified_val200_controls(training, archived, ids, device):
    paths = reference.evaluation_paths((), training, archived)
    metadata = CONTROL_ROOT / "run_metadata.json"
    saved = read_json(metadata)
    protocol = validation_protocol(ids, device)
    if any(saved.get(key) != protocol[key] for key in ("scene_ids", "split_manifest", "split_manifest_sha256")):
        raise ValueError(f"Control evaluation does not match the fixed val200: {metadata}")
    cache = reference.read_cache(paths, (CONTROL_ROOT,), protocol)
    if any(list(cache[name]) != ids for name in paths):
        raise ValueError(f"Incomplete or improperly ordered val200 archive: {CONTROL_ROOT}")
    archive = dict(checkpoints=paths, metadata=metadata.as_posix(), metadata_sha256=sha256_file(metadata),
                   csv_sha256=read_json(CONTROL_ROOT / "csv_sha256.json"))
    return {name: list(rows.values()) for name, rows in cache.items()}, archive


def candidate_model(record, device):
    saved = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
    if (saved["variant"], saved["architecture"], saved["arm"], saved["epoch"], saved["protocol"]) != (
            VARIANT, MRCFV11.ARCHITECTURE, ARM, 1, record["protocol"]):
        raise ValueError(f"Unexpected MRCF checkpoint: {record['checkpoint']}")
    model = MRCFV11()
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).requires_grad_(False).eval()


@torch.inference_mode()
def infer_candidate(model, pairs, device, threshold):
    criterion = DirectFusionLosses().to(device)
    results, routing, float_losses = [], [], []
    for index, pair in enumerate(pairs, 1):
        _, sar, ycc, (o, s) = source_pair(pair, device)
        optical = ycc[:, :, 0]
        prediction, stats = model(o, s, diagnostics=True)
        valid = torch.as_tensor(sar > threshold, device=device)[None, None]
        losses = checked_losses(criterion.fusion(o, s, prediction, valid, 10.))
        stats = {key: float(value) for key, value in stats.items()}
        if not np.isfinite(list(stats.values())).all():
            raise FloatingPointError(f"Non-finite routing diagnostics for {pair[0].stem}")
        fused = quantize(prediction)
        official, sourcewise, _ = reference.score(fused, optical, sar)
        images = [image.astype(np.float64) for image in (fused, optical, sar)]
        hf, ho, hs = (image - gaussian_filter(image, 1.5) for image in images)
        highs = tuple(reference.FusionEvaluator._correlation(hf, source) for source in (ho, hs))
        results.append((official, (*sourcewise, *highs), ()))
        routing.append(stats)
        float_losses.append(losses)
        if index == 1 or index % 25 == 0:
            print(f"{ARM} val200 {index}/{len(pairs)}", flush=True)
    return results, routing, float_losses


def write_scene_table(path, ids, names, vectors):
    data = np.asarray(vectors)
    write_csv(path, ("image", *names), (
        *zip(ids, *data.T), ("mean", *data.mean(axis=0)), ("std", *data.std(axis=0)),
    ))


def paired_screen(work, ids, results):
    values = {key: {arm: np.asarray([(*official, *source)[index] for official, source, _ in rows], dtype=np.float64)
                    for arm, rows in results.items()} for index, key in enumerate(reference.FIELDS)}
    common = {key: np.isfinite(list(arms.values())).all(axis=0) for key, arms in values.items()}
    paired, coverage = [], {}
    for control in (matched.CONTROL, reference.E2, *reference.HISTORY):
        coverage[control] = {}
        for key, arms in values.items():
            if key in reference.MS_FIELDS:
                audit = reference.ms_screen_comparison(arms, ids, control, ARM)
                stats, scenes, eligible = audit["stats"], audit["common_ids"], audit["eligible"]
                coverage[control][key] = audit
            else:
                mask = common[key]
                stats, scenes, eligible = paired_stats(arms, mask, control, ARM), np.asarray(ids)[mask], bool(mask.any())
            paired.append((control, ARM, key, stats["count"], stats["baseline"], stats["candidate"], stats["delta"],
                           stats["relative_pct"], *(stats["ci95"] or (None, None)), eligible, " ".join(scenes)))
    write_csv(work / "paired_comparison.csv", ("control", "candidate", "metric", "common_count", "control_mean",
              "candidate_mean", "candidate_minus_control", "relative_pct", "ci_low", "ci_high", "eligible", "scene_ids"),
              paired)
    write_json(work / "fixed_e2_ms_ssim_coverage.json", coverage)
    screen = reference.assess_candidate(ARM, values, common, ids, matched_control=matched.CONTROL)
    decision = ("second_matched_epoch_then_val1000" if screen["mode_a_passed"] or screen["mode_b_passed"]
                else "review_training_trend_and_routing_before_any_second_epoch")
    write_json(work / "screening.json", dict(protocol=dict(reference.SCREEN, ms_ssim_policy=reference.MS_SCREEN_POLICY),
                                             candidates={ARM: screen}, decision=decision))


def build_evaluation(work, ids, pairs, results, record, device):
    model = candidate_model(record, device)
    results[ARM], routing, losses = infer_candidate(model, pairs, device,
                                                    record["protocol"]["dataset_config"]["invalid_threshold"])
    for name in results:
        (work / name).mkdir()
    summaries = summarize(work, ids, results, (), diagnostic_fields=(), source_metrics=reference.SOURCE_FIELDS)
    write_json(work / "registry_metrics.json", summaries)
    for filename, fields, offset in (("metrics.csv", reference.METRICS, 0),
                                      ("sourcewise.csv", reference.SOURCE_FIELDS, 1)):
        write_csv(work / filename, ("method", "image", *fields),
                  ((name, scene, *row[offset]) for name, rows in results.items() for scene, row in zip(ids, rows)))
    names = tuple(routing[0])
    write_scene_table(work / "routing_summary.csv", ids, names, [tuple(row[key] for key in names) for row in routing])
    write_scene_table(work / "float_losses.csv", ids, LOSS_FIELDS, losses)
    paired_screen(work, ids, results)


def validate(config, controls, device):
    root = OUTPUT / "val200"
    ids = reference.lock_validation()["splits"]["val"]
    results, archive = verified_val200_controls(config, controls, ids, device)
    record = verified_candidate(config)
    checkpoints = dict(archive["checkpoints"], **{ARM: {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}})
    protocol = dict(validation_protocol(ids, device), checkpoints=checkpoints, control_archive=archive,
                    ms_ssim_screen_policy=reference.MS_SCREEN_POLICY, candidate_training=config,
                    evaluation_runner_sha256=sha256_file(Path(__file__)))
    if root.exists():
        if read_json(root / "run_metadata.json") != protocol:
            raise FileExistsError(f"Existing evaluation has different provenance: {root}")
        for path, digest in read_json(root / "result_checksums.json").items():
            if sha256_file(root / path) != digest:
                raise ValueError(f"Evaluation result hash mismatch: {root / path}")
    else:
        splits, _ = manifest_pairs(matched.DATA, matched.MANIFEST)
        pool = {pair[0].stem: pair for pair in splits["val"]}
        work = root.with_name(f".val200-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        build_evaluation(work, ids, [pool[scene] for scene in ids], results, record, device)
        write_json(work / "run_metadata.json", protocol)
        write_json(work / "result_checksums.json", {
            p.relative_to(work).as_posix(): sha256_file(p) for p in sorted(work.rglob("*")) if p.is_file()})
        work.rename(root)
    group = f"{GROUP}-VAL200"
    source = root / "registry_metrics.json"
    register_many_safely([dict(id=f"{group}-{name}", comparable_group=group, dataset="QXS-SAROPT", split="val",
        offset=0, sample_count=len(ids), task="fusion", status="development_validation", method=name,
        result_dir=(root / name).as_posix(), metadata_path=(root / "run_metadata.json").as_posix(),
        raw_metrics=(root / name / "metrics.csv").as_posix(), split_manifest=protocol["split_manifest"],
        split_manifest_sha256=protocol["split_manifest_sha256"], **checkpoints[name],
        metric_profile=reference.DEFAULT_PROFILE, output_policy=matched.POLICY, metrics=metrics,
        metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [name, key] for key in metrics}))
        for name, metrics in read_json(source).items()])
    print(f"Results: {root}", flush=True)
