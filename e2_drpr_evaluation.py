"""Locked validation and paired factorial analysis for DRPR-V2.1."""

import csv
import random
from pathlib import Path, WindowsPath
from uuid import uuid4

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import run_e2_gradient_weight_pilot as matched
from e2_drpr import DRPRV21
from rjrf_evaluation import confidence_interval, paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_drpr_pilot import ARMS, GROUP, MODEL_ROOT, OUTPUT, register_many_safely
from run_e2_iccr_screen import COMPLEMENT, MS_FIELDS, score
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import digest_splits, manifest_pairs, validate_manifest_splits
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


MANIFEST = Path("configs/e2_drpr_v21_val200_seed20261202.json")
SEED, COUNT = 20261202, 200
E2 = matched.E2
R6 = "R6"
CONTROLS = (E2, *matched.SCALES, R6)
HISTORY = ("E2-G50", "E2-G20", R6)
SOURCE_FIELDS = (*matched.PAIR_FIELDS, "Highpass_O", "Highpass_S")
FIELDS = (*METRICS, *SOURCE_FIELDS)
TARGETS = dict(CC=.030, SCD=.080, MS_SSIM=.015, SSIM=.005, PSNR=.30)
RETENTION = dict(MI=.95, FMI=.95, VIF=.95, Qabf=.98)
AXES = (("CC", "FMI"), ("SCD", "MI"), ("MS_SSIM", "VIF"),
        ("SSIM_O", "MI_S"), ("Highpass_O", "Qabf"))
SCREEN = dict(structure_targets=TARGETS, structure_loss_tolerance={key: value / 2 for key, value in TARGETS.items()},
              information_retention=RETENTION, nabf_max_increase=.010, mode_b_information_gain=.03,
              mode_b_information_loss_tolerance=.03, axes=[list(axis) for axis in AXES])
MS_SCREEN_POLICY = "fixed_e2_reference_valid_no_new_candidate_loss_v2"
# This revision used the same inference, quantization and raw scoring code.
PREVIOUS_RUNNER_SHA256 = "1d2e6ec43eb4cb39cfa0150a1b7ad4d9b421ef82e96b049f2512690d4d549983"
SCREEN_V2_RUNNER_SHA256 = "fdb2ef7bd0328dcd6482f365c018f074d8c3907591fcb94a8fc353bfa2f627ad"
PRE_OPTIONAL_AXES_RUNNER_SHA256 = "27a9bcb1a10d6fa69d85d5a8a4d2d20148f18c0ecb1841143c7b7ca36aa03b4b"


def lock_validation(write=False):
    parent = read_json(matched.MANIFEST)
    validate_manifest_splits(parent)
    val = parent["splits"]["val"]
    if len(val) != 1000:
        raise ValueError("Expected the original validation pool of 1000 scenes")
    chosen = set(random.Random(SEED).sample(val, COUNT))
    splits = {"train": [], "val": [scene for scene in val if scene in chosen], "test": []}
    manifest = dict(dataset=parent["dataset"], optical_dir=parent["optical_dir"], sar_dir=parent["sar_dir"],
                    parent_manifest=matched.MANIFEST.as_posix(),
                    parent_manifest_sha256=sha256_file(matched.MANIFEST),
                    seed=SEED, count=COUNT, split_strategy="Python random.Random.sample without replacement; parent order",
                    splits=splits, splits_sha256=digest_splits(splits), metric_profile=DEFAULT_PROFILE,
                    output_policy=matched.POLICY, inference_precision="fp32",
                    nonfinite_policy="per-metric common finite scenes; additionally expose fixed original E2 MS-SSIM coverage",
                    screening=SCREEN)
    if write and not MANIFEST.exists():
        write_json(MANIFEST, manifest)
    if read_json(MANIFEST) != manifest:
        raise ValueError(f"Frozen DRPR protocol mismatch: {MANIFEST}")
    if write:
        print(f"{MANIFEST} {sha256_file(MANIFEST)}")
    return manifest


def evaluation_paths(candidates, training, archived):
    baseline = matched.verified_checkpoint(matched.CHECKPOINT, training["parent_checkpoint_sha256"])
    paths = {E2: baseline, **archived, R6: baseline}
    for arm in candidates:
        folder = MODEL_ROOT / arm
        checkpoint = folder / "epoch_001.pth"
        metadata = folder / "run_metadata.json"
        record = read_json(metadata)
        protocol = record["protocol"]
        if (any(protocol.get(key) != value for key, value in training.items())
                or protocol.get("gradient_weight") != training["gradient_weights"][ARMS[arm]]
                or protocol.get("architecture") != DRPRV21.ARCHITECTURE or protocol.get("arm") != arm
                or record["metrics"]["updates"] != training["updates"]
                or record["metrics"]["samples"] != training["samples"]):
            raise ValueError(f"DRPR checkpoint does not match the training protocol: {metadata}")
        paths[arm] = dict(matched.verified_checkpoint(checkpoint, record["checkpoint_sha256"]),
                          training_metadata=metadata.as_posix(), training_metadata_sha256=sha256_file(metadata))
    return paths


def get_model(arm, checkpoint, device):
    model = DRPRV21() if arm in ARMS else matched.trainer.DirectFusionCDDFuse("lwpd_e2")
    with torch.serialization.safe_globals([WindowsPath]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["variant"] != model.variant or (arm in ARMS and (
            saved.get("architecture"), saved.get("arm"), saved.get("epoch")) != (model.ARCHITECTURE, arm, 1)):
        raise ValueError(f"Unexpected validation checkpoint: {checkpoint}")
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).requires_grad_(False).eval()


@torch.inference_mode()
def infer(arms, pairs, device, paths, cache):
    results = {arm: [] for arm in arms}
    for names in ((E2, R6), *((arm,) for arm in arms if arm not in (E2, R6))):
        model = None
        for index, pair in enumerate(pairs, 1):
            scene = pair[0].stem
            missing = [name for name in names if scene not in cache[name]]
            if missing:
                if model is None:
                    arm = names[0]
                    model = get_model(arm, paths[arm]["checkpoint"], device)
                _, sar, ycc, (o, s) = source_pair(pair, device)
                optical = ycc[:, :, 0]
                prediction = model(o, s)
                for name in missing:
                    fused = quantize(torch.lerp(prediction, o, COMPLEMENT[R6]) if name == R6 else prediction)
                    official, sourcewise, _ = score(fused, optical, sar)
                    images = [image.astype(np.float64) for image in (fused, optical, sar)]
                    hf, ho, hs = (image - gaussian_filter(image, 1.5) for image in images)
                    highs = tuple(FusionEvaluator._correlation(hf, source) for source in (ho, hs))
                    cache[name][scene] = (official, (*sourcewise, *highs), ())
            for name in names:
                results[name].append(cache[name][scene])
            if missing and (index == 1 or index % 25 == 0):
                print(f"{'/'.join(names)} {index}/{len(pairs)}", flush=True)
    return results


def same_scoring_sources(archived, current):
    return archived == current or any(archived == {**current, "e2_drpr_evaluation.py": digest}
                                      for digest in (PREVIOUS_RUNNER_SHA256, SCREEN_V2_RUNNER_SHA256,
                                                     PRE_OPTIONAL_AXES_RUNNER_SHA256))


def read_cache(paths, roots, protocol):
    cache = {arm: {} for arm in paths}
    for root in roots:
        if not root.exists():
            continue
        meta = read_json(root / "run_metadata.json")
        if not same_scoring_sources(meta["evaluation_source_sha256"], protocol["evaluation_source_sha256"]) or any(
                meta.get(key) != protocol[key] for key in ("metric_profile", "output_policy", "inference_precision",
                                                          "validation_lock_sha256", "device", "r6_optical_mix")):
            raise ValueError(f"Cannot reuse results from a different protocol: {root}")
        checksums = read_json(root / "csv_sha256.json")
        for arm, expected in paths.items():
            if arm not in meta["checkpoints"]:
                continue
            if meta["checkpoints"][arm] != expected:
                raise ValueError(f"Cannot reuse a different checkpoint: {root}/{arm}")
            parts = []
            for name, fields in (("metrics.csv", METRICS), ("diagnostics.csv", SOURCE_FIELDS)):
                rel = f"{arm}/{name}"
                file = root / rel
                if sha256_file(file) != checksums[rel]:
                    raise ValueError(f"Cached CSV hash mismatch: {file}")
                with file.open(newline="", encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))[:len(meta["scene_ids"])]
                if [row["image"] for row in rows] != meta["scene_ids"]:
                    raise ValueError(f"Invalid cached scene order: {file}")
                parts.append([tuple(float(row[key]) for key in fields) for row in rows])
            cache[arm].update({scene: (aggregate, source, ()) for scene, aggregate, source
                               in zip(meta["scene_ids"], *parts)})
    return cache


def analyses(work, ids, results, candidates):
    values = {key: {arm: np.asarray([(*official, *source)[index] for official, source, _ in rows])
                    for arm, rows in results.items()} for index, key in enumerate(FIELDS)}
    common = {key: np.isfinite(list(arms.values())).all(axis=0) for key, arms in values.items()}
    coverage = {}
    for key in MS_FIELDS:
        arms = values[key]
        fixed = np.isfinite(arms[E2])
        coverage[key] = dict(baseline_valid_ids=[scene for scene, valid in zip(ids, fixed) if valid], arms={})
        for arm, vector in arms.items():
            finite = np.isfinite(vector)
            lost = [scene for scene, bad in zip(ids, fixed & ~finite) if bad]
            coverage[key]["arms"][arm] = dict(
                lost_ids=lost, gained_ids=[scene for scene, new in zip(ids, finite & ~fixed) if new],
                comparison=paired_stats(arms, fixed, E2, arm) if fixed.any() and not lost else None)
    write_json(work / "fixed_e2_ms_ssim_coverage.json", coverage)
    factor_rows, scene_rows = [], []
    if set(candidates) == set(ARMS):
        factor = (*ARMS.values(), *ARMS)
        for key, arms in values.items():
            mask = np.isfinite([arms[arm] for arm in factor]).all(axis=0)
            if key in MS_FIELDS:
                mask &= np.isfinite(arms[E2])
            direction = -1 if key == "Nabf" else 1
            a, b, c, d = (arms[arm][mask] for arm in factor)
            base, mild = direction * (c - a), direction * (d - b)
            interaction = mild - base
            means = [float(array.mean()) if len(array) else None for array in (base, mild, interaction)]
            ci = confidence_interval(interaction)
            factor_rows.append((key, int(mask.sum()), *means, *(ci or (None, None)),
                                " ".join(scene for scene, keep in zip(ids, mask) if keep)))
            scene_rows.extend((key, scene, g100, g50, effect)
                              for scene, g100, g50, effect in zip(np.asarray(ids)[mask], base, mild, interaction))
    write_csv(work / "factorial.csv",
              ("metric", "common_count", "arch_g100_gain", "arch_g50_gain", "interaction_gain",
               "interaction_ci95_low", "interaction_ci95_high", "scene_ids"), factor_rows)
    write_csv(work / "factorial_by_scene.csv",
              ("metric", "scene_id", "arch_g100_gain", "arch_g50_gain", "interaction_gain"), scene_rows)
    for key in MS_FIELDS:
        common[key] &= np.isfinite(values[key][E2])
    screen = {arm: assess_candidate(arm, values, common, ids) for arm in candidates}
    write_json(work / "screening.json", dict(protocol=dict(SCREEN, ms_ssim_policy=MS_SCREEN_POLICY),
                                             candidates=screen))


def ms_screen_comparison(values, ids, reference, candidate):
    fixed = np.isfinite(values[E2])
    reference_finite = np.isfinite(values[reference])
    candidate_finite = np.isfinite(values[candidate])
    expected = fixed & reference_finite
    common = expected & candidate_finite
    scenes = np.asarray(ids)
    newly_nonfinite = scenes[expected & ~candidate_finite].tolist()
    return dict(
        fixed_e2_count=int(fixed.sum()), reference_valid_count=int(expected.sum()),
        reference_nonfinite_ids=scenes[fixed & ~reference_finite].tolist(),
        candidate_nonfinite_ids=scenes[fixed & ~candidate_finite].tolist(),
        candidate_newly_nonfinite_ids=newly_nonfinite,
        common_ids=scenes[common].tolist(), eligible=bool(common.any() and not newly_nonfinite),
        stats=paired_stats(values, common, reference, candidate),
    )


def assess_candidate(arm, values, common, ids, *, matched_control=None, axes=AXES):
    def pair(control, candidate, key):
        return paired_stats(values[key], common[key], control, candidate)

    def structure_against(reference):
        ms = ms_screen_comparison(values["MS_SSIM"], ids, reference, arm)
        structure = {key: ms["stats"] if key == "MS_SSIM" else pair(reference, arm, key) for key in TARGETS}
        return structure, ms

    def delta(stats, field="delta", default=-float("inf")):
        return stats[field] if stats[field] is not None else default

    if matched_control is None:
        matched_control = ARMS[arm]
    metrics, matched_ms = structure_against(matched_control)
    gains = [key for key, stats in metrics.items()
             if delta(stats) >= TARGETS[key] and (key != "MS_SSIM" or matched_ms["eligible"])]
    losses = [key for key, stats in metrics.items() if delta(stats) < -SCREEN["structure_loss_tolerance"][key]]
    retention_stats = {key: pair(E2, arm, key) for key in RETENTION}
    retained = [key for key, stats in retention_stats.items()
                if delta(stats, "relative_pct") >= (RETENTION[key] - 1) * 100]
    nabf = pair(E2, arm, "Nabf")
    mode_a = len(gains) >= 3 and not losses and len(retained) == len(RETENTION) and (
        matched_ms["eligible"] and delta(nabf, default=float("inf")) <= SCREEN["nabf_max_increase"])
    primary = tuple(TARGETS) + tuple(RETENTION)
    historical_ms = np.isfinite([values["MS_SSIM"][name] for name in (E2, *HISTORY)]).all(axis=0)

    def historical_delta(left, right, key):
        if key == "MS_SSIM":
            return delta(paired_stats(values[key], historical_ms, left, right))
        return delta(pair(left, right, key))

    historical_frontier = [name for name in HISTORY if not any(
        all(historical_delta(name, other, key) >= 0 for key in primary)
        and any(historical_delta(name, other, key) > 0 for key in primary)
        for other in HISTORY if name != other)]
    histories = {}
    for control in historical_frontier:
        structure, historical_coverage = structure_against(control)
        fidelity = {key: pair(control, arm, key) for key in RETENTION}
        structure_gain = any(delta(row) >= TARGETS[key] and row["ci95"] and row["ci95"][0] > 0
                             and (key != "MS_SSIM" or historical_coverage["eligible"])
                             for key, row in structure.items())
        fidelity_gain = any(delta(fidelity[key], "relative_pct") >= 100 * SCREEN["mode_b_information_gain"]
                            and fidelity[key]["ci95"] and fidelity[key]["ci95"][0] > 0
                            for key in ("MI", "FMI", "VIF"))
        balance = all(delta(row) >= -SCREEN["structure_loss_tolerance"][key] for key, row in structure.items())
        balance &= all(delta(row, "relative_pct") >= -100 * SCREEN["mode_b_information_loss_tolerance"]
                       for row in fidelity.values())
        noise = pair(control, arm, "Nabf")
        passed = historical_coverage["eligible"] and (structure_gain or fidelity_gain) and balance and (
            delta(noise, default=float("inf")) <= SCREEN["nabf_max_increase"])
        histories[control] = dict(passed=passed, structure_gain=structure_gain, fidelity_gain=fidelity_gain,
                                  balanced=balance, structure=structure, fidelity=fidelity, nabf=noise,
                                  ms_ssim_coverage=historical_coverage)
    return dict(mode_a_passed=mode_a, mode_b_passed=any(row["passed"] for row in histories.values()),
                architecture_control=matched_control, structure_gains=gains, structure_losses=losses,
                structure=metrics, retention=retention_stats, nabf=nabf, matched_ms_ssim_coverage=matched_ms,
                historical_frontier=histories, axis_pairs={
                    f"{x}/{y}": {key: pair(E2, arm, key) for key in (x, y)} for x, y in axes})


def validate(stage, arm, training, archived, device):
    splits, _ = manifest_pairs(matched.DATA, matched.MANIFEST)
    pool = {pair[0].stem: pair for pair in splits["val"]}
    candidates = () if stage == "controls" else tuple(ARMS) if arm == "all" else (arm,)
    ids = list(pool) if stage == "val1000" else lock_validation()["splits"]["val"]
    split_file = matched.MANIFEST if stage == "val1000" else MANIFEST
    scope = "val200_controls" if stage == "controls" else f"{stage}_screen_v2"
    if arm != "all" and stage != "controls":
        scope += f"_{arm}"
    root = OUTPUT / scope
    paths = evaluation_paths(candidates, training, archived)
    protocol = dict(scene_ids=ids, split_manifest=split_file.as_posix(), split_manifest_sha256=sha256_file(split_file),
                    checkpoints=paths, inference_precision="fp32", metric_profile=DEFAULT_PROFILE,
                    output_policy=matched.POLICY, device=device_identity(device), r6_optical_mix=COMPLEMENT[R6],
                    validation_lock_sha256=sha256_file(MANIFEST),
                    evaluation_source_sha256={name: sha256_file(Path(name)) for name in (
                        "e2_drpr_evaluation.py", "e2_drpr.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py",
                        "run_dcfd_frozen.py", "run_e2_aspr_pilot.py", "rjrf_evaluation.py",
                        "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")})
    if candidates:
        protocol["ms_ssim_screen_policy"] = MS_SCREEN_POLICY
    if root.exists():
        archived_protocol = read_json(root / "run_metadata.json")
        archived_sources = archived_protocol.pop("evaluation_source_sha256")
        current_sources = protocol["evaluation_source_sha256"]
        if archived_protocol != {key: value for key, value in protocol.items() if key != "evaluation_source_sha256"} or (
                not same_scoring_sources(archived_sources, current_sources)):
            raise FileExistsError(f"DRPR evaluation output has different provenance: {root}")
        read_cache(paths, (root,), protocol)
    else:
        work = root.with_name(f".{root.name}-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        roots = [OUTPUT / "val200_controls"]
        if candidates:
            roots.append(OUTPUT / "val200")
            roots.extend(OUTPUT / f"val200_{name}" for name in candidates)
        if stage == "val1000" or (stage == "val200" and arm == "all"):
            roots.extend(OUTPUT / f"val200_screen_v2_{name}" for name in candidates)
        if stage == "val1000":
            roots.append(OUTPUT / "val200_screen_v2")
        cache = read_cache(paths, roots, protocol)
        contrasts = tuple((reference, name) for name in candidates
                          for reference in dict.fromkeys((ARMS[name], E2, *HISTORY)))
        results = infer(tuple(paths), [pool[scene] for scene in ids], device, paths, cache)
        for name in results:
            (work / name).mkdir()
        summaries = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=SOURCE_FIELDS)
        write_json(work / "registry_metrics.json", summaries)
        analyses(work, ids, results, candidates)
        write_json(work / "run_metadata.json", protocol)
        write_json(work / "csv_sha256.json", {
            file.relative_to(work).as_posix(): sha256_file(file) for name in paths for file in (work / name).glob("*.csv")})
        work.rename(root)
    group = f"{GROUP}-{scope.upper()}"
    source = root / "registry_metrics.json"
    register_many_safely([dict(id=f"{group}-{name}", comparable_group=group, dataset="QXS-SAROPT", split="val",
        offset=0, sample_count=len(ids), task="fusion", status="development_validation", method=name,
        result_dir=(root / name).as_posix(), metadata_path=(root / "run_metadata.json").as_posix(),
        raw_metrics=(root / name / "metrics.csv").as_posix(),
        split_manifest=protocol["split_manifest"], split_manifest_sha256=protocol["split_manifest_sha256"],
        checkpoint=paths[name]["checkpoint"], checkpoint_sha256=paths[name]["checkpoint_sha256"],
        metric_profile=DEFAULT_PROFILE, output_policy=matched.POLICY, metrics=metrics,
        metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [name, key] for key in metrics}))
        for name, metrics in read_json(source).items()])
    print(root, flush=True)
