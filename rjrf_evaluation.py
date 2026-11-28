"""Matched RJRF-B evaluation, frozen CF1 interface checks and screening gates."""

import csv
import time
from uuid import uuid4

import numpy as np
import torch

from e2_rjrf import EPSILON, reconstruction_terms
from run_dcfd_frozen import EVALUATOR_FILES, METRICS, quantize, source_pair
from run_dpca_sourcewise import SOURCE_FIELDS, OUTPUT as SOURCE_ARCHIVE, sourcewise
from run_dpca_val200 import CF1 as DPCA_CF1, OUTPUT as DPCA_ARCHIVE, confidence_interval
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_matched_no_pac import register_many
from run_e2_source_interval_val import read_metric_rows
from run_qxs_reference_test1000 import MANIFEST, read_json, write_json
from run_rjrf_frozen import (ARMS, BUDGET, CANDIDATE, CONTROL, GROUP, OUTPUT, PARENT, ROOT, accepted_warmup,
                             checkpoint, load_saved, make_model)
from test_OS import evaluate
from train_direct_fusion import sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE


BASELINE = "CF1-E04"
POLICY = "clamp_then_uint8"
STRUCTURE = {"MS_SSIM": .015, "CC": .025, "SSIM": .005, "SCD": .050}
INCREMENT = {"MS_SSIM": .003, "SSIM": .003, "CC": .010, "SCD": .020}
RETENTION = {"MI": 1., "FMI": 1., "VIF": 1., "Qabf": .5, "MI_S": 1., "VIF_S": 1.}
MS_FIELDS = ("MS_SSIM", "MS_SSIM_O", "MS_SSIM_S")
DIAGNOSTICS = ("clipped_fraction", "curve_rms", "regional_curve_rms", "linear_rms", "curve_ratio",
               "regional_curve_ratio", "pi_spatial_std", "delta_base_rms", "fused_detail_rms",
               "gain_o", "gain_s", "gain_null")


def evaluation_row(terms, stats, optical, sar):
    fused = quantize(terms.raw)
    scores = evaluate(fused, optical, sar, DEFAULT_PROFILE)
    source = sourcewise(fused, optical, sar)
    stats["clipped_fraction"] = ((terms.raw < 0) | (terms.raw > 1)).float().mean()
    diagnostics = [float(stats[name]) if name in stats else None for name in DIAGNOSTICS]
    return scores, tuple(source[name] for name in SOURCE_FIELDS), diagnostics


@torch.inference_mode()
def warmup_check(model, teacher, pairs, device):
    model.eval()
    teacher.eval()
    relative, full_relative, rows = [], [], {BASELINE: [], CANDIDATE: []}
    for pair in pairs:
        _, sar, ycrcb, (o, s) = source_pair(pair, device)
        encoded = teacher.encode_pair(o, s)
        bo, do, bs, ds = encoded
        target = teacher.base_fusion(bo, bs)
        actual = model.base_fusion(bo, bs, do, ds)
        norm = (actual - target).norm()
        relative.append(float(norm / (target.norm() + EPSILON)))
        full_relative.append(float(norm / ((bo + target).norm() + EPSILON)))
        for key, item in ((BASELINE, teacher), (CANDIDATE, model)):
            terms, stats = reconstruction_terms(item, o, s, encoded, diagnostics=True)
            row = evaluation_row(terms, stats, ycrcb[:, :, 0], sar)
            rows[key].append((*row[0], *row[1]))
    old, new = (np.asarray(rows[key]) for key in rows)
    means = {}
    fields = (*METRICS, *SOURCE_FIELDS)
    for i, name in enumerate(fields):
        valid = np.isfinite(old[:, i]) & np.isfinite(new[:, i])
        means[name] = dict(count=int(valid.sum()),
                           baseline=float(old[valid, i].mean()) if valid.any() else None,
                           candidate=float(new[valid, i].mean()) if valid.any() else None)
    losses = {}
    for name in RETENTION:
        control, candidate = means[name]["baseline"], means[name]["candidate"]
        losses[name] = 100 * (control - candidate) / control if control and candidate is not None else None
    error, full_error = float(np.mean(relative)), float(np.mean(full_relative))
    finite = np.isfinite(relative).all() and np.isfinite(full_relative).all()
    severe = any(loss is None or loss > (5 if name == "Qabf" else 10) for name, loss in losses.items())
    close = all(loss is not None and loss <= (2.5 if name == "Qabf" else 5) for name, loss in losses.items())
    return dict(passed=bool(finite and not severe and (error <= .05 or (full_error <= .05 and close))),
                scene_ids=[pair[0].stem for pair in pairs], correction_relative_rms=error if finite else None,
                full_base_relative_rms=full_error if finite else None, retention_loss_pct=losses, metrics=means)


def archived_reference(ids, config):
    dpca_meta, source_meta = (folder / "run_metadata.json" for folder in (DPCA_ARCHIVE, SOURCE_ARCHIVE))
    if not dpca_meta.is_file() or not source_meta.is_file():
        return {}, None
    dpca, source = read_json(dpca_meta), read_json(source_meta)
    reference_ids = dpca["scene_ids"]
    if len(reference_ids) != 200 or not set(reference_ids).intersection(ids):
        return {}, None
    common = dict(split="val", offset=200, scene_ids=reference_ids, metric_profile=DEFAULT_PROFILE,
                  output_policy=POLICY, inference_precision="fp32", split_manifest_sha256=config["split_manifest_sha256"])
    if any(meta.get(key) != value for meta in (dpca, source) for key, value in common.items()):
        raise ValueError("Archived DPCA controls do not match the validation protocol")
    if any(meta["checkpoint_hashes"]["CF1"] != config["parent_checkpoint_sha256"]
           or any(meta["source_sha256"].get(name) != config["source_sha256"][name] for name in EVALUATOR_FILES)
           for meta in (dpca, source)):
        raise ValueError("Archived DPCA controls use different CF1 weights or evaluators")
    official = DPCA_ARCHIVE / DPCA_CF1 / "metrics.csv"
    clipping = DPCA_ARCHIVE / DPCA_CF1 / "diagnostics.csv"
    source_file = SOURCE_ARCHIVE / DPCA_CF1 / "sourcewise_metrics.csv"
    if (source["archive"]["metadata_sha256"] != sha256_file(dpca_meta)
            or source["archive"]["metrics"][DPCA_CF1]["sha256"] != sha256_file(official)
            or source["diagnostic_source_sha256"] != config["source_sha256"]["run_dpca_sourcewise.py"]):
        raise ValueError("DPCA sourcewise archive is inconsistent with the original controls")
    with source_file.open(newline="", encoding="utf-8-sig") as file:
        src = list(csv.DictReader(file))
    with clipping.open(newline="", encoding="utf-8-sig") as file:
        clip = list(csv.DictReader(file))
    if any([row["image"] for row in rows] != reference_ids for rows in (src, clip)):
        raise ValueError("DPCA control scene order differs from its metadata")
    scores = read_metric_rows(official, reference_ids)
    rows = {scene: (metrics[0], tuple(float(parts[key]) for key in SOURCE_FIELDS),
                    (float(info["clipped_fraction"]), *([None] * (len(DIAGNOSTICS) - 1))))
            for scene, metrics, parts, info in zip(reference_ids, scores, src, clip)}
    cache = {scene: rows[scene] for scene in ids if scene in rows}
    provenance = {path.as_posix(): sha256_file(path) for path in (dpca_meta, source_meta, official, clipping, source_file)}
    return cache, provenance


@torch.inference_mode()
def infer(arm, model, pairs, device, cached):
    if model is not None:
        model.eval().requires_grad_(False).to(device)
    result, forward_seconds, fresh = [], 0., 0
    torch.cuda.reset_peak_memory_stats(device)
    for i, pair in enumerate(pairs, start=1):
        scene = pair[0].stem
        if scene in cached:
            result.append(cached[scene])
        else:
            _, sar, ycrcb, (o, s) = source_pair(pair, device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            terms, stats = reconstruction_terms(model, o, s, model.encode_pair(o, s), diagnostics=True)
            torch.cuda.synchronize(device)
            forward_seconds += time.perf_counter() - start
            fresh += 1
            result.append(evaluation_row(terms, stats, ycrcb[:, :, 0], sar))
        if i == 1 or i % 50 == 0 or i == len(pairs):
            print(f"{arm}: {i}/{len(pairs)}", flush=True)
    return result, dict(inferred_scenes=fresh, cached_scenes=len(pairs) - fresh,
                        forward_mean_ms=forward_seconds * 1000 / fresh if fresh else None,
                        peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if fresh else None,
                        parameters=sum(p.numel() for p in model.parameters()) if model is not None else None)


def absolute_gates(deltas, relative, full_ms):
    gains = [key for key, floor in STRUCTURE.items() if deltas.get(key) is not None and deltas[key] >= floor]
    failures = [key for key, limit in RETENTION.items() if relative.get(key) is None or relative[key] < -limit]
    if deltas.get("Nabf") is None or deltas["Nabf"] > 0:
        failures.append("Nabf")
    if not full_ms:
        failures.append("MS_SSIM_coverage")
    return dict(passed=len(gains) >= 2 and bool({"MS_SSIM", "SSIM"}.intersection(gains)) and not failures,
                structure_gains=gains, retention_failures=failures, psnr_auxiliary_met=(deltas.get("PSNR") or 0.) >= .30)


def paired_stats(values, mask, control, arm):
    left, right = values[control][mask], values[arm][mask]
    difference = right - left
    if not len(difference):
        return dict(count=0, baseline=None, candidate=None, delta=None, relative_pct=None, ci95=None)
    average, delta = float(left.mean()), float(difference.mean())
    return dict(count=len(difference), baseline=average, candidate=float(right.mean()), delta=delta,
                relative_pct=100 * delta / average if average > 0 else None, ci95=confidence_interval(difference))


def assess(output, ids, results, summaries, previous=None):
    fields = (*METRICS, *SOURCE_FIELDS)
    arms = tuple(results)
    values = {field: {arm: np.asarray([(*row[0], *row[1])[i] for row in rows])
                      for arm, rows in results.items()} for i, field in enumerate(fields)}
    common = {key: np.isfinite(list(items.values())).all(axis=0) for key, items in values.items()}
    for filename, names in (("comparison_14_metrics.csv", METRICS), ("comparison_sourcewise.csv", SOURCE_FIELDS)):
        write_csv(output / filename, ("metric", "common_count", *arms), (
            (key, int(common[key].sum()), *(float(values[key][arm][common[key]].mean()) if common[key].any() else None
                                            for arm in arms)) for key in names))
    coverage = {}
    for key in MS_FIELDS:
        baseline = np.isfinite(values[key][BASELINE])
        coverage[key] = dict(baseline_valid_count=int(baseline.sum()),
                             baseline_valid_ids=[scene for scene, ok in zip(ids, baseline) if ok], arms={})
        for arm, vector in values[key].items():
            finite = np.isfinite(vector)
            coverage[key]["arms"][arm] = dict(finite_count=int(finite.sum()), finite_fraction=float(finite.mean()),
                lost_ids=[scene for scene, lost in zip(ids, baseline & ~finite) if lost],
                gained_ids=[scene for scene, gained in zip(ids, ~baseline & finite) if gained],
                fixed_cf1=paired_stats(values[key], baseline, BASELINE, arm) if baseline.any() and not (baseline & ~finite).any() else None)
    write_json(output / "coverage.json", coverage)
    all_contrasts = {}
    metric_names = (*STRUCTURE, "PSNR", *RETENTION, "Nabf")
    for control, arm in [(BASELINE, arm) for arm in arms if arm != BASELINE] + [
            (arm, CANDIDATE) for arm in arms if arm not in (BASELINE, CANDIDATE)]:
        name = f"{arm}_vs_{control}"
        all_contrasts[name] = {}
        for key in metric_names:
            mask = common[key]
            if key == "MS_SSIM":
                mask = np.isfinite(values[key][BASELINE])
                if not (np.isfinite(values[key][control][mask]).all() and np.isfinite(values[key][arm][mask]).all()):
                    mask = np.zeros(len(ids), dtype=bool)
            all_contrasts[name][key] = paired_stats(values[key], mask, control, arm)

    def deltas(contrast, name):
        return {key: row[name] for key, row in contrast.items()}

    absolute = {}
    for arm in arms[1:]:
        comparison = all_contrasts[f"{arm}_vs_{BASELINE}"]
        absolute[arm] = absolute_gates(deltas(comparison, "delta"), deltas(comparison, "relative_pct"),
                                       comparison["MS_SSIM"]["count"] > 0)
    increments = {}
    for control in (arm for arm in arms if arm not in (BASELINE, CANDIDATE)):
        comparison = all_contrasts[f"{CANDIDATE}_vs_{control}"]
        positive = [key for key, floor in INCREMENT.items() if (row := comparison[key])["delta"] is not None
                    and row["delta"] >= floor and row["ci95"] is not None and row["ci95"][0] > 0]
        failures = [key for key, limit in RETENTION.items() if comparison[key]["relative_pct"] is None
                    or comparison[key]["relative_pct"] < -limit]
        if comparison["Nabf"]["delta"] is None or comparison["Nabf"]["delta"] > .001:
            failures.append("Nabf")
        if not comparison["MS_SSIM"]["count"]:
            failures.append("MS_SSIM_coverage")
        increments[control] = dict(passed=bool(positive and not failures), structure_gains=positive, retention_failures=failures)
    against_base = all_contrasts[f"{CANDIDATE}_vs_{BASELINE}"]
    severe = [key for key in ("MI", "VIF", "MI_S", "VIF_S") if against_base[key]["relative_pct"] is not None
              and against_base[key]["relative_pct"] < -5]
    sustained = sorted(set(severe).intersection(previous["severe_information_failures"])) if previous else []
    passed = absolute[CANDIDATE]["passed"] and all(result["passed"] for result in increments.values())
    near_structure = [key for key, change in STRUCTURE.items() if against_base[key]["delta"] is not None
                      and against_base[key]["delta"] >= .8 * change]
    near_information = all(against_base[key]["relative_pct"] is not None
                           and against_base[key]["relative_pct"] >= -2 * limit for key, limit in RETENTION.items())
    boundary = (len(near_structure) >= 2 and bool({"MS_SSIM", "SSIM"}.intersection(near_structure)) and near_information
                and against_base["Nabf"]["delta"] is not None and against_base["Nabf"]["delta"] <= .001
                and against_base["MS_SSIM"]["count"] > 0
                and all(result["passed"] for result in increments.values()))
    if passed:
        decision = "passes_screening"
    elif sustained:
        decision = "stop_sustained_information_loss"
    elif boundary:
        decision = "boundary_candidate"
    elif absolute[CANDIDATE]["passed"] or (near_structure and near_information):
        decision = "possible_extension_without_confirmed_increment"
    else:
        decision = "below_gate_review_before_extension"
    write_json(output / "screening.json", dict(passed=passed, boundary_candidate=boundary, decision=decision,
        absolute=absolute, architecture_increments=increments, comparisons=all_contrasts,
        severe_information_failures=severe, sustained_information_failures=sustained,
        thresholds=dict(structure=STRUCTURE, increment=INCREMENT, max_relative_retraction_pct=RETENTION,
                        nabf_vs_cf1=0., nabf_vs_ft=.001)))
    write_json(output / "registry_metrics.json", summaries)
    write_csv(output / "curve_diagnostics.csv", ("arm", "image", *DIAGNOSTICS),
              ((arm, scene, *row[2]) for arm, rows in results.items() for scene, row in zip(ids, rows)))


def output_path(epoch, complete):
    subdir = "val1000" if complete else "val200/offset200"
    return OUTPUT / subdir / f"epoch_{epoch:03d}"


def require_trend(epoch, boundary, config_digest, *, extending=False):
    path = output_path(epoch, False)
    record = read_json(path / "run_metadata.json")
    if (record["config_sha256"] != config_digest or any(record["checkpoint_hashes"][arm] != sha256_file(checkpoint(arm, epoch))
                                                        for arm in ARMS)):
        raise ValueError("val200 screening does not match the selected checkpoints")
    screen = read_json(path / "screening.json")
    if extending:
        if screen["sustained_information_failures"]:
            raise ValueError(f"Stop after sustained information loss in val200: {path / 'screening.json'}")
        return
    if not (screen["passed"] or (boundary and screen["boundary_candidate"] and not screen["sustained_information_failures"])):
        raise ValueError(f"val200 did not qualify this checkpoint for confirmation: {path / 'screening.json'}")


def register_validation(output, epoch, complete, protocol):
    path = output / "registry_metrics.json"
    summaries = read_json(path)
    group = f"{GROUP}-{'VAL1000-BUDGET' if complete else 'VAL200-OFFSET200'}-E{epoch:02d}-REF-FMI"
    register_many([dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", split="val",
                        offset=protocol["offset"], sample_count=len(protocol["scene_ids"]), task="fusion", method=arm,
                        status="development_validation", result_dir=(output / arm).as_posix(),
                        metadata_path=(output / "run_metadata.json").as_posix(), checkpoint=path_value,
                        checkpoint_sha256=protocol["checkpoint_hashes"][arm], split_manifest=MANIFEST.as_posix(),
                        split_manifest_sha256=protocol["split_manifest_sha256"], metric_profile=DEFAULT_PROFILE,
                        output_policy=POLICY, metrics=summaries[arm], metric_source=dict(type="json_paths",
                            path=path.as_posix(), paths={key: [arm, key] for key in summaries[arm]}))
                   for arm, path_value in protocol["checkpoints"].items()])


def evaluate_epochs(epochs, complete, device, parent, config, digest, val_pairs):
    offset, count = (0, 1000) if complete else (200, 200)
    pairs = val_pairs[offset:offset + count]
    ids = [pair[0].stem for pair in pairs]
    if len(ids) != count:
        raise ValueError("Unexpected QXS validation size")
    warm = accepted_warmup(digest)
    cached, archive = archived_reference(ids, config)
    for epoch in sorted(set(epochs)):
        candidates = (*ARMS, BUDGET) if complete else ARMS
        paths = {BASELINE: PARENT, **{arm: checkpoint(arm, epoch) for arm in candidates}}
        hashes = {arm: sha256_file(path) for arm, path in paths.items()}
        saved = {arm: load_saved(arm, epoch, digest) for arm in candidates}
        if saved[CANDIDATE]["warmup_sha256"] != warm["checkpoint_sha256"]:
            raise ValueError("Validation checkpoint has different warmup provenance")
        if complete:
            lineage = saved[BUDGET]["lineage"]
            formal = sum(row["successful_updates"] for row in saved[CANDIDATE]["history"])
            control = sum(row["successful_updates"] for row in saved[CONTROL]["history"])
            extra = saved[BUDGET]["history"][0]["successful_updates"]
            if (lineage["control_sha256"] != hashes[CONTROL] or lineage["candidate_sha256"] != hashes[CANDIDATE]
                    or formal + warm["updates"]["successful_updates"] != control + extra):
                raise ValueError("val1000 requires a CF1-FT control with matching successful update budget")
        protocol = dict(split="val", offset=offset, scene_ids=ids, epoch=epoch, inference_precision="fp32",
                        checkpoints={arm: path.as_posix() for arm, path in paths.items()}, checkpoint_hashes=hashes,
                        config=(ROOT / "config.json").as_posix(), config_sha256=digest,
                        split_manifest=MANIFEST.as_posix(), split_manifest_sha256=config["split_manifest_sha256"],
                        source_sha256=config["source_sha256"], metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
                        cached_cf1=archive, cached_cf1_count=len(cached), warmup_sha256=warm["checkpoint_sha256"],
                        warmup_successful_updates=warm["updates"]["successful_updates"])
        output = output_path(epoch, complete)
        previous_screen = output_path(1, False) / "screening.json"
        previous = None
        if not complete and epoch == 2 and previous_screen.is_file():
            previous_meta = previous_screen.with_name("run_metadata.json")
            previous_record = read_json(previous_meta)
            if previous_record["config_sha256"] == digest and all(previous_record["checkpoint_hashes"][arm]
                    == sha256_file(checkpoint(arm, 1)) for arm in ARMS):
                previous = read_json(previous_screen)
                protocol["previous_screen_sha256"] = sha256_file(previous_screen)
        if output.exists():
            if read_json(output / "run_metadata.json") != protocol:
                raise FileExistsError(f"Preserve previous RJRF validation: {output}")
        else:
            work = output.with_name(f".{output.name}-pending-{uuid4().hex}")
            work.mkdir(parents=True)
            results, efficiency = {}, {}
            for arm in paths:
                (work / arm).mkdir()
                model = None if arm == BASELINE and len(cached) == len(ids) else make_model(arm, parent)
                if arm in saved:
                    model.load_state_dict(saved[arm]["model"], strict=True)
                results[arm], efficiency[arm] = infer(arm, model, pairs, device, cached if arm == BASELINE else {})
                del model
            contrasts = [(BASELINE, arm) for arm in candidates] + [(arm, CANDIDATE) for arm in candidates if arm != CANDIDATE]
            summaries = summarize(work, ids, results, contrasts, diagnostic_fields=DIAGNOSTICS, source_metrics=SOURCE_FIELDS)
            assess(work, ids, results, summaries, previous)
            write_json(work / "efficiency.json", efficiency)
            write_json(work / "run_metadata.json", protocol)
            work.rename(output)
        register_validation(output, epoch, complete, protocol)
        decision = read_json(output / "screening.json")["decision"]
        print(f"RJRF epoch {epoch}: {decision} ({output / 'screening.json'})", flush=True)


def interactive_screen():
    changes = {key: float(input(f"{key} absolute change (negative for decrease): "))
               for key in (*STRUCTURE, "Nabf")}
    relative = {key: float(input(f"{key} relative change in percent: ")) for key in RETENTION}
    if not all(np.isfinite(value) for value in (*changes.values(), *relative.values())):
        raise ValueError("Enter finite metric changes")
    coverage = input("All CF1 MS-SSIM scenes retained? [y/N] ").strip().lower() == "y"
    result = absolute_gates(changes, relative, coverage)
    print(f"CF1-E04 gate passed: {result['passed']}")
    print(f"Structure targets met: {', '.join(result['structure_gains'])}")
    print(f"Retention failures: {', '.join(result['retention_failures'])}")
