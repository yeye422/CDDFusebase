"""Run the frozen information-addition versus information-substitution experiment."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import e2_mcrl_v2_evaluation as common
import e2_mcrl_v31_diagnostics as v31
import run_e2_mcrl_v2_pilot as v2
from e2_mcrl_v31_loss import MCRLV31Loss
from e2_substitution_probe import BASE_SUB, BUDGET, METHODS, RAW_METHODS, RMS_TOLERANCE, SPEC, build_candidates
from run_e2_aspr_pilot import write_csv
from run_e2_drpr_pilot import register_many_safely
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file

OUTPUT = Path("test_result/e2_substitution_probe_v1")
MATURE_OUTPUT = OUTPUT.with_name("e2_substitution_probe_v2_e16")
MATURE_GROUP = "QXS-E2-SUBSTITUTION-PROBE-V2"
HISTORICAL = v31.OUTPUT / "p0_probe"
GROUP = "QXS-E2-SUBSTITUTION-PROBE-V1"
BASE, HIST = "Base", "P0-Amp"
RMS_ARMS = tuple(f"RMS-{arm}" for arm in METHODS)
RAW_ARMS = tuple(f"Alpha1-{arm}" for arm in RAW_METHODS)
FIELDS = common.previous.FIELDS
SOURCE_FIELDS = common.v1.matched.PAIR_FIELDS
METRICS = common.reference.METRICS
MS_FIELDS = common.reference.MS_FIELDS
WEAK = dict(CC=.010, MS_SSIM=.005, SSIM=.0025, PSNR=.150)
FLOORS = dict(MI=4.45, FMI=.7090, VIF=.3958, Qabf=.8083, SCD=1.45)
NABF_CAP = .03366
OPTICAL = dict(CC_O=.020, MI_O=.020, VIF_O=.005)
SAR_MARGINS = dict(MI_S=.05, VIF_S=.01)
BINS = 32
PAIR_COLUMNS = ("control", "candidate", "metric", "pair_count", "control_mean", "candidate_mean", "delta",
                "relative_pct", "ci95_low", "ci95_high")


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def history(ids, checkpoint, protocol):
    meta = read_json(HISTORICAL / "run_metadata.json")
    for key in ("scene_ids", "split_manifest_sha256", "device", "metric_profile", "inference_precision", "output_policy"):
        if meta[key] != protocol[key]:
            raise ValueError(f"Historical P0-Amp differs in {key}")
    score_files = ("e2_drpr_evaluation.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py", "run_dcfd_frozen.py",
                   "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")
    source_hashes = [{key: source["evaluation_source_sha256"].get(key) for key in score_files}
                     for source in (meta, protocol)]
    if not common.reference.same_scoring_sources(*source_hashes):
        raise ValueError("Historical P0-Amp metric implementation differs")
    if meta["checkpoints"][v31.H]["checkpoint_sha256"] != checkpoint["checkpoint_sha256"] or meta["budget"] != .025:
        raise ValueError("Historical P0-Amp uses a different checkpoint or probe budget")
    checks = read_json(HISTORICAL / "result_checksums.json")
    recovered = {}
    for arm, archived in ((BASE, "P0-Base"), (HIST, "P0-Amp")):
        matrices = []
        for file, fields in (("metrics.csv", METRICS), ("diagnostics.csv", SOURCE_FIELDS)):
            path = f"{archived}/{file}"
            if sha256_file(HISTORICAL / path) != checks[path]:
                raise ValueError(f"Historical P0 CSV checksum mismatch: {path}")
            rows = [row for row in load_rows(HISTORICAL / path) if row["image"] not in ("mean", "std")]
            if [row["image"] for row in rows] != ids:
                raise ValueError(f"Historical P0 scene order mismatch: {path}")
            matrices.append([tuple(float(row[field]) for field in fields) for row in rows])
        recovered[arm] = [(a, b, ()) for a, b in zip(*matrices)]
    return recovered, {file: sha256_file(HISTORICAL / file) for file in ("run_metadata.json", "result_checksums.json")}


def histograms(image, optical, sar, valid, support):
    statistics, tables = [], {}
    fused = image.astype(np.int64)
    for source_name, source in (("O", optical), ("S", sar)):
        bins = source.astype(np.int64) // (256 // BINS) * BINS + fused // (256 // BINS)
        for scope, mask in (("valid", valid), ("support", support)):
            count = int(mask.sum())
            if count == 0:
                statistics.append((source_name, scope, 0, None, None))
                continue
            table = np.bincount(bins[mask], minlength=BINS * BINS).reshape(BINS, BINS)
            p = table / count
            marginal = p.sum(axis=1)
            conditionals = p / np.maximum(marginal[:, None], 1e-12)
            mean = conditionals @ np.arange(BINS)
            variance = (conditionals * (np.arange(BINS) - mean[:, None])**2).sum(axis=1)
            entropy = -(p * np.log2(np.maximum(conditionals, 1e-12))).sum()
            sigma = (marginal * variance).sum()**.5 * (256 // BINS)
            statistics.append((source_name, scope, count, float(sigma), float(entropy)))
            tables[source_name, scope] = p
    return statistics, tables


def boundary_statistics(image, baseline, support, valid, protection, points):
    residual = image.clamp(0, 1) - baseline.clamp(0, 1)
    high_protection = valid & (protection >= .5)
    changes = []
    for change, edge in (
        (residual[..., 1:] - residual[..., :-1], (support[..., 1:] ^ support[..., :-1]) & valid[..., 1:] & valid[..., :-1]),
        (residual[..., 1:, :] - residual[..., :-1, :], (support[..., 1:, :] ^ support[..., :-1, :]) & valid[..., 1:, :] & valid[..., :-1, :]),
    ):
        changes.append((torch.where(edge, change.abs(), 0.).sum(), edge.sum()))
    count = int(sum(edge for _, edge in changes))
    return dict(changed_fraction=float(((residual.abs() > 1e-7) & valid).sum() / valid.sum().clamp_min(1)),
                protected_rms=float(v31.rms(residual, high_protection)),
                point_rms=float(v31.rms(residual, points)), boundary_pairs=count,
                boundary_mean_change=float(sum(amount for amount, _ in changes)) / count if count else 0.)


def preview(path, scene, optical, sar, base, images, support):
    def diff(key):
        change = images[key].astype(np.float32) - base.astype(np.float32)
        return np.uint8(np.clip(128 + 127 * change / (.05 * 255), 0, 255))
    rows = (("Optical", optical), ("SAR", sar), ("Base", base), ("Support", support.astype(np.uint8) * 255),
            ("RMS DetailAdd", images["RMS-DetailAdd"]), ("RMS DetailSub", images["RMS-DetailSub"]),
            ("RMS FullSub", images["RMS-FullSub"]), ("RMS SparseAmp", images["RMS-SparseAmp"]),
            ("Alpha1 DetailAdd", images["Alpha1-DetailAdd"]), ("Alpha1 DetailSub", images["Alpha1-DetailSub"]),
            ("DetailAdd - Base (+/- .05)", diff("RMS-DetailAdd")), ("DetailSub - Base (+/- .05)", diff("RMS-DetailSub")))
    if "RMS-BaseSub" in images:
        rows += (("RMS BaseSub", images["RMS-BaseSub"]), ("BaseSub - Base (+/- .05)", diff("RMS-BaseSub")))
    size, header, label = 192, 25, 20
    sheet = Image.new("RGB", (4 * size, header + ((len(rows) + 3) // 4) * (size + label)), (18, 24, 31))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"QXS scene {scene}", fill="white")
    for i, (name, image) in enumerate(rows):
        x, y = i % 4 * size, header + i // 4 * (size + label)
        thumb = Image.fromarray(image).convert("RGB")
        thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x + (size - thumb.width) // 2, y))
        draw.text((x + 4, y + size + 3), name, fill="white")
    sheet.save(path)


def evaluate(work, ids, pairs, checkpoint, base, device, protocol, archived):
    include_base = base == common.reference.E2
    results = {arm: [] for arm in (BASE, *matching_arms(include_base), *RAW_ARMS)}
    spatial, projection, hist_summary, hash_tables = [], [], [], {}
    matched = []
    criterion = MCRLV31Loss().to(device)
    (work / "images").mkdir()
    with torch.no_grad():
        for index, (_, scene, optical, sar, fused, o, s, valid) in enumerate(
                common.predictions({base: checkpoint}, pairs, device, protocol["sar_invalid_threshold"])):
            candidates, control = build_candidates(criterion, fused, o, s, valid, include_base_sub=include_base)
            support, points = control["support"], control["points"]
            area = int(support.sum())
            valid_count = int(valid.sum())
            if area > valid_count // 5 or bool((support & points).any()) or bool((support & ~valid).any()):
                raise ValueError(f"Invalid spatial support in scene {scene}")
            matched.append(control["matched"])
            quantized = {}
            valid_np, support_np = (mask[0, 0].cpu().numpy() for mask in (valid, support))
            for arm, item in ((BASE, dict(image=fused, actual_rms=0., support_rms=0., raw_rms=0., scale=0.,
                                            max_rms=0., clipping_fraction=0.)), *candidates.items()):
                image = item["image"]
                if not torch.equal(image[~support], fused[~support]):
                    raise ValueError(f"Intervention changed an out-of-support pixel: {scene}/{arm}")
                quality_image = common.quantize(image)
                quantized[arm] = quality_image
                cached = archived.get(arm)
                result = cached[index] if cached else common.reference.score(quality_image, optical, sar)
                if arm.startswith("RMS-") and max(item["actual_rms"], item["raw_rms"]) > BUDGET + RMS_TOLERANCE:
                    raise ValueError(f"RMS exceeded budget: {scene}/{arm}")
                results[arm].append(result)
                boundary = boundary_statistics(image, fused, support, valid, control["protection"], points)
                if boundary["protected_rms"] or boundary["point_rms"]:
                    raise ValueError(f"Intervention touched protected SAR in scene {scene}/{arm}")
                spatial.append(dict(method=arm, scene_id=scene, matched=control["matched"], target_rms=control["target_rms"],
                    valid_pixels=valid_count, support_pixels=area, support_fraction=area / max(valid_count, 1),
                    eligible_pixels=int(control["eligible"].sum()), protected_point_pixels=int(points.sum()),
                    weight_max=float(control["weight"].max()), **{key: val for key, val in item.items() if key != "image"},
                    **boundary))
                projection.extend((arm, scene, row["scale"], row["block"], row["side"], row["pixels"],
                                   row["conditional_gain"], row["residual_variance"], row["ols"], row["direct"])
                                  for row in v31.diagnostic_rows(criterion, image, o, s, valid))
                hist, tables = histograms(quality_image, optical, sar, valid_np, support_np)
                hist_summary.extend((arm, scene, *row) for row in hist)
                for (side, scope), table in tables.items():
                    key = (arm, side, scope)
                    accumulator, n = hash_tables.get(key, (0, 0))
                    hash_tables[key] = (accumulator + table, n + 1)
            if scene in protocol["preview_scene_ids"]:
                preview(work / "images" / f"{scene}.png", scene, optical, sar, quantized[BASE], quantized,
                        support_np)
    if len(matched) != len(ids):
        raise RuntimeError("Incomplete probe")
    if HIST in archived:
        results[HIST] = archived[HIST]
    write_csv(work / "spatial_support.csv", tuple(spatial[0]), (r.values() for r in spatial))
    write_csv(work / "conditional_projection.csv", ("method", "scene_id", "scale", "block", "side", "pixels",
                                                     "conditional_gain", "residual_variance", "ols", "direct_corr"), projection)
    write_csv(work / "histogram_statistics.csv", ("method", "scene_id", "source", "scope", "pixels",
                "conditional_fused_sd_gray8", "conditional_fused_entropy_bits"), hist_summary)
    write_csv(work / "joint_histograms.csv", ("method", "source", "scope", "scene_count", "source_bin",
                "fused_bin", "mean_scene_probability"), ((*key, n, i, j, total[i, j] / n)
                for key, (total, n) in hash_tables.items() for i in range(BINS) for j in range(BINS)))
    return results, np.asarray(matched, dtype=bool)


def matching_arms(include_base):
    return (*RMS_ARMS, f"RMS-{BASE_SUB}") if include_base else RMS_ARMS


def paired(values, ids, left, right, cohort, panel=()):
    stats, coverage = {}, {}
    for metric, arrays in values.items():
        expected = cohort & np.isfinite(arrays[left])
        common_mask = expected & np.isfinite(arrays[right])
        if panel:
            common_mask &= np.isfinite([arrays[name] for name in panel]).all(axis=0)
        stats[metric] = common.paired_stats(arrays, common_mask, left, right)
        if metric in MS_FIELDS:
            lost = np.asarray(ids)[expected & ~np.isfinite(arrays[right])].tolist()
            coverage[metric] = dict(reference_valid=int(expected.sum()), common=int(common_mask.sum()),
                                    new_nonfinite_ids=lost, eligible=bool(common_mask.any() and not lost))
    return stats, coverage


def credible(stats, bound=0.):
    return (common.at_least(stats["delta"], bound) and stats["ci95"] is not None and stats["ci95"][0] > 0.)


def candidate_screen(stats, coverage, *, sar_guard=False):
    gains = [key for key, bound in WEAK.items() if credible(stats[key], bound)]
    fidelity = {key: common.at_least(stats[key]["candidate"], bound) for key, bound in FLOORS.items()}
    fidelity["Nabf"] = common.at_most(stats["Nabf"]["candidate"], NABF_CAP)
    optical_gains = [key for key, bound in OPTICAL.items() if common.at_least(stats[key]["delta"], bound)]
    optical_noninferior = all(common.at_least(stats[key]["delta"], -OPTICAL[key]) for key in ("MI_O", "VIF_O"))
    optical_pass = "CC_O" in optical_gains and len(optical_gains) >= 2 and optical_noninferior
    structure_pass = len(gains) >= 2 and any(key in gains for key in ("CC", "MS_SSIM"))
    if sar_guard:
        fidelity.update({key: stats[key]["ci95"] is not None and stats[key]["ci95"][0] >= -margin
                         for key, margin in SAR_MARGINS.items()})
    return dict(passed=structure_pass and all(fidelity.values()) and optical_pass and all(
                    coverage[key]["eligible"] for key in ("MS_SSIM", "MS_SSIM_O")),
                structure_pass=structure_pass, structure_gains=gains, fidelity=fidelity, optical_pass=optical_pass,
                optical_gains=optical_gains, optical_noninferior=optical_noninferior, ms_ssim_coverage=coverage,
                paired_metrics=stats)


def relative_screen(stats, coverage):
    similar_structure = all(common.at_least(stats[key]["delta"], -t / 2) for key, t in WEAK.items())
    similar_fidelity = all(stats[key]["relative_pct"] is not None and abs(stats[key]["relative_pct"]) <= 3.
                           for key in ("MI", "FMI", "VIF", "Qabf"))
    similar_fidelity &= common.at_most(stats["Nabf"]["delta"], .005)
    fidelity_advantage = similar_structure and credible(stats["MI"]) and credible(stats["VIF"])
    optical_advantage = (similar_fidelity and credible(stats["CC_O"]) and
                         any(credible(stats[key]) for key in ("MI_O", "VIF_O")) and
                         all(common.at_least(stats[key]["delta"], -OPTICAL[key]) for key in ("MI_O", "VIF_O")))
    return dict(passed=(fidelity_advantage or optical_advantage) and all(
                    coverage[key]["eligible"] for key in ("MS_SSIM", "MS_SSIM_O")),
                fidelity_advantage=fidelity_advantage, optical_advantage=optical_advantage,
                structure_noninferior=similar_structure, similar_fidelity=similar_fidelity,
                ms_ssim_coverage=coverage)


def comparison_rows(label, left, right, stats):
    return [(label, left, right, key, row["count"], row["baseline"], row["candidate"], row["delta"],
             row["relative_pct"], *(row["ci95"] or (None, None))) for key, row in stats.items()]


def analyze(work, ids, results, matched, *, include_base=False):
    values = {key: {name: np.asarray([(*quality, *source)[index] for quality, source, _ in rows], dtype=float)
                    for name, rows in results.items()} for index, key in enumerate(FIELDS)}
    all_scenes = np.ones(len(ids), dtype=bool)
    rms_rows, injection_rows, history_rows, screens, relative = [], [], [], {}, {}
    rms_arms = matching_arms(include_base)
    panel = (BASE, *rms_arms) if include_base else ()
    compare = [("RMS-DetailAdd", "RMS-DetailSub"), ("RMS-DetailAdd", "RMS-FullSub"),
               ("RMS-FullSub", "RMS-DetailSub")]
    if include_base:
        compare.extend((("RMS-DetailAdd", "RMS-BaseSub"), ("RMS-BaseSub", "RMS-DetailSub"),
                        ("RMS-BaseSub", "RMS-FullSub")))
    for left, right in (*((BASE, arm) for arm in rms_arms), *compare):
        stats, coverage = paired(values, ids, left, right, matched, panel)
        rms_rows.extend(comparison_rows("matched_rms", left, right, stats))
        if left == BASE:
            screens[right] = candidate_screen(stats, coverage, sar_guard=include_base)
        else:
            relative[f"{right}-vs-{left}"] = relative_screen(stats, coverage)
    for left, right in ((BASE, RAW_ARMS[0]), (BASE, RAW_ARMS[1]), (BASE, RAW_ARMS[2]),
                        ("Alpha1-DetailAdd", "Alpha1-DetailSub"), ("Alpha1-FullSub", "Alpha1-DetailSub")):
        stats, _ = paired(values, ids, left, right, all_scenes)
        label = ("matched_injection_alpha_1" if (left, right) == ("Alpha1-DetailAdd", "Alpha1-DetailSub") else
                 "native_alpha_1")
        injection_rows.extend(comparison_rows(label, left, right, stats))
    if HIST in results:
        for left, right in ((BASE, HIST), (HIST, "RMS-SparseAmp")):
            stats, _ = paired(values, ids, left, right, all_scenes if right == HIST else matched)
            history_rows.extend(comparison_rows("historical_unequal_budget", left, right, stats))
    for name, rows in (("matched_rms_comparison.csv", rms_rows), ("matched_injection_comparison.csv", injection_rows),
                       ("paired_comparison.csv", rms_rows + injection_rows + history_rows)):
        write_csv(work / name, ("protocol", *PAIR_COLUMNS), rows)
    substitutions = ("RMS-DetailSub", "RMS-FullSub", "RMS-BaseSub") if include_base else ("RMS-DetailSub", "RMS-FullSub")
    passed = [name for name in substitutions if screens[name]["passed"] and relative[f"{name}-vs-RMS-DetailAdd"]["passed"]]
    write_json(work / "screening.json", dict(qualified_substitution=passed, matched_scenes=int(matched.sum()),
              unmatched_scenes=np.asarray(ids)[~matched].tolist(), rms_screening=screens, relative_substitution=relative,
              weak_thresholds=WEAK, fidelity_floors=FLOORS, nabf_cap=NABF_CAP, optical_thresholds=OPTICAL,
              sar_noninferiority_ci_margins=SAR_MARGINS if include_base else {},
              optical_other_max_decline={k: OPTICAL[k] for k in ("MI_O", "VIF_O")},
              h1_history_note="Historical P0-Amp uses 0.025 and full support; current SparseAmp uses matched RMS capped at 0.01.",
              relative_policy=dict(structure_tolerance={key: bound / 2 for key, bound in WEAK.items()},
                                   similarity_fidelity_pct=3., max_nabf_increase=.005,
                                   credible_gain="paired bootstrap lower confidence bound > 0")))
    return values


def write_metrics(work, ids, results, matched, values, *, include_base=False):
    for name, fields, col in (("metrics.csv", METRICS, 0), ("sourcewise.csv", SOURCE_FIELDS, 1)):
        common.previous.write_panel(work / name, ids, fields,
            {arm: [row[col] for row in rows] for arm, rows in results.items()})
    for arm in results:
        (work / arm).mkdir()
        for name, fields, col in (("metrics.csv", METRICS, 0), ("sourcewise.csv", SOURCE_FIELDS, 1)):
            write_csv(work / arm / name, ("image", *fields),
                      ((scene, *row[col]) for scene, row in zip(ids, results[arm])))
    panels = {}
    for cohort, arms, mask in (("matched_rms", (BASE, *matching_arms(include_base)), matched),
                               ("native_alpha_1", (BASE, *RAW_ARMS), np.ones(len(ids), dtype=bool))):
        counts = {metric: mask & np.isfinite([values[metric][arm] for arm in arms]).all(axis=0) for metric in METRICS}
        panels[cohort] = dict(scenes=int(mask.sum()), common_metric_counts={key: int(value.sum()) for key, value in counts.items()},
            metrics={arm: {key: float(values[key][arm][valid].mean()) for key, valid in counts.items() if valid.any()} for arm in arms})
    write_json(work / "registry_metrics.json", panels)


def register(root, protocol, checkpoint, base):
    source = root / "registry_metrics.json"
    entries = []
    for cohort, panel in read_json(source).items():
        if not panel["scenes"]:
            continue
        prefix = MATURE_GROUP if base == common.reference.E2 else GROUP
        group = f"{prefix}-{base.upper()}-{cohort.upper()}"
        for arm, metrics in panel["metrics"].items():
            entries.append(dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", method=arm,
                split="val", offset=0, sample_count=panel["scenes"], task="fusion", status="diagnostic_fixed_subset",
                result_dir=(root / arm).as_posix(), metadata_path=(root / "run_metadata.json").as_posix(),
                raw_metrics=(root / arm / "metrics.csv").as_posix(), split_manifest=protocol["split_manifest"],
                split_manifest_sha256=protocol["split_manifest_sha256"], **checkpoint,
                metric_profile=protocol["metric_profile"], output_policy=protocol["output_policy"], metrics=metrics,
                metric_source=dict(type="json_paths", path=source.as_posix(),
                    paths={key: [cohort, "metrics", arm, key] for key in metrics})))
    register_many_safely(entries)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--base", choices=(v31.H, common.reference.E2), default=v31.H)
    parser.add_argument("--smoke", action="store_true", help="Check the first val200 scene without publishing")
    args = parser.parse_args()
    device = common.v1.cuda_device(args.device)
    _, config, _, _ = common.v1.matched.inputs(device)
    base = args.base
    include_base = base == common.reference.E2
    if base == v31.H:
        record = v2.epoch_record(v31.H, 1)
        if record["protocol"]["base"]["matched_training"] != config:
            raise ValueError("V2-H does not use the locked matched protocol")
        checkpoint = common.checkpoint_record(record)
        root = OUTPUT
    else:
        checkpoint = common.v1.matched.verified_checkpoint(common.v1.matched.CHECKPOINT, config["parent_checkpoint_sha256"])
        root = MATURE_OUTPUT
    ids, pairs, manifest = common.data("val200")
    if len(ids) != 200:
        raise ValueError("Expected the fixed val200 benchmark")
    previews = [ids[int(index)] for index in np.linspace(0, len(ids) - 1, 24)]
    sources = ("run_e2_substitution_probe.py", "e2_substitution_probe.py", "e2_mcrl_v31_loss.py", "e2_mcrl_v31_diagnostics.py")
    protocol = common.protocol_for("substitution_probe", config, {base: checkpoint}, ids, manifest, device,
        support_and_dose=SPEC, preview_scene_ids=previews, preview_difference_scale=.05,
        histogram_bins=BINS, training_updates=0,
        rms_methods=matching_arms(include_base), sar_noninferiority_margin=SAR_MARGINS if include_base else {},
        substitution_source_sha256={name: sha256_file(Path(name)) for name in sources})
    if args.smoke:
        _, scene, optical, sar, fused, o, s, valid = next(common.predictions(
            {base: checkpoint}, pairs[:1], device, protocol["sar_invalid_threshold"]))
        candidates, control = build_candidates(MCRLV31Loss().to(device), fused, o, s, valid, include_base_sub=include_base)
        for name in matching_arms(include_base):
            item = candidates[name]
            image = item["image"]
            if (max(item["actual_rms"], item["raw_rms"]) > BUDGET + RMS_TOLERANCE
                    or not torch.equal(image[~control["support"]], fused[~control["support"]])
                    or not torch.equal(image[control["points"]], fused[control["points"]])):
                raise ValueError(f"{name} failed the RMS or spatial protection check")
            common.reference.score(common.quantize(image), optical, sar)
        print(f"Smoke {scene}: {matching_arms(include_base)}, matched={control['matched']}, RMS={control['target_rms']:.7f}")
        return
    archived = {}
    if base == v31.H:
        archived, checksums = history(ids, checkpoint, protocol)
        protocol["historical_p0_amp"] = dict(root=HISTORICAL.as_posix(), budget=.025, **checksums)
    if not common.revision_checked(root, protocol):
        work = common.v1.pending(root)
        results, matched = evaluate(work, ids, pairs, checkpoint, base, device, protocol, archived)
        values = analyze(work, ids, results, matched, include_base=include_base)
        write_metrics(work, ids, results, matched, values, include_base=include_base)
        common.publish(work, root, protocol)
    register(root, protocol, checkpoint, base)
    print(root, flush=True)


if __name__ == "__main__":
    main()
