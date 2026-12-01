"""Versioned ICCR summaries and QXS holdout without retraining."""

import argparse
import csv
import os
from pathlib import Path, WindowsPath
from uuid import uuid4

import numpy as np
import torch

import run_e2_iccr_screen as previous
from direct_fusion import DirectFusionCDDFuse
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import write_csv
from run_e2_matched_no_pac import register_many
from run_e2_source_interval_val import read_metric_rows
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs


E2 = previous.E2
ANCHORS = ("R1", "R2")
GATES = dict(previous.GATES, sar_min_delta={"CC_S": -.02, "SSIM_S": -.02, "MS_SSIM_S": -.02},
             fixed_baseline_coverage=list(previous.MS_FIELDS))
ROOT = Path("test_result/e2_iccr_validation_v2")


def cuda_device(requested):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch.device(requested)


def archive(ids, digest):
    _, refs = previous.archive_rows(ids, digest)
    source = previous.OUTPUT
    metadata = source / "run_metadata.json"
    saved = read_json(metadata)
    if (saved["scene_ids"], saved["split_manifest_sha256"], saved["archive"], saved["metric_profile"],
            saved["output_policy"], saved["runner_sha256"], saved["source_pairs"], saved["optical_complement"]
            ) != (ids, digest, refs, previous.DEFAULT_PROFILE, previous.POLICY,
                  sha256_file(Path(previous.__file__)), previous.DIRECT, previous.COMPLEMENT):
        raise ValueError(f"ICCR v1 archive provenance mismatch: {metadata}")
    checkpoints = {arm: {key: row[key] for key in ("checkpoint", "checkpoint_sha256")}
                   for arm, row in refs["arms"].items()}
    results, hashes = {}, {}
    for arm in (*previous.REFERENCES, *previous.DIRECT, *previous.COMPLEMENT):
        aggregate, diagnostics = (source / arm / name for name in ("metrics.csv", "diagnostics.csv"))
        scores = read_metric_rows(aggregate, ids)
        with diagnostics.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != ["image", *previous.PAIR_FIELDS]:
                raise ValueError(f"Invalid sourcewise schema: {diagnostics}")
            rows = list(reader)
        if [row["image"] for row in rows] != ids:
            raise ValueError(f"Invalid sourcewise scene order: {diagnostics}")
        results[arm] = [(score[0], tuple(float(row[key]) for key in previous.PAIR_FIELDS), ())
                        for score, row in zip(scores, rows)]
        hashes.update({path.as_posix(): sha256_file(path) for path in (aggregate, diagnostics)})
        if arm in previous.COMPLEMENT:
            checkpoints[arm] = checkpoints[E2]
    return results, checkpoints, dict(metadata=metadata.as_posix(), metadata_sha256=sha256_file(metadata), rows_sha256=hashes)


def new_screen(comparison, coverage):
    deltas = {key: row["delta"] for key, row in comparison.items()}
    structure = GATES["structure"]
    gains = [key for key, threshold in structure.items() if deltas[key] is not None and deltas[key] >= threshold]
    weak = [key for key in structure if deltas[key] is None or deltas[key] < GATES["remaining_structure_min_delta"]]
    retained = {key: comparison[key]["candidate"] / comparison[key]["baseline"]
                if comparison[key]["candidate"] is not None and (comparison[key]["baseline"] or 0.) > 0. else None
                for key in GATES["min_retained"]}
    deficits = [key for key, floor in GATES["min_retained"].items() if retained[key] is None or retained[key] < floor]
    sar = [key for key, floor in GATES["sar_min_delta"].items() if deltas[key] is None or deltas[key] < floor]
    missing = [key for key in previous.MS_FIELDS if coverage[key]["lost_ids"] or not coverage[key]["baseline_count"]]
    optical = deltas["CC_O"] is not None and deltas["CC_O"] >= GATES["min_optical_cc_delta"]
    nabf = deltas["Nabf"] is not None and deltas["Nabf"] <= GATES["max_nabf_delta"]
    return dict(passed=len(gains) >= GATES["min_structure_passes"] and not (weak or deficits or sar or missing)
                       and optical and nabf, structure_gains=gains, structure_negative_or_undefined=weak,
                retained=retained, retention_failures=deficits, sar_structure_failures=sar, coverage_failures=missing,
                optical_cc_passed=optical, nabf_passed=nabf,
                psnr_target_met=deltas["PSNR"] is not None and deltas["PSNR"] >= GATES["psnr_target_db"])


def export(work, ids, results):
    fields = previous.FIELDS
    if any(len(rows) != len(ids) for rows in results.values()):
        raise ValueError("Metric rows must follow the full scene manifest")
    fusion = [arm for arm in results if arm not in ANCHORS]
    values = {key: {arm: np.asarray([(*row[0], *row[1])[i] for row in rows], dtype=float)
                    for arm, rows in results.items()} for i, key in enumerate(fields)}
    cohorts = {key: (np.isfinite(series[E2]) if key in previous.MS_FIELDS else
                    np.isfinite([series[arm] for arm in fusion]).all(axis=0)) for key, series in values.items()}
    summaries, counts, coverage = {}, {}, {}
    for arm, rows in results.items():
        folder = work / arm
        folder.mkdir()
        means, stds = {}, {}
        counts[arm], coverage[arm] = {}, {}
        for key, series in values.items():
            finite = np.isfinite(series[arm])
            fixed = cohorts[key]
            # A missing fixed scene makes the formal MS measure unavailable.
            mask = finite if arm in ANCHORS else fixed if finite[fixed].all() else np.zeros(len(ids), dtype=bool)
            counts[arm][key] = int(mask.sum())
            if mask.any():
                means[key], stds[key] = float(series[arm][mask].mean()), float(series[arm][mask].std())
            if key in previous.MS_FIELDS:
                coverage[arm][key] = dict(baseline_count=int(fixed.sum()), finite_count=int(finite.sum()),
                    fixed_count=int((fixed & finite).sum()), lost_ids=[ids[i] for i in np.flatnonzero(fixed & ~finite)],
                    gained_ids=[ids[i] for i in np.flatnonzero(~fixed & finite)])
        summaries[arm] = means
        write_csv(folder / "metrics.csv", ("image", *previous.METRICS), (
            *((scene, *row[0]) for scene, row in zip(ids, rows)),
            ("mean", *(means.get(key) for key in previous.METRICS)),
            ("std", *(stds.get(key) for key in previous.METRICS))))
        write_csv(folder / "diagnostics.csv", ("image", *previous.PAIR_FIELDS),
                  ((scene, *row[1]) for scene, row in zip(ids, rows)))
    comparisons = {}
    for candidate in fusion:
        if candidate == E2:
            continue
        controls = {"E2-R": (E2, "E2-G50", "E2-G20", "R6"), "R6": (E2, "E2-G50", "E2-G20")}
        for control in controls.get(candidate, (E2,)):
            if control not in fusion:
                continue
            key_pair = (control, candidate)
            comparisons[key_pair] = {}
            for key, series in values.items():
                fixed = cohorts[key]
                selected = fixed if (np.isfinite(series[control][fixed]).all()
                                     and np.isfinite(series[candidate][fixed]).all()) else np.zeros(len(ids), dtype=bool)
                comparisons[key_pair][key] = paired_stats(series, selected, control, candidate)
    write_csv(work / "paired_comparison.csv",
              ("reference", "candidate", "metric", "count", "reference_mean", "candidate_mean", "delta", "ci95_low", "ci95_high"),
              ((control, arm, key, row["count"], row["baseline"], row["candidate"], row["delta"],
                *(row["ci95"] or (None, None)))
               for (control, arm), metrics in comparisons.items() for key, row in metrics.items()))
    write_json(work / "cohorts.json", dict(counts=counts, fusion_scene_ids={
        key: [ids[i] for i in np.flatnonzero(mask)] for key, mask in cohorts.items()}))
    write_json(work / "coverage.json", coverage)
    write_json(work / "registry_metrics.json", summaries)
    write_json(work / "screening.json", dict(thresholds=GATES, by_arm={
        arm: new_screen(comparisons[E2, arm], coverage[arm]) for arm in fusion if arm != E2}))


def publish(output, group, protocol, produce):
    source = output / "registry_metrics.json"
    if output.exists():
        if read_json(output / "run_metadata.json") != protocol:
            raise FileExistsError(f"Existing results have different provenance: {output}")
    else:
        work = output.with_name(f".{output.name}-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        write_json(work / "run_metadata.json", protocol)
        export(work, protocol["scene_ids"], produce())
        work.rename(output)
    entries = []
    for arm, metrics in read_json(source).items():
        comparable = f"{group}-{arm}-SOURCE" if arm in ANCHORS else group
        entries.append(dict(id=f"{group}-{arm}", comparable_group=comparable, dataset="QXS-SAROPT", split="val",
            offset=protocol["offset"], sample_count=len(protocol["scene_ids"]), task="fusion_diagnostic",
            status="development_validation", method=arm, result_dir=(output / arm).as_posix(),
            metadata_path=(output / "run_metadata.json").as_posix(), split_manifest=previous.MANIFEST.as_posix(),
            split_manifest_sha256=protocol["split_manifest_sha256"], metric_profile=previous.DEFAULT_PROFILE,
            output_policy=previous.POLICY, **protocol["checkpoints"].get(arm, {}), metrics=metrics,
            metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [arm, key] for key in metrics})))
    register_many(entries)
    print(f"Results: {output}", flush=True)


def evaluation_protocol(pairs, digest, checkpoints, offset, **extra):
    return dict(scene_ids=[pair[0].stem for pair in pairs], split_manifest=previous.MANIFEST.as_posix(),
                split_manifest_sha256=digest, offset=offset, checkpoints=checkpoints, **extra,
                metric_profile=previous.DEFAULT_PROFILE, output_policy=previous.POLICY, thresholds=GATES,
                validation_source_sha256=sha256_file(Path(__file__)))


def load_model(path, device):
    model = DirectFusionCDDFuse("lwpd_e2").to(device).eval()
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    return model


@torch.inference_mode()
def score_holdout(pairs, checkpoints, device):
    base, g20 = (load_model(checkpoints[arm]["checkpoint"], device) for arm in (E2, "E2-G20"))
    results = {arm: [] for arm in (E2, "E2-G20", "R6", "R2")}
    for index, pair in enumerate(pairs, 1):
        _, sar, ycc, (o, s) = source_pair(pair, device)
        optical = ycc[:, :, 0]
        raw = base(o, s)
        images = {E2: quantize(raw), "E2-G20": quantize(g20(o, s)),
                  "R6": quantize(torch.lerp(raw, o, previous.COMPLEMENT["R6"])), "R2": sar}
        for arm, fused in images.items():
            results[arm].append(previous.score(fused, optical, sar))
        if index == 1 or index % 25 == 0:
            print(f"ICCR holdout {index}/{len(pairs)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("archive", "holdout"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    splits, _ = manifest_pairs(previous.DATA, previous.MANIFEST)
    stop = previous.VAL_OFFSET + previous.VAL_COUNT
    val200 = splits["val"][previous.VAL_OFFSET:stop]
    digest = sha256_file(previous.MANIFEST)
    records, checkpoints, evidence = archive([p[0].stem for p in val200], digest)
    if args.stage == "archive":
        protocol = evaluation_protocol(val200, digest, checkpoints, previous.VAL_OFFSET, archive=evidence)
        if args.smoke:
            export_summary = {arm: len(rows) for arm, rows in records.items()}
            print(f"Read archived rows: {export_summary}")
        else:
            publish(ROOT / "val200/offset200", "QXS-ICCR-V2-VAL200-OFFSET200", protocol, lambda: records)
        return
    pairs = splits["val"][:previous.VAL_OFFSET] + splits["val"][stop:]
    if len(pairs) != 800:
        raise ValueError("Expected the 800 remaining QXS validation scenes")
    device = cuda_device(args.device)
    selected = {arm: checkpoints[arm] for arm in (E2, "E2-G20", "R6")}
    if args.smoke:
        score_holdout(pairs[:1], selected, device)
        return
    protocol = evaluation_protocol(pairs, digest, selected, 0, segments=[[0, previous.VAL_OFFSET], [stop, 1000]],
                                   device=device_identity(device), inference_precision="fp32")
    publish(ROOT / "val800/heldout", "QXS-ICCR-V2-VAL800-HELDOUT", protocol,
            lambda: score_holdout(pairs, selected, device))


if __name__ == "__main__":
    main()
