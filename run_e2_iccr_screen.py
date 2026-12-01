"""Screen the ICCR image-space candidates before training a reconstruction head."""

import argparse
import csv
import os
from pathlib import Path, WindowsPath
from uuid import uuid4

import numpy as np
import torch

from direct_fusion import DirectFusionCDDFuse
from rjrf_evaluation import STRUCTURE, paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_dpca_sourcewise import sourcewise_pairs
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_gradient_weight_pilot import CHECKPOINT, E2, OUTPUT as ARCHIVE, PAIR_FIELDS, POLICY, SCALES, VAL_COUNT, VAL_OFFSET
from run_e2_matched_no_pac import register_many
from run_e2_source_interval_val import read_metric_rows
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator
from train_direct_fusion import sha256_file


OUTPUT = Path("test_result/e2_iccr_screen_v1/val200/offset200")
GROUP = "QXS-E2-ICCR-SCREEN-V1-VAL200-OFFSET200"
FIELDS = (*METRICS, *PAIR_FIELDS)
REFERENCES = (E2, *SCALES)
DIRECT = {"R1": 1., "R2": 0., "R3": .25, "R4": .5, "R5": .75}
COMPLEMENT = {"R6": .1, "R7": .2, "R8": .3, "R9": .4, "R10": .6}
MIN_RETAINED = {"MI": .88, "FMI": .97, "VIF": .88, "Qabf": .975, "MI_S": .80, "VIF_S": .80}
MS_FIELDS = ("MS_SSIM", "MS_SSIM_O", "MS_SSIM_S")
GATES = dict(structure=STRUCTURE, min_structure_passes=3, remaining_structure_min_delta=0.,
             min_optical_cc_delta=.05, min_retained=MIN_RETAINED, max_nabf_delta=0., psnr_target_db=.30)


def archive_rows(ids, manifest_hash):
    path = ARCHIVE / "run_metadata.json"
    meta = read_json(path)
    if (meta["scene_ids"], meta["offset"], meta["split"], meta["metric_profile"], meta["output_policy"],
            meta["inference_precision"], meta["training"]["split_manifest_sha256"]
            ) != (ids, VAL_OFFSET, "val", DEFAULT_PROFILE, POLICY, "fp32", manifest_hash):
        raise ValueError(f"Unexpected archive evaluation protocol: {path}")
    if Path(meta["checkpoints"][E2]).resolve() != CHECKPOINT.resolve() or set(meta["checkpoints"]) != set(REFERENCES):
        raise ValueError("Unexpected checkpoint arms in the gradient-weight archive")
    for name, digest in meta["evaluator_sha256"].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError(f"Archived evaluator differs from the current source: {name}")
    records, evidence = {}, {}
    for arm in REFERENCES:
        checkpoint = Path(meta["checkpoints"][arm])
        digest = sha256_file(checkpoint)
        if digest != meta["checkpoint_hashes"][arm]:
            raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
        scores, diagnostics = (ARCHIVE / arm / name for name in ("metrics.csv", "diagnostics.csv"))
        aggregate = read_metric_rows(scores, ids)
        with diagnostics.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["image", *PAIR_FIELDS]:
                raise ValueError(f"Unexpected sourcewise fields: {diagnostics}")
            source = list(reader)
        if [row["image"] for row in source] != ids:
            raise ValueError(f"Unexpected archived scene order: {diagnostics}")
        records[arm] = [(row[0], tuple(float(s[key]) for key in PAIR_FIELDS), ())
                        for row, s in zip(aggregate, source)]
        evidence[arm] = dict(checkpoint=checkpoint.as_posix(), checkpoint_sha256=digest,
                             archived_csv_sha256={p.as_posix(): sha256_file(p) for p in (scores, diagnostics)})
    return records, dict(metadata=path.as_posix(), metadata_sha256=sha256_file(path), arms=evidence)


def score(fused, optical, sar):
    values = FusionEvaluator.metric_vector(fused, optical, sar)
    split = sourcewise_pairs(fused, optical, sar)
    split.update(PSNR_O=FusionEvaluator.PSNR(fused, optical, optical),
                 PSNR_S=FusionEvaluator.PSNR(fused, sar, sar))
    return values, tuple(split[key] for key in PAIR_FIELDS), ()


@torch.inference_mode()
def score_scene(model, pair, device, archived_e2=None):
    _, sar, ycc, (o, s) = source_pair(pair, device)
    optical = ycc[:, :, 0]
    prediction = model(o, s)
    if archived_e2 is not None:
        fresh = score(quantize(prediction), optical, sar)
        for actual, saved in zip(fresh[:2], archived_e2[:2]):
            np.testing.assert_allclose(actual, saved, atol=1e-10, rtol=0, equal_nan=True)
    candidates = {"R1": optical, "R2": sar}
    for arm, alpha in DIRECT.items():
        if arm not in candidates:
            candidates[arm] = quantize(torch.lerp(s, o, alpha))
    for arm, alpha in COMPLEMENT.items():
        candidates[arm] = quantize(torch.lerp(prediction, o, alpha))
    return {arm: score(fused, optical, sar) for arm, fused in candidates.items()}


def assess(ids, results):
    values = {field: {arm: np.asarray([(*row[0], *row[1])[i] for row in rows], dtype=float)
                      for arm, rows in results.items()} for i, field in enumerate(FIELDS)}
    # Source-only anchors have degenerate SCD/PSNR terms. Keep them outside
    # the common cohort for the mixture comparisons.
    panel = tuple(arm for arm in results if arm not in ("R1", "R2"))
    common = {field: np.isfinite([series[arm] for arm in panel]).all(axis=0)
              for field, series in values.items()}
    coverage, comparisons, screens = {}, {}, {}
    for arm in results:
        coverage[arm] = {}
        for field in MS_FIELDS:
            fixed = np.isfinite(values[field][E2])
            finite = np.isfinite(values[field][arm])
            coverage[arm][field] = dict(baseline_valid_count=int(fixed.sum()), candidate_valid_count=int(finite.sum()),
                                        fixed_valid_count=int((fixed & finite).sum()),
                                        lost_ids=[scene for scene, lost in zip(ids, fixed & ~finite) if lost],
                                        gained_ids=[scene for scene, gained in zip(ids, ~fixed & finite) if gained])
        if arm == E2:
            continue
        for reference in REFERENCES if arm not in REFERENCES else (E2,):
            metrics = {}
            for field, series in values.items():
                if field in MS_FIELDS:
                    mask = np.isfinite(series[E2]) & np.isfinite(series[reference]) & np.isfinite(series[arm])
                elif arm in panel:
                    mask = common[field]
                else:
                    mask = np.isfinite(series[reference]) & np.isfinite(series[arm])
                metrics[field] = paired_stats(series, mask, reference, arm)
            comparisons[(reference, arm)] = metrics
        metrics = comparisons[E2, arm]
        deltas = {key: row["delta"] for key, row in metrics.items()}
        if coverage[arm]["MS_SSIM"]["lost_ids"]:
            deltas["MS_SSIM"] = None
        gains = [key for key, threshold in STRUCTURE.items() if deltas[key] is not None and deltas[key] >= threshold]
        negative_or_unverified = [key for key in STRUCTURE if deltas[key] is None or deltas[key] < 0.]
        retention = {key: (row["candidate"] / row["baseline"] if row["baseline"] and row["candidate"] is not None
                           else None) for key, row in metrics.items() if key in MIN_RETAINED}
        failures = [key for key, minimum in MIN_RETAINED.items()
                    if retention[key] is None or retention[key] < minimum]
        optical_pass = deltas["CC_O"] is not None and deltas["CC_O"] >= GATES["min_optical_cc_delta"]
        nabf_pass = deltas["Nabf"] is not None and deltas["Nabf"] <= GATES["max_nabf_delta"]
        screens[arm] = dict(passed=len(gains) >= GATES["min_structure_passes"] and not negative_or_unverified
                            and not failures and optical_pass and nabf_pass, structure_gains=gains,
                            structure_negative_or_unverified=negative_or_unverified, retained=retention,
                            retention_failures=failures, optical_cc_passed=optical_pass, nabf_passed=nabf_pass,
                            psnr_target_met=deltas["PSNR"] is not None and deltas["PSNR"] >= GATES["psnr_target_db"])
    return comparisons, screens, coverage


def export(work, ids, results):
    for arm in results:
        (work / arm).mkdir()
    # All-panel descriptive summaries still obey the common-finite rule.
    summaries = summarize(work, ids, results, (), diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    comparisons, screens, coverage = assess(ids, results)
    write_csv(work / "paired_comparison.csv",
              ("reference", "candidate", "metric", "count", "reference_mean", "candidate_mean", "delta",
               "relative_pct", "ci95_low", "ci95_high"),
              ((reference, arm, key, row["count"], row["baseline"], row["candidate"], row["delta"],
                row["relative_pct"], *(row["ci95"] or (None, None)))
               for (reference, arm), metrics in comparisons.items() for key, row in metrics.items()))
    write_json(work / "coverage.json", coverage)
    write_json(work / "registry_metrics.json", summaries)
    write_json(work / "screening.json", dict(thresholds=GATES, by_arm=screens,
               complement_passes=[arm for arm in COMPLEMENT if screens[arm]["passed"]]))


def register(protocol):
    source = OUTPUT / "registry_metrics.json"
    summaries = read_json(source)
    evidence = protocol["archive"]["arms"]
    entries = []
    for arm, metrics in summaries.items():
        origin = evidence.get(arm, evidence[E2] if arm in COMPLEMENT else {})
        checkpoint = {key: origin[key] for key in ("checkpoint", "checkpoint_sha256") if key in origin}
        entries.append(dict(id=f"{GROUP}-{arm}", comparable_group=GROUP, dataset="QXS-SAROPT",
            method=arm, split="val", offset=VAL_OFFSET, sample_count=VAL_COUNT, task="fusion",
            status="development_validation", result_dir=(OUTPUT / arm).as_posix(),
            metadata_path=(OUTPUT / "run_metadata.json").as_posix(), split_manifest=MANIFEST.as_posix(),
            split_manifest_sha256=protocol["split_manifest_sha256"], metric_profile=DEFAULT_PROFILE,
            output_policy=POLICY, **checkpoint, metrics=metrics,
            metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [arm, key] for key in metrics})))
    register_many(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="verify archived R0 parity and score one scene")
    modes.add_argument("--archive-only", action="store_true", help="re-screen existing controls without inference")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    splits, _ = manifest_pairs(DATA, MANIFEST)
    pairs = splits["val"][VAL_OFFSET:VAL_OFFSET + VAL_COUNT]
    ids = [pair[0].stem for pair in pairs]
    digest = sha256_file(MANIFEST)
    records, archive = archive_rows(ids, digest)
    if args.archive_only:
        _, screens, _ = assess(ids, records)
        for arm, row in screens.items():
            print(arm, row)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ICCR screening")
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    protocol = dict(scene_ids=ids, split_manifest_sha256=digest, archive=archive, thresholds=GATES,
                    source_pairs=DIRECT, optical_complement=COMPLEMENT, r0=E2, device=device_identity(device),
                    runner_sha256=sha256_file(Path(__file__)), metric_profile=DEFAULT_PROFILE, output_policy=POLICY)
    if not args.smoke and OUTPUT.exists():
        if read_json(OUTPUT / "run_metadata.json") != protocol:
            raise FileExistsError(f"Preserve the existing run with different provenance: {OUTPUT}")
        register(protocol)
        return
    model = DirectFusionCDDFuse("lwpd_e2").to(device).eval()
    with torch.serialization.safe_globals([WindowsPath]):
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    first = score_scene(model, pairs[0], device, records[E2][0])
    if args.smoke:
        print(f"Scene {ids[0]}: R0 archived parity passed, scored {len(first)} new arms")
        return
    work = OUTPUT.with_name(f".{OUTPUT.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    write_json(work / "run_metadata.json", protocol)
    results = dict(records, **{arm: [row] for arm, row in first.items()})
    for index, pair in enumerate(pairs[1:], 2):
        for arm, row in score_scene(model, pair, device).items():
            results[arm].append(row)
        if index % 25 == 0:
            print(f"ICCR candidates: {index}/{len(pairs)} scenes", flush=True)
    export(work, ids, results)
    work.rename(OUTPUT)
    register(protocol)
    print(f"Results: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
