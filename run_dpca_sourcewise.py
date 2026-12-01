"""Decompose archived DPCA metrics by source on the original QXS scenes."""

import argparse
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

import run_dpca_val200 as dpca
from run_dcfd_frozen import checkpoint, quantize, source_pair
from run_e2_aspr_pilot import write_csv
from run_e2_matched_no_pac import register_many
from run_e2_source_interval_val import read_metric_rows
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import FusionEvaluator as E


OUTPUT = Path("test_result/e2_dpca_sourcewise_v1/val200/offset200")
GROUP = f"{dpca.GROUP}-SOURCEWISE-V1"
AGGREGATION = {"MI": 1, "VIF": 2, "SSIM": 2, "MS_SSIM": 2, "CC": 2, "SCD": 1}
MI_BINS = (32, 64, 128)
SOURCE_FIELDS = tuple(f"{name}_{side}" for name in AGGREGATION for side in ("O", "S"))
BIN_FIELDS = tuple(f"MI_{side}_{bins}" for bins in MI_BINS for side in ("O", "S", "total"))
FIELDS = (*SOURCE_FIELDS, "MI_total_256", *BIN_FIELDS)
ATOL = 1e-10


def sourcewise_pairs(fused, optical, sar):
    # Use float arithmetic for signed SCD differences, and the production pair evaluators.
    f, o, s = (np.asarray(image, dtype=np.float64) for image in (fused, optical, sar))
    E.input_check(f, o, s)
    return dict(
        MI_O=E._mutual_information_bits(o, f), MI_S=E._mutual_information_bits(s, f),
        VIF_O=E.compare_viff(o, f), VIF_S=E.compare_viff(s, f),
        SSIM_O=E._ssim_pair(o, f), SSIM_S=E._ssim_pair(s, f),
        MS_SSIM_O=E._ms_ssim_pair(o, f), MS_SSIM_S=E._ms_ssim_pair(s, f),
        CC_O=E._correlation(o, f), CC_S=E._correlation(s, f),
        SCD_O=E._correlation(o, f - s), SCD_S=E._correlation(s, f - o),
    )


def sourcewise(fused, optical, sar):
    out = sourcewise_pairs(fused, optical, sar)
    f, o, s = (np.asarray(image) for image in (fused, optical, sar))
    out["MI_total_256"] = out["MI_O"] + out["MI_S"]
    for bins in MI_BINS:
        # Contiguous fixed-width bin IDs preserve MI under the official estimator.
        fq, oq, sq = (image // (256 // bins) for image in (f, o, s))
        mo, ms = E._mutual_information_bits(oq, fq), E._mutual_information_bits(sq, fq)
        out.update({f"MI_O_{bins}": mo, f"MI_S_{bins}": ms, f"MI_total_{bins}": mo + ms})
    return out


def check_aggregate(row, archived, context):
    errors = {}
    for metric, divisor in AGGREGATION.items():
        rebuilt = (row[f"{metric}_O"] + row[f"{metric}_S"]) / divisor
        saved = archived[metric]
        if not np.isclose(rebuilt, saved, rtol=0, atol=ATOL, equal_nan=True):
            raise ValueError(f"DPCA archive parity failed at {context} {metric}: {rebuilt} vs {saved}")
        errors[metric] = abs(rebuilt - saved) if np.isfinite(saved) else 0.
    return errors


@torch.inference_mode()
def evaluate(student, teacher, ids, pairs, device, archived):
    records = {arm: [] for arm in dpca.ARMS}
    max_errors = dict.fromkeys(AGGREGATION, 0.)
    for i, (scene, pair) in enumerate(zip(ids, pairs)):
        _, sar, ycrcb, (o, s) = source_pair(pair, device)
        shared, enc, fused_detail = student.prepare(o, s)
        control = teacher(shared, fused_detail, o, s)
        candidate, _, _ = student.decoder(shared, enc, fused_detail, o, s)
        for arm, (alpha, beta) in dpca.ARMS.items():
            fused = quantize(dpca.compose(control, candidate, alpha, beta))
            row = sourcewise(fused, ycrcb[:, :, 0], sar)
            errors = check_aggregate(row, archived[arm][i], f"{scene}/{arm}")
            max_errors = {name: max(max_errors[name], error) for name, error in errors.items()}
            records[arm].append(row)
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(ids):
            print(f"DPCA sourcewise: {i + 1}/{len(ids)} scenes", flush=True)
    return records, max_errors


def export(output, ids, records, archived, max_errors):
    values = {arm: {field: np.array([row[field] for row in rows]) for field in FIELDS}
              for arm, rows in records.items()}
    masks = {field: np.isfinite([arm[field] for arm in values.values()]).all(axis=0) for field in FIELDS}
    # Same cohort as the original aggregate MS-SSIM, for additive attribution of its change.
    joint_ms = np.isfinite([[row["MS_SSIM"] for row in archived[arm]] for arm in records]).all(axis=0)
    paired = []
    summaries = {}
    coverage = {}
    for arm, rows in records.items():
        directory = output / arm
        directory.mkdir()
        write_csv(directory / "sourcewise_metrics.csv", ("image", *FIELDS),
                  ((scene, *(row[field] for field in FIELDS)) for scene, row in zip(ids, rows)))
        valid_o = np.isfinite(values[arm]["MS_SSIM_O"])
        valid_s = np.isfinite(values[arm]["MS_SSIM_S"])
        coverage[arm] = {
            name: [scene for scene, selected in zip(ids, mask) if selected]
            for name, mask in dict(both_valid=valid_o & valid_s, optical_only_invalid=~valid_o & valid_s,
                                   sar_only_invalid=valid_o & ~valid_s, both_invalid=~valid_o & ~valid_s).items()
        }
        summaries[arm] = {}
        for field, mask in masks.items():
            selected = values[arm][field][mask]
            if selected.size:
                summaries[arm][field] = float(selected.mean())
        if arm == dpca.CF1:
            continue
        cohorts = [(field, "common_finite", mask) for field, mask in masks.items()]
        cohorts.extend((field, "official_ms_ssim_common", joint_ms) for field in ("MS_SSIM_O", "MS_SSIM_S"))
        for field, cohort, mask in cohorts:
            before, after = (values[key][field][mask] for key in (dpca.CF1, arm))
            delta = after - before
            b, a, d = (float(before.mean()), float(after.mean()), float(delta.mean())) if delta.size else (None,) * 3
            relative = 100 * d / b if b is not None and b > 0 else None
            paired.append((arm, field, cohort, delta.size, b, a, d, relative,
                           *(dpca.confidence_interval(delta) or (None, None))))
    write_csv(output / "paired_sourcewise.csv",
              ("candidate", "metric", "cohort", "common_count", "cf1_mean", "candidate_mean", "delta",
               "relative_delta_pct", "ci_low", "ci_high"), paired)
    write_json(output / "coverage.json", dict(common_counts={key: int(mask.sum()) for key, mask in masks.items()},
                                              official_ms_ssim_common_ids=[scene for scene, keep in zip(ids, joint_ms) if keep],
                                              ms_ssim_by_arm=coverage))
    write_json(output / "archive_parity.json", dict(scenes=len(ids), arms=len(records), atol=ATOL,
                                                    max_finite_absolute_error=max_errors))
    write_json(output / "registry_metrics.json", summaries)


def register(output, protocol):
    summary_path = output / "registry_metrics.json"
    summaries = read_json(summary_path)
    entries = []
    for arm, (alpha, beta) in dpca.ARMS.items():
        primary = "CF1" if arm == dpca.CF1 else "DCFD"
        metrics = summaries[arm]
        entry = dict(id=f"{GROUP}-{arm}", comparable_group=GROUP, dataset="QXS-SAROPT", split="val",
                     offset=dpca.OFFSET, sample_count=dpca.COUNT, task="fusion_diagnostic",
                     status="development_validation", method=f"DPCA 分源 α={alpha:g}, β={beta:g}",
                     result_dir=(output / arm).as_posix(), metadata_path=(output / "run_metadata.json").as_posix(),
                     checkpoint=protocol["checkpoints"][primary], checkpoint_sha256=protocol["checkpoint_hashes"][primary],
                     split_manifest=protocol["split_manifest"], split_manifest_sha256=protocol["split_manifest_sha256"],
                     metric_profile=protocol["metric_profile"], output_policy=protocol["output_policy"], metrics=metrics,
                     metric_source=dict(type="json_paths", path=summary_path.as_posix(),
                                        paths={field: [arm, field] for field in metrics}),
                     notes="分源及 MI 分箱诊断。九组共用逐指标有限场景。")
        if arm not in (dpca.CF1, dpca.DCFD):
            entry.update(parent_checkpoint=protocol["checkpoints"]["CF1"],
                         parent_checkpoint_sha256=protocol["checkpoint_hashes"]["CF1"])
        entries.append(entry)
    register_many(entries)


def inputs():
    archive_meta = dpca.OUTPUT / "run_metadata.json"
    protocol = read_json(archive_meta)
    splits, manifest = manifest_pairs(DATA, MANIFEST)
    selected = slice(dpca.OFFSET, dpca.OFFSET + dpca.COUNT)
    ids = manifest["splits"]["val"][selected]
    paths = {"CF1": dpca.PARENT, "DCFD": checkpoint(4)}
    expected = dict(split="val", offset=dpca.OFFSET, scene_ids=ids, split_manifest=MANIFEST.as_posix(),
                    split_manifest_sha256=sha256_file(MANIFEST), metric_profile=dpca.DEFAULT_PROFILE,
                    output_policy="clamp_then_uint8", inference_precision="fp32",
                    training_config_sha256=sha256_file(dpca.ROOT / "config.json"),
                    checkpoints={key: path.as_posix() for key, path in paths.items()},
                    checkpoint_hashes={key: sha256_file(path) for key, path in paths.items()},
                    arms={key: list(pair) for key, pair in dpca.ARMS.items()})
    if len(ids) != dpca.COUNT or any(protocol[key] != value for key, value in expected.items()):
        raise ValueError("DPCA archive differs from the active split, weights or evaluation settings")
    if any(sha256_file(Path(path)) != digest for path, digest in protocol["source_sha256"].items()):
        raise ValueError("DPCA archive differs from the active inference or evaluator source")
    files = {arm: dpca.OUTPUT / arm / "metrics.csv" for arm in dpca.ARMS}
    archived = {arm: [dict(zip(dpca.METRICS, row[0])) for row in read_metric_rows(path, ids)]
                for arm, path in files.items()}
    protocol.update(archive=dict(metadata=archive_meta.as_posix(), metadata_sha256=sha256_file(archive_meta),
                                 metrics={arm: dict(path=path.as_posix(), sha256=sha256_file(path))
                                          for arm, path in files.items()}),
                    mi_diagnostic_bins=list(MI_BINS), aggregate_parity_atol=ATOL,
                    diagnostic_source_sha256=sha256_file(Path(__file__)))
    return protocol, ids, splits["val"][selected], archived


def run(device, *, smoke):
    protocol, ids, pairs, archived = inputs()
    protocol["device"] = dpca.device_identity(device)
    if smoke:
        _, errors = evaluate(*dpca.load_models(protocol, device), ids[:1], pairs[:1], device,
                             {arm: rows[:1] for arm, rows in archived.items()})
        print(f"Smoke passed: scene {ids[0]}, nine arms, six archived aggregates; max error {max(errors.values()):.3g}")
        return
    if OUTPUT.exists():
        if read_json(OUTPUT / "run_metadata.json") != protocol:
            raise FileExistsError(f"Preserve existing sourcewise results: {OUTPUT}")
    else:
        work = OUTPUT.with_name(f".{OUTPUT.name}-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        records, errors = evaluate(*dpca.load_models(protocol, device), ids, pairs, device, archived)
        export(work, ids, records, archived, errors)
        write_json(work / "run_metadata.json", protocol)
        work.rename(OUTPUT)
    register(OUTPUT, protocol)
    print(f"Paired sourcewise results: {OUTPUT / 'paired_sourcewise.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "val200"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DPCA sourcewise validation")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    run(torch.device(args.device), smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
