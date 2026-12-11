"""Measure local output associations and frozen regional correction interventions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from diagnose_cddfuse_lwpd_features import edge_regions
from diagnose_lwpd_e2_gate_causality import compose_rgb_y
from diagnose_lwpd_e2_information_attribution import RESAMPLES, SEED, SETTINGS, region_masks, structure, valid_support
from diagnose_lwpd_e2_information_batch2 import regional_quality
from diagnose_lwpd_e2_mechanism import fuse
from diagnose_lwpd_structure_corrections import DEFAULT_OUTPUT as ARCHIVE, REGIONS, inputs, write_rows
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_lwpd_e3a import backbone, predict, source_hashes
from run_lwpd_structure_a3_val1000 import load_adapters
from run_qxs_reference_test1000 import MANIFEST, read_json, write_json
from train_OS import sha256_file
from utils.Evaluator import PaperEvaluator


ARMS = {"bg-a1": (1, "optical"), "bg-a2": (3, "sar")}
FIELDS = ("delta_rms", "relative_rms", "delta_energy_fraction", "native_projection", "cosine")
LOCAL = ("local_optical_edge_quality", "local_sar_edge_quality")
POLICY = "rgb_uint8_then_y_in_memory"


def archived_inputs(archive, ids, parent, checkpoints):
    meta = read_json(archive / "run_metadata.json")
    checks = {arm: dict(checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path))
              for arm, path in checkpoints.items()}
    if (meta["scene_ids"], meta["split_manifest_sha256"], meta["region_settings"], meta["parent"],
        meta["checkpoints"], meta["regions"]) != (
        ids, sha256_file(MANIFEST), list(SETTINGS["default"]), parent, checks, list(REGIONS)
    ):
        raise ValueError("Archived corrections do not match the locked validation cohort and checkpoints")
    rows = {}
    with (archive / "regional_corrections.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            arm, modality = row["arm"], row["modality"]
            if modality == ARMS[arm][1]:
                key = row["scene_id"], arm, row["region"]
                if key in rows:
                    raise ValueError(f"Duplicate archived correction: {key}")
                rows[key] = row
    if set(rows) != {(scene, arm, region) for scene in ids for arm in ARMS for region in REGIONS}:
        raise ValueError("Archived correction rows have incomplete coverage")
    return rows, checks


def difference(left, right):
    if left is None or right is None or not np.isfinite([left, right]).all():
        return None
    return float(left - right)


def global_scores(image, optical, sar):
    return dict(zip(PaperEvaluator.METRIC_NAMES, PaperEvaluator.metric_vector(image, optical, sar)))


def intervention_rows(scene, pair, models, adapters, device, archive):
    _, sar_u8, color, (optical, sar) = source_pair(pair, device)
    optical_u8 = color[:, :, 0]
    valid = valid_support(sar_u8)
    masks = region_masks([structure(image, valid) for image in (optical_u8, sar_u8)],
                         valid, SETTINGS["default"])
    masks = {region: masks[region] for region in REGIONS}
    covered = np.sum(list(masks.values()), axis=0)
    if (covered > 1).any():
        raise ValueError("Expected disjoint masks")
    masks["remainder"] = covered == 0
    refs = edge_regions(None, optical_u8, sar_u8)
    local_rows, ablations = [], []
    e2 = e2_scores = None

    for arm, adapter in adapters.items():
        slot, modality = ARMS[arm]
        fused, parts, old, _ = predict(models, adapter, optical, sar, sar > 0)
        native, corrected = old[slot // 2], parts[slot]
        if e2 is None:
            original_parts = (parts[0], old[0], parts[2], old[1])
            e2 = compose_rgb_y(quantize(fuse(models, optical, original_parts)[0]), color)[1]
            e2_scores = global_scores(e2, optical_u8, sar_u8)
        full = compose_rgb_y(quantize(fused), color)[1]
        full_scores = global_scores(full, optical_u8, sar_u8)
        energy = (corrected - native).double().square().sum(1)[0].cpu().numpy()
        total = float(energy.sum())
        for region, mask in (*masks.items(), ("all", np.ones_like(valid))):
            key = dict(scene_id=scene, arm=arm, modality=modality, region=region)
            pixels = int(mask.sum())
            removed = float(energy[mask].sum())
            full_local = regional_quality(full, refs, mask)
            if region in REGIONS:
                archived = archive[scene, arm, region]
                if pixels != int(archived["pixels"]):
                    raise ValueError(f"Region differs from archived attribution: {key}")
                old_local = regional_quality(e2, refs, mask)
                local_rows.append(dict(**key, pixels=pixels,
                    **{field: float(archived[field]) if archived[field] else None for field in FIELDS},
                    **{f"e2_{field}": old_local[field] for field in LOCAL},
                    **{f"full_{field}": full_local[field] for field in LOCAL},
                    **{f"{field}_full_minus_e2": difference(full_local[field], old_local[field])
                       for field in LOCAL},
                    **{f"{source}_edge_pixels": full_local[f"local_{source}_edge_pixels"]
                       for source in ("optical", "sar")}))
            if region == "all":
                off, off_scores = e2, e2_scores
            elif removed:
                substituted = list(parts)
                substituted[slot] = torch.where(torch.as_tensor(mask, device=device), native, corrected)
                off = compose_rgb_y(quantize(fuse(models, optical, substituted)[0]), color)[1]
                off_scores = global_scores(off, optical_u8, sar_u8)
            else:
                off, off_scores = full, full_scores
            off_local = regional_quality(off, refs, mask)
            ablations.append(dict(**key, pixels=pixels, removed_energy=removed,
                removed_fraction=removed/total if total else None,
                **{f"full_{field}": float(value) for field, value in full_scores.items()},
                **{f"removed_{field}": float(value) for field, value in off_scores.items()},
                **{f"{field}_full_minus_removed": difference(full_scores[field], off_scores[field])
                   for field in full_scores},
                **{f"{field}_full_minus_removed": difference(full_local[field], off_local[field])
                   for field in LOCAL}))
    return local_rows, ablations


def summarize(rows, suffix):
    groups = defaultdict(list)
    for row in rows:
        for name, value in row.items():
            if name.endswith(suffix):
                groups[row["arm"], row["region"], name].append((row, value))
    rng = np.random.default_rng(SEED)
    summary, associations = [], []
    for (arm, region, metric), items in sorted(groups.items()):
        valid = [(row, value) for row, value in items if value is not None]
        values = np.asarray([value for _, value in valid])
        n = len(values)
        lo, hi = (None, None)
        if n >= 2:
            means = values[rng.integers(n, size=(RESAMPLES, n), dtype=np.int32)].mean(axis=1)
            lo, hi = map(float, np.quantile(means, (.025, .975)))
        summary.append(dict(arm=arm, region=region, metric=metric, n=n,
                            mean=float(values.mean()) if n else None,
                            median=float(np.median(values)) if n else None, ci_low=lo, ci_high=hi,
                            positive_n=int((values > 0).sum()), negative_n=int((values < 0).sum())))
        if suffix == "_full_minus_e2":
            for field in FIELDS:
                pairs = [(row[field], value) for row, value in valid if row[field] is not None]
                coefficient = None
                if len(pairs) >= 3:
                    x, y = np.asarray(pairs).T
                    if np.ptp(x) and np.ptp(y):
                        coefficient = float(spearmanr(x, y)[0])
                associations.append(dict(arm=arm, region=region, outcome=metric, predictor=field,
                                         n=len(pairs), spearman=coefficient))
    return summary, associations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", help="Single-scene smoke test")
    args = parser.parse_args()
    pairs, ids, parent, checkpoints = inputs(tuple(ARMS))
    archive, checks = archived_inputs(args.archive, ids, parent, checkpoints)
    if args.scene_id and args.scene_id not in ids:
        parser.error("Scene ID must belong to official val1000")
    if args.scene_id:
        pairs = [pairs[ids.index(args.scene_id)]]
        ids = [args.scene_id]
    device = cuda_device(args.device)
    models = backbone(parent, device)
    adapters = load_adapters(checkpoints, parent, device)
    work = pending(args.output_dir)
    local, ablations = [], []
    for index, (scene, pair) in enumerate(zip(ids, pairs), 1):
        a, b = intervention_rows(scene, pair, models, adapters, device, archive)
        local.extend(a)
        ablations.extend(b)
        if index == 1 or index % 25 == 0 or index == len(ids):
            print(f"Correction contribution {index}/{len(ids)}: {scene}", flush=True)
    local_summary, associations = summarize(local, "_full_minus_e2")
    ablation_summary, _ = summarize(ablations, "_full_minus_removed")
    for name, rows in (("local_pairs", local), ("local_summary", local_summary),
                       ("local_associations", associations), ("ablation_pairs", ablations),
                       ("ablation_summary", ablation_summary)):
        write_rows(work / f"{name}.csv", rows)
    write_json(work / "run_metadata.json", dict(
        dataset="QXS-SAROPT", split="val", selected_scene_ids=ids, checkpoints=checks, parent=parent,
        split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
        metric_profile=args.metric_profile, output_policy=POLICY,
        rgb_scoring="lossless RGB uint8 round trip in memory", device=device_identity(device),
        archive=args.archive.as_posix(), archived_files={name: sha256_file(args.archive / name)
            for name in ("run_metadata.json", "regional_corrections.csv")},
        regions=list(REGIONS), other_interventions=["remainder", "all"], region_settings=SETTINGS["default"],
        inference_precision="fp32_no_tf32", bootstrap_seed=SEED, bootstrap_samples=RESAMPLES,
        source_sha256=source_hashes(), script_sha256=sha256_file(Path(__file__))))
    work.rename(args.output_dir)
    if not args.scene_id:
        group = f"QXS-LWPD-CORRECTION-CONTRIBUTION-{args.output_dir.name}"
        register_many_safely([dict(
            id=f"{group}-{arm}", comparable_group=group, method=f"{arm} regional correction intervention",
            task="diagnostic", status="diagnostic_fixed_subset", dataset="QXS-SAROPT", split="val", offset=0,
            sample_count=len(ids), selected_scene_ids=ids, split_manifest=MANIFEST.as_posix(),
            split_manifest_sha256=sha256_file(MANIFEST), **checked, metric_profile=args.metric_profile,
            output_policy=POLICY, result_dir=args.output_dir.as_posix(),
            metadata_path=(args.output_dir / "run_metadata.json").as_posix(),
            raw_metrics=(args.output_dir / "ablation_pairs.csv").as_posix(), metrics={})
            for arm, checked in checks.items()])


if __name__ == "__main__":
    main()
