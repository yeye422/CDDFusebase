"""Calibrate E2-G on fixed train scenes and export validation evidence for ROI review."""

import argparse
import hashlib
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch

from diagnose_e2_targets import array, tile
from e2_drpr_evaluation import MANIFEST as VAL200, lock_validation
from e2_target_coordination import EPS, MIN_WEIGHT, SIGMA_BASE, SIGMA_TENSOR, VAR_WINDOW, TargetCoordination
from run_dcfd_frozen import device_identity, source_pair
from run_e2_aspr_pilot import write_csv
from run_e2_drpr_pilot import register_many_safely
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import digest_splits, evenly_spaced, manifest_pairs


OUTPUT = Path("test_result/e2_target_coordination_v1")
SETTING = dict(sigma_base=SIGMA_BASE, variance_window=VAR_WINDOW, sigma_tensor=SIGMA_TENSOR,
               min_weight=MIN_WEIGHT, epsilon=EPS, gaussian_truncation=3, local_padding="replicate",
               sobel_padding="original_zero", invalid_threshold_uint8=0, allow_tf32=False)
MAPS = ("C_S", "K_S", "omega_S", "original_gradient", "new_gradient", "gradient_reduction")


def pools():
    val200 = lock_validation()["splits"]["val"]
    splits, parent = manifest_pairs(DATA, MANIFEST)
    if tuple(len(splits[key]) for key in ("train", "val", "test")) != (8000, 1000, 1000):
        raise ValueError("Expected train8000/val1000/test1000")
    return splits, parent, val200


def begin_run(output):
    if output.is_absolute() or ".." in output.parts:
        raise ValueError("Use a repository-relative output directory")
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    work = output.with_name(f".{output.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    return work


def save_manifest(work, parent, train_ids, val_ids):
    splits = dict(train=train_ids, val=val_ids, test=[])
    write_json(work / "split_manifest.json", dict(
        dataset=parent["dataset"], optical_dir=parent["optical_dir"], sar_dir=parent["sar_dir"],
        parent_manifest=MANIFEST.as_posix(), parent_manifest_sha256=sha256_file(MANIFEST),
        validation_lock=VAL200.as_posix(), validation_lock_sha256=sha256_file(VAL200),
        splits=splits, splits_sha256=digest_splits(splits)))


def source_hashes(*names):
    return {name: sha256_file(Path(name)) for name in names}


def use_fp32():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def entry_base(output, meta, group_suffix):
    tag = hashlib.sha256(output.as_posix().encode()).hexdigest()[:12].upper()
    manifest = output / "split_manifest.json"
    return dict(comparable_group=f"QXS-E2-TARGET-V1-{tag}-{group_suffix}", dataset="QXS-SAROPT",
                split="val", offset=0, sample_count=len(meta["scene_ids"]), selected_scene_ids=meta["scene_ids"],
                split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest),
                metadata_path=(output / "run_metadata.json").as_posix())


@torch.no_grad()
def calibrate(objective, pairs, device):
    values = []
    for pair in pairs:
        _, _, _, (_, sar) = source_pair(pair, device)
        _, energy = objective.structure(sar, sar > 0)
        if not torch.isfinite(energy).all():
            raise FloatingPointError(f"Invalid corner energy: {pair[0].stem}")
        values.append(energy[energy > 0].cpu().numpy())
    positive = np.concatenate(values)
    if not positive.size:
        raise ValueError("No positive corner energies on the fixed training subset")
    return dict(tau_K=float(np.median(positive)), positive_pixels=int(positive.size),
                scene_ids=[pair[0].stem for pair in pairs], settings=SETTING,
                sources=source_hashes("e2_target_coordination.py", "utils/loss.py"))


def region_stats(maps, valid):
    count = int(valid.sum())
    if not count:
        return dict(valid_pixels=0, **{f"{name}_mean": None for name in MAPS},
                    high_weight_fraction=None, removed_fraction=None)
    selected = maps[:, valid]
    before, removed = selected[-3].sum(dtype=np.float64), selected[-1].sum(dtype=np.float64)
    return dict(valid_pixels=count, **{f"{name}_mean": float(v) for name, v in
                zip(MAPS, selected.mean(axis=1, dtype=np.float64))},
                high_weight_fraction=float((selected[2] >= .8).mean()),
                removed_fraction=float(removed / before) if before else 0.0)


def roi_slice(roi, shape):
    x, y, w, h = [roi[k] for k in ("x", "y", "width", "height")]
    if (not all(type(v) is int for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) < 1
            or y + h > shape[0] or x + w > shape[1] or not roi["label"] or not roi["name"]):
        raise ValueError(f"Invalid ROI {roi} for {shape}")
    return np.s_[y:y + h, x:x + w]


def probe(args, device, work):
    use_fp32()
    splits, parent, val200 = pools()
    calibration_pairs = evenly_spaced(splits["train"], 32)
    ids = args.scene_ids or evenly_spaced(val200, 12)
    if not 10 <= len(ids) <= 16 or len(set(ids)) != len(ids) or not set(ids) <= set(val200):
        raise ValueError("Choose 10–16 distinct scenes from locked val200")
    rois = read_json(args.rois) if args.rois else {}
    if set(rois) - set(ids):
        raise ValueError("ROI labels must refer to selected scenes")
    objective = TargetCoordination().to(device)
    calibration = calibrate(objective, calibration_pairs, device)
    save_manifest(work, parent, calibration["scene_ids"], ids)
    write_json(work / "calibration.json", calibration)
    pool = {pair[0].stem: pair for pair in splits["val"]}
    heatmaps = work / "heatmaps"
    heatmaps.mkdir()
    rows, regions = [], []
    for scene in ids:
        _, sar_u8, ycc, (optical, sar) = source_pair(pool[scene], device)
        valid = sar > 0
        baseline = objective.baseline(optical, sar, valid)
        coherence, corner, weight = objective.modulation(sar, valid, calibration["tau_K"])
        gradient = objective.balanced_gradient(baseline, weight)
        values = np.stack([array(v) for v in
                           (coherence, corner, weight, baseline.gradient, gradient, baseline.gradient - gradient)])
        mask = array(valid)
        rows.append(dict(scene_id=scene, **region_stats(values, mask)))
        for roi in rois.get(scene, []):
            crop = roi_slice(roi, mask.shape)
            regions.append(dict(scene_id=scene, name=roi["name"], label=roi["label"],
                                **region_stats(values[:, crop[0], crop[1]], mask[crop])))
        np.savez_compressed(heatmaps / f"{scene}.npz", optical=ycc[:, :, 0], sar=sar_u8, valid=mask,
                            **dict(zip(MAPS, values)))
        panels = [tile(ycc[:, :, 0], "Optical", 255), tile(sar_u8, "SAR", 255)]
        panels.extend(tile(v, label, upper) for v, label, upper in zip(
            (mask, *values), ("Valid", *MAPS), (1, 1, 1, 1, 8, 8, 4.8)))
        panels.append(tile(np.zeros_like(mask), ""))
        montage = np.concatenate([np.concatenate(panels[i:i + 5], axis=1) for i in (0, 5)], axis=0)
        if not cv2.imwrite(str(heatmaps / f"{scene}.png"), montage):
            raise OSError(f"Could not write heatmap for {scene}")
    write_csv(work / "per_image.csv", list(rows[0]), (row.values() for row in rows))
    by_label = {}
    for label in sorted({row["label"] for row in regions}):
        items = [row for row in regions if row["label"] == label]
        means = {}
        for key in ("C_S_mean", "K_S_mean", "omega_S_mean", "high_weight_fraction", "removed_fraction"):
            finite = [row[key] for row in items if row[key] is not None]
            means[key] = float(np.mean(finite)) if finite else None
        by_label[label] = dict(roi_count=len(items), scene_count=len({row["scene_id"] for row in items}),
                               valid_pixels=sum(row["valid_pixels"] for row in items), roi_means=means)
    write_json(work / "region_summary.json", dict(
        status="pending_visual_review", rois=regions, by_label=by_label))
    meta = dict(scene_ids=ids, settings=SETTING, device=device_identity(device),
                calibration_sha256=sha256_file(work / "calibration.json"),
                roi_file=str(args.rois) if args.rois else None, roi_sha256=sha256_file(args.rois) if args.rois else None,
                source_sha256=source_hashes("diagnose_e2_structure_confidence.py", "e2_target_coordination.py",
                                            "utils/loss.py", "run_dcfd_frozen.py"))
    write_json(work / "run_metadata.json", meta)


def register_probe(output):
    meta = read_json(output / "run_metadata.json")
    base = entry_base(output, meta, "STRUCTURE")
    register_many_safely([dict(base, id=base["comparable_group"], result_dir=output.as_posix(),
        raw_metrics=(output / "per_image.csv").as_posix(), task="engineering", status="diagnostic_fixed_subset",
        method="E2-G 结构张量核查", metric_profile="e2_g_structure_probe_v1", output_policy="fp32_maps",
        metrics={}, notes="在固定训练子集标定角点尺度，验证场景的语义与结构证据由人工核查。")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-ids", nargs="+")
    parser.add_argument("--rois", type=Path)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if not args.register_only:
        if not torch.cuda.is_available():
            parser.error("CUDA is required")
        work = begin_run(args.output_dir)
        probe(args, torch.device(args.device), work)
        work.rename(args.output_dir)
    register_probe(args.output_dir)


if __name__ == "__main__":
    main()
