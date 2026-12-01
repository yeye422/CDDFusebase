"""Reproduce the ICCR validation anomaly and check frozen E2 reconstruction."""

import argparse
import csv
import os
import random
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_baseline_diagnostics import CHECKPOINT, E2
from run_e2_iccr_screen import DATA, MANIFEST, OUTPUT as HISTORICAL, POLICY
from run_e2_iccr_validation import ROOT as ICCR_V2, cuda_device, load_model
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import digest_splits, manifest_pairs, validate_manifest_splits
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


PROTOCOL = Path("configs/e2_foundation_val200_v1.json")
OUTPUT = Path("test_result/e2_foundation_v1/val16_plus16")
STAGE1 = Path("models/e2_scratch_twostage_v1/seed42/epoch_004.pth")
SEED = 42


def stratified(items, count, rng):
    """Draw one ID per equal-size rank block, without using model outputs."""
    return [rng.choice(items[i * len(items) // count:(i + 1) * len(items) // count])
            for i in range(count)]


def build_protocol():
    source = read_json(MANIFEST)
    validate_manifest_splits(source)
    val = source["splits"]["val"]
    historical, remaining = val[200:400], val[:200] + val[400:]
    if len(val) != 1000 or list(map(int, val)) != sorted(map(int, val)):
        raise ValueError("Expected 1000 numerically sorted validation IDs")
    splits = {"train": [], "val": stratified(val, 200, random.Random(SEED)), "test": []}
    rng = random.Random(SEED)
    return dict(
        dataset=source["dataset"], optical_dir=source["optical_dir"], sar_dir=source["sar_dir"],
        parent_manifest=MANIFEST.as_posix(), parent_manifest_sha256=sha256_file(MANIFEST),
        seed=SEED, split_strategy="one seeded random choice per equal-size numeric ID rank block of five",
        splits=splits, splits_sha256=digest_splits(splits),
        audit_sampling="one seeded random choice per equal-size rank block within each archived cohort",
        audit_cohorts={"historical200": stratified(historical, 16, rng),
                       "remaining800": stratified(remaining, 16, rng)},
        metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
        nonfinite_policy="preserve raw NaN/Inf; compare per metric over common finite scene IDs",
    )


def independent_ssim(a, b):
    """Recompute the five-scale convention using separable Gaussian filters."""
    def smooth(image):
        return gaussian_filter(image, sigma=1.5, radius=5)[5:-5, 5:-5]

    def downsample(image):
        h, w = image.shape
        padded = np.pad(image, ((0, h % 2), (0, w % 2)), mode="edge")
        return padded.reshape((h + 1) // 2, 2, (w + 1) // 2, 2).mean(axis=(1, 3))

    a, b = (np.asarray(image, dtype=np.float64) / 255 for image in (a, b))
    weights = (.0448, .2856, .3001, .2363, .1333)
    terms, scale_ssim = [], []
    for level in range(len(weights)):
        ma, mb = smooth(a), smooth(b)
        va, vb = smooth(a * a) - ma * ma, smooth(b * b) - mb * mb
        cov = smooth(a * b) - ma * mb
        cs = (2 * cov + .03**2) / (va + vb + .03**2)
        luminance = (2 * ma * mb + .01**2) / (ma * ma + mb * mb + .01**2)
        ssim = float((luminance * cs).mean())
        scale_ssim.append(ssim)
        terms.append(ssim if level == len(weights) - 1 else float(cs.mean()))
        if level != len(weights) - 1:
            a, b = downsample(a), downsample(b)
    ms_ssim = float(np.prod(np.power(terms, weights))) if min(terms) >= 0 else float("nan")
    return scale_ssim[0], ms_ssim


def compare(image, source):
    difference = image.astype(np.float64) - source
    mse = float(np.mean(difference**2))
    ssim = FusionEvaluator._ssim_pair(image, source)
    reference = FusionEvaluator._ms_ssim_pair(image, source)
    independent_s, independent_ms = independent_ssim(image, source)
    if not np.allclose((ssim, reference), (independent_s, independent_ms), atol=1e-9, rtol=0, equal_nan=True):
        raise ValueError("Independent SSIM or MS-SSIM disagrees with the reference evaluator")
    image_f, source_f = (array.astype(np.float64) for array in (image, source))
    highpass = [array - gaussian_filter(array, 1.5) for array in (image_f, source_f)]
    return dict(mae=float(np.abs(difference).mean()), rmse=mse**.5,
                equal_pixel_fraction=float(np.mean(difference == 0)),
                psnr=10 * np.log10(255**2 / mse) if mse else float("inf"),
                ssim=ssim, independent_ssim=independent_s, ms_ssim=reference, independent_ms_ssim=independent_ms,
                highpass_corr=FusionEvaluator._correlation(*highpass))


def archived_scores():
    roots = {"historical200": HISTORICAL, "remaining800": ICCR_V2 / "val800/heldout"}
    rows = {}
    digest, checkpoint_digest = sha256_file(MANIFEST), sha256_file(CHECKPOINT)
    for cohort, root in roots.items():
        metadata = read_json(root / "run_metadata.json")
        if (metadata["split_manifest_sha256"], metadata["metric_profile"], metadata["output_policy"]
                ) != (digest, DEFAULT_PROFILE, POLICY):
            raise ValueError(f"Archived protocol mismatch: {root}")
        records = metadata["archive"]["arms"] if cohort == "historical200" else metadata["checkpoints"]
        if records[E2]["checkpoint_sha256"] != checkpoint_digest:
            raise ValueError(f"Archived checkpoint mismatch: {root}")
        with (root / E2 / "diagnostics.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows[cohort] = {row["image"]: row for row in csv.DictReader(handle)}
        if list(rows[cohort]) != metadata["scene_ids"]:
            raise ValueError(f"Archived scene order mismatch: {root}")
    val = read_json(MANIFEST)["splits"]["val"]
    if list(rows["historical200"]) != val[200:400] or list(rows["remaining800"]) != val[:200] + val[400:]:
        raise ValueError("Archived cohorts differ from parent manifest")
    return rows


@torch.inference_mode()
def audit_scene(models, device, pair, cohort, archived, image_dir):
    scene = pair[0].stem
    _, sar, ycc, (o, s) = source_pair(pair, device)
    optical = ycc[:, :, 0]
    model, stage1 = models
    encoded = model.encode_pair(o, s)
    fused = quantize(model(o, s))
    images = {"source_optical_y": optical, "source_sar": sar, "e2_fused": fused}
    for label, current, features in (("e2_recon", model, encoded),
                                     ("scratch_stage1_recon", stage1, stage1.encode_pair(o, s))):
        for channel, tensor, start in (("O", o, 0), ("S", s, 2)):
            images[f"{label}_{channel}"] = quantize(current.reconstruct(tensor, *features[start:start + 2]))
        optical_only = current.encode_pair(o, torch.zeros_like(s))[:2]
        images[f"{label}_O_constant_S"] = quantize(current.reconstruct(o, *optical_only))
    rows = []
    for label, image in images.items():
        if image_dir is not None and not cv2.imwrite(str(image_dir / f"{scene}_{label}.png"), image):
            raise IOError(f"Could not write {scene}_{label}")
        for channel, source in (("O", optical), ("S", sar)):
            metrics = compare(image, source)
            archived_metrics = {}
            if label == "e2_fused":
                for key in ("ssim", "ms_ssim", "psnr"):
                    value = float(archived[f"{key.upper()}_{channel}"])
                    archived_metrics[f"archive_delta_{key}"] = metrics[key] - value
                    archived_metrics[f"archive_{key}"] = value
            rows.append(dict(cohort=cohort, scene_id=scene, image=label, reference=channel,
                             **metrics, **archived_metrics))
    return rows


def paired_summary(rows, cohorts):
    summary = {}
    for cohort in cohorts:
        summary[cohort] = {}
        for source in ("O", "S"):
            arms = ("e2_fused", f"e2_recon_{source}", f"scratch_stage1_recon_{source}")
            if source == "O":
                arms += ("e2_recon_O_constant_S", "scratch_stage1_recon_O_constant_S")
            by_arm = {arm: {r["scene_id"]: r for r in rows
                            if (r["cohort"], r["reference"], r["image"]) == (cohort, source, arm)}
                      for arm in arms}
            summary[cohort][source] = {}
            for metric in ("ssim", "ms_ssim", "highpass_corr", "mae", "psnr", "equal_pixel_fraction"):
                scenes = [scene for scene in cohorts[cohort]
                          if all(np.isfinite(by_arm[arm][scene][metric]) for arm in arms)]
                summary[cohort][source][metric] = dict(
                    count=len(scenes), scene_ids=scenes, means={
                        arm: float(np.mean([by_arm[arm][scene][metric] for scene in scenes])) if scenes else None
                        for arm in arms
                    })
    return summary


def run(smoke, requested_device):
    protocol = build_protocol()
    if protocol != read_json(PROTOCOL):
        raise ValueError(f"Frozen protocol differs from its declared sampling rule: {PROTOCOL}")
    archived = archived_scores()
    pairs = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    device = cuda_device(requested_device)
    models = tuple(load_model(path, device) for path in (CHECKPOINT, STAGE1))
    samples = [(cohort, scene) for cohort, ids in protocol["audit_cohorts"].items() for scene in ids]
    if smoke:
        cohort, scene = samples[0]
        for row in audit_scene(models, device, pairs[scene], cohort, archived[cohort][scene], None):
            if row["reference"] == "O" and ("recon_O" in row["image"] or row["image"] == "e2_fused"):
                print(row)
            if row["reference"] == "S" and row["image"] in ("e2_fused", "source_sar"):
                print(row)
        return
    metadata_path = OUTPUT / "run_metadata.json"
    records = OUTPUT / "per_image.csv"
    metadata = dict(scene_ids=[scene for _, scene in samples], device=device_identity(device),
                    split_manifest=PROTOCOL.as_posix(), split_manifest_sha256=sha256_file(PROTOCOL),
                    checkpoints={path.as_posix(): sha256_file(path) for path in (CHECKPOINT, STAGE1)},
                    metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
                    script_sha256=sha256_file(Path(__file__)))
    if OUTPUT.exists():
        if read_json(metadata_path) != metadata or not records.is_file():
            raise FileExistsError(f"Existing results have different provenance: {OUTPUT}")
    else:
        pending = OUTPUT.with_name(f".{OUTPUT.name}-pending-{uuid4().hex}")
        images = pending / "images"
        images.mkdir(parents=True)
        rows = []
        for cohort, scene in samples:
            rows.extend(audit_scene(models, device, pairs[scene], cohort, archived[cohort][scene], images))
            print(f"{cohort} {scene}", flush=True)
        with (pending / records.name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
        write_json(pending / "paired_summary.json", paired_summary(rows, protocol["audit_cohorts"]))
        write_json(pending / metadata_path.name, metadata)
        pending.rename(OUTPUT)
    group = "QXS-E2-FOUNDATION-V1-VAL16-PLUS16"
    register_many([dict(id=group, comparable_group=group, dataset="QXS-SAROPT", split="val",
                        sample_count=len(samples), task="fusion_diagnostic", status="development_validation",
                        method="E2 validation and frozen reconstruction audit", result_dir=OUTPUT.as_posix(),
                        metadata_path=metadata_path.as_posix(), raw_metrics=records.as_posix(),
                        split_manifest=PROTOCOL.as_posix(), split_manifest_sha256=metadata["split_manifest_sha256"],
                        checkpoint=CHECKPOINT.as_posix(), checkpoint_sha256=metadata["checkpoints"][CHECKPOINT.as_posix()],
                        metric_profile=DEFAULT_PROFILE, output_policy=POLICY, metrics={})])
    print(OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run exactly one scene without saving results")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    run(args.smoke, args.device)
