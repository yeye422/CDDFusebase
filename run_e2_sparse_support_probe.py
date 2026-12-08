"""Compare independently coded optical/SAR Detail support with fixed atoms."""

import argparse
import csv
import math
import os
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from diagnose_e2_contour_evidence import MIN_SUPPORT, OFFSETS, profile, sampling_grid
from e2_dcr_v32_calibration import load_parent
from e2_drpr_evaluation import E2, get_model
from e2_frozen_mechanism_inputs import cached_report, inputs, publish
from lwpd import HaarDWT2D
from run_dcfd_frozen import device_identity
from run_dpca_val200 import confidence_interval
from run_e2_aspr_pilot import write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs


LABEL_ROOT = Path("test_result/e2_contour_evidence_v1/holdout_labels")
LABELS = LABEL_ROOT / "source_labels.csv"
CASES = LABEL_ROOT / "sample.json"
PATCH, DENSITY = 7, .10
ANGLES = (0., 45., 90., 135.)
DISPLACEMENT = 8  # Haar grid pixels, equivalent to 16 full-resolution pixels.
SHIFTS = ((0, DISPLACEMENT), (0, -DISPLACEMENT), (DISPLACEMENT, 0), (-DISPLACEMENT, 0))
METHODS = ("dictionary", "haar_rms")
FEATURES = ("before_cross_gate", "e2_detail")
MEASURES = ("global_overlap", "shared_recall", "private_false_share", "private_retention", "disconnected_hit")
SOURCES = (Path(__file__).name, "diagnose_e2_contour_evidence.py", "lwpd.py", "net.py", "direct_fusion.py",
           "e2_frozen_mechanism_inputs.py", "e2_drpr_evaluation.py", "run_dpca_val200.py", "run_dcfd_frozen.py",
           "utils/dataset_os.py", LABELS.as_posix(), CASES.as_posix())


def dictionary(device):
    axis = torch.arange(PATCH, device=device, dtype=torch.float32) - PATCH // 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    window = torch.exp(-(x.square() + y.square()) / (2 * 1.8**2))
    atoms = []
    for degrees in ANGLES:
        theta = math.radians(degrees)
        normal = x * math.cos(theta) + y * math.sin(theta)
        atoms.append(torch.tanh(normal / .75) * window)
        atoms.append(torch.exp(-normal.square() / (2 * .75**2)) * window)
    bank = torch.stack(atoms)
    bank -= bank.mean(dim=(-2, -1), keepdim=True)
    return (bank / bank.norm(dim=(-2, -1), keepdim=True))[:, None]


def haar_support(valid):
    # Only retain complete Haar cells and complete descriptor neighborhoods.
    cells = F.avg_pool2d(valid.float(), 2, stride=2).eq(1)
    pad = PATCH // 2
    return F.avg_pool2d(F.pad(cells.float(), (pad,) * 4), PATCH, stride=1).eq(1)[0, 0]


def saliency(detail, haar, bank):
    bands, _ = haar(detail)
    signed = torch.cat(bands[1:], dim=1)[0]
    # Same channel normalization and patch support for both methods. The
    # dictionary selects a single template per voxel; coefficients stay signed
    # and separate for each channel and each modality.
    scale = signed.square().mean(dim=(-2, -1), keepdim=True).sqrt()
    signed = signed / scale.clamp_min((.1 * scale.median()).clamp_min(1e-6))
    padding = PATCH // 2
    projected = signed.new_zeros((len(bank), *signed.shape[-2:]))
    raw_energy = signed.new_zeros(signed.shape[-2:])
    for start in range(0, len(signed), 24):
        part = signed[start:start + 24, None]
        responses = F.conv2d(part, bank, padding=padding)
        projected += responses.square().sum(dim=0)
        local_mean = F.avg_pool2d(part, PATCH, stride=1, padding=padding)
        local_mean_sq = F.avg_pool2d(part.square(), PATCH, stride=1, padding=padding)
        raw_energy += (local_mean_sq - local_mean.square()).clamp_min(0).sum(dim=(0, 1))
    return {"dictionary": projected.amax(dim=0), "haar_rms": raw_energy}


def translate(field, dy, dx):
    """Move a map by a declared displacement with zero fill and no wraparound."""
    height, width = field.shape
    out = torch.zeros_like(field)
    out[max(0, dy):height + min(0, dy), max(0, dx):width + min(0, dx)] = field[
        max(0, -dy):height - max(0, dy), max(0, -dx):width - max(0, dx)]
    return out


def top_support(score, valid, count):
    locations = valid.flatten().nonzero().flatten()
    values = score.flatten()[locations]
    if int((values > 0).sum()) < count:
        raise ValueError("Insufficient nonzero responses to compare at the fixed density")
    selected = values.argsort(descending=True, stable=True)[:count]
    result = torch.zeros_like(valid).flatten()
    result[locations[selected]] = True
    return result.view_as(valid)


def annotated_points(labels, optical, sar, valid):
    result = []
    shape = valid.shape
    # Keep labels and source evidence independent of the E2 descriptor scores.
    near = np.abs(OFFSETS) <= 2
    for label in labels:
        x1, y1, x2, y2 = (float(label[key]) for key in ("x1", "y1", "x2", "y2"))
        centers, sample = sampling_grid(((x1, y1), (x2, y2)))
        x, y = (centers[1:-1, len(OFFSETS) // 2].T / 2).astype(int)
        o_strength = np.abs(profile(optical, sample)[1:-1, near]).max(axis=1)
        s_strength = np.abs(profile(sar, sample, sar=True)[1:-1, near]).max(axis=1)
        for point, (cx, cy, a, b) in enumerate(zip(x, y, o_strength, s_strength), 1):
            # The 1-cell area around a labelled point must remain valid for all donors.
            if not (1 <= cx < shape[1] - 1 and 1 <= cy < shape[0] - 1 and valid[cy - 1:cy + 2, cx - 1:cx + 2].all()):
                continue
            if label["label"] == "disconnected":
                kind = "disconnected"
            elif a >= MIN_SUPPORT and b >= MIN_SUPPORT:
                kind = "shared_source_supported"
            elif a >= MIN_SUPPORT and b < .5 * MIN_SUPPORT:
                kind = "optical_only_evidence"
            elif b >= MIN_SUPPORT and a < .5 * MIN_SUPPORT:
                kind = "sar_only_evidence"
            else:
                kind = "ambiguous"
            result.append((label["id"], point, kind, cy, cx, float(a), float(b)))
    return result


def measure(scene, view, descriptors, cross, labels):
    optical, sar, valid, opt8, sar8 = descriptors
    conditions = {"paired": sar}
    allowed = valid.clone()
    for dy, dx in SHIFTS:
        allowed &= translate(valid, dy, dx)
        conditions[f"shift_{dy}_{dx}"] = {method: translate(value, dy, dx) for method, value in sar.items()}
    if cross is not None:
        cross_sar, cross_valid = cross
        allowed &= cross_valid
        conditions["cross_scene"] = cross_sar
    available = int(allowed.sum())
    count = int(available * DENSITY)
    if not count:
        raise ValueError(f"No valid support at {scene}")
    points = annotated_points(labels, opt8, sar8, allowed.cpu().numpy())
    rows, point_rows = [], []
    for method in METHODS:
        o = top_support(optical[method], allowed, count)
        for condition, maps in conditions.items():
            s = top_support(maps[method], allowed, count)
            joint = o & s
            count_joint = int(joint.sum())
            rows.append((scene, view, method, condition, "global_overlap", count, count_joint, count_joint / count))
            windows = [F.max_pool2d(mask[None, None].float(), 3, 1, 1)[0, 0].bool().cpu().numpy()
                       for mask in (o, s, joint)]
            categories = defaultdict(list)
            for segment, point, kind, y, x, a, b in points:
                optical_hit, sar_hit, joint_hit = (bool(mask[y, x]) for mask in windows)
                point_rows.append((scene, segment, point, kind, view, method, condition, x, y, a, b, optical_hit, sar_hit, joint_hit))
                if kind == "shared_source_supported":
                    categories["shared_recall"].append(joint_hit)
                elif kind in ("optical_only_evidence", "sar_only_evidence"):
                    categories["private_false_share"].append(joint_hit)
                    categories["private_retention"].append(optical_hit if kind == "optical_only_evidence" else sar_hit)
                elif kind == "disconnected":
                    categories["disconnected_hit"].append(joint_hit)
            for metric, values in categories.items():
                rows.append((scene, view, method, condition, metric, len(values), sum(values), sum(values) / len(values)))
    return rows, point_rows


def summaries(rows, view):
    values = {(scene, method, condition, metric): rate for scene, feature, method, condition, metric, _, _, rate in rows
              if feature == view}
    scenes = sorted({row[0] for row in rows})
    shift_names = [f"shift_{dy}_{dx}" for dy, dx in SHIFTS]

    def rates(scene, method, condition, metric):
        if condition == "shift_mean":
            candidates = [values.get((scene, method, shift, metric), np.nan) for shift in shift_names]
            return np.mean(candidates)
        return values.get((scene, method, condition, metric), np.nan)

    comparisons = []
    for metric in MEASURES:
        for control, test in (("shift_mean", "paired"), ("cross_scene", "paired")):
            for method in METHODS:
                left, right = (np.asarray([rates(scene, method, condition, metric) for scene in scenes])
                               for condition in (control, test))
                comparisons.append((method, control, test, metric, left, right))
            if metric in ("global_overlap", "shared_recall"):
                # Test whether the dictionary adds specificity beyond the
                # equally dense Haar-energy support, rather than raw overlap.
                delta = [np.asarray([rates(scene, method, test, metric) - rates(scene, method, control, metric)
                                     for scene in scenes]) for method in ("haar_rms", "dictionary")]
                comparisons.append(("dictionary_minus_haar_rms", control, test, metric, *delta))
        if metric != "global_overlap":
            a, b = (np.asarray([rates(scene, method, "paired", metric) for scene in scenes]) for method in ("haar_rms", "dictionary"))
            comparisons.append(("dictionary_minus_haar_rms", "haar_rms_paired", "dictionary_paired", metric, a, b))
    output = []
    for method, control, test, metric, before, after in comparisons:
        keep = np.isfinite(before) & np.isfinite(after)
        delta = after[keep] - before[keep]
        if delta.size:
            low, high = confidence_interval(delta) or (None, None)
            output.append((view, method, control, test, metric, delta.size, before[keep].mean(), after[keep].mean(),
                           delta.mean(), int((delta > 0).sum()), low, high))
    return output


@torch.inference_mode()
def encode(model, pair, device, haar, atoms):
    optical, sar, valid, opt8, sar8 = inputs(pair, device)
    features = tuple(model.encoder.encoder_level1(model.encoder.patch_embed(image)) for image in (optical, sar))
    _, optical_detail, _, sar_detail = model.lwpd(*features, sar_image=sar)
    support = haar_support(valid)
    return {view: (*[saliency(source, haar, atoms) for source in sources], support, opt8, sar8)
            for view, sources in zip(FEATURES, (features, (optical_detail, sar_detail)))}


def register(folder, meta):
    group = "QXS-E2-SPARSE-SUPPORT-V1-" + sha256(folder.as_posix().encode()).hexdigest()[:12]
    register_many_safely([dict(
        id=group, comparable_group=group, method="Fixed dictionary independent support audit",
        task="diagnostic", status="diagnostic_fixed_subset", metric_profile="e2_fixed_sparse_support_v1",
        dataset="QXS-SAROPT", split="val", offset=0, sample_count=len(meta["scene_ids"]), selected_scene_ids=meta["scene_ids"],
        output_policy="fp32_frozen_detail_fixed_density", checkpoint=meta["checkpoint"], checkpoint_sha256=meta["checkpoint_sha256"],
        split_manifest=meta["split_manifest"], split_manifest_sha256=meta["split_manifest_sha256"], result_dir=folder.as_posix(),
        metadata_path=(folder / "run_metadata.json").as_posix(), raw_metrics=(folder / "paired_comparison.csv").as_posix(), metrics={},
    )])


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_root.is_absolute() or not args.output_root.is_relative_to(Path("test_result")) or ".." in args.output_root.parts:
        parser.error("--output-root must be inside test_result")
    device = cuda_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ids = read_json(CASES)["scene_ids"]
    with LABELS.open(encoding="utf-8-sig", newline="") as stream:
        labels = defaultdict(list)
        for row in csv.DictReader(stream):
            labels[row["scene"]].append(row)
    lookup = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    if len(ids) != 8 or set(ids) != set(labels) or not set(ids).issubset(lookup):
        raise ValueError("Expected the eight historical annotated validation scenes")
    _, checkpoint = load_parent()
    donor_ids = {} if args.smoke else dict(zip(ids, ids[1:] + ids[:1]))
    ids = ids[:1] if args.smoke else ids
    folder = args.output_root / ("smoke_val1" if args.smoke else "annotated_val8")
    meta = dict(checkpoint, split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
                device=device_identity(device), inference_precision="fp32_no_tf32", training_updates=0,
                patch=PATCH, density=DENSITY, angles=list(ANGLES), shifts=[list(pair) for pair in SHIFTS], feature_views=list(FEATURES),
                image_evidence_threshold=MIN_SUPPORT, image_private_threshold=.5 * MIN_SUPPORT, donor_ids=donor_ids, smoke=args.smoke)
    if not cached_report(folder, meta):
        model = get_model(E2, checkpoint["checkpoint"], device)
        haar, atoms = HaarDWT2D().to(device), dictionary(device)
        if args.smoke:
            torch.testing.assert_close(atoms.flatten(1).norm(dim=1), torch.ones(len(atoms), device=device))
            torch.testing.assert_close(atoms.flatten(1).sum(dim=1), torch.zeros(len(atoms), device=device), atol=1e-6, rtol=0)
            test = torch.arange(81, device=device, dtype=torch.float32).reshape(9, 9)
            torch.testing.assert_close(translate(test, 2, -1)[2:, :-1], test[:-2, 1:])
        encoded = {scene: encode(model, lookup[scene], device, haar, atoms) for scene in ids}
        rows, point_rows = [], []
        for scene in ids:
            for view in FEATURES:
                cross = encoded[donor_ids[scene]][view][1:3] if scene in donor_ids else None
                measurements, points = measure(scene, view, encoded[scene][view], cross, labels[scene])
                rows.extend(measurements)
                point_rows.extend(points)
            print(f"{scene}: independent masks and fixed-position labels verified", flush=True)
        work = pending(folder)
        write_csv(work / "per_scene.csv", ("image", "feature_view", "method", "condition", "metric", "count", "hits", "rate"), rows)
        write_csv(work / "annotated_points.csv", ("image", "segment", "point", "source_evidence_class", "feature_view", "method", "condition",
                  "haar_x", "haar_y", "optical_evidence", "sar_evidence", "optical_nearby", "sar_nearby", "joint_nearby"), point_rows)
        write_csv(work / "paired_comparison.csv", ("feature_view", "method", "control", "test", "metric", "common_count", "control_mean",
                  "test_mean", "delta", "positive_scenes", "ci_low", "ci_high"),
                  [row for view in FEATURES for row in summaries(rows, view)])
        publish(folder, work, meta, SOURCES, ids)
    if not args.smoke:
        register(folder, read_json(folder / "run_metadata.json"))
    print(folder, flush=True)


if __name__ == "__main__":
    main()
