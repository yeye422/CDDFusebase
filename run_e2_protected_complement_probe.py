"""Probe source-specific Detail recovery around already preserved E2 structure."""

import argparse
import csv
import os
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from e2_dcr_v32_calibration import load_parent
from e2_drpr_evaluation import E2, get_model
from e2_frozen_mechanism_inputs import VAL32, cached_report, inputs, publish
from run_dcfd_frozen import device_identity, quantize
from run_dpca_val200 import confidence_interval
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_weight_pilot import PAIR_FIELDS
from run_e2_iccr_screen import score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_e2_quantile_probe import match_dose, output_rms, shifted
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs, validate_manifest_splits
from utils.fusion_metrics import DEFAULT_PROFILE


MASK_ARCHIVE = Path("test_result/e2_alternative_probes_v1_final_20261208/val32")
OUTPUT_BUDGET, RMS_TOLERANCE = .005, .02
EDGE_QUANTILE, MIN_EDGE = .80, 2 / 255
MIN_PRESERVED, MAX_MISSING, MAX_OTHER = .70, .45, .50
MIN_TARGET_PIXELS = 32
DETAIL_GAIN, IMAGE_GAIN = .5, .5
DETAIL_ARMS = ("targeted", "shifted", "uniform")
MATCHED_ARMS = ("e2", *DETAIL_ARMS, "image_matched")
ARMS = (*MATCHED_ARMS, "targeted_max", "image_fixed_budget")
LOCAL_FIELDS = ("missing_signed_transfer", "missing_half_source_coverage", "protected_signed_transfer",
                "protected_gradient_drift")
SOURCES = (Path(__file__).name, "direct_fusion.py", "net.py", "lwpd.py", "e2_frozen_mechanism_inputs.py",
           "run_e2_quantile_probe.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py", "run_dcfd_frozen.py",
           "run_e2_aspr_pilot.py", "utils/dataset_os.py", "utils/Evaluator.py", "utils/reference_metrics.py",
           "utils/fusion_metrics.py")


def archived_routes(checkpoint, scene_ids):
    meta = read_json(MASK_ARCHIVE / "run_metadata.json")
    table = MASK_ARCHIVE / "mask_response.csv"
    if (meta["checkpoint_sha256"] != checkpoint["checkpoint_sha256"] or meta["scene_ids"] != scene_ids
            or meta["split_manifest_sha256"] != sha256_file(VAL32)
            or meta["artifact_sha256"][table.name] != sha256_file(table)):
        raise ValueError("The archived equal-input masking audit does not match this checkpoint and cohort")
    responses = defaultdict(dict)
    with table.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"].startswith("equal_input_"):
                responses[row["image"]][row["arm"]] = float(row["output_rms"])
    routes = {}
    for scene in scene_ids:
        values = responses[scene]
        optical, sar = (np.mean([values[f"equal_input_{source}_tiles_{i}"] for i in range(2)])
                        for source in ("optical", "sar"))
        if not np.isfinite([optical, sar]).all() or min(optical, sar) <= 0:
            raise ValueError(f"Unusable equal-input masking responses for scene {scene}")
        routes[scene] = ("sar" if sar > optical else "optical", float(sar / optical))
    return routes


def smooth(x, width):
    pad = width // 2
    return F.avg_pool2d(F.pad(x, (pad,) * 4, mode="reflect"), width, stride=1)


def gradient(image, width):
    kernel = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    kernels = torch.stack((kernel, kernel.T))[:, None]
    return F.conv2d(F.pad(smooth(image, width), (1,) * 4, mode="reflect"), kernels)


def energy(gradient):
    return gradient.square().sum(dim=1, keepdim=True)


def projection(gradient, reference):
    return (gradient * reference).sum(dim=1, keepdim=True) / energy(reference).clamp_min(1e-12)


def edge_regions(main, other, fused, valid):
    main_grad, other_grad, fused_grad = (gradient(image, 3) for image in (main, other, fused))
    valid = valid & F.max_pool2d((~valid).float(), 7, stride=1, padding=3).eq(0)
    valid = valid.clone()
    valid[..., :4, :] = valid[..., -4:, :] = False
    valid[..., :, :4] = valid[..., :, -4:] = False
    if not valid.any():
        empty = torch.zeros_like(valid)
        return empty, empty, empty, valid.float(), valid.float(), valid.float()
    strong = []
    for grad in (main_grad, other_grad):
        strength = energy(grad).sqrt()
        cutoff = torch.quantile(strength[valid], EDGE_QUANTILE).clamp_min(MIN_EDGE)
        strong.append(valid & (strength >= cutoff))

    preserved_main = strong[0] & (projection(fused_grad, main_grad) >= MIN_PRESERVED)
    preserved_other = strong[1] & (projection(fused_grad, other_grad) >= MIN_PRESERVED)
    preserved = preserved_main | preserved_other
    guard = F.max_pool2d(preserved.float(), 7, stride=1, padding=3).bool()
    available = valid & ~guard
    missing = (strong[1] & available & (projection(fused_grad, other_grad) < MAX_MISSING)
               & (energy(main_grad) <= MAX_OTHER ** 2 * energy(other_grad)))
    # Freeze evaluation sites before making a candidate. Smoothing limits seams,
    # and the guard masks both sources' already-transferred edges after smoothing.
    shifted_mask, _ = shifted(missing.float(), valid)
    targeted = smooth(F.max_pool2d(missing.float(), 5, stride=1, padding=2), 5) * available
    shifted_gate = smooth(F.max_pool2d(shifted_mask, 5, stride=1, padding=2), 5) * available
    uniform = smooth(available.float(), 5) * available
    return missing, preserved_main, available, targeted, shifted_gate, uniform


def local_scores(image, baseline_grad, secondary_grad, main_grad, missing, preserved):
    result_grad = gradient(image, 7)

    def signed_transfer(reference, mask):
        if not mask.any():
            return None, None
        reference_energy = energy(reference)[mask].sum()
        if reference_energy <= 1e-12:
            return None, None
        dot = (result_grad * reference).sum(dim=1, keepdim=True)
        covered = (dot[mask] >= .5 * energy(reference)[mask]).float().mean()
        return (dot[mask].sum() / reference_energy).item(), covered.item()

    missing_transfer, covered = signed_transfer(secondary_grad, missing)
    preserved_transfer, _ = signed_transfer(main_grad, preserved)
    protected_drift = energy(result_grad - baseline_grad)[preserved].mean().sqrt().item() if preserved.any() else None
    return missing_transfer, covered, preserved_transfer, protected_drift


@torch.inference_mode()
def evaluate(model, pair, device, main_source, smoke):
    optical, sar, valid, opt8, sar8 = inputs(pair, device)
    encoded, _ = model.prepare_fusion_inputs(model.encode_pair(optical, sar), sar)
    _, od, _, sd = encoded
    base, detail = model.fuse_features(*encoded)
    baseline = model.reconstruct(optical, base, detail)
    if smoke:
        np.testing.assert_array_equal(quantize(baseline), quantize(model(optical, sar)))
    optical_main = main_source == "optical"
    main, secondary = (optical, sar) if optical_main else (sar, optical)
    missing, preserved, available, targeted, shifted_gate, uniform = edge_regions(main, secondary, baseline, valid)
    viable = missing.sum().item() >= MIN_TARGET_PIXELS
    detail_source = sd if optical_main else od

    def decode(delta):
        next_od, next_sd = (od, sd + delta) if optical_main else (od + delta, sd)
        return model.reconstruct(optical, base, model.detail_fusion(next_od, next_sd, base))

    def render(delta):
        return (baseline + delta).clamp(0, 1)

    outputs = {arm: (baseline, 0., 0., False) for arm in ARMS}
    budget, ceiling = 0., 0.
    if viable:
        deltas = {arm: DETAIL_GAIN * gate * detail_source
                  for arm, gate in zip(DETAIL_ARMS, (targeted, shifted_gate, uniform))}
        full = {arm: decode(2 * delta) for arm, delta in deltas.items()}
        reachable = {arm: output_rms(image, baseline) for arm, image in full.items()}
        ceiling = reachable["targeted"]
        outputs["targeted_max"] = (full["targeted"], 2., ceiling, None)
        image_delta = IMAGE_GAIN * targeted * (secondary - smooth(secondary, 7))
        budget = min(OUTPUT_BUDGET, *reachable.values(), output_rms(render(2 * image_delta), baseline))
        if budget > 1e-8:
            for arm, delta in deltas.items():
                image, scale, actual = match_dose(decode, delta, baseline, budget)
                outputs[arm] = (image, scale, actual, abs(actual - budget) <= RMS_TOLERANCE * budget)
            image, scale, actual = match_dose(render, image_delta, baseline, budget)
            outputs["image_matched"] = (image, scale, actual, abs(actual - budget) <= RMS_TOLERANCE * budget)
        image, scale, actual = match_dose(render, image_delta, baseline, OUTPUT_BUDGET, max_scale=4.)
        outputs["image_fixed_budget"] = (image, scale, actual,
                                         abs(actual - OUTPUT_BUDGET) <= RMS_TOLERANCE * OUTPUT_BUDGET)

    if smoke and viable:
        # The witness goes directly through the image gate. Decoder candidates
        # can still affect protected regions through their receptive field.
        assert not targeted[preserved].any()
        assert not (outputs["image_fixed_budget"][0] - baseline)[~available].any()
    gradients = tuple(gradient(image, 7) for image in (baseline, secondary, main))
    rows = [(arm, scale, actual, matched if arm != "e2" else None,
             *local_scores(image, *gradients, missing, preserved))
            for arm, (image, scale, actual, matched) in outputs.items()]
    regions = dict(missing=missing[0, 0].cpu().numpy(), protected=preserved[0, 0].cpu().numpy())
    images = {arm: quantize(value[0]) for arm, value in outputs.items()}
    scores = {arm: score(image, opt8, sar8) for arm, image in images.items()}
    return scores, images, regions, rows, budget, ceiling, viable, opt8, sar8


def save_preview(path, optical, sar, images, regions):
    def rgb(gray):
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    overlay = rgb(images["e2"])
    overlay[regions["protected"]] = (60, 190, 60)
    overlay[regions["missing"]] = (50, 60, 235)
    views = [("Optical", rgb(optical)), ("SAR", rgb(sar)), ("Frozen E2", rgb(images["e2"])),
             ("Missing (red) / protected (green)", overlay), ("Targeted Detail", rgb(images["targeted"])),
             ("Image control", rgb(images["image_fixed_budget"]))]
    panels = []
    for label, image in views:
        image = cv2.copyMakeBorder(image, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(image, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(image)
    if not cv2.imwrite(str(path), np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))):
        raise OSError(path)


def register(directory, record):
    group = "QXS-E2-PROTECTED-COMPLEMENT-V1-" + sha256(directory.as_posix().encode()).hexdigest()[:12]
    stats = directory / "registry_metrics.json"
    entries = []
    for arm, metrics in read_json(stats).items():
        entries.append(dict(
            id=f"{group}-{arm}", comparable_group=group, method=arm, dataset="QXS-SAROPT", split="val", offset=0,
            task="diagnostic", status="diagnostic_fixed_subset", sample_count=len(record["scene_ids"]),
            selected_scene_ids=record["scene_ids"], split_manifest=record["split_manifest"],
            split_manifest_sha256=record["split_manifest_sha256"], checkpoint=record["checkpoint"],
            checkpoint_sha256=record["checkpoint_sha256"], metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8",
            metadata_path=(directory / "run_metadata.json").as_posix(), result_dir=(directory / arm).as_posix(),
            raw_metrics=(directory / arm / "metrics.csv").as_posix(), metrics=metrics,
            metric_source=dict(type="json_paths", path=stats.as_posix(), paths={key: [arm, key] for key in metrics}),
        ))
    register_many_safely(entries)


def paired_local(path, rows, matched_ids):
    def subset(arm):
        return {row["image"]: row for row in rows if row["arm"] == arm}

    comparisons = [(arm, "targeted") for arm in ("e2", "shifted", "uniform", "image_matched")]
    comparisons += [("e2", "image_fixed_budget")]
    output = []
    for left, right in comparisons:
        base, candidate = subset(left), subset(right)
        ids = matched_ids if right == "targeted" else [scene for scene, row in candidate.items() if row["matched"]]
        for group in ("all", "optical", "sar"):
            selected = [scene for scene in ids if group == "all" or base[scene]["main_source"] == group]
            for field in LOCAL_FIELDS:
                before, after = (np.asarray([arm[scene][field] for scene in selected], dtype=float)
                                 for arm in (base, candidate))
                valid = np.isfinite(before) & np.isfinite(after)
                delta = after[valid] - before[valid]
                if delta.size:
                    interval = confidence_interval(delta) or (None, None)
                    output.append((group, left, right, field, delta.size, before[valid].mean(), after[valid].mean(),
                                   delta.mean(), *interval))
    write_csv(path, ("main_source", "control", "candidate", "metric", "common_count", "control_mean", "candidate_mean",
                     "candidate_minus_control", "ci_low", "ci_high"), output)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    if args.output_root.is_absolute() or not args.output_root.is_relative_to(Path("test_result")) or ".." in args.output_root.parts:
        parser.error("--output-root must be relative to test_result without parent traversal")
    device = cuda_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = read_json(VAL32)
    validate_manifest_splits(manifest)
    ids = manifest["splits"]["val"]
    lookup = {pairs[0].stem: pairs for pairs in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    if len(ids) != 32 or not set(ids).issubset(lookup):
        raise ValueError("Expected the locked historical val32")
    _, checkpoint = load_parent()
    routes = archived_routes(checkpoint, ids)
    ids = ids[:1] if args.smoke else ids
    directory = args.output_root / ("smoke_val1" if args.smoke else "val32")
    record = dict(checkpoint, split_manifest=VAL32.as_posix(), split_manifest_sha256=sha256_file(VAL32),
                  parent_manifest=MANIFEST.as_posix(), parent_manifest_sha256=sha256_file(MANIFEST),
                  route_audit=(MASK_ARCHIVE / "mask_response.csv").as_posix(),
                  route_audit_sha256=sha256_file(MASK_ARCHIVE / "mask_response.csv"), metric_profile=DEFAULT_PROFILE,
                  device=device_identity(device), inference_precision="fp32_no_tf32", training_updates=0, smoke=args.smoke,
                  output_budget=OUTPUT_BUDGET, rms_tolerance=RMS_TOLERANCE, edge_quantile=EDGE_QUANTILE, min_edge=MIN_EDGE,
                  min_preserved=MIN_PRESERVED, max_missing=MAX_MISSING, max_other=MAX_OTHER,
                  min_target_pixels=MIN_TARGET_PIXELS, detail_gain=DETAIL_GAIN, image_gain=IMAGE_GAIN)
    if not cached_report(directory, record):
        model = get_model(E2, checkpoint["checkpoint"], device)
        work = pending(directory)
        results = {arm: [] for arm in ARMS}
        rows, kept = [], []
        fields = ("image", "main_source", "sar_to_optical_masking_ratio", "eligible", "missing_pixels", "protected_pixels",
                  "common_target_rms", "targeted_rms_at_max_gain", "arm", "scale", "actual_rms", "matched", *LOCAL_FIELDS)
        for index, scene in enumerate(ids):
            main_source, ratio = routes[scene]
            scores, images, regions, diagnostics, budget, ceiling, viable, opt8, sar8 = evaluate(
                model, lookup[scene], device, main_source, args.smoke)
            for arm in ARMS:
                results[arm].append(scores[arm])
            if viable and all(row[3] for row in diagnostics if row[0] in (*DETAIL_ARMS, "image_matched")):
                kept.append(index)
            missing = int(regions["missing"].sum())
            protected = int(regions["protected"].sum())
            rows.extend(dict(zip(fields, (scene, main_source, ratio, viable, missing, protected, budget, ceiling, *entry)))
                        for entry in diagnostics)
            if args.smoke:
                save_preview(work / "preview.png", opt8, sar8, images, regions)
            print(f"{scene}: main={main_source}, missing={missing}, protected={protected}, Detail ceiling RMS={ceiling:.6f}", flush=True)
        write_csv(work / "local_readout.csv", fields, (tuple(row[field] for field in fields) for row in rows))
        matched_ids = [ids[i] for i in kept]
        paired_local(work / "local_paired_comparison.csv", rows, matched_ids)
        write_json(work / "coverage.json", dict(matched_scene_ids=matched_ids,
                   excluded_scene_ids=[scene for i, scene in enumerate(ids) if i not in kept]))
        contrasts = [("e2", arm) for arm in ARMS[1:]] + [(arm, "targeted") for arm in ("shifted", "uniform", "image_matched")]
        for arm in ARMS:
            (work / arm).mkdir()
        write_json(work / "registry_metrics.json", summarize(work, ids, results, contrasts,
                   diagnostic_fields=(), source_metrics=PAIR_FIELDS))
        if kept:
            folder = work / "matched"
            for arm in MATCHED_ARMS:
                (folder / arm).mkdir(parents=True)
            summarize(folder, matched_ids, {arm: [results[arm][i] for i in kept] for arm in MATCHED_ARMS},
                      [pair for pair in contrasts if all(arm in MATCHED_ARMS for arm in pair)],
                      diagnostic_fields=(), source_metrics=PAIR_FIELDS)
        publish(directory, work, record, SOURCES, ids)
    if not args.smoke:
        register(directory, read_json(directory / "run_metadata.json"))
    print(directory, flush=True)


if __name__ == "__main__":
    main()
