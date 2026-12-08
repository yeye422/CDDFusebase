"""Test same-location SAR quantile calibration on the frozen LWPD-E2 Base."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from e2_drpr_evaluation import E2, get_model
from e2_dcr_v32_calibration import load_parent
from e2_frozen_mechanism_inputs import VAL32, cached_report, inputs, publish
from run_dcfd_frozen import device_identity, quantize
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_weight_pilot import PAIR_FIELDS
from run_e2_iccr_screen import score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs, validate_manifest_splits
from utils.fusion_metrics import DEFAULT_PROFILE


WINDOW, STRIDE, SHIFT = 16, 8, 16
DOSE = .35
RMS_BUDGET = .01
TOLERANCE = .02
FLAT_FLOOR = .02  # Fraction of the anchor's per-channel spatial standard deviation.
MAX_TIE_FRACTION, MAX_SCALE = .25, 8.
CANDIDATE = "paired_ot"
CONTROL_ARMS = ("linear", "mean", "affine", "shifted_ot")
SOURCES = (Path(__file__).name, "direct_fusion.py", "net.py", "lwpd.py", "e2_frozen_mechanism_inputs.py",
           "run_e2_iccr_screen.py", "run_dpca_sourcewise.py", "run_dcfd_frozen.py", "run_e2_aspr_pilot.py",
           "utils/dataset_os.py", "utils/Evaluator.py", "utils/reference_metrics.py", "utils/fusion_metrics.py")


def shifted(tensor, valid):
    # Translation without wraparound. Mark the newly introduced strip invalid.
    return F.pad(tensor[..., :-SHIFT, :-SHIFT], (SHIFT, 0, SHIFT, 0)), F.pad(
        valid[..., :-SHIFT, :-SHIFT], (SHIFT, 0, SHIFT, 0), value=False)


def patch_deltas(anchor, donors, valid, dose=DOSE):
    height, width = anchor.shape[-2:]
    padding = (0, (-(width - WINDOW)) % STRIDE, 0, (-(height - WINDOW)) % STRIDE)
    size = (height + padding[3], width + padding[1])

    def extract(tensor):
        return F.unfold(F.pad(tensor, padding), WINDOW, stride=STRIDE).reshape(
            tensor.shape[1], WINDOW ** 2, -1)

    # Only compare windows valid for every donor. Unsupported pixels keep E2.
    allowed = extract(valid.float()).eq(1).all(dim=1, keepdim=True)
    hann = torch.hann_window(WINDOW + 2, periodic=False, device=anchor.device)[1:-1]
    weight = (hann[:, None] * hann[None, :]).reshape(1, -1, 1)
    weights = weight * allowed
    denominator = F.fold(weights, size, WINDOW, stride=STRIDE)
    controls = ("linear", "mean", "affine", *donors)
    outputs = {name: [] for name in controls}
    fallbacks = {name: [] for name in donors}
    for begin in range(0, anchor.shape[1], 8):
        channels = slice(begin, begin + 8)
        source = anchor[:, channels]
        x = extract(source)
        sx, order = x.sort(dim=1, stable=True)
        # Equal anchor values share the average assigned quantile. This avoids
        # injecting a spatial pattern through the sort's tie-breaking order.
        new_value = F.pad(sx[:, 1:] != sx[:, :-1], (0, 0, 1, 0), value=True)
        groups = new_value.cumsum(dim=1) - 1
        counts = torch.zeros_like(sx).scatter_add_(1, groups, torch.ones_like(sx))
        tied_fraction = 1 - new_value.float().mean(dim=1, keepdim=True)
        x_mean = x.mean(dim=1, keepdim=True)
        x_std = x.std(dim=1, correction=0, keepdim=True)
        floor = (FLAT_FLOOR * source.std(dim=(-2, -1), correction=0)).reshape(-1, 1, 1).clamp_min(1e-6)
        flat = (x_std < floor) | (tied_fraction > MAX_TIE_FRACTION)
        patches = {}
        for name, tensor in donors.items():
            y = extract(tensor[:, channels])
            sy = y.sort(dim=1).values
            bias = dose * (y.mean(dim=1, keepdim=True) - x_mean)
            fallback = flat | (y.std(dim=1, correction=0, keepdim=True) > MAX_SCALE * x_std)
            fallbacks[name].append((fallback & allowed).sum())
            by_rank = sx.lerp(sy, dose)
            grouped = torch.zeros_like(sx).scatter_add_(1, groups, by_rank) / counts.clamp_min(1)
            quantiles = grouped.gather(1, groups)
            mapped = torch.empty_like(x).scatter_(1, order, quantiles)
            patches[name] = torch.where(fallback, bias, mapped - x)
            if name == CANDIDATE:
                # Match the actual OT patch moments after ties and fallback handling.
                ratio = mapped.std(dim=1, correction=0, keepdim=True) / x_std.clamp_min(1e-6)
                patches["affine"] = torch.where(fallback, bias,
                    mapped.mean(dim=1, keepdim=True) + ratio * (x - x_mean) - x)
                patches["mean"] = bias.expand_as(x)
                patches["linear"] = dose * (y - x)
        for name, values in patches.items():
            plane = F.fold((values * weights).flatten(0, 1)[None], size, WINDOW, stride=STRIDE)
            outputs[name].append((plane / denominator.clamp_min(1e-12))[..., :height, :width])
    supported = denominator[..., :height, :width] > 0
    total = allowed.sum().item() * anchor.shape[1]
    return ({name: torch.cat(values, dim=1) for name, values in outputs.items()}, supported,
            {name: torch.stack(values).sum().item() / max(total, 1) for name, values in fallbacks.items()})


def output_rms(image, baseline):
    return (image - baseline).square().mean().sqrt().item()


def match_dose(decode, delta, baseline, target, *, max_scale=2.):
    best = (baseline, 0., 0.)
    low, high = 0., max_scale
    for step in range(16):
        scale = high if step == 0 else (low + high) / 2
        image = decode(delta * scale)
        actual = output_rms(image, baseline)
        if abs(actual - target) < abs(best[2] - target):
            best = (image, scale, actual)
        if abs(actual - target) <= TOLERANCE * target or (step == 0 and actual < target):
            break
        if actual < target:
            low = scale
        else:
            high = scale
    return best


@torch.inference_mode()
def scene_outputs(model, pair, donor, device, smoke):
    optical, sar, valid, opt8, sar8 = inputs(pair, device)
    encoded = model.encode_pair(optical, sar)
    fusion_inputs, _ = model.prepare_fusion_inputs(encoded, sar)
    anchor, detail = model.fuse_features(*fusion_inputs)
    sar_base = fusion_inputs[2]
    shifted_base, shifted_valid = shifted(sar_base, valid)
    donors = {CANDIDATE: sar_base, "shifted_ot": shifted_base}
    common_valid = valid & shifted_valid
    if donor is not None:
        other_o, other_s, other_valid, *_ = inputs(donor, device)
        other, _ = model.prepare_fusion_inputs(model.encode_pair(other_o, other_s), other_s)
        donors["cross_scene_ot"] = other[2]
        common_valid = common_valid & other_valid
    deltas, support, fallback = patch_deltas(anchor, donors, common_valid)
    baseline = model(optical, sar)

    def decode(delta):
        return model.reconstruct(optical, anchor + delta, detail)

    if smoke:
        np.testing.assert_array_equal(quantize(decode(torch.zeros_like(anchor))), quantize(baseline))
        # Rank transfer must be blind to rearrangements within the donor window.
        generator = torch.Generator(device=device).manual_seed(42)
        permutation = torch.randperm(WINDOW ** 2, device=device, generator=generator)
        x = torch.arange(WINDOW ** 2, device=device, dtype=torch.float32).reshape(1, 1, WINDOW, WINDOW)
        y = x.square() / WINDOW ** 2
        shuffled = y.flatten()[permutation].reshape_as(y)
        unit_valid = torch.ones_like(x, dtype=torch.bool)
        test, _, _ = patch_deltas(x, {CANDIDATE: y, "shuffled": shuffled}, unit_valid)
        torch.testing.assert_close(test[CANDIDATE], test["shuffled"], atol=0, rtol=0)
        z, a = x + test[CANDIDATE], x + test["affine"]
        torch.testing.assert_close(torch.stack((z.mean(), z.std())), torch.stack((a.mean(), a.std())))
    full_dose_rms = output_rms(decode(deltas[CANDIDATE]), baseline)
    effective_t = DOSE
    if full_dose_rms > RMS_BUDGET:
        _, scale, _ = match_dose(decode, deltas[CANDIDATE], baseline, RMS_BUDGET, max_scale=1.)
        effective_t *= scale
        # Recompute the affine control at the effective dose so its pre-stitch
        # patch mean and standard deviation match the evaluated OT candidate.
        deltas, _, _ = patch_deltas(anchor, donors, common_valid, dose=effective_t)
    candidate = decode(deltas[CANDIDATE])
    target = output_rms(candidate, baseline)
    affine_moments = decode(deltas["affine"])
    outputs = {"e2": (baseline, 0., 0.), CANDIDATE: (candidate, 1., target)}
    outputs.update({arm: match_dose(decode, delta, baseline, target) for arm, delta in deltas.items() if arm != CANDIDATE})
    outputs["affine_moments"] = (affine_moments, 1., output_rms(affine_moments, baseline))
    return outputs, (opt8, sar8), support.float().mean().item(), fallback, effective_t, full_dose_rms


def register(directory, record):
    group = "QXS-E2-QUANTILE-PROBE-V1-" + sha256(directory.as_posix().encode()).hexdigest()[:12]
    summary = directory / "registry_metrics.json"
    entries = []
    for arm, metrics in read_json(summary).items():
        entries.append(dict(
            id=f"{group}-{arm}", comparable_group=group, method=arm, dataset="QXS-SAROPT", split="val", offset=0,
            task="diagnostic", status="diagnostic_fixed_subset", sample_count=len(record["scene_ids"]),
            selected_scene_ids=record["scene_ids"], split_manifest=record["split_manifest"],
            split_manifest_sha256=record["split_manifest_sha256"], checkpoint=record["checkpoint"],
            checkpoint_sha256=record["checkpoint_sha256"], metadata_path=(directory / "run_metadata.json").as_posix(),
            metric_profile=DEFAULT_PROFILE, output_policy=record["output_policy"], result_dir=(directory / arm).as_posix(),
            raw_metrics=(directory / arm / "metrics.csv").as_posix(), metrics=metrics,
            metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [arm, key] for key in metrics}),
        ))
    register_many_safely(entries)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Run the first val32 scene on CUDA")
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
    lookup = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    if len(ids) != 32 or not set(ids).issubset(lookup):
        raise ValueError("Expected the locked historical val32 inside the original validation split")
    _, checkpoint = load_parent()
    donor_ids = dict(zip(ids, ids[1:] + ids[:1])) if not args.smoke else {}
    directory = args.output_root / ("smoke_val1" if args.smoke else "val32")
    record = dict(checkpoint, split_manifest=VAL32.as_posix(), split_manifest_sha256=sha256_file(VAL32),
                  parent_manifest=MANIFEST.as_posix(), parent_manifest_sha256=sha256_file(MANIFEST),
                  metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8", device=device_identity(device),
                  inference_precision="fp32_no_tf32", training_updates=0, window=WINDOW, stride=STRIDE, shift=SHIFT,
                  max_candidate_t=DOSE, target_rms_budget=RMS_BUDGET, flat_floor=FLAT_FLOOR,
                  max_tie_fraction=MAX_TIE_FRACTION, max_local_scale=MAX_SCALE,
                  dose_relative_tolerance=TOLERANCE, cross_scene_donors=donor_ids, smoke=args.smoke)
    if cached_report(directory, record):
        if not args.smoke:
            register(directory, read_json(directory / "run_metadata.json"))
        return
    model = get_model(E2, checkpoint["checkpoint"], device)
    ids = ids[:1] if args.smoke else ids
    arms = ("e2", CANDIDATE, *CONTROL_ARMS)
    if donor_ids:
        arms += ("cross_scene_ot",)
    all_arms = (*arms, "affine_moments")
    work = pending(directory)
    results = {arm: [] for arm in all_arms}
    for arm in all_arms:
        (work / arm).mkdir()
    dose_rows = []
    for scene in ids:
        outputs, sources, support, fallback, effective_t, full_dose_rms = scene_outputs(
            model, lookup[scene], lookup.get(donor_ids.get(scene)), device, args.smoke)
        target = outputs[CANDIDATE][2]
        for arm in all_arms:
            image, scale, actual = outputs[arm]
            uint8 = quantize(image)
            results[arm].append(score(uint8, *sources))
            matched = target > 0 and abs(actual - target) <= TOLERANCE * target
            dose_rows.append((scene, arm, target, actual, scale, matched if arm != "e2" else None, support,
                              fallback.get(arm), effective_t, full_dose_rms))
            if args.smoke and not cv2.imwrite(str(work / arm / f"{scene}.png"), uint8):
                raise OSError(f"Cannot write preview for {scene} / {arm}")
        print(f"{scene}: supported {support:.1%}, effective t {effective_t:.6f}, OT output RMS {target:.6f}", flush=True)
    write_csv(work / "doses.csv", ("image", "arm", "target_rms", "actual_rms", "base_delta_scale", "matched",
                                   "supported_fraction", "mean_fallback_fraction", "effective_t", "full_dose_rms"), dose_rows)
    contrasts = [("e2", arm) for arm in all_arms[1:]]
    summary = summarize(work, ids, results, contrasts + [("affine_moments", CANDIDATE)],
                        diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    write_json(work / "registry_metrics.json", summary)
    # Compare mechanisms only on scenes where every control reaches the output dose.
    rejected = {row[0] for row in dose_rows if row[1] in arms and row[5] is False}
    matched_indices = [i for i, scene in enumerate(ids) if scene not in rejected]
    write_json(work / "matched_coverage.json", dict(scene_ids=[ids[i] for i in matched_indices], excluded=sorted(rejected)))
    if matched_indices:
        matched = work / "matched"
        for arm in arms:
            (matched / arm).mkdir(parents=True)
        summarize(matched, [ids[i] for i in matched_indices],
                  {arm: [results[arm][i] for i in matched_indices] for arm in arms},
                  [("e2", arm) for arm in arms[1:]] + [(arm, CANDIDATE) for arm in arms[2:]],
                  diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    publish(directory, work, record, SOURCES, ids)
    if not args.smoke:
        register(directory, read_json(directory / "run_metadata.json"))
    print(directory, flush=True)


if __name__ == "__main__":
    main()
