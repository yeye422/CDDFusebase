"""Frozen LWPD-E2 probes for Base quantile shape, Detail descriptors and masking."""

import argparse
import os
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from e2_cp_prs_probe import common_support, interior, predict
from e2_dcr_v32_calibration import load_parent
from e2_drpr_evaluation import E2, get_model
from e2_frozen_mechanism_inputs import VAL32, cached_report, inputs, publish
from lwpd import DirectionalPhaseSymmetry
from run_dcfd_frozen import device_identity, quantize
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


WINDOW, STRIDE = 16, 8
ENERGY_WINDOW, MASK_TILE, MASK_MARGIN = 5, 32, 4
WAVELENGTH = 4.
SHAPE_DOSE, OUTPUT_BUDGET = .35, .01
PHASE_BUDGET, PHASE_GAIN = .005, .25
RIDGE_ABSOLUTE = 1e-6
SOURCES = (Path(__file__).name, "run_e2_quantile_probe.py", "e2_cp_prs_probe.py", "direct_fusion.py", "net.py",
           "lwpd.py", "e2_frozen_mechanism_inputs.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py",
           "run_dcfd_frozen.py", "run_e2_aspr_pilot.py", "utils/dataset_os.py", "utils/Evaluator.py",
           "utils/fusion_metrics.py", "utils/reference_metrics.py")


def shape_base_delta(anchor, donor, valid, fraction):
    """Preserve mean and std in each accepted patch before overlap-add."""
    height, width = anchor.shape[-2:]
    padding = (0, (-(width - WINDOW)) % STRIDE, 0, (-(height - WINDOW)) % STRIDE)
    canvas = (height + padding[3], width + padding[1])

    def patches(x):
        return F.unfold(F.pad(x, padding), WINDOW, stride=STRIDE).reshape(x.shape[1], WINDOW ** 2, -1)

    allowed = patches(valid.float()).eq(1).all(1, keepdim=True)
    hann = torch.hann_window(WINDOW + 2, periodic=False, device=anchor.device)[1:-1]
    weight = (hann[:, None] * hann).reshape(1, -1, 1) * allowed
    denominator = F.fold(weight, canvas, WINDOW, stride=STRIDE)
    planes = []
    used = torch.zeros((), device=anchor.device)
    for begin in range(0, anchor.shape[1], 8):
        x, y = (patches(tensor[:, begin:begin + 8]) for tensor in (anchor, donor))
        sx, order = x.sort(dim=1, stable=True)
        sy = y.sort(dim=1).values
        x_std, y_std = (z.std(1, correction=0, keepdim=True) for z in (sx, sy))
        eligible = (x_std > 1e-5) & (y_std > 1e-5) & allowed
        donor_shape = (sy - sy.mean(1, keepdim=True)) / y_std.clamp_min(1e-5)
        x_mean = sx.mean(1, keepdim=True)
        mixed = sx.lerp(x_mean + x_std * donor_shape, fraction)
        # Collapse equal anchor values before restoring the original moments.
        new_value = F.pad(sx[:, 1:] != sx[:, :-1], (0, 0, 1, 0), value=True)
        groups = new_value.cumsum(1) - 1
        counts = torch.zeros_like(sx).scatter_add_(1, groups, torch.ones_like(sx))
        tie_average = torch.zeros_like(sx).scatter_add_(1, groups, mixed) / counts.clamp_min(1)
        by_rank = tie_average.gather(1, groups)
        centered = by_rank - by_rank.mean(1, keepdim=True)
        mapped = x_mean + centered * x_std / centered.std(1, correction=0, keepdim=True).clamp_min(1e-12)
        values = torch.where(eligible, torch.zeros_like(x).scatter_(1, order, mapped) - x, 0.)
        plane = F.fold((values * weight).flatten(0, 1)[None], canvas, WINDOW, stride=STRIDE)
        planes.append((plane / denominator.clamp_min(1e-12))[..., :height, :width])
        used += eligible.sum()
    total = max(allowed.sum().item() * anchor.shape[1], 1)
    return torch.cat(planes, 1), used.item() / total


def representations(detail, filter_bank):
    pad = filter_bank.reflect_padding
    padded = F.pad(detail, (pad,) * 4, mode="reflect")
    radial, rx, ry = filter_bank._filters(*padded.shape[-2:], detail.device, detail.dtype)
    rx, ry = rx.clone(), ry.clone()
    # For an even discrete grid, the odd multiplier must be zero on its own Nyquist axis.
    if padded.shape[-1] % 2 == 0:
        rx[:, padded.shape[-1] // 2] = 0
    if padded.shape[-2] % 2 == 0:
        ry[padded.shape[-2] // 2] = 0
    spectrum = torch.fft.fft2(padded) * radial[0]
    even, odd_x, odd_y = (torch.fft.ifft2(z).real[..., pad:-pad, pad:-pad]
                          for z in (spectrum, spectrum * rx, spectrum * ry))
    magnitude = (even.square() + odd_x.square() + odd_y.square()).sqrt()
    rms = F.avg_pool2d(even.square(), ENERGY_WINDOW, stride=1, padding=ENERGY_WINDOW // 2).sqrt()
    return {"signed_band": even, "abs_band": even.abs(), "local_rms": rms, "riesz_envelope": magnitude}


def standardize(tensor, valid):
    values = tensor[..., valid[0, 0]]
    mean = values.mean(-1, keepdim=True).unsqueeze(-1)
    std = values.std(-1, correction=0, keepdim=True).unsqueeze(-1)
    return (tensor - mean) / std.clamp_min(1e-6)


def phase_features(optical, sar_donors, valid):
    filters = DirectionalPhaseSymmetry(wavelengths=(WAVELENGTH,))
    targets = representations(optical, filters)
    donors = {}
    paired = representations(sar_donors["paired"][0], filters)
    for condition, (detail, shifted_donor) in sar_donors.items():
        if shifted_donor:
            donors[condition] = {name: shifted(value, valid)[0] for name, value in paired.items()}
        else:
            donors[condition] = paired if condition == "paired" else representations(detail, filters)
    return targets, donors


def phase_rows(scene, optical, sar_donors, valid, image):
    target = standardize(optical["riesz_envelope"], valid)
    support = common_support(valid)
    grad = F.pad(image[..., 1:] - image[..., :-1], (0, 1, 0, 0)).square()
    grad += F.pad(image[..., 1:, :] - image[..., :-1, :], (0, 0, 0, 1)).square()
    grad = interior(grad[0, 0], 4)
    edge = grad > torch.quantile(grad[support], .75)
    regions = {"all": support, "optical_edge": support & edge}
    truth = interior(target[0], 4)
    local_mean = interior((F.avg_pool2d(target, 5, stride=1, padding=2)[0] * 25 - target[0]) / 24, 4)
    for name, region in regions.items():
        if region.sum() >= 2:
            y = truth[:, region]
            sst = (y - y.mean(-1, keepdim=True)).square().sum()
            q = 1 - (y - local_mean[:, region]).square().sum() / sst.clamp_min(1e-12)
            yield scene, "no_donor", "leave_center_out_mean", name, region.sum().item(), None, q.item()
    for condition, variants in sar_donors.items():
        for descriptor, feature in variants.items():
            feature = standardize(feature, valid)
            fitted = predict(feature, target, "R3_ridge", RIDGE_ABSOLUTE, diagnostics=False).loo
            for name, region in regions.items():
                if region.sum() < 2:
                    continue
                y, x = truth[:, region], interior(feature[0], 4)[:, region]
                yc, xc = y - y.mean(-1, keepdim=True), x - x.mean(-1, keepdim=True)
                sst = yc.square().sum()
                denom = (xc.square().sum() * sst).sqrt()
                corr = (xc * yc).sum() / denom.clamp_min(1e-12)
                q = 1 - (y - fitted[:, region]).square().sum() / sst.clamp_min(1e-12)
                yield scene, condition, descriptor, name, region.sum().item(), corr.item(), q.item()


def masking_rows(scene, optical, model, base, optical_detail, sar_detail, valid, baseline):
    height, width = valid.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=valid.device),
                          torch.arange(width, device=valid.device), indexing="ij")
    parity = ((x // MASK_TILE + y // MASK_TILE) % 2).bool()[None, None]
    core = valid.clone()
    for coord in (x, y):
        local = coord % MASK_TILE
        core &= (local >= MASK_MARGIN) & (local < MASK_TILE - MASK_MARGIN)
    keep = []
    for detail in (optical_detail, sar_detail):
        mean = detail[..., valid[0, 0]].mean(-1)[..., None, None]
        keep.append((detail, mean))

    def reconstruct(mask_o, mask_s, scale_o=1., scale_s=1.):
        o = torch.where(mask_o & valid, keep[0][0].lerp(keep[0][1], scale_o), keep[0][0])
        s = torch.where(mask_s & valid, keep[1][0].lerp(keep[1][1], scale_s), keep[1][0])
        image = model.reconstruct(optical, base, model.detail_fusion(o, s, base))
        return image - baseline, o - optical_detail, s - sar_detail

    def row(name, region, delta, do, ds):
        region = region & core
        return (scene, name, region.sum().item(), delta[region].square().mean().sqrt().item(),
                do[..., region[0, 0]].square().mean().sqrt().item(), ds[..., region[0, 0]].square().mean().sqrt().item())

    never = torch.zeros_like(parity)
    for index, half in enumerate((parity, ~parity)):
        used = (half & core)[0, 0]
        strengths = [(full - mean)[..., used].square().mean().sqrt().item() for full, mean in keep]
        common = min(strengths)
        if common > 0:
            yield row(f"equal_input_optical_tiles_{index}", half,
                      *reconstruct(half, never, scale_o=common / strengths[0]))
            yield row(f"equal_input_sar_tiles_{index}", half,
                      *reconstruct(never, half, scale_s=common / strengths[1]))
        for name, mask_o, mask_s in (("remove_optical", half, never), ("remove_sar", never, half),
                                    ("remove_both", half, half)):
            yield row(f"{name}_tiles_{index}", half, *reconstruct(mask_o, mask_s))
        mixed = reconstruct(half, ~half)
        yield row(f"complementary_optical_tiles_{index}", half, *mixed)
        yield row(f"complementary_sar_tiles_{1 - index}", ~half, *mixed)


def phase_outputs(model, optical, base, detail, baseline, optical_features, donors, valid):
    # Agreement only changes the magnitude of the existing signed Detail tensor.
    def strength(feature):
        value = feature.square().mean(dim=1, keepdim=True).sqrt()
        return value / value[valid].mean().clamp_min(1e-6)

    def decode(delta):
        return model.reconstruct(optical, base, detail + delta)

    variants = [("paired_riesz", "riesz_envelope", "paired"), ("paired_rms", "local_rms", "paired"),
                ("shifted_riesz", "riesz_envelope", "shifted")]
    if "cross_scene" in donors:
        variants.append(("cross_scene_riesz", "riesz_envelope", "cross_scene"))
    for name, descriptor, condition in variants:
        combined = torch.minimum(strength(optical_features[descriptor]), strength(donors[condition][descriptor]))
        gain = torch.where(valid, (combined - combined[valid].mean()).clamp(-1, 1), 0.)
        delta = PHASE_GAIN * gain * detail
        image, scale, actual = match_dose(decode, delta, baseline, PHASE_BUDGET)
        yield name, image, scale, actual


def check_operators(device):
    # With one complete patch, its recovered moments are visible directly.
    x = torch.linspace(-1, 1, WINDOW ** 2, device=device).reshape(1, 1, WINDOW, WINDOW)
    y = x.exp()
    valid = torch.ones_like(x, dtype=torch.bool)
    delta, _ = shape_base_delta(x, y, valid, SHAPE_DOSE)
    same_shape, _ = shape_base_delta(x, 3 * y + .1, valid, SHAPE_DOSE)
    torch.testing.assert_close(delta, same_shape, atol=1e-6, rtol=0)
    torch.testing.assert_close(torch.stack(((x + delta).mean(), (x + delta).std())), torch.stack((x.mean(), x.std())))
    z = x.repeat(1, 1, 4, 4)
    filters = DirectionalPhaseSymmetry(wavelengths=(WAVELENGTH,))
    envelope = representations(z, filters)["riesz_envelope"]
    torch.testing.assert_close(envelope, representations(-z, filters)["riesz_envelope"], atol=1e-7, rtol=0)


@torch.inference_mode()
def evaluate(model, lookup, ids, donor_ids, device, work):
    shape_doses, phase, masks, phase_doses = [], [], [], []
    scores, phase_scores = defaultdict(list), defaultdict(list)
    for scene in ids:
        optical, sar, valid, opt8, sar8 = inputs(lookup[scene], device)
        encoded, _ = model.prepare_fusion_inputs(model.encode_pair(optical, sar), sar)
        _, od, sb, sd = encoded
        base, detail = model.fuse_features(*encoded)
        baseline = model(optical, sar)
        np.testing.assert_array_equal(quantize(model.reconstruct(optical, base, detail)), quantize(baseline))
        shifted_base, shifted_valid = shifted(sb, valid)
        shared = valid & shifted_valid
        base_donors = {"paired_shape": sb, "shifted_shape": shifted_base}
        detail_donors = {"paired": (sd, False), "shifted": (sd, True)}
        if scene in donor_ids:
            o2, s2, valid2, *_ = inputs(lookup[donor_ids[scene]], device)
            donor, _ = model.prepare_fusion_inputs(model.encode_pair(o2, s2), s2)
            shared &= valid2
            base_donors["cross_scene_shape"] = donor[2]
            detail_donors["cross_scene"] = (donor[3], False)

        def decode(delta):
            return model.reconstruct(optical, base + delta, detail)

        def base_at(donor, fraction):
            delta, eligible = shape_base_delta(base, donor, shared, fraction)
            image = decode(delta)
            return image, output_rms(image, baseline), eligible

        scores["e2"].append(score(quantize(baseline), opt8, sar8))
        donor = base_donors["paired_shape"]
        image, target, eligible = base_at(donor, SHAPE_DOSE)
        fraction = SHAPE_DOSE
        if target > OUTPUT_BUDGET * 1.02:
            low, high = 0., SHAPE_DOSE
            for _ in range(12):
                fraction = (low + high) / 2
                image, target, eligible = base_at(donor, fraction)
                if abs(target - OUTPUT_BUDGET) <= .02 * OUTPUT_BUDGET:
                    break
                if target < OUTPUT_BUDGET:
                    low = fraction
                else:
                    high = fraction
        scores["paired_shape"].append(score(quantize(image), opt8, sar8))
        shape_doses.append((scene, "paired_shape", target, target, fraction, eligible, target > 0))
        for arm, donor in base_donors.items():
            if arm == "paired_shape":
                continue
            # Recompute the moment-preserving patch operator at each dose.
            low, high = 0., min(2 * SHAPE_DOSE, 1.)
            best = (baseline, 0., 0., 0.)
            for step in range(13):
                fraction = high if step == 0 else (low + high) / 2
                image, actual, eligible = base_at(donor, fraction)
                if abs(actual - target) < abs(best[1] - target):
                    best = image, actual, fraction, eligible
                if abs(actual - target) <= .02 * target or (step == 0 and actual < target):
                    break
                if actual < target:
                    low = fraction
                else:
                    high = fraction
            image, actual, fraction, eligible = best
            scores[arm].append(score(quantize(image), opt8, sar8))
            shape_doses.append((scene, arm, target, actual, fraction, eligible, target > 0 and abs(actual - target) <= .02 * target))
        optical_features, donor_features = phase_features(od, detail_donors, shared)
        phase.extend(phase_rows(scene, optical_features, donor_features, shared, optical))
        phase_scores["e2"].append(scores["e2"][-1])
        for name, image, scale, actual in phase_outputs(model, optical, base, detail, baseline, optical_features, donor_features, shared):
            phase_scores[name].append(score(quantize(image), opt8, sar8))
            phase_doses.append((scene, name, PHASE_BUDGET, actual, scale, abs(actual - PHASE_BUDGET) <= .02 * PHASE_BUDGET))
        masks.extend(masking_rows(scene, optical, model, base, od, sd, valid, baseline))
        print(f"{scene}: matched shape target RMS {target:.6f}; descriptors and masking complete", flush=True)
    write_csv(work / "shape_doses.csv", ("image", "arm", "target_rms", "actual_rms", "t", "eligible_fraction", "matched"), shape_doses)
    write_csv(work / "phase_prediction.csv", ("image", "condition", "predictor", "region", "pixels", "pearson", "q_center_loo"), phase)
    write_csv(work / "phase_doses.csv", ("image", "arm", "target_rms", "actual_rms", "scale", "matched"), phase_doses)
    write_csv(work / "mask_response.csv", ("image", "arm", "pixels", "output_rms", "optical_detail_rms", "sar_detail_rms"), masks)
    excluded = {row[0] for row in shape_doses if not row[-1]}
    kept = [i for i, scene in enumerate(ids) if scene not in excluded]
    write_json(work / "shape_matching.json", dict(kept=[ids[i] for i in kept], excluded=sorted(excluded)))
    contrasts = [("e2", arm) for arm in scores if arm != "e2"]
    contrasts += [(arm, "paired_shape") for arm in scores if arm not in ("e2", "paired_shape")]
    for arm in scores:
        (work / arm).mkdir()
    write_json(work / "registry_metrics.json", summarize(work, ids, scores, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS))
    if kept:
        matched = work / "matched_shape"
        for arm in scores:
            (matched / arm).mkdir(parents=True)
        summarize(matched, [ids[i] for i in kept], {arm: [rows[i] for i in kept] for arm, rows in scores.items()},
                  contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    phase_folder = work / "phase_output"
    for arm in phase_scores:
        (phase_folder / arm).mkdir(parents=True)
    phase_contrasts = [("e2", arm) for arm in phase_scores if arm != "e2"]
    phase_contrasts += [(arm, "paired_riesz") for arm in phase_scores if arm not in ("e2", "paired_riesz")]
    phase_failed = {row[0] for row in phase_doses if not row[-1]}
    phase_kept = [i for i, scene in enumerate(ids) if scene not in phase_failed]
    write_json(work / "phase_matching.json", dict(kept=[ids[i] for i in phase_kept], excluded=sorted(phase_failed)))
    phase_summary = summarize(phase_folder, ids, phase_scores, phase_contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    write_json(phase_folder / "registry_metrics.json", phase_summary)
    if phase_kept:
        matched = phase_folder / "matched"
        for arm in phase_scores:
            (matched / arm).mkdir(parents=True)
        summarize(matched, [ids[i] for i in phase_kept],
                  {arm: [rows[i] for i in phase_kept] for arm, rows in phase_scores.items()}, phase_contrasts,
                  diagnostic_fields=(), source_metrics=PAIR_FIELDS)


def register(directory, record):
    name = "QXS-E2-ALTERNATIVE-PROBES-V1-" + sha256(directory.as_posix().encode()).hexdigest()[:12]
    ids = record["scene_ids"]
    common = dict(dataset="QXS-SAROPT", split="val", offset=0, task="diagnostic", status="diagnostic_fixed_subset",
                  sample_count=len(ids), selected_scene_ids=ids, split_manifest=record["split_manifest"],
                  split_manifest_sha256=record["split_manifest_sha256"], checkpoint=record["checkpoint"],
                  checkpoint_sha256=record["checkpoint_sha256"], metadata_path=(directory / "run_metadata.json").as_posix())
    entries = []
    for label, folder in (("shape", directory), ("phase_output", directory / "phase_output")):
        summary = folder / "registry_metrics.json"
        entries.extend(dict(common, id=f"{name}-{label}-{arm}", comparable_group=f"{name}-{label}", method=arm,
                            metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8", result_dir=(folder / arm).as_posix(),
                            raw_metrics=(folder / arm / "metrics.csv").as_posix(), metrics=metrics,
                            metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [arm, key] for key in metrics}))
                       for arm, metrics in read_json(summary).items())
    for label, filename in (("phase", "phase_prediction.csv"), ("mask", "mask_response.csv")):
        key = f"{name}-{label}"
        entries.append(dict(common, id=key, comparable_group=key, method=label, metric_profile=f"e2_{label}_diagnostic_v1",
                            output_policy="fp32_feature_diagnostic", result_dir=directory.as_posix(),
                            raw_metrics=(directory / filename).as_posix(), metrics={}))
    register_many_safely(entries)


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
    lookup = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    if len(ids) != 32 or not set(ids).issubset(lookup):
        raise ValueError("Expected the locked historical val32")
    _, checkpoint = load_parent()
    donor_ids = dict(zip(ids, ids[1:] + ids[:1])) if not args.smoke else {}
    ids = ids[:1] if args.smoke else ids
    directory = args.output_root / ("smoke_val1" if args.smoke else "val32")
    record = dict(checkpoint, split_manifest=VAL32.as_posix(), split_manifest_sha256=sha256_file(VAL32),
                  parent_manifest=MANIFEST.as_posix(), parent_manifest_sha256=sha256_file(MANIFEST),
                  metric_profile=DEFAULT_PROFILE, device=device_identity(device), inference_precision="fp32_no_tf32",
                  training_updates=0, donor_ids=donor_ids, shape_max_paired_t=SHAPE_DOSE, output_rms_budget=OUTPUT_BUDGET,
                  phase_output_budget=PHASE_BUDGET, phase_base_gain=PHASE_GAIN, log_gabor_wavelength=WAVELENGTH,
                  energy_window=ENERGY_WINDOW, mask_tile=MASK_TILE, mask_margin=MASK_MARGIN)
    if not cached_report(directory, record):
        if args.smoke:
            check_operators(device)
        work = pending(directory)
        model = get_model(E2, checkpoint["checkpoint"], device)
        evaluate(model, lookup, ids, donor_ids, device, work)
        publish(directory, work, record, SOURCES, ids)
    if not args.smoke:
        register(directory, read_json(directory / "run_metadata.json"))
    print(directory, flush=True)


if __name__ == "__main__":
    main()
