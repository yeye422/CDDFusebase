"""Compare two fixed-position readouts at annotated QXS boundaries on frozen E2."""

import argparse
import csv
import os
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from diagnose_e2_boundary_supervision import BoundaryProbe
from diagnose_e2_primitive_dose import reflect_profile
from diagnose_e2_primitive_render import boundary, pixel_grid
from e2_dcr_v32_calibration import load_parent
from e2_drpr_evaluation import E2, get_model
from e2_frozen_mechanism_inputs import cached_report, inputs, publish
from run_dcfd_frozen import device_identity, quantize
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_weight_pilot import PAIR_FIELDS
from run_e2_iccr_screen import score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE


LABEL_DIR = Path("test_result/e2_contour_evidence_v1/holdout_labels")
LABELS = LABEL_DIR / "source_labels.csv"
VISIBILITY = LABEL_DIR / "e2_visibility.csv"
CASES = ("546-A", "4880-B", "10095-B")
DOSES_GL = (.245, .50)
DOSE_TOLERANCE_GL = .006
PEAK_LIMIT_GL, GUARD_RMS_GL, FAR_RMS_GL = 12., .10, .10
FEATURE_RMS_FRACTION, OFFSET_LIMIT = .20, 2
ARMS = ("e2", "source_profile", "decoder_adjoint")
SOURCES = (Path(__file__).name, "diagnose_e2_boundary_supervision.py", "diagnose_e2_primitive_render.py",
           "diagnose_e2_primitive_dose.py", "e2_frozen_mechanism_inputs.py", "direct_fusion.py", "net.py", "lwpd.py",
           "run_dcfd_frozen.py", "run_e2_iccr_screen.py", "run_e2_aspr_pilot.py", "utils/dataset_os.py",
           "utils/Evaluator.py", "utils/reference_metrics.py", "utils/fusion_metrics.py", LABELS.as_posix(),
           VISIBILITY.as_posix())


def labelled_cases():
    def load(path, field):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return {f"{row['scene']}-{row['id']}": row[field] if field else row for row in csv.DictReader(stream)}

    labels, visibility = load(LABELS, None), load(VISIBILITY, "e2_visibility")
    if any(labels[case]["label"] != "connected" or visibility[case] != "missing" for case in CASES):
        raise ValueError("Expected the recorded connected, missing boundaries")
    return labels


def masked_rms(change_gl, mask):
    return float(change_gl[mask].square().mean().sqrt()) if mask.any() else 0.


def longest_run(mask):
    run = best = 0
    for keep in mask.tolist():
        run = run + 1 if keep else 0
        best = max(best, run)
    return best


def contour_readout(image, probe, source_gl):
    offsets = torch.arange(-6, 7, device=image.device, dtype=image.dtype)
    positions = probe.center[None] + offsets[:, None, None] * probe.normal
    positive = 2 * (positions + .5 * probe.normal) / probe.scale - 1
    negative = 2 * (positions - .5 * probe.normal) / probe.scale - 1
    gradient = 255 * (F.grid_sample(image, positive[None], align_corners=True)
                      - F.grid_sample(image, negative[None], align_corners=True))[0, 0]
    peaks = offsets[gradient.abs().argmax(dim=0)]
    peak_sign = gradient.gather(0, gradient.abs().argmax(dim=0, keepdim=True))[0].sign()
    target_sign = source_gl.sign()
    signed = 255 * target_sign * probe.contrast(image)
    qualified = source_gl.abs() >= 3
    hit = qualified & (signed >= (.5 * source_gl.abs()).clamp_min(3)) & (peaks.abs() <= OFFSET_LIMIT)
    hit &= peak_sign == target_sign
    return dict(points_qualified=int(qualified.sum()), signed_gl_mean=float(signed[qualified].mean()) if qualified.any() else None,
                points_passing=int(hit.sum()), longest_run=longest_run(hit), median_abs_peak_offset_px=float(peaks.abs().median())), (
                    source_gl.tolist(), signed.tolist(), peaks.tolist(), hit.tolist())


def calibrate(render, baseline, max_scale, guard, far, doses):
    """Compare achieved doses while rejecting observed peak and protection overshoots."""
    def sample(scale):
        with torch.no_grad():
            image = render(scale)
            change = 255 * (image - baseline)
            rms = float(change.square().mean().sqrt())
            peak = float(change.abs().max())
            guard_rms, far_rms = masked_rms(change, guard), masked_rms(change, far)
            return image, dict(scale=scale, rms_gl=rms, peak_gl=peak, guard_rms_gl=guard_rms, far_rms_gl=far_rms,
                               admissible=peak <= PEAK_LIMIT_GL and guard_rms <= GUARD_RMS_GL and far_rms <= FAR_RMS_GL)

    sampled = [sample(max_scale * fraction) for fraction in (0., .125, .25, .5, .75, 1.)]
    results = {}
    for dose in doses:
        for index in range(1, len(sampled)):
            lower, upper = (sampled[index - 1][1], sampled[index][1])
            if lower["rms_gl"] <= dose <= upper["rms_gl"]:
                low, high = lower["scale"], upper["scale"]
                for _ in range(10):
                    image, stat = sample((low + high) / 2)
                    if abs(stat["rms_gl"] - dose) <= DOSE_TOLERANCE_GL and stat["admissible"]:
                        sampled.append((image, stat))
                        break
                    if stat["rms_gl"] < dose:
                        low = stat["scale"]
                    else:
                        high = stat["scale"]
                break
        allowed = [entry for entry in sampled if entry[1]["admissible"]]
        # Prefer a matched image. Below-budget images are diagnostic only.
        matched = [entry for entry in allowed if abs(entry[1]["rms_gl"] - dose) <= DOSE_TOLERANCE_GL]
        if matched:
            image, stat = min(matched, key=lambda entry: abs(entry[1]["rms_gl"] - dose))
        else:
            image, stat = max((entry for entry in allowed if entry[1]["rms_gl"] < dose),
                              key=lambda entry: entry[1]["rms_gl"])
        results[dose] = (image, dict(stat, matched=bool(matched), max_admissible_rms_gl=max(row["rms_gl"] for _, row in allowed)))
    return results


def trial(model, pair, case, labels, device):
    optical, sar, valid, opt8, sar8 = inputs(pair, device)
    label = labels[case]
    with torch.no_grad():
        encoded, _ = model.prepare_fusion_inputs(model.encode_pair(optical, sar), sar)
        base, detail = model.fuse_features(*encoded)
        baseline = model.reconstruct(optical, base, detail)
        np.testing.assert_array_equal(quantize(baseline), quantize(model(optical, sar)))
    probe = BoundaryProbe(optical, label)
    source_gl = 255 * probe.contrast(optical)
    segment = np.array([[float(label["x1"]), float(label["y1"])], [float(label["x2"]), float(label["y2"])]], dtype=np.float32)
    grid = pixel_grid(opt8.shape)
    _, footprint, across = boundary(grid, *torch.as_tensor(segment), contrast=1.)
    profile = reflect_profile(opt8, across.numpy(), segment, False)
    if profile is None or int((source_gl.abs() >= 3).sum()) < 6:
        raise ValueError(f"Insufficient optical source evidence at {case}")
    gate = footprint.to(device)[None, None] * valid
    guard = torch.zeros_like(valid)
    for key, nearby in labels.items():
        if key != case and nearby["scene"] == label["scene"]:
            neighbour = BoundaryProbe(optical, nearby)
            guard |= ((neighbour.taper > 0) & (neighbour.across.abs() <= 6))[None, None]
    gate = gate.masked_fill(guard, 0.)
    support = gate > 0
    far = ~F.max_pool2d(support.float(), 3, stride=1, padding=1).bool()
    witness = torch.as_tensor(profile, device=device)[None, None] * gate / 255
    if not support.any() or not torch.any(witness):
        raise ValueError(f"No editable annotated footprint at {case}")

    # First-order pullback of the same signed image profile through the frozen
    # Decoder. The edit lives in fused Detail and does not retrain any weights.
    probe_detail = detail.detach().requires_grad_(True)
    model_output = model.reconstruct(optical, base, probe_detail)
    direction, = torch.autograd.grad((model_output * witness).sum(), probe_detail)
    direction = direction.detach() * gate
    active = support.expand_as(detail)
    direction *= (FEATURE_RMS_FRACTION * detail[active].square().mean().sqrt()
                  / direction[active].square().mean().sqrt().clamp_min(1e-12))

    def direct(scale):
        return (baseline + (scale * witness).clamp(-PEAK_LIMIT_GL / 255, PEAK_LIMIT_GL / 255)).clamp(0, 1)

    def decoder(scale):
        return model.reconstruct(optical, base, detail + scale * direction)

    estimates = {"source_profile": calibrate(direct, baseline, 16., guard, far, DOSES_GL),
                 "decoder_adjoint": calibrate(decoder, baseline, 1., guard, far, DOSES_GL)}
    return baseline, estimates, probe, source_gl, opt8, sar8


def register(output, record, counts):
    group = "QXS-E2-ANNOTATED-READOUT-V1-" + sha256(output.as_posix().encode()).hexdigest()[:12]
    entries = [dict(id=group, comparable_group=group, method="Annotated fixed-position readout and protection audit",
                    dataset="QXS-SAROPT", split="val", offset=0, sample_count=len(record["scene_ids"]),
                    selected_scene_ids=record["scene_ids"], task="diagnostic", status="diagnostic_fixed_subset",
                    metric_profile="e2_annotated_fixed_position_readout_v1", output_policy="fp32_readout_and_uint8_scores",
                    checkpoint=record["checkpoint"], checkpoint_sha256=record["checkpoint_sha256"],
                    split_manifest=record["split_manifest"], split_manifest_sha256=record["split_manifest_sha256"],
                    metadata_path=(output / "run_metadata.json").as_posix(), result_dir=output.as_posix(),
                    raw_metrics=(output / "comparison.csv").as_posix(), metrics={})]
    for dose, ids in counts.items():
        if not ids:
            continue
        folder = output / f"rms_gl_{dose}"
        summary = folder / "registry_metrics.json"
        tag = f"{group}-{dose}"
        entries.extend(dict(id=f"{tag}-{arm}", comparable_group=tag, method=arm, dataset="QXS-SAROPT", split="val", offset=0,
                            sample_count=len(ids), selected_scene_ids=ids, task="diagnostic", status="diagnostic_fixed_subset",
                            metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8", checkpoint=record["checkpoint"],
                            checkpoint_sha256=record["checkpoint_sha256"], split_manifest=record["split_manifest"],
                            split_manifest_sha256=record["split_manifest_sha256"], metadata_path=(output / "run_metadata.json").as_posix(),
                            result_dir=(folder / arm).as_posix(), raw_metrics=(folder / arm / "metrics.csv").as_posix(), metrics=metrics,
                            metric_source=dict(type="json_paths", path=summary.as_posix(), paths={metric: [arm, metric] for metric in metrics}))
                       for arm, metrics in read_json(summary).items())
    register_many_safely(entries)


def run(args):
    if args.output_root.is_absolute() or not args.output_root.is_relative_to(Path("test_result")) or ".." in args.output_root.parts:
        raise ValueError("--output-root must be inside test_result")
    device = cuda_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    labels = labelled_cases()
    cases = (args.case,) if args.case else CASES
    ids = [labels[case]["scene"] for case in cases]
    lookup = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
    if not set(ids).issubset(lookup):
        raise ValueError("Expected annotated cases on the original QXS validation split")
    _, checkpoint = load_parent()
    output = args.output_root / (f"scene{args.case}" if args.case else "annotated_val3")
    protocol = dict(checkpoint, split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
                    cases=list(cases), inference_precision="fp32_no_tf32", device=device_identity(device), metric_profile=DEFAULT_PROFILE,
                    training_updates=0, doses_gl=list(DOSES_GL), peak_limit_gl=PEAK_LIMIT_GL, guard_rms_limit_gl=GUARD_RMS_GL,
                    far_rms_limit_gl=FAR_RMS_GL, feature_rms_fraction=FEATURE_RMS_FRACTION)
    if not cached_report(output, protocol):
        model = get_model(E2, checkpoint["checkpoint"], device)
        work = pending(output)
        rows, points = [], []
        counts = {str(dose): [] for dose in DOSES_GL}
        all_scores = {dose: {arm: [] for arm in ARMS} for dose in DOSES_GL}
        metrics = ("points_qualified", "signed_gl_mean", "points_passing", "longest_run", "median_abs_peak_offset_px")
        for case in cases:
            scene = labels[case]["scene"]
            baseline, estimates, probe, source_gl, opt8, sar8 = trial(model, lookup[scene], case, labels, device)
            for dose in DOSES_GL:
                images = {"e2": (baseline, dict(scale=0., rms_gl=0., peak_gl=0., guard_rms_gl=0., far_rms_gl=0.,
                                                admissible=True, matched=None, max_admissible_rms_gl=0.))}
                images.update({arm: value[dose] for arm, value in estimates.items()})
                both_matched = all(stat["matched"] for arm, (_, stat) in images.items() if arm != "e2")
                if both_matched:
                    counts[str(dose)].append(scene)
                for arm, (image, stat) in images.items():
                    local, raw = contour_readout(image, probe, source_gl)
                    uint8 = quantize(image)
                    scores, sides, _ = score(uint8, opt8, sar8)
                    if both_matched:
                        all_scores[dose][arm].append((scores, sides, ()))
                    diagnostic = dict(zip(PAIR_FIELDS, sides))
                    rows.append((case, dose, arm, both_matched, *stat.values(), *(local[key] for key in metrics),
                                 *(diagnostic[key] for key in ("MI_O", "MI_S", "VIF_O", "VIF_S"))))
                    points.extend((case, dose, arm, point, *values) for point, values in enumerate(zip(*raw), 1))
                    if args.case and not cv2.imwrite(str(work / f"{dose}_{arm}.png"), uint8):
                        raise OSError(f"Cannot write {arm} preview")
            print(f"{case}: jointly matched at {[dose for dose in DOSES_GL if scene in counts[str(dose)]]}", flush=True)
        write_csv(work / "comparison.csv", ("case", "target_rms_gl", "arm", "jointly_matched", "scale", "rms_gl", "peak_gl",
                  "guard_rms_gl", "far_rms_gl", "admissible", "matched", "max_admissible_rms_gl", *metrics,
                  "MI_O", "MI_S", "VIF_O", "VIF_S"), rows)
        write_csv(work / "point_readout.csv", ("case", "target_rms_gl", "arm", "point", "optical_contrast_gl",
                                               "signed_contrast_gl", "peak_offset_px", "passes"), points)
        write_json(work / "matched_coverage.json", counts)
        for dose, scores in all_scores.items():
            cohort = counts[str(dose)]
            if not cohort:
                continue
            folder = work / f"rms_gl_{dose}"
            for arm in ARMS:
                (folder / arm).mkdir(parents=True)
            metrics = summarize(folder, cohort, scores, [("e2", arm) for arm in ARMS[1:]] + [("source_profile", "decoder_adjoint")],
                                diagnostic_fields=(), source_metrics=PAIR_FIELDS)
            write_json(folder / "registry_metrics.json", metrics)
        publish(output, work, protocol, SOURCES, ids)
    if not args.case:
        register(output, read_json(output / "run_metadata.json"), read_json(output / "matched_coverage.json"))
    print(output, flush=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--case", choices=CASES, help="Run a single annotated CUDA case")
    parser.add_argument("--output-root", type=Path, required=True)
    run(parser.parse_args())
