"""Screen locally aggregated gradient fidelity and optionally train one matched candidate."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import diagnose_e2_v2h_supervision as probe
import run_e2_gradient_tolerance as shared
import run_e2_mcrl_pilot as v1
import run_e2_mcrl_v2_pilot as v2
from e2_drpr_evaluation import get_model
from e2_lagf_loss import ALPHA, WINDOW, LocalGradientFidelity, local_average, local_targets
from e2_mcrl_v2_evaluation import data
from e2_mcrl_v2_loss import MCRLV2Loss
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import METRICS, write_csv
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.fusion_metrics import FusionEvaluator


KINDS = ("LAGF-A", "LAGF-B")
OBJECTIVES = ("G0", *KINDS)
COARSE_FACTOR = 4
ABSOLUTE_TARGETS = dict(CC=.5668, MS_SSIM=.5888, SSIM=.5335, PSNR=13.9018)
SOURCES = (*shared.SOURCES, "e2_lagf_loss.py", "run_e2_lagf.py", "run_e2_gradient_weight_pilot.py", "utils/dataset_os.py")


def variants_for(norms):
    if not all(np.isfinite(value) and value > 0 for value in norms.values()):
        raise FloatingPointError("Invalid core gradient calibration")
    variants = {kind: dict(kind=kind, weight=10., alpha=0. if kind == "G0" else ALPHA, window=WINDOW)
                for kind in OBJECTIVES}
    variants.update({f"L1-match-{kind[-1]}": dict(variants["G0"], weight=10. * norms[kind] / norms["G0"])
                     for kind in KINDS})
    return variants


def calibrate(device):
    state, config, pairs, _ = v1.matched.inputs(device)
    v1.verify_protocol(state, config)
    v1.matched.trainer.set_seed(v1.matched.SEED)
    model, groups = v1.matched.make_training_model(state, device)
    model.train()
    core = tuple(p for group in groups if group["group_name"] in v1.CORE for p in group["params"])
    locked = read_json(v2.CALIBRATION)["batches"]
    count = sum(len(row["scene_ids"]) for row in locked)
    accum = config["accumulation_steps"]
    criteria = {kind: LocalGradientFidelity(kind).to(device) for kind in OBJECTIVES}
    batches, norms_sq = [], dict.fromkeys(OBJECTIVES, 0.)
    for index, batch in enumerate(v1.loader(pairs[:count], config)):
        if index % accum == 0:
            ids, hashes = [], []
            accumulated = dict.fromkeys(OBJECTIVES, 0)
        ids.extend(batch[3])
        hashes.append(hashlib.sha256(torch.stack(batch[:3]).numpy().tobytes()).hexdigest())
        optical, sar, valid = (image.to(device) for image in batch[:3])
        with torch.autocast(device.type, dtype=torch.bfloat16):
            fused = model(optical, sar)
        for kind, criterion in criteria.items():
            _, _, gradient = criterion.fusion(optical, sar, fused, valid, 10.)
            params = torch.autograd.grad(10. * gradient, core, retain_graph=kind != KINDS[-1])
            accumulated[kind] = accumulated[kind] + v1.vectors(params) / accum
        if (index + 1) % accum:
            continue
        lock = locked[index // accum]
        if ids != lock["scene_ids"] or hashes != lock["microbatch_sha256"]:
            raise ValueError("Calibration scenes or augmentations differ from V2-H")
        squared = {kind: grad.double().square().sum().item() for kind, grad in accumulated.items()}
        for kind, value in squared.items():
            norms_sq[kind] += value
        batches.append(dict(scene_ids=ids, microbatch_sha256=hashes,
                            core_gradient_norms={kind: norm ** .5 for kind, norm in squared.items()}))
    if len(batches) != len(locked):
        raise ValueError("Incomplete calibration")
    norms = {kind: value ** .5 for kind, value in norms_sq.items()}
    return dict(variants=variants_for(norms), core_gradient_norms=norms, batches=batches, core_modules=v1.CORE,
                start_checkpoint=config["parent_checkpoint"], start_checkpoint_sha256=config["parent_checkpoint_sha256"],
                train_manifest=config["split_manifest"], train_manifest_sha256=config["split_manifest_sha256"],
                calibration_lock=v2.CALIBRATION.as_posix(), calibration_lock_sha256=sha256_file(v2.CALIBRATION))


def lagf_criterion(spec):
    if spec["alpha"] != ALPHA or spec["window"] != WINDOW:
        raise ValueError("LAGF candidate does not match the frozen pooling or mixture")
    return LocalGradientFidelity(spec["kind"])


def lift(coefficients, image):
    return F.interpolate(coefficients, size=image.shape[-2:], mode="bilinear", align_corners=False)


def restricted_oracle(initial, evaluate, budget, steps):
    height, width = initial.shape[-2:]
    shape = (*initial.shape[:-2], (height + COARSE_FACTOR - 1) // COARSE_FACTOR,
             (width + COARSE_FACTOR - 1) // COARSE_FACTOR)
    coefficients = initial.new_zeros(shape).requires_grad_(True)
    optimizer = torch.optim.Adam([coefficients], lr=budget * .25)
    best_step, best_rms, best_raw = 0, 0., None
    best_values = probe.loss_values(evaluate(initial))
    candidates = {}
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        image = (initial + lift(coefficients, initial)).clamp(0, 1)
        evaluate(image)[-1].backward()
        if not coefficients.grad.isfinite().all().item():
            raise FloatingPointError("Non-finite low-resolution Oracle gradient")
        optimizer.step()
        with torch.no_grad():
            raw = lift(coefficients, initial)
            coefficients.mul_(min(1., budget / max(probe.rms(raw), 1e-20)))
            raw = lift(coefficients, initial)
            image = (initial + raw).clamp(0, 1)
            values = probe.loss_values(evaluate(image))
            if step in (1, steps):
                candidates[step] = raw
            if values[-1] < best_values[-1]:
                best_step, best_rms, best_values, best_raw = step, probe.rms(image - initial), values, raw
    if best_raw is not None:
        candidates[best_step] = best_raw
    endpoint, endpoint_step, endpoint_values = None, None, [None] * len(probe.LOSSES)
    with torch.no_grad():
        for step, raw in candidates.items():
            image = probe.project_budget(initial, raw, budget)
            if image is not None:
                values = probe.loss_values(evaluate(image))
                if endpoint is None or values[-1] < endpoint_values[-1]:
                    endpoint, endpoint_step, endpoint_values = image, step, values
    row = (best_step, best_rms, *best_values, endpoint_step,
           None if endpoint is None else probe.rms(endpoint - initial), *endpoint_values)
    return endpoint, row


@torch.no_grad()
def target_statistics(criterion, optical, sar, initial, valid):
    oa, sa, fused = (criterion.sobel(image) for image in (optical, sar, initial))
    before, after, support = local_targets(oa, sa, valid)
    centers = valid.bool()
    if not centers.any().item():
        return (0, *([None] * 8))
    excess = (before - after)[centers]
    identity = .5 * (local_average((oa - sa).abs(), valid, support)
                     - local_average(oa - sa, valid, support).abs())
    observed = local_average(fused, valid, support)[centers]
    return (int(centers.sum()), before[centers].mean().item(), after[centers].mean().item(), excess.mean().item(),
            excess.quantile(.90).item(), (excess > 1e-6).float().mean().item(),
            (excess - identity[centers]).abs().max().item(),
            (observed - before[centers]).mean().item(), (observed - after[centers]).mean().item())


def screen(work, device, smoke):
    prior = read_json(shared.PRIOR / "run_metadata.json")
    manifest = shared.PRIOR / "split_manifest.json"
    archived = read_json(probe.ARCHIVE)["checkpoints"][probe.BASE]
    if (sha256_file(manifest) != prior["split_manifest_sha256"] or len(prior["scene_ids"]) != 32
            or prior["scene_ids"] != read_json(manifest)["splits"]["val"]
            or prior["checkpoint_sha256"] != archived["checkpoint_sha256"]
            or sha256_file(Path(archived["checkpoint"])) != archived["checkpoint_sha256"]):
        raise ValueError("The frozen V2-H val32 manifest or checkpoint changed")
    ids, pairs, _ = data("val200")
    pool = dict(zip(ids, pairs))
    ids = prior["scene_ids"][:1] if smoke else prior["scene_ids"]
    model = get_model(probe.BASE, archived["checkpoint"], device)
    relation = MCRLV2Loss().to(device)
    if smoke:
        calibration = dict(variants=variants_for(dict(zip(OBJECTIVES, (1., .9, .8)))), smoke=True)
    else:
        calibration = calibrate(device)
    variants = calibration["variants"]
    criteria = {label: LocalGradientFidelity(spec["kind"]).to(device) for label, spec in variants.items()}
    steps = 2 if smoke else shared.ORACLE_STEPS
    write_json(work / "calibration.json", calibration)
    detail_source = {f"{budget:.3f}": shared.PRIOR / "directions" / f"optical_detail_replace_{budget:.3f}"
                     / "paired_comparison.csv" for budget in probe.BUDGETS}
    write_json(work / "run_metadata.json", dict(shared.common_metadata(device, SOURCES), smoke=smoke, scene_ids=ids,
        checkpoint=archived["checkpoint"], checkpoint_sha256=archived["checkpoint_sha256"],
        split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest),
        calibration_sha256=sha256_file(work / "calibration.json"),
        prior_metadata_sha256=sha256_file(shared.PRIOR / "run_metadata.json"),
        detail_metrics={key: dict(path=path.as_posix(), sha256=sha256_file(path)) for key, path in detail_source.items()},
        oracle=dict(coarse_factor=COARSE_FACTOR, steps=steps, interpolation="bilinear_align_corners_false",
                    raw_projection="RMS ball before clipping", scored_budget="exact RMS after clipping"),
        pooling=dict(window=WINDOW, stride=1, alpha=ALPHA, mask="normalized valid support and valid centers"),
        rms_budgets=probe.BUDGETS))
    panels = {budget: {label: [] for label in (probe.BASE, *variants)} for budget in probe.BUDGETS}
    targets, directions, norms, oracle = [], [], [], []
    for index, scene in enumerate(ids, 1):
        _, sar_u8, ycc, (optical, sar) = source_pair(pool[scene], device)
        valid = torch.as_tensor(sar_u8 > prior["sar_invalid_threshold"], device=device)[None, None].float()
        with torch.no_grad():
            initial = model(optical, sar)
        targets.append((scene, *target_statistics(criteria["G0"], optical, sar, initial, valid)))

        def score(image):
            return FusionEvaluator.metric_vector(quantize(image), ycc[:, :, 0], sar_u8), (), ()

        baseline = score(initial)
        for panel in panels.values():
            panel[probe.BASE].append(baseline)
        detail = probe.image_directions(initial, optical, sar, valid)["optical_detail_replace"]
        displacements = [("optical_detail_replace", budget, sign, probe.project_budget(initial, sign * detail, budget))
                         for budget in probe.BUDGETS for sign in (1, -1)]
        for label, spec in variants.items():
            def evaluate(image):
                return shared.objective(criteria[label], relation, spec["weight"], image, optical, sar, valid)

            grad_norms, responses = shared.record_directions(initial, evaluate, displacements)
            norms.append((scene, label, *grad_norms))
            directions.extend((scene, label, *row) for row in responses)
            for budget, panel in panels.items():
                endpoint, row = restricted_oracle(initial, evaluate, budget, steps)
                oracle.append((scene, label, budget, *row))
                panel[label].append(((None,) * len(METRICS), (), ()) if endpoint is None else score(endpoint))
        print(f"{index}/{len(ids)} {scene}", flush=True)
    write_csv(work / "target_excess.csv", ("image", "valid_centers", "mean_pool_max", "mean_max_pool", "mean_excess",
              "p90_excess", "positive_fraction", "identity_max_error", "mean_fused_minus_pool_max",
              "mean_fused_minus_max_pool"), targets)
    write_csv(work / "output_gradient_norms.csv", ("image", "variant", *probe.LOSSES), norms)
    write_csv(work / "signed_direction_response.csv", ("image", "variant", "direction", "budget", "sign", "actual_rms",
              *(f"delta_{name}" for name in probe.LOSSES), *(f"derivative_{name}" for name in probe.LOSSES)), directions)
    write_csv(work / "oracle_losses.csv", ("image", "variant", "budget", "best_step", "best_rms", *probe.LOSSES,
              "matched_from_step", "matched_rms", *(f"matched_{name}" for name in probe.LOSSES)), oracle)
    shared.summarize_responses(work, directions, norms)
    registry = {}
    contrasts = [(probe.BASE, label) for label in variants]
    contrasts += [("G0", name) for name in KINDS]
    contrasts += [("LAGF-A", "LAGF-B"), ("L1-match-A", "LAGF-A"), ("L1-match-B", "LAGF-B")]
    for budget, panel in panels.items():
        for left, right in contrasts:
            pair = f"rms_{budget:.3f}/{left}_vs_{right}"
            registry[pair] = shared.export_panel(work / pair, ids, {name: panel[name] for name in (left, right)},
                                                [(left, right)])
    write_json(work / "registry_metrics.json", registry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "train", "val200"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--candidate", choices=KINDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if args.register_only:
        if args.stage == "screen" and read_json(args.output_dir / "run_metadata.json")["smoke"]:
            parser.error("Smoke results are excluded from registration")
        shared.register(args.output_dir, args.stage, experiment="LAGF")
        return
    if args.stage == "screen" and (args.from_run or args.candidate):
        parser.error("The screen uses the locked val32 and all LAGF objectives")
    if args.stage != "screen" and (not args.from_run or args.smoke or bool(args.candidate) != (args.stage == "train")):
        parser.error("train and val200 require --from-run; only train takes --candidate")
    if not torch.cuda.is_available() or (not args.smoke and args.stage != "val200" and not torch.cuda.is_bf16_supported()):
        parser.error("CUDA is required; formal calibration and matched training also require BF16")
    probe.use_fp32()
    device = torch.device(args.device)
    work = probe.begin_run(args.output_dir)
    if args.stage == "screen":
        screen(work, device, args.smoke)
    elif args.stage == "train":
        shared.fit(work, args.output_dir, device, args.from_run, args.candidate, criterion=lagf_criterion, sources=SOURCES)
    else:
        shared.validate(work, args.from_run, device, kinds=KINDS, sources=SOURCES,
                        absolute_targets=ABSOLUTE_TARGETS, fixed_e2_ms=True)
    work.rename(args.output_dir)
    if not args.smoke:
        shared.register(args.output_dir, args.stage, experiment="LAGF")


if __name__ == "__main__":
    main()
