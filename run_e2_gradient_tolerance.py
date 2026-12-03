"""Screen Sobel tolerance on the V2-H val32, then train one matched LWPD-E2 candidate."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

import diagnose_e2_v2h_supervision as probe
import run_e2_mcrl_pilot as v1
import run_e2_mcrl_v2_pilot as v2
from e2_drpr_evaluation import E2, MANIFEST, get_model, ms_screen_comparison
from e2_gradient_tolerance import GradientTolerance
from e2_mcrl_v2_evaluation import data
from e2_mcrl_v2_loss import MCRLV2Loss
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


KINDS = ("G1", "G2", "G3")
PRIOR = Path("test_result/e2_v2h_supervision_v1/val32_20261203")
ORACLE_STEPS = 30
GUARDS = dict(MI=4.52, FMI=.709, VIF=.400, Qabf=.810, Nabf=.02421, SCD=1.45)
GAINS = dict(CC=.010, MS_SSIM=.005, SSIM=.0025, PSNR=.150)
SOURCES = ("run_e2_gradient_tolerance.py", "e2_gradient_tolerance.py", "diagnose_e2_v2h_supervision.py",
           "run_e2_mcrl_pilot.py", "run_e2_mcrl_v2_pilot.py", "e2_mcrl_v2_loss.py", "e2_mcrl_loss.py",
           "train_direct_fusion.py", "direct_fusion.py", "net.py", "lwpd.py", "utils/loss.py",
           "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")


def definitions(residual):
    scale = float(np.quantile(np.abs(residual), .30))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training residuals did not yield a positive Sobel tolerance")
    return {"G0": (0., 0.), "G1": (scale, scale), "G2": (scale, scale), "G3": (1.5 * scale, .5 * scale)}


def matched_variants(specs, norms):
    if not all(np.isfinite(value) and value > 0 for value in norms.values()):
        raise FloatingPointError("Invalid calibration gradients")
    variants = {kind: dict(kind=kind, lower=lo, upper=hi, weight=10.) for kind, (lo, hi) in specs.items()}
    variants.update({f"L1_match_{kind}": dict(variants["G0"], weight=10. * norms[kind] / norms["G0"])
                     for kind in KINDS})
    return variants


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def summarize_responses(work, directions, norms):
    response = {}
    for _, label, name, budget, sign, actual_rms, *values in directions:
        bucket = response.setdefault((label, name, budget, sign), [])
        if actual_rms is not None:
            bucket.append((actual_rms, *values))
    fields = ("actual_rms", *(f"delta_{name}" for name in probe.LOSSES),
              *(f"derivative_{name}" for name in probe.LOSSES))
    write_csv(work / "signed_direction_summary.csv", ("variant", "direction", "budget", "sign", "count", *fields),
              ((*group, len(rows), *(np.mean(rows, axis=0) if rows else [None] * len(fields)))
               for group, rows in response.items()))
    grouped_norms = {}
    for _, label, *values in norms:
        grouped_norms.setdefault(label, []).append(values)
    write_csv(work / "output_gradient_norms_summary.csv", ("variant", "count", *probe.LOSSES),
              ((label, len(rows), *np.sqrt(np.square(rows).sum(axis=0))) for label, rows in grouped_norms.items()))


def calibration(device):
    state, config, pairs, _ = v1.matched.inputs(device)
    v1.verify_protocol(state, config)
    v1.matched.trainer.set_seed(v1.matched.SEED)
    model, _ = v1.matched.make_training_model(state, device)
    model.train()
    criterion = GradientTolerance("G0").to(device)
    locked = read_json(v2.CALIBRATION)["batches"]
    count = sum(len(row["scene_ids"]) for row in locked)
    accumulator = config["accumulation_steps"]
    ids, hashes, amplitudes, targets, residuals = [], [], [], [], []
    with torch.no_grad():
        for index, batch in enumerate(v1.loader(pairs[:count], config)):
            optical, sar, valid = (image.to(device) for image in batch[:3])
            with torch.autocast(device.type, dtype=torch.bfloat16):
                image = model(optical, sar)
            target = criterion.target(optical, sar, valid)
            residuals.append((criterion.sobel(image.float()) - target).cpu().numpy().ravel())
            ids.extend(batch[3])
            hashes.append(hashlib.sha256(torch.stack(batch[:3]).numpy().tobytes()).hexdigest())
            amplitudes.append(image.float().cpu())
            targets.append(target.cpu())
            if (index + 1) % accumulator == 0:
                lock = locked[index // accumulator]
                if ids[-len(lock["scene_ids"]):] != lock["scene_ids"] or hashes[-accumulator:] != lock["microbatch_sha256"]:
                    raise ValueError("Calibration scenes or augmentations differ from the V2-H training lock")
    if len(ids) != count:
        raise ValueError("Incomplete calibration")
    specs = definitions(np.concatenate(residuals))
    norm_sq = dict.fromkeys(specs, 0.)
    criteria = {kind: GradientTolerance(kind, *spec).to(device) for kind, spec in specs.items()}
    for image, target in zip(amplitudes, targets):
        image = image.to(device).requires_grad_(True)
        target = target.to(device)
        amplitude = criterion.sobel(image)
        for kind, penalty in criteria.items():
            value = 10. * penalty.penalty(amplitude, target)
            grad, = torch.autograd.grad(value, image, retain_graph=kind != "G3")
            norm_sq[kind] += grad.double().square().sum().item()
    norms = {kind: value ** .5 for kind, value in norm_sq.items()}
    variants = matched_variants(specs, norms)
    return dict(variants=variants, output_gradient_norms=norms, scene_ids=ids, microbatch_sha256=hashes,
                start_checkpoint=config["parent_checkpoint"], start_checkpoint_sha256=config["parent_checkpoint_sha256"],
                train_manifest=config["split_manifest"], train_manifest_sha256=config["split_manifest_sha256"],
                calibration_lock=v2.CALIBRATION.as_posix(), calibration_lock_sha256=sha256_file(v2.CALIBRATION))


def objective(criterion, relation, weight, fused, optical, sar, valid):
    base, intensity, gradient = criterion.fusion(optical, sar, fused, valid, weight)
    rel = v2.REL_WEIGHT * relation(fused, optical, sar, valid, direct_grad=False)[0]["L_sat"]
    return intensity, weight * gradient, rel, base + rel


def budget_oracle(initial, evaluate, budget, steps=ORACLE_STEPS):
    """Projected Adam inside the RMS ball, then score the endpoint at exactly the target RMS."""
    image = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([image], lr=budget * .25)
    best_values, best = probe.loss_values(evaluate(image)), initial
    best_step = 0
    candidates = {}
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        evaluate(image)[-1].backward()
        if not image.grad.isfinite().all().item():
            raise FloatingPointError("Non-finite gradient in RMS-limited Oracle")
        optimizer.step()
        with torch.no_grad():
            image.clamp_(0, 1)
            displacement = image - initial
            image.copy_(initial + displacement * min(1., budget / max(probe.rms(displacement), 1e-20)))
            values = probe.loss_values(evaluate(image))
            if step in (1, steps):
                candidates[step] = image.detach().clone()
            if values[-1] < best_values[-1]:
                best, best_step, best_values = image.detach().clone(), step, values
    if best_step:
        candidates[best_step] = best
    matched_image, matched_step, matched_values = None, None, [None] * 4
    with torch.no_grad():
        for step, candidate in candidates.items():
            endpoint = probe.project_budget(initial, candidate - initial, budget)
            if endpoint is not None:
                values = probe.loss_values(evaluate(endpoint))
                if matched_image is None or values[-1] < matched_values[-1]:
                    matched_image, matched_step, matched_values = endpoint, step, values
    return best, best_step, best_values, matched_image, matched_step, matched_values


def record_directions(initial, evaluate, displacements):
    image = initial.detach().requires_grad_(True)
    objectives = evaluate(image)
    base = probe.loss_values(objectives)
    grads = [torch.autograd.grad(value, image, retain_graph=i < len(objectives) - 1)[0]
             for i, value in enumerate(objectives)]
    norms = [float(grad.norm()) for grad in grads]
    if not np.isfinite(norms).all():
        raise FloatingPointError("Non-finite direction gradient")
    rows = []
    with torch.no_grad():
        for name, budget, sign, endpoint in displacements:
            if endpoint is None:
                rows.append((name, budget, sign, None, *([None] * 8)))
                continue
            delta = endpoint - initial
            values = probe.loss_values(evaluate(endpoint))
            directional = [float((grad * delta).sum()) for grad in grads]
            rows.append((name, budget, sign, probe.rms(delta), *(a - b for a, b in zip(values, base)), *directional))
    return norms, rows


def common_metadata(device, sources=SOURCES):
    return dict(metric_profile=DEFAULT_PROFILE, output_policy=probe.POLICY, device=device_identity(device),
                source_sha256={path: sha256_file(Path(path)) for path in sources})


def export_panel(folder, ids, results, contrasts):
    for name in results:
        (folder / name).mkdir(parents=True)
    return summarize(folder, ids, results, contrasts, diagnostic_fields=(), source_metrics=())


def screen(work, device, smoke):
    prior = read_json(PRIOR / "run_metadata.json")
    manifest = PRIOR / "split_manifest.json"
    archive = read_json(probe.ARCHIVE)
    archived = archive["checkpoints"][probe.BASE]
    if (prior["checkpoint_sha256"] != archived["checkpoint_sha256"]
            or sha256_file(Path(archived["checkpoint"])) != archived["checkpoint_sha256"]
            or sha256_file(manifest) != prior["split_manifest_sha256"]
            or prior["scene_ids"] != read_json(manifest)["splits"]["val"] or len(prior["scene_ids"]) != 32):
        raise ValueError("Expected the recorded V2-H val32 split and checkpoint")
    ids, pairs, _ = data("val200")
    pool = dict(zip(ids, pairs))
    ids = prior["scene_ids"][:1] if smoke else prior["scene_ids"]
    model = get_model(probe.BASE, archived["checkpoint"], device)
    if smoke:
        residual = torch.tensor([-.08, -.04, -.02, .03, .06, .09], requires_grad=True)
        specs = definitions(residual.detach().numpy())
        norm = {}
        for kind, spec in specs.items():
            value = GradientTolerance(kind, *spec).penalty(residual + .1, torch.full_like(residual, .1))
            norm[kind] = (10. * torch.autograd.grad(value, residual)[0]).norm().item()
        calibration_data = dict(variants=matched_variants(specs, norm), output_gradient_norms=norm, smoke=True)
    else:
        calibration_data = calibration(device)
    variants = calibration_data["variants"]
    criteria = {label: GradientTolerance(spec["kind"], spec["lower"], spec["upper"]).to(device)
                for label, spec in variants.items()}
    relation = MCRLV2Loss().to(device)
    write_json(work / "calibration.json", calibration_data)
    write_json(work / "run_metadata.json", dict(common_metadata(device), scene_ids=ids, checkpoint=archived["checkpoint"],
        checkpoint_sha256=archived["checkpoint_sha256"], split_manifest=manifest.as_posix(),
        split_manifest_sha256=sha256_file(manifest), rms_budgets=probe.BUDGETS, oracle_steps=2 if smoke else ORACLE_STEPS,
        prior_result=PRIOR.as_posix(), prior_metadata_sha256=sha256_file(PRIOR / "run_metadata.json"),
        calibration_sha256=sha256_file(work / "calibration.json"), smoke=smoke))
    directions, norms, oracle = [], [], []
    panels = {budget: {name: [] for name in (probe.BASE, *variants)} for budget in probe.BUDGETS}
    for index, scene in enumerate(ids, 1):
        _, sar_u8, ycc, (optical, sar) = source_pair(pool[scene], device)
        valid = torch.as_tensor(sar_u8 > archive["sar_invalid_threshold"], device=device)[None, None].float()
        with torch.no_grad():
            initial = model(optical, sar)
        def scores(image):
            return FusionEvaluator.metric_vector(quantize(image), ycc[:, :, 0], sar_u8), (), ()

        displacements = [(name, budget, sign, probe.project_budget(initial, sign * raw, budget))
                         for name, raw in probe.image_directions(initial, optical, sar, valid).items()
                         for budget in probe.BUDGETS for sign in (1, -1)]
        base_score = scores(initial)
        for panel in panels.values():
            panel[probe.BASE].append(base_score)
        for label, spec in variants.items():
            def evaluate(image):
                return objective(criteria[label], relation, spec["weight"], image, optical, sar, valid)

            grad_norms, direction_rows = record_directions(initial, evaluate, displacements)
            norms.append((scene, label, *grad_norms))
            directions.extend((scene, label, *row) for row in direction_rows)
            for budget, panel in panels.items():
                best, step, values, endpoint, endpoint_step, endpoint_values = budget_oracle(
                    initial, evaluate, budget, 2 if smoke else ORACLE_STEPS)
                oracle.append((scene, label, budget, step, probe.rms(best - initial), *values,
                               endpoint_step, None if endpoint is None else probe.rms(endpoint - initial), *endpoint_values))
                panel[label].append(((None,) * len(METRICS), (), ()) if endpoint is None else scores(endpoint))
        print(f"{index}/{len(ids)} {scene}", flush=True)
    write_csv(work / "output_gradient_norms.csv", ("image", "variant", *probe.LOSSES), norms)
    write_csv(work / "signed_direction_response.csv", ("image", "variant", "direction", "budget", "sign", "actual_rms",
              *(f"delta_{name}" for name in probe.LOSSES), *(f"derivative_{name}" for name in probe.LOSSES)), directions)
    write_csv(work / "oracle_losses.csv", ("image", "variant", "budget", "best_step", "best_rms", *probe.LOSSES,
              "matched_from_step", "matched_rms", *(f"matched_{name}" for name in probe.LOSSES)), oracle)
    summarize_responses(work, directions, norms)
    registry = {}
    for budget, panel in panels.items():
        contrasts = [(probe.BASE, name) for name in variants]
        contrasts += [("G0", name) for name in KINDS]
        contrasts += [(f"L1_match_{name}", name) for name in KINDS]
        # Each contrast keeps its own common finite scene set.
        for left, right in contrasts:
            pair = f"rms_{budget:.3f}/{left}_vs_{right}"
            registry[pair] = export_panel(work / pair, ids, {name: panel[name] for name in (left, right)}, [(left, right)])
    write_json(work / "registry_metrics.json", registry)


def tolerance_criterion(spec):
    return GradientTolerance(spec["kind"], spec["lower"], spec["upper"])


def fit(work, output, device, source, candidate, *, criterion=tolerance_criterion, sources=SOURCES):
    meta = read_json(source / "run_metadata.json")
    cal_file = source / "calibration.json"
    if meta["smoke"] or meta["calibration_sha256"] != sha256_file(cal_file):
        raise ValueError("Training requires the intact formal val32 screen")
    cal = read_json(cal_file)
    spec = cal["variants"][candidate]
    if spec["weight"] != 10. or spec["kind"] != candidate:
        raise ValueError("Training expects one original candidate at gradient weight 10")
    state, config, pairs, _ = v1.matched.inputs(device)
    v1.verify_protocol(state, config)
    historic = read_json(Path(read_json(probe.ARCHIVE)["checkpoints"][probe.BASE]["training_metadata"]))
    original = historic["protocol"]["base"]["matched_training"]
    keys = ("parent_checkpoint_sha256", "split_manifest_sha256", "samples", "updates", "seed", "precision",
            "learning_rates", "batch_size", "accumulation_steps", "weight_decay", "clip_grad", "dataset_config",
            "train_order_sha256")
    if (any(original[key] != config[key] for key in keys) or any(
            cal[old] != config[new] for old, new in (("start_checkpoint_sha256", "parent_checkpoint_sha256"),
                                                   ("train_manifest_sha256", "split_manifest_sha256")))):
        raise ValueError("Training differs from the archived matched V2-H protocol")
    v1.matched.trainer.set_seed(config["seed"])
    model, groups = v1.matched.make_training_model(state, device)
    model.train()
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"], betas=v1.BETAS)
    original = criterion(spec).to(device)
    relation = MCRLV2Loss().to(device)
    parameters = tuple(parameter for group in groups for parameter in group["params"])
    accum = config["accumulation_steps"]
    rows, ids = [], []
    totals = np.zeros(4)
    window = np.zeros(4)
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(v1.loader(pairs, config), 1):
        ids.extend(batch[3])
        base, intensity, gradient, rel, _, _, _ = v2.forward_batch(
            model, batch, device, original, relation, direct_grad=False)
        weighted_rel = v2.REL_WEIGHT * rel["L_sat"]
        total = base + weighted_rel
        window += probe.loss_values((intensity, 10. * gradient, weighted_rel, total))
        (total / accum).backward()
        if index % accum:
            continue
        norm = torch.nn.utils.clip_grad_norm_(parameters, config["clip_grad"], error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        update = index // accum
        if update % 100 == 0:
            totals += window
            rows.append((update, *(window / (100 * accum)), float(norm)))
            window.fill(0)
            print(f"{candidate} {update}/{config['updates']}", flush=True)
    if (ids != [p[0].stem for p in pairs] or len(ids) != config["samples"]
            or {int(item["step"].item()) for item in optimizer.state.values()} != {config["updates"]}
            or not all(parameter.isfinite().all().item() for parameter in parameters)):
        raise ValueError("Incomplete or non-finite matched training")
    protocol = dict(config=config, gradient=spec, lambda_r=v2.REL_WEIGHT,
                    screening_result=source.as_posix(), screening_metadata_sha256=sha256_file(source / "run_metadata.json"),
                    calibration_sha256=sha256_file(cal_file), adamw_betas=list(v1.BETAS))
    checkpoint = work / "epoch_001.pth"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), variant="lwpd_e2",
                    args=dict(variant="lwpd_e2"), arm=candidate, epoch=1, protocol=protocol), checkpoint)
    write_csv(work / "updates.csv", ("update", *probe.LOSSES, "preclip_norm_last_update"), rows)
    write_json(work / "run_metadata.json", dict(common_metadata(device, sources), protocol=protocol, arm=candidate,
        checkpoint=(output / checkpoint.name).as_posix(), checkpoint_sha256=sha256_file(checkpoint),
        samples=len(ids), updates=config["updates"], metrics=dict(zip(probe.LOSSES, (totals / index).tolist()))))


def archived_scores(archive, ids, method=probe.BASE):
    metadata = read_json(probe.ARCHIVE)
    if (metadata["metric_profile"] != DEFAULT_PROFILE or metadata["output_policy"] != probe.POLICY
            or metadata["split_manifest_sha256"] != sha256_file(MANIFEST) or metadata["scene_ids"] != ids
            or any(metadata["evaluation_source_sha256"].get(path) != sha256_file(Path(path))
                   for path in ("utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py"))):
        raise ValueError("Historical V2-H metrics use a different evaluation protocol")
    path = archive / method / "metrics.csv"
    checksums = read_json(archive / "result_checksums.json")
    if sha256_file(path) != checksums[f"{method}/metrics.csv"]:
        raise ValueError(f"Historical {method} metrics checksum mismatch")
    rows = [row for row in read_rows(path) if row["image"] not in ("mean", "std")]
    if [row["image"] for row in rows] != ids:
        raise ValueError("Historical V2-H metrics order differs from the locked split")
    return [(tuple(float(row[key]) if row[key] else None for key in METRICS), (), ()) for row in rows]


def acceptance(paired, fixed_ms_coverage, *, absolute_targets=None):
    values = {row["metric"]: row for row in paired}
    def number(key, field):
        return float(values[key][field]) if values[key][field] else float("nan")

    weak = {}
    for key, target in GAINS.items():
        delta, low = (number(key, field) for field in ("candidate_minus_control", "ci_low"))
        gain = (delta >= target if absolute_targets is None else
                number(key, "candidate_mean") >= absolute_targets[key])
        weak[key] = dict(target=target, delta=delta if np.isfinite(delta) else None,
                         ci_low=low if np.isfinite(low) else None, gain=gain and low > 0,
                         noninferior=low >= -target / 2)
    guards = {key: (number(key, "candidate_mean") <= bound if key == "Nabf" else
                    number(key, "candidate_mean") >= bound) for key, bound in GUARDS.items()}
    return dict(pass_all=bool(fixed_ms_coverage and all(guards.values()) and
                             sum(row["gain"] for row in weak.values()) >= 2 and
                             all(row["gain"] or row["noninferior"] for row in weak.values())),
                fixed_ms_coverage=fixed_ms_coverage, guards=guards, weak=weak,
                guard_thresholds=GUARDS, noninferiority_margins={key: value / 2 for key, value in GAINS.items()})


@torch.inference_mode()
def validate(work, source, device, *, kinds=KINDS, sources=SOURCES, absolute_targets=None, fixed_e2_ms=False):
    train = read_json(source / "run_metadata.json")
    candidate = train["arm"]
    if train["checkpoint_sha256"] != sha256_file(Path(train["checkpoint"])) or candidate not in kinds:
        raise ValueError("Unexpected gradient-tolerance checkpoint")
    locked = read_json(probe.ARCHIVE)
    ids, pairs, manifest = data("val200")
    results = {probe.BASE: archived_scores(probe.ARCHIVE.parent, ids), candidate: []}
    model = get_model(candidate, train["checkpoint"], device)
    for index, pair in enumerate(pairs, 1):
        _, sar, ycc, (optical_t, sar_t) = source_pair(pair, device)
        fused = quantize(model(optical_t, sar_t))
        results[candidate].append((FusionEvaluator.metric_vector(fused, ycc[:, :, 0], sar), (), ()))
        if index == 1 or index % 25 == 0:
            print(f"{candidate} {index}/{len(ids)}", flush=True)
    ms = METRICS.index("MS_SSIM")
    base_ms = np.asarray([row[0][ms] for row in results[probe.BASE]], dtype=float)
    candidate_ms = np.asarray([row[0][ms] for row in results[candidate]], dtype=float)
    dropped = [scene for scene, keep in zip(ids, np.isfinite(base_ms) & ~np.isfinite(candidate_ms)) if keep]
    registry = export_panel(work / "val200", ids, results, [(probe.BASE, candidate)])
    paired = read_rows(work / "val200" / "paired_comparison.csv")
    coverage = not dropped
    if fixed_e2_ms:
        e2_scores = archived_scores(probe.ARCHIVE.parent, ids, E2)
        e2_ms = np.asarray([row[0][ms] for row in e2_scores], dtype=float)
        fixed = ms_screen_comparison({E2: e2_ms, probe.BASE: base_ms, candidate: candidate_ms}, ids, probe.BASE, candidate)
        write_json(work / "fixed_e2_ms_ssim_coverage.json", fixed)
        stats = fixed["stats"]
        ci_low, ci_high = stats["ci95"] or (None, None)
        row = next(row for row in paired if row["metric"] == "MS_SSIM")
        row.update(common_count=stats["count"], control_mean=stats["baseline"], candidate_mean=stats["candidate"],
                   candidate_minus_control=stats["delta"], ci_low=ci_low, ci_high=ci_high)
        dropped, coverage = fixed["candidate_newly_nonfinite_ids"], fixed["eligible"]
    write_json(work / "acceptance.json", dict(acceptance(paired, coverage, absolute_targets=absolute_targets),
                                             missing_candidate_ms_scenes=dropped, absolute_targets=absolute_targets))
    write_json(work / "registry_metrics.json", {"val200": registry})
    write_json(work / "run_metadata.json", dict(common_metadata(device, sources), scene_ids=ids, stage="val200",
        checkpoints={probe.BASE: locked["checkpoints"][probe.BASE], candidate: train},
        baseline_raw_sha256=sha256_file(probe.ARCHIVE.parent / probe.BASE / "metrics.csv"),
        split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest)))


def register(output, stage, *, experiment="GRADIENT-TOLERANCE"):
    meta = read_json(output / "run_metadata.json")
    tag = hashlib.sha256(output.as_posix().encode()).hexdigest()[:12].upper()
    metadata_path = (output / "run_metadata.json").as_posix()
    prefix = f"QXS-E2-{experiment}-{tag}"
    if stage == "train":
        config = meta["protocol"]["config"]
        register_many_safely([dict(id=prefix, comparable_group=prefix, method=meta["arm"], dataset="QXS-SAROPT",
            split="train", offset=0, sample_count=meta["samples"], task="training", status="training_complete",
            result_dir=output.as_posix(), metadata_path=metadata_path,
            checkpoint=meta["checkpoint"], checkpoint_sha256=meta["checkpoint_sha256"],
            parent_checkpoint=config["parent_checkpoint"], parent_checkpoint_sha256=config["parent_checkpoint_sha256"],
            split_manifest=config["split_manifest"], split_manifest_sha256=config["split_manifest_sha256"],
            metric_profile="training_loss", output_policy="float_loss", metrics=meta["metrics"],
            metric_source=dict(type="json_paths", path=metadata_path, paths={k: ["metrics", k] for k in meta["metrics"]}))])
        return
    source = output / "registry_metrics.json"
    entries = []
    for pair, methods in read_json(source).items():
        group = f"{prefix}-{pair.replace('/', '-')}"
        for method, values in methods.items():
            if not values:
                continue
            record = meta if stage == "screen" else meta["checkpoints"][method]
            folder = output / pair / method
            entries.append(dict(id=f"{group}-{method}", comparable_group=group, method=method, dataset="QXS-SAROPT",
                split="val", offset=0, sample_count=len(meta["scene_ids"]), selected_scene_ids=meta["scene_ids"],
                task="engineering" if stage == "screen" else "validation", status="diagnostic_fixed_subset" if stage == "screen" else "validation_complete",
                result_dir=folder.as_posix(), metadata_path=metadata_path, raw_metrics=(folder / "metrics.csv").as_posix(),
                checkpoint=record["checkpoint"], checkpoint_sha256=record["checkpoint_sha256"],
                split_manifest=meta["split_manifest"], split_manifest_sha256=meta["split_manifest_sha256"],
                metric_profile=DEFAULT_PROFILE, output_policy=probe.POLICY, metrics=values,
                metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [pair, method, key] for key in values})))
    register_many_safely(entries)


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
        if args.smoke or (args.stage == "screen" and read_json(args.output_dir / "run_metadata.json")["smoke"]):
            parser.error("Smoke results are excluded from registration")
        register(args.output_dir, args.stage)
        return
    if args.stage == "screen" and (args.from_run or args.candidate):
        parser.error("The screen uses the frozen val32 and all candidate objectives")
    if args.stage != "screen" and (not args.from_run or args.smoke or bool(args.candidate) != (args.stage == "train")):
        parser.error("train and val200 need --from-run; only train takes --candidate")
    if not torch.cuda.is_available() or (not args.smoke and args.stage != "val200" and not torch.cuda.is_bf16_supported()):
        parser.error("CUDA is required; formal calibration and matched training also require BF16")
    probe.use_fp32()
    device = torch.device(args.device)
    work = probe.begin_run(args.output_dir)
    if args.stage == "screen":
        screen(work, device, args.smoke)
    elif args.stage == "train":
        fit(work, args.output_dir, device, args.from_run, args.candidate)
    else:
        validate(work, args.from_run, device)
    work.rename(args.output_dir)
    if not args.smoke:
        register(args.output_dir, args.stage)


if __name__ == "__main__":
    main()
