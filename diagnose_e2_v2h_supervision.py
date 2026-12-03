"""Probe the frozen MCRL-V2-H objective on the locked QXS validation split."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path, WindowsPath

import numpy as np
import torch
from kornia.filters import gaussian_blur2d

from diagnose_e2_oracle_f import METRIC_FIELDS, score_image
from diagnose_e2_structure_confidence import begin_run, use_fp32
from e2_drpr_evaluation import MANIFEST, matched
from e2_mcrl_v2_evaluation import data
from e2_mcrl_v2_loss import MCRLV2Loss
from run_dcfd_frozen import device_identity, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mcrl_pilot import CORE
from run_e2_mcrl_v2_pilot import REL_WEIGHT
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import digest_splits, evenly_spaced
from utils.fusion_metrics import DEFAULT_PROFILE


ARCHIVE = Path("test_result/e2_mcrl_v2/val200/run_metadata.json")
BASE = "V2-H"
BUDGETS = (.005, .010)
LOSSES = ("intensity", "weighted_gradient", "weighted_relation", "total")
ORACLE_NODES = (0, 10, 25, 50, 100)
ORACLE_LR = .005
ADAMW_STEPS = 3
POLICY = "clamp_then_uint8"


def rms(image):
    return image.square().mean().sqrt().item()


def objective(original, relation, fused, optical, sar, valid):
    base, intensity, gradient = original.fusion(optical, sar, fused, valid, 10.)
    rel = REL_WEIGHT * relation(fused, optical, sar, valid, direct_grad=False)[0]["L_sat"]
    return intensity, 10. * gradient, rel, base + rel


def loss_values(values):
    result = torch.stack(values).detach().tolist()
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite V2-H objective")
    return result


@torch.no_grad()
def image_directions(fused, optical, sar, valid):
    def blur(image):
        return gaussian_blur2d(image, (13, 13), (2., 2.), border_type="replicate")

    support = blur(valid).clamp_min(1e-6)

    def local(image):
        return blur(valid * image) / support

    fo, oo, so = (local(image) for image in (fused, optical, sar))
    fh, oh, sh = fused - fo, optical - oo, sar - so
    var_o = (local(optical.square()) - oo.square()).clamp_min(0)
    var_s = (local(sar.square()) - so.square()).clamp_min(0)
    cov_os = local(optical * sar) - oo * so
    optical_gain_on_s = cov_os / (var_s + 1e-4)
    unique_o = oh - optical_gain_on_s * sh
    unique_var = (var_o - optical_gain_on_s * cov_os).clamp_min(0)
    cov_fs = local(fused * sar) - fo * so
    cov_fo = local(fused * optical) - fo * oo
    optical_gain = (cov_fo - optical_gain_on_s * cov_fs) / (unique_var + 1e-4)
    strength = unique_var / (unique_var + 1e-4)
    return {
        "optical_conditional_gain": valid * strength * (1 - optical_gain).clamp(0, 1) * unique_o,
        "optical_detail_add": valid * strength * oh,
        "optical_detail_replace": valid * strength * (oh - fh),
        "low_frequency_coordination": valid * ((oo + so) * .5 - fo),
        "local_full_band_replace": valid * strength * (optical - fused),
    }


@torch.no_grad()
def project_budget(fused, direction, budget):
    scale_low, scale_high = 0., budget / max(rms(direction), 1e-20)
    # Solve against the applied displacement, including any clipping at 0 or 1.
    for _ in range(32):
        candidate = (fused + scale_high * direction).clamp(0, 1)
        if rms(candidate - fused) >= budget:
            break
        scale_low, scale_high = scale_high, 2 * scale_high
    else:
        return None
    for _ in range(24):
        scale = (scale_low + scale_high) * .5
        candidate = (fused + scale * direction).clamp(0, 1)
        if rms(candidate - fused) >= budget:
            scale_high = scale
        else:
            scale_low = scale
    return (fused + scale_high * direction).clamp(0, 1)


def vector_stats(left, right):
    left = torch.cat([item.detach().flatten() for item in left]).double()
    right = torch.cat([item.detach().flatten() for item in right]).double()
    dot, left_norm, right_norm = torch.stack((left.dot(right), left.norm(), right.norm())).tolist()
    if not np.isfinite((dot, left_norm, right_norm)).all():
        raise FloatingPointError("Non-finite alignment")
    cosine = dot / (left_norm * right_norm + 1e-12) if left_norm and right_norm else None
    return dot, left_norm, right_norm, cosine


def gradients(fused, losses, parameters, groups, directions):
    outputs, model = {}, {}
    for name, loss in zip(LOSSES, losses):
        out, *params = torch.autograd.grad(loss, (fused, *parameters), retain_graph=True)
        outputs[name] = (-out,)
        model[name] = {group: tuple(-params[i] for i in indices) for group, indices in groups.items()}
    for index, (label, direction) in enumerate(directions.items()):
        pullback = torch.autograd.grad(fused, parameters, grad_outputs=direction,
                                      retain_graph=index + 1 < len(directions))
        lifted = {group: tuple(pullback[i] for i in indices) for group, indices in groups.items()}
        rows = [(label, "output", name, *vector_stats(vector, (direction,)))
                for name, vector in outputs.items()]
        rows.extend((label, group, name, *vector_stats(vector[group], lifted[group]))
                    for name, vector in model.items() for group in groups)
        yield label, lifted, rows


def optimizer_probe(model, optimizer, clip, parameters, groups, directions, lifted,
                    evaluate, optical, sar, initial, save):
    previous = initial
    rows, trajectory = [], []
    for step in range(1, ADAMW_STEPS + 1):
        before = [parameter.detach().clone() for parameter in parameters]
        optimizer.zero_grad(set_to_none=True)
        evaluate(model(optical, sar))[-1].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            (parameter for group in optimizer.param_groups for parameter in group["params"]),
            clip, error_if_nonfinite=True).item()
        optimizer.step()
        with torch.no_grad():
            after = model(optical, sar)
            increments = [parameter - old for parameter, old in zip(parameters, before)]
            for label, direction in directions.items():
                rows.append((step, label, "output", *vector_stats((after - previous,), (direction,))))
                rows.extend((step, label, group, *vector_stats(
                    tuple(increments[i] for i in indices), lifted[label][group]))
                    for group, indices in groups.items())
            trajectory.append((step, grad_norm, rms(after - initial), *loss_values(evaluate(after))))
            save(f"adamw_{step:03d}", after)
            previous = after
    return rows, trajectory


def oracle_probe(initial, evaluate, save, steps):
    fused = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([fused], lr=ORACLE_LR)
    history = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = evaluate(fused)
        history.append((step, rms(fused.detach() - initial), *loss_values(losses)))
        if step and (step in ORACLE_NODES or step == steps):
            save(f"oracle_{step:03d}", fused.detach())
        if step < steps:
            losses[-1].backward()
            if not torch.isfinite(fused.grad).all().item():
                raise FloatingPointError("Non-finite Oracle gradient")
            optimizer.step()
            with torch.no_grad():
                fused.clamp_(0, 1)
    return history


def load_checkpoint(device):
    archive = read_json(ARCHIVE)
    record = archive["checkpoints"][BASE]
    if (archive["split_manifest"] != MANIFEST.as_posix()
            or archive["split_manifest_sha256"] != sha256_file(MANIFEST)
            or record["checkpoint_sha256"] != sha256_file(Path(record["checkpoint"]))):
        raise ValueError("V2-H checkpoint or validation manifest does not match val200")
    with torch.serialization.safe_globals([WindowsPath]):
        saved = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
    protocol = saved["protocol"]
    if (saved["arm"], saved["epoch"], protocol["gradient_weight"], protocol["lambda_r"], protocol["lambda_d"]) != (
            BASE, 1, 10., REL_WEIGHT, 0.):
        raise ValueError("Unexpected V2-H checkpoint objective")
    parent = protocol["start_checkpoint"]
    matched.verified_checkpoint(Path(parent["checkpoint"]), parent["checkpoint_sha256"])
    with torch.serialization.safe_globals([WindowsPath]):
        original_args = torch.load(parent["checkpoint"], map_location="cpu", weights_only=True)["args"]
    model, train_groups = matched.make_training_model(dict(saved, args=original_args), device)
    model.eval()
    parameters, groups = [], {}
    for group in train_groups:
        name = group["group_name"]
        if name in CORE:
            groups[name] = tuple(range(len(parameters), len(parameters) + len(group["params"])))
            parameters.extend(group["params"])
    if set(groups) != set(CORE):
        raise ValueError("Incomplete V2-H core optimizer groups")
    config = protocol["base"]["matched_training"]
    return archive, record, saved, model, train_groups, tuple(parameters), groups, config


def scene_probe(model, optimizer, data, evaluate, parameters, groups, clip, oracle_steps):
    optical, sar, valid, optical_u8, sar_u8 = data
    scores = {"directions": {}, "adamw": {}, "oracle": {}}

    def save(section, label, image):
        scores[section][label] = score_image(image, optical_u8, sar_u8)

    fused = model(optical, sar)
    initial = fused.detach()
    if not ((initial >= 0) & (initial <= 1)).all().item():
        raise ValueError("V2-H initial output must be finite and within [0, 1]")
    baseline_score = score_image(initial, optical_u8, sar_u8)
    for panel in scores.values():
        panel[BASE] = baseline_score
    losses = evaluate(fused)
    baseline = loss_values(losses)
    directions, direction_rows = {}, []
    raw = image_directions(initial, optical, sar, valid)
    for name, direction in raw.items():
        for budget in BUDGETS:
            label = f"{name}_{budget:.3f}"
            candidate = project_budget(initial, direction, budget)
            if candidate is None:
                scores["directions"][label] = None
                direction_rows.append((label, budget, None, "unreachable", *([None] * 8)))
                continue
            displacement = candidate - initial
            directions[label] = displacement
            with torch.no_grad():
                values = loss_values(evaluate(candidate))
            direction_rows.append((label, budget, rms(displacement), "ok", *values,
                                   *(after - before for after, before in zip(values, baseline))))
            save("directions", label, candidate)

    gradient_rows, lifted = [], {}
    if directions:
        for label, pullback, rows in gradients(fused, losses, parameters, groups, directions):
            lifted[label] = pullback
            gradient_rows.extend(rows)
    del fused, losses
    update_rows, update_history = optimizer_probe(
        model, optimizer, clip, parameters, groups, directions, lifted, evaluate, optical, sar, initial,
        lambda label, image: save("adamw", label, image))
    oracle_history = oracle_probe(initial, evaluate, lambda label, image: save("oracle", label, image), oracle_steps)
    return scores, dict(direction_losses=[(BASE, 0., 0., "ok", *baseline, *([0.] * 4)), *direction_rows],
                        gradient_alignment=gradient_rows, adamw_alignment=update_rows,
                        adamw_trajectory=[(0, None, 0., *baseline), *update_history], oracle_trajectory=oracle_history)


ALIGNMENT = ("dot", "vector_norm", "direction_norm", "cosine")
FIELDS = dict(direction_losses=("arm", "target_rms", "actual_rms", "status", *LOSSES,
                               *(f"delta_{key}" for key in LOSSES)),
              gradient_alignment=("arm", "space", "objective", *ALIGNMENT),
              adamw_alignment=("step", "arm", "space", *ALIGNMENT),
              adamw_trajectory=("step", "preclip_grad_norm", "rms_from_initial", *LOSSES),
              oracle_trajectory=("step", "rms_from_initial", *LOSSES))


def summarize_diagnostics(work, records):
    for table, groups, selected in (
        ("direction_losses", ("arm",), ("actual_rms", *(f"delta_{name}" for name in LOSSES))),
        ("gradient_alignment", ("arm", "space", "objective"), ALIGNMENT),
        ("adamw_alignment", ("step", "arm", "space"), ALIGNMENT),
        ("adamw_trajectory", ("step",), ("rms_from_initial", *LOSSES)),
        ("oracle_trajectory", ("step",), ("rms_from_initial", *LOSSES)),
    ):
        buckets = {}
        for row in records[table]:
            values = dict(zip(("image", *FIELDS[table]), row))
            key = tuple(values[name] for name in groups)
            for field in selected:
                bucket = buckets.setdefault((*key, field), [])
                if values[field] is not None:
                    bucket.append(values[field])
        write_csv(work / f"{table}_summary.csv", (*groups, "field", "count", "mean", "median", "positive_fraction"),
                  ((*key, len(values), np.mean(values) if values else None, np.median(values) if values else None,
                    np.mean(np.asarray(values) > 0) if values else None) for key, values in buckets.items()))


def run(args, work, device):
    use_fp32()
    archive, record, saved, model, train_groups, parameters, groups, config = load_checkpoint(device)
    ids, pairs, _ = data("val200")
    if ids != archive["scene_ids"]:
        raise ValueError("Locked validation scene order differs from the V2-H archive")
    selected = evenly_spaced(list(zip(ids, pairs)), args.scene_count)
    scene_ids = [scene for scene, _ in selected]
    split = dict(train=[], val=scene_ids, test=[])
    write_json(work / "split_manifest.json", dict(
        parent_manifest=MANIFEST.as_posix(), parent_manifest_sha256=sha256_file(MANIFEST),
        splits=split, splits_sha256=digest_splits(split)))
    sources = (Path(__file__), *(Path(path) for path in (
        "diagnose_e2_oracle_f.py", "direct_fusion.py", "net.py", "lwpd.py", "train_direct_fusion.py",
        "e2_mcrl_loss.py", "e2_mcrl_v2_loss.py", "run_dcfd_frozen.py", "run_e2_iccr_screen.py",
        "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")))
    write_json(work / "run_metadata.json", dict(
        checkpoint=record["checkpoint"], checkpoint_sha256=record["checkpoint_sha256"], scene_ids=scene_ids,
        optimizer_group_config_source=saved["protocol"]["start_checkpoint"],
        validation_archive=ARCHIVE.as_posix(), validation_archive_sha256=sha256_file(ARCHIVE),
        split_manifest="split_manifest.json", split_manifest_sha256=sha256_file(work / "split_manifest.json"),
        source_sha256={path.name if path.is_absolute() else path.as_posix(): sha256_file(path) for path in sources},
        device=device_identity(device), metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
        precision="fp32_eval_mode", gradient_weight=10., lambda_r=REL_WEIGHT,
        sar_invalid_threshold=archive["sar_invalid_threshold"], rms_budgets=BUDGETS,
        adamw_steps=ADAMW_STEPS, adamw_start="saved optimizer state reset per scene", adamw_clip=config["clip_grad"],
        adamw_group_settings=[{key: value for key, value in group.items() if key != "params"}
                             for group in saved["optimizer"]["param_groups"]],
        oracle_lr=ORACLE_LR, oracle_steps=args.oracle_steps, oracle_score_steps=sorted(
            {step for step in ORACLE_NODES if step <= args.oracle_steps} | {args.oracle_steps})))
    original, relation = DirectFusionLosses().to(device), MCRLV2Loss().to(device)
    scores, records = {}, {table: [] for table in FIELDS}
    missing = (tuple(None for _ in METRICS), tuple(None for _ in METRIC_FIELDS[len(METRICS):]), ())
    for index, (scene, pair) in enumerate(selected, 1):
        model.load_state_dict(saved["model"], strict=True)
        optimizer = torch.optim.AdamW(train_groups)
        optimizer.load_state_dict(deepcopy(saved["optimizer"]))
        _, sar_u8, ycc, (optical, sar) = source_pair(pair, device)
        valid = torch.as_tensor(sar_u8 > archive["sar_invalid_threshold"], device=device)[None, None].float()

        def evaluate(image):
            return objective(original, relation, image, optical, sar, valid)

        panels, diagnostics = scene_probe(model, optimizer, (optical, sar, valid, ycc[:, :, 0], sar_u8),
                                          evaluate, parameters, groups, config["clip_grad"], args.oracle_steps)
        for panel, arms in panels.items():
            result = scores.setdefault(panel, {})
            for arm, values in arms.items():
                result.setdefault(arm, []).append(missing if values is None else values)
        for table, rows in diagnostics.items():
            records[table].extend((scene, *row) for row in rows)
        print(f"{index}/{len(selected)} {scene}", flush=True)
    for table, rows in records.items():
        write_csv(work / f"{table}.csv", ("image", *FIELDS[table]), rows)
    summarize_diagnostics(work, records)
    registry = {}
    for panel, results in scores.items():
        folder = work / panel
        # Pair each probe with its own baseline cohort, even if another probe cannot reach its budget.
        paired = {}
        for arm, values in results.items():
            if arm != BASE:
                pair_dir = folder / arm
                for label in (BASE, arm):
                    (pair_dir / label).mkdir(parents=True)
                paired[arm] = summarize(pair_dir, scene_ids, {BASE: results[BASE], arm: values}, [(BASE, arm)],
                                         diagnostic_fields=(), source_metrics=METRIC_FIELDS[len(METRICS):])
        registry[panel] = paired
    write_json(work / "registry_metrics.json", registry)


def register(output):
    meta = read_json(output / "run_metadata.json")
    source = output / "registry_metrics.json"
    tag = hashlib.sha256(output.as_posix().encode()).hexdigest()[:12].upper()
    entries = []
    for panel, pairs in read_json(source).items():
        for arm, results in pairs.items():
            group = f"QXS-E2-V2H-SUPERVISION-{tag}-{panel}-{arm}"
            for method, metrics in results.items():
                if not metrics:
                    continue
                folder = output / panel / arm / method
                entries.append(dict(id=f"{group}-{method}", comparable_group=group, method=method,
                    task="engineering", dataset="QXS-SAROPT", split="val", offset=0,
                    status="diagnostic_fixed_subset", sample_count=len(meta["scene_ids"]),
                    selected_scene_ids=meta["scene_ids"], checkpoint=meta["checkpoint"],
                    checkpoint_sha256=meta["checkpoint_sha256"],
                    split_manifest=(output / "split_manifest.json").as_posix(),
                    split_manifest_sha256=meta["split_manifest_sha256"], result_dir=folder.as_posix(),
                    metadata_path=(output / "run_metadata.json").as_posix(), raw_metrics=(folder / "metrics.csv").as_posix(),
                    metric_profile=DEFAULT_PROFILE, output_policy=POLICY, metrics=metrics,
                    metric_source=dict(type="json_paths", path=source.as_posix(),
                                       paths={key: [panel, arm, method, key] for key in metrics}),
                    notes="V2-H 固定验证子集监督方向诊断，按候选与基线的共同有限场景统计。"))
    register_many_safely(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--scene-count", type=int, choices=range(1, 201), default=32, metavar="1..200")
    parser.add_argument("--oracle-steps", type=int, default=ORACLE_NODES[-1])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run one scene and two Oracle steps without registration")
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.register_only:
        parser.error("--smoke and --register-only are mutually exclusive")
    if args.register_only:
        register(args.output_dir)
        return
    if not torch.cuda.is_available() or args.oracle_steps < 1:
        parser.error("CUDA and at least one Oracle step are required")
    if args.smoke:
        args.scene_count, args.oracle_steps = 1, 2
    work = begin_run(args.output_dir)
    run(args, work, torch.device(args.device))
    work.rename(args.output_dir)
    if not args.smoke:
        register(args.output_dir)


if __name__ == "__main__":
    main()
