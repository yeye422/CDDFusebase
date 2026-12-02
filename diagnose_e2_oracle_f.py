"""Compare fusion objectives through projected image-space Adam on locked validation scenes."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from diagnose_e2_structure_confidence import (
    SETTING, begin_run, entry_base, pools, save_manifest, source_hashes, use_fp32,
)
from e2_drpr_evaluation import E2, SCREEN, SOURCE_FIELDS, TARGETS, get_model
from e2_target_coordination import GRADIENT_WEIGHT, MIN_WEIGHT, TargetCoordination
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_baseline_diagnostics import CHECKPOINT, E2_ARCHIVE, verified_checkpoint
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_screen import score
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import evenly_spaced
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


ZERO, LIGHT, GRADIENT, JOINT, UNIFORM = ("Oracle-0", "Oracle-L", "Oracle-G", "Oracle-LG", "Oracle-G-Uniform")
INITIALIZATIONS = ("mean", "e2_e16")
PAIRINGS = ((ZERO, LIGHT), (ZERO, GRADIENT), (UNIFORM, GRADIENT),
            (ZERO, JOINT), (LIGHT, JOINT), (GRADIENT, JOINT))
STEPS, LR = 300, .01
NODES = (0, 50, 100, 200, 300)
CONVERGENCE_NODES = (300, 500, 750, 1000)
GRADIENT_INTERVAL = 25
POLICY = "clamp_then_uint8"
LOSS_FIELDS = ("step", "total", "intensity", "gradient", "change_mae")
METRIC_FIELDS = (*METRICS, *SOURCE_FIELDS)


def write_image(path, image):
    if not cv2.imwrite(str(path), quantize(image.detach())):
        raise OSError(f"Could not write {path}")


def gradient_alignment(li, lg, image):
    gi = torch.autograd.grad(li, image, retain_graph=True)[0].flatten()
    gg = torch.autograd.grad(lg, image, retain_graph=True)[0].flatten()
    ni, ng = torch.linalg.vector_norm(gi), torch.linalg.vector_norm(gg)
    with torch.no_grad():
        dot, ni, ng = torch.stack((torch.dot(gi, gg), ni, ng)).tolist()
        if not np.isfinite((dot, ni, ng)).all():
            raise FloatingPointError("Non-finite Oracle-F component gradient")
        cosine = dot / (ni * ng + 1e-12) if ni and ng else None
        weighted_norm_ratio = GRADIENT_WEIGHT * ng / ni if ni else None
    return cosine, ni, ng, weighted_norm_ratio


def optimize(objective, initial, intensity, gradient, steps=STEPS, nodes=NODES, gradient_trace=None):
    image = initial.detach().clone().float().clamp_(0, 1).requires_grad_(True)
    optimizer = torch.optim.Adam([image], lr=LR)
    history, snapshots = [], {}
    best_loss, best_step, best_image = float("inf"), 0, None
    previous = image.detach()
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, li, lg = objective.loss(image, intensity, gradient)
        if gradient_trace is not None and step % GRADIENT_INTERVAL == 0:
            gradient_trace.append((step, *gradient_alignment(li, lg, image)))
        with torch.no_grad():
            total, i_value, g_value, change = torch.stack(
                (loss, li, lg, (image - previous).abs().mean())).tolist()
            if not np.isfinite((total, i_value, g_value, change)).all():
                raise FloatingPointError(f"Non-finite Oracle-F objective at step {step}")
            history.append((step, total, i_value, g_value, change))
            if total < best_loss:
                best_loss, best_step, best_image = total, step, image.detach().clone()
            if step in nodes:
                snapshots[step] = image.detach().clone()
        if step < steps:
            loss.backward()
            previous = image.detach().clone()
            optimizer.step()
            with torch.no_grad():
                image.clamp_(0, 1)
    return best_image, best_step, history, snapshots


@torch.no_grad()
def match_uniform(objective, cases):
    """Match sum of the final gradient targets with one scalar across the Oracle cohort."""
    target_sum = sum(case["gradient"].sum(dtype=torch.float64).item() for case in cases)
    low, high = MIN_WEIGHT, 1.0
    for _ in range(26):
        mid = (low + high) / 2
        total = sum(objective.balanced_gradient(case["baseline"], mid).sum(dtype=torch.float64).item()
                    for case in cases)
        if total < target_sum:
            low = mid
        else:
            high = mid
    scale = (low + high) / 2
    original = sum(case["baseline"].gradient.sum(dtype=torch.float64).item() for case in cases)
    actual = sum(objective.balanced_gradient(case["baseline"], scale).sum(dtype=torch.float64).item()
                 for case in cases)
    return dict(scale=scale, original_sum=original, structural_sum=target_sum, uniform_sum=actual,
                structural_reduction=original - target_sum, uniform_reduction=original - actual)


def score_image(image, optical, sar):
    fused = quantize(image)
    metrics, source, _ = score(fused, optical, sar)
    high = [x.astype(np.float64) - gaussian_filter(x.astype(np.float64), 1.5) for x in (fused, optical, sar)]
    return metrics, (*source, *(FusionEvaluator._correlation(high[0], x) for x in high[1:])), ()


def screen_pair(values, ids, reference, arm, baseline_ms):
    stats = {}
    for key, rows in values.items():
        common = np.isfinite(list(rows.values())).all(axis=0)
        stats[key] = paired_stats(rows, common, reference, arm)
    ms = values["MS_SSIM"]
    fixed = np.isfinite(baseline_ms)
    reference_valid = fixed & np.isfinite(ms[reference])
    candidate_valid = np.isfinite(ms[arm])
    dropped = np.asarray(ids)[reference_valid & ~candidate_valid].tolist()
    ms_coverage = dict(fixed_e2_e16_count=int(fixed.sum()), reference_count=int(reference_valid.sum()),
                       e2_e16_nonfinite_ids=np.asarray(ids)[~fixed].tolist(),
                       reference_nonfinite_ids=np.asarray(ids)[fixed & ~np.isfinite(ms[reference])].tolist(),
                       candidate_new_nonfinite_ids=dropped,
                       fixed_reference_stats=paired_stats(ms, reference_valid & candidate_valid, reference, arm))
    checks = {key: row["delta"] for key, row in stats.items()}
    checks["MS_SSIM"] = ms_coverage["fixed_reference_stats"]["delta"]
    losses = SCREEN["structure_loss_tolerance"]
    balanced = all(checks[key] is not None and checks[key] >= -losses[key] for key in TARGETS)
    noise_ok = checks["Nabf"] is not None and checks["Nabf"] <= SCREEN["nabf_max_increase"]
    relative = {key: stats[key]["relative_pct"] for key in SCREEN["information_retention"]}
    retain = all(relative[key] is not None and relative[key] >= 100 * (floor - 1)
                 for key, floor in SCREEN["information_retention"].items())
    gains = [key for key, floor in TARGETS.items() if checks[key] is not None and checks[key] >= floor]
    mode_a = not dropped and balanced and noise_ok and retain and len(gains) >= 3
    confidence = {**stats, "MS_SSIM": ms_coverage["fixed_reference_stats"]}
    stable = [key for key, row in confidence.items() if row["ci95"] and row["ci95"][0] > 0]
    fidelity_gain = any(key in stable and relative[key] is not None
                        and relative[key] >= 100 * SCREEN["mode_b_information_gain"]
                        for key in ("MI", "FMI", "VIF"))
    fidelity_balance = all(v is not None and v >= -100 * SCREEN["mode_b_information_loss_tolerance"]
                           for v in relative.values())
    mode_b = not dropped and balanced and noise_ok and fidelity_balance and (
        fidelity_gain or bool(set(gains) & set(stable)))
    return dict(mode_a=mode_a, mode_b=mode_b, passed=mode_a or mode_b,
                gains=gains, stats=stats, ms_ssim_coverage=ms_coverage)


def load_calibration(path, decision, splits, work):
    run_meta = read_json(path / "run_metadata.json")
    if decision == "fail":
        return None
    calibration_path = path / "calibration.json"
    if sha256_file(calibration_path) != run_meta["calibration_sha256"]:
        raise ValueError("Structure probe calibration hash mismatch")
    calibration = read_json(calibration_path)
    expected_ids = [p[0].stem for p in evenly_spaced(splits["train"], 32)]
    if (calibration["settings"] != SETTING or calibration["scene_ids"] != expected_ids
            or calibration["sources"] != source_hashes("e2_target_coordination.py", "utils/loss.py")):
        raise ValueError("Calibration protocol differs from the checked-in target implementation")
    copyfile(calibration_path, work / "calibration.json")
    return calibration["tau_K"]


def check_previous_run(path, ids, inside, outside, checkpoint, probe):
    archived = read_json(path / "run_metadata.json")
    expected = dict(scene_ids=ids, inside_val200=inside, outside_val200=outside, settings=SETTING,
                    **checkpoint, steps=STEPS, save_nodes=list(NODES), optimizer="Adam", lr=LR,
                    gradient_weight=GRADIENT_WEIGHT, initializer_precision="fp32", output_policy=POLICY,
                    metric_profile=DEFAULT_PROFILE, structure_decision="fail",
                    structure_probe_metadata_sha256=sha256_file(probe / "run_metadata.json"),
                    structure_probe_regions_sha256=sha256_file(probe / "region_summary.json"))
    mismatches = [key for key, value in expected.items() if archived.get(key) != value]
    archived_sources = archived["source_sha256"]
    mismatches.extend(name for name, digest in archived_sources.items()
                      if name != Path(__file__).name and sha256_file(Path(name)) != digest)
    if mismatches:
        raise ValueError(f"Previous Oracle-F protocol differs: {', '.join(mismatches)}")
    with (path / "optimization.csv").open(encoding="utf-8-sig", newline="") as handle:
        records = {(row["scene_id"], row["arm"], row["initialization"]): float(row["final_loss"])
                   for row in csv.DictReader(handle)}
    expected_keys = {(scene, arm, kind) for scene in ids for arm in (ZERO, LIGHT) for kind in INITIALIZATIONS}
    if records.keys() != expected_keys:
        raise ValueError("Previous optimization archive must contain both arms and initializations on all scenes")
    return records


def run(args, device, work):
    use_fp32()
    splits, parent, val200 = pools()
    in200 = set(val200)
    val = {pair[0].stem: pair for pair in splits["val"]}
    inside = evenly_spaced(val200, 16)
    outside = evenly_spaced([scene for scene in val if scene not in in200], 16)
    ids = inside + outside
    tau = load_calibration(args.structure_probe, args.structure_decision, splits, work)
    arms = (ZERO, LIGHT, GRADIENT, JOINT, UNIFORM) if tau is not None else (ZERO, LIGHT)
    contrasts = [(left, right) for left, right in PAIRINGS if left in arms and right in arms]
    save_manifest(work, parent, [], ids)
    checkpoint = verified_checkpoint(CHECKPOINT, read_json(E2_ARCHIVE / "run_metadata.json")["checkpoint_sha256"])
    previous_path = args.convergence_check
    previous = check_previous_run(previous_path, ids, inside, outside, checkpoint, args.structure_probe) if previous_path else None
    nodes = CONVERGENCE_NODES if previous is not None else NODES
    steps = nodes[-1]
    trajectory_scores, gradient_rows, node_sensitivity, replay = {}, [], [], []
    objective = TargetCoordination().to(device)
    model = get_model(E2, checkpoint["checkpoint"], device)
    cases = []
    with torch.no_grad():
        for scene in ids:
            _, sar_u8, ycc, (optical, sar) = source_pair(val[scene], device)
            valid = sar > 0
            baseline = objective.baseline(optical, sar, valid)
            intensity, clipped = objective.radiometry(optical, sar, valid)
            item = dict(scene=scene, optical=ycc[:, :, 0], sar=sar_u8, baseline=baseline, intensity=intensity,
                        clipped=float(clipped.sum() / valid.sum().clamp_min(1)), valid_fraction=float(valid.float().mean()),
                        initial={"mean": (optical + sar) / 2, "e2_e16": model(optical, sar).float()})
            if tau is not None:
                _, _, weight = objective.modulation(sar, valid, tau)
                item["gradient"] = objective.balanced_gradient(baseline, weight)
            cases.append(item)
    del model
    uniform = match_uniform(objective, cases) if tau is not None else None
    results = {kind: {arm: [] for arm in arms} for kind in INITIALIZATIONS}
    intensity_results = {name: [] for name in ("max", "radiometry")}
    e2_scores = []
    target_rows, trajectories, differences = [], [], []
    for arm in arms:
        for kind in INITIALIZATIONS:
            (work / arm / kind).mkdir(parents=True)
    for case in cases:
        scene, optical, sar = (case[key] for key in ("scene", "optical", "sar"))
        e2_scores.append(score_image(case["initial"]["e2_e16"], optical, sar))
        base, intensity = case["baseline"], case["intensity"]
        targets = {ZERO: (base.intensity, base.gradient), LIGHT: (intensity, base.gradient)}
        if uniform is not None:
            targets.update({GRADIENT: (base.intensity, case["gradient"]), JOINT: (intensity, case["gradient"]),
                            UNIFORM: (base.intensity, objective.balanced_gradient(base, uniform["scale"]))})
        for name, image in (("max", base.intensity), ("radiometry", intensity)):
            folder = work / "intensity_targets" / name
            folder.mkdir(parents=True, exist_ok=True)
            write_image(folder / f"{scene}.png", image)
            intensity_results[name].append(score_image(image, optical, sar))
        for arm, (target_i, target_g) in targets.items():
            reduction = base.gradient - target_g
            target_rows.append((scene, arm, case["valid_fraction"], case["clipped"] if arm in (LIGHT, JOINT) else 0.0,
                                float(reduction.mean()), float(reduction.max()),
                                float(reduction.sum() / base.gradient.sum().clamp_min(1e-8))))
            best_outputs = []
            mean_snapshots = {}
            for kind in INITIALIZATIONS:
                folder = work / arm / kind / scene
                folder.mkdir()
                trace = [] if previous is not None else None
                best, step, history, snapshots = optimize(objective, case["initial"][kind], target_i, target_g,
                                                          steps, nodes, trace)
                write_image(folder / "best.png", best)
                np.save(folder / "best_fp32.npy", best[0, 0].cpu().numpy())
                for at, image in snapshots.items():
                    write_image(folder / f"step_{at:03}.png", image)
                    if trace is not None:
                        node_scores = score_image(image, optical, sar)
                        trajectory_scores.setdefault((kind, at, arm), []).append(node_scores)
                        if kind == "mean":
                            mean_snapshots[at] = image
                        else:
                            node_sensitivity.append((scene, arm, at, float((image - mean_snapshots[at]).abs().mean())))
                write_csv(folder / "loss.csv", LOSS_FIELDS, history)
                if trace is not None:
                    gradient_rows.extend((scene, arm, kind, *row) for row in trace)
                    archived_loss = previous[scene, arm, kind]
                    replay.append((scene, arm, kind, archived_loss, history[STEPS][1], history[STEPS][1] - archived_loss))
                trajectories.append((scene, arm, kind, step, history[step][1], history[-1][1],
                                     history[-101][1] - history[-1][1]))
                scores = score_image(best, optical, sar)
                best_outputs.append((best, scores))
                results[kind][arm].append(scores)
            (left, score_left), (right, score_right) = best_outputs
            differences.append((scene, arm, float((left - right).abs().mean()), *(
                b - a for a, b in zip((*score_left[0], *score_left[1]), (*score_right[0], *score_right[1])))))
        print(f"Oracle scene {scene} completed", flush=True)
    export(work, ids, contrasts, results, intensity_results, e2_scores)
    write_csv(work / "target_diagnostics.csv", ("scene_id", "arm", "valid_fraction", "clipped_fraction_on_valid",
              "gradient_reduction_mean", "gradient_reduction_max", "gradient_reduction_fraction"), target_rows)
    write_csv(work / "optimization.csv", ("scene_id", "arm", "initialization", "best_step", "best_loss",
              "final_loss", f"loss_{steps - 100}_minus_{steps}"), trajectories)
    write_csv(work / "initialization_sensitivity.csv", ("scene_id", "arm", "fp32_mae", *(
        f"e2_minus_mean_{key}" for key in (*METRICS, *SOURCE_FIELDS))), differences)
    if previous is not None:
        export_convergence(work, ids, trajectory_scores, gradient_rows, node_sensitivity, replay)
    write_json(work / "run_metadata.json", dict(scene_ids=ids, inside_val200=inside, outside_val200=outside,
        settings=SETTING, **checkpoint, initializer_precision="fp32", metric_profile=DEFAULT_PROFILE,
        output_policy=POLICY, structure_decision=args.structure_decision,
        structure_probe=str(args.structure_probe),
        structure_probe_metadata_sha256=sha256_file(args.structure_probe / "run_metadata.json"),
        structure_probe_regions_sha256=sha256_file(args.structure_probe / "region_summary.json"),
        calibration_sha256=sha256_file(work / "calibration.json") if tau is not None else None,
        tau_K=tau, uniform=uniform,
        optimizer="Adam", lr=LR, steps=steps, save_nodes=nodes, gradient_weight=GRADIENT_WEIGHT,
        convergence_reference=dict(path=previous_path.as_posix(),
                                   metadata_sha256=sha256_file(previous_path / "run_metadata.json"),
                                   optimization_sha256=sha256_file(previous_path / "optimization.csv"),
                                   initialization="restart_from_original_initial_images",
                                   gradient_interval=GRADIENT_INTERVAL) if previous is not None else None,
        selection=f"lowest objective across steps 0–{steps}; first in case of ties", device=device_identity(device),
        source_sha256=source_hashes("diagnose_e2_oracle_f.py", "diagnose_e2_structure_confidence.py",
            "e2_target_coordination.py", "train_direct_fusion.py", "direct_fusion.py", "lwpd.py", "net.py", "utils/loss.py",
            "run_dcfd_frozen.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py", "run_e2_aspr_pilot.py",
            "e2_drpr_evaluation.py", "rjrf_evaluation.py", "utils/fusion_metrics.py",
            "utils/reference_metrics.py", "utils/Evaluator.py")))


def export(work, ids, contrasts, results, intensities, e2_scores):
    summaries, screening, comparison = {}, {}, []
    baseline_ms = np.asarray([row[0][METRICS.index("MS_SSIM")] for row in e2_scores], dtype=float)
    e2_folder = work / "e2_e16_anchor"
    (e2_folder / E2).mkdir(parents=True)
    summaries["e2_e16_anchor"] = summarize(e2_folder, ids, {E2: e2_scores}, (), diagnostic_fields=(),
                                           source_metrics=SOURCE_FIELDS)
    for kind, arms in results.items():
        # Summarize through the existing common-finite evaluator, then keep images under each arm.
        folder = work / kind
        folder.mkdir()
        for arm in arms:
            (folder / arm).mkdir()
        summaries[kind] = summarize(folder, ids, arms, contrasts, diagnostic_fields=(), source_metrics=SOURCE_FIELDS)
        values = {key: {arm: np.asarray([(*row[0], *row[1])[i] for row in records], dtype=float)
                        for arm, records in arms.items()} for i, key in enumerate((*METRICS, *SOURCE_FIELDS))}
        screening[kind] = {}
        for reference, arm in contrasts:
            result = screen_pair(values, ids, reference, arm, baseline_ms)
            screening[kind][f"{arm}_vs_{reference}"] = result
            for key, row in result["stats"].items():
                comparison.append((kind, reference, arm, key, row["count"], row["baseline"], row["candidate"],
                                   row["delta"], *(row["ci95"] or (None, None))))
    requirements = {LIGHT: (ZERO,), GRADIENT: (ZERO, UNIFORM), JOINT: (ZERO, LIGHT, GRADIENT)}
    shortlist = [arm for arm, controls in requirements.items()
                 if all(screening[kind].get(f"{arm}_vs_{control}", {}).get("passed", False)
                        for kind in INITIALIZATIONS for control in controls)]
    write_json(work / "screening.json", dict(by_initialization=screening, diagnostic_shortlist=shortlist,
        thresholds=SCREEN, rule="Both initializations must pass against every listed control",
        required_controls=requirements, note="Diagnostic on 32 scenes; review convergence, visual outputs and sourcewise evidence."))
    write_csv(work / "comparison.csv", ("initialization", "control", "arm", "metric", "common_count", "control_mean",
              "arm_mean", "delta", "ci_low", "ci_high"), comparison)
    summaries["intensity_targets"] = summarize(work / "intensity_targets", ids, intensities, (("max", "radiometry"),),
                                                diagnostic_fields=(), source_metrics=SOURCE_FIELDS)
    write_json(work / "registry_metrics.json", summaries)


def export_convergence(work, ids, scores, gradients, sensitivity, replay):
    write_csv(work / "gradient_alignment.csv", ("scene_id", "arm", "initialization", "step", "cosine",
              "intensity_l2", "gradient_l2", "weighted_gradient_to_intensity_l2"), gradients)
    write_csv(work / "initialization_trajectory.csv", ("scene_id", "arm", "step", "fp32_mae"), sensitivity)
    write_csv(work / "replay_300.csv", ("scene_id", "arm", "initialization", "archived_loss", "replayed_loss",
              "loss_delta"), replay)
    write_csv(work / "trajectory_metrics.csv", ("scene_id", "initialization", "step", "arm", *METRIC_FIELDS),
              ((scene, kind, at, arm, *row[0], *row[1])
               for (kind, at, arm), rows in scores.items() for scene, row in zip(ids, rows)))
    trajectory_comparison = []
    for kind in INITIALIZATIONS:
        values = {(at, arm): np.asarray([(*row[0], *row[1]) for row in scores[kind, at, arm]], dtype=float)
                  for at in CONVERGENCE_NODES for arm in (ZERO, LIGHT)}
        common = np.isfinite(list(values.values())).all(axis=0)
        for at in CONVERGENCE_NODES:
            for i, metric in enumerate(METRIC_FIELDS):
                pair = {arm: values[at, arm][:, i] for arm in (ZERO, LIGHT)}
                result = paired_stats(pair, common[:, i], ZERO, LIGHT)
                trajectory_comparison.append((kind, at, metric, result["count"], result["baseline"],
                    result["candidate"], result["delta"], result["relative_pct"], *(result["ci95"] or (None, None))))
    write_csv(work / "trajectory_comparison.csv", ("initialization", "step", "metric", "common_count",
              "oracle_0_mean", "oracle_l_mean", "delta", "relative_pct", "ci_low", "ci_high"), trajectory_comparison)
    gradient_summary = []
    for arm in (ZERO, LIGHT):
        for kind in INITIALIZATIONS:
            for step in range(0, CONVERGENCE_NODES[-1] + 1, GRADIENT_INTERVAL):
                selected = [row for row in gradients if row[1:4] == (arm, kind, step)]
                cosines = [row[4] for row in selected if row[4] is not None]
                ratios = [row[7] for row in selected if row[7] is not None]
                gradient_summary.append((arm, kind, step, len(cosines), len(selected) - len(cosines),
                    float(np.median(cosines)) if cosines else None,
                    sum(value < 0 for value in cosines) / len(cosines) if cosines else None,
                    float(np.median(ratios)) if ratios else None))
    write_csv(work / "gradient_alignment_summary.csv", ("arm", "initialization", "step", "defined_scenes",
              "undefined_scenes", "median_cosine", "negative_fraction", "median_weighted_norm_ratio"), gradient_summary)


def register(output):
    meta = read_json(output / "run_metadata.json")
    source = (output / "registry_metrics.json").as_posix()
    entries = []
    for kind, arms in read_json(Path(source)).items():
        base = entry_base(output, meta, kind.upper())
        if kind in ("e2_e16", "e2_e16_anchor"):
            base.update(checkpoint=meta["checkpoint"], checkpoint_sha256=meta["checkpoint_sha256"])
        for arm, metrics in arms.items():
            folder = output / kind / arm
            entries.append(dict(base, id=f"{base['comparable_group']}-{arm}", method=f"{arm} ({kind})",
                task="engineering", status="diagnostic_fixed_subset", result_dir=folder.as_posix(),
                raw_metrics=(folder / "metrics.csv").as_posix(), metric_profile=DEFAULT_PROFILE,
                output_policy=POLICY, metrics=metrics, metric_source=dict(type="json_paths", path=source,
                paths={key: [kind, arm, key] for key in metrics}),
                notes="图像域有限步优化诊断，或强度目标直接评分。"))
    register_many_safely(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--structure-probe", type=Path)
    parser.add_argument("--structure-decision", choices=("pass", "fail"))
    parser.add_argument("--convergence-check", type=Path, metavar="PREVIOUS_300_STEP_RUN",
                        help="Replay the Oracle-0/Oracle-L diagnostic from the original inputs for 1000 steps")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if not args.register_only:
        if not torch.cuda.is_available():
            parser.error("CUDA is required")
        if not args.structure_decision or not args.structure_probe:
            parser.error("Review the structure probe and specify --structure-probe and --structure-decision")
        if args.convergence_check and args.structure_decision != "fail":
            parser.error("The 1000-step convergence check is restricted to Oracle-0 and Oracle-L")
        work = begin_run(args.output_dir)
        run(args, torch.device(args.device), work)
        work.rename(args.output_dir)
    register(args.output_dir)


if __name__ == "__main__":
    main()
