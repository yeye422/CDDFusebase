"""P0: frozen SCFR-J pre-CFR interventions and matched readout gain probes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from diagnose_e2_v2h_supervision import ARCHIVE, POLICY, begin_run, loss_values, rms, use_fp32
from e2_mcrl_v2_evaluation import data
from e2_mcrl_v2_loss import MCRLV2Loss
from e2_scfr import SCFR
from e2_scfr_diagnostics import logit_parts
from e2_scfr_evaluation import PAIR_FIELDS, PATH_METRICS, metric_series, pair_table, path_metrics
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_tolerance import read_rows
from run_e2_iccr_screen import score
from run_e2_mcrl_v2_pilot import REL_WEIGHT
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import digest_splits
from utils.fusion_metrics import DEFAULT_PROFILE


ARCHIVED = Path("test_result/e2_scfr_v1/val200")
VAL32 = Path("test_result/e2_v2h_supervision_v1/val32_20261203/split_manifest.json")
ARM = "SCFR-J"
NORMAL = "Normal"
GAINS = {"O2": (2., 1.), "O4": (4., 1.), "O8": (8., 1.), "S4": (1., 4.), "OS4": (4., 4.)}
MATCHED = ("O4", "S4", "OS4")
LOSS_FIELDS = ("intensity", "weighted_gradient", "weighted_relation", "total")
PATH_FIELDS = ("rms_output", "rms_Y_C", "rms_logit_C", "rms_context_only", "rms_logit_O", "rms_logit_S")
SOURCES = ("run_e2_scfr_readout_probe.py", "e2_scfr.py", "e2_scfr_diagnostics.py", "e2_scfr_evaluation.py",
           "e2_scfr_projection.py", "run_dcfd_frozen.py", "run_dpca_sourcewise.py", "run_e2_iccr_screen.py",
           "direct_fusion.py", "net.py", "lwpd.py", "train_direct_fusion.py", "e2_mcrl_v2_loss.py",
           "e2_mcrl_loss.py", "utils/loss.py", "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")


def replace_stream(features, index, mode):
    streams = list(features.chunk(3, dim=1))
    source = streams[index]
    if mode == "mean":
        replacement = source.mean((-2, -1), keepdim=True).expand_as(source)
    else:
        # Same cyclic spatial displacement as the archived post-CFR control.
        offsets = tuple(max(1, size // 2) for size in source.shape[-2:])
        replacement = source.roll(offsets, dims=(-2, -1))
    streams[index] = replacement
    return torch.cat(streams, dim=1)


def matched_gain(logit, displacement, target):
    """Find the fraction of a fixed logit perturbation with the requested image RMS."""
    initial = logit.sigmoid()
    full = (logit + displacement).sigmoid()
    if target <= 0:
        return initial, 0.
    if rms(full - initial) <= target:
        return full, 1.
    low, high = 0., 1.
    for _ in range(24):
        fraction = (low + high) * .5
        if rms((logit + fraction * displacement).sigmoid() - initial) < target:
            low = fraction
        else:
            high = fraction
    return (logit + high * displacement).sigmoid(), high


def path_probe(model, streams, recomposed, logits, parts, cached, optical, sar):
    base = logits.sigmoid()
    results, changes = {NORMAL: cached["normal"]}, {NORMAL: (0.,) * len(PATH_FIELDS)}
    context = recomposed.chunk(3, dim=1)[1]
    for branch, side in ((0, "O"), (2, "S")):
        removed = (logits - parts[branch]).sigmoid()
        label = f"Post-{side}"
        results[label] = cached[f"remove_{side}"]
        changes[label] = (rms(removed - base), 0., 0., 0.,
                          rms(parts[0]) if side == "O" else 0., rms(parts[2]) if side == "S" else 0.)
        for mode in ("mean", "shuffle"):
            pre = replace_stream(streams, branch, mode)
            altered = pre + model.recomposition(pre)
            pre_parts = logit_parts(model, altered)
            head_delta = tuple(new - old for new, old in zip(pre_parts, parts))
            pre_image = model.head(altered).sigmoid()
            label = f"Pre-{side}-{mode}"
            results[label] = path_metrics(quantize(pre_image), optical, sar)
            changes[label] = (rms(pre_image - base), rms(altered.chunk(3, dim=1)[1] - context),
                              rms(head_delta[1]), rms((logits + head_delta[1]).sigmoid() - base),
                              rms(head_delta[0]), rms(head_delta[2]))

            post = replace_stream(recomposed, branch, mode)
            post_image = model.head(post).sigmoid()
            post_delta = logit_parts(model, post)[branch] - parts[branch]
            label = f"Post-{side}-{mode}"
            results[label] = cached[f"{mode}_{side}"]
            changes[label] = (rms(post_image - base), 0., 0., 0.,
                              rms(post_delta) if side == "O" else 0., rms(post_delta) if side == "S" else 0.)
    return results, changes


def ordered_rows(path, ids):
    rows = [row for row in read_rows(path) if row["image"] not in ("mean", "std")]
    if [row["image"] for row in rows] != ids:
        raise ValueError(f"Unexpected archived scene order: {path}")
    return rows


def metrics_from(row, fields):
    return tuple(float(row[field]) if row[field] else None for field in fields)


def load_reference():
    archive_meta = ARCHIVED / "run_metadata.json"
    old = read_json(archive_meta)
    ids, pairs, manifest = data("val200")
    if (old["scene_ids"] != ids or old["split_manifest_sha256"] != sha256_file(manifest)
            or old["metric_profile"] != DEFAULT_PROFILE or old["output_policy"] != POLICY
            or old["inference_precision"] != "fp32"):
        raise ValueError("SCFR-J archive disagrees with the fixed val200 protocol")
    if any(sha256_file(Path(name)) != digest for name, digest in old["source_sha256"].items()):
        raise ValueError("SCFR-J historical scoring sources changed")
    record = old["checkpoints"][ARM]
    checkpoint = Path(record["checkpoint"])
    if sha256_file(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("SCFR-J checkpoint hash mismatch")
    metrics_file, diag_file, path_file = (ARCHIVED / ARM / name for name in ("metrics.csv", "diagnostics.csv", "path_metrics.csv"))
    archived = {scene: (metrics_from(metric, METRICS), metrics_from(diag, PAIR_FIELDS), ())
                for scene, metric, diag in zip(ids, ordered_rows(metrics_file, ids), ordered_rows(diag_file, ids))}
    paths = {scene: {} for scene in ids}
    expected = {"normal", "remove_O", "remove_S", "mean_O", "mean_S", "shuffle_O", "shuffle_S"}
    for row in read_rows(path_file):
        group, label = paths[row["image"]], row["intervention"]
        if label in group or label not in expected:
            raise ValueError("Duplicate or unexpected archived direct intervention")
        group[label] = metrics_from(row, PATH_METRICS)
    if any(set(rows) != expected for rows in paths.values()):
        raise ValueError("Archived direct intervention is incomplete")
    cache_files = (archive_meta, metrics_file, diag_file, path_file)
    return record, checkpoint, dict(zip(ids, pairs)), manifest, archived, paths, cache_files


def inputs_for(stage, pool, from_run, record, smoke):
    val32 = read_json(VAL32)["splits"]["val"]
    if len(val32) != 32 or len(set(val32)) != 32 or not set(val32) <= set(pool):
        raise ValueError("Expected the previously locked 32 validation scenes")
    if stage == "screen":
        return val32[:1] if smoke else val32, None
    meta_file = from_run / "run_metadata.json"
    meta = read_json(meta_file)
    baseline_manifest = from_run / "split_manifest.json"
    if (meta["stage"] != "screen" or meta["smoke"] or meta["scene_ids"] != val32
            or meta["checkpoint_sha256"] != record["checkpoint_sha256"]
            or meta["split_manifest_sha256"] != sha256_file(baseline_manifest)):
        raise ValueError("The holdout requires a completed screen of the same SCFR-J checkpoint and val32")
    screened = from_run / "gain_comparisons.json"
    return [scene for scene in pool if scene not in val32], {
        path.as_posix(): sha256_file(path) for path in (meta_file, baseline_manifest, screened)}


def export_gain_panels(work, ids, panels):
    registry, comparisons = {}, {}
    for name, results in panels.items():
        folder = work / name
        for label in results:
            (folder / label).mkdir(parents=True)
        contrasts = [(NORMAL, arm) for arm in results if arm != NORMAL]
        if name == "matched":
            contrasts.extend((("S4", "O4"), ("OS4", "O4"), ("S4", "OS4")))
        registry[name] = summarize(folder, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
        comparisons[name] = {f"{base}_vs_{arm}": values for (base, arm), values in
                             pair_table(metric_series(results), contrasts).items()}
    write_json(work / "gain_comparisons.json", comparisons)
    write_json(work / "registry_metrics.json", registry)


def export_paths(work, ids, path_rows, change_rows):
    measures, changes = {}, {}
    for _, label, *row in path_rows:
        measures.setdefault(label, []).append(row)
    for _, label, *row in change_rows:
        changes.setdefault(label, []).append(row)
    arrays = {label: np.array(rows, dtype=float) for label, rows in measures.items()}
    series = {name: {label: values[:, index] for label, values in arrays.items()}
              for index, name in enumerate(PATH_METRICS)}
    rms_pairs = {"rms_output": {label: np.array(rows)[:, 0] for label, rows in changes.items()}}
    comparisons = [(NORMAL, label) for label in arrays if label != NORMAL]
    contrasts = [(f"Post-{side}-{mode}", f"Pre-{side}-{mode}") for side in ("O", "S") for mode in ("mean", "shuffle")]
    contrasts += [(f"Post-{side}", f"Pre-{side}-mean") for side in ("O", "S")]
    paired = {f"{a}_vs_{b}": value for (a, b), value in pair_table(series, comparisons + contrasts).items()}
    rms_stats = {f"{a}_vs_{b}": value for (a, b), value in pair_table(rms_pairs, contrasts).items()}
    write_csv(work / "path_metrics.csv", ("image", "intervention", *PATH_METRICS), path_rows)
    write_csv(work / "path_changes.csv", ("image", "intervention", *PATH_FIELDS), change_rows)
    write_json(work / "path_summary.json", dict(scene_count=len(ids), paired_metrics=paired, paired_output_rms=rms_stats,
        mean_changes={label: dict(zip(PATH_FIELDS, np.mean(rows, axis=0).tolist())) for label, rows in changes.items()}))


@torch.inference_mode()
def run(work, stage, device, smoke=False, from_run=None, candidate=None):
    record, checkpoint, pool, manifest, archived, old_paths, cache_files = load_reference()
    ids, screen_evidence = inputs_for(stage, pool, from_run, record, smoke)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["architecture"], state["arm"]) != (SCFR.ARCHITECTURE, ARM):
        raise ValueError("Expected SCFR-J weights")
    model = SCFR().to(device).eval().requires_grad_(False)
    model.load_state_dict(state["model"], strict=True)
    original, relation = DirectFusionLosses().to(device), MCRLV2Loss().to(device)
    threshold = read_json(ARCHIVE)["sar_invalid_threshold"]
    gains = GAINS if stage == "screen" else {candidate: GAINS[candidate]}
    needed_gains = dict(gains, **{label: GAINS[label] for label in MATCHED})
    panels = {"fixed": {name: [] for name in (NORMAL, *gains)},
              "matched": {name: [] for name in (NORMAL, *MATCHED)}}
    path_rows, change_rows, losses = [], [], []
    for index, scene in enumerate(ids, 1):
        _, sar_u8, ycc, (optical, sar) = source_pair(pool[scene], device)
        optical_u8 = ycc[:, :, 0]
        valid = torch.as_tensor(sar_u8 > threshold, device=device)[None, None]
        streams = model.streams(optical, sar)
        features = streams + model.recomposition(streams)
        logit = model.head(features)
        baseline = logit.sigmoid()
        parts = logit_parts(model, features)
        split_logit = sum(parts)
        # Separate convolutions group FP32 additions differently, especially near logit cancellation.
        # Check the rendered image with the same tolerance as the archived SCFR path evaluation.
        if not (torch.isfinite(logit).all() and torch.isfinite(split_logit).all()
                and torch.allclose(split_logit.sigmoid(), baseline, rtol=1e-5, atol=2e-6)):
            raise FloatingPointError(f"SCFR-J split logits disagree with the joint output on scene {scene}")
        if stage == "screen":
            paths, changes = path_probe(model, streams, features, logit, parts, old_paths[scene], optical_u8, sar_u8)
            path_rows.extend((scene, label, *row) for label, row in paths.items())
            change_rows.extend((scene, label, *row) for label, row in changes.items())

        def components(image):
            main, intensity, grad = original.fusion(optical, sar, image, valid, 10.)
            rel = REL_WEIGHT * relation(image, optical, sar, valid, direct_grad=False)[0]["L_sat"]
            return loss_values((intensity, 10. * grad, rel, main + rel))

        base_loss = components(baseline)
        displacements = {label: (a - 1.) * parts[0] + (b - 1.) * parts[2] for label, (a, b) in needed_gains.items()}
        fixed = {label: (logit + delta).sigmoid() for label, delta in displacements.items()}
        for name, panel in panels.items():
            panel[NORMAL].append(archived[scene])
            budget = min(rms(fixed[label] - baseline) for label in MATCHED) if name == "matched" else None
            losses.append((scene, name, NORMAL, 1., 1., budget, 0., *base_loss, *([0.] * 4)))
            for label in panel:
                if label == NORMAL:
                    continue
                image, factor = ((fixed[label], 1.) if budget is None else
                                 matched_gain(logit, displacements[label], budget))
                alpha, beta = (1. + factor * (value - 1.) for value in needed_gains[label])
                actual = rms(image - baseline)
                if budget is not None and abs(actual - budget) > 1e-7:
                    raise FloatingPointError(f"Image RMS matching failed on {scene} {label}")
                values = components(image)
                losses.append((scene, name, label, alpha, beta, budget, actual, *values,
                               *(after - before for after, before in zip(values, base_loss))))
                panel[label].append(score(quantize(image), optical_u8, sar_u8))
        print(f"{stage} {index}/{len(ids)} {scene}", flush=True)

    if stage == "screen":
        export_paths(work, ids, path_rows, change_rows)
    split = dict(train=[], val=ids, test=[])
    manifest_file = work / "split_manifest.json"
    write_json(manifest_file, dict(parent_manifest=manifest.as_posix(), parent_manifest_sha256=sha256_file(manifest),
              val32_manifest=VAL32.as_posix(), val32_manifest_sha256=sha256_file(VAL32),
              splits=split, splits_sha256=digest_splits(split)))
    fields = ("image", "panel", "arm", "alpha", "beta", "target_rms", "actual_rms", *LOSS_FIELDS,
              *(f"delta_{name}" for name in LOSS_FIELDS))
    write_csv(work / "gain_losses.csv", fields, losses)
    buckets = {}
    for row in losses:
        buckets.setdefault((row[1], row[2]), []).append((*row[3:5], row[6], *row[-4:]))
    write_csv(work / "gain_loss_summary.csv", ("panel", "arm", "count", "mean_alpha", "mean_beta", "mean_actual_rms",
              *(f"mean_delta_{name}" for name in LOSS_FIELDS)), ((panel, label, len(rows), *np.mean(rows, axis=0))
              for (panel, label), rows in buckets.items()))
    export_gain_panels(work, ids, panels)
    write_json(work / "run_metadata.json", dict(stage=stage, smoke=smoke, scene_ids=ids, checkpoint=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"], split_manifest_sha256=sha256_file(manifest_file),
        device=device_identity(device), inference_precision="fp32", metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
        output_objective=dict(gradient_weight=10., lambda_r=REL_WEIGHT, sar_invalid_threshold=threshold),
        gains=gains, matched_directions={label: GAINS[label] for label in MATCHED},
        matched_budget="per-scene minimum output RMS of fixed O4/S4/OS4",
        archived_inputs={file.as_posix(): sha256_file(file) for file in cache_files},
        screen_evidence=screen_evidence, source_sha256={name: sha256_file(Path(name)) for name in SOURCES}))


def register(output):
    meta_path = output / "run_metadata.json"
    meta = read_json(meta_path)
    if meta["smoke"]:
        raise ValueError("Smoke results are excluded from formal registration")
    source = output / "registry_metrics.json"
    tag = hashlib.sha256(output.as_posix().encode()).hexdigest()[:12].upper()
    entries = []
    for panel, rows in read_json(source).items():
        group = f"QXS-E2-SCFR-J-P0-{meta['stage']}-{tag}-{panel}"
        for arm, metrics in rows.items():
            folder = output / panel / arm
            entries.append(dict(id=f"{group}-{arm}", comparable_group=group, method=f"{ARM} {arm}", dataset="QXS-SAROPT",
                task="engineering", status="diagnostic_fixed_subset", split="val", offset=0,
                sample_count=len(meta["scene_ids"]), selected_scene_ids=meta["scene_ids"], result_dir=folder.as_posix(),
                metadata_path=meta_path.as_posix(), raw_metrics=(folder / "metrics.csv").as_posix(),
                checkpoint=meta["checkpoint"], checkpoint_sha256=meta["checkpoint_sha256"],
                split_manifest=(output / "split_manifest.json").as_posix(), split_manifest_sha256=meta["split_manifest_sha256"],
                metric_profile=DEFAULT_PROFILE, output_policy=POLICY, metrics=metrics,
                metric_source=dict(type="json_paths", path=source.as_posix(),
                                   paths={key: [panel, arm, key] for key in metrics})))
    register_many_safely(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("screen", "holdout168"), default="screen")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--candidate", choices=tuple(GAINS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if args.register_only:
        register(args.output_dir)
        return
    if args.stage == "holdout168" and (not args.from_run or not args.candidate or args.smoke):
        parser.error("holdout168 requires one --candidate and a completed --from-run screen")
    if args.stage == "screen" and (args.from_run or args.candidate):
        parser.error("The screen runs the locked val32 and all fixed gains")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    use_fp32()
    work = begin_run(args.output_dir)
    run(work, args.stage, torch.device(args.device), args.smoke, args.from_run, args.candidate)
    work.rename(args.output_dir)
    if not args.smoke:
        register(args.output_dir)


if __name__ == "__main__":
    main()
