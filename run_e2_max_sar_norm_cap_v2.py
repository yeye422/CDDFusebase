"""One matched Max-SARCap pilot with calibration on real optimizer windows."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import run_e2_gradient_coordination as matched
import run_e2_gradient_ownership as ownership
import run_e2_max_sar_norm_cap as v1
from e2_frozen_mechanism_inputs import cached_report, lock, publish
from run_dcfd_frozen import device_identity
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending


CALIBRATION_UPDATES = 32
QUANTILE = 0.75
SOURCES = (Path(__file__).name, *v1.SOURCES)
TRACE_FIELDS = ("update", "group", *v1.SOURCE_FIELDS, "phase", "group_preclip_norm", "group_postclip_norm",
                "global_preclip_norm", "global_postclip_norm", "global_clip_scale", "adamw_step_norm")


class UpdateCalibration:
    def __init__(self):
        self.ratios = {group: [] for group in v1.TARGETS}
        self.thresholds = None
        self.windows = 0

    def observe(self, stats):
        if self.thresholds is not None or self.windows == CALIBRATION_UPDATES:
            raise RuntimeError("Max-SARCap thresholds are already locked")
        if tuple(row[0] for row in stats) != v1.TARGETS:
            raise ValueError("Expected one gradient measurement for each calibrated group")
        self.windows += 1
        for row in stats:
            ratio = row[4]
            if ratio is not None and math.isfinite(ratio) and ratio > 0:
                self.ratios[row[0]].append(ratio)

    def freeze(self):
        if self.thresholds is not None:
            raise RuntimeError("Max-SARCap thresholds are already locked")
        if self.windows != CALIBRATION_UPDATES:
            raise RuntimeError("Complete all calibration updates before locking thresholds")
        if any(len(values) < CALIBRATION_UPDATES // 2 for values in self.ratios.values()):
            raise FloatingPointError("Insufficient finite, positive calibration ratios")
        self.thresholds = {group: float(np.quantile(values, QUANTILE, method="linear"))
                           for group, values in self.ratios.items()}
        return dict(thresholds=self.thresholds, quantile=QUANTILE, valid_ratio_counts={
            group: len(values) for group, values in self.ratios.items()
        }, calibration_updates=CALIBRATION_UPDATES, first_constrained_update=CALIBRATION_UPDATES + 1)


class WindowNormCap(v1.NormCap):
    @torch.no_grad()
    def observe_uncapped(self):
        """Collect source norms from the effective batch and leave parameter gradients untouched."""
        result = []
        for group, span, _ in self.blocks():
            optical, sar = (torch.cat([term.flatten() for term in source[span]]) for source in self.slots)
            stats = v1.source_stats(optical, sar)
            result.append((group, *stats, None, 1.0, stats[1], stats[3], False))
        for source in self.slots:
            for buffer in source:
                buffer.zero_()
        return result


def train(folder, protocol, state, pairs, device):
    if cached_report(folder, protocol):
        return ownership.read_json(folder / "run_metadata.json")
    work = pending(folder)
    model, optimizer, args = ownership.setup_training(state, device)
    criterion, slots = v1.MaxSourceLoss().to(device), WindowNormCap(model)
    dataset = ownership.OpticalSARDataset(pairs, training=True, **protocol["patch"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    estimator = UpdateCalibration()
    exposure = hashlib.sha256()
    seen, rows, total = [], [], 0.0
    optimizer.zero_grad(set_to_none=True)
    for i, (optical, sar, valid, ids) in enumerate(loader, 1):
        seen.extend(ids)
        for tensor in (optical, sar, valid):
            exposure.update(memoryview(tensor.contiguous().numpy()).cast("B"))
        optical, sar, valid = (x.to(device, non_blocking=True) for x in (optical, sar, valid))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, _ = ownership.trainer.forward_losses(model, criterion, optical, sar, valid, args)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite loss at microbatch {i}")
        total += value
        slots.backward(loss, criterion.source_terms, args.accumulation_steps)
        criterion.source_terms = None
        if i % args.accumulation_steps:
            continue
        update = i // args.accumulation_steps
        if update <= CALIBRATION_UPDATES:
            stats = slots.observe_uncapped()
            estimator.observe(stats)
            phase = "calibration"
        else:
            stats = slots.apply(estimator.thresholds)
            phase = "constrained"
        group_before = slots.group_norms()
        before = float(torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad, error_if_nonfinite=True))
        group_after = slots.group_norms()
        after = v1.combined_norm(p.grad for p in parameters if p.grad is not None)
        scale = min(1.0, args.clip_grad / (before + 1e-6))
        weights = slots.snapshot()
        optimizer.step()
        steps = slots.step_norms(weights)
        del weights
        optimizer.zero_grad(set_to_none=True)
        if update == CALIBRATION_UPDATES:
            frozen = estimator.freeze()
            ownership.write_json(work / "thresholds.json", frozen)
            print(f"Locked update-scale thresholds: {frozen['thresholds']}", flush=True)
        for row in stats:
            name = row[0]
            rows.append((update, *row, phase, group_before[name], group_after[name], before, after, scale, steps[name]))
        if update == 1 or update % 16 == 0:
            print(f"{v1.ARM} V2: {update}/{protocol['updates']} updates ({phase})", flush=True)
    if (
        seen != protocol["training_scene_ids"] or exposure.hexdigest() != protocol["augmented_input_sha256"]
        or i != protocol["updates"] * args.accumulation_steps or not all(p.isfinite().all() for p in parameters)
    ):
        raise RuntimeError("Candidate did not match the archived Max data exposure or budget")
    write_csv(work / "gradient_trace.csv", TRACE_FIELDS, rows)
    cap_index = TRACE_FIELDS.index("capped")
    clip_index = TRACE_FIELDS.index("global_clip_scale")
    treated = protocol["updates"] - CALIBRATION_UPDATES
    rates = {f"{g}_constrained_cap_fraction": sum(r[1] == g and r[cap_index] for r in rows) / treated for g in v1.TARGETS}
    path = folder / "checkpoint.pth"
    torch.save(dict(model=model.state_dict(), updates=protocol["updates"]), work / path.name)
    record = dict(
        protocol, checkpoint=path.as_posix(), checkpoint_sha256=ownership.sha256_file(work / path.name),
        training_metrics=dict(loss=total / i, global_clipped_update_fraction=sum(r[clip_index] < 1 for r in rows)
                              / len(rows), **rates),
        thresholds=frozen["thresholds"], constrained_updates=treated,
    )
    publish(folder, work, record, SOURCES, seen)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--output-root", type=Path, default=Path("test_result/e2_max_sar_norm_cap_v2"))
    parser.add_argument("--smoke", action="store_true", help="One-scene Max gradient check without optimizer updates")
    args = parser.parse_args()
    device = cuda_device(args.device)
    ids, pairs, record = lock("val200")
    prior, archive, train_ids, exposure = matched.archive(ids, record)
    state = ownership.load(record["checkpoint"])
    if args.smoke:
        v1.smoke(state, pairs[0], device)
        return
    ordered = ownership.training_pairs(state["args"])
    if [p[0].stem for p in ordered] != train_ids or device_identity(device) != prior["device"]:
        raise ValueError("Training order or CUDA environment differs from Max")
    keys = ("device", "precision", "optimizer", "train_manifest", "train_manifest_sha256", "seed", "updates",
            "batch_size", "accumulation_steps", "patch", "objective", "training_order_sha256")
    protocol = dict(
        record, **{k: prior[k] for k in keys}, training_scene_ids=train_ids, augmented_input_sha256=exposure,
        calibration_updates=CALIBRATION_UPDATES, calibration_quantile=QUANTILE, first_constrained_update=CALIBRATION_UPDATES + 1,
        ownership_archive_sha256=ownership.sha256_file(matched.ARCHIVE / "run_metadata.json"),
    )
    destination = args.output_root / "val200"
    if cached_report(destination, protocol):
        v1.register(destination, ownership.read_json(destination / "run_metadata.json"))
        return
    saved = train(args.output_root / "training", protocol, state, ordered, device)
    results = {arm: archive[arm] for arm in v1.CONTROLS}
    results[v1.ARM] = list(v1.evaluate(saved["checkpoint"], pairs, device))
    work = pending(destination)
    for arm in results:
        (work / arm).mkdir()
    metrics = summarize(work, ids, results, [(c, v1.ARM) for c in v1.CONTROLS],
                        diagnostic_fields=(), source_metrics=())
    outcome = v1.screen(work / "paired_comparison.csv")
    outcome["thresholds"] = saved["thresholds"]
    outcome["constrained_updates"] = saved["constrained_updates"]
    outcome["intervention_rates"] = {g: saved["training_metrics"][f"{g}_constrained_cap_fraction"] for g in v1.TARGETS}
    ownership.write_json(work / "decision.json", outcome)
    paths = prior["evaluation_checkpoints"]
    checkpoints = {arm: dict(checkpoint=paths[arm]["path"], checkpoint_sha256=paths[arm]["sha256"]) for arm in v1.CONTROLS}
    checkpoints[v1.ARM] = {key: saved[key] for key in ("checkpoint", "checkpoint_sha256")}
    tag = hashlib.sha256(destination.as_posix().encode()).hexdigest()[:12]
    final = dict(protocol, group=f"QXS-E2-MAX-SAR-NORM-CAP-V2-{tag}", metrics=metrics, checkpoint_records=checkpoints,
                 training_metadata_sha256=ownership.sha256_file(Path(saved["checkpoint"]).parent / "run_metadata.json"))
    publish(destination, work, final, SOURCES, ids)
    v1.register(destination, ownership.read_json(destination / "run_metadata.json"))
    print(outcome, flush=True)


if __name__ == "__main__":
    main()
