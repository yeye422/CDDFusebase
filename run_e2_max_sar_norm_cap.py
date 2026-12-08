"""Calibrate and test a grouped SAR gradient norm cap under the exact Max objective."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import l1_loss
from torch.utils.data import DataLoader

import run_e2_gradient_coordination as v2
import run_e2_gradient_ownership as v1
from e2_frozen_mechanism_inputs import DATA, MANIFEST, cached_report, inputs, lock, publish
from run_dcfd_frozen import device_identity, quantize
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32_full import register_results
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from utils.dataset_os import manifest_pairs


ARM = "Max-SARCap"
CONTROLS = (v1.PARENT, v1.CONTROL)
TARGETS = v2.TARGETS
CALIBRATION_COUNT = 32
SOURCES = (Path(__file__).name, *v2.SOURCES)
SOURCE_FIELDS = ("optical_norm", "sar_norm_before", "cosine", "sar_over_optical_before",
                 "tau", "sar_scale", "sar_norm_after", "sar_over_optical_after", "capped")


class MaxSourceLoss(v1.OwnershipLoss):
    def __init__(self):
        super().__init__(v1.CONTROL)
        self.source_terms = None

    def fusion(self, optical, sar, fused, valid, gradient_weight):
        with torch.autocast(fused.device.type, enabled=False):
            optical, sar, fused = optical.float(), sar.float(), fused.float()
            intensity = l1_loss(fused, torch.where(valid > .5, torch.maximum(optical, sar), optical))
            go, gs, gf = map(self.sobel, (optical, sar, fused))
            target = torch.where(valid > .5, torch.maximum(go, gs), go)
            error = (gf - target).abs()
            ws = self.sar_weight(go, gs, valid)
            self.source_terms = (float(gradient_weight) * ((1 - ws) * error).mean(),
                                 float(gradient_weight) * (ws * error).mean())
            gradient = l1_loss(gf, target)
        return intensity + float(gradient_weight) * gradient, intensity, gradient


def source_stats(optical, sar):
    on, sn = float(optical.norm()), float(sar.norm())
    if not math.isfinite(on) or not math.isfinite(sn):
        raise FloatingPointError("Non-finite source-gradient norm")
    cosine = max(-1.0, min(1.0, float(optical.dot(sar)) / (on * sn))) if on > 0 and sn > 0 else None
    return on, sn, cosine, sn / on if on > 0 else None


def cap_sar(optical, sar, tau):
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("The calibrated SAR/O cap must be finite and positive")
    on, sn, cosine, ratio = source_stats(optical, sar)
    scale = min(1., tau * on / (sn + 1e-12)) if sn > tau * on else 1.
    capped = sn * scale
    return sar * (scale - 1), (on, sn, cosine, ratio, tau, scale, capped, capped / on if on else None, scale < 1)


class NormCap(v2.GroupGradients):
    def blocks(self):
        offset = 0
        for name, size in zip(TARGETS, self.sizes):
            end = offset + size
            yield name, slice(offset, end), self.parameters[offset:end]
            offset = end

    @torch.no_grad()
    def apply(self, thresholds):
        rows = []
        for name, span, params in self.blocks():
            optical, sar = (torch.cat([g.flatten() for g in source[span]]) for source in self.slots)
            delta, stats = cap_sar(optical, sar, thresholds[name])
            for p, correction in zip(params, delta.split([p.numel() for p in params])):
                if p.grad is not None:
                    p.grad.add_(correction.reshape_as(p))
            rows.append((name, *stats))
        for source in self.slots:
            for buffer in source:
                buffer.zero_()
        return rows

    @torch.no_grad()
    def group_norms(self):
        return {name: combined_norm(p.grad for p in params if p.grad is not None)
                for name, _, params in self.blocks()}

    @torch.no_grad()
    def snapshot(self):
        return {name: [p.detach().clone() for p in params] for name, _, params in self.blocks()}

    @torch.no_grad()
    def step_norms(self, before):
        return {name: combined_norm(p.detach() - b for p, b in zip(params, before[name]))
                for name, _, params in self.blocks()}


def combined_norm(tensors):
    return float(torch.linalg.vector_norm(torch.stack([g.norm() for g in tensors])))


def calibration_pairs(training_ids):
    available = [p for p in manifest_pairs(DATA, MANIFEST)[0]["train"] if p[0].stem not in training_ids]
    if len(available) < CALIBRATION_COUNT:
        raise ValueError("Insufficient disjoint calibration scenes")
    return [available[i] for i in np.linspace(0, len(available) - 1, CALIBRATION_COUNT, dtype=int)]


def measure(state, pairs, device):
    model = v1.make_model(state, device).eval()
    criterion = MaxSourceLoss().to(device)
    slots = NormCap(model)
    for i, pair in enumerate(pairs, 1):
        optical, sar, *_ = inputs(pair, device)
        valid = sar > state["args"]["invalid_threshold"]
        with torch.no_grad():
            encoded = model.encode_pair(optical, sar)
        fused = model.reconstruct(optical, *model.fuse_features(*encoded))
        criterion.fusion(optical, sar, fused, valid, state["args"]["gradient_weight"])
        vectors = tuple(torch.autograd.grad(term, slots.parameters, retain_graph=j == 0, allow_unused=True)
                        for j, term in enumerate(criterion.source_terms))
        criterion.source_terms = None
        for name, span, params in slots.blocks():
            optical_vector, sar_vector = (
                torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten()
                           for p, g in zip(params, source[span])])
                for source in vectors
            )
            yield (pair[0].stem, name, *source_stats(optical_vector, sar_vector))
        if i == 1 or i % 8 == 0:
            print(f"Frozen calibration: {i}/{len(pairs)}", flush=True)


def threshold_summary(rows):
    limits = {}
    for name in TARGETS:
        ratios = [r[-1] for r in rows if r[1] == name and r[-1] is not None and math.isfinite(r[-1]) and r[-1] > 0]
        if len(ratios) < CALIBRATION_COUNT // 2:
            raise ValueError(f"Insufficient nondegenerate frozen gradients for {name}")
        limits[name] = float(np.median(ratios))
    return limits


def calibrate(folder, record, state, training_ids, device):
    pairs = calibration_pairs(set(training_ids))
    ids = [p[0].stem for p in pairs]
    source = dict(checkpoint=record["checkpoint"], checkpoint_sha256=record["checkpoint_sha256"],
                  split_manifest=MANIFEST.as_posix(), split_manifest_sha256=v1.sha256_file(MANIFEST),
                  device=device_identity(device), calibration_method="group_median_positive_scene_ratio",
                  split="train", inference_precision="fp32_no_tf32")
    if not cached_report(folder, dict(source, scene_ids=ids)):
        rows = list(measure(state, pairs, device))
        work = pending(folder)
        write_csv(work / "frozen_source_gradients.csv",
                  ("scene", "group", "optical_norm", "sar_norm", "cosine", "sar_over_optical"), rows)
        v1.write_json(work / "thresholds.json", threshold_summary(rows))
        publish(folder, work, source, SOURCES, ids)
    file = folder / "thresholds.json"
    thresholds = v1.read_json(file)
    tag = hashlib.sha256(folder.as_posix().encode()).hexdigest()[:12]
    identifier = f"QXS-E2-MAX-SAR-NORM-CAP-V1-CALIBRATION-{tag}"
    v1.register_many_safely([dict(
        id=identifier, comparable_group=identifier, method=ARM, dataset="QXS-SAROPT", task="diagnostic",
        status="diagnostic_fixed_subset", split="train", offset=0, sample_count=len(ids), selected_scene_ids=ids,
        checkpoint=source["checkpoint"], checkpoint_sha256=source["checkpoint_sha256"],
        split_manifest=source["split_manifest"], split_manifest_sha256=source["split_manifest_sha256"],
        result_dir=folder.as_posix(), metadata_path=(folder / "run_metadata.json").as_posix(),
        raw_metrics=(folder / "frozen_source_gradients.csv").as_posix(),
        metric_profile="frozen_max_source_gradient_ratio", output_policy="float_gradient", metrics=thresholds,
        metric_source=dict(type="json_paths", path=file.as_posix(), paths={k: [k] for k in thresholds}),
    )])
    print(thresholds, flush=True)


def train(folder, source, state, pairs, device):
    path = folder / "checkpoint.pth"
    if cached_report(folder, source):
        return v1.read_json(folder / "run_metadata.json")
    model, optimizer, args = v1.setup_training(state, device)
    criterion, slots = MaxSourceLoss().to(device), NormCap(model)
    dataset = v1.OpticalSARDataset(pairs, training=True, **source["patch"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    parameters = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]
    exposure = hashlib.sha256()
    seen, rows, total = [], [], 0.
    optimizer.zero_grad(set_to_none=True)
    for i, (optical, sar, valid, ids) in enumerate(loader, 1):
        seen.extend(ids)
        for tensor in (optical, sar, valid):
            exposure.update(memoryview(tensor.contiguous().numpy()).cast("B"))
        optical, sar, valid = (x.to(device, non_blocking=True) for x in (optical, sar, valid))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, _ = v1.trainer.forward_losses(model, criterion, optical, sar, valid, args)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(f"Invalid loss at microbatch {i}")
        total += value
        slots.backward(loss, criterion.source_terms, args.accumulation_steps)
        criterion.source_terms = None
        if i % args.accumulation_steps == 0:
            update = i // args.accumulation_steps
            stats = slots.apply(source["thresholds"])
            group_before = slots.group_norms()
            before = float(torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad, error_if_nonfinite=True))
            group_after = slots.group_norms()
            after = combined_norm(p.grad for p in parameters if p.grad is not None)
            scale = min(1., args.clip_grad / (before + 1e-6))
            weights = slots.snapshot()
            optimizer.step()
            steps = slots.step_norms(weights)
            del weights
            for row in stats:
                name = row[0]
                rows.append((update, *row, group_before[name], group_after[name], before, after, scale, steps[name]))
            optimizer.zero_grad(set_to_none=True)
            if update == 1 or update % 16 == 0:
                print(f"{ARM}: {update}/{source['updates']}", flush=True)
    if (seen != source["training_scene_ids"] or exposure.hexdigest() != source["augmented_input_sha256"]
            or i != source["updates"] * args.accumulation_steps or not all(p.isfinite().all() for p in parameters)):
        raise RuntimeError("Candidate did not match the Max training exposure or budget")
    work = pending(folder)
    fields = ("update", "group", *SOURCE_FIELDS, "group_preclip_norm", "group_postclip_norm",
              "global_preclip_norm", "global_postclip_norm", "global_clip_scale", "adamw_step_norm")
    write_csv(work / "gradient_trace.csv", fields, rows)
    cap_index = fields.index("capped")
    clip_index = fields.index("global_clip_scale")
    rates = {f"{g}_cap_fraction": sum(r[1] == g and r[cap_index] for r in rows) / source["updates"] for g in TARGETS}
    torch.save(dict(model=model.state_dict(), updates=source["updates"]), work / path.name)
    result = dict(source, checkpoint=path.as_posix(), checkpoint_sha256=v1.sha256_file(work / path.name),
                  training_metrics=dict(loss=total / i, global_clipped_update_fraction=sum(r[clip_index] < 1 for r in rows)
                                        / len(rows), **rates))
    publish(folder, work, result, SOURCES, seen)
    return result


@torch.inference_mode()
def evaluate(checkpoint, pairs, device):
    model = v1.make_model(v1.load(checkpoint), device).eval()
    for i, pair in enumerate(pairs, 1):
        o, s, _, optical, sar = inputs(pair, device)
        image = quantize(model(o, s))
        yield (v1.FusionEvaluator.metric_vector(image, optical, sar), (), ())
        if i == 1 or i % 50 == 0 or i == len(pairs):
            print(f"{ARM}: val {i}/{len(pairs)}", flush=True)


def screen(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        paired = {(r["control"], r["metric"]): r for r in csv.DictReader(file) if r["candidate"] == ARM}
    reports = {}
    for arm in CONTROLS:
        statistics = {m: paired[arm, m] for m in (*v2.STRUCTURE, "PSNR", *v1.GUARDS)}
        gains, losses, deltas = [], [], {}
        for metric, row in statistics.items():
            if not row["ci_low"] or not row["ci_high"] or int(row["common_count"]) < 140:
                continue
            direction = v1.GUARDS.get(metric, 1)
            deltas[metric] = direction * float(row["candidate_minus_control"])
            low, high = sorted(direction * float(row[k]) for k in ("ci_low", "ci_high"))
            if low > 0:
                gains.append(metric)
            if high < 0:
                losses.append(metric)
        passed = (len(deltas) == len(statistics) and sum(deltas[m] > 0 for m in v2.STRUCTURE) >= 3
                  and "SCD" in gains and bool({"SSIM", "MS_SSIM"} & set(gains))
                  and min(deltas["PSNR"], deltas["Nabf"]) >= 0 and not (set(v1.GUARDS) & set(losses)))
        reports[arm] = dict(passed=passed, favorable_deltas=deltas, supported_gains=gains,
                            supported_deteriorations=losses,
                            common_counts={m: int(r["common_count"]) for m, r in statistics.items()})
    return dict(passed=all(r["passed"] for r in reports.values()), comparisons=reports)


def register(destination, meta):
    register_results(destination, meta)
    folder = Path(meta["checkpoint_records"][ARM]["checkpoint"]).parent
    source = (folder / "run_metadata.json").as_posix()
    rec = v1.read_json(Path(source))
    identifier = f"{meta['group']}-TRAIN"
    metrics = rec["training_metrics"]
    v1.register_many_safely([dict(
        id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=ARM, task="training",
        status="training_complete", split="train", offset=0, sample_count=len(rec["scene_ids"]),
        split_manifest=rec["train_manifest"], split_manifest_sha256=rec["train_manifest_sha256"],
        checkpoint=rec["checkpoint"], checkpoint_sha256=rec["checkpoint_sha256"],
        parent_checkpoint=meta["checkpoint"], parent_checkpoint_sha256=meta["checkpoint_sha256"],
        result_dir=folder.as_posix(), metadata_path=source, raw_metrics=(folder / "gradient_trace.csv").as_posix(),
        metric_profile="training_loss", output_policy="float_loss", metrics=metrics,
        metric_source=dict(type="json_paths", path=source, paths={m: ["training_metrics", m] for m in metrics}),
    )])


def smoke(state, pair, device):
    model, _, args = v1.setup_training(state, device)
    o, s, *_ = inputs(pair, device)
    o, s = (x[..., :96, :96].contiguous() for x in (o, s))
    valid = (s > args.invalid_threshold).float()
    criterion, slots = MaxSourceLoss().to(device), NormCap(model)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        loss, _ = v1.trainer.forward_losses(model, criterion, o, s, valid, args)
        with torch.no_grad():
            control, _ = v1.trainer.forward_losses(model, v1.OwnershipLoss(v1.CONTROL).to(device), o, s, valid, args)
    torch.testing.assert_close(loss, control, atol=0, rtol=0)
    slots.backward(loss, criterion.source_terms, args.accumulation_steps)
    rows = slots.apply(dict.fromkeys(TARGETS, 1.))
    before = slots.group_norms()
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad, error_if_nonfinite=True)
    after = slots.group_norms()
    if any(after[g] > before[g] + 1e-6 for g in TARGETS):
        raise FloatingPointError("Global clipping increased a group norm")
    print(rows, flush=True)
    print("Exact Max loss and one-scene BF16 backward and clipping verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "val200"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--output-root", type=Path, default=Path("test_result/e2_max_sar_norm_cap_v1"))
    parser.add_argument("--smoke", action="store_true", help="With calibrate, exercise the gradient path on one scene")
    args = parser.parse_args()
    if args.smoke and args.stage != "calibrate":
        parser.error("--smoke applies to calibrate")
    device = cuda_device(args.device)
    ids, pairs, record = lock("val200")
    prior, archive, training_ids, exposure = v2.archive(ids, record)
    state = v1.load(record["checkpoint"])
    folder = args.output_root / "calibration"
    if args.stage == "calibrate":
        if args.smoke:
            smoke(state, pairs[0], device)
        else:
            calibrate(folder, record, state, training_ids, device)
        return
    calibration = {"checkpoint_sha256": record["checkpoint_sha256"], "split_manifest_sha256": v1.sha256_file(MANIFEST),
                   "inference_precision": "fp32_no_tf32", "calibration_method": "group_median_positive_scene_ratio",
                   "device": device_identity(device),
                   "scene_ids": [p[0].stem for p in calibration_pairs(set(training_ids))]}
    if not cached_report(folder, calibration):
        raise FileNotFoundError("Complete calibrate before val200")
    thresholds = v1.read_json(folder / "thresholds.json")
    ordered = v1.training_pairs(state["args"])
    if [p[0].stem for p in ordered] != training_ids or device_identity(device) != prior["device"]:
        raise ValueError("Training order or CUDA environment differs from Max")
    keys = ("device", "precision", "optimizer", "train_manifest", "train_manifest_sha256", "seed", "updates",
            "batch_size", "accumulation_steps", "patch", "objective", "training_order_sha256")
    protocol = dict(record, **{k: prior[k] for k in keys}, training_scene_ids=training_ids,
                    augmented_input_sha256=exposure, thresholds=thresholds,
                    calibration_metadata_sha256=v1.sha256_file(folder / "run_metadata.json"),
                    ownership_archive_sha256=v1.sha256_file(v2.ARCHIVE / "run_metadata.json"))
    destination = args.output_root / "val200"
    if cached_report(destination, protocol):
        register(destination, v1.read_json(destination / "run_metadata.json"))
        return
    saved = train(args.output_root / "training", protocol, state, ordered, device)
    results = {name: archive[name] for name in CONTROLS}
    results[ARM] = list(evaluate(saved["checkpoint"], pairs, device))
    work = pending(destination)
    for arm in results:
        (work / arm).mkdir()
    metrics = summarize(work, ids, results, [(c, ARM) for c in CONTROLS], diagnostic_fields=(), source_metrics=())
    outcome = screen(work / "paired_comparison.csv")
    v1.write_json(work / "decision.json", outcome)
    paths = prior["evaluation_checkpoints"]
    controls = {arm: dict(checkpoint=paths[arm]["path"], checkpoint_sha256=paths[arm]["sha256"]) for arm in CONTROLS}
    controls[ARM] = {key: saved[key] for key in ("checkpoint", "checkpoint_sha256")}
    tag = hashlib.sha256(destination.as_posix().encode()).hexdigest()[:12]
    final = dict(protocol, group=f"QXS-E2-MAX-SAR-NORM-CAP-V1-{tag}", metrics=metrics, checkpoint_records=controls)
    publish(destination, work, final, SOURCES, ids)
    register(destination, v1.read_json(destination / "run_metadata.json"))
    print(outcome, flush=True)


if __name__ == "__main__":
    main()
