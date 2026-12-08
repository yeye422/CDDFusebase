"""Norm-calibrated V2 coordination with locked audit32 and matched val200 controls."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import run_e2_gradient_coordination as v2
import run_e2_gradient_ownership as v1
from e2_frozen_mechanism_inputs import cached_report, inputs, lock, publish
from run_dcfd_frozen import device_identity, quantize
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32_full import register_results
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending


ARCHIVE = Path("test_result/e2_gradient_coordination_v2/val200")
ARM, PRIOR = "V3", "V2"
CONTROLS = (v1.PARENT, v1.CONTROL, PRIOR)
SOURCE_PATHS = (Path(__file__).name, *v2.SOURCES)
FIELDS = (
    "optical_norm", "sar_norm", "cosine", "sum_norm", "projected_norm", "preserved_source",
    "calibration_scale", "calibrated_norm", "weak_orthogonal_retention", "orthogonality_cosine",
)


def calibrate(optical, sar):
    """Return the additive correction to the unmodified source-gradient sum."""
    correction, stats = v2.coordinate(optical, sar)
    o_norm, s_norm, _, _, projected, anchor = stats
    if anchor == "none":
        return correction, (*stats, 1.0, projected, None, None)
    strong, weak = (sar, optical) if anchor == "sar" else (optical, sar)
    high, low = max(o_norm, s_norm), min(o_norm, s_norm)
    orthogonal = weak + correction
    orthogonal_norm = float(orthogonal.norm())
    retention = orthogonal_norm / low if low else 0.0
    # Normalize against the original weak norm to stay stable when its projected norm is near zero.
    orthogonality = float(strong.dot(orthogonal)) / (high * low) if low else 0.0
    calibrated = min(1.0, high / (projected + 1e-12))
    result = (optical + sar + correction) * calibrated
    final_norm = float(result.norm())
    if (not all(map(math.isfinite, (retention, orthogonality, final_norm)))
            or abs(orthogonality) > 2e-4 or retention > 1.0002 or final_norm > 1.0002 * high):
        raise FloatingPointError("Invalid projection or calibrated gradient norm")
    return result - (optical + sar), (*stats, calibrated, final_norm, retention, orthogonality)


class CalibratedGradients(v2.GroupGradients):
    @torch.no_grad()
    def apply(self):
        rows = []
        offset = 0
        for name, size in zip(v2.TARGETS, self.sizes):
            stop = offset + size
            optical, sar = (torch.cat([t.reshape(-1) for t in source[offset:stop]]) for source in self.slots)
            adjustment, stats = calibrate(optical, sar)
            parameters = self.parameters[offset:stop]
            for parameter, delta in zip(parameters, adjustment.split([p.numel() for p in parameters])):
                if parameter.grad is not None:
                    parameter.grad.add_(delta.reshape_as(parameter))
            rows.append((name, *stats))
            offset = stop
        for source in self.slots:
            for buffer in source:
                buffer.zero_()
        return rows


def audit_rows(state, pairs, device, *, smoke=False):
    model = v1.make_model(state, device).eval()
    criterion = v2.SourceLoss().to(device)
    slots = CalibratedGradients(model)
    slices = (slice(0, slots.sizes[0]), slice(slots.sizes[0], None))
    for pair in pairs:
        o, s, *_ = inputs(pair, device)
        if smoke:
            o, s = (x[..., :96, :96].contiguous() for x in (o, s))
        valid = s > state["args"]["invalid_threshold"]
        with torch.no_grad():
            encoded = model.encode_pair(o, s)
        image = model.reconstruct(o, *model.fuse_features(*encoded))
        criterion.fusion(o, s, image, valid, state["args"]["gradient_weight"])
        vectors = [
            torch.autograd.grad(term, slots.parameters, retain_graph=i == 0, allow_unused=True)
            for i, term in enumerate(criterion.source_terms)
        ]
        criterion.source_terms = None
        for name, span in zip(v2.TARGETS, slices):
            flattened = [
                torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten()
                           for p, g in zip(slots.parameters[span], source[span])])
                for source in vectors
            ]
            _, stats = calibrate(*flattened)
            yield (pair[0].stem, name, *stats)


def audit(folder, device, *, smoke=False):
    ids, pairs, provenance = lock("val32")
    source = dict(provenance, stage="audit32", inference_precision="fp32_no_tf32", device=device_identity(device))
    if not smoke and cached_report(folder, source):
        register_audit(folder, source, ids)
        return
    state = v1.load(source["checkpoint"])
    rows = list(audit_rows(state, pairs[:1] if smoke else pairs, device, smoke=smoke))
    if smoke:
        if len(rows) != len(v2.TARGETS):
            raise RuntimeError("Incomplete single-scene audit")
        print(rows, flush=True)
        smoke_backward(state, pairs[0], device)
        return
    counts = {name: sum(row[1] == name and row[7] != "none" for row in rows) for name in v2.TARGETS}
    if len(rows) != len(ids) * len(v2.TARGETS) or min(counts.values()) == 0:
        raise RuntimeError("Incomplete 32-scene audit or a parameter group never exercised conflict")
    work = pending(folder)
    write_csv(work / "gradient_audit.csv", ("scene", "group", *FIELDS), rows)
    v1.write_json(work / "decision.json", dict(passed=True, conflict_counts=counts))
    publish(folder, work, source, SOURCE_PATHS, ids)
    register_audit(folder, source, ids)


def smoke_backward(state, pair, device):
    model, _, args = v1.setup_training(state, device)
    o, s, *_ = inputs(pair, device)
    o, s = (x[..., :96, :96].contiguous() for x in (o, s))
    valid = (s > args.invalid_threshold).float()
    criterion = v2.SourceLoss().to(device)
    slots = CalibratedGradients(model)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        loss, _ = v1.trainer.forward_losses(model, criterion, o, s, valid, args)
    slots.backward(loss, criterion.source_terms, args.accumulation_steps)
    slots.apply()
    if not all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()):
        raise FloatingPointError("Non-finite gradient in the single-scene BF16 backward check")
    print("Single-scene BF16 backward passed", flush=True)


def register_audit(folder, source, ids):
    decision = folder / "decision.json"
    counts = v1.read_json(decision)["conflict_counts"]
    tag = hashlib.sha256(folder.as_posix().encode()).hexdigest()[:12]
    identifier = f"QXS-E2-GRADIENT-COORDINATION-V3-AUDIT32-{tag}"
    v1.register_many_safely([dict(
        id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=ARM, task="diagnostic",
        status="diagnostic_fixed_subset", split="val", offset=0, sample_count=len(ids), selected_scene_ids=ids,
        split_manifest=source["split_manifest"], split_manifest_sha256=source["split_manifest_sha256"],
        checkpoint=source["checkpoint"], checkpoint_sha256=source["checkpoint_sha256"], result_dir=folder.as_posix(),
        metadata_path=(folder / "run_metadata.json").as_posix(), raw_metrics=(folder / "gradient_audit.csv").as_posix(),
        metric_profile="v3_source_gradient_diagnostics", output_policy="float_gradient", metrics=counts,
        metric_source=dict(type="json_paths", path=decision.as_posix(), paths={k: ["conflict_counts", k] for k in counts}),
    )])


def training(folder, source, state, pairs, device):
    path = folder / "checkpoint.pth"
    if cached_report(folder, source):
        return v1.read_json(folder / "run_metadata.json")
    model, optimizer, args = v1.setup_training(state, device)
    criterion = v2.SourceLoss().to(device)
    slots = CalibratedGradients(model)
    loader = DataLoader(v1.OpticalSARDataset(pairs, training=True, **source["patch"]),
                        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    exposure = hashlib.sha256()
    seen, rows, total = [], [], 0.0
    optimizer.zero_grad(set_to_none=True)
    for i, (o, s, valid, ids) in enumerate(loader, 1):
        seen.extend(ids)
        for tensor in (o, s, valid):
            exposure.update(memoryview(tensor.contiguous().numpy()).cast("B"))
        o, s, valid = (x.to(device, non_blocking=True) for x in (o, s, valid))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, _ = v1.trainer.forward_losses(model, criterion, o, s, valid, args)
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(f"Invalid V3 loss at microbatch {i}")
        total += value
        slots.backward(loss, criterion.source_terms, args.accumulation_steps)
        criterion.source_terms = None
        if i % args.accumulation_steps == 0:
            step = i // args.accumulation_steps
            changes = slots.apply()
            preclip = float(torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad, error_if_nonfinite=True))
            clip_scale = min(1.0, args.clip_grad / (preclip + 1e-6))
            rows.extend((step, *row, preclip, clip_scale) for row in changes)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step == 1 or step % 16 == 0:
                print(f"{ARM}: {step}/{source['updates']}", flush=True)
    if (seen != source["training_scene_ids"] or exposure.hexdigest() != source["augmented_input_sha256"]
            or i != source["updates"] * args.accumulation_steps or not all(p.isfinite().all() for p in parameters)):
        raise RuntimeError("V3 training exposure or budget differs from V2")
    work = pending(folder)
    torch.save(dict(model=model.state_dict(), updates=source["updates"]), work / path.name)
    write_csv(work / "gradient_trace.csv", ("update", "group", *FIELDS, "preclip_norm", "global_clip_scale"), rows)
    clip_fraction = sum(row[-1] < 1 for row in rows) / len(rows)
    result = dict(source, checkpoint=path.as_posix(), checkpoint_sha256=v1.sha256_file(work / path.name),
                  training_metrics=dict(loss=total / i, global_clipped_update_fraction=clip_fraction))
    publish(folder, work, result, SOURCE_PATHS, seen)
    return result


def archive(ids, record):
    if not cached_report(ARCHIVE, {"scene_ids": ids, **{k: record[k] for k in (
        "checkpoint_sha256", "split_manifest_sha256", "metric_profile", "output_policy", "inference_precision",
    )}}):
        raise FileNotFoundError(ARCHIVE)
    archive_meta = v1.read_json(ARCHIVE / "run_metadata.json")
    if archive_meta["updates"] != v1.UPDATES:
        raise ValueError("Unexpected V2 optimizer budget")
    results, checkpoints = {}, {}
    for arm in CONTROLS:
        stored = v2.ARM if arm == PRIOR else arm
        with (ARCHIVE / stored / "metrics.csv").open(newline="", encoding="utf-8-sig") as file:
            rows = [r for r in csv.DictReader(file) if r["image"] not in ("mean", "std")]
        if [row["image"] for row in rows] != ids:
            raise ValueError(f"Unexpected archived scene order for {arm}")
        results[arm] = [(tuple(float(r[name]) if r[name] else float("nan") for name in v2.METRICS), (), ()) for r in rows]
        checkpoints[arm] = archive_meta["checkpoint_records"][stored]
    return archive_meta, results, checkpoints


@torch.inference_mode()
def candidate_scores(checkpoint, device, pairs):
    model = v1.make_model(v1.load(checkpoint), device).eval()
    rows = []
    for i, pair in enumerate(pairs, 1):
        o, s, _, opt8, sar8 = inputs(pair, device)
        scores = v1.FusionEvaluator.metric_vector(quantize(model(o, s)), opt8, sar8)
        rows.append((scores, (), ()))
        if i == 1 or i % 50 == 0 or i == len(pairs):
            print(f"{ARM}: val {i}/{len(pairs)}", flush=True)
    return rows


def screen(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = {(r["control"], r["metric"]): r for r in csv.DictReader(file) if r["candidate"] == ARM}
    reports = {}
    for arm in CONTROLS:
        stats = {m: rows[arm, m] for m in (*v2.STRUCTURE, "PSNR", *v1.GUARDS)}
        delta = {m: float(r["candidate_minus_control"]) for m, r in stats.items() if r["ci_low"] and r["ci_high"]}
        supported = {m for m, r in stats.items() if m in delta and float(r["ci_low"]) > 0}
        drops = [m for m in ("Qabf", "FMI", "MI", "VIF") if m in delta and float(stats[m]["ci_high"]) < 0]
        counts = {m: int(r["common_count"]) for m, r in stats.items()}
        complete = len(delta) == len(stats) and min(counts.values()) >= 140
        structure = (sum(delta.get(m, 0) > 0 for m in v2.STRUCTURE) >= 3
                     and "SCD" in supported and bool({"SSIM", "MS_SSIM"} & supported))
        reports[arm] = dict(
            deltas=delta, common_counts=counts, supported_gains=sorted(supported), information_deteriorations=drops,
            structure_gate=structure, passed=(complete and structure and delta["PSNR"] >= 0
                                              and delta["Nabf"] <= 0 and not drops),
        )
    restoration = {m: m in reports[PRIOR]["supported_gains"] and reports[PRIOR]["common_counts"][m] >= 140
                   for m in ("Qabf", "FMI")}
    return dict(passed=reports[v1.PARENT]["passed"] and all(restoration.values()), comparisons=reports,
                v2_supported_recovery=restoration)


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
        metric_source=dict(type="json_paths", path=source, paths={key: ["training_metrics", key] for key in metrics}),
    )])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit32", "val200"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--output-root", default=Path("test_result/e2_gradient_coordination_v3"), type=Path)
    parser.add_argument("--smoke", action="store_true", help="Single-scene audit with no training")
    args = parser.parse_args()
    if args.smoke and args.stage != "audit32":
        parser.error("--smoke applies to audit32")
    device = cuda_device(args.device)
    audit_folder = args.output_root / "audit32"
    if args.stage == "audit32":
        audit(audit_folder, device, smoke=args.smoke)
        return
    ids, pairs, record = lock("val200")
    dev_ids, _, dev = lock("val32")
    expected_audit = dict(dev, stage="audit32", inference_precision="fp32_no_tf32", device=device_identity(device),
                          scene_ids=dev_ids)
    if not cached_report(audit_folder, expected_audit) or not v1.read_json(audit_folder / "decision.json")["passed"]:
        raise ValueError("Complete the locked audit32 before val200")
    prior, results, checkpoints = archive(ids, record)
    state = v1.load(record["checkpoint"])
    ordered = v1.training_pairs(state["args"])
    if [pair[0].stem for pair in ordered] != prior["training_scene_ids"] or device_identity(device) != prior["device"]:
        raise ValueError("Training order or CUDA environment differs from V2")
    keys = ("device", "precision", "optimizer", "train_manifest", "train_manifest_sha256", "seed", "updates",
            "batch_size", "accumulation_steps", "patch", "objective", "training_order_sha256", "training_scene_ids",
            "augmented_input_sha256")
    protocol = dict(record, **{k: prior[k] for k in keys}, method=ARM,
                    audit_metadata_sha256=v1.sha256_file(audit_folder / "run_metadata.json"),
                    v2_metadata_sha256=v1.sha256_file(ARCHIVE / "run_metadata.json"))
    destination = args.output_root / "val200"
    if cached_report(destination, protocol):
        register(destination, v1.read_json(destination / "run_metadata.json"))
        return
    saved = training(args.output_root / "training", protocol, state, ordered, device)
    results[ARM] = candidate_scores(saved["checkpoint"], device, pairs)
    work = pending(destination)
    for arm in results:
        (work / arm).mkdir()
    metrics = summarize(work, ids, results, [(arm, ARM) for arm in CONTROLS], diagnostic_fields=(), source_metrics=())
    decision = screen(work / "paired_comparison.csv")
    v1.write_json(work / "decision.json", decision)
    checkpoints[ARM] = {k: saved[k] for k in ("checkpoint", "checkpoint_sha256")}
    tag = hashlib.sha256(destination.as_posix().encode()).hexdigest()[:12]
    final = dict(protocol, group=f"QXS-E2-GRADIENT-COORDINATION-V3-{tag}", metrics=metrics, checkpoint_records=checkpoints)
    publish(destination, work, final, SOURCE_PATHS, ids)
    register(destination, v1.read_json(destination / "run_metadata.json"))
    print(decision, flush=True)


if __name__ == "__main__":
    main()
