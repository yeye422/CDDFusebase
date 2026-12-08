"""V2 matched direction coordination using the archived V1 validation controls."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import torch
from torch.nn.functional import l1_loss
from torch.utils.data import DataLoader

import run_e2_gradient_ownership as v1
from e2_frozen_mechanism_inputs import cached_report, inputs, lock, publish
from e2_frozen_source_gradients import groups
from run_dcfd_frozen import device_identity, quantize
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32_full import register_results
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending


ARCHIVE = Path("test_result/e2_gradient_ownership_v1/val200")
ARM = "Coordinated"
REFERENCE = "BoundedSAR"
CONTROLS = (v1.PARENT, v1.CONTROL, REFERENCE)
TARGETS = ("shared_fusion", "decoder")
STRUCTURE = ("CC", "SCD", "SSIM", "MS_SSIM")
METRICS = v1.FusionEvaluator.METRIC_NAMES
SOURCES = ("run_e2_gradient_coordination.py", *v1.SOURCES)
FIELDS = ("optical_norm", "sar_norm", "cosine", "sum_norm", "coordinated_norm", "preserved_source")


class SourceLoss(v1.OwnershipLoss):
    def __init__(self):
        super().__init__(REFERENCE)
        self.source_terms = None

    def fusion(self, optical, sar, fused, valid, gradient_weight):
        with torch.autocast(fused.device.type, enabled=False):
            optical, sar, fused = optical.float(), sar.float(), fused.float()
            intensity = l1_loss(fused, torch.where(valid > 0.5, torch.maximum(optical, sar), optical))
            go, gs, gf = map(self.sobel, (optical, sar, fused))
            ws = self.sar_weight(go, gs, valid)
            left, right = (1 - ws) * (gf - go).abs(), ws * (gf - gs).abs()
            self.source_terms = (gradient_weight * left.mean(), gradient_weight * right.mean())
            gradient = (left + right).mean()
        return intensity + gradient_weight * gradient, intensity, gradient


def coordinate(optical, sar):
    """Keep the stronger vector and project only the weaker conflicting vector."""
    o2, s2, dot = optical.dot(optical), sar.dot(sar), optical.dot(sar)
    if not bool(torch.stack((o2, s2, dot)).isfinite().all()):
        raise FloatingPointError("Invalid source-gradient statistics")
    if dot < 0:
        anchor, square, preserved = (sar, s2, "sar") if s2 >= o2 else (optical, o2, "optical")
        correction = (-dot / square) * anchor
    else:
        correction, preserved = torch.zeros_like(optical), "none"
    raw = optical + sar
    on, sn = float(o2.sqrt()), float(s2.sqrt())
    cosine = max(-1., min(1., float(dot) / (on * sn))) if on and sn else None
    return correction, (on, sn, cosine, float(raw.norm()), float((raw + correction).norm()), preserved)


class GroupGradients:
    def __init__(self, model):
        modules = groups(model)
        self.sizes = [len(modules[name]) for name in TARGETS]
        self.parameters = tuple(p for name in TARGETS for p in modules[name])
        self.slots = tuple(tuple(torch.zeros_like(p) for p in self.parameters) for _ in range(2))

    def backward(self, loss, terms, accumulation):
        for term, target in zip(terms, self.slots):
            gradients = torch.autograd.grad(term / accumulation, self.parameters, retain_graph=True, allow_unused=True)
            for buffer, gradient in zip(target, gradients):
                if gradient is not None:
                    buffer.add_(gradient.detach())
        (loss / accumulation).backward()

    @torch.no_grad()
    def apply(self):
        rows = []
        offset = 0
        for name, size in zip(TARGETS, self.sizes):
            stop = offset + size
            optical, sar = [torch.cat([t.reshape(-1) for t in source[offset:stop]]) for source in self.slots]
            correction, stats = coordinate(optical, sar)
            parameters = self.parameters[offset:stop]
            for parameter, delta in zip(parameters, correction.split([p.numel() for p in parameters])):
                if parameter.grad is not None:
                    parameter.grad.add_(delta.reshape_as(parameter))
            rows.append((name, *stats))
            offset = stop
        for source in self.slots:
            for buffer in source:
                buffer.zero_()
        return rows


def archive(ids, record):
    meta = v1.read_json(ARCHIVE / "run_metadata.json")
    keys = ("checkpoint_sha256", "split_manifest_sha256", "metric_profile", "output_policy", "inference_precision")
    if meta["scene_ids"] != ids or any(meta[key] != record[key] for key in keys) or meta["updates"] != v1.UPDATES:
        raise ValueError("V1 archive cannot be used as a matched val200 reference")
    for name, digest in meta["sources_sha256"].items():
        if v1.sha256_file(Path(name)) != digest:
            raise ValueError(f"V1 code provenance changed: {name}")
    results = {}
    for arm in CONTROLS:
        path = ARCHIVE / arm / "metrics.csv"
        if v1.sha256_file(path) != meta["artifact_sha256"][f"{arm}/metrics.csv"]:
            raise ValueError(f"Archived metrics changed: {arm}")
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = [row for row in csv.DictReader(file) if row["image"] not in ("mean", "std")]
        if [row["image"] for row in rows] != ids:
            raise ValueError(f"Archived val200 order changed: {arm}")
        results[arm] = [(tuple(float(row[m]) if row[m] else float("nan") for m in METRICS), (), ()) for row in rows]
    diagnostic = ARCHIVE / "source_gradients.csv"
    if v1.sha256_file(diagnostic) != meta["artifact_sha256"][diagnostic.name]:
        raise ValueError("Archived gradient measurements changed")
    exposure = {}
    training_ids = None
    for arm in (v1.CONTROL, REFERENCE):
        path = ARCHIVE.parent / "training" / arm / "run_metadata.json"
        saved = v1.read_json(path)
        if saved["checkpoint_sha256"] != meta["evaluation_checkpoints"][arm]["sha256"]:
            raise ValueError(f"Archived training provenance changed: {arm}")
        if training_ids is None:
            training_ids = saved["scene_ids"]
        if saved["scene_ids"] != training_ids or saved["training_order_sha256"] != meta["training_order_sha256"]:
            raise ValueError(f"Archived training order changed: {arm}")
        exposure[arm] = saved["augmented_input_sha256"]
    if len(set(exposure.values())) != 1:
        raise ValueError("Archived controls received different augmented inputs")
    return meta, results, training_ids, exposure[REFERENCE]


def train(folder, source, state, pairs, device):
    path = folder / "checkpoint.pth"
    if cached_report(folder, source):
        return v1.read_json(folder / "run_metadata.json")
    model, optimizer, args = v1.setup_training(state, device)
    criterion = SourceLoss().to(device)
    slots = GroupGradients(model)
    data = v1.OpticalSARDataset(pairs, training=True, **source["patch"])
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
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
            raise FloatingPointError(f"Invalid training loss at microbatch {i}")
        total += value
        slots.backward(loss, criterion.source_terms, args.accumulation_steps)
        criterion.source_terms = None
        if i % args.accumulation_steps == 0:
            step = i // args.accumulation_steps
            rows.extend((step, *row) for row in slots.apply())
            torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step == 1 or step % 16 == 0:
                print(f"{ARM}: {step}/{v1.UPDATES}", flush=True)
    if (
        seen != source["training_scene_ids"] or exposure.hexdigest() != source["augmented_input_sha256"]
        or i != v1.UPDATES * args.accumulation_steps or not all(p.isfinite().all() for p in parameters)
    ):
        raise RuntimeError("Candidate did not match the V1 training exposure or budget")
    work = pending(folder)
    torch.save(dict(model=model.state_dict(), updates=v1.UPDATES), work / path.name)
    write_csv(work / "gradient_trace.csv", ("update", "group", *FIELDS), rows)
    record = dict(source, checkpoint=path.as_posix(), checkpoint_sha256=v1.sha256_file(work / path.name),
                  mean_training_loss=total / i)
    publish(folder, work, record, SOURCES, seen)
    return record


def export_parent_gradients(work):
    with (ARCHIVE / "source_gradients.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = []
        for row in csv.DictReader(stream):
            if row["arm"] not in CONTROLS or row["group"] not in TARGETS:
                continue
            left, right = float(row["optical_norm"]), float(row["sar_norm"])
            cosine = float(row["cosine"]) if row["cosine"] else None
            dot = left * right * (cosine or 0.0)
            raw_sq = left**2 + right**2 + 2 * dot
            raw = math.sqrt(max(0, raw_sq))
            rows.append((row["scene"], row["arm"], row["group"], left, right, cosine, raw, raw, "none"))
            if row["arm"] == REFERENCE:
                anchor = "none" if dot >= 0 else "sar" if right >= left else "optical"
                coordinated = raw if dot >= 0 else math.sqrt(max(0, left**2 + right**2 - (dot / max(left, right))**2))
                rows.append((row["scene"], ARM, row["group"], left, right, cosine, raw, coordinated, anchor))
    write_csv(work / "frozen_parent_gradients.csv", ("scene", "arm", "group", *FIELDS), rows)


def screen(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = {(r["control"], r["metric"]): r for r in csv.DictReader(file) if r["candidate"] == ARM}
    reports = {}
    for control in CONTROLS:
        scores = {m: rows[control, m] for m in (*STRUCTURE, "PSNR", *v1.GUARDS)}
        enough = all(int(r["common_count"]) >= 140 and r["ci_low"] and r["ci_high"] for r in scores.values())
        deltas = {m: float(r["candidate_minus_control"]) for m, r in scores.items() if r["ci_low"]}
        positive = [m for m in STRUCTURE if m in deltas and float(scores[m]["ci_low"]) > 0]
        deteriorated = [m for m in ("FMI", "VIF", "Qabf", "MI") if m in deltas and float(scores[m]["ci_high"]) < 0]
        passed = (
            enough and all(deltas[m] > 0 for m in STRUCTURE) and len(positive) >= 2
            and deltas["PSNR"] >= 0 and deltas["Nabf"] <= 0 and not deteriorated
        )
        reports[control] = dict(passed=bool(passed), deltas=deltas, confirmed_structure_gains=positive,
                                information_deteriorations=deteriorated,
                                common_counts={m: int(r["common_count"]) for m, r in scores.items()})
    return dict(passed=all(reports[arm]["passed"] for arm in (v1.PARENT, v1.CONTROL)), comparisons=reports)


def register(destination, meta):
    register_results(destination, meta)
    rec = v1.read_json(Path(meta["checkpoint_records"][ARM]["checkpoint"]).parent / "run_metadata.json")
    folder = Path(rec["checkpoint"]).parent
    source = (folder / "run_metadata.json").as_posix()
    identifier = f"{meta['group']}-TRAIN"
    v1.register_many_safely([dict(
        id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=ARM, task="training",
        status="training_complete", split="train", offset=0, sample_count=len(rec["scene_ids"]),
        split_manifest=rec["train_manifest"], split_manifest_sha256=rec["train_manifest_sha256"],
        checkpoint=rec["checkpoint"], checkpoint_sha256=rec["checkpoint_sha256"],
        parent_checkpoint=meta["checkpoint"], parent_checkpoint_sha256=meta["checkpoint_sha256"],
        result_dir=folder.as_posix(), metadata_path=source, raw_metrics=(folder / "gradient_trace.csv").as_posix(),
        metric_profile="training_loss", output_policy="float_loss", metrics={"loss": rec["mean_training_loss"]},
        metric_source=dict(type="json_paths", path=source, paths={"loss": ["mean_training_loss"]}),
    )])


def smoke(state, pair, device):
    model, _, args = v1.setup_training(state, device)
    o, s, *_ = inputs(pair, device)
    o, s = (x[..., :96, :96].contiguous() for x in (o, s))
    valid = (s > args.invalid_threshold).float()
    criterion = SourceLoss().to(device)
    slots = GroupGradients(model)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        loss, _ = v1.trainer.forward_losses(model, criterion, o, s, valid, args)
        with torch.no_grad():
            control, _ = v1.trainer.forward_losses(model, v1.OwnershipLoss(REFERENCE).to(device), o, s, valid, args)
    torch.testing.assert_close(loss, control, atol=0, rtol=0)
    slots.backward(loss, criterion.source_terms, 1)
    for row in slots.apply():
        print(row, flush=True)
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())


@torch.inference_mode()
def candidate_scores(path, device, pairs):
    model = v1.make_model(v1.load(path), device).eval()
    rows = []
    for i, pair in enumerate(pairs, 1):
        optical, sar, _, optical_u8, sar_u8 = inputs(pair, device)
        image = quantize(model(optical, sar))
        rows.append((v1.FusionEvaluator.metric_vector(image, optical_u8, sar_u8), (), ()))
        if i == 1 or i % 50 == 0 or i == len(pairs):
            print(f"{ARM}: val {i}/{len(pairs)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--output-root", default=Path("test_result/e2_gradient_coordination_v2"), type=Path)
    parser.add_argument("--smoke", action="store_true", help="One scene with backward and no optimizer update")
    args = parser.parse_args()
    device = cuda_device(args.device)
    ids, pairs, record = lock("val200")
    state = v1.load(record["checkpoint"])
    prior, results, train_ids, exposure = archive(ids, record)
    if args.smoke:
        smoke(state, pairs[0], device)
        return
    ordered = v1.training_pairs(state["args"])
    if [p[0].stem for p in ordered] != train_ids or device_identity(device) != prior["device"]:
        raise ValueError("V2 training order or device software/hardware differs from the archived controls")
    keys = ("precision", "optimizer", "train_manifest", "train_manifest_sha256", "seed", "updates",
            "batch_size", "accumulation_steps", "patch", "objective", "training_order_sha256")
    protocol = dict(record, **{k: prior[k] for k in keys}, device=device_identity(device),
                    training_scene_ids=train_ids, augmented_input_sha256=exposure,
                    archive_metadata_sha256=v1.sha256_file(ARCHIVE / "run_metadata.json"))
    destination = args.output_root / "val200"
    if cached_report(destination, protocol):
        register(destination, v1.read_json(destination / "run_metadata.json"))
        return
    training = train(args.output_root / "training", protocol, state, ordered, device)
    results[ARM] = candidate_scores(training["checkpoint"], device, pairs)
    work = pending(destination)
    for name in results:
        (work / name).mkdir()
    summary = summarize(work, ids, results, [(arm, ARM) for arm in CONTROLS], diagnostic_fields=(), source_metrics=())
    export_parent_gradients(work)
    decision = screen(work / "paired_comparison.csv")
    v1.write_json(work / "decision.json", decision)
    checkpoints = {arm: dict(checkpoint=prior["evaluation_checkpoints"][arm]["path"],
                             checkpoint_sha256=prior["evaluation_checkpoints"][arm]["sha256"]) for arm in CONTROLS}
    checkpoints[ARM] = {key: training[key] for key in ("checkpoint", "checkpoint_sha256")}
    tag = hashlib.sha256(destination.as_posix().encode()).hexdigest()[:12]
    final = dict(protocol, metrics=summary, checkpoint_records=checkpoints, group=f"QXS-E2-GRADIENT-COORDINATION-V2-{tag}")
    publish(destination, work, final, SOURCES, ids)
    register(destination, v1.read_json(destination / "run_metadata.json"))
    print(decision, flush=True)


if __name__ == "__main__":
    main()
