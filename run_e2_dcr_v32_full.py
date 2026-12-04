"""Matched training and validation of the full DCR-V3.2 and original E2."""

import argparse
import math
import re
from time import perf_counter
from pathlib import Path

import torch

from e2_dcr_v32 import ARMS, COMPONENTS, LAMBDA_K, Bands, objective
from e2_dcr_v32_calibration import DATASET, SEED, load_parent, weights_for
from e2_dcr_v32_full import FullDCRLoss
from e2_dcr_v32_full_calibration import (CALIBRATION, MODEL_ROOT, OUTPUT, fit_thresholds, measure, model_for,
                                       patches, predict, protocol_for, publish_calibration, read_calibration)
from e2_dcr_v32_full_evaluation import (ANALYTIC, MATURE, OUTPUT_POLICY, V2_H, analytic_predictions, analytic_scores,
                                       baseline_coverage, baseline_scores, compose_output, evaluate_analytic,
                                       evaluate_baselines, fixed_ms_trend, load_reference_models)
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32 import (ACCUM, BATCH, DECAY, FIELDS, P1_EPOCHS, P2_EPOCHS, P3_EPOCHS, PARTS, RATES, VAL200,
                            optimizer_for)
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import checked, loader, pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from train_lwpd import set_seed
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE

GROUP = f"QXS-E2-DCR-V32-FULL-STATE-V2-SEED{SEED}"
RUN = MODEL_ROOT / f"seed{SEED}"
ANALYTIC_ROOT = OUTPUT / "p0_analytic_val200"
BASE_RATES = dict(RATES, reconstruction=1e-4)
LR_DECAY_START = 6
LR_FLOOR = .2


def training_protocol(protocol):
    return dict(protocol, calibration_sha256=sha256_file(CALIBRATION), runner_sha256=sha256_file(Path(__file__)),
                batch_size=BATCH, accumulation=ACCUM, weight_decay=DECAY, learning_rates=BASE_RATES, lambda_K=LAMBDA_K,
                decay=dict(start_after_joint_epoch=LR_DECAY_START, end_joint_epoch=P2_EPOCHS, floor=LR_FLOOR),
                p1_epochs=P1_EPOCHS, precision="bf16_forward_fp32_loss", optimizer="AdamW; restart at P2")


def rate_multiplier(epoch):
    joint = epoch - P1_EPOCHS
    progress = min(1., max(0., (joint - LR_DECAY_START) / (P2_EPOCHS - LR_DECAY_START)))
    return LR_FLOOR + (1. - LR_FLOOR) * .5 * (1. + math.cos(math.pi * progress))


def set_epoch_rates(optimizer, epoch):
    rates = dict(zip(("reconstruction", "encoder_early", "encoder_tail", "lwpd"), optimizer.param_groups))
    multiplier = rate_multiplier(epoch)
    current = {name: BASE_RATES[name] * multiplier for name in rates}
    for name, group in rates.items():
        group["lr"] = current[name]
    return current


def epoch_dir(arm, epoch):
    return RUN / arm / f"epoch_{epoch:03d}"


def restore(model, arm, epoch, protocol, weights, device, *, load_optimizer=False):
    folder = epoch_dir(arm, epoch)
    meta = read_json(folder / "run_metadata.json")
    checkpoint = folder / "checkpoint.pth"
    if (meta["protocol"], meta["arm"], meta["epoch"], meta["weights"], meta["checkpoint_sha256"]) != (
            protocol, arm, epoch, weights, sha256_file(checkpoint)):
        raise ValueError(f"Incompatible checkpoint provenance: {folder}")
    state = torch.load(checkpoint, map_location=device if load_optimizer else "cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    return state["optimizer"] if load_optimizer else None, meta


def parameter_gradients(losses, optimizer, weights):
    reconstruction = optimizer.param_groups[0]["params"]
    backbone = [p for group in optimizer.param_groups[1:] for p in group["params"]]
    params = [*reconstruction, *backbone]
    output = {}
    for key, scale in (("L_B", 1.), ("L_D", weights["lambda_D"]), ("L_sat", weights["lambda_R"])):
        grads = torch.autograd.grad(losses[key], params, retain_graph=True, allow_unused=True)
        for section, chunk in (("reconstruction", grads[:len(reconstruction)]), ("backbone", grads[len(reconstruction):])):
            norms = [g.detach().float().norm() for g in chunk if g is not None]
            if norms:
                norm = torch.stack(norms).norm().item()
                if not math.isfinite(norm):
                    raise FloatingPointError(f"Non-finite monitored parameter gradient: {section}/{key}")
                output[f"{section}_{key}"] = norm
                output[f"{section}_{key}_weighted"] = norm * scale
    return output


def epoch_batches(model, pairs, optimizer, criterion, device, weights):
    if not pairs or len(pairs) % (ACCUM * BATCH):
        raise ValueError("Incomplete effective batch in the training split")
    update_rows, diagnostic_rows = [], []
    params = [p for group in optimizer.param_groups for p in group["params"]]
    accumulated = torch.zeros(len(FIELDS), device=device)
    optimizer.zero_grad(set_to_none=True)
    for step, (o, s, valid, ids) in enumerate(loader(pairs, dict(dataset_config=DATASET, batch_size=BATCH)), 1):
        o, s, valid = o.to(device, non_blocking=True), s.to(device, non_blocking=True), valid.to(device, non_blocking=True).bool()
        with torch.autocast(device.type, dtype=torch.bfloat16):
            raw, bands = predict(model, o, s, valid)
        monitor = step == 1 or step % (ACCUM * 100) == 0
        losses, diagnostics = criterion(raw, o, s, valid, bands, diagnostics=monitor)
        loss = objective(losses, weights)
        accumulated += torch.stack([value.detach() for value in (loss, *(losses[key] for key in COMPONENTS))]) / ACCUM
        if monitor:
            grad_stats = parameter_gradients(losses, optimizer, weights)
            diagnostic_rows.append(dict(microbatch=step, scene_ids=list(ids), **grad_stats,
                                        **{name: value.item() for name, value in diagnostics.items()}))
        (loss / ACCUM).backward()
        if step % ACCUM == 0:
            update = step // ACCUM
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
            values = checked(tuple(accumulated), ids).tolist()
            update_rows.append((update, *values, norm))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accumulated.zero_()
            if update == 1 or update % 100 == 0:
                print(f"update {update}/{len(pairs) // (ACCUM * BATCH)}", flush=True)
    return update_rows, diagnostic_rows


def register_train(meta):
    directory = Path(meta["checkpoint"]).parent
    metadata = (directory / "run_metadata.json").as_posix()
    manifest = meta["protocol"]
    name = f"{GROUP}-TRAIN-{meta['epoch']:03d}-{meta['arm']}"
    register_many_safely([dict(id=name, comparable_group=name, dataset="QXS-SAROPT", method=meta["arm"],
        task="training", status="training_complete", split="train", offset=0, sample_count=meta["samples"],
        checkpoint=meta["checkpoint"], checkpoint_sha256=meta["checkpoint_sha256"], metadata_path=metadata,
        result_dir=directory.as_posix(), split_manifest=manifest["split_manifest"],
        split_manifest_sha256=manifest["split_manifest_sha256"], parent_checkpoint=manifest["parent_checkpoint"],
        parent_checkpoint_sha256=manifest["parent_checkpoint_sha256"], metric_profile="training_loss",
        output_policy="float_loss", metrics=meta["metrics"],
        metric_source=dict(type="json_paths", path=metadata, paths={key: ["metrics", key] for key in meta["metrics"]}))])


def train(stage, parent, protocol, calibration, device):
    splits, _ = manifest_pairs(DATA, MANIFEST)
    pairs = splits["train"]
    if len(pairs) != 8000:
        raise ValueError("Expected train8000 on the locked QXS split")
    p2_end = P1_EPOCHS + P2_EPOCHS
    start, stop = {"p1": (1, P1_EPOCHS), "p2": (P1_EPOCHS + 1, p2_end),
                   "extend": (p2_end + 1, P1_EPOCHS + P3_EPOCHS)}[stage]
    criterion = FullDCRLoss(calibration["taus"]).to(device)
    for arm in ARMS:
        model = model_for(arm, parent, device).train()
        weights = weights_for(arm, calibration)
        optimizer = optimizer_for(model, stage != "p1")
        if start > 1:
            state, _ = restore(model, arm, start - 1, protocol, weights, device, load_optimizer=stage == "extend")
            if stage == "extend":
                optimizer.load_state_dict(state)
            del state
        for epoch in range(start, stop + 1):
            final = epoch_dir(arm, epoch)
            if final.exists():
                state, record = restore(model, arm, epoch, protocol, weights, device, load_optimizer=True)
                optimizer.load_state_dict(state)
                del state
                continue
            seed = SEED + epoch - 1
            set_seed(seed)
            order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed)).tolist()
            ordered = [pairs[index] for index in order]
            print(f"{arm} epoch {epoch:03d}", flush=True)
            rates = set_epoch_rates(optimizer, epoch)
            torch.cuda.synchronize(device)
            start_time = perf_counter()
            rows, diagnostics = epoch_batches(model, ordered, optimizer, criterion, device, weights)
            torch.cuda.synchronize(device)
            training_seconds = perf_counter() - start_time
            print(f"{arm} epoch {epoch:03d} training seconds: {training_seconds:.2f}", flush=True)
            if any(not p.isfinite().all().item() for p in model.parameters()):
                raise FloatingPointError(f"Non-finite parameters: {arm}, epoch {epoch}")
            work = pending(final)
            checkpoint = work / "checkpoint.pth"
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), checkpoint)
            write_csv(work / "updates.csv", ("update", *FIELDS, "preclip_grad_norm"), rows)
            fields = tuple(dict.fromkeys(key for row in diagnostics for key in row))
            write_csv(work / "sampled_diagnostics.csv", fields, ((row.get(k) for k in fields) for row in diagnostics))
            write_json(work / "scene_order.json", [pair[0].stem for pair in ordered])
            record = dict(protocol=protocol, arm=arm, epoch=epoch, stage=stage, weights=weights, samples=len(ordered),
                          updates=len(rows), learning_rates=rates, training_seconds=training_seconds, checkpoint=(final / checkpoint.name).as_posix(),
                          checkpoint_sha256=sha256_file(checkpoint),
                          metrics={key: sum(row[i] for row in rows) / len(rows) for i, key in enumerate(FIELDS, 1)})
            write_json(work / "run_metadata.json", record)
            work.rename(final)
        register_train(record)
        del optimizer, model


def validation_tag(full=False, ablation=False, with_analytic=False, baseline_tag="default"):
    split = "val1000" if full else "val200"
    suffix = "" if baseline_tag == "default" else f"_ref_{baseline_tag}"
    return split + ("_ablation" if ablation else "") + ("_analytic" if with_analytic else "") + suffix


def baseline_dir(full, tag):
    return OUTPUT / "baselines" / ("val1000" if full else "val200") / tag


def register_results(directory, metadata):
    file = (directory / "run_metadata.json").as_posix()
    entries = []
    for name, checkpoint in metadata["checkpoint_records"].items():
        folder = directory / name
        raw = (folder / "metrics.csv").as_posix()
        metrics = metadata["metrics"][name]
        provenance = {}
        if name in (*ARMS, *PARTS):
            provenance = {field: metadata["protocol"][field]
                          for field in ("parent_checkpoint", "parent_checkpoint_sha256")}
        entries.append(dict(id=f"{metadata['group']}-{name}", comparable_group=metadata["group"],
            dataset="QXS-SAROPT", method=name, task="validation", status="validation_complete", split="val", offset=0,
            sample_count=len(metadata["scene_ids"]), selected_scene_ids=metadata["scene_ids"],
            split_manifest=metadata["split_manifest"], split_manifest_sha256=metadata["split_manifest_sha256"],
            checkpoint=checkpoint["checkpoint"], checkpoint_sha256=checkpoint["checkpoint_sha256"],
            result_dir=folder.as_posix(), metadata_path=file, raw_metrics=raw, metrics=metrics,
            metric_profile=metadata["metric_profile"], output_policy=metadata["output_policy"], **provenance,
            metric_source=dict(type="csv_row", path=raw, match={"image": "mean"}, columns={key: key for key in metrics})))
    register_many_safely(entries)


@torch.inference_mode()
def validate(parent, protocol, calibration, device, epoch, full, ablation, register_only, with_analytic, baseline_tag):
    manifest = MANIFEST if full else VAL200
    tag = validation_tag(full, ablation, with_analytic, baseline_tag)
    destination = OUTPUT / f"epoch_{epoch:03d}" / tag
    group = f"{GROUP}-{tag}-epoch{epoch:03d}"
    if register_only:
        meta = read_json(destination / "run_metadata.json")
        if meta["protocol"] != protocol or meta["group"] != group or meta["split_manifest_sha256"] != sha256_file(manifest):
            raise ValueError("Evaluation provenance mismatch")
        register_results(destination, meta)
        return
    if destination.exists():
        raise FileExistsError(destination)
    splits, _ = manifest_pairs(DATA, manifest)
    pairs = splits["val"]
    if len(pairs) != (1000 if full else 200) or (
            not full and read_json(VAL200)["parent_manifest_sha256"] != protocol["split_manifest_sha256"]):
        raise ValueError("Unexpected validation cohort")
    models, checkpoints = {}, {}
    for arm in ARMS:
        models[arm] = model_for(arm, parent, device).eval()
        _, checkpoints[arm] = restore(models[arm], arm, epoch, protocol, weights_for(arm, calibration), device)
    criterion = FullDCRLoss(calibration["taus"]).to(device)
    results = {key: [] for key in (*ARMS, *(PARTS if ablation else ()))}
    ids = [pair[0].stem for pair in pairs]
    references = baseline_dir(full, baseline_tag)
    baseline_results, fixed, baseline_meta = baseline_scores(references, manifest, ids, DATASET["invalid_threshold"])
    results.update(baseline_results)
    checkpoints.update(baseline_meta["checkpoint_records"])
    if with_analytic:
        results.update(analytic_scores(ANALYTIC_ROOT, protocol, ids))
    stats = {arm: [] for arm in ARMS}
    for index, pair in enumerate(pairs, 1):
        _, sar_u8, ycc, (o, s) = source_pair(pair, device)
        valid = s > DATASET["invalid_threshold"]
        for arm, model in models.items():
            raw, bands = predict(model, o, s, valid)
            prediction = {arm: raw}
            losses, diagnostics = criterion(raw, o, s, valid, bands, diagnostics=True)
            stats[arm].append({name: value.item() for name, value in {**losses, **diagnostics}.items()})
            if ablation and bands is not None:
                _, masks = criterion.pyramid.decompose(o, valid)
                z1, z0 = torch.zeros_like(bands.r1), torch.zeros_like(bands.r0)
                for name, r1, r0 in zip(PARTS, (z1, z1, bands.r1), (z0, bands.r0, z0)):
                    _, image = criterion.pyramid.reconstruct(Bands(bands.base, r1, r0), masks)
                    prediction[name] = torch.where(valid, image, raw)
                    checkpoints[name] = checkpoints[arm]
            for name, image in prediction.items():
                scored = compose_output(image, o, valid)
                results[name].append(score(quantize(scored), ycc[:, :, 0], sar_u8))
        if index == 1 or index % 50 == 0:
            print(f"Validation {index}/{len(pairs)}", flush=True)
    work = pending(destination)
    for name in results:
        (work / name).mkdir()
    contrasts = [(ARMS[0], ARMS[1]), *((ARMS[1], part) for part in PARTS if ablation)]
    contrasts.extend((method, arm) for method in baseline_results for arm in ARMS)
    if with_analytic:
        contrasts.extend((method, arm) for method in ANALYTIC for arm in ARMS)
    metrics = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    for arm, rows in stats.items():
        fields = tuple(rows[0])
        write_csv(work / arm / "loss_diagnostics.csv", ("image", *fields),
                  ((scene, *(row[key] for key in fields)) for scene, row in zip(ids, rows)))
    meta = dict(group=group, protocol=protocol, checkpoint_records=checkpoints, scene_ids=ids, epoch=epoch,
                split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest),
                metrics=metrics, metric_profile=DEFAULT_PROFILE, inference_precision="fp32",
                output_policy=OUTPUT_POLICY, evaluator_sha256={name: sha256_file(Path(name)) for name in
                    ("utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")})
    fixed_file = references / "fixed_baseline_ms_ssim.json"
    write_json(work / "fixed_baseline_ms_ssim.json", fixed)
    write_json(work / "newly_invalid_ms_ssim.json", baseline_coverage(ids, fixed, results))
    source_files = [references / "run_metadata.json", fixed_file,
                    *(references / name / file for name in baseline_results for file in ("metrics.csv", "diagnostics.csv"))]
    meta["baseline_sha256"] = {file.as_posix(): sha256_file(file) for file in source_files}
    if with_analytic:
        files = [ANALYTIC_ROOT / "run_metadata.json",
                 *(ANALYTIC_ROOT / name / file for name in ANALYTIC for file in ("metrics.csv", "diagnostics.csv"))]
        meta["analytic_sha256"] = {file.as_posix(): sha256_file(file) for file in files}
    write_json(work / "run_metadata.json", meta)
    work.rename(destination)
    register_results(destination, meta)


def smoke(parent, parent_record, device, calibration=None):
    splits, _ = manifest_pairs(DATA, MANIFEST)
    batches = patches(splits["train"][:1])
    taus = fit_thresholds(batches, device) if calibration is None else calibration["taus"]
    print(f"Activity thresholds: {taus}", flush=True)
    o, s, valid, ids = batches[0]
    o, s, valid = o.to(device), s.to(device), valid.to(device).bool()
    if o.shape[-2:] != (256, 256) or o.shape[0] != 1:
        raise ValueError("Smoke needs one real 256 x 256 QXS crop")
    criterion = FullDCRLoss(taus).to(device)
    with torch.inference_mode():
        references, _ = load_reference_models(parent, parent_record, device)
        for name, model in references.items():
            scored = compose_output(model(o, s), o, valid)
            print(f"Baseline {name}: {len(score(quantize(scored), quantize(o), quantize(s))[0])} metrics", flush=True)
        del references, model, scored
        for name, image in zip(ANALYTIC, analytic_predictions(criterion.pyramid, o, s, valid, taus)):
            metrics, _, _ = score(quantize(image), quantize(o), quantize(s))
            print(f"Analytic {name}: {len(metrics)} metrics", flush=True)
    o, s, valid = (x.repeat(BATCH, 1, 1, 1) for x in (o, s, valid))
    for arm in ARMS:
        model = model_for(arm, parent, device)
        weights = weights_for(arm, calibration) if calibration else dict(lambda_D=1., lambda_R=1.)
        for joint in (False, True):
            optimizer = optimizer_for(model, joint)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            for step in range(ACCUM):
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    raw, bands = predict(model, o, s, valid)
                losses, _ = criterion(raw, o, s, valid, bands)
                total = objective(losses, weights)
                checked((total,), ids)
                if step == 0:
                    stats = parameter_gradients(losses, optimizer, weights)
                (total / ACCUM).backward()
                del raw, bands, losses, total
            params = [p for group in optimizer.param_groups for p in group["params"]]
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
            if not norm:
                raise FloatingPointError(f"Zero gradient for {arm}, joint={joint}")
            torch.cuda.synchronize(device)
            mib = 1024**2
            peak = torch.cuda.max_memory_allocated(device) / mib
            reserved = torch.cuda.max_memory_reserved(device) / mib
            print(f"{arm} P{2 if joint else 1} 256x256 B{BATCH} x {ACCUM}: {perf_counter() - start:.3f}s, "
                  f"peak allocated {peak:.0f} MiB, reserved {reserved:.0f} MiB, preclip {norm:.6g}", flush=True)
            print(f"weights={weights}; parameter norms={stats}", flush=True)
            del optimizer, params
        del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "calibrate", "baseline", "analytic", "p1", "p2", "extend", "validate", "trend"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--calibration-samples", type=int, default=32)
    parser.add_argument("--epoch", type=int, default=P1_EPOCHS + P2_EPOCHS)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    parser.add_argument("--with-analytic", action="store_true")
    parser.add_argument("--epochs", type=int, nargs="+")
    parser.add_argument("--baseline-tag", default="default")
    parser.add_argument("--external", action="append", default=[], metavar="METHOD=GRAY_DIRECTORY")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", args.baseline_tag):
        parser.error("Invalid --baseline-tag")
    external = {}
    reserved = {name.casefold() for name in (*ARMS, *PARTS, *ANALYTIC, MATURE, V2_H)}
    for spec in args.external:
        name, sep, directory = spec.partition("=")
        if not sep or not directory or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name.casefold() in reserved:
            parser.error(f"Invalid or duplicate external method: {spec}")
        external[name] = Path(directory)
        reserved.add(name.casefold())
    if external and args.stage != "baseline":
        parser.error("--external requires baseline")
    if not 1 <= args.epoch <= P1_EPOCHS + P3_EPOCHS:
        parser.error("Invalid --epoch")
    if (args.ablation and args.stage != "validate") or (
            (args.full or args.register_only) and args.stage not in ("validate", "baseline")):
        parser.error("Validation options require the validate stage")
    if args.with_analytic and (args.stage not in ("validate", "trend") or args.full):
        parser.error("--with-analytic requires validate or trend on val200")
    if args.stage == "trend":
        epochs = sorted(set(args.epochs or (1, 2, 3, 6, 9, 12, 15)))
        if len(epochs) < 2 or not all(1 <= epoch <= P1_EPOCHS + P3_EPOCHS for epoch in epochs):
            parser.error("Trend needs at least two valid epochs")
        tag = validation_tag(with_analytic=args.with_analytic, baseline_tag=args.baseline_tag)
        intervals = "-".join(f"{epoch:03d}" for epoch in epochs)
        fixed_ms_trend(OUTPUT / "trend" / f"{tag}_{intervals}",
                       {epoch: OUTPUT / f"epoch_{epoch:03d}" / tag for epoch in epochs})
        return
    if args.epochs is not None:
        parser.error("--epochs requires trend")
    device = cuda_device(args.device)
    parent, record = load_parent()
    protocol = protocol_for(record)
    if args.stage == "smoke":
        smoke(parent, record, device, read_calibration(protocol) if CALIBRATION.exists() else None)
    elif args.stage == "baseline":
        archive = baseline_dir(args.full, args.baseline_tag)
        manifest = MANIFEST if args.full else VAL200
        group = f"{GROUP}-BASELINES-{validation_tag(args.full, baseline_tag=args.baseline_tag)}"
        if args.register_only:
            meta = read_json(archive / "run_metadata.json")
            if meta["group"] != group:
                raise ValueError("Unexpected baseline comparison group")
            baseline_scores(archive, manifest, meta["scene_ids"], DATASET["invalid_threshold"])
        else:
            meta = evaluate_baselines(archive, parent, record, manifest, device, external, DATASET["invalid_threshold"], group)
        register_results(archive, meta)
    elif args.stage == "calibrate":
        publish_calibration(parent, protocol, device, args.calibration_samples)
    else:
        calibration = read_calibration(protocol)
        locked = training_protocol(protocol)
        if args.stage == "analytic":
            evaluate_analytic(ANALYTIC_ROOT, locked, calibration["taus"], device, DATASET["invalid_threshold"])
        elif args.stage == "validate":
            validate(parent, locked, calibration, device, args.epoch, args.full, args.ablation, args.register_only,
                     args.with_analytic, args.baseline_tag)
        else:
            train(args.stage, parent, locked, calibration, device)


if __name__ == "__main__":
    main()
