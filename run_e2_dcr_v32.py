"""Run the DCR-V3.2 calibration and matched QXS experiments."""

import argparse
import math
from pathlib import Path

import torch

from e2_dcr_v32 import ARMS, COMPONENTS, LAMBDA_K, Bands, DCRLoss, DCRV32, objective
from e2_dcr_v32_calibration import (CALIBRATION, DATASET, MODEL_ROOT, SEED, calibrate, collect_calibration,
                                   data_protocol, load_calibration, load_parent, model_for, predict, weights_for)
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import checked, loader, pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from train_lwpd import encoder_groups, set_seed
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE

P1_EPOCHS = 3
P2_EPOCHS = 12
P3_EPOCHS = 16
BATCH = 2
ACCUM = 4
DECAY = 1e-4
RATES = dict(encoder_early=2e-6, encoder_tail=1e-5, lwpd=5e-5, reconstruction=5e-5)
VAL200 = Path("configs/e2_drpr_v21_val200_seed20261202.json")
OUTPUT = Path("test_result/e2_dcr_v32")
RUN = MODEL_ROOT / f"seed{SEED}"
GROUP = f"QXS-E2-DCR-V32-SEED{SEED}"
FIELDS = ("L_total", *COMPONENTS)
PARTS = ("DCR-base-only", "DCR-no-r1", "DCR-no-r0")


def training_protocol(protocol):
    return dict(protocol, calibration=CALIBRATION.as_posix(), calibration_sha256=sha256_file(CALIBRATION),
                runner_sha256=sha256_file(Path(__file__)), dataset_config=DATASET, batch_size=BATCH,
                accumulation=ACCUM, weight_decay=DECAY, learning_rates=RATES, clip_grad=1., lambda_K=LAMBDA_K,
                p1_epochs=P1_EPOCHS, optimizer="AdamW; restart at P2", precision="bf16_forward_fp32_loss")


def optimizer_for(model, joint):
    model.requires_grad_(False)
    early, tail = encoder_groups(model)
    reconstruction = [p for name, p in model.named_parameters() if not name.startswith(("encoder.", "lwpd."))]
    groups = {"reconstruction": reconstruction}
    if joint:
        groups.update(encoder_early=early, encoder_tail=tail, lwpd=list(model.lwpd.parameters()))
    return torch.optim.AdamW([dict(params=[p.requires_grad_(True) for p in params], lr=RATES[name])
                              for name, params in groups.items()], weight_decay=DECAY)


def epoch_dir(arm, epoch):
    return RUN / arm / f"epoch_{epoch:03d}"


def restore(model, arm, epoch, protocol, weights, device):
    folder = epoch_dir(arm, epoch)
    meta = read_json(folder / "run_metadata.json")
    file = folder / "checkpoint.pth"
    if (meta["protocol"], meta["weights"], meta["checkpoint_sha256"], meta["arm"], meta["epoch"]) != (
            protocol, weights, sha256_file(file), arm, epoch):
        raise ValueError(f"Incompatible checkpoint or calibration: {folder}")
    state = torch.load(file, weights_only=True, map_location=device)
    model.load_state_dict(state["model"], strict=True)
    return state["optimizer"], meta


def epoch_batches(model, pairs, optimizer, criterion, device, weights, arm, epoch):
    config = dict(dataset_config=DATASET, batch_size=BATCH)
    if not pairs or len(pairs) % (BATCH * ACCUM):
        raise ValueError("Expected complete effective batches")
    parameters = [param for group in optimizer.param_groups for param in group["params"]]
    update_rows, detail_rows = [], []
    totals = torch.zeros(len(FIELDS), device=device)
    optimizer.zero_grad(set_to_none=True)
    for step, (*images, ids) in enumerate(loader(pairs, config), 1):
        optical, sar, valid = [x.to(device, non_blocking=True) for x in images]
        valid = valid.bool()
        with torch.autocast(device.type, dtype=torch.bfloat16):
            raw, bands = predict(model, optical, sar, valid)
        monitor = step == 1 or step % (ACCUM * 100) == 0
        losses, diagnostics = criterion(raw, optical, sar, valid, bands, diagnostics=monitor)
        total = objective(losses, weights)
        values = (total, *(losses[key] for key in COMPONENTS))
        totals += torch.stack([v.detach() for v in values]) / ACCUM
        if monitor:
            gradient_norms = {}
            for key in ("L_B", "L_D", "L_sat"):
                grad, = torch.autograd.grad(losses[key], raw, retain_graph=True)
                gradient_norms[f"grad_raw_{key}"] = grad.float().norm().item()
            detail_rows.append(dict(microbatch=step, scene_ids=list(ids), **gradient_norms,
                                    **{name: v.detach().item() for name, v in diagnostics.items()}))
        (total / ACCUM).backward()
        if step % ACCUM == 0:
            checked(tuple(totals), ids)
            grad = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            update = step // ACCUM
            update_rows.append((update, *totals.tolist(), grad.item()))
            totals.zero_()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if update == 1 or update % 100 == 0:
                print(f"{arm} epoch {epoch}: update {update}/{len(pairs) // (ACCUM * BATCH)}", flush=True)
    return update_rows, detail_rows


def register_training(records, protocol):
    entries = []
    for meta in records:
        folder = Path(meta["checkpoint"]).parent
        metadata = (folder / "run_metadata.json").as_posix()
        key = f"{GROUP}-TRAIN-{meta['epoch']:03d}-{meta['arm']}"
        entries.append(dict(id=key, comparable_group=key, dataset="QXS-SAROPT", method=meta["arm"],
                            task="training", status="training_complete", split="train", offset=0,
                            sample_count=meta["samples"], result_dir=folder.as_posix(), metadata_path=metadata,
                            checkpoint=meta["checkpoint"], checkpoint_sha256=meta["checkpoint_sha256"],
                            parent_checkpoint=protocol["parent_checkpoint"],
                            parent_checkpoint_sha256=protocol["parent_checkpoint_sha256"],
                            split_manifest=protocol["split_manifest"], split_manifest_sha256=protocol["split_manifest_sha256"],
                            metric_profile="training_loss", output_policy="float_loss", metrics=meta["metrics"],
                            metric_source=dict(type="json_paths", path=metadata,
                                               paths={key: ["metrics", key] for key in meta["metrics"]})))
    register_many_safely(entries)


def train(stage, parent, protocol, calibration, device):
    splits, _ = manifest_pairs(DATA, MANIFEST)
    pairs = splits["train"]
    start, stop = {"p1": (1, P1_EPOCHS), "p2": (P1_EPOCHS + 1, P1_EPOCHS + P2_EPOCHS),
                   "extend": (P1_EPOCHS + P2_EPOCHS + 1, P1_EPOCHS + P3_EPOCHS)}[stage]
    joint = stage != "p1"
    criterion = DCRLoss().to(device)
    for arm in ARMS:
        weights = weights_for(arm, calibration)
        model = model_for(arm, parent, device).train()
        optimizer = optimizer_for(model, joint)
        if start > 1:
            state, _ = restore(model, arm, start - 1, protocol, weights, device)
            if stage == "extend":
                optimizer.load_state_dict(state)
        for epoch in range(start, stop + 1):
            final = epoch_dir(arm, epoch)
            if final.exists():
                state, record = restore(model, arm, epoch, protocol, weights, device)
                optimizer.load_state_dict(state)
                continue
            set_seed(SEED + epoch - 1)
            order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(SEED + epoch - 1)).tolist()
            ordered = [pairs[index] for index in order]
            rows, details = epoch_batches(model, ordered, optimizer, criterion, device, weights, arm, epoch)
            if any(not p.isfinite().all().item() for p in model.parameters()):
                raise FloatingPointError(f"{arm} has non-finite parameters at epoch {epoch}")
            work = pending(final)
            checkpoint = work / "checkpoint.pth"
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), checkpoint)
            write_csv(work / "updates.csv", ("update", *FIELDS, "preclip_grad_norm"), rows)
            fields = tuple(details[0])
            write_csv(work / "sampled_diagnostics.csv", fields, ((row[key] for key in fields) for row in details))
            write_json(work / "scene_order.json", [pair[0].stem for pair in ordered])
            metrics = {key: sum(row[col] for row in rows) / len(rows) for col, key in enumerate(FIELDS, 1)}
            record = dict(arm=arm, epoch=epoch, phase="p2" if joint else "p1", weights=weights,
                          samples=len(ordered), updates=len(rows), protocol=protocol, metrics=metrics,
                          checkpoint=(final / checkpoint.name).as_posix(), checkpoint_sha256=sha256_file(checkpoint))
            write_json(work / "run_metadata.json", record)
            work.rename(final)
        register_training((record,), protocol)
        del optimizer, model


@torch.inference_mode()
def evaluate(parent, protocol, calibration, device, epoch, full, ablation, register_only):
    split_file = MANIFEST if full else VAL200
    tag = ("val1000" if full else "val200") + ("_ablation" if ablation else "")
    group = f"{GROUP}-{tag}-epoch{epoch:03d}"
    output = OUTPUT / f"epoch_{epoch:03d}" / tag
    if register_only:
        record = read_json(output / "run_metadata.json")
        if record["protocol"] != protocol or record["group"] != group:
            raise ValueError(f"Unexpected evaluation provenance: {output}")
        register_evaluation(output, record)
        return
    if output.exists():
        raise FileExistsError(f"Preserve the existing evaluation: {output}")
    splits, _ = manifest_pairs(DATA, split_file)
    pairs = splits["val"]
    if not full and read_json(VAL200)["parent_manifest_sha256"] != protocol["split_manifest_sha256"]:
        raise ValueError("The fixed val200 cohort was generated from a different parent manifest")
    if len(pairs) != (1000 if full else 200):
        raise ValueError("Unexpected locked validation cohort")
    models, checkpoints = {}, {}
    for arm in ARMS:
        model = model_for(arm, parent, device).eval()
        _, checkpoints[arm] = restore(model, arm, epoch, protocol, weights_for(arm, calibration), device)
        models[arm] = model
    criterion = DCRLoss().to(device)
    contrast = [(ARMS[0], ARMS[1]), *((ARMS[1], part) for part in PARTS if ablation)]
    results = {arm: [] for arm in (*ARMS, *(PARTS if ablation else ()))}
    stats = {arm: [] for arm in ARMS}
    ids = []
    for pair in pairs:
        _, sar_u8, ycc, (optical, sar) = source_pair(pair, device)
        valid = sar > DATASET["invalid_threshold"]
        ids.append(pair[0].stem)
        for arm, model in models.items():
            raw, bands = predict(model, optical, sar, valid)
            prediction = {arm: raw}
            losses, diagnostics = criterion(raw, optical, sar, valid, bands, diagnostics=True)
            stats[arm].append({name: v.item() for name, v in {**losses, **diagnostics}.items()})
            if ablation and isinstance(model, DCRV32):
                p = criterion.pyramid
                _, masks = p.decompose(optical, valid)
                z1, z0 = torch.zeros_like(bands.r1), torch.zeros_like(bands.r0)
                for name, r1, r0 in zip(PARTS, (z1, z1, bands.r1), (z0, bands.r0, z0)):
                    _, reduced = p.reconstruct(Bands(bands.base, r1, r0), masks)
                    prediction[name] = torch.where(valid, reduced, raw)
                    checkpoints[name] = checkpoints[arm]
            for name, image in prediction.items():
                results[name].append(score(quantize(image), ycc[:, :, 0], sar_u8))
        if len(ids) == 1 or len(ids) % 50 == 0:
            print(f"Validation: {len(ids)}/{len(pairs)}", flush=True)
    work = pending(output)
    for arm in results:
        (work / arm).mkdir()
    metrics = summarize(work, ids, results, contrast, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    for arm in ARMS:
        fields = tuple(stats[arm][0])
        write_csv(work / arm / "loss_diagnostics.csv", ("image", *fields),
                  ((scene, *(row[key] for key in fields)) for scene, row in zip(ids, stats[arm])))
    record = dict(group=group, protocol=protocol, checkpoint_records=checkpoints, scene_ids=ids,
                  split_manifest=split_file.as_posix(), split_manifest_sha256=sha256_file(split_file),
                  metric_profile=DEFAULT_PROFILE, inference_precision="fp32", output_policy="clamp_then_uint8",
                  metrics=metrics, epoch=epoch,
                  evaluator_sha256={name: sha256_file(Path(name)) for name in
                                    ("utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")})
    write_json(work / "run_metadata.json", record)
    work.rename(output)
    register_evaluation(output, record)


def register_evaluation(output, record):
    entries = []
    metadata = (output / "run_metadata.json").as_posix()
    for name, metrics in record["metrics"].items():
        checkpoint = record["checkpoint_records"][name]
        entries.append(dict(id=f"{record['group']}-{name}", comparable_group=record["group"],
                            dataset="QXS-SAROPT", method=name, task="validation", status="validation_complete",
                            split="val", offset=0, sample_count=len(record["scene_ids"]),
                            split_manifest=record["split_manifest"], split_manifest_sha256=record["split_manifest_sha256"],
                            selected_scene_ids=record["scene_ids"], raw_metrics=(output / name / "metrics.csv").as_posix(),
                            checkpoint=checkpoint["checkpoint"], checkpoint_sha256=checkpoint["checkpoint_sha256"],
                            parent_checkpoint=record["protocol"]["parent_checkpoint"],
                            parent_checkpoint_sha256=record["protocol"]["parent_checkpoint_sha256"],
                            result_dir=(output / name).as_posix(), metadata_path=metadata, metrics=metrics,
                            metric_profile=record["metric_profile"], output_policy=record["output_policy"],
                            metric_source=dict(type="csv_row", path=(output / name / "metrics.csv").as_posix(),
                                               match={"image": "mean"}, columns={metric: metric for metric in metrics})))
    register_many_safely(entries)


def smoke(parent, device):
    splits, _ = manifest_pairs(DATA, MANIFEST)
    pair = splits["train"][:1]
    rows = collect_calibration(parent, pair, device)
    for name, values in rows.items():
        norms = values[0]["norms"]
        if any(not math.isfinite(value) for value in norms.values()):
            raise FloatingPointError("Non-finite calibration smoke gradients")
        print(f"{name}: {values[0]['scene_id']} {norms}", flush=True)
    criterion = DCRLoss().to(device)
    _, sar_u8, ycc, (optical, sar) = source_pair(pair[0], device)
    mask = sar > DATASET["invalid_threshold"]
    for arm in ARMS:
        model = model_for(arm, parent, device)
        with torch.inference_mode():
            metrics, sourcewise, _ = score(quantize(predict(model.eval(), optical, sar, mask)[0]), ycc[:, :, 0], sar_u8)
            print(f"{arm} validation path: {len(metrics)} fusion metrics, {len(sourcewise)} source metrics", flush=True)
        model.train()
        set_seed(SEED)
        o, s, valid, ids = next(iter(loader(pair, dict(dataset_config=DATASET, batch_size=1))))
        o, s, valid = o.to(device), s.to(device), valid.to(device).bool()
        for joint in (False, True):
            optimizer = optimizer_for(model, joint)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                raw, bands = predict(model, o, s, valid)
            losses, _ = criterion(raw, o, s, valid, bands)
            total = objective(losses, dict(lambda_D=1., lambda_R=1.))
            checked((total,), ids)
            total.backward()
            params = [param for group in optimizer.param_groups for param in group["params"]]
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
            if not norm:
                raise FloatingPointError(f"Zero smoke gradient for {arm}, joint={joint}")
            if not joint and any(p.grad is not None for module in (model.encoder, model.lwpd) for p in module.parameters()):
                raise ValueError(f"{arm} did not freeze the shared backbone")
            print(f"{arm} backward joint={joint}: {norm:.6g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "calibrate", "p1", "p2", "extend", "validate"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--calibration-samples", type=int, default=32)
    parser.add_argument("--epoch", type=int, default=P1_EPOCHS + P2_EPOCHS)
    parser.add_argument("--full", action="store_true", help="Use the complete locked val1000 cohort")
    parser.add_argument("--ablation", action="store_true", help="Also score component removal on the same scenes")
    parser.add_argument("--register-only", action="store_true", help="Register an already written validation result")
    args = parser.parse_args()
    if not 1 <= args.epoch <= P1_EPOCHS + P3_EPOCHS:
        parser.error("--epoch is outside the staged budget")
    if args.stage != "validate" and (args.full or args.ablation or args.register_only):
        parser.error("--full, --ablation and --register-only require validate")
    device = cuda_device(args.device)
    parent, record = load_parent()
    protocol = data_protocol(record)
    if args.stage == "smoke":
        smoke(parent, device)
    elif args.stage == "calibrate":
        calibrate(parent, protocol, device, args.calibration_samples)
    else:
        calibration = load_calibration(protocol)
        run_protocol = training_protocol(protocol)
        if args.stage == "validate":
            evaluate(parent, run_protocol, calibration, device, args.epoch, args.full, args.ablation, args.register_only)
        else:
            train(args.stage, parent, run_protocol, calibration, device)


if __name__ == "__main__":
    main()
