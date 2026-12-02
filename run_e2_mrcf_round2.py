"""Continue MRCF-V1.1 and E2-FT for one matched epoch, then score the fixed val200."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

import e2_drpr_evaluation as reference
import e2_mrcf_evaluation as evaluation
import run_e2_gradient_weight_pilot as matched
import run_e2_mrcf_pilot as pilot
from e2_mrcf import MRCFV11, VARIANT
from rjrf_evaluation import paired_stats
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import archived_controls, register_many_safely
from run_e2_iccr_validation import cuda_device
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import OpticalSARDataset, manifest_pairs


SEED = 43
ARMS = (pilot.ARM, matched.CONTROL)
MODEL_ROOT = Path("models/e2_mrcf_v11_round2/seed42")
OUTPUT = Path("test_result/e2_mrcf_v11/round2/val200")
GROUP = f"{pilot.GROUP}-ROUND2"


def saved_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def optimizer_updates(optimizer):
    return {int(item["step"].item()) for item in optimizer["state"].values()}


def first_epoch(config, matched_protocol, controls):
    candidate = pilot.verified_candidate(config)
    records = {pilot.ARM: candidate, matched.CONTROL: controls[matched.CONTROL]}
    parents = {}
    for name, record in records.items():
        checkpoint = saved_checkpoint(record["checkpoint"])
        expected = config if name == pilot.ARM else dict(matched_protocol, arm=name, gradient_weight=10.)
        if (checkpoint["variant"], checkpoint["arm"], checkpoint["epoch"], checkpoint["protocol"]) != (
                VARIANT if name == pilot.ARM else "lwpd_e2", name, 1, expected):
            raise ValueError(f"Unexpected first-round checkpoint: {record['checkpoint']}")
        if optimizer_updates(checkpoint["optimizer"]) != {config["updates"]}:
            raise ValueError(f"Incomplete first-round AdamW state: {record['checkpoint']}")
        parents[name] = {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
    return parents


def restored_optimizer(name, state, parent, weight_decay, device):
    model, groups = (pilot.make_model(state, device) if name == pilot.ARM
                     else matched.make_training_model(state, device))
    saved = saved_checkpoint(parent["checkpoint"])
    if [group["group_name"] for group in groups] != [group["group_name"] for group in saved["optimizer"]["param_groups"]]:
        raise ValueError(f"Optimizer groups changed since round 1: {name}")
    model.load_state_dict(saved["model"], strict=True)
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    optimizer.load_state_dict(saved["optimizer"])
    return model.train(), optimizer


def loss_and_routes(name, model, criterion, images, log):
    if name == pilot.ARM:
        return pilot.training_loss(model, criterion, images, log)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fused = model(*images[:2])
    return criterion.fusion(*images[:2], fused, images[2], 10.), {}


def step_batch(name, model, optimizer, criterion, images, update, config, log, step_end):
    losses, routes = loss_and_routes(name, model, criterion, images, log)
    values = pilot.checked_losses(losses)
    (losses[0] / config["accumulation_steps"]).backward()
    diagnostics = pilot.update_optimizer(optimizer, update, config["clip_grad"], log and name == pilot.ARM) if step_end else {}
    return values, {**{key: float(value) for key, value in routes.items()}, **diagnostics}


def load_result(name, config):
    folder = MODEL_ROOT / name
    record = read_json(folder / "run_metadata.json")
    path = folder / "epoch_002.pth"
    if (record["protocol"], record["checkpoint"], record["metrics"]["samples"], record["metrics"]["updates"]) != (
            config, path.as_posix(), config["samples"], config["updates"]):
        raise ValueError(f"Existing continuation has different provenance: {folder}")
    matched.verified_checkpoint(path, record["checkpoint_sha256"])
    return record


def register_training(name, record):
    config = record["protocol"]
    parent = config["resume_checkpoints"][name]
    folder = Path(record["checkpoint"]).parent
    metadata = (folder / "run_metadata.json").as_posix()
    identifier = f"{GROUP}-TRAIN-{name}"
    register_many_safely([dict(id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=name,
        split="train", offset=0, sample_count=config["samples"], task="training", status="training_complete",
        result_dir=folder.as_posix(), metadata_path=metadata, checkpoint=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"], parent_checkpoint=parent["checkpoint"],
        parent_checkpoint_sha256=parent["checkpoint_sha256"], split_manifest=config["split_manifest"],
        split_manifest_sha256=config["split_manifest_sha256"],
        metric_profile="training_loss", output_policy="float_loss", metrics=record["metrics"],
        metric_source=dict(type="json_paths", path=metadata,
                           paths={key: ["metrics", key] for key in record["metrics"]}))])


def train_arm(name, state, config, pairs, device):
    folder = MODEL_ROOT / name
    if folder.exists():
        register_training(name, load_result(name, config))
        return
    model, optimizer = restored_optimizer(name, state, config["resume_checkpoints"][name], config["weight_decay"], device)
    matched.trainer.set_seed(SEED)
    dataset = OpticalSARDataset(pairs, training=True, **config["dataset_config"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
    criterion = DirectFusionLosses().to(device)
    updates = samples = window_samples = 0
    totals, window = np.zeros(3), np.zeros(3)
    rows = []
    torch.cuda.reset_peak_memory_stats(device)
    for index, batch in enumerate(loader, 1):
        step_end = index % config["accumulation_steps"] == 0
        update = config["resume_updates"] + updates + 1
        log = step_end and (updates == 0 or (updates + 1) % 100 == 0)
        images = tuple(x.to(device, non_blocking=True) for x in batch[:3])
        values, stats = step_batch(name, model, optimizer, criterion, images, update, config, log, step_end)
        size = images[0].shape[0]
        window += values * size
        totals += values * size
        samples += size
        window_samples += size
        updates += int(step_end)
        if log:
            row = dict(update=update, **dict(zip(pilot.LOSS_FIELDS, window / window_samples)), **stats,
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(f"Non-finite continuation diagnostics for {name} at {update}")
            rows.append(row)
            print(f"{name} {json.dumps(row)}", flush=True)
            window.fill(0)
            window_samples = 0
    if (samples, updates) != (config["samples"], config["updates"]) or optimizer_updates(optimizer.state_dict()) != {
            config["resume_updates"] + updates}:
        raise ValueError(f"Incomplete continuation for {name}")
    if not all(bool(p.isfinite().all()) for p in model.parameters()):
        raise FloatingPointError(f"Non-finite parameters after continuation: {name}")
    work = folder.with_name(f".{folder.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    checkpoint = work / "epoch_002.pth"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), variant=model.variant,
                    arm=name, epoch=2, protocol=config), checkpoint)
    record = dict(checkpoint=(folder / checkpoint.name).as_posix(), checkpoint_sha256=sha256_file(checkpoint), protocol=config,
                  metrics=dict(zip(("train_loss", "train_intensity", "train_gradient"), (totals / samples).tolist()),
                               samples=samples, updates=updates, cumulative_updates=config["resume_updates"] + updates))
    write_csv(work / "updates.csv", tuple(rows[0]), (row.values() for row in rows))
    write_json(work / "run_metadata.json", record)
    work.rename(folder)
    register_training(name, record)


def round1_metrics(ids, config):
    root = pilot.OUTPUT / "val200"
    metadata = read_json(root / "run_metadata.json")
    checksums = read_json(root / "result_checksums.json")
    if metadata["scene_ids"] != ids or any(metadata.get(key) != value for key, value in (
            ("split_manifest_sha256", sha256_file(reference.MANIFEST)), ("metric_profile", reference.DEFAULT_PROFILE),
            ("output_policy", matched.POLICY), ("inference_precision", "fp32"))):
        raise ValueError("First-round evaluation uses a different fixed val200 protocol")
    results = {}
    for arm in (reference.E2, *ARMS):
        expected = config["resume_checkpoints"].get(arm)
        if expected is not None and any(metadata["checkpoints"][arm].get(k) != v for k, v in expected.items()):
            raise ValueError(f"First-round evaluation checkpoint mismatch: {arm}")
        path = f"{arm}/metrics.csv"
        if sha256_file(root / path) != checksums[path]:
            raise ValueError(f"First-round metrics hash mismatch: {path}")
        with (root / path).open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))[:len(ids)]
        if [row["image"] for row in rows] != ids:
            raise ValueError(f"First-round scene order mismatch: {path}")
        results[arm] = np.asarray([[float(row[key]) for key in reference.METRICS] for row in rows])
    return results


def write_trends(path, ids, first, current):
    second = {name: np.asarray([row[0] for row in current[name]]) for name in ARMS}
    rows = []
    for index, key in enumerate(reference.METRICS):
        values = {f"{name}_e{epoch}": table[name][:, index] for epoch, table in ((1, first), (2, second)) for name in ARMS}
        expected = np.isfinite(first[reference.E2][:, index]) if key == "MS_SSIM" else np.ones(len(ids), dtype=bool)
        mask = expected & np.isfinite(list(values.values())).all(axis=0)
        for name in ARMS:
            before, after = (values[f"{name}_e{epoch}"] for epoch in (1, 2))
            lost = np.asarray(ids)[expected & np.isfinite(before) & ~np.isfinite(after)]
            stats = paired_stats(values, mask, f"{name}_e1", f"{name}_e2")
            rows.append((name, key, stats["count"], stats["baseline"], stats["candidate"], stats["delta"],
                         *(stats["ci95"] or (None, None)), " ".join(lost)))
    write_csv(path, ("method", "metric", "common_count", "epoch1_mean", "epoch2_mean", "epoch2_minus_epoch1",
                     "ci95_low", "ci95_high", "new_nonfinite_scene_ids"), rows)


def validate(config, controls, device):
    ids = reference.lock_validation()["splits"]["val"]
    training = config["matched_protocol"]
    previous, archive = evaluation.verified_val200_controls(training, controls, ids, device)
    first = round1_metrics(ids, config)
    records = {name: load_result(name, config) for name in ARMS}
    paths = dict(archive["checkpoints"])
    paths.update({name: {key: record[key] for key in ("checkpoint", "checkpoint_sha256")} for name, record in records.items()})
    protocol = dict(evaluation.validation_protocol(ids, device), checkpoints=paths, control_archive=archive,
                    first_round_metadata_sha256=sha256_file(pilot.OUTPUT / "val200/run_metadata.json"), continuation=config)
    if OUTPUT.exists():
        if read_json(OUTPUT / "run_metadata.json") != protocol:
            raise FileExistsError(f"Existing evaluation has different provenance: {OUTPUT}")
        for path, digest in read_json(OUTPUT / "result_checksums.json").items():
            if sha256_file(OUTPUT / path) != digest:
                raise ValueError(f"Round 2 evaluation result hash mismatch: {path}")
    else:
        pool = {pair[0].stem: pair for pair in manifest_pairs(matched.DATA, matched.MANIFEST)[0]["val"]}
        pairs = [pool[scene] for scene in ids]
        references = tuple(name for name in paths if name != pilot.ARM)
        cache = {name: ({} if name == matched.CONTROL else dict(zip(ids, previous[name]))) for name in references}
        results = reference.infer(references, pairs, device, paths, cache)
        saved = saved_checkpoint(records[pilot.ARM]["checkpoint"])
        if (saved["variant"], saved["arm"], saved["epoch"], saved["protocol"]) != (VARIANT, pilot.ARM, 2, config):
            raise ValueError("Unexpected round 2 MRCF model")
        model = MRCFV11()
        model.load_state_dict(saved["model"], strict=True)
        results[pilot.ARM], routing, losses = evaluation.infer_candidate(
            model.to(device).eval(), pairs, device, config["dataset_config"]["invalid_threshold"])
        work = OUTPUT.with_name(f".val200-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        for name in results:
            (work / name).mkdir()
        summaries = summarize(work, ids, results, (), diagnostic_fields=(), source_metrics=reference.SOURCE_FIELDS)
        for filename, fields, offset in (("metrics.csv", reference.METRICS, 0), ("sourcewise.csv", reference.SOURCE_FIELDS, 1)):
            write_csv(work / filename, ("method", "image", *fields),
                      ((name, scene, *row[offset]) for name, rows in results.items() for scene, row in zip(ids, rows)))
        columns = tuple(routing[0])
        evaluation.write_scene_table(work / "routing_summary.csv", ids, columns, [tuple(row[k] for k in columns) for row in routing])
        evaluation.write_scene_table(work / "float_losses.csv", ids, pilot.LOSS_FIELDS, losses)
        evaluation.paired_screen(work, ids, results)
        screen_file = work / "screening.json"
        screen = read_json(screen_file)
        outcome = screen["candidates"][pilot.ARM]
        screen["decision"] = "val1000_confirmation" if outcome["mode_a_passed"] or outcome["mode_b_passed"] else "freeze_mrcf_v11"
        write_json(screen_file, screen)
        write_trends(work / "epoch_trends.csv", ids, first, results)
        write_json(work / "registry_metrics.json", summaries)
        write_json(work / "run_metadata.json", protocol)
        write_json(work / "result_checksums.json", {p.relative_to(work).as_posix(): sha256_file(p) for p in
                                                   sorted(work.rglob("*")) if p.is_file()})
        work.rename(OUTPUT)
    group = f"{GROUP}-VAL200"
    source = OUTPUT / "registry_metrics.json"
    register_many_safely([dict(id=f"{group}-{name}", comparable_group=group, dataset="QXS-SAROPT", method=name,
        split="val", offset=0, sample_count=len(ids), task="fusion", status="development_validation",
        result_dir=(OUTPUT / name).as_posix(), metadata_path=(OUTPUT / "run_metadata.json").as_posix(),
        raw_metrics=(OUTPUT / name / "metrics.csv").as_posix(), split_manifest=protocol["split_manifest"],
        split_manifest_sha256=protocol["split_manifest_sha256"], **paths[name],
        metric_profile=reference.DEFAULT_PROFILE, output_policy=matched.POLICY, metrics=metrics,
        metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [name, key] for key in metrics}))
        for name, metrics in read_json(source).items()])
    print(OUTPUT, flush=True)


def smoke(state, config, pair, device):
    criterion = DirectFusionLosses().to(device)
    for name in ARMS:
        model, optimizer = restored_optimizer(name, state, config["resume_checkpoints"][name], config["weight_decay"], device)
        matched.trainer.set_seed(SEED)
        dataset = OpticalSARDataset([pair], training=True, **config["dataset_config"])
        images = [x[None, :, :31, :33].to(device) for x in dataset[0][:3]]
        for index in range(config["accumulation_steps"]):
            step_end = index + 1 == config["accumulation_steps"]
            step_batch(name, model, optimizer, criterion, images, config["resume_updates"] + 1, config, step_end, step_end)
        if optimizer_updates(optimizer.state_dict()) != {config["resume_updates"] + 1}:
            raise ValueError(f"Continuation smoke failed for {name}")
        print(f"{name}: restored AdamW and completed in-memory update {config['resume_updates'] + 1}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "smoke", "train", "val200"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    device = cuda_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The matched continuation requires CUDA BF16")
    ids = reference.lock_validation()["splits"]["val"]
    state, protocol, original_order, _ = matched.inputs(device)
    controls = archived_controls(protocol)
    parents = first_epoch(pilot.run_config(protocol), protocol, controls)
    permutation = torch.randperm(len(original_order), generator=torch.Generator().manual_seed(SEED)).tolist()
    pairs = [original_order[i] for i in permutation]
    config = dict(protocol, matched_protocol=protocol, epoch=2, optimizer="resume_adamw", resume_updates=protocol["updates"],
                  resume_checkpoints=parents, data_seed=SEED, gradient_weight=10.,
                  train_order_sha256=hashlib.sha256("\n".join(pair[0].stem for pair in pairs).encode()).hexdigest(),
                  continuation_sources={name: sha256_file(Path(name)) for name in (
                      Path(__file__).name, "run_e2_mrcf_pilot.py", "e2_mrcf.py", "e2_mrcf_evaluation.py")})
    if args.stage == "preflight":
        round1_metrics(ids, config)
        print(json.dumps(config, indent=2), flush=True)
    elif args.stage == "smoke":
        smoke(state, config, pairs[0], device)
    elif args.stage == "train":
        for name in ARMS:
            train_arm(name, state, config, pairs, device)
    else:
        validate(config, controls, device)


if __name__ == "__main__":
    main()
