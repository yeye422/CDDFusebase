"""Matched one-epoch DRPR-V2.1 pilot on QXS-SAROPT."""

import argparse
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

import run_e2_gradient_weight_pilot as matched
from diagnose_e2_paired_reconstruction import monitor, verified_p0
from e2_drpr import DRPRV21
from run_dcfd_frozen import source_pair
from run_e2_aspr_pilot import write_csv
from run_e2_iccr_validation import cuda_device
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import OpticalSARDataset, manifest_pairs


MODEL_ROOT = Path("models/e2_drpr_v21/seed42")
OUTPUT = Path("test_result/e2_drpr_v21")
GROUP = "QXS-E2-DRPR-V21-SEED42"
ARMS = {"DRPR-G100": "E2-FT", "DRPR-G50": "E2-G50"}
INIT_SEED = 42


def archived_controls(protocol):
    records = {}
    for arm in matched.SCALES:
        folder = matched.MODEL_ROOT / arm
        metadata = folder / "run_metadata.json"
        record = read_json(metadata)
        expected = dict(protocol, arm=arm, gradient_weight=protocol["gradient_weights"][arm])
        mismatches = [key for key in expected if expected[key] != record["protocol"].get(key)]
        if mismatches:
            raise ValueError(f"{arm} archived training mismatch in {mismatches}; review before retraining")
        path = folder / "epoch_001.pth"
        matched.verified_checkpoint(path, record["checkpoint_sha256"])
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["variant"], saved["arm"], saved["epoch"], saved["protocol"]) != (
                "lwpd_e2", arm, 1, expected):
            raise ValueError(f"Unexpected control checkpoint: {path}")
        metrics = record["metrics"]
        optimizer = saved["optimizer"]
        if (metrics["samples"], metrics["updates"]) != (protocol["samples"], protocol["updates"]) or (
                {group["group_name"]: group["lr"] for group in optimizer["param_groups"]} != protocol["learning_rates"]
                or any(group["weight_decay"] != protocol["weight_decay"] for group in optimizer["param_groups"])
                or set(int(item["step"].item()) for item in optimizer["state"].values()) != {protocol["updates"]}):
            raise ValueError(f"Control optimizer or effective update count mismatch: {path}")
        records[arm] = dict(checkpoint=path.as_posix(), checkpoint_sha256=record["checkpoint_sha256"],
                            training_metadata=metadata.as_posix(), training_metadata_sha256=sha256_file(metadata))
    return records


def make_model(state, protocol, device):
    # Keep the RNG use of the original model construction, then isolate DRPR initialization.
    original, original_groups = matched.make_training_model(state, torch.device("cpu"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(INIT_SEED)
        model = DRPRV21()
    model.load_parent(state)
    names = {id(parameter): name for name, parameter in original.named_parameters()}
    model.to(device).requires_grad_(False)
    parameters = dict(model.named_parameters())
    groups = [dict(group, params=[parameters[names[id(p)]] for p in group["params"]])
              for group in original_groups]
    new_parameters = [(name, p) for name, p in model.drpr.named_parameters()]
    fusion_lr = protocol["learning_rates"]["base_fusion"]
    if fusion_lr != protocol["learning_rates"]["detail_fusion"]:
        raise ValueError("DRPR expects a shared rate for the existing fusion layers")
    groups.extend((dict(params=[p for name, p in new_parameters if name != "gamma"],
                        lr=fusion_lr, group_name="drpr"),
                   dict(params=[model.drpr.gamma], lr=fusion_lr, weight_decay=0., group_name="drpr_gamma")))
    selected = [p for group in groups for p in group["params"]]
    if len(selected) != len({id(p) for p in selected}):
        raise ValueError("Optimizer contains duplicate parameters")
    for parameter in selected:
        parameter.requires_grad_(True)
    return model, groups


def loss(model, criterion, batch, weight, log=False):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(*batch[:2], diagnostics=log)
    fused, ratios = prediction if log else (prediction, {})
    return criterion.fusion(*batch[:2], fused, batch[2], weight), ratios


def snapshot(model):
    return {name: value.detach().clone() for name, value in model.drpr.named_parameters()}


def module_logs(model, before=None):
    buckets = {"gamma": [], "interaction": [], "optical": [], "sar": [], "joint": []}
    for name, parameter in model.drpr.named_parameters():
        key = name.split(".")[1] if name.startswith("source_merge.") else name.split(".")[0]
        value = parameter.grad if before is None else parameter.detach() - before[name]
        if value is None:
            raise ValueError(f"No DRPR gradient tensor for {name}")
        buckets[key].append(value.float().square().sum())
    prefix = "grad" if before is None else "step"
    return {f"{prefix}_{key}": float(torch.stack(values).sum().sqrt()) for key, values in buckets.items()}


def training_arm(state, protocol, pairs, arm, device, validation_pairs):
    folder = MODEL_ROOT / arm
    checkpoint = folder / "epoch_001.pth"
    weight = protocol["gradient_weights"][ARMS[arm]]
    config = dict(protocol, arm=arm, architecture=DRPRV21.ARCHITECTURE, gradient_weight=weight,
                  drpr_init_seed=INIT_SEED, model_source_sha256=sha256_file(Path("e2_drpr.py")),
                  runner_sha256=sha256_file(Path(__file__)),
                  reconstruction_runner_sha256=sha256_file(Path("diagnose_e2_paired_reconstruction.py")),
                  reconstruction_manifest_sha256=sha256_file(Path("configs/e2_foundation_val200_v1.json")))
    if folder.exists():
        record = read_json(folder / "run_metadata.json")
        if record["protocol"] != config or not (folder / "paired_reconstruction.csv").is_file():
            raise ValueError(f"Existing training output has different provenance: {folder}")
        matched.verified_checkpoint(checkpoint, record["checkpoint_sha256"])
        return record
    matched.trainer.set_seed(matched.SEED)
    model, groups = make_model(state, protocol, device)
    optimizer = torch.optim.AdamW(groups, weight_decay=protocol["weight_decay"])
    parameters = [p for group in groups for p in group["params"]]
    dataset = OpticalSARDataset(pairs, training=True, **protocol["dataset_config"])
    loader = DataLoader(dataset, batch_size=protocol["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
    criterion = DirectFusionLosses().to(device)
    accumulation = protocol["accumulation_steps"]
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    totals = np.zeros(3)
    window = np.zeros(3)
    samples = window_samples = updates = 0
    logs = []
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(loader, 1):
        step_end = index % accumulation == 0
        next_update = updates + 1
        log_step = step_end and (next_update <= 3 or next_update % 100 == 0)
        images = tuple(x.to(device, non_blocking=True) for x in batch[:3])
        values, ratios = loss(model, criterion, images, weight, log_step)
        detached = torch.stack([value.detach() for value in values]).cpu().numpy()
        if not np.isfinite(detached).all():
            raise FloatingPointError(f"{arm}: non-finite loss at micro-batch {index}")
        size = batch[0].shape[0]
        totals += detached * size
        window += detached * size
        samples += size
        window_samples += size
        (values[0] / accumulation).backward()
        if step_end:
            torch.nn.utils.clip_grad_norm_(parameters, protocol["clip_grad"], error_if_nonfinite=True)
            if log_step:
                before = snapshot(model)
                gradients = module_logs(model)
            optimizer.step()
            if log_step:
                entry = dict(update=next_update, **dict(zip(("loss", "intensity", "gradient"), window / window_samples)),
                             gamma=float(model.drpr.gamma.detach()), **{key: float(value) for key, value in ratios.items()},
                             **gradients, **module_logs(model, before),
                             peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
                if not np.isfinite(list(entry.values())).all():
                    raise FloatingPointError(f"{arm}: non-finite diagnostic at update {next_update}")
                logs.append(entry)
                print(f"{arm} {next_update}/{protocol['updates']} {json.dumps(entry)}", flush=True)
                window.fill(0)
                window_samples = 0
            optimizer.zero_grad(set_to_none=True)
            updates = next_update
    if (samples, updates) != (protocol["samples"], protocol["updates"]):
        raise ValueError("Incomplete matched training epoch")
    if not all(bool(p.isfinite().all()) for p in parameters):
        raise FloatingPointError(f"{arm}: non-finite final parameters")
    metrics = dict(zip(("train_loss", "train_intensity", "train_gradient"), (totals / samples).tolist()))
    metrics.update(samples=samples, updates=updates)
    work = folder.with_name(f".{folder.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    saved = work / checkpoint.name
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), variant=model.variant,
                    architecture=model.ARCHITECTURE, arm=arm, epoch=1, protocol=config), saved)
    record = dict(protocol=config, checkpoint=checkpoint.as_posix(), checkpoint_sha256=sha256_file(saved),
                  metrics=metrics)
    write_csv(work / "updates.csv", tuple(logs[0]), (row.values() for row in logs))
    monitor(model, validation_pairs, device, work / "paired_reconstruction.csv")
    write_json(work / "run_metadata.json", record)
    work.rename(folder)
    return record


def train(state, protocol, pairs, arm, device):
    validation_pairs = {pair[0].stem: pair for pair in manifest_pairs(matched.DATA, matched.MANIFEST)[0]["val"]}
    arms = ARMS if arm == "all" else (arm,)
    for name in arms:
        record = training_arm(state, protocol, pairs, name, device, validation_pairs)
        identifier = f"{GROUP}-TRAIN-{name}"
        folder = Path(record["checkpoint"]).parent
        metadata = (folder / "run_metadata.json").as_posix()
        register_many_safely([dict(id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=name,
            split="train", offset=0, sample_count=protocol["samples"], task="training", status="training_complete",
            result_dir=folder.as_posix(), metadata_path=metadata, checkpoint=record["checkpoint"],
            checkpoint_sha256=record["checkpoint_sha256"], **matched.provenance(protocol),
            metric_profile="training_loss", output_policy="float_loss", metrics=record["metrics"],
            metric_source=dict(type="json_paths", path=metadata,
                               paths={key: ["metrics", key] for key in record["metrics"]}))])


def register_many_safely(entries):
    # The registrar writes entries before validating/rendering the entire historical index.
    # Preserve the completed output if an unrelated historical directory blocks rendering.
    import subprocess

    try:
        register_many(entries)
    except subprocess.CalledProcessError:
        saved = {row["id"]: row for row in read_json(Path("EXPERIMENT_REGISTRY.json"))["experiments"]}
        if any(saved.get(entry["id"]) != entry for entry in entries):
            raise
        print("Entries registered. Global index validation/rendering failed; see the prior diagnostics.", flush=True)


@torch.inference_mode()
def smoke_profile(model, images, device):
    model.eval()
    prediction = model(*images)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    initial_bytes = torch.cuda.memory_allocated(device)
    start = time.perf_counter()
    for _ in range(3):
        model(*images)
    torch.cuda.synchronize(device)
    result = dict(mean_ms=(time.perf_counter() - start) * 1000 / 3,
                  peak_forward_extra_mib=(torch.cuda.max_memory_allocated(device) - initial_bytes) / 2**20,
                  parameters=sum(p.numel() for p in model.parameters()))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as profiler:
        model(*images)
    result["profiled_operator_flops"] = sum(event.flops for event in profiler.key_averages())
    return prediction, result


def smoke(state, protocol, pair, device):
    matched.trainer.set_seed(matched.SEED)
    original = matched.make_training_model(state, device)[0]
    model, groups = make_model(state, protocol, device)
    _, _, _, images = source_pair(pair, device)
    expected, e2_cost = smoke_profile(original, images, device)
    actual, drpr_cost = smoke_profile(model, images, device)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    if not bool(torch.isfinite(actual).all() & (actual >= 0).all() & (actual <= 1).all()):
        raise ValueError("Invalid DRPR output range or finiteness")
    print(json.dumps(dict(scene=pair[0].stem, max_abs_error=float((expected - actual).abs().max()),
                          e2=e2_cost, drpr=drpr_cost)), flush=True)
    del original, expected, actual
    model.train()
    criterion = DirectFusionLosses().to(device)
    parameters = [p for group in groups for p in group["params"]]
    full_batch = [x.repeat(protocol["batch_size"], 1, 1, 1) for x in images]
    full_batch.append((full_batch[1] > 0).float())
    torch.cuda.reset_peak_memory_stats(device)
    values, _ = loss(model, criterion, full_batch, 10.)
    values[0].backward()
    torch.nn.utils.clip_grad_norm_(parameters, protocol["clip_grad"], error_if_nonfinite=True)
    if not bool(torch.isfinite(values[0])):
        raise FloatingPointError("The full-size BF16 micro-batch produced a non-finite loss")
    print(json.dumps(dict(full_bf16_micro_batch=list(full_batch[0].shape),
                          peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)), flush=True)
    model.zero_grad(set_to_none=True)
    del full_batch, values
    # Smoke uses one compact crop and three real optimizer steps with full accumulation.
    batch = [x[..., :32, :32].repeat(protocol["batch_size"], 1, 1, 1) for x in images]
    batch.append((batch[1] > 0).float())
    optimizer = torch.optim.AdamW(groups, weight_decay=protocol["weight_decay"])
    accumulation = protocol["accumulation_steps"]
    active = False
    torch.cuda.reset_peak_memory_stats(device)
    for update in range(1, 4):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation):
            values, ratios = loss(model, criterion, batch, 10., log=True)
            (values[0] / accumulation).backward()
        torch.nn.utils.clip_grad_norm_(parameters, protocol["clip_grad"], error_if_nonfinite=True)
        gradients = module_logs(model)
        before = snapshot(model)
        optimizer.step()
        updates = module_logs(model, before)
        scalars = dict(loss=float(values[0].detach()), gamma=float(model.drpr.gamma.detach()),
                       **{key: float(value) for key, value in ratios.items()}, **gradients, **updates,
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
        print(json.dumps(dict(update=update, **scalars)), flush=True)
        if not np.isfinite(list(scalars.values())).all():
            raise FloatingPointError(f"Smoke update {update} produced non-finite values")
        if update == 1 and (scalars["grad_interaction"] != 0 or
                            any(scalars[f"{kind}_{name}"] <= 0 for name in ("gamma", "optical", "sar", "joint")
                                for kind in ("grad", "step"))):
            raise ValueError("DRPR paths failed the expected first-update gradient pattern")
        active |= update > 1 and scalars["grad_interaction"] > 0 and scalars["step_interaction"] > 0
    if not active:
        raise ValueError("CCG did not activate in subsequent actual optimizer updates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "preflight", "smoke", "train", "controls", "val200", "val1000"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--arm", choices=("all", *ARMS), default="all")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    from e2_drpr_evaluation import lock_validation, validate

    if args.stage == "lock":
        lock_validation(write=True)
        return
    lock_validation()
    p0 = verified_p0()
    if not p0["passed"]:
        raise ValueError("P0 real-input reconstruction gate did not pass")
    device = cuda_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The matched pilot requires CUDA BF16")
    state, protocol, train_pairs, _ = matched.inputs(device)
    controls = archived_controls(protocol)
    if args.stage == "preflight":
        print(json.dumps(dict(p0=p0, controls=controls, training=protocol), indent=2), flush=True)
    elif args.stage == "smoke":
        smoke(state, protocol, train_pairs[0], device)
    elif args.stage == "train":
        train(state, protocol, train_pairs, args.arm, device)
    else:
        validate(args.stage, args.arm, protocol, controls, device)


if __name__ == "__main__":
    main()
