"""Run the fixed MRCF-V1.1 QXS-SAROPT pilot, one stage at a time."""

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
from e2_mrcf import INIT_SEED, PARENT_LAYERS, MRCFV11, rms
from e2_drpr_evaluation import MANIFEST, lock_validation
from run_dcfd_frozen import source_pair
from run_e2_aspr_pilot import write_csv
from run_e2_drpr_pilot import archived_controls, register_many_safely
from run_e2_iccr_validation import cuda_device
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import OpticalSARDataset


ARM = "MRCF-V1.1"
GROUP = "QXS-E2-MRCF-V11-SEED42"
MODEL_ROOT = Path("models/e2_mrcf_v11/seed42") / ARM
OUTPUT = Path("test_result/e2_mrcf_v11")
LEARNING_RATES = dict(encoder_early=2e-6, encoder_tail=1e-5, decoder=2e-5,
                      base_fusion=5e-5, detail_fusion=5e-5, lwpd=5e-5)
NEW_GROUPS = ("mre", "crc", "router")
MONITORED_GROUPS = ("dynamic_experts", *NEW_GROUPS)
LOSS_FIELDS = ("L_F", "L_I", "L_G")


def run_config(protocol):
    if (protocol["seed"], protocol["epochs"], protocol["samples"], protocol["updates"],
            protocol["gradient_weights"][matched.CONTROL], protocol["learning_rates"]) != (
            42, 1, 8000, 1000, 10., LEARNING_RATES):
        raise ValueError("Parent does not match the frozen MRCF training protocol")
    return dict(protocol, arm=ARM, architecture=MRCFV11.ARCHITECTURE, gradient_weight=10., init_seed=INIT_SEED,
                mrcf_learning_rates=dict(dynamic_experts=5e-5, **dict.fromkeys(NEW_GROUPS, 2.5e-4)),
                warmup=dict(initial_lr=5e-5, updates=100), validation_lock_sha256=sha256_file(MANIFEST),
                mrcf_source_sha256={name: sha256_file(Path(name)) for name in ("e2_mrcf.py", Path(__file__).name)})


def make_model(state, device):
    # Consume exactly the control's model-construction RNG, then build the isolated MRCF model.
    parent, old_groups = matched.make_training_model(state, torch.device("cpu"))
    names = {id(parameter): name for name, parameter in parent.named_parameters()}
    model = MRCFV11()
    model.load_parent(state)
    model.to(device).requires_grad_(False)
    params = dict(model.named_parameters())
    groups = [dict(group, params=[params[names[id(p)]] for p in group["params"]
                                  if not names[id(p)].startswith(tuple(f"{path}." for path in PARENT_LAYERS))])
              for group in old_groups]
    groups.append(dict(group_name="dynamic_experts", lr=5e-5,
                       params=[p for path in PARENT_LAYERS for p in model.get_submodule(path).parameters()]))
    groups.extend(dict(group_name=name, lr=5e-5, params=list(model.get_submodule(name).parameters()))
                  for name in NEW_GROUPS)
    selected = [parameter for group in groups for parameter in group["params"]]
    active = {id(p) for name, p in params.items()
              if not name.startswith(("encoder.baseFeature.", "encoder.detailFeature."))}
    if len(selected) != len(active) or {id(p) for p in selected} != active:
        raise ValueError("MRCF optimizer groups must cover each active parameter once")
    for parameter in selected:
        parameter.requires_grad_(True)
    return model, groups


def training_loss(model, criterion, images, diagnostics=False):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(*images[:2], diagnostics=diagnostics)
    fused, stats = prediction if diagnostics else (prediction, {})
    return criterion.fusion(*images[:2], fused, images[2], 10.), stats


def snapshot(groups):
    return {group["group_name"]: [p.detach().clone() for p in group["params"]]
            for group in groups if group["group_name"] in MONITORED_GROUPS}


def norm(values):
    return float(torch.stack([v.detach().float().square().sum() for v in values]).sum().sqrt())


def update_optimizer(optimizer, update, clip, diagnostics):
    groups = optimizer.param_groups
    parameters = [p for group in groups for p in group["params"]]
    total_gradient = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    rate = 5e-5 + 2e-4 * min(update / 100, 1.)
    tracked = {group["group_name"]: group["params"] for group in groups
               if group["group_name"] in MONITORED_GROUPS}
    for group in groups:
        if group["group_name"] in NEW_GROUPS:
            group["lr"] = rate
    stats = {}
    if diagnostics:
        before = snapshot(groups)
        stats = {f"grad_{name}": norm(p.grad for p in params) for name, params in tracked.items()}
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if diagnostics:
        stats.update({f"step_{name}": norm(p.detach() - old for p, old in zip(params, before[name]))
                      for name, params in tracked.items()})
        stats.update(relationship_lr=rate, total_gradient_before_clip=float(total_gradient))
    return stats


def checked_losses(losses):
    values = torch.stack([loss.detach() for loss in losses]).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError(f"Non-finite MRCF loss: {values}")
    return values


def register_training(record):
    identifier = f"{GROUP}-TRAIN"
    metadata = (MODEL_ROOT / "run_metadata.json").as_posix()
    register_many_safely([dict(id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=ARM,
        split="train", offset=0, sample_count=record["protocol"]["samples"], task="training", status="training_complete",
        result_dir=MODEL_ROOT.as_posix(), metadata_path=metadata, checkpoint=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"], **matched.provenance(record["protocol"]),
        metric_profile="training_loss", output_policy="float_loss", metrics=record["metrics"],
        metric_source=dict(type="json_paths", path=metadata,
                           paths={key: ["metrics", key] for key in record["metrics"]}))])


def verified_candidate(config):
    checkpoint = MODEL_ROOT / "epoch_001.pth"
    metadata = MODEL_ROOT / "run_metadata.json"
    record = read_json(metadata)
    if (record["protocol"], record["checkpoint"], record["metrics"]["samples"], record["metrics"]["updates"]) != (
            config, checkpoint.as_posix(), config["samples"], config["updates"]):
        raise ValueError(f"Existing run differs from the fixed MRCF protocol: {metadata}")
    matched.verified_checkpoint(checkpoint, record["checkpoint_sha256"])
    return record


def train(state, config, pairs, device):
    if MODEL_ROOT.exists():
        register_training(verified_candidate(config))
        return
    matched.trainer.set_seed(matched.SEED)
    model, groups = make_model(state, device)
    model.train()
    dataset = OpticalSARDataset(pairs, training=True, **config["dataset_config"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    criterion = DirectFusionLosses().to(device)
    accumulation = config["accumulation_steps"]
    totals, window = np.zeros(3), np.zeros(3)
    updates = samples = window_samples = 0
    rows = []
    torch.cuda.reset_peak_memory_stats(device)
    for index, batch in enumerate(loader, 1):
        step_end = index % accumulation == 0
        next_update = updates + 1
        log_step = step_end and (next_update <= 2 or next_update % 100 == 0)
        images = tuple(x.to(device, non_blocking=True) for x in batch[:3])
        losses, stats = training_loss(model, criterion, images, log_step)
        size = images[0].shape[0]
        weighted = checked_losses(losses) * size
        totals += weighted
        window += weighted
        samples += size
        window_samples += size
        (losses[0] / accumulation).backward()
        if step_end:
            update_stats = update_optimizer(optimizer, next_update, config["clip_grad"], log_step)
            updates = next_update
            if log_step:
                row = dict(update=updates, **dict(zip(LOSS_FIELDS, window / window_samples)),
                           **{key: float(value) for key, value in stats.items()}, **update_stats,
                           peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
                if not np.isfinite(list(row.values())).all():
                    raise FloatingPointError(f"Non-finite MRCF diagnostics at update {updates}")
                rows.append(row)
                print(json.dumps(row), flush=True)
                window.fill(0)
                window_samples = 0
    if (samples, updates) != (config["samples"], config["updates"]):
        raise ValueError("Incomplete MRCF epoch")
    if not all(bool(p.isfinite().all()) for p in model.parameters()):
        raise FloatingPointError("Non-finite MRCF parameters after training")
    work = MODEL_ROOT.with_name(f".{ARM}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    saved = work / "epoch_001.pth"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), variant=model.variant,
                    architecture=model.ARCHITECTURE, arm=ARM, epoch=1, protocol=config), saved)
    record = dict(protocol=config, checkpoint=(MODEL_ROOT / saved.name).as_posix(), checkpoint_sha256=sha256_file(saved),
                  metrics=dict(zip(("train_loss", "train_intensity", "train_gradient"), (totals / samples).tolist()),
                               samples=samples, updates=updates))
    write_csv(work / "updates.csv", tuple(rows[0]), (row.values() for row in rows))
    write_json(work / "run_metadata.json", record)
    work.rename(MODEL_ROOT)
    register_training(record)


@torch.inference_mode()
def check_initialization(parent, model, images, device):
    def outputs(network):
        prediction, features = network(*images, return_features=True)
        return features["fused_base"], features["fused_detail"], prediction

    errors = {}
    for precision, autocast in (("fp32", False), ("bf16", True)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            expected, actual = outputs(parent), outputs(model)
        differences = {name: float((a.float() - b.float()).abs().max())
                       for name, a, b in zip(("B_f", "D_f", "F"), expected, actual)}
        if not all(np.isfinite(list(differences.values()))) or (not autocast and max(differences.values()) > 1e-5):
            raise ValueError(f"MRCF initialization mismatch ({precision}): {differences}")
        errors[precision] = differences
    for route in model.route_weights(*model.encode_pair(*images)):
        torch.testing.assert_close(route, torch.full_like(route, 1 / 3))
    for path in PARENT_LAYERS:
        old = parent.get_submodule(path)
        new = model.get_submodule(path).conv
        bank = new.weight.unflatten(0, (3, old.out_channels))
        torch.testing.assert_close(bank.mean(0), old.weight, atol=1e-7, rtol=0.)
        torch.testing.assert_close(rms(bank - old.weight) / rms(old.weight), torch.tensor(.10, device=device))
        if old.bias is not None:
            torch.testing.assert_close(new.bias, old.bias.repeat(3), atol=0., rtol=0.)
    counts = [sum(p.numel() for p in item.parameters()) for item in (parent, model)]
    if counts != [1_001_832, 1_143_185]:
        raise ValueError(f"Parameter budget mismatch: {counts}")
    return dict(max_abs_error=errors, parent_parameters=counts[0], mrcf_parameters=counts[1])


@torch.inference_mode()
def inference_cost(model, images, device):
    model(*images)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    start = time.perf_counter()
    for _ in range(5):
        model(*images)
    torch.cuda.synchronize(device)
    return dict(mean_ms=(time.perf_counter() - start) * 200,
                peak_extra_mib=(torch.cuda.max_memory_allocated(device) - baseline) / 2**20)


def smoke(state, config, pair, device):
    root = OUTPUT / "smoke"
    if root.exists():
        record = read_json(root / "run_metadata.json")
        if record["protocol"] != config or record["scene"] != pair[0].stem:
            raise FileExistsError(f"Existing smoke output has different provenance: {root}")
        print(json.dumps(record, indent=2), flush=True)
        return
    parent = matched.make_training_model(state, device)[0].eval()
    model, groups = make_model(state, device)
    model.eval()
    _, _, _, images = source_pair(pair, device)
    stats = check_initialization(parent, model, images, device)
    stats["fp32_inference_cost"] = {"parent": inference_cost(parent, images, device),
                                     "mrcf": inference_cost(model, images, device)}
    del parent
    model.train()
    criterion = DirectFusionLosses().to(device)
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    dataset = OpticalSARDataset([pair], training=True, **config["dataset_config"])
    matched.trainer.set_seed(matched.SEED)
    full = [x.unsqueeze(0).repeat(config["batch_size"], 1, 1, 1).to(device) for x in dataset[0][:3]]
    torch.cuda.reset_peak_memory_stats(device)
    steps = []
    for update, batch in ((1, full), (2, [x[..., :31, :33] for x in full])):
        for micro in range(config["accumulation_steps"]):
            losses, routes = training_loss(model, criterion, batch, diagnostics=micro == config["accumulation_steps"] - 1)
            checked_losses(losses)
            (losses[0] / config["accumulation_steps"]).backward()
        result = dict(update=update, shape=list(batch[0].shape),
                      **update_optimizer(optimizer, update, config["clip_grad"], True),
                      **{key: float(value) for key, value in routes.items()},
                      peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
        if any(result[f"grad_{name}"] <= 0 or result[f"step_{name}"] <= 0 for name in (
                ("dynamic_experts", "router") if update == 1 else MONITORED_GROUPS)):
            raise ValueError(f"Missing expected gradient or update: {result}")
        if update == 1 and any(result[f"grad_{name}"] != 0 for name in ("mre", "crc")):
            raise ValueError("MRE/CRC must have zero gradient while the initial router is zero")
        if not all(np.isfinite(v) for k, v in result.items() if k != "shape"):
            raise FloatingPointError(f"Non-finite smoke diagnostics: {result}")
        steps.append(result)
    record = dict(protocol=config, scene=pair[0].stem, initialization=stats, optimizer_steps=steps)
    work = root.with_name(f".smoke-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    write_json(work / "run_metadata.json", record)
    work.rename(root)
    print(json.dumps(record, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "smoke", "train", "val200"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    device = cuda_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("MRCF matched training requires CUDA BF16")
    lock_validation()
    state, protocol, train_pairs, _ = matched.inputs(device)
    config = run_config(protocol)
    controls = archived_controls(protocol)
    if args.stage == "preflight":
        from e2_mrcf_evaluation import verified_val200_controls

        _, archive = verified_val200_controls(protocol, controls, lock_validation()["splits"]["val"], device)
        print(json.dumps(dict(training=config, controls=controls, evaluation_archive=archive), indent=2), flush=True)
    elif args.stage == "smoke":
        smoke(state, config, train_pairs[0], device)
    elif args.stage == "train":
        train(state, config, train_pairs, device)
    else:
        from e2_mrcf_evaluation import validate

        validate(config, controls, device)


if __name__ == "__main__":
    main()
