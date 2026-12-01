"""One matched QXS epoch at three gradient weights on the original LWPD-E2."""

import argparse
import csv
import hashlib
import os
from pathlib import Path, WindowsPath
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

import train_lwpd as trainer
from rjrf_evaluation import RETENTION, STRUCTURE, absolute_gates
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_dpca_sourcewise import SOURCE_FIELDS, sourcewise_pairs
from run_e2_aspr_pilot import summarize
from run_e2_baseline_diagnostics import CHECKPOINT, E2, E2_ARCHIVE, gradient_model, verified_checkpoint
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from test_OS import evaluate
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import OpticalSARDataset, manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


GROUP = "QXS-LWPD-E2-GRADIENT-WEIGHT-V1-SEED42"
MODEL_ROOT = Path("models/lwpd_e2_gradient_weight_v1/seed42")
OUTPUT = Path("test_result/lwpd_e2_gradient_weight_v1/val200/offset200")
POLICY = "clamp_then_uint8"
CONTROL = "E2-FT"
SCALES = {CONTROL: 1., "E2-G50": .5, "E2-G20": .2}
VAL_OFFSET, VAL_COUNT, SEED = 200, 200, 42
PAIR_FIELDS = (*SOURCE_FIELDS, "PSNR_O", "PSNR_S")
CONTRASTS = (*((E2, arm) for arm in SCALES), *((CONTROL, arm) for arm in SCALES if arm != CONTROL))


def inputs(device):
    parent = verified_checkpoint(CHECKPOINT, read_json(E2_ARCHIVE / "run_metadata.json")["checkpoint_sha256"])
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    args = state["args"]
    if (state["variant"], state["epoch"], state["stage"], args.get("gradient_loss", "baseline"),
            Path(args["split_manifest"]).resolve()) != ("lwpd_e2", 15, "joint", "baseline", MANIFEST.resolve()):
        raise ValueError("Expected the original completed LWPD-E2 on the locked split")
    splits, _ = manifest_pairs(DATA, MANIFEST)
    if len(splits["train"]) != 8000 or len(splits["val"]) != 1000:
        raise ValueError("Expected the locked QXS train8000 and val1000")
    order = torch.randperm(len(splits["train"]), generator=torch.Generator().manual_seed(SEED)).tolist()
    train_pairs = [splits["train"][i] for i in order]
    val_pairs = splits["val"][VAL_OFFSET:VAL_OFFSET + VAL_COUNT]
    dataset_config = {key: args[key] for key in ("patch_size", "invalid_threshold", "min_valid_fraction")}
    accumulation, batch_size = args["accumulation_steps"], args["batch_size"]
    if len(train_pairs) % (accumulation * batch_size):
        raise ValueError("The fixed epoch must have complete accumulated batches")
    names = (Path(__file__).name, "run_e2_baseline_diagnostics.py", "direct_fusion.py", "lwpd.py",
             "net.py", "train_lwpd.py", "train_direct_fusion.py", "utils/dataset_os.py")
    protocol = dict(parent_checkpoint=parent["checkpoint"], parent_checkpoint_sha256=parent["checkpoint_sha256"],
                    split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
                    source_sha256={name: sha256_file(Path(name)) for name in names},
                    seed=SEED, device=device_identity(device), precision="bf16_forward_fp32_loss",
                    optimizer="fresh_adamw", weight_decay=args["weight_decay"], clip_grad=args["clip_grad"],
                    learning_rates={group["group_name"]: group["lr"] for group in state["optimizer"]["param_groups"]},
                    gradient_weights={arm: args["gradient_weight"] * factor for arm, factor in SCALES.items()},
                    objective="intensity_plus_weighted_max_gradient",
                    epochs=1, samples=len(train_pairs), batch_size=batch_size, accumulation_steps=accumulation,
                    updates=len(train_pairs) // (accumulation * batch_size), dataset_config=dataset_config,
                    train_order_sha256=hashlib.sha256("\n".join(p[0].stem for p in train_pairs).encode()).hexdigest())
    return state, protocol, train_pairs, val_pairs


def make_training_model(state, device):
    model, scopes = gradient_model(state)
    settings = scopes["E2-joint"]
    groups = {name: [] for name in settings["parameter_learning_rates"]}
    for name, parameter in model.to(device).named_parameters():
        group = settings["parameter_groups"].get(name)
        parameter.requires_grad_(group is not None)
        if group is not None:
            groups[group].append(parameter)
    return model, [dict(params=parameters, lr=settings["parameter_learning_rates"][name], group_name=name)
                   for name, parameters in groups.items()]


def fusion_loss(model, criterion, batch, device, weight):
    o, s, valid = (x.to(device, non_blocking=True) for x in batch[:3])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        fused = model(o, s)
    return criterion.fusion(o, s, fused, valid, weight)


def train_epoch(state, pairs, protocol, arm, device):
    trainer.set_seed(SEED)
    model, groups = make_training_model(state, device)
    model.train()
    optimizer = torch.optim.AdamW(groups, weight_decay=protocol["weight_decay"])
    parameters = tuple(p for group in groups for p in group["params"])
    criterion = DirectFusionLosses().to(device)
    dataset = OpticalSARDataset(pairs, training=True, **protocol["dataset_config"])
    loader = DataLoader(dataset, batch_size=protocol["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
    accumulation = protocol["accumulation_steps"]
    totals = np.zeros(3, dtype=np.float64)
    updates = samples = 0
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(loader, 1):
        values = fusion_loss(model, criterion, batch, device, protocol["gradient_weights"][arm])
        detached = torch.stack([value.detach() for value in values]).cpu().numpy()
        if not np.isfinite(detached).all():
            raise FloatingPointError(f"{arm}: invalid loss at batch {index}")
        size = batch[0].shape[0]
        totals += detached * size
        samples += size
        (values[0] / accumulation).backward()
        if index % accumulation == 0:
            torch.nn.utils.clip_grad_norm_(parameters, protocol["clip_grad"], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if updates == 1 or updates % 100 == 0:
                print(f"{arm}: {updates}/{protocol['updates']} updates", flush=True)
    if (samples, updates) != (protocol["samples"], protocol["updates"]):
        raise ValueError(f"{arm}: incomplete matched training epoch")
    if not all(bool(parameter.isfinite().all()) for parameter in parameters):
        raise FloatingPointError(f"{arm}: invalid final parameters")
    metrics = dict(zip(("train_loss", "train_intensity", "train_gradient"), (totals / samples).tolist()))
    return model.state_dict(), optimizer.state_dict(), dict(metrics, samples=samples, updates=updates)


def train_arm(state, pairs, protocol, arm, device):
    folder = MODEL_ROOT / arm
    path = folder / "epoch_001.pth"
    run_config = dict(protocol, arm=arm, gradient_weight=protocol["gradient_weights"][arm])
    if folder.exists():
        record = read_json(folder / "run_metadata.json")
        if record["protocol"] != run_config or record["checkpoint_sha256"] != sha256_file(path):
            raise ValueError(f"Preserve the existing run with different provenance: {folder}")
        print(f"{arm}: reusing completed checkpoint", flush=True)
        return record
    work = folder.with_name(f".{folder.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    model, optimizer, metrics = train_epoch(state, pairs, protocol, arm, device)
    saved = work / path.name
    torch.save(dict(model=model, optimizer=optimizer, variant="lwpd_e2", arm=arm, epoch=1,
                    args=dict(variant="lwpd_e2"), protocol=run_config), saved)
    record = dict(protocol=run_config, checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(saved),
                  metrics=metrics)
    write_json(work / "run_metadata.json", record)
    work.rename(folder)
    return record


def provenance(protocol):
    return {key: protocol[key] for key in ("split_manifest", "split_manifest_sha256",
                                            "parent_checkpoint", "parent_checkpoint_sha256")}


def register_training(records, protocol):
    entries = []
    for arm, record in records.items():
        folder = Path(record["checkpoint"]).parent
        source = (folder / "run_metadata.json").as_posix()
        identifier = f"{GROUP}-TRAIN-{arm}"
        entries.append(dict(id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=arm,
            split="train", offset=0, sample_count=protocol["samples"], task="training", status="training_complete",
            result_dir=folder.as_posix(), metadata_path=source, checkpoint=record["checkpoint"],
            checkpoint_sha256=record["checkpoint_sha256"], **provenance(protocol),
            metric_profile="training_loss", output_policy="float_loss", metrics=record["metrics"],
            metric_source=dict(type="json_paths", path=source,
                               paths={key: ["metrics", key] for key in record["metrics"]})))
    register_many(entries)


@torch.inference_mode()
def evaluation_row(model, pair, device):
    _, sar, ycc, (o, s) = source_pair(pair, device)
    optical = ycc[:, :, 0]
    fused = quantize(model(o, s))
    scores = evaluate(fused, optical, sar, DEFAULT_PROFILE)
    source = sourcewise_pairs(fused, optical, sar)
    source.update(PSNR_O=FusionEvaluator.PSNR(fused, optical, optical),
                  PSNR_S=FusionEvaluator.PSNR(fused, sar, sar))
    return scores, tuple(source[key] for key in PAIR_FIELDS), ()


def export_screening(work, val_ids):
    coverage = read_json(work / "excluded_scene_ids.json")
    common_counts = {key: len(val_ids) - len(ids) for key, ids in coverage.items()}
    comparisons = {}
    with (work / "paired_comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            contrast = comparisons.setdefault(f"{row['candidate']}_vs_{row['control']}", {})
            before = float(row["control_mean"]) if row["control_mean"] else None
            delta = float(row["candidate_minus_control"]) if row["candidate_minus_control"] else None
            contrast[row["metric"]] = dict(count=int(row["common_count"]), delta=delta,
                relative_pct=100 * delta / before if before is not None and before > 0 and delta is not None else None,
                ci95=[float(row["ci_low"]), float(row["ci_high"])] if row["ci_low"] else None)
    reference = {}
    for arm in SCALES:
        metrics = comparisons[f"{arm}_vs_{E2}"]
        reference[arm] = absolute_gates({k: v["delta"] for k, v in metrics.items()},
                                        {k: v["relative_pct"] for k, v in metrics.items()},
                                        common_counts["MS_SSIM"] > 0)
    write_json(work / "screening.json", dict(primary_control=CONTROL, comparisons=comparisons,
        original_e2_reference_screen=reference, common_counts=common_counts,
        thresholds=dict(structure=STRUCTURE, max_relative_retraction_pct=RETENTION, nabf_delta_max=0.)))


def validate(state, records, training, pairs, device):
    paths = {E2: CHECKPOINT.as_posix(), **{arm: info["checkpoint"] for arm, info in records.items()}}
    hashes = {E2: training["parent_checkpoint_sha256"],
              **{arm: info["checkpoint_sha256"] for arm, info in records.items()}}
    ids = [pair[0].stem for pair in pairs]
    source_names = ("test_OS.py", "run_dcfd_frozen.py", "run_dpca_sourcewise.py", "run_e2_aspr_pilot.py",
                    "rjrf_evaluation.py", "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")
    protocol = dict(checkpoints=paths, checkpoint_hashes=hashes, training=training, scene_ids=ids,
                    split="val", offset=VAL_OFFSET, metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
                    inference_precision="fp32", evaluator_sha256={name: sha256_file(Path(name)) for name in source_names})
    if OUTPUT.exists():
        if read_json(OUTPUT / "run_metadata.json") != protocol:
            raise ValueError(f"Preserve the existing evaluation with different provenance: {OUTPUT}")
    else:
        work = OUTPUT.with_name(f".{OUTPUT.name}-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        model = trainer.DirectFusionCDDFuse("lwpd_e2").to(device).eval()
        results = {}
        for arm, path in paths.items():
            saved = state if arm == E2 else torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"], strict=True)
            results[arm] = []
            (work / arm).mkdir()
            for index, pair in enumerate(pairs, 1):
                results[arm].append(evaluation_row(model, pair, device))
                if index == 1 or index % 25 == 0:
                    print(f"val200 {arm}: {index}/{len(pairs)}", flush=True)
        summaries = summarize(work, ids, results, CONTRASTS, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
        export_screening(work, ids)
        write_json(work / "registry_metrics.json", summaries)
        write_json(work / "run_metadata.json", protocol)
        work.rename(OUTPUT)
    source = (OUTPUT / "registry_metrics.json").as_posix()
    summaries = read_json(Path(source))
    group = f"{GROUP}-VAL200-OFFSET200"
    register_many([dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", method=arm,
        split="val", offset=VAL_OFFSET, sample_count=len(ids), task="fusion", status="development_validation",
        checkpoint=path, checkpoint_sha256=hashes[arm], split_manifest=training["split_manifest"],
        split_manifest_sha256=training["split_manifest_sha256"], result_dir=(OUTPUT / arm).as_posix(),
        metadata_path=(OUTPUT / "run_metadata.json").as_posix(), metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
        metrics=summaries[arm], metric_source=dict(type="json_paths", path=source,
                                                 paths={key: [arm, key] for key in summaries[arm]}))
        for arm, path in paths.items()])


def smoke(state, first_train, first_val, protocol, device):
    trainer.set_seed(SEED)
    model, groups = make_training_model(state, device)
    dataset = OpticalSARDataset([first_train], training=True, **protocol["dataset_config"])
    *images, scene = dataset[0]
    batch = [x.unsqueeze(0) for x in images]
    criterion = DirectFusionLosses().to(device)
    model.train()
    for arm, weight in protocol["gradient_weights"].items():
        model.zero_grad(set_to_none=True)
        total, intensity, gradient = fusion_loss(model, criterion, batch, device, weight)
        torch.testing.assert_close(total, intensity + weight * gradient)
        total.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], protocol["clip_grad"],
                                       error_if_nonfinite=True)
        print(f"smoke scene {scene} {arm}: lambda={weight:g}, loss={float(total.detach()):.6f}", flush=True)
    metrics, paired, _ = evaluation_row(model.eval(), first_val, device)
    print(f"smoke val {first_val[0].stem}: {len(metrics)} aggregate and {len(paired)} sourcewise scores", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="check loss/backward and one evaluation; no optimizer step")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    device = torch.device(args.device)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This matched pilot requires CUDA with BF16 support")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    state, protocol, train_pairs, val_pairs = inputs(device)
    if args.smoke:
        smoke(state, train_pairs[0], val_pairs[0], protocol, device)
        return
    records = {arm: train_arm(state, train_pairs, protocol, arm, device) for arm in SCALES}
    register_training(records, protocol)
    validate(state, records, protocol, val_pairs, device)
    print(f"Results: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
