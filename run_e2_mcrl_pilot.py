"""MCRL-V1 calibration, CUDA smoke, matched training and continuation."""

import argparse
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path
from statistics import median
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

import run_e2_gradient_weight_pilot as matched
from e2_mcrl_loss import MCRLLoss, joint_loss
from run_e2_aspr_pilot import write_csv
from run_e2_drpr_pilot import archived_controls, register_many_safely
from run_e2_iccr_validation import cuda_device
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.dataset_os import OpticalSARDataset, manifest_pairs


ARMS = {"E2-Rel": "E2-FT", "E2-BalRel": "E2-G50"}
MODEL_ROOT = Path("models/e2_mcrl_v1/seed42")
OUTPUT = Path("test_result/e2_mcrl_v1")
CALIBRATION = MODEL_ROOT / "calibration.json"
GROUP = "QXS-E2-MCRL-V1-SEED42"
CORE = ("base_fusion", "detail_fusion", "decoder")
LOSS_FIELDS = ("L_total", "L_I", "L_G", "L_regional", "L_global", "L_rel")
OBJECTIVES = ("I", "G", "rel")
BETAS = (.9, .999)
THRESHOLDS = dict(min_core_relation_norm=1e-10, max_lambda_r=1000.)
AUGMENT = "OpticalSARDataset(training=True): validity-aware crop, flips and quarter turns"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def provenance(protocol):
    return dict(matched_training=protocol, train_protocol_sha256=digest(protocol),
                source_sha256={name: sha256_file(Path(name)) for name in ("e2_mcrl_loss.py", Path(__file__).name)},
                augmentation=AUGMENT, adamw_betas=list(BETAS), continuation_seed="42 + epoch - 1",
                calibration_limits=THRESHOLDS)


def code_version():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def pending(path):
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    work = path.with_name(f".{path.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    return work


def verify_protocol(state, config):
    rates = dict(encoder_early=2e-6, encoder_tail=1e-5, decoder=2e-5,
                 base_fusion=5e-5, detail_fusion=5e-5, lwpd=5e-5)
    if (config["batch_size"], config["accumulation_steps"], config["updates"], config["samples"],
        config["dataset_config"]["patch_size"], config["dataset_config"]["min_valid_fraction"],
        config["clip_grad"], config["weight_decay"], config["learning_rates"]) != (
            2, 4, 1000, 8000, 256, .9, 1., 1e-4, rates):
        raise ValueError(f"Unexpected E2 matched training protocol: {config}")
    if any(tuple(group["betas"]) != BETAS for group in state["optimizer"]["param_groups"]):
        raise ValueError("Unexpected parent AdamW betas")
    if any(config["gradient_weights"][arm] != weight for arm, weight in (("E2-FT", 10), ("E2-G50", 5))):
        raise ValueError("Unexpected E2 gradient weights")


def loader(pairs, config):
    dataset = OpticalSARDataset(pairs, training=True, **config["dataset_config"])
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0, pin_memory=True)


def forward(model, batch, device, original, relation, gradient_weight, weight):
    optical, sar, valid = (image.to(device, non_blocking=True) for image in batch[:3])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        fused = model(optical, sar)
    base = original.fusion(optical, sar, fused, valid, gradient_weight)
    rel, regional, full = relation.components(fused, optical, sar, valid)
    return joint_loss(*base, rel, regional, full, weight), fused, valid


def checked(values, scene_ids):
    result = torch.stack([value.detach() for value in values]).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError(f"Non-finite loss for {list(scene_ids)}: {result.tolist()}")
    return result


def vectors(grads):
    return torch.cat([grad.detach().float().reshape(-1) for grad in grads])


def gradient_stats(gradients, weight):
    norms = {key: float(grad.norm()) for key, grad in gradients.items()}
    alignments = {}
    for left, right in (("rel", "I"), ("rel", "G"), ("I", "G")):
        denominator = norms[left] * norms[right]
        alignments[f"cos_{left}_{right}"] = float(gradients[left].dot(gradients[right])) / denominator if denominator else None
    ratios = dict(rel_over_I=weight * norms["rel"] / norms["I"] if norms["I"] else None,
                  G10_over_I=10 * norms["G"] / norms["I"] if norms["I"] else None,
                  G5_over_I=5 * norms["G"] / norms["I"] if norms["I"] else None)
    return norms, alignments, ratios


def calibrate(state, config, pairs, device, protocol):
    if CALIBRATION.exists() or (OUTPUT / "calibration/summary.json").exists():
        load_calibration(protocol)
        print(CALIBRATION)
        return
    matched.trainer.set_seed(matched.SEED)
    model, groups = matched.make_training_model(state, device)
    model.train()
    groups = {g["group_name"]: g["params"] for g in groups}
    parameters = tuple(p for name in CORE for p in groups[name])
    sizes = [sum(p.numel() for p in groups[name]) for name in CORE]
    original, relation = DirectFusionLosses().to(device), MCRLLoss().to(device)
    effective = []
    accum = config["accumulation_steps"]
    for index, batch in enumerate(loader(pairs[:32], config)):
        if index % accum == 0:
            gradients = {key: None for key in OBJECTIVES}
            outputs = {key: [] for key in OBJECTIVES}
            scene_ids, coverage, fingerprints = [], [], []
        losses, fused, valid = forward(model, batch, device, original, relation, 10., 0.)
        checked(losses, batch[3])
        scene_ids.extend(batch[3])
        coverage.extend(valid.mean(dim=(1, 2, 3)).tolist())
        fingerprints.append(hashlib.sha256(torch.stack(batch[:3]).numpy().tobytes()).hexdigest())
        for key, value in zip(OBJECTIVES, (losses[1], losses[2], losses[-1])):
            out, *params = torch.autograd.grad(value, (fused, *parameters), retain_graph=key != "rel")
            vector = vectors(params) / accum
            gradients[key] = vector if gradients[key] is None else gradients[key] + vector
            # Each microbatch output is a distinct coordinate block of the effective batch.
            outputs[key].append(vectors((out,)) / accum)
        if (index + 1) % accum == 0:
            locations = {"F": {key: torch.cat(vec) for key, vec in outputs.items()}, "core": gradients}
            for i, name in enumerate(CORE):
                locations[name] = {key: vec.split(sizes)[i] for key, vec in gradients.items()}
            stats = {name: gradient_stats(vec, 1.) for name, vec in locations.items()}
            effective.append((scene_ids, coverage, fingerprints, stats))
    if len(effective) != 4:
        raise ValueError("Expected four effective batches for calibration")
    core = [stats["core"][0] for _, _, _, stats in effective]
    if not all(math.isfinite(norm) for _, _, _, stats in effective for norms, _, _ in stats.values()
               for norm in norms.values()):
        raise FloatingPointError("Non-finite calibration gradient")
    ratios = [norms["I"] / (norms["rel"] + 1e-12) for norms in core]
    weight = median(ratios)
    accepted = (all(norms["rel"] > THRESHOLDS["min_core_relation_norm"] for norms in core)
                and math.isfinite(weight) and 0 < weight <= THRESHOLDS["max_lambda_r"])
    root = OUTPUT / "calibration"
    work = pending(root)
    norms_rows, alignment_rows = [], []
    for index, (ids, _, _, locations) in enumerate(effective, 1):
        for name, (norms, alignments, raw_ratios) in locations.items():
            rel_ratio = raw_ratios["rel_over_I"]
            norms_rows.append((index, name, *norms.values(), weight * rel_ratio if rel_ratio is not None else None,
                               raw_ratios["G10_over_I"], raw_ratios["G5_over_I"], " ".join(ids)))
            alignment_rows.append((index, name, *alignments.values()))
    write_csv(work / "gradient_norms.csv", ("batch", "location", "I", "G", "rel", "lambda_R_rel_over_I",
                                          "G10_over_I", "G5_over_I", "scene_ids"), norms_rows)
    write_csv(work / "gradient_alignment.csv", ("batch", "location", "cos_rel_I", "cos_rel_G", "cos_I_G"), alignment_rows)
    record = dict(protocol=protocol, protocol_sha256=digest(protocol), git_head=code_version(),
                  lambda_r=weight, accepted=accepted, ratios=ratios, seed=matched.SEED,
                  batches=[dict(scene_ids=ids, valid_fraction=coverage, microbatch_sha256=fingerprints)
                           for ids, coverage, fingerprints, _ in effective])
    write_json(work / "summary.json", record)
    work.rename(root)
    if not accepted:
        raise ValueError(f"Calibration requires review of coverage and gradients: {root / 'summary.json'}")
    publish_calibration(record)
    print(f"{CALIBRATION}: lambda_r={weight:.8g}", flush=True)


def publish_calibration(record):
    CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    temporary = CALIBRATION.with_name(f".calibration-{uuid4().hex}.json")
    write_json(temporary, record)
    temporary.rename(CALIBRATION)


def load_calibration(protocol):
    summary = read_json(OUTPUT / "calibration/summary.json")
    weight = summary["lambda_r"]
    if (summary["protocol"] != protocol or summary["protocol_sha256"] != digest(protocol) or
        not summary["accepted"] or not math.isfinite(weight) or not 0 < weight <= THRESHOLDS["max_lambda_r"]):
        raise ValueError("Missing acceptable calibration for this MCRL protocol")
    if not CALIBRATION.exists():
        publish_calibration(summary)
    if read_json(CALIBRATION) != summary:
        raise ValueError("Frozen calibration differs from its diagnostic record")
    return weight


def rng_state(device):
    kind, keys, position, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), position, has_gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device))


def restore_rng(saved, device):
    random.setstate(saved["python"])
    kind, keys, position, has_gauss, cached = saved["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(saved["torch"])
    torch.cuda.set_rng_state(saved["cuda"], device)


def epoch_folder(arm, epoch):
    folder = MODEL_ROOT / arm
    return folder if epoch == 1 else folder / f"round_{epoch:03d}"


def read_epoch(arm, epoch):
    folder = epoch_folder(arm, epoch)
    record = read_json(folder / "run_metadata.json")
    if (record["checkpoint"], record["epoch"], record["arm"], record["protocol_sha256"]) != (
            (folder / f"epoch_{epoch:03d}.pth").as_posix(), epoch, arm, digest(record["protocol"])):
        raise ValueError(f"Invalid MCRL checkpoint record: {folder}")
    matched.verified_checkpoint(Path(record["checkpoint"]), record["checkpoint_sha256"])
    if record["metrics"]["cumulative_updates"] != epoch * 1000:
        raise ValueError(f"Incorrect update count: {folder}")
    return record


def training_order(first, epoch, config):
    if epoch == 1:
        return first
    seed = matched.SEED + epoch - 1
    splits, _ = manifest_pairs(matched.DATA, matched.MANIFEST)
    order = torch.randperm(config["samples"], generator=torch.Generator().manual_seed(seed)).tolist()
    return [splits["train"][index] for index in order]


def radiometry(sum_, sumsq, saturated, count):
    mean = sum_ / count
    return dict(output_mean=mean, output_sd=math.sqrt(max(0., sumsq / count - mean**2)),
                output_saturation=saturated / count)


def training_loop(model, optimizer, pairs, config, arm, epoch, device, weight, smoke=False):
    original, relation = DirectFusionLosses().to(device), MCRLLoss().to(device)
    accum = config["accumulation_steps"]
    gradient_weight = config["gradient_weights"][ARMS.get(arm, arm)]
    parameters = tuple(p for group in optimizer.param_groups for p in group["params"])
    core = tuple(p for group in optimizer.param_groups if group["group_name"] in CORE for p in group["params"])
    initial = vectors(core)
    start_norm = float(initial.norm())
    totals = np.zeros(len(LOSS_FIELDS))
    window = np.zeros_like(totals)
    pixels, sum_, sumsq, saturated, window_steps = 0, 0., 0., 0, 0
    rows, smoke_rows, sample_ids = [], [], []
    torch.cuda.reset_peak_memory_stats(device)
    old_updates = (epoch - 1) * config["updates"]
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(loader(pairs, config), 1):
        if (index - 1) % accum == 0:
            update_ids, relation_grad, valid_coverage = [], None, []
        update_ids.extend(batch[3])
        sample_ids.extend(batch[3])
        losses, fused, valid = forward(model, batch, device, original, relation, gradient_weight, weight)
        values = checked(losses, batch[3])
        totals += values
        window += values
        window_steps += 1
        if smoke:
            grad = vectors(torch.autograd.grad(losses[-1], core, retain_graph=True)) / accum
            if not bool(grad.isfinite().all()):
                raise FloatingPointError(f"Non-finite relation gradient: {list(batch[3])}")
            relation_grad = grad if relation_grad is None else relation_grad + grad
            valid_coverage.extend(valid.mean(dim=(1, 2, 3)).tolist())
        (losses[0] / accum).backward()
        image = fused.detach().float()
        sum_ += float(image.sum())
        sumsq += float(image.square().sum())
        saturated += int(((image <= 0) | (image >= 1)).sum())
        pixels += image.numel()
        if index % accum:
            continue
        update = index // accum
        try:
            preclip = float(torch.nn.utils.clip_grad_norm_(parameters, config["clip_grad"], error_if_nonfinite=True))
        except RuntimeError as error:
            raise FloatingPointError(f"Invalid gradients for {arm} at {update}: {update_ids}") from error
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if smoke:
            if not all(bool(p.isfinite().all()) for p in parameters):
                raise FloatingPointError(f"Invalid parameters for {arm} at {update}: {update_ids}")
            relation_norm = float(relation_grad.norm())
            saturation = saturated / pixels
            row = dict(update=update, scene_ids=update_ids, min_valid_fraction=min(valid_coverage),
                       relation_grad_norm=relation_norm, preclip_norm=preclip, saturation=saturation)
            smoke_rows.append(row)
            if not math.isfinite(relation_norm) or (max(valid_coverage) >= .9 and relation_norm == 0) or saturation >= .95:
                raise FloatingPointError(f"Smoke diagnostics failed for {arm}: {row}")
        if smoke or update == 1 or update % 100 == 0:
            row = dict(update=old_updates + update, **dict(zip(LOSS_FIELDS, window / window_steps)),
                       preclip_norm=preclip, core_relative_change=float((vectors(core) - initial).norm()) / start_norm,
                       **radiometry(sum_, sumsq, saturated, pixels),
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(f"Non-finite diagnostics for {arm}: {row}")
            rows.append(row)
            print(f"{arm}: {json.dumps(row)}", flush=True)
            window.fill(0)
            pixels, sum_, sumsq, saturated, window_steps = 0, 0., 0., 0, 0
    updates = 10 if smoke else config["updates"]
    if len(sample_ids) != updates * config["batch_size"] * accum or set(
        int(item["step"].item()) for item in optimizer.state.values()) != {old_updates + updates}:
        raise ValueError(f"Incomplete training for {arm}")
    if sample_ids != [pair[0].stem for pair in pairs] or not all(bool(p.isfinite().all()) for p in parameters):
        raise ValueError(f"Invalid output state or sample order for {arm}")
    metrics = dict(zip(LOSS_FIELDS, totals / (updates * accum)), samples=len(sample_ids),
                   updates=updates, cumulative_updates=old_updates + updates)
    return metrics, rows, smoke_rows, sample_ids


def register_epoch(record):
    arm, epoch = record["arm"], record["epoch"]
    identifier = f"{GROUP}-TRAIN-E{epoch:03d}-{arm}"
    folder = epoch_folder(arm, epoch)
    metadata = (folder / "run_metadata.json").as_posix()
    parent = record["protocol"]["resume_checkpoint"]
    config = record["protocol"]["base"]["matched_training"]
    register_many_safely([dict(id=identifier, comparable_group=identifier, dataset="QXS-SAROPT", method=arm,
        split="train", offset=0, sample_count=record["metrics"]["samples"], task="training", status="training_complete",
        result_dir=folder.as_posix(), metadata_path=metadata, checkpoint=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"], parent_checkpoint=parent["checkpoint"],
        parent_checkpoint_sha256=parent["checkpoint_sha256"], split_manifest=config["split_manifest"],
        split_manifest_sha256=config["split_manifest_sha256"], metric_profile="training_loss",
        output_policy="float_loss", metrics=record["metrics"], metric_source=dict(type="json_paths", path=metadata,
            paths={key: ["metrics", key] for key in record["metrics"]}))])


def train(state, config, first, device, protocol, arm, epoch, controls, smoke=False):
    weight = load_calibration(protocol) if arm in ARMS else 0.
    seed = matched.SEED + epoch - 1
    pairs = training_order(first, epoch, config)
    previous = None
    if epoch > 1:
        previous = controls[arm] if epoch == 2 and arm in controls else read_epoch(arm, epoch - 1)
        if "protocol" in previous and previous["protocol"]["base"] != protocol:
            raise ValueError("Continuation protocol or source code differs from the previous round")
    parent = ({key: previous[key] for key in ("checkpoint", "checkpoint_sha256")} if previous else
              dict(checkpoint=config["parent_checkpoint"], checkpoint_sha256=config["parent_checkpoint_sha256"]))
    run = dict(base=protocol, arm=arm, epoch=epoch, seed=seed, lambda_r=weight,
               calibration_sha256=sha256_file(CALIBRATION) if arm in ARMS else None, resume_checkpoint=parent,
               train_order_sha256=hashlib.sha256("\n".join(pair[0].stem for pair in pairs).encode()).hexdigest())
    gradient_weight = config["gradient_weights"][ARMS.get(arm, arm)]
    run.update(gradient_weight=gradient_weight)
    folder = epoch_folder(arm, epoch)
    if not smoke and folder.exists():
        record = read_epoch(arm, epoch)
        if record["protocol"] != run:
            raise FileExistsError(f"Existing training has a different protocol: {folder}")
        register_epoch(record)
        return
    matched.trainer.set_seed(matched.SEED)
    model, groups = matched.make_training_model(state, device)
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"], betas=BETAS)
    model.train()
    if previous:
        saved = torch.load(previous["checkpoint"], map_location="cpu", weights_only=True)
        if [g["group_name"] for g in groups] != [g["group_name"] for g in saved["optimizer"]["param_groups"]]:
            raise ValueError("Optimizer parameter groups changed")
        if "protocol" in previous and (saved["protocol"] != previous["protocol"] or
                previous["protocol"]["calibration_sha256"] != run["calibration_sha256"]):
            raise ValueError("Checkpoint protocol or calibration changed during continuation")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if "rng" in saved:
            restore_rng(saved["rng"], device)
        # Pair both arms' augmentation at each new epoch, including historical epoch-one controls.
        random.seed(seed)
    if smoke:
        pairs = pairs[:80]
    metrics, rows, diagnostics, sample_ids = training_loop(model, optimizer, pairs, config, arm, epoch,
                                                             device, weight, smoke=smoke)
    if smoke:
        norms = [row["relation_grad_norm"] for row in diagnostics]
        return dict(protocol=run, metrics=metrics, updates=rows, diagnostics=diagnostics,
                    relation_grad_norm=dict(min=min(norms), median=median(norms), max=max(norms)))
    work = pending(folder)
    checkpoint = work / f"epoch_{epoch:03d}.pth"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(device),
                    variant="lwpd_e2", arm=arm, epoch=epoch, args=dict(variant="lwpd_e2"), protocol=run), checkpoint)
    record = dict(checkpoint=(folder / checkpoint.name).as_posix(), checkpoint_sha256=sha256_file(checkpoint),
                  protocol=run, protocol_sha256=digest(run), git_head=code_version(), metrics=metrics,
                  epoch=epoch, arm=arm, sample_ids=sample_ids)
    write_csv(work / "updates.csv", tuple(rows[0]), (row.values() for row in rows))
    write_json(work / "run_metadata.json", record)
    work.rename(folder)
    register_epoch(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "smoke", "train", "val200", "resume", "val1000"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--arm", choices=(*ARMS, *ARMS.values(), "all"), default="all")
    parser.add_argument("--epoch", type=int, choices=range(1, 5))
    args = parser.parse_args()
    if args.stage == "train" and (args.arm not in ARMS or args.epoch not in (None, 1)):
        parser.error("train requires one candidate and epoch 1")
    if args.stage == "resume" and (args.arm == "all" or args.epoch not in (2, 3, 4)):
        parser.error("resume requires one arm and --epoch 2, 3 or 4")
    if args.stage in ("val200", "val1000") and args.arm not in (*ARMS, "all"):
        parser.error("validation requires a candidate arm or all")
    if args.stage in ("calibrate", "smoke") and (args.arm != "all" or args.epoch is not None):
        parser.error("calibration and smoke use the frozen first-round configuration")
    device = cuda_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The matched training protocol requires CUDA BF16 support")
    state, config, pairs, _ = matched.inputs(device)
    verify_protocol(state, config)
    protocol = provenance(config)
    if args.stage == "calibrate":
        calibrate(state, config, pairs, device, protocol)
        return
    controls = archived_controls(config)
    if args.stage == "smoke":
        root = OUTPUT / "smoke"
        if root.exists():
            existing = read_json(root / "run_metadata.json")
            load_calibration(protocol)
            if existing["protocol"] != protocol or existing["calibration_sha256"] != sha256_file(CALIBRATION):
                raise FileExistsError(f"Smoke output has a different protocol: {root}")
            return
        work = pending(root)
        results = {}
        try:
            for arm in ARMS:
                results[arm] = train(state, config, pairs, device, protocol, arm, 1, controls, smoke=True)
        except Exception as error:
            write_json(work / "failure.json", dict(arm=arm, error=str(error), completed=results, protocol=protocol))
            raise
        write_json(work / "run_metadata.json", dict(protocol=protocol, protocol_sha256=digest(protocol),
                   git_head=code_version(), calibration_sha256=sha256_file(CALIBRATION), arms=results))
        work.rename(root)
    elif args.stage in ("train", "resume"):
        train(state, config, pairs, device, protocol, args.arm, args.epoch or 1, controls)
    else:
        import e2_mcrl_evaluation

        e2_mcrl_evaluation.validate(args.stage, args.arm, args.epoch or 1, config, controls, device)


if __name__ == "__main__":
    main()
