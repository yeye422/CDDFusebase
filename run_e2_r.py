"""Calibrate and test matched E2-R supervision on the unmodified E2."""

import argparse
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

import run_e2_gradient_weight_pilot as pilot
import run_e2_iccr_validation as validation
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.iccr_losses import EPS, SCALES, relation_loss


ARM = "E2-R"
CONTROL = "E2-G50"
GROUP = "QXS-E2-R-V1-SEED42"
MODEL = Path("models/e2_r_v1/seed42")
OUTPUT = Path("test_result/e2_r_v1/val200/offset200")
CALIBRATION_COUNT = 16
GRAD_EPS = 1e-8
LOSS_FIELDS = ("train_loss", "train_intensity", "train_gradient", "train_relation",
               "train_optical_relation", "train_sar_relation")


def parameters_of(groups):
    return tuple(parameter for group in groups for parameter in group["params"])


def tensors(batch, device):
    return tuple(x.to(device, non_blocking=True) for x in batch[:3])


def norm(tape):
    return float(torch.stack([g.detach().double().square().sum() for g in tape]).sum().sqrt())


def calibrate(model, parameters, criterion, pairs, protocol, device):
    dataset = pilot.OpticalSARDataset(pairs, training=False, augment=False, **protocol["dataset_config"])
    model.eval()
    rows = []
    for o, s, valid, scene in dataset:
        o, s, valid = tensors((o.unsqueeze(0), s.unsqueeze(0), valid.unsqueeze(0)), device)
        fused = model(o, s)
        _, _, gradient = criterion.fusion(o, s, fused, valid, protocol["gradient_weight"])
        relation, _, _ = relation_loss(fused, o, s, valid)
        g = norm(torch.autograd.grad(protocol["gradient_weight"] * gradient, parameters, retain_graph=True))
        r = norm(torch.autograd.grad(relation, parameters))
        if not np.isfinite([g, r]).all() or g <= GRAD_EPS or r <= GRAD_EPS:
            raise FloatingPointError(f"Degenerate calibration gradient at train scene {scene}: {g}, {r}")
        rows.append(dict(scene=scene, gradient_norm=g, relation_norm=r, ratio=g / (r + GRAD_EPS)))
    weight = .5 * float(np.median([row["ratio"] for row in rows]))
    return dict(lambda_r=weight, rows=rows)


def loss_values(model, criterion, batch, protocol, weight, device):
    o, s, valid = tensors(batch, device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        fused = model(o, s)
    baseline, intensity, gradient = criterion.fusion(o, s, fused, valid, protocol["gradient_weight"])
    relation, lo, ls = relation_loss(fused, o, s, valid)
    return baseline + weight * relation, intensity, gradient, relation, lo, ls


def train_epoch(model, groups, criterion, pairs, protocol, weight, device):
    pilot.trainer.set_seed(protocol["seed"])
    model.train()
    optimizer = torch.optim.AdamW(groups, weight_decay=protocol["weight_decay"])
    parameters = parameters_of(groups)
    dataset = pilot.OpticalSARDataset(pairs, training=True, **protocol["dataset_config"])
    loader = DataLoader(dataset, batch_size=protocol["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
    accumulation = protocol["accumulation_steps"]
    totals = np.zeros(len(LOSS_FIELDS), dtype=np.float64)
    updates = samples = 0
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(loader, 1):
        values = loss_values(model, criterion, batch, protocol, weight, device)
        detached = torch.stack([value.detach() for value in values]).cpu().numpy()
        if not np.isfinite(detached).all():
            raise FloatingPointError(f"Invalid E2-R loss at batch {index}")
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
                print(f"{ARM}: {updates}/{protocol['updates']} updates", flush=True)
    if (samples, updates) != (protocol["samples"], protocol["updates"]):
        raise ValueError("Incomplete matched training budget")
    if not all(bool(parameter.isfinite().all()) for parameter in parameters):
        raise FloatingPointError("Non-finite E2-R parameters")
    return optimizer, dict(zip(LOSS_FIELDS, (totals / samples).tolist()), samples=samples, updates=updates)


def train_or_reuse(state, pairs, protocol, device, smoke):
    checkpoint = MODEL / "epoch_001.pth"
    if not smoke and MODEL.exists():
        record = read_json(MODEL / "run_metadata.json")
        if record["protocol"] != protocol or record["checkpoint_sha256"] != sha256_file(checkpoint):
            raise ValueError(f"Existing checkpoint has different provenance: {MODEL}")
        return record
    pilot.trainer.set_seed(protocol["seed"])
    model, groups = pilot.make_training_model(state, device)
    criterion = DirectFusionLosses().to(device)
    selected = pairs[:1 if smoke else CALIBRATION_COUNT]
    report = calibrate(model, parameters_of(groups), criterion, selected, protocol, device)
    weight = report["lambda_r"]
    print(f"Calibration: {len(selected)} train scenes, lambda_r={weight:.6g}", flush=True)
    if smoke:
        sample = pilot.OpticalSARDataset(selected, training=True, **protocol["dataset_config"])[0]
        batch = tuple(x.unsqueeze(0) for x in sample[:3])
        model.train()
        losses = loss_values(model, criterion, batch, protocol, weight, device)
        losses[0].backward()
        torch.nn.utils.clip_grad_norm_(parameters_of(groups), protocol["clip_grad"], error_if_nonfinite=True)
        print(f"E2-R smoke: objective={float(losses[0].detach()):.6g}, relation={float(losses[3].detach()):.6g}")
        return None
    work = MODEL.with_name(f".{MODEL.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    write_json(work / "calibration.json", report)
    write_json(work / "protocol.json", protocol)
    optimizer, metrics = train_epoch(model, groups, criterion, pairs, protocol, weight, device)
    candidate = work / checkpoint.name
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), args={"variant": "lwpd_e2"},
                    variant="lwpd_e2", epoch=1, arm=ARM, protocol=protocol, lambda_r=weight), candidate)
    record = dict(protocol=protocol, calibration=report, checkpoint=checkpoint.as_posix(),
                  checkpoint_sha256=sha256_file(candidate), metrics=dict(metrics, lambda_r=weight))
    write_json(work / "run_metadata.json", record)
    work.rename(MODEL)
    return record


def register_training(record):
    protocol, metrics = record["protocol"], record["metrics"]
    metadata = (MODEL / "run_metadata.json").as_posix()
    register_many([dict(id=f"{GROUP}-TRAIN", comparable_group=f"{GROUP}-TRAIN", dataset="QXS-SAROPT", method=ARM,
        split="train", offset=0, sample_count=protocol["samples"], task="training", status="training_complete",
        result_dir=MODEL.as_posix(), metadata_path=metadata, checkpoint=record["checkpoint"],
        checkpoint_sha256=record["checkpoint_sha256"], **pilot.provenance(protocol),
        metric_profile="training_loss", output_policy="float_loss", metrics=metrics,
        metric_source=dict(type="json_paths", path=metadata, paths={k: ["metrics", k] for k in metrics}))])


def evaluate(record, pairs, protocol, checkpoints, archived, evidence, device):
    selected = {arm: archived[arm] for arm in (pilot.E2, "E2-FT", CONTROL, "E2-G20", "R6")}
    checkpoints = {arm: checkpoints[arm] for arm in selected}
    checkpoints[ARM] = {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
    meta = validation.evaluation_protocol(pairs, protocol["split_manifest_sha256"], checkpoints,
        pilot.VAL_OFFSET, archive=evidence, training=protocol, calibration=record["calibration"],
        inference_precision="fp32")

    def produce():
        model = validation.load_model(record["checkpoint"], device)
        rows = []
        for index, pair in enumerate(pairs, 1):
            rows.append(pilot.evaluation_row(model, pair, device))
            if index == 1 or index % 25 == 0:
                print(f"{ARM} val200: {index}/{len(pairs)}", flush=True)
        return dict(selected, **{ARM: rows})

    validation.publish(OUTPUT, f"{GROUP}-VAL200-OFFSET200", meta, produce)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    device = validation.cuda_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The matched training precision requires BF16 support")
    state, base, pairs, val_pairs = pilot.inputs(device)
    archived, checkpoints, evidence = validation.archive([p[0].stem for p in val_pairs], base["split_manifest_sha256"])
    old = read_json(Path(checkpoints[CONTROL]["checkpoint"]).with_name("run_metadata.json"))
    if old["protocol"] != dict(base, arm=CONTROL, gradient_weight=base["gradient_weights"][CONTROL]):
        raise ValueError("Training protocol no longer matches archived G50")
    protocol = dict(base, objective="intensity_plus_weighted_max_gradient_plus_relation",
        arm=ARM, gradient_weight=old["protocol"]["gradient_weight"], matched_control=checkpoints[CONTROL],
        relation=dict(scales=list(SCALES), epsilon=EPS, gradient_epsilon=GRAD_EPS, norm_fraction=.5,
                      calibration_scene_ids=[pair[0].stem for pair in pairs[:CALIBRATION_COUNT]],
                      calibration_crop="center_no_augmentation", calibration_precision="fp32",
                      sar_windows="both_windows_all_pixels_valid"),
        source_sha256={**base["source_sha256"], Path(__file__).name: sha256_file(Path(__file__)),
                       "utils/iccr_losses.py": sha256_file(Path("utils/iccr_losses.py"))},
        screening_thresholds=validation.GATES)
    record = train_or_reuse(state, pairs, protocol, device, args.smoke)
    if not args.smoke:
        register_training(record)
        evaluate(record, val_pairs, protocol, checkpoints, archived, evidence, device)


if __name__ == "__main__":
    main()
