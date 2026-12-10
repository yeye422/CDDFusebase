"""Matched QXS train1024/val64 screen of three complete backends on a frozen LWPD encoder."""

import argparse
import math
import os
from pathlib import Path, WindowsPath
from unittest.mock import patch

import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader

from cddfuse_lwpd_amp import FP32Losses
from cddfuse_lwpd_encoder import LWPD_REPLACEMENT_VARIANT
from e2_frozen_mechanism_inputs import cached_report, publish
from lwpd_fusion_backends import ARMS, FusionBackend, SOLVER_STEPS
import run_cddfuse_lwpd_ablation as pilot
import run_cddfuse_lwpd_full as full
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, METRICS, read_json, read_test_rows, write_json
from train_direct_fusion import sha256_file
import train_OS
from utils.dataset_os import manifest_pairs, validate_manifest_splits
from utils.Evaluator import PaperEvaluator
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


NAME = "lwpd_fusion_backends_v1"
MODELS = Path("models") / NAME
OUTPUT = Path("test_result") / NAME
METHODS = {
    "frozen_lwpd": "仅替换 LWPD，原版融合与解码",
    "plain": "普通联合融合后端",
    "joint": "多尺度加权联合求解后端",
    "joint_one_step": "联合后端同权重单步求解",
    "source": "分源证据联合成图后端",
    "source_no_common": "分源后端同权重关闭共有成图路径",
}
EPOCHS = 4
SOURCES = (Path(__file__).name, "lwpd_fusion_backends.py", "run_cddfuse_lwpd_full.py", "train_OS.py",
           "cddfuse_lwpd_encoder.py", "cddfuse_lwpd_amp.py", "lwpd.py", "net.py", "utils/loss.py",
           "utils/dataset_os.py", "run_dcfd_frozen.py", "run_e2_aspr_pilot.py", "utils/fusion_metrics.py",
           "utils/reference_metrics.py", "utils/Evaluator.py")


def load_reference(device):
    record = full.checkpoint_info(amp=True)
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
    models = train_OS.build_models(device, LWPD_REPLACEMENT_VARIANT)
    train_OS.load_model_weights(models, state)
    for model in models.values():
        model.eval().requires_grad_(False)
    return models, record


def cohort():
    pairs, manifest = manifest_pairs(DATA, pilot.MANIFEST)
    validate_manifest_splits(manifest)
    full_manifest = read_json(full.MANIFEST)
    if (manifest["source_manifest_sha256"] != sha256_file(full.MANIFEST)
            or tuple(len(pairs[split]) for split in ("train", "val", "test")) != (1024, 64, 0)
            or any(not set(manifest["splits"][split]).issubset(full_manifest["splits"][split]) for split in ("train", "val"))):
        raise ValueError("Unexpected QXS train1024/val64 pilot split")
    return pairs


def training_protocol(reference):
    args = full.training_args(amp=True)
    return dict(parent=reference, train_manifest=pilot.MANIFEST.as_posix(),
                train_manifest_sha256=sha256_file(pilot.MANIFEST), epochs=EPOCHS, seed=args.seed,
                patch_size=args.patch_size, batch_size=args.batch_size, accumulation_steps=args.accumulation_steps,
                learning_rate=args.lr, weight_decay=args.weight_decay, clip_grad=args.clip_grad,
                gradient_weight=args.stage2_gradient_weight, loss="max_intensity_plus_weighted_max_sobel",
                precision="amp_fp16_with_fp32_loss", source_sha256={name: sha256_file(Path(name)) for name in SOURCES})


def run_epoch(front, backend, loader, optimizer, scaler, device, args):
    def forward(models, losses, optical, sar, valid, phase, parsed):
        with torch.no_grad():
            encoded = front(optical, sar)
        pred = models["backend"](encoded, valid)
        loss, intensity, gradient = losses.fusion_old(optical, sar, pred, valid, parsed.stage2_gradient_weight)
        return loss, dict(intensity=intensity, gradient=gradient)

    with patch.object(train_OS, "active_names", return_value=["backend"]), patch.object(train_OS, "forward_loss", forward):
        return full.full_image_epoch({"backend": backend}, FP32Losses().to(device), loader, device, 2, args,
                                     {"backend": optimizer}, scaler)


def checkpoint(arm, protocol, device):
    folder = MODELS / arm
    path = folder / f"epoch_{EPOCHS:03d}.pth"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {arm} 第 {EPOCHS} 轮权重。先运行 train --arm {arm} --device cuda。")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["epoch"] != EPOCHS or state["arm"] != arm or state["protocol"] != protocol:
        raise ValueError(f"Unexpected final checkpoint: {path}")
    model = FusionBackend(arm).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), dict(checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path))


def train(arm, front, pairs, device, protocol):
    args = full.training_args(amp=True)
    folder = MODELS / arm
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "config.json"
    expected = dict(protocol, arm=arm, trainable_parameters=sum(p.numel() for p in FusionBackend(arm).parameters()))
    if config.exists():
        if read_json(config) != expected:
            raise ValueError(f"Saved training settings differ: {config}")
    else:
        write_json(config, expected)
    train_OS.seed_everything(args.seed)
    backend = FusionBackend(arm).to(device)
    optimizer = train_OS.make_optimizers({"backend": backend}, args)["backend"]
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.)
    completed = sorted(folder.glob("epoch_???.pth"))
    if len(completed) > EPOCHS or [path.name for path in completed] != [
        f"epoch_{epoch:03d}.pth" for epoch in range(1, len(completed) + 1)
    ]:
        raise ValueError(f"Expected contiguous completed epochs: {folder}")
    history = []
    if completed:
        state = torch.load(completed[-1], map_location="cpu", weights_only=True)
        if state["arm"] != arm or state["protocol"] != protocol or state["epoch"] != len(completed):
            raise ValueError(f"Checkpoint sequence or protocol mismatch: {folder}")
        backend.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
    data = full.FullImageDataset(pairs, patch_size=args.patch_size, training=True)
    for epoch in range(len(completed) + 1, EPOCHS + 1):
        seed = args.seed + epoch - 1
        train_OS.seed_everything(seed)
        loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, pin_memory=True,
                            generator=torch.Generator().manual_seed(seed))
        print(f"{arm} epoch {epoch}/{EPOCHS}", flush=True)
        stats = run_epoch(front, backend, loader, optimizer, scaler, device, args)
        if not math.isfinite(stats["loss"]) or stats["optimizer_steps"] == 0:
            raise FloatingPointError(f"Training did not complete finite updates: {arm} epoch {epoch}")
        history.append(dict(epoch=epoch, **stats))
        path = folder / f"epoch_{epoch:03d}.pth"
        temporary = path.with_suffix(".tmp")
        torch.save(dict(arm=arm, epoch=epoch, protocol=protocol, model=backend.state_dict(),
                        optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), history=history), temporary)
        temporary.replace(path)
    history_path = folder / "history.csv"
    write_csv(history_path, tuple(history[0]), (row.values() for row in history))
    _, record = checkpoint(arm, protocol, device)
    group = "QXS-LWPD-FUSION-BACKENDS-V1-TRAIN1024"
    register_many_safely([dict(
        id=f"{group}-{arm}", comparable_group=group, method=METHODS[arm], dataset="QXS-SAROPT", offset=0,
        task="training", status="training_complete", split="train", sample_count=len(data),
        split_manifest=protocol["train_manifest"], split_manifest_sha256=protocol["train_manifest_sha256"],
        result_dir=folder.as_posix(), metadata_path=config.as_posix(), raw_metrics=history_path.as_posix(),
        parent_checkpoint=protocol["parent"]["checkpoint"], parent_checkpoint_sha256=protocol["parent"]["checkpoint_sha256"],
        metric_profile="training_loss", output_policy="float_loss", metrics={}, **record,
    )])


@torch.inference_mode()
def evaluate_pair(pair, models, backends, device, evaluator):
    _, sar, ycc, (optical, radar) = source_pair(pair, device)
    bo, do, bs, ds = encoded = models["encoder"](optical, radar)
    valid = (radar > 0).float()
    original = models["decoder"](optical, models["base_fuse"](bo + bs), models["detail_fuse"](do + ds))[0]
    fused = {"frozen_lwpd": original, **{arm: model(encoded, valid) for arm, model in backends.items()}}
    fused["joint_one_step"] = backends["joint"](encoded, valid, solver_steps=1)
    fused["source_no_common"] = backends["source"](encoded, valid, use_common=False)
    return {arm: (tuple(evaluator.metric_vector(quantize(fused[arm]), ycc[..., 0], sar)), (), ()) for arm in METHODS}


def evaluate(models, pairs, device, protocol, metric_profile):
    backends, records = {}, {"frozen_lwpd": protocol["parent"]}
    for arm in ARMS:
        backends[arm], records[arm] = checkpoint(arm, protocol, device)
    records["joint_one_step"] = records["joint"]
    records["source_no_common"] = records["source"]
    ids = [pair[0].stem for pair in pairs]
    output = OUTPUT / f"val64_{metric_profile}"
    output.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(training_protocol=protocol, checkpoints=records, device=device_identity(device), split="val",
                split_manifest=pilot.MANIFEST.as_posix(), split_manifest_sha256=sha256_file(pilot.MANIFEST),
                scene_ids=ids, metric_profile=metric_profile, inference_precision="fp32_no_tf32",
                output_policy="clamp_then_uint8", solver_steps=SOLVER_STEPS, nominal_trainable_parameters={
                    arm: sum(p.numel() for p in backends[arm].parameters()) for arm in ARMS})
    if not cached_report(output, meta):
        work = pending(output)
        results = {arm: [] for arm in METHODS}
        for arm in METHODS:
            (work / arm).mkdir()
        evaluator = PaperEvaluator if metric_profile == "paper" else FusionEvaluator
        for pair in pairs:
            for arm, row in evaluate_pair(pair, models, backends, device, evaluator).items():
                results[arm].append(row)
        contrasts = [("frozen_lwpd", arm) for arm in ARMS] + [
            ("plain", "joint"), ("plain", "source"), ("joint_one_step", "joint"), ("source_no_common", "source"),
        ]
        summary = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=())
        write_json(work / "registry_metrics.json", summary)
        excluded = read_json(work / "excluded_scene_ids.json")
        stats = {arm: read_test_rows(work / arm / "metrics.csv", ids)[-2:] for arm in METHODS}
        write_csv(work / "comparison.csv", ("metric", "common_count", *(f"{arm}_{stat}" for arm in METHODS
                  for stat in ("mean", "std"))), (
            (name, len(ids) - len(excluded[name]), *(row[name] for arm in METHODS for row in stats[arm])) for name in METRICS
        ))
        publish(output, work, meta, SOURCES, ids)
    group = f"QXS-LWPD-FUSION-BACKENDS-V1-VAL64-{metric_profile}"
    summary_path = output / "registry_metrics.json"
    register_many_safely([dict(
        id=f"{group}-{arm}", comparable_group=group, method=METHODS[arm], task="fusion",
        status="development_validation", dataset="QXS-SAROPT", split="val", offset=0, sample_count=len(ids),
        selected_scene_ids=ids, split_manifest=meta["split_manifest"], split_manifest_sha256=meta["split_manifest_sha256"],
        checkpoint=records[arm]["checkpoint"], checkpoint_sha256=records[arm]["checkpoint_sha256"],
        parent_checkpoint=protocol["parent"]["checkpoint"], parent_checkpoint_sha256=protocol["parent"]["checkpoint_sha256"],
        result_dir=(output / arm).as_posix(), raw_metrics=(output / arm / "metrics.csv").as_posix(),
        metadata_path=(output / "run_metadata.json").as_posix(), metric_profile=metric_profile,
        output_policy=meta["output_policy"], metrics=metrics,
        metric_source=dict(type="json_paths", path=summary_path.as_posix(), paths={key: [arm, key] for key in metrics}),
    ) for arm, metrics in read_json(summary_path).items()])
    print((output / "comparison.csv").resolve(), flush=True)


def smoke(models, pair, device):
    args = full.training_args(amp=True)
    *sample, scene = full.FullImageDataset([pair], patch_size=args.patch_size, training=False)[0]
    # One optimizer update on a small crop, then one complete image per arm for scoring.
    crop = (*(tensor[..., :64, :64] for tensor in sample), scene)
    front = models["encoder"]
    counts, backends = {}, {}
    for arm in ARMS:
        train_OS.seed_everything(args.seed)
        backend = FusionBackend(arm).to(device)
        loader = DataLoader([crop] * args.accumulation_steps, batch_size=args.batch_size)
        stats = run_epoch(front, backend, loader, train_OS.make_optimizers({"backend": backend}, args)["backend"],
                          torch.amp.GradScaler("cuda", init_scale=1024.), device, args)
        if stats["optimizer_steps"] != 1 or not math.isfinite(stats["loss"]):
            raise RuntimeError(f"Smoke update failed for {arm}")
        counts[arm] = sum(p.numel() for p in backend.parameters())
        backends[arm] = backend.eval()
    if max(counts.values()) > 1.05 * min(counts.values()) or any(p.grad is not None for p in front.parameters()):
        raise ValueError("Backend capacity or frozen-front guard failed")
    rows = evaluate_pair(pair, models, backends, device, PaperEvaluator)
    if any(not np.isfinite(row[0]).all() for row in rows.values()):
        raise FloatingPointError("Non-finite paper smoke scores")
    print(f"Single scene {scene}: training, frozen front and 14-metric scoring verified; trainable weights {counts}")


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "val", "smoke"))
    parser.add_argument("--arm", choices=("all", *ARMS), default="all")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=(DEFAULT_PROFILE, "paper"), default=DEFAULT_PROFILE)
    args = parser.parse_args()
    if args.stage != "train" and args.arm != "all":
        parser.error("--arm selects training only")
    device = cuda_device(args.device)
    pairs = cohort()
    models, reference = load_reference(device)
    protocol = training_protocol(reference)
    if args.stage == "smoke":
        smoke(models, pairs["val"][0], device)
    elif args.stage == "train":
        MODELS.mkdir(parents=True, exist_ok=True)
        for arm in ARMS if args.arm == "all" else (args.arm,):
            with FileLock(str(MODELS / f".{arm}.lock"), timeout=0):
                train(arm, models["encoder"], pairs["train"], device, protocol)
    else:
        evaluate(models, pairs["val"], device, protocol, args.metric_profile)


if __name__ == "__main__":
    main()
