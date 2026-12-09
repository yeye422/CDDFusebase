"""Train the LWPD-only CDDFuse replacement on intact QXS images and test it on test1000."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import copy
import math
import os
from pathlib import Path, WindowsPath
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

import build_five_method_test1000_comparison as five_methods
from cddfuse_lwpd_amp import FP32Losses, fp32_cc
from e2_frozen_mechanism_inputs import cached_report, publish
import run_cddfuse_lwpd_ablation as pilot
from run_cddfuse_lwpd_test1000 import SOURCES as TEST_SOURCES, evaluate
from run_dcfd_frozen import device_identity
from run_e2_aspr_pilot import summarize
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_weight_pilot import PAIR_FIELDS
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
import train_OS
from train_OS import run_epoch as original_epoch
from utils.dataset_os import manifest_pairs, validate_manifest_splits
from utils.fusion_metrics import DEFAULT_PROFILE


NAME = "cddfuse_lwpd_replacement_train8000_fullimage_v1"
AMP_NAME = "cddfuse_lwpd_replacement_train8000_fullimage_amp_v1"
MODEL_ROOT = Path("models") / NAME
AMP_MODEL_ROOT = Path("models") / AMP_NAME
RUN_NAME = "seed42"
OUTPUT = Path("test_result") / NAME / "test1000"
AMP_OUTPUT = Path("test_result") / AMP_NAME / "test1000"
GROUP = "QXS-CDDFUSE-LWPD-REPLACEMENT-TRAIN8000-FULLIMAGE-V1"
AMP_GROUP = "QXS-CDDFUSE-LWPD-REPLACEMENT-TRAIN8000-FULLIMAGE-AMP-V1"
METHOD = "CDDFuse with LWPD-E2 decomposition only (train8000 full images)"
IMAGE_SIZE = 256
ACCUMULATION = pilot.TRAIN["batch_size"]


class FullImageDataset(train_OS.OpticalSARDataset):
    def _choose_crop(self, mask):
        if mask.shape != (IMAGE_SIZE, IMAGE_SIZE) or self.patch_size != IMAGE_SIZE:
            raise ValueError(f"Expected an intact {IMAGE_SIZE}x{IMAGE_SIZE} QXS pair, got {mask.shape}")
        # The parent slice from (0, 0) now covers the entire source image.
        return 0, 0


def training_argv(*, amp=False):
    args = pilot.argv("lwpd")
    root = AMP_MODEL_ROOT if amp else MODEL_ROOT
    for flag, value in (("--split-manifest", MANIFEST), ("--output-dir", root), ("--run-name", RUN_NAME),
                        ("--patch-size", IMAGE_SIZE), ("--batch-size", 1)):
        args[args.index(flag) + 1] = str(value)
    if amp:
        args.append("--amp")
    return args


def training_args(*, dry_run=False, amp=False):
    with patch.object(sys, "argv", training_argv(amp=amp) + (["--dry-run"] if dry_run else [])):
        args = train_OS.parse_args()
    args.full_image = True
    args.accumulation_steps = ACCUMULATION
    return args


def full_image_epoch(models, losses, loader, device, phase, args, optimizers=None, scaler=None):
    if optimizers is None:
        evaluation = copy(args)
        evaluation.amp = False
        return original_epoch(models, losses, loader, device, phase, evaluation)
    if loader.batch_size != 1:
        raise ValueError("This full-image schedule expects one pair per forward pass")
    if args.amp and (scaler is None or not scaler.is_enabled()):
        raise ValueError("FP16 training requires an enabled gradient scaler")
    active = train_OS.active_names(models, phase)
    if not active:
        raise RuntimeError(f"No trainable modules are active in phase {phase}")
    train_OS.set_train_mode(models, True, active)
    total_batches = min(len(loader), args.max_train_batches or len(loader))
    accumulation = args.accumulation_steps
    totals, components, steps = [], defaultdict(list), 0
    skipped = 0
    start = perf_counter()
    for batch, (optical, sar, mask, _) in enumerate(loader):
        start_of_window = batch // accumulation * accumulation
        end_of_window = min(start_of_window + accumulation, total_batches)
        if batch == start_of_window:
            finite_window = True
            for name in active:
                optimizers[name].zero_grad(set_to_none=True)
        optical, sar, mask = (tensor.to(device, non_blocking=True) for tensor in (optical, sar, mask))
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
            loss, parts = train_OS.forward_loss(models, losses, optical, sar, mask, phase, args)
        loss_value = float(loss.detach())
        finite_window &= math.isfinite(loss_value)
        averaged = loss / (end_of_window - start_of_window)
        (scaler.scale(averaged) if args.amp else averaged).backward()
        if batch + 1 == end_of_window:
            if args.amp:
                for name in active:
                    scaler.unscale_(optimizers[name])
                norms = [torch.nn.utils.clip_grad_norm_(models[name].parameters(), args.clip_grad) for name in active]
                if finite_window and bool(torch.stack(norms).isfinite().all()):
                    for name in active:
                        scaler.step(optimizers[name])
                    steps += 1
                else:
                    skipped += 1
                scaler.update()
            else:
                for name in active:
                    train_OS.clip_model_gradients(name, models[name], args)
                    optimizers[name].step()
                steps += 1
        totals.append(loss_value)
        for key, value in parts.items():
            components[key].append(float(value.detach()))
        if batch == 0 or (batch + 1) % args.print_every == 0:
            print(f"  batch {batch + 1}/{total_batches} loss={np.mean(totals[-args.print_every:]):.6f} "
                  f"elapsed={perf_counter() - start:.1f}s", flush=True)
        if batch + 1 == total_batches:
            break
    if skipped:
        print(f"  FP16 skipped {skipped} accumulation windows; successful updates={steps}", flush=True)
    return dict(loss=float(np.mean(totals)), optimizer_steps=steps,
                **{key: float(np.mean(values)) for key, values in components.items()})


def final_checkpoint(*, amp=False):
    root = AMP_MODEL_ROOT if amp else MODEL_ROOT
    return root / RUN_NAME / f"epoch_{pilot.TRAIN['epochs']:03d}.pth"


def checkpoint_info(*, amp=False):
    path = final_checkpoint(amp=amp)
    if not path.is_file():
        raise SystemExit(f"缺少第 16 轮权重 {path}\n请先运行对应精度的 train 阶段。")
    config_path = path.parent / "config.json"
    config = read_json(config_path)
    expected = vars(training_args(amp=amp))
    for field in ("data_root", "split_manifest", "output_dir"):
        expected[field] = expected[field].resolve()

    def agrees(actual):
        for key, value in expected.items():
            saved = actual.get(key)
            if isinstance(value, Path) and saved is not None:
                saved = Path(saved).resolve()
            if saved != value:
                return False
        return True

    if (not agrees(config) or config["split_manifest_sha256"] != sha256_file(MANIFEST)
            or config["init_checkpoint_sha256"] is not None
            or (config["train_pairs"], config["val_pairs"], config["held_out_test_pairs"], config["device"]) != (8000, 1000, 1000, "cuda")):
        raise ValueError(f"Training metadata differs from the train8000 protocol: {config_path}")
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(path, map_location="cpu", weights_only=True)
    if state["epoch"] + 1 != pilot.TRAIN["epochs"] or not agrees(state["args"]):
        raise ValueError(f"Unexpected final checkpoint: {path}")
    return dict(checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path),
                config=config_path.as_posix(), config_sha256=sha256_file(config_path))


def base_entry(record, *, amp=False):
    method = f"{METHOD}, AMP FP16" if amp else METHOD
    return dict(dataset="QXS-SAROPT", method=method, offset=0, split_manifest=MANIFEST.as_posix(),
                split_manifest_sha256=sha256_file(MANIFEST), checkpoint=record["checkpoint"],
                checkpoint_sha256=record["checkpoint_sha256"])


def run_trainer(*, dry_run=False, amp=False):
    args = training_args(dry_run=dry_run, amp=amp)
    with ExitStack() as stack:
        stack.enter_context(patch.object(train_OS, "parse_args", return_value=args))
        stack.enter_context(patch.object(train_OS, "OpticalSARDataset", FullImageDataset))
        stack.enter_context(patch.object(train_OS, "run_epoch", full_image_epoch))
        if amp:
            stack.enter_context(patch.object(train_OS, "OpticalSARLosses", FP32Losses))
            stack.enter_context(patch.object(train_OS, "cc", fp32_cc))
        train_OS.main()


def train(*, amp=False):
    path = final_checkpoint(amp=amp)
    if not path.is_file():
        run_trainer(amp=amp)
    record = checkpoint_info(amp=amp)
    folder = path.parent
    group = AMP_GROUP if amp else GROUP
    register_many_safely([dict(base_entry(record, amp=amp), id=f"{group}-TRAIN", comparable_group=f"{group}-TRAIN",
                               task="training", status="training_complete", split="train", sample_count=8000,
                               metadata_path=record["config"], result_dir=folder.as_posix(),
                               raw_metrics=(folder / "history.csv").as_posix(), metrics={})])


def test1000(pairs, device, *, amp=False):
    record = checkpoint_info(amp=amp)
    output, group = (AMP_OUTPUT, AMP_GROUP) if amp else (OUTPUT, GROUP)
    ids = [pair[0].stem for pair in pairs]
    protocol = dict(**record, split="test", split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
                    metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8", inference_precision="fp32_no_tf32",
                    training_pairs=8000, training_geometry="full_image_256", training_batch_size=1,
                    accumulation_steps=ACCUMULATION, device=device_identity(device))
    if amp:
        protocol["training_precision"] = "amp_fp16_fp32_losses"
    if not cached_report(output, protocol):
        work = pending(output)
        rows = evaluate(record, pairs, device, work / "lwpd")
        summary = summarize(work, ids, {"lwpd": rows}, [], diagnostic_fields=(), source_metrics=PAIR_FIELDS)
        write_json(work / "registry_metrics.json", summary)
        publish(output, work, protocol, (Path(__file__).name, "cddfuse_lwpd_amp.py", *TEST_SOURCES), ids)
    summary_path = output / "registry_metrics.json"
    metrics = read_json(summary_path)["lwpd"]
    register_many_safely([dict(
        base_entry(record, amp=amp), id=f"{group}-TEST1000", comparable_group=f"{group}-TEST1000", task="fusion", split="test",
        status="reference_candidate_test", sample_count=len(ids), selected_scene_ids=ids, metric_profile=DEFAULT_PROFILE,
        output_policy=protocol["output_policy"], metadata_path=(output / "run_metadata.json").as_posix(),
        result_dir=(output / "lwpd").as_posix(), raw_metrics=(output / "lwpd" / "metrics.csv").as_posix(), metrics=metrics,
        metric_source=dict(type="json_paths", path=summary_path.as_posix(), paths={key: ["lwpd", key] for key in metrics}),
    )])
    five_methods.main()
    print(output, flush=True)


def amp_smoke(sample, device):
    args = training_args(amp=True)
    loader = DataLoader([sample] * ACCUMULATION, batch_size=1)
    with patch.object(train_OS, "cc", fp32_cc):
        for phase in (1, 2):
            train_OS.seed_everything(args.seed)
            models = train_OS.build_models(device, args.variant)
            training = full_image_epoch(models, FP32Losses().to(device), loader, device, phase, args,
                                        train_OS.make_optimizers(models, args),
                                        torch.amp.GradScaler("cuda", init_scale=1024.))
            if training["optimizer_steps"] != 1 or not math.isfinite(training["loss"]):
                raise RuntimeError(f"Phase {phase} failed its single AMP accumulation window")
            print(f"Phase {phase}: verified one update on a repeated full-image pair.", flush=True)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "test1000", "smoke"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--amp", action="store_true", help="Use the separate AMP FP16 training run and its checkpoints")
    args = parser.parse_args()
    device = cuda_device(args.device)
    splits, manifest = manifest_pairs(DATA, MANIFEST)
    validate_manifest_splits(manifest)
    if tuple(len(splits[key]) for key in ("train", "val", "test")) != (8000, 1000, 1000):
        raise ValueError("Expected the locked 8,000/1,000/1,000 QXS split")
    if args.stage == "train":
        train(amp=args.amp)
    elif args.stage == "test1000":
        test1000(splits["test"], device, amp=args.amp)
    elif args.amp:
        amp_smoke(FullImageDataset(splits["val"][:1], patch_size=IMAGE_SIZE, training=False)[0], device)
    else:
        for key in ("train", "val"):
            dataset = FullImageDataset(splits[key][:1], patch_size=IMAGE_SIZE, training=key == "train")
            optical, sar, mask, scene = dataset[0]
            if any(tensor.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE) for tensor in (optical, sar, mask)):
                raise ValueError(f"Unexpected image size for the {key} smoke scene {scene}")
        with patch.dict(pilot.TRAIN, patch_size=IMAGE_SIZE, batch_size=1):
            pilot.smoke(splits["val"][0], device)


if __name__ == "__main__":
    main()
