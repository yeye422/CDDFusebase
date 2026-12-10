"""Train original CDDFuse under the archived LWPD replacement's full-image AMP schedule."""

import argparse
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from cddfuse_lwpd_amp import FP32Losses, fp32_cc
import run_cddfuse_lwpd_full as full
from run_e2_iccr_validation import cuda_device
from run_qxs_reference_test1000 import DATA, MANIFEST
import train_OS
from utils.dataset_os import manifest_pairs, validate_manifest_splits


MODEL_ROOT = Path("models/cddfuse_control_train8000_fullimage_amp_v1")
GROUP = "QXS-CDDFUSE-CONTROL-TRAIN8000-FULLIMAGE-AMP-V1"
METHOD = "原版 CDDFuse（匹配 LWPD 替换版的 8,000 对整图训练）"
LWPD_TRAINING_ARGS = full.training_args


def control_args(*, dry_run=False, amp=True):
    if not amp:
        raise ValueError("This control matches the AMP-trained LWPD replacement")
    args = LWPD_TRAINING_ARGS(dry_run=dry_run, amp=True)
    args.variant = "old_baseline"
    args.output_dir = MODEL_ROOT
    return args


def smoke(pair, device):
    args = control_args()
    reference_args = LWPD_TRAINING_ARGS(amp=True)
    differences = {key for key, value in vars(args).items() if value != getattr(reference_args, key)}
    if differences != {"variant", "output_dir"}:
        raise ValueError(f"Unexpected protocol changes: {differences}")

    train_OS.seed_everything(args.seed)
    control = train_OS.build_models(device, args.variant)
    train_OS.seed_everything(args.seed)
    replacement = train_OS.build_models(device, reference_args.variant)
    for name in ("base_fuse", "detail_fuse", "decoder"):
        torch.testing.assert_close(control[name].state_dict(), replacement[name].state_dict(), atol=0, rtol=0)
    for name in ("patch_embed", "encoder_level1"):
        torch.testing.assert_close(getattr(control["encoder"], name).state_dict(),
                                   getattr(replacement["encoder"], name).state_dict(), atol=0, rtol=0)
    del control, replacement

    sample = full.FullImageDataset([pair], patch_size=args.patch_size, training=False)[0]
    loader = DataLoader([sample] * args.accumulation_steps, batch_size=args.batch_size)
    with patch.object(train_OS, "cc", fp32_cc):
        for phase in (1, 2):
            train_OS.seed_everything(args.seed)
            models = train_OS.build_models(device, args.variant)
            stats = full.full_image_epoch(models, FP32Losses().to(device), loader, device, phase, args,
                                          train_OS.make_optimizers(models, args),
                                          torch.amp.GradScaler("cuda", init_scale=1024.))
            if stats["optimizer_steps"] != 1 or not math.isfinite(stats["loss"]):
                raise RuntimeError(f"Control phase {phase} failed its single AMP accumulation window")
            print(f"Control phase {phase}: one update on a repeated 256x256 pair verified.", flush=True)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "smoke"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    args = parser.parse_args()
    device = cuda_device(args.device)
    splits, manifest = manifest_pairs(DATA, MANIFEST)
    validate_manifest_splits(manifest)
    if tuple(len(splits[split]) for split in ("train", "val", "test")) != (8000, 1000, 1000):
        raise ValueError("Expected the locked 8,000/1,000/1,000 split")
    # Validate the actual archived comparison run before choosing the matched recipe.
    full.checkpoint_info(amp=True)
    if args.stage == "smoke":
        smoke(splits["val"][0], device)
        return
    with patch.multiple(full, AMP_MODEL_ROOT=MODEL_ROOT, AMP_GROUP=GROUP, METHOD=METHOD,
                        training_args=control_args):
        full.train(amp=True)
        print(full.final_checkpoint(amp=True).resolve(), flush=True)


if __name__ == "__main__":
    main()
