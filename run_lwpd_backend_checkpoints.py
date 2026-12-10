"""Evaluate matched LWPD backend epochs and extend the original pilot training trajectory."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

from filelock import FileLock

import run_lwpd_fusion_backends as pilot
from run_e2_iccr_validation import cuda_device
from run_qxs_reference_test1000 import write_json
from train_direct_fusion import sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE


CHECKPOINT_EPOCHS = (2, 4, 8, 12)


def extend(arm, front, pairs, device, protocol, epoch):
    folder = pilot.MODELS / arm
    warmup = folder / f"epoch_{pilot.EPOCHS:03d}.pth"
    if not warmup.is_file():
        raise SystemExit(f"{arm} 仍需先完成原有 4 轮训练：{warmup}")
    target = folder / f"epoch_{epoch:03d}.pth"
    history = folder / f"history_epoch_{epoch:03d}.csv"
    metadata = folder / f"continuation_epoch_{epoch:03d}.json"
    tag = f"-EPOCH{epoch:03d}"
    original_writer = pilot.write_csv
    original_register = pilot.register_many_safely

    def write_history(path, fields, rows):
        if path != folder / "history.csv":
            raise ValueError(f"Unexpected training history path: {path}")
        original_writer(history, fields, rows)

    def register_extension(entries):
        write_json(metadata, dict(protocol=protocol, target_epoch=epoch, continuation_entry=Path(__file__).name,
                                  continuation_entry_sha256=sha256_file(Path(__file__)),
                                  pilot_checkpoint=warmup.as_posix(), pilot_checkpoint_sha256=sha256_file(warmup)))
        original_register([dict(entry, id=entry["id"] + tag, comparable_group=entry["comparable_group"] + tag,
                                raw_metrics=history.as_posix(), metadata_path=metadata.as_posix()) for entry in entries])

    with FileLock(str(pilot.MODELS / f".{arm}.lock"), timeout=0):
        later = any(path.stem > target.stem for path in folder.glob("epoch_???.pth"))
        if later and target.is_file() and history.is_file() and metadata.is_file():
            with patch.object(pilot, "EPOCHS", epoch):
                pilot.checkpoint(arm, protocol, device)
            print(f"{arm} 已完成第 {epoch} 轮。", flush=True)
            return
        with patch.multiple(pilot, EPOCHS=epoch, write_csv=write_history, register_many_safely=register_extension):
            pilot.train(arm, front, pairs, device, protocol)


def evaluate(models, pairs, device, protocol, metric_profile, epoch):
    if epoch == pilot.EPOCHS:
        pilot.evaluate(models, pairs, device, protocol, metric_profile)
        return
    original_register = pilot.register_many_safely
    tag = f"-EPOCH{epoch:03d}"

    def register_epoch(entries):
        original_register([dict(entry, id=entry["id"] + tag, comparable_group=entry["comparable_group"] + tag)
                           for entry in entries])

    output = pilot.OUTPUT / f"epoch_{epoch:03d}"
    sources = (*pilot.SOURCES, Path(__file__).name)
    with patch.multiple(pilot, EPOCHS=epoch, OUTPUT=output, SOURCES=sources, register_many_safely=register_epoch):
        pilot.evaluate(models, pairs, device, protocol, metric_profile)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "val"))
    parser.add_argument("--epoch", type=int, choices=CHECKPOINT_EPOCHS, required=True)
    parser.add_argument("--arm", choices=("all", *pilot.ARMS), default="all")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=(DEFAULT_PROFILE, "paper"), default=DEFAULT_PROFILE)
    args = parser.parse_args()
    if args.stage == "train" and args.epoch <= pilot.EPOCHS:
        parser.error("Use the original pilot entry point to train epochs 1–4")
    if args.stage == "val" and args.arm != "all":
        parser.error("Validation compares all backends at the same epoch")
    device = cuda_device(args.device)
    pairs = pilot.cohort()
    models, reference = pilot.load_reference(device)
    # Capture the original training identity before overriding its stopping epoch.
    protocol = pilot.training_protocol(reference)
    if args.stage == "train":
        for arm in pilot.ARMS if args.arm == "all" else (args.arm,):
            extend(arm, models["encoder"], pairs["train"], device, protocol, args.epoch)
    else:
        evaluate(models, pairs["val"], device, protocol, args.metric_profile, args.epoch)


if __name__ == "__main__":
    main()
