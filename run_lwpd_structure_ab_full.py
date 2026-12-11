"""Staged frozen E2 structure probes on all 8,000 training scenes."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
GROUPS = {"p0": ("bg-a1", "bg-a2"), "p1": ("bg-dir", "bg-joint")}
BASE = Path("test_result/lwpd_e2_information_attribution_v1/train8000_val64_20261212/run_metadata.json")
FIELDS = ("FMI", "Qabf", "Nabf", "VIF")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reject_pending(output):
    pending = sorted(output.parent.glob(f".{output.name}-pending-*"))
    if pending:
        raise RuntimeError(f"Unpublished work already exists for {output}: {pending[0]}")


def paths(stage, epochs, seed):
    tag = f"full8000_e{epochs:03d}_seed{seed}_v1"
    models = Path("models/lwpd_structure_ab_full_v1") / tag
    result = Path("test_result/lwpd_structure_ab_full_v1") / f"{tag}_{stage}_val64"
    return tag, models, result


def train_command(arm, folder, epochs, seed):
    return [sys.executable, "-B", "-u", "run_lwpd_e3a.py", "train", "--device", "cuda",
            "--arm", arm, "--train-set", "full8000", "--epochs", str(epochs), "--seed", str(seed),
            "--output-dir", folder.as_posix()]


def eval_command(result, checkpoints, seed):
    command = [sys.executable, "-B", "-u", "run_lwpd_e3a.py", "eval", "--device", "cuda",
               "--metric-profile", "paper", "--seed", str(seed), "--output-dir", result.as_posix()]
    for path in checkpoints:
        command.extend(("--checkpoint", path.as_posix()))
    return command


def verify_training(folder, arm, expected, baseline, epochs, seed):
    log = read_json(folder / "run_metadata.json")
    if (log["arm"], log["train_set"], log["train_pairs"], log["completed_epochs"], log["seed"],
        log["training_manifest_sha256"], log["parent"], log["last_complete_checkpoint"]) != (
        arm, "full8000", 8000, epochs, seed, baseline["training_manifest_sha256"],
        baseline["checkpoints"]["lwpd"], expected.name
    ):
        raise ValueError(f"Existing training metadata does not match the frozen probe protocol: {folder}")
    if (log["checkpoint"] != expected.name or sha256(expected) != log["checkpoint_sha256"]
        or sha256(folder / "train_manifest.json") != log["training_list_sha256"]):
        raise ValueError(f"Completed checkpoint or training list differs from metadata: {folder}")
    with (folder / "history.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != epochs or any(
        (row["epoch_complete"], row["samples_seen"]) != ("1", "8000")
        or int(row["successful_updates"]) + int(row["skipped_updates"]) != 1000
        for row in rows
    ):
        raise ValueError(f"Expected 8,000 scenes and 1,000 accumulation windows in each epoch: {folder}")
    skipped = sum(int(row["skipped_updates"]) for row in rows)
    if skipped:
        print(f"{arm}: AMP skipped {skipped} of {epochs*1000} scheduled updates; see history.csv.", flush=True)
    return {k: log[k] for k in ("source_sha256", "training_list_sha256", "loss", "lr",
                                "gradient_clip", "accumulation_steps", "dtype", "shuffle_seed")}


def verify_eval(folder, checkpoints, names, baseline):
    meta = read_json(folder / "run_metadata.json")
    if (meta["scene_ids"], meta["split_manifest_sha256"], meta["metric_profile"],
        meta["output_policy"], meta["parent"]) != (
        baseline["scene_ids"], baseline["split_manifest_sha256"], "paper",
        "saved_rgb_uint8_then_y", baseline["checkpoints"]["lwpd"]
    ):
        raise ValueError(f"Validation protocol mismatch: {folder}")
    if set(meta["cases"]) != {f"{name}_learned" for name in names}:
        raise ValueError(f"Validation arms mismatch: {folder}")
    for name, checkpoint in zip(names, checkpoints):
        row = meta["cases"][f"{name}_learned"]
        if Path(row["checkpoint"]) != checkpoint or row["checkpoint_sha256"] != sha256(checkpoint):
            raise ValueError(f"Validation checkpoint mismatch: {checkpoint}")
    with (folder / "paired_comparison.csv").open(newline="", encoding="utf-8-sig") as handle:
        pairs = list(csv.DictReader(handle))
    before, after = (f"{arm}_learned" for arm in names)
    core = [r for r in pairs if (r["control"], r["candidate"]) == (before, after) and r["metric"] in FIELDS]
    if set(r["metric"] for r in core) != set(FIELDS) or any(r["common_count"] != "64" for r in core):
        raise ValueError(f"Missing core paired contrast on the 64-scene cohort: {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=GROUPS, help="p0: optical vs SAR Base; p1: Direction vs Joint")
    parser.add_argument("--plan", action="store_true", help="Print commands without starting training")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    os.chdir(HERE)
    names = GROUPS[args.stage]
    tag, root, result = paths(args.stage, args.epochs, args.seed)
    folders = [root / f"{arm}_{tag}" for arm in names]
    checkpoints = [d / f"epoch_{args.epochs:03d}.pth" for d in folders]
    validation = eval_command(result, checkpoints, args.seed)
    if args.plan:
        for arm, folder in zip(names, folders):
            print(subprocess.list2cmdline(train_command(arm, folder, args.epochs, args.seed)))
        print(subprocess.list2cmdline(validation))
        return

    baseline = read_json(BASE)
    if len(baseline["scene_ids"]) != 64:
        raise ValueError("Expected the fixed 64-scene archive")
    protocol = None
    # Validate existing runs before launching any new training process.
    for arm, folder, expected in zip(names, folders, checkpoints):
        if folder.exists():
            spec = verify_training(folder, arm, expected, baseline, args.epochs, args.seed)
            if protocol is not None and protocol != spec:
                raise ValueError("Existing comparison arms were trained with different protocols")
            protocol = spec
        else:
            reject_pending(folder)
    if protocol is not None and not result.exists() and any(not folder.exists() for folder in folders):
        if any(not (HERE / name).is_file() or sha256(HERE / name) != value
               for name, value in protocol["source_sha256"].items()):
            raise ValueError("Current training sources differ from the completed arm. Use the same source revision.")
    if result.exists():
        verify_eval(result, checkpoints, names, baseline)
        print(f"Reusing complete result: {result / 'paired_comparison.csv'}", flush=True)
        return
    reject_pending(result)
    for arm, folder, expected in zip(names, folders, checkpoints):
        if not folder.exists():
            subprocess.run(train_command(arm, folder, args.epochs, args.seed), check=True)
            spec = verify_training(folder, arm, expected, baseline, args.epochs, args.seed)
            if protocol is not None and protocol != spec:
                raise ValueError("Comparison arms were trained with different protocols")
            protocol = spec
        else:
            print(f"Reusing validated checkpoint: {expected}", flush=True)
    subprocess.run(validation, check=True)
    verify_eval(result, checkpoints, names, baseline)
    print(result / "paired_comparison.csv")


if __name__ == "__main__":
    main()
