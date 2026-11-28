"""Train and screen RJRF-B-V2 against the existing CF1-FT workflow."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

import rjrf_evaluation as evaluation
import run_rjrf_frozen as v1
from e2_rjrf import CHANNELS, EPSILON
from e2_rjrf_v2 import RJRFV2E2
from run_dcfd_frozen import atomic_write, device_identity, require_unchanged, snapshot
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import MANIFEST, read_json, write_json
from run_tr0_factorial import write_history
from train_direct_fusion import deterministic_subset, set_seed, sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE


ARM = "RJRF-B-V2"
ROOT = Path("models/e2_rjrf_b_v2/seed42")
OUTPUT = Path("test_result/e2_rjrf_b_v2")
GROUP = "QXS-RJRF-B-V2-SEED42"
PREFLIGHT = ROOT / "preflight.json"
OCCUPANCY = ("lut_outer_o", "lut_outer_s", "lut_near_endpoint_o", "lut_near_endpoint_s")
SOURCES = ("e2_rjrf_v2.py", "run_rjrf_v2.py", "audit_rjrf_v2_preflight.py", *v1.SOURCES)


def cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for RJRF-B-V2")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


@contextmanager
def run_lock():
    import msvcrt

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".run.lock").open("a+b") as handle:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def inputs(device):
    parent, base, splits = v1.inputs()
    control_config, control_digest = v1.active_config(device, base)
    calibration = deterministic_subset(splits["train"], v1.CALIBRATION_COUNT, v1.SEED + 2)
    protocol = dict(control_config, arm=ARM, variant=RJRFV2E2.VARIANT, control_config_sha256=control_digest,
                    warmup_count=0, max_warmup_steps=0, schedule="CF1-FT_seed_and_successful_updates_by_epoch",
                    calibration_ids=[pair[0].stem for pair in calibration],
                    source_sha256={name: sha256_file(Path(name)) for name in SOURCES})
    return parent, protocol, splits, calibration


def make_model(parent, scales=None):
    model = RJRFV2E2(parent).requires_grad_(False)
    for module in (model.base_fusion, model.decoder, model.cfdr):
        module.requires_grad_(True)
    if scales is not None:
        model.base_fusion.scales.copy_(scales)
    return model.eval()


def accepted_preflight(protocol, device):
    report = read_json(PREFLIGHT)
    if (not report.get("passed") or report["protocol"] != protocol or report["device"] != device_identity(device)
            or report["precision"] != protocol["precision"] or len(report["steps"]) != 2):
        raise ValueError("Run the full RJRF-B-V2 preflight with the archived CF1-FT precision first")
    scales = torch.tensor(report["scales"], dtype=torch.float32)
    if scales.shape != (6, CHANNELS) or not scales.isfinite().all() or not (scales >= EPSILON).all():
        raise ValueError("Unexpected RJRF-B-V2 calibration scales")
    return scales.reshape(6, 1, CHANNELS, 1, 1)


def active_config(protocol, device):
    scales = accepted_preflight(protocol, device)
    path = ROOT / "config.json"
    config = dict(protocol, preflight_sha256=sha256_file(PREFLIGHT))
    if not path.exists():
        atomic_write(path, lambda temp: write_json(temp, config))
    if read_json(path) != config:
        raise ValueError(f"Preserve existing RJRF-B-V2 run with different configuration: {path}")
    return config, sha256_file(path), scales


def control_checkpoint(epoch, protocol):
    path = v1.checkpoint(v1.CONTROL, epoch)
    if not path.is_file():
        raise FileNotFoundError(f"Complete CF1-FT epoch {epoch} first: {path}")
    saved = v1.load_saved(v1.CONTROL, epoch, protocol["control_config_sha256"])
    expected = protocol["train_count"] // (protocol["batch_size"] * protocol["accumulation"])
    if (saved["warmup_sha256"] is not None or any(row["attempted_updates"] != expected
            or not 0 < row["successful_updates"] <= expected for row in saved["history"])):
        raise ValueError(f"Unexpected CF1-FT training budget: {path}")
    return path, saved


def checkpoint(epoch):
    return ROOT / ARM / f"epoch_{epoch:03d}.pth"


def load_saved(epoch, config, digest):
    path = checkpoint(epoch)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if ((saved["arm"], saved["variant"], saved["epoch"], saved["config_sha256"]) != (ARM, RJRFV2E2.VARIANT, epoch, digest)
            or [row["epoch"] for row in saved["history"]] != list(range(1, epoch + 1))):
        raise ValueError(f"V2 checkpoint provenance differs: {path}")
    for row in saved["history"]:
        control, reference = control_checkpoint(row["epoch"], config)
        target = reference["history"][-1]["successful_updates"]
        if row["successful_updates"] != target or row["cf1_ft_sha256"] != sha256_file(control):
            raise ValueError(f"V2 checkpoint has a different CF1-FT effective budget: {path}")
    return saved


def train(epochs, parent, config, digest, scales, train_pairs, device):
    # Fail before starting an epoch if its matched control is unavailable.
    controls = {epoch: control_checkpoint(epoch, config) for epoch in range(1, epochs + 1)}
    folder = ROOT / ARM
    folder.mkdir(parents=True, exist_ok=True)
    existing = sorted(folder.glob("epoch_*.pth"))
    if existing != [checkpoint(epoch) for epoch in range(1, len(existing) + 1)] or len(existing) > 4:
        raise ValueError(f"Unexpected RJRF-B-V2 checkpoint sequence: {folder}")
    set_seed(v1.SEED)
    model = make_model(parent, scales).to(device)
    frozen = snapshot(model, (*v1.FROZEN, "base_fusion.scales"))
    optimizer, scaler = v1.optimizer_for(model, config["precision"])
    history = []
    if existing:
        saved = load_saved(len(existing), config, digest)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        v1.restore_rng(saved["rng"], device)
        history = saved["history"]
        del saved
    require_unchanged(frozen, model)
    for epoch in range(len(history) + 1, epochs + 1):
        reference, state = controls[epoch]
        target = state["history"][-1]["successful_updates"]
        seed = v1.SEED + epoch
        set_seed(seed)
        batches = iter(v1.loader(train_pairs, config, seed, device))
        try:
            stats = v1.train_updates(model, batches, device, config, optimizer, scaler,
                                    attempts=state["history"][-1]["attempted_updates"], successful_target=target)
        except FloatingPointError as error:
            failure = folder / f"epoch_{epoch:03d}_failed_{uuid4().hex}.json"
            write_json(failure, dict(epoch=epoch, target_successful_updates=target, reason=str(error)))
            raise RuntimeError(f"RJRF-B-V2 did not match the CF1-FT update budget: {failure}") from error
        tail = sum(len(batch[0]) for batch in batches)
        if stats["samples"] + tail != config["train_count"]:
            raise RuntimeError("The V2 epoch did not traverse the matched training split")
        require_unchanged(frozen, model)
        history.append(dict(epoch=epoch, **stats, cf1_ft_sha256=sha256_file(reference),
                            scheduled_samples=stats["samples"] + tail, samples_after_update_cap=tail))
        payload = dict(arm=ARM, variant=model.variant, epoch=epoch, config_sha256=digest, model=model.state_dict(),
                       optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=v1.capture_rng(device),
                       history=history)
        atomic_write(checkpoint(epoch), lambda temp: torch.save(payload, temp))
        print(f"{ARM} epoch {epoch}: {stats['successful_updates']} matched updates, peak {stats['peak_memory_mib']:.0f} MiB",
              flush=True)
    history_path = folder / "history.csv"
    write_history(history_path, history)
    entries = []
    fields = ("train_loss", "successful_updates", "attempted_updates")
    for row in history:
        epoch = row["epoch"]
        entry_id = f"{GROUP}-TRAIN-E{epoch:02d}"
        path = checkpoint(epoch)
        entries.append(dict(id=entry_id, comparable_group=entry_id, method=ARM, task="training",
            status="training_complete", dataset="QXS-SAROPT", split="train", offset=0, sample_count=row["scheduled_samples"],
            checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path), parent_checkpoint=v1.PARENT.as_posix(),
            parent_checkpoint_sha256=config["parent_checkpoint_sha256"], split_manifest=MANIFEST.as_posix(),
            split_manifest_sha256=config["split_manifest_sha256"], result_dir=folder.as_posix(),
            metadata_path=(ROOT / "config.json").as_posix(), metric_profile="training_loss", output_policy="float_loss",
            metrics={key: row[key] for key in fields}, metric_source=dict(type="csv_row", path=history_path.as_posix(),
                        match={"epoch": str(epoch)}, columns={key: key for key in fields})))
    register_many(entries)


def screening_decision(screen, control_history, candidate_history):
    ft = screen["absolute"][v1.CONTROL]["structure_gains"]
    v2 = screen["absolute"][ARM]["structure_gains"]
    incremental = screen["architecture_increments"][v1.CONTROL]["passed"]
    recent = screen["comparisons"][f"{ARM}_vs_{evaluation.BASELINE}"]
    severe_sar = [key for key in ("MI_S", "VIF_S") if recent[key]["relative_pct"] is not None
                  and recent[key]["relative_pct"] < -5.]
    loss_decreased = all(len(rows) > 1 and rows[-1]["train_loss"] < rows[0]["train_loss"]
                         for rows in (control_history, candidate_history))
    screen.update(legacy_gate_decision=screen["decision"], severe_sar=severe_sar,
                  training_loss_decreased_in_both=loss_decreased)
    if severe_sar or screen["sustained_information_failures"]:
        decision = "stop_information_loss"
    elif screen["passed"]:
        decision = "confirm_val1000"
    elif screen["boundary_candidate"] and incremental:
        decision = "extend_to_epoch4"
    elif ft and not incremental:
        decision = "stop_no_architecture_increment"
    elif not (ft or v2) and loss_decreased:
        decision = "review_training_objective_and_readout"
    else:
        decision = "stop_below_screening_gate"
    screen["decision"] = decision
    return screen


def result_path(epoch, confirm=False):
    return OUTPUT / ("val1000" if confirm else "val200/offset200") / f"epoch_{epoch:03d}"


def require_decision(epoch, expected, config, digest):
    folder = result_path(epoch)
    metadata = read_json(folder / "run_metadata.json")
    control, _ = control_checkpoint(epoch, config)
    paths = {v1.CONTROL: control, ARM: checkpoint(epoch)}
    if (metadata["config_sha256"] != digest or any(metadata["checkpoint_hashes"][arm] != sha256_file(path)
                                                   for arm, path in paths.items())):
        raise ValueError(f"V2 screening uses different checkpoints: {folder}")
    screen = read_json(folder / "screening.json")
    if screen["decision"] != expected:
        raise ValueError(f"Current V2 decision is {screen['decision']}: {folder / 'screening.json'}")


def evaluate_epoch(epoch, confirm, parent, config, digest, val_pairs, device):
    offset, count = (0, 1000) if confirm else (200, 200)
    pairs = val_pairs[offset:offset + count]
    ids = [pair[0].stem for pair in pairs]
    if len(ids) != count:
        raise ValueError("Unexpected fixed QXS validation size")
    control, state = control_checkpoint(epoch, config)
    states = {v1.CONTROL: state, ARM: load_saved(epoch, config, digest)}
    paths = {evaluation.BASELINE: v1.PARENT, v1.CONTROL: control, ARM: checkpoint(epoch)}
    cached, archive = evaluation.archived_reference(ids, config)
    previous = result_path(1) / "screening.json"
    previous_hash = sha256_file(previous) if not confirm and epoch == 2 else None
    metadata = dict(split="val", offset=offset, scene_ids=ids, epoch=epoch, inference_precision="fp32",
                    checkpoints={arm: path.as_posix() for arm, path in paths.items()},
                    checkpoint_hashes={arm: sha256_file(path) for arm, path in paths.items()},
                    config_sha256=digest, split_manifest=MANIFEST.as_posix(),
                    split_manifest_sha256=config["split_manifest_sha256"], source_sha256=config["source_sha256"],
                    metric_profile=DEFAULT_PROFILE, output_policy=evaluation.POLICY, cached_cf1=archive,
                    cached_cf1_count=len(cached), previous_screen_sha256=previous_hash,
                    successful_updates_by_epoch=[row["successful_updates"] for row in state["history"]],
                    device=device_identity(device))
    output = result_path(epoch, confirm)
    if output.exists():
        if read_json(output / "run_metadata.json") != metadata:
            raise FileExistsError(f"Preserve existing RJRF-B-V2 results: {output}")
    else:
        work = output.with_name(f".{output.name}-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        rows, efficiency, occupancy = {}, {}, []
        for arm in paths:
            (work / arm).mkdir()
            model = make_model(parent) if arm == ARM else v1.make_model(v1.CONTROL, parent)
            if arm in states:
                model.load_state_dict(states[arm]["model"], strict=True)
            if arm == ARM:
                with model.base_fusion.register_forward_hook(lambda module, inputs, out: occupancy.append(
                        tuple(float(out[1][key]) for key in OCCUPANCY))):
                    rows[arm], efficiency[arm] = evaluation.infer(arm, model, pairs, device, {})
            else:
                reference_cache = cached if arm == evaluation.BASELINE else {}
                rows[arm], efficiency[arm] = evaluation.infer(arm, model if len(reference_cache) < count else None,
                                                                pairs, device, reference_cache)
            del model
        if len(occupancy) != count:
            raise RuntimeError("Missing V2 LUT occupancy diagnostics")
        contrasts = ((evaluation.BASELINE, v1.CONTROL), (evaluation.BASELINE, ARM), (v1.CONTROL, ARM))
        summaries = summarize(work, ids, rows, contrasts, diagnostic_fields=evaluation.DIAGNOSTICS,
                              source_metrics=evaluation.SOURCE_FIELDS)
        # Share the fixed-cohort V1 gate implementation while keeping the V1 source and archive immutable.
        with patch.object(evaluation, "CANDIDATE", ARM):
            evaluation.assess(work, ids, rows, summaries, read_json(previous) if previous_hash else None)
        screen_path = work / "screening.json"
        screen = screening_decision(read_json(screen_path), state["history"], states[ARM]["history"])
        if confirm:
            screen["decision"] = "confirmed_val1000" if screen["decision"] == "confirm_val1000" else "stop_val1000_not_confirmed"
        elif epoch == 4 and screen["decision"] == "extend_to_epoch4":
            screen["decision"] = "stop_epoch4_below_gate"
        write_json(screen_path, screen)
        write_csv(work / "lut_occupancy.csv", ("image", *OCCUPANCY), ((scene, *values) for scene, values in zip(ids, occupancy)))
        write_json(work / "lut_occupancy_mean.json", dict(zip(OCCUPANCY, np.mean(occupancy, axis=0).tolist())))
        write_json(work / "efficiency.json", efficiency)
        write_json(work / "run_metadata.json", metadata)
        work.rename(output)
    summary_path = output / "registry_metrics.json"
    summaries = read_json(summary_path)
    group = f"{GROUP}-{'VAL1000' if confirm else 'VAL200-OFFSET200'}-E{epoch:02d}-REF-FMI"
    register_many([dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", split="val", offset=offset,
        sample_count=count, task="fusion", method=arm, status="development_validation", result_dir=(output / arm).as_posix(),
        metadata_path=(output / "run_metadata.json").as_posix(), checkpoint=path.as_posix(),
        checkpoint_sha256=metadata["checkpoint_hashes"][arm], split_manifest=MANIFEST.as_posix(),
        split_manifest_sha256=config["split_manifest_sha256"], metric_profile=DEFAULT_PROFILE, output_policy=evaluation.POLICY,
        metrics=summaries[arm], metric_source=dict(type="json_paths", path=summary_path.as_posix(),
                                                 paths={key: [arm, key] for key in summaries[arm]})) for arm, path in paths.items()])
    print(f"{ARM} epoch {epoch}: {read_json(output / 'screening.json')['decision']} ({output / 'screening.json'})", flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("train", "trend", "extend-control", "validate"):
        stage = stages.add_parser(name)
        stage.add_argument("--device", choices=("cuda",), default="cuda")
        if name == "train":
            stage.add_argument("--epochs", type=int, choices=(2, 4), default=2)
            stage.add_argument("--seed", type=int, choices=(v1.SEED,), default=v1.SEED)
        if name == "trend":
            stage.add_argument("--epochs", type=int, nargs="+", choices=(1, 2, 4), default=(1, 2))
            stage.add_argument("--offset", type=int, choices=(200,), default=200)
            stage.add_argument("--limit", type=int, choices=(200,), default=200)
        if name == "validate":
            stage.add_argument("--epoch", type=int, choices=(2, 4), required=True)
            stage.add_argument("--limit", type=int, choices=(1000,), default=1000)
    return parser.parse_args()


def main():
    args = arguments()
    os.chdir(Path(__file__).resolve().parent)
    device = cuda_device()
    parent, protocol, splits, _ = inputs(device)
    with run_lock():
        config, digest, scales = active_config(protocol, device)
        if args.stage == "train":
            if args.epochs == 4:
                require_decision(2, "extend_to_epoch4", config, digest)
            train(args.epochs, parent, config, digest, scales, splits["train"], device)
        elif args.stage == "extend-control":
            require_decision(2, "extend_to_epoch4", config, digest)
            with v1.run_lock():
                control_config = read_json(v1.ROOT / "config.json")
                v1.train_arm(v1.CONTROL, 4, device, parent, control_config, config["control_config_sha256"], splits["train"])
        elif args.stage == "trend":
            epochs = {*args.epochs, 1} if 2 in args.epochs else args.epochs
            for epoch in sorted(set(epochs)):
                evaluate_epoch(epoch, False, parent, config, digest, splits["val"], device)
        else:
            require_decision(args.epoch, "confirm_val1000", config, digest)
            evaluate_epoch(args.epoch, True, parent, config, digest, splits["val"], device)


if __name__ == "__main__":
    main()
