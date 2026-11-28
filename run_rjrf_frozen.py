"""Warm up, train, resume and screen RJRF-B and its matched CF1 control."""

import argparse
from contextlib import contextmanager
from itertools import islice
import math
import os
from pathlib import Path
import random
import time
from uuid import uuid4

import numpy as np
import torch

from audit_ipmf_preflight import load_parent
from e2_cfdr import CFDRE2, VARIANTS
from e2_rjrf import CHANNELS, EPSILON, RJRFBE2, reconstruction_terms, rms
from run_dcfd_frozen import DTYPES, EVALUATOR_FILES, PARENT, atomic_write, device_identity, require_unchanged, snapshot, source_pair
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from run_tr0_factorial import write_history
from train_direct_fusion import DirectFusionLosses, deterministic_subset, set_seed, sha256_file
from utils.dataset_os import OpticalSARDataset, manifest_pairs


ROOT = Path("models/e2_rjrf_b_v1/seed42")
OUTPUT = Path("test_result/e2_rjrf_b_v1")
GROUP = "QXS-RJRF-B-V1-SEED42"
CONTROL, CANDIDATE, BUDGET = "CF1-FT", "RJRF-B", "CF1-FT-budget"
ARMS = (CONTROL, CANDIDATE)
SEED, BATCH, ACCUMULATION = 42, 2, 4
CALIBRATION_COUNT, WARMUP_COUNT, WARMUP_STEPS = 64, 4000, 500
PREFLIGHT_UPDATES = 2
BASE_LR, OTHER_LR, WEIGHT_DECAY, CLIP = 1e-4, 2.5e-5, 1e-4, 1.0
FROZEN = ("encoder.", "lwpd.", "detail_fusion.")
MIN_EFFECTIVE = .99
SOURCES = (*EVALUATOR_FILES, "e2_rjrf.py", "audit_rjrf_preflight.py", "rjrf_evaluation.py", "run_rjrf_frozen.py",
           "e2_cfdr.py", "e2_dcfd.py", "e2_base_anchor.py", "direct_fusion.py", "net.py", "lwpd.py",
           "run_dpca_sourcewise.py", "run_dpca_val200.py", "run_dcfd_frozen.py", "run_e2_aspr_pilot.py",
           "audit_ipmf_preflight.py", "run_cfdr_frozen.py", "run_e2_matched_no_pac.py",
           "train_direct_fusion.py", "utils/dataset_os.py")


def inputs():
    saved, args, source = load_parent()
    splits, manifest = manifest_pairs(DATA, MANIFEST)
    config = dict(parent_checkpoint=PARENT.as_posix(), parent_checkpoint_sha256=source["parent_checkpoint_sha256"],
                  split_manifest=MANIFEST.as_posix(), split_manifest_sha256=source["split_manifest_sha256"],
                  split_seed=manifest["seed"], seed=SEED, batch_size=BATCH, accumulation=ACCUMULATION,
                  patch_size=args.patch_size, invalid_threshold=args.invalid_threshold,
                  min_valid_fraction=args.min_valid_fraction, gradient_weight=args.gradient_weight,
                  loss="CF1_fusion_on_raw_without_source_reconstruction", train_count=8000,
                  base_lr=BASE_LR, decoder_lr=OTHER_LR, head_lr=OTHER_LR, weight_decay=WEIGHT_DECAY,
                  clip_grad=CLIP, calibration_count=CALIBRATION_COUNT, calibration_quantile=.75,
                  warmup_count=WARMUP_COUNT, max_warmup_steps=WARMUP_STEPS, frozen_prefixes=list(FROZEN),
                  source_sha256={name: sha256_file(Path(name)) for name in SOURCES})
    return saved["model"], config, splits


def make_model(arm, parent, *, warmup=False):
    if arm == CANDIDATE:
        model = RJRFBE2(parent)
    else:
        model = CFDRE2("CF1")
        model.load_state_dict(parent, strict=True)
    model.requires_grad_(False)
    model.base_fusion.requires_grad_(True)
    if not warmup:
        model.decoder.requires_grad_(True)
        model.cfdr.requires_grad_(True)
    return model.eval()


def train_mode(model, *, warmup):
    model.eval()
    model.base_fusion.train()
    if not warmup:
        model.decoder.train()
        model.cfdr.train()


def loader(pairs, config, seed, device):
    dataset = OpticalSARDataset(pairs, patch_size=config["patch_size"], training=True,
                                invalid_threshold=config["invalid_threshold"],
                                min_valid_fraction=config["min_valid_fraction"])
    return torch.utils.data.DataLoader(dataset, batch_size=BATCH, shuffle=True,
                                       generator=torch.Generator().manual_seed(seed), num_workers=0,
                                       pin_memory=device.type == "cuda")


def optimizer_for(model, precision):
    modules = (model.base_fusion, model.decoder, model.cfdr)
    groups = [{"params": params, "lr": lr} for module, lr in zip(modules, (BASE_LR, OTHER_LR, OTHER_LR))
              if (params := [parameter for parameter in module.parameters() if parameter.requires_grad])]
    return (torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY),
            torch.amp.GradScaler("cuda", enabled=precision == "fp16"))


def alignment(correction, target):
    with torch.autocast(correction.device.type, enabled=False):
        return (correction.float() - target.float()).square().sum() / (target.float().square().sum() + EPSILON)


def train_updates(model, batches, device, config, optimizer, scaler, *, attempts, teacher=None,
                  successful_target=None, accumulation=ACCUMULATION):
    warmup = teacher is not None
    train_mode(model, warmup=warmup)
    losses = None if warmup else DirectFusionLosses().to(device)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    precision = config["precision"]
    totals, grad_totals, successful, tried, micro_batches = {}, {}, 0, 0, 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(islice(batches, attempts * accumulation), start=1):
        o, s, valid = (tensor.to(device, non_blocking=True) for tensor in batch[:3])
        with torch.autocast(device.type, dtype=DTYPES[precision], enabled=precision != "fp32"):
            with torch.no_grad():
                encoded = model.encode_pair(o, s)
            if warmup:
                bo, do, bs, ds = encoded
                with torch.no_grad():
                    target = teacher(bo, bs)
                correction, stats = model.base_fusion(bo, bs, do, ds, diagnostics=True)
                stats["delta_base_rms"] = rms(correction)
            else:
                terms, stats = reconstruction_terms(model, o, s, encoded, diagnostics=True)
        if warmup:
            loss = alignment(correction, target)
        else:
            loss, intensity, gradient = losses.fusion(o, s, terms.raw, valid, config["gradient_weight"])
            stats.update(intensity_loss=intensity.detach(), gradient_loss=gradient.detach())
        stats["train_loss"] = loss.detach()
        vector = torch.stack(tuple(stats.values())).float()
        if not vector.isfinite().all().item():
            raise FloatingPointError("Non-finite RJRF loss or forward statistic")
        scaler.scale(loss / accumulation).backward()
        micro_batches = index
        for key, value in zip(stats, vector.tolist()):
            totals[key] = totals.get(key, 0.) + value
        if index % accumulation:
            continue
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, CLIP)
        finite = bool(norm.isfinite())
        if finite:
            base_norms = [p.grad.float().norm() for p in model.base_fusion.parameters() if p.grad is not None]
            grad_totals["base_grad_norm"] = grad_totals.get("base_grad_norm", 0.) + float(torch.stack(base_norms).norm())
            if isinstance(model, RJRFBE2):
                table_gradient = model.base_fusion.surface.tables.grad
                condition_gradient = model.base_fusion.condition.network[-1].weight.grad
                grad_totals["curve_grad_norm"] = grad_totals.get("curve_grad_norm", 0.) + float(table_gradient.norm())
                grad_totals["condition_grad_norm"] = grad_totals.get("condition_grad_norm", 0.) + float(condition_gradient.norm())
            scaler.step(optimizer)
            successful += 1
        elif not scaler.is_enabled():
            raise FloatingPointError("Non-finite RJRF gradient in unscaled training")
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        tried += 1
        if tried == 1 or tried % 100 == 0:
            print(f"Updates {tried}/{attempts}, successful={successful}, loss={float(vector[-1]):.6g}", flush=True)
        if successful_target is not None and successful >= successful_target:
            break
    if ((successful_target is not None and successful != successful_target)
            or (successful_target is None and tried != attempts)
            or not tried or successful / tried < MIN_EFFECTIVE):
        raise FloatingPointError(f"Incomplete or unstable updates: {successful}/{tried} (attempt budget {attempts})")
    return {**{key: value / micro_batches for key, value in totals.items()},
            **{key: value / successful for key, value in grad_totals.items()},
            "peak_memory_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "seconds": time.perf_counter() - started, "attempted_updates": tried,
            "successful_updates": successful, "micro_batches": micro_batches, "samples": micro_batches * BATCH}


@torch.inference_mode()
def calibrate(model, pairs, device):
    """Exact pooled 75th percentile, with a temporary on-disk array instead of a 6 GiB tensor."""
    model.eval()
    scratch = ROOT / f".calibration-{uuid4().hex}.dat"
    samples = None
    try:
        for index, pair in enumerate(pairs):
            o, s = source_pair(pair, device)[-1]
            bo, do, bs, ds = model.encode_pair(o, s)
            projected = model.base_fusion.inputs(bo, bs, do, ds)
            pixels = o.shape[-2] * o.shape[-1]
            if samples is None:
                samples = np.memmap(scratch, dtype=np.float32, mode="w+",
                                    shape=(6, CHANNELS, len(pairs) * pixels))
            if samples.shape[-1] != len(pairs) * pixels:
                raise ValueError("Calibration requires equal-sized QXS scenes")
            for route, feature in enumerate(projected):
                samples[route, :, index * pixels:(index + 1) * pixels] = feature.abs().float().cpu().numpy().reshape(CHANNELS, pixels)
            if index == 0 or (index + 1) % 16 == 0:
                print(f"Calibrating scales: {index + 1}/{len(pairs)} scenes", flush=True)
        scales = np.empty((6, CHANNELS), dtype=np.float32)
        if samples is None:
            raise ValueError("Empty scale calibration set")
        position = (samples.shape[-1] - 1) * .75
        lo, hi = math.floor(position), math.ceil(position)
        for route in range(6):
            for channel in range(CHANNELS):
                plane = samples[route, channel]
                plane.partition((lo, hi))
                scales[route, channel] = plane[lo] + (position - lo) * (plane[hi] - plane[lo])
                del plane
        if not np.isfinite(scales).all():
            raise FloatingPointError("Non-finite RJRF calibration scales")
        model.base_fusion.scales.copy_(torch.from_numpy(scales).reshape_as(model.base_fusion.scales).clamp_min(EPSILON))
    finally:
        del samples
        scratch.unlink(missing_ok=True)


def capture_rng(device):
    name, keys, position, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), position, gaussian, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device))


def restore_rng(state, device):
    name, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)


def checkpoint(arm, epoch):
    return ROOT / arm / ("warmup.pth" if epoch == 0 else f"epoch_{epoch:03d}.pth")


def load_saved(arm, epoch, config_hash):
    path = checkpoint(arm, epoch)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    variant = RJRFBE2.VARIANT if arm == CANDIDATE else VARIANTS["CF1"]
    if (saved["arm"], saved["epoch"], saved["config_sha256"], saved["variant"]) != (arm, epoch, config_hash, variant):
        raise ValueError(f"Checkpoint provenance differs: {path}")
    expected = [epoch] if arm == BUDGET else list(range(1, epoch + 1))
    if [row["epoch"] for row in saved["history"]] != expected:
        raise ValueError(f"Unexpected checkpoint history: {path}")
    return saved


def save_model(arm, epoch, config_hash, model, optimizer, scaler, history, device, **extra):
    path = checkpoint(arm, epoch)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, lambda temp: torch.save(dict(arm=arm, epoch=epoch, variant=model.variant,
                                                    config_sha256=config_hash, model=model.state_dict(),
                                                    optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                                    history=history, rng=capture_rng(device), **extra), temp))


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


def active_config(device, base):
    preflight = ROOT / "preflight.json"
    report = read_json(preflight)
    precision = report["selected_precision"]
    evidence = report["precision"].get(precision, {})
    if (report["protocol"] != base or report["device"] != device_identity(device) or precision not in DTYPES
            or not evidence.get("passed") or set(evidence.get("arms", {})) != set(ARMS)
            or any(stats["successful_updates"] != PREFLIGHT_UPDATES or stats["attempted_updates"] != PREFLIGHT_UPDATES
                   for stats in evidence["arms"].values())):
        raise ValueError("Complete a matching RJRF P0 preflight on this CUDA device first")
    config = dict(**base, precision=precision, preflight_sha256=sha256_file(preflight))
    path = ROOT / "config.json"
    if not path.exists():
        atomic_write(path, lambda temp: write_json(temp, config))
    if read_json(path) != config:
        raise ValueError(f"Preserve the existing RJRF run with different configuration: {path}")
    return config, sha256_file(path)


def training_entry(arm, epoch, stats, config, *, source, metadata=None):
    path = checkpoint(arm, epoch)
    parent = checkpoint(CONTROL, epoch) if arm == BUDGET else PARENT
    parent_hash = sha256_file(parent) if arm == BUDGET else config["parent_checkpoint_sha256"]
    entry_id = f"{GROUP}-{arm.upper()}-{'WARMUP' if epoch == 0 else f'TRAIN-E{epoch:02d}'}"
    keys = ("train_loss", "successful_updates", "attempted_updates")
    count = stats["samples"] if epoch == 0 or arm == BUDGET else config["train_count"]
    return dict(id=entry_id, comparable_group=entry_id, method=f"RJRF-B V1 {arm}", task="training",
                        status="training_complete", dataset="QXS-SAROPT", split="train", offset=0, sample_count=count,
                        checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path),
                        parent_checkpoint=parent.as_posix(), parent_checkpoint_sha256=parent_hash,
                        split_manifest=MANIFEST.as_posix(), split_manifest_sha256=config["split_manifest_sha256"],
                        result_dir=path.parent.as_posix(), metadata_path=(metadata or ROOT / "config.json").as_posix(),
                        metric_profile="training_loss", output_policy="float_loss",
                        metrics={key: stats[key] for key in keys}, metric_source=source)


def warmup(device, parent, config, digest, splits, max_steps):
    from rjrf_evaluation import warmup_check

    path = checkpoint(CANDIDATE, 0)
    report_path = path.with_name("warmup_report.json")
    curve_pairs = deterministic_subset(splits["train"], CALIBRATION_COUNT, SEED + 2)
    align_pairs = deterministic_subset(splits["train"], WARMUP_COUNT, SEED + 1)
    val_pairs = splits["val"][200:216]
    set_seed(SEED)
    model = make_model(CANDIDATE, parent, warmup=True).to(device)
    teacher = make_model(CONTROL, parent).requires_grad_(False).to(device)
    source = dict(type="json_paths", path=report_path.as_posix(), paths={
        key: ["updates", key] for key in ("train_loss", "successful_updates", "attempted_updates")})
    if path.exists():
        saved = load_saved(CANDIDATE, 0, digest)
        if saved["max_steps"] != max_steps:
            raise ValueError("Existing RJRF warmup uses a different update budget")
        stats = saved["updates"]
        if not report_path.exists():
            model.base_fusion.scales.copy_(saved["model"]["base_fusion.scales"])
            before = warmup_check(model, teacher, val_pairs, device)
            model.load_state_dict(saved["model"], strict=True)
    else:
        calibrate(model, curve_pairs, device)
        before = warmup_check(model, teacher, val_pairs, device)
        frozen = snapshot(model, (*FROZEN, "decoder.", "cfdr.", "base_fusion.scales"))
        set_seed(SEED + 1)
        optimizer, scaler = optimizer_for(model, config["precision"])
        stats = train_updates(model, loader(align_pairs, config, SEED + 1, device), device, config, optimizer, scaler,
                              attempts=max_steps, teacher=teacher.base_fusion)
        require_unchanged(frozen, model)
        save_model(CANDIDATE, 0, digest, model, optimizer, scaler, [], device, max_steps=max_steps, updates=stats)
    checkpoint_hash = sha256_file(path)
    if not report_path.exists():
        try:
            after = warmup_check(model, teacher, val_pairs, device)
        except FloatingPointError as error:
            after = dict(passed=False, reason=str(error))
        report = dict(before=before, after=after, passed=after["passed"], updates=stats, config_sha256=digest,
                      checkpoint_sha256=checkpoint_hash, calibration_ids=[pair[0].stem for pair in curve_pairs],
                      warmup_pool_ids=[pair[0].stem for pair in align_pairs], max_steps=max_steps)
        atomic_write(report_path, lambda temp: write_json(temp, report))
    report = read_json(report_path)
    if (report["config_sha256"], report["checkpoint_sha256"]) != (digest, checkpoint_hash):
        raise ValueError("Warmup report does not match its checkpoint")
    register_many([training_entry(CANDIDATE, 0, stats, config, source=source, metadata=report_path)])
    print(f"Warmup passed={report['passed']}: {report_path}", flush=True)
    if not report["passed"]:
        raise RuntimeError("RJRF warmup did not pass its frozen CF1 interface check")


def accepted_warmup(digest):
    path = checkpoint(CANDIDATE, 0)
    report = read_json(path.with_name("warmup_report.json"))
    if not report["passed"] or report["config_sha256"] != digest or report["checkpoint_sha256"] != sha256_file(path):
        raise ValueError("Complete an accepted CF1 interface warmup before training RJRF-B")
    return report


def train_arm(arm, epochs, device, parent, config, digest, train_pairs):
    warm = accepted_warmup(digest) if arm == CANDIDATE else None
    warm_hash = warm["checkpoint_sha256"] if warm else None
    warm_state = load_saved(CANDIDATE, 0, digest)["model"] if warm else None
    set_seed(SEED)
    model = make_model(arm, parent).to(device)
    frozen = snapshot(model, FROZEN)
    optimizer, scaler = optimizer_for(model, config["precision"])
    existing = sorted((ROOT / arm).glob("epoch_*.pth"))
    if len(existing) > 4 or existing != [checkpoint(arm, epoch) for epoch in range(1, len(existing) + 1)]:
        raise ValueError(f"Unrecognized checkpoint sequence in {ROOT / arm}")
    history = []
    if existing:
        saved = load_saved(arm, len(existing), digest)
        if saved["warmup_sha256"] != warm_hash:
            raise ValueError("RJRF continuation has different warmup provenance")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"], device)
        history = saved["history"]
        del saved
    elif warm:
        model.load_state_dict(warm_state, strict=True)
    if warm:
        frozen["base_fusion.scales"] = warm_state["base_fusion.scales"]
    require_unchanged(frozen, model)
    for epoch in range(len(history) + 1, epochs + 1):
        set_seed(SEED + epoch)
        stats = train_updates(model, loader(train_pairs, config, SEED + epoch, device), device, config, optimizer,
                              scaler, attempts=len(train_pairs) // (BATCH * ACCUMULATION))
        require_unchanged(frozen, model)
        history.append(dict(epoch=epoch, **stats))
        save_model(arm, epoch, digest, model, optimizer, scaler, history, device, warmup_sha256=warm_hash)
        print(f"{arm} epoch {epoch}: loss={stats['train_loss']:.6g}, peak={stats['peak_memory_mib']:.0f} MiB", flush=True)
    history_path = ROOT / arm / "history.csv"
    write_history(history_path, history)
    columns = {key: key for key in ("train_loss", "successful_updates", "attempted_updates")}
    register_many([training_entry(arm, row["epoch"], row, config, source=dict(
        type="csv_row", path=history_path.as_posix(), match={"epoch": str(row["epoch"])}, columns=columns))
        for row in history])


def match_budget(epoch, device, parent, config, digest, train_pairs):
    warm = accepted_warmup(digest)
    control = load_saved(CONTROL, epoch, digest)
    candidate = load_saved(CANDIDATE, epoch, digest)
    if candidate["warmup_sha256"] != warm["checkpoint_sha256"]:
        raise ValueError("Candidate checkpoint uses a different warmup")
    formal = lambda saved: sum(row["successful_updates"] for row in saved["history"])
    target = formal(candidate) + warm["updates"]["successful_updates"]
    extra = target - formal(control)
    if extra <= 0:
        raise ValueError("The standard CF1-FT already has at least the candidate update budget")
    path = checkpoint(BUDGET, epoch)
    lineage = dict(control_sha256=sha256_file(checkpoint(CONTROL, epoch)),
                   candidate_sha256=sha256_file(checkpoint(CANDIDATE, epoch)),
                   target_successful_updates=target, extra_successful_updates=extra)
    if path.exists():
        saved = load_saved(BUDGET, epoch, digest)
        if saved["lineage"] != lineage or saved["history"][0]["successful_updates"] != extra:
            raise ValueError(f"Existing match differs from the target budget: {path}")
        row = saved["history"][0]
    else:
        set_seed(SEED + epoch + 1)
        model = make_model(CONTROL, parent).to(device)
        frozen = snapshot(model, FROZEN)
        model.load_state_dict(control["model"], strict=True)
        require_unchanged(frozen, model)
        optimizer, scaler = optimizer_for(model, config["precision"])
        optimizer.load_state_dict(control["optimizer"])
        scaler.load_state_dict(control["scaler"])
        stats = train_updates(model, loader(train_pairs, config, SEED + epoch + 1, device), device, config, optimizer,
                              scaler, attempts=len(train_pairs) // (BATCH * ACCUMULATION), successful_target=extra)
        require_unchanged(frozen, model)
        row = dict(epoch=epoch, **stats)
        save_model(BUDGET, epoch, digest, model, optimizer, scaler, [row], device, lineage=lineage)
    metadata = path.with_suffix(".json")
    atomic_write(metadata, lambda temp: write_json(temp, dict(**lineage, updates=row)), replace=True)
    source = dict(type="json_paths", path=metadata.as_posix(), paths={
        key: ["updates", key] for key in ("train_loss", "successful_updates", "attempted_updates")})
    register_many([training_entry(BUDGET, epoch, row, config, source=source, metadata=metadata)])


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("warmup", "train", "trend", "budget", "validate", "screen"):
        sub = commands.add_parser(stage)
        if stage != "screen":
            sub.add_argument("--device", choices=("cuda",), default="cuda")
        if stage in ("warmup", "train"):
            sub.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
        if stage == "warmup":
            sub.add_argument("--max-steps", type=int, default=WARMUP_STEPS, choices=range(1, WARMUP_STEPS + 1),
                             metavar="1..500")
        if stage == "train":
            sub.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
            sub.add_argument("--epochs", type=int, choices=(2, 4), default=2)
        if stage == "trend":
            sub.add_argument("--epochs", type=int, nargs="+", choices=(1, 2, 3, 4), default=(1, 2))
            sub.add_argument("--offset", type=int, choices=(200,), default=200)
            sub.add_argument("--limit", type=int, choices=(200,), default=200)
        if stage in ("budget", "validate"):
            sub.add_argument("--epoch", type=int, choices=(2, 4), required=True)
            sub.add_argument("--allow-boundary", action="store_true")
        if stage == "validate":
            sub.add_argument("--limit", type=int, choices=(1000,), default=1000)
    return parser.parse_args()


def main():
    from rjrf_evaluation import evaluate_epochs, interactive_screen, require_trend

    args = arguments()
    os.chdir(Path(__file__).resolve().parent)
    if args.stage == "screen":
        return interactive_screen()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for RJRF-B")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    parent, base, splits = inputs()
    with run_lock():
        config, digest = active_config(device, base)
        if args.stage == "warmup":
            warmup(device, parent, config, digest, splits, args.max_steps)
        elif args.stage == "train":
            if CANDIDATE in args.arms:
                accepted_warmup(digest)
            if args.epochs == 4:
                require_trend(2, False, digest, extending=True)
            for arm in dict.fromkeys(args.arms):
                train_arm(arm, args.epochs, device, parent, config, digest, splits["train"])
        elif args.stage == "trend":
            epochs = (*args.epochs, 1) if 2 in args.epochs else args.epochs
            evaluate_epochs(epochs, False, device, parent, config, digest, splits["val"])
        else:
            require_trend(args.epoch, args.allow_boundary, digest)
            if args.stage == "budget":
                match_budget(args.epoch, device, parent, config, digest, splits["train"])
            else:
                evaluate_epochs((args.epoch,), True, device, parent, config, digest, splits["val"])


if __name__ == "__main__":
    main()
